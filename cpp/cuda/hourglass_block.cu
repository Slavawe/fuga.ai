// hourglass_block.cu: Hourglass/MegaByte-пирамида 256 -> 64 -> 256 в арене.
//
// Отдельная TU: ядра и обёртки ABI; арена берётся через fuga_cuda_arena_ptr()
// (владелец памяти - по-прежнему fuga_cuda.cu / Python).
//
// Схема прохода (L байтовых позиций, P=4, M=L/P):
//
//   hb[t]  = conv_b_b + Σ_i conv_b_w[i]·x[t-3+i]                  [L, Db]
//   hm0[j]= hb[4j]                                                [M, Db]
//   hm[j]  = down_b + Σ_c hm0[j,c]·down_w[c,:]                     [M, Dm]
//   trunk(hm) - на длине M, блок (layers раз):
//       v = RMSNorm(hm); u = conv(v, conv_w); g = conv(v, gate_w);
//       u = u·σ(g); a = σ(a_logit); h_t = a·h_{t-1} + (1-a)·u_t;
//       hm += h·out_w
//   tmp[j] = up_b + Σ_c hm[j,c]·up_w[c,:]                          [M, Db]
//   up[t]  = tmp[t/4] + phase[t%4]                                 [L, Db]
//   out[t] = intra_b + Σ_i intra_w[i]·up[t-3+i] + hb[t]            [L, Db]
//
// Голова (byte head) сюда не входит: это контекстный модуль [L,Db]->[L,Db],
// как MambaStack; голова остаётся в HybridCore (fuga/unified_stack.py).
//
// Все смещения - в байтах арены, размеры - в элементах float32.
#include "fuga_cuda.h"

#include <cuda_runtime.h>

extern "C" float *fuga_cuda_arena_ptr(void);

namespace {

__device__ float hg_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

// Причинная depthwise-свёртка: out[t,c] = b[c] + Σ_i w[i,c]·in[t-i,c].
// Порядок весов как в numpy-эталоне (fuga/hourglass.py): w[0] - текущий вход.
__global__ void hg_conv_fwd(const float *in, const float *w, const float *b,
                            float *out, int T, int C, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int t = idx / C, c = idx % C;
    float acc = b[c];
    for (int i = 0; i < k; ++i) {
        int tt = t - i;
        if (tt >= 0) acc += w[i * C + c] * in[tt * C + c];
    }
    out[idx] = acc;
}

// Backward свёртки: d_in += Σ_i d_out[t]·w[i]; d_w[i] += Σ_t d_out[t]·in[t-i];
// d_b += Σ_t d_out[t]. d_in/d_w/d_b копятся atomicAdd - вызывающий их обнуляет.
__global__ void hg_conv_bwd(const float *d_out, const float *in, const float *w,
                            float *d_in, float *d_w, float *d_b, int T, int C, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int t = idx / C, c = idx % C;
    float d = d_out[idx];
    atomicAdd(&d_b[c], d);
    for (int i = 0; i < k; ++i) {
        int tt = t - i;
        if (tt >= 0) {
            atomicAdd(&d_in[tt * C + c], d * w[i * C + c]);
            atomicAdd(&d_w[i * C + c], d * in[tt * C + c]);
        }
    }
}

// C = A·B + bias: A [M,K], B [K,N], bias [N] (или nullptr), C [M,N].
__global__ void hg_gemm_bias(const float *A, const float *B, const float *bias,
                             float *C, int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int m = idx / N, n = idx % N;
    float acc = bias ? bias[n] : 0.0f;
    for (int k = 0; k < K; ++k) acc += A[m * K + k] * B[k * N + n];
    C[idx] = acc;
}

// dA += dC·Bᵀ: dA [M,K], dC [M,N], B [K,N].
__global__ void hg_gemm_dA(const float *dC, const float *B, float *dA,
                           int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;
    int m = idx / K, k = idx % K;
    float acc = 0.0f;
    for (int n = 0; n < N; ++n) acc += dC[m * N + n] * B[k * N + n];
    atomicAdd(&dA[idx], acc);
}

// dB += Aᵀ·dC; dbias[n] += Σ_m dC[m,n] (только поток k==0, иначе N-кратный счёт):
// A [M,K], dC [M,N], dB [K,N].
__global__ void hg_gemm_dB(const float *A, const float *dC, float *dB, float *dbias,
                           int M, int K, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * N) return;
    int k = idx / N, n = idx % N;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) acc += A[m * K + k] * dC[m * N + n];
    atomicAdd(&dB[idx], acc);
    if (dbias && k == 0) {
        float s = 0.0f;
        for (int m = 0; m < M; ++m) s += dC[m * N + n];
        atomicAdd(&dbias[n], s);
    }
}

// hm0[j,c] = hb[P·j, c]: выборка каждых P позиций.
__global__ void hg_downsample(const float *hb, float *hm0, int M, int C, int P) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    int j = idx / C, c = idx % C;
    hm0[idx] = hb[(P * j) * C + c];
}

// d_hb[P·j,c] += dA[j,c]: backward выборки.
__global__ void hg_downsample_bwd(const float *dA, float *d_hb, int M, int C, int P) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    int j = idx / C, c = idx % C;
    atomicAdd(&d_hb[(P * j) * C + c], dA[idx]);
}

// --- SpaceByte: чанки по детерминированной маске разделителей -------------
// starts[j] - первая позиция чанка j ([M] int, starts[0]=0, хвост - до L).
// Сводка чанка j: среднее по позициям чанка; при отдаче сдвигается на j+1
// (среднее включает конец чанка, без сдвига утекло бы будущее - как в
// MegaByte: байт t предсказывается сводками строго до своего чанка).

// hm[j] = mean(hb[starts[j]:starts[j+1]]).
__global__ void hg_seg_mean(const float *x, const int *starts, float *out,
                            int M, int T, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    int j = idx / C, c = idx % C;
    int s = starts[j], e = j + 1 < M ? starts[j + 1] : T;
    float acc = 0.0f;
    for (int t = s; t < e; ++t) acc += x[t * C + c];
    out[idx] = acc / (float)(e - s);
}

// d_x[t] += d_out[j] / len_j для t в чанке j.
__global__ void hg_seg_mean_bwd(const float *d_out, const int *starts, float *dx,
                                int M, int T, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    int j = idx / C, c = idx % C;
    int s = starts[j], e = j + 1 < M ? starts[j + 1] : T;
    float d = d_out[idx] / (float)(e - s);
    for (int t = s; t < e; ++t) atomicAdd(&dx[t * C + c], d);
}

// up[t] = tmp[chunk(t) - 1] + phase[t%P], chunk(0)=0 -> нулевая сводка.
__global__ void hg_seg_repeat_phase(const float *tmp, const int *starts,
                                    const float *phase, float *up, int M, int L,
                                    int C, int P) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * C) return;
    int t = idx / C, c = idx % C;
    // j - чанк t: последний starts[j] <= t (starts отсортированы)
    int lo = 0, hi = M - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (starts[mid] <= t) lo = mid; else hi = mid - 1;
    }
    float ctx = lo > 0 ? tmp[(lo - 1) * C + c] : 0.0f;
    up[idx] = ctx + phase[(t % P) * C + c];
}

// d_tmp[j] += Σ_{t в чанке j+1} d_up[t]; d_phase[t%P] += d_up[t].
__global__ void hg_seg_repeat_phase_bwd(const float *d_up, const int *starts,
                                        float *d_tmp, float *d_phase, int M, int L,
                                        int C, int P) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * C) return;
    int t = idx / C, c = idx % C;
    int lo = 0, hi = M - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (starts[mid] <= t) lo = mid; else hi = mid - 1;
    }
    if (lo > 0) atomicAdd(&d_tmp[(lo - 1) * C + c], d_up[idx]);
    atomicAdd(&d_phase[(t % P) * C + c], d_up[idx]);
}

// up[t] = tmp[t/P] + phase[t%P].
__global__ void hg_repeat_phase(const float *tmp, const float *phase, float *up,
                                int L, int C, int P) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * C) return;
    int t = idx / C, c = idx % C;
    up[idx] = tmp[(t / P) * C + c] + phase[(t % P) * C + c];
}

// d_tmp[j] += Σ_p d_up[Pj+p]; d_phase[t%P] += d_up[t].
__global__ void hg_repeat_phase_bwd(const float *d_up, float *d_tmp, float *d_phase,
                                    int L, int C, int P) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * C) return;
    int t = idx / C, c = idx % C;
    atomicAdd(&d_tmp[(t / P) * C + c], d_up[idx]);
    atomicAdd(&d_phase[(t % P) * C + c], d_up[idx]);
}

// u_out = u_pre·σ(g); σ(g) сохраняется для backward (u_pre не портится).
__global__ void hg_gate_fwd(const float *u_pre, const float *g, float *sg,
                           float *u_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = hg_sigmoid(g[i]);
    sg[i] = s;
    u_out[i] = u_pre[i] * s;
}

// du_pre = du·σ(g); dg = du·u_pre·σ(g)(1-σ(g)).
__global__ void hg_gate_bwd(const float *du, const float *u_pre, const float *sg,
                            float *du_pre, float *dg, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = sg[i];
    du_pre[i] = du[i] * s;
    dg[i] = du[i] * u_pre[i] * s * (1.0f - s);
}

// Диагональный скан: a = σ(a_logit); h_t = a·h_{t-1} + (1-a)·u_t;
// ckpt всех h (он же выход). Один поток на канал.
__global__ void hg_ssm_fwd(const float *u, const float *a_logit, float *h_all,
                           int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = hg_sigmoid(a_logit[c]), h = 0.0f;
    for (int t = 0; t < T; ++t) {
        h = a * h + (1.0f - a) * u[t * C + c];
        h_all[t * C + c] = h;
    }
}

// Backward скана: dh_t = dy_t + a·dh_{t+1}; du_t = (1-a)·dh_t;
// d_a_logit += Σ dh_t·(h_{t-1} - u_t)·a(1-a).
__global__ void hg_ssm_bwd(const float *dy, const float *u, const float *a_logit,
                           const float *h_all, float *du, float *d_a_logit, int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = hg_sigmoid(a_logit[c]);
    float dh = 0.0f, dacc = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        dh += dy[t * C + c];
        float h_prev = t > 0 ? h_all[(t - 1) * C + c] : 0.0f;
        dacc += dh * (h_prev - u[t * C + c]);
        du[t * C + c] = (1.0f - a) * dh;
        dh = a * dh;
    }
    atomicAdd(&d_a_logit[c], dacc * a * (1.0f - a));
}

// RMSNorm по строкам [T, C]: y = x/rms·gain; rms [T] сохраняется. Один блок на строку,
// blockDim.x - степень двойки (редукция в shared).
__global__ void hg_rmsnorm_fwd(const float *x, const float *gain, float *y,
                               float *rms, int T, int C, float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    extern __shared__ float sh[];
    float acc = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) acc += x[t * C + c] * x[t * C + c];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float r = sqrtf(sh[0] / C + eps);
    if (threadIdx.x == 0) rms[t] = r;
    __syncthreads();
    r = rms[t];
    for (int c = threadIdx.x; c < C; c += blockDim.x) y[t * C + c] = x[t * C + c] / r * gain[c];
}

// dx = (dy·gain - z·mean(dy·z·gain))/rms, z = x/rms; dgain += Σ_t dy·x/rms.
__global__ void hg_rmsnorm_bwd(const float *dy, const float *x, const float *gain,
                               const float *rms, float *dx, float *dgain,
                               int T, int C) {
    int t = blockIdx.x;
    if (t >= T) return;
    extern __shared__ float sh[];
    float dot = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float z = x[t * C + c] / rms[t];
        dot += dy[t * C + c] * z * gain[c];
    }
    sh[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float mean = sh[0] / C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float z = x[t * C + c] / rms[t];
        dx[t * C + c] = (dy[t * C + c] * gain[c] - z * mean) / rms[t];
        atomicAdd(&dgain[c], dy[t * C + c] * x[t * C + c] / rms[t]);
    }
}

// dst += src по n элементов.
__global__ void hg_add(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

}  // namespace

// ---------------------------------------------------------------------------
// Раскладки (элементы float32). p и dp - один формат:
//   conv_b_w[4Db] | conv_b_b[Db] | down_w[Db·Dm] | down_b[Dm] | phase[4Db] |
//   up_w[Dm·Db] | up_b[Db] | intra_w[4Db] | intra_b[Db] |
//   на слой: norm[Dm] | conv_w[4Dm] | conv_b[Dm] | gate_w[4Dm] | gate_b[Dm] |
//            a_logit[Dm] | out_w[Dm·Dm]
// ws (чекпойнты forward для backward):
//   hb[L·Db] | up[L·Db] | hm0[M·Db] | hm[M·Dm] | на слой:
//   xs[M·Dm] | v[M·Dm] | rms_v[M] | u_pre[M·Dm] | sg[M·Dm] | u_gated[M·Dm] |
//   h_all[M·Dm]
// wsb (scratch):
//   forward: g[M·Dm] | z_out[M·Dm];
//   backward: d_hm[M·Dm] | d_v[M·Dm] | d_y[M·Dm] | d_u[M·Dm] | d_g[M·Dm] |
//             d_up[L·Db] | d_tmp[M·Db] | d_hb[L·Db]
// ---------------------------------------------------------------------------

static int64_t hg_params_head(int64_t Db, int64_t Dm) {
    return 4 * Db + Db + Db * Dm + Dm + 4 * Db + Dm * Db + Db + 4 * Db + Db;
}

static int64_t hg_layer_params(int64_t Dm) {
    return 12 * Dm + Dm * Dm;
}

static int64_t hg_layer_ws(int64_t M, int64_t Dm) {
    return 6 * M * Dm + M;  // xs|v|rms_v|u_pre|sg|u_gated|h_all
}

static int64_t hg_wsb_floats(int64_t L, int64_t Db, int64_t Dm) {
    int64_t M = L / 4;
    return 5 * M * Dm + 2 * L * Db + M * Db;
}

int64_t fuga_cuda_hourglass_p_floats(int64_t Db, int64_t Dm, int64_t layers) {
    if (Db <= 0 || Dm <= 0 || layers < 0) return -1;
    return hg_params_head(Db, Dm) + layers * hg_layer_params(Dm);
}

int64_t fuga_cuda_hourglass_layer_off(int64_t Db, int64_t Dm, int64_t li) {
    return hg_params_head(Db, Dm) + li * hg_layer_params(Dm);
}

int64_t fuga_cuda_hourglass_ws_floats(int64_t L, int64_t Db, int64_t Dm, int64_t layers) {
    if (L <= 0 || Db <= 0 || Dm <= 0 || layers < 0 || L % 4 != 0) return -1;
    int64_t M = L / 4;
    return 2 * L * Db + M * Db + M * Dm + layers * hg_layer_ws(M, Dm)
           + hg_wsb_floats(L, Db, Dm);
}

static bool hg_check_args(int64_t x_off, int64_t p_off, int64_t ws_off, int64_t L,
                          int64_t Db, int64_t Dm, int64_t layers, int64_t extra_off) {
    if (!fuga_cuda_arena_ptr()) return false;
    if (L <= 0 || Db <= 0 || Dm <= 0 || layers < 0 || L % 4 != 0) return false;
    if (x_off < 0 || p_off < 0 || ws_off < 0 || extra_off < 0) return false;
    int64_t arena_bytes = fuga_cuda_arena_bytes();
    return x_off + L * Db * 4 <= arena_bytes &&
           p_off + fuga_cuda_hourglass_p_floats(Db, Dm, layers) * 4 <= arena_bytes &&
           ws_off + fuga_cuda_hourglass_ws_floats(L, Db, Dm, layers) * 4 <= arena_bytes &&
           extra_off + L * Db * 4 <= arena_bytes;
}

static int hg_forward_impl(int64_t x_off, int64_t p_off, int64_t ws_off,
                           int64_t L, int64_t Db, int64_t Dm,
                           int64_t layers, int64_t out_off, const int *starts_arena) {
    if (!hg_check_args(x_off, p_off, ws_off, L, Db, Dm, layers, out_off)) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *arena = fuga_cuda_arena_ptr();
    const float *x = arena + x_off / 4;
    const float *p = arena + p_off / 4;
    float *ws = arena + ws_off / 4;
    float *out = arena + out_off / 4;

    const int Ll = (int)L, Dbl = (int)Db, Dml = (int)Dm, M = Ll / 4, P = 4;
    const int thr = 256;
    const float eps = 1e-6f;
    const int nb = (Ll * Dbl + thr - 1) / thr;  // блоков для [L, Db]
    const int nm = (M * Dml + thr - 1) / thr;   // блоков для [M, Dm]

    const float *conv_b_w = p;
    const float *conv_b_b = conv_b_w + 4 * Dbl;
    const float *down_w = conv_b_b + Dbl;
    const float *down_b = down_w + Dbl * Dml;
    const float *phase = down_b + Dml;
    const float *up_w = phase + 4 * Dbl;
    const float *up_b = up_w + Dml * Dbl;
    const float *intra_w = up_b + Dbl;
    const float *intra_b = intra_w + 4 * Dbl;

    float *hb = ws;
    float *up = hb + Ll * Dbl;
    float *hm0 = up + Ll * Dbl;
    float *hm = hm0 + M * Dbl;
    float *lay = hm + M * Dml;
    float *wsb = lay + layers * hg_layer_ws(M, Dml);
    float *g_scratch = wsb;            // forward: g
    float *z_scratch = wsb + M * Dml;  // forward: выход out_w GEMM

    hg_conv_fwd<<<nb, thr>>>(x, conv_b_w, conv_b_b, hb, Ll, Dbl, P);
    if (starts_arena) {
        hg_seg_mean<<<(M * Dbl + thr - 1) / thr, thr>>>(hb, starts_arena, hm0,
                                                       M, Ll, Dbl);
    } else {
        hg_downsample<<<(M * Dbl + thr - 1) / thr, thr>>>(hb, hm0, M, Dbl, P);
    }
    hg_gemm_bias<<<nm, thr>>>(hm0, down_w, down_b, hm, M, Dbl, Dml);

    for (int li = 0; li < layers; ++li) {
        const float *lp = p + fuga_cuda_hourglass_layer_off(Db, Dm, li);
        const float *lnorm = lp;
        const float *lconv_w = lnorm + Dml;
        const float *lconv_b = lconv_w + 4 * Dml;
        const float *lgate_w = lconv_b + Dml;
        const float *lgate_b = lgate_w + 4 * Dml;
        const float *la_logit = lgate_b + Dml;
        const float *lout_w = la_logit + Dml;

        float *l = lay + li * hg_layer_ws(M, Dml);
        float *xs = l;
        float *v = xs + M * Dml;
        float *rms_v = v + M * Dml;
        float *u_pre = rms_v + M;
        float *sg = u_pre + M * Dml;
        float *u_gated = sg + M * Dml;
        float *h_all = u_gated + M * Dml;

        cudaMemcpy(xs, hm, (size_t)M * Dml * 4, cudaMemcpyDeviceToDevice);
        hg_rmsnorm_fwd<<<M, thr, thr * 4>>>(hm, lnorm, v, rms_v, M, Dml, eps);
        hg_conv_fwd<<<nm, thr>>>(v, lconv_w, lconv_b, u_pre, M, Dml, P);
        hg_conv_fwd<<<nm, thr>>>(v, lgate_w, lgate_b, g_scratch, M, Dml, P);
        hg_gate_fwd<<<nm, thr>>>(u_pre, g_scratch, sg, u_gated, M * Dml);
        hg_ssm_fwd<<<(Dml + thr - 1) / thr, thr>>>(u_gated, la_logit, h_all, M, Dml);
        hg_gemm_bias<<<nm, thr>>>(h_all, lout_w, nullptr, z_scratch, M, Dml, Dml);
        hg_add<<<nm, thr>>>(hm, z_scratch, M * Dml);
    }

    float *tmp = wsb + 5 * M * Dml;  // backward: d_tmp [M·Db]
    hg_gemm_bias<<<(M * Dbl + thr - 1) / thr, thr>>>(hm, up_w, up_b, tmp, M, Dml, Dbl);
    if (starts_arena) {
        hg_seg_repeat_phase<<<nb, thr>>>(tmp, starts_arena, phase, up, M, Ll, Dbl, P);
    } else {
        hg_repeat_phase<<<nb, thr>>>(tmp, phase, up, Ll, Dbl, P);
    }
    hg_conv_fwd<<<nb, thr>>>(up, intra_w, intra_b, out, Ll, Dbl, P);
    hg_add<<<nb, thr>>>(out, hb, Ll * Dbl);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_hourglass_forward_arena(int64_t x_off, int64_t p_off, int64_t ws_off,
                                     int64_t L, int64_t Db, int64_t Dm,
                                     int64_t layers, int64_t out_off) {
    return hg_forward_impl(x_off, p_off, ws_off, L, Db, Dm, layers, out_off, nullptr);
}

// SpaceByte: starts [M] int32 лежит в арене по starts_off (M = L/4 чанков).
int fuga_cuda_hourglass_forward_spacebyte_arena(int64_t x_off, int64_t p_off,
                                               int64_t ws_off, int64_t starts_off,
                                               int64_t L, int64_t Db, int64_t Dm,
                                               int64_t layers, int64_t out_off) {
    if (starts_off < 0 || starts_off + (L / 4) * 4 > fuga_cuda_arena_bytes()) {
        return FUGA_CUDA_BAD_ARG;
    }
    const int *starts = (const int *)(fuga_cuda_arena_ptr() + starts_off / 4);
    return hg_forward_impl(x_off, p_off, ws_off, L, Db, Dm, layers, out_off, starts);
}

static int hg_backward_impl(int64_t x_off, int64_t p_off, int64_t ws_off,
                            int64_t dy_off, int64_t dp_off, int64_t dx_off,
                            int64_t L, int64_t Db, int64_t Dm,
                            int64_t layers, const int *starts_arena) {
    if (!hg_check_args(x_off, p_off, ws_off, L, Db, Dm, layers, dy_off)) {
        return FUGA_CUDA_BAD_ARG;
    }
    if (dp_off < 0 || dx_off < 0 ||
        dp_off + fuga_cuda_hourglass_p_floats(Db, Dm, layers) * 4 > fuga_cuda_arena_bytes() ||
        dx_off + L * Db * 4 > fuga_cuda_arena_bytes()) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *arena = fuga_cuda_arena_ptr();
    const float *x = arena + x_off / 4;
    const float *p = arena + p_off / 4;
    float *ws = arena + ws_off / 4;
    const float *dy = arena + dy_off / 4;
    float *dp = arena + dp_off / 4;
    float *dx = arena + dx_off / 4;

    const int Ll = (int)L, Dbl = (int)Db, Dml = (int)Dm, M = Ll / 4, P = 4;
    const int thr = 256;
    const int nb = (Ll * Dbl + thr - 1) / thr;
    const int nm = (M * Dml + thr - 1) / thr;

    const float *conv_b_w = p;
    const float *down_w = p + 4 * Dbl + Dbl;
    const float *phase = down_w + Dbl * Dml + Dml;
    const float *up_w = phase + 4 * Dbl;
    const float *intra_w = up_w + Dml * Dbl + Dbl;

    float *d_conv_b_w = dp;
    float *d_down_w = dp + 4 * Dbl + Dbl;
    float *d_phase = d_down_w + Dbl * Dml + Dml;
    float *d_up_w = d_phase + 4 * Dbl;
    float *d_intra_w = d_up_w + Dml * Dbl + Dbl;

    const float *hb = ws;
    const float *up = hb + Ll * Dbl;
    const float *hm0 = up + Ll * Dbl;
    const float *hm = hm0 + M * Dbl;
    const float *lay = hm + M * Dml;
    float *wsb = (float *)lay + layers * hg_layer_ws(M, Dml);
    float *d_hm = wsb;
    float *d_v = d_hm + M * Dml;
    float *d_y = d_v + M * Dml;
    float *d_u = d_y + M * Dml;
    float *d_g = d_u + M * Dml;
    float *d_up = d_g + M * Dml;
    float *d_tmp = d_up + Ll * Dbl;
    float *d_hb = d_tmp + M * Db;

    cudaMemset(dp, 0, (size_t)fuga_cuda_hourglass_p_floats(Db, Dm, layers) * 4);
    cudaMemset(dx, 0, (size_t)Ll * Dbl * 4);
    cudaMemset(d_hm, 0, (size_t)M * Dml * 4);
    cudaMemset(d_up, 0, (size_t)Ll * Dbl * 4);
    cudaMemset(d_tmp, 0, (size_t)M * Db * 4);
    cudaMemset(d_hb, 0, (size_t)Ll * Dbl * 4);

    // 1) out = intra_conv(up) + hb
    hg_conv_bwd<<<nb, thr>>>(dy, up, intra_w, d_up, d_intra_w, d_intra_w + 4 * Dbl,
                            Ll, Dbl, P);
    cudaMemcpy(d_hb, dy, (size_t)Ll * Dbl * 4, cudaMemcpyDeviceToDevice);

    // 2) up = repeat_phase(tmp, phase)
    if (starts_arena) {
        hg_seg_repeat_phase_bwd<<<nb, thr>>>(d_up, starts_arena, d_tmp, d_phase,
                                             M, Ll, Dbl, P);
    } else {
        hg_repeat_phase_bwd<<<nb, thr>>>(d_up, d_tmp, d_phase, Ll, Dbl, P);
    }

    // 3) tmp = hm·up_w + up_b
    hg_gemm_dA<<<nm, thr>>>(d_tmp, up_w, d_hm, M, Dml, Dbl);
    hg_gemm_dB<<<(M * Dbl + thr - 1) / thr, thr>>>(hm, d_tmp, d_up_w, d_up_w + Dml * Dbl,
                                                  M, Dml, Dbl);

    // 4) слои в обратном порядке: hm_out = hm_in + ssm(gate(conv(rms(hm_in))))·out_w
    for (int li = (int)layers - 1; li >= 0; --li) {
        const float *lp = p + fuga_cuda_hourglass_layer_off(Db, Dm, li);
        const float *lnorm = lp;
        const float *lconv_w = lnorm + Dml;
        const float *lconv_b = lconv_w + 4 * Dml;
        const float *lgate_w = lconv_b + Dml;
        const float *la_logit = lgate_w + 4 * Dml + Dml;
        const float *lout_w = la_logit + Dml;

        float *d_lp = dp + fuga_cuda_hourglass_layer_off(Db, Dm, li);
        float *d_norm = d_lp;
        float *d_conv_w = d_norm + Dml;
        float *d_conv_b = d_conv_w + 4 * Dml;
        float *d_gate_w = d_conv_b + Dml;
        float *d_gate_b = d_gate_w + 4 * Dml;
        float *d_a_logit = d_gate_b + Dml;
        float *d_out_w = d_a_logit + Dml;

        const float *l = lay + li * hg_layer_ws(M, Dml);
        const float *xs = l;
        const float *v = xs + M * Dml;
        const float *rms_v = v + M * Dml;
        const float *u_pre = rms_v + M;
        const float *sg = u_pre + M * Dml;
        const float *u_gated = sg + M * Dml;
        const float *h_all = u_gated + M * Dml;

        // z = h_all·out_w
        cudaMemset(d_y, 0, (size_t)M * Dml * 4);
        hg_gemm_dA<<<nm, thr>>>(d_hm, lout_w, d_y, M, Dml, Dml);
        hg_gemm_dB<<<nm, thr>>>(h_all, d_hm, d_out_w, nullptr, M, Dml, Dml);
        // скан
        cudaMemset(d_u, 0, (size_t)M * Dml * 4);
        hg_ssm_bwd<<<(Dml + thr - 1) / thr, thr>>>(d_y, u_gated, la_logit, h_all,
                                                  d_u, d_a_logit, M, Dml);
        // gate: d_y = du_pre, d_g
        cudaMemset(d_g, 0, (size_t)M * Dml * 4);
        hg_gate_bwd<<<nm, thr>>>(d_u, u_pre, sg, d_y, d_g, M * Dml);
        // свёртки u и gate от входа v
        cudaMemset(d_v, 0, (size_t)M * Dml * 4);
        hg_conv_bwd<<<nm, thr>>>(d_y, v, lconv_w, d_v, d_conv_w, d_conv_b, M, Dml, P);
        hg_conv_bwd<<<nm, thr>>>(d_g, v, lgate_w, d_v, d_gate_w, d_gate_b, M, Dml, P);
        // RMSNorm backward -> d_y; плюс прямой остаток d_hm
        cudaMemset(d_y, 0, (size_t)M * Dml * 4);
        hg_rmsnorm_bwd<<<M, thr, thr * 4>>>(d_v, xs, lnorm, rms_v, d_y, d_norm, M, Dml);
        hg_add<<<nm, thr>>>(d_hm, d_y, M * Dml);
    }

    // 5) hm = hm0·down_w + down_b
    cudaMemset(d_tmp, 0, (size_t)M * Db * 4);
    hg_gemm_dA<<<(M * Dbl + thr - 1) / thr, thr>>>(d_hm, down_w, d_tmp, M, Dbl, Dml);
    hg_gemm_dB<<<(M * Dbl + thr - 1) / thr, thr>>>(hm0, d_hm, d_down_w,
                                                  d_down_w + Dbl * Dml, M, Dbl, Dml);
    // 6) hm0 = hb[::4] (или сегментное среднее)
    if (starts_arena) {
        hg_seg_mean_bwd<<<(M * Dbl + thr - 1) / thr, thr>>>(d_tmp, starts_arena, d_hb,
                                                           M, Ll, Dbl);
    } else {
        hg_downsample_bwd<<<(M * Dbl + thr - 1) / thr, thr>>>(d_tmp, d_hb, M, Dbl, P);
    }
    // 7) hb = conv(x)
    hg_conv_bwd<<<nb, thr>>>(d_hb, x, conv_b_w, dx, d_conv_b_w, d_conv_b_w + 4 * Dbl,
                            Ll, Dbl, P);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_hourglass_backward_arena(int64_t x_off, int64_t p_off, int64_t ws_off,
                                      int64_t dy_off, int64_t dp_off, int64_t dx_off,
                                      int64_t L, int64_t Db, int64_t Dm,
                                      int64_t layers) {
    return hg_backward_impl(x_off, p_off, ws_off, dy_off, dp_off, dx_off,
                            L, Db, Dm, layers, nullptr);
}

int fuga_cuda_hourglass_backward_spacebyte_arena(int64_t x_off, int64_t p_off,
                                                int64_t ws_off, int64_t starts_off,
                                                int64_t dy_off, int64_t dp_off,
                                                int64_t dx_off, int64_t L,
                                                int64_t Db, int64_t Dm,
                                                int64_t layers) {
    if (starts_off < 0 || starts_off + (L / 4) * 4 > fuga_cuda_arena_bytes()) {
        return FUGA_CUDA_BAD_ARG;
    }
    const int *starts = (const int *)(fuga_cuda_arena_ptr() + starts_off / 4);
    return hg_backward_impl(x_off, p_off, ws_off, dy_off, dp_off, dx_off,
                            L, Db, Dm, layers, starts);
}
