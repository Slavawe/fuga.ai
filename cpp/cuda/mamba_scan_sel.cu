// Селективный SSM (Стадия 9): B, C и dt зависят от токена t, как в Mamba.
//   A[d,s] = -exp(a[d,s])   (постоянна по t)
//   dt[t,d] = softplus(delta[t,d])          (прямая проекция dt_proj)
//   h_t[s] = h_{t-1}[s] + dt_t*(A[s]*h_{t-1}[s] + B[t,s]*x_t[d])
//   y_t[d] = sum_s C[t,s]*h_t[s]
// d_model D - канал, S - d_state, B - батч.
//
// Поток на (батч, канал d); B/C/delta читаются по t - они общие для всех d,
// поэтому лежат в кэше. Форвард и обратный проход - в этом файле, чтобы
// градиенты проверялись против конечных разностей как единое целое.
#include <cuda_runtime.h>

#define MAX_STATE 32

template <int S>
__global__ void sel_forward_kernel(const float *x, const float *a,
                                  const float *b_tok, const float *c_tok,
                                  const float *delta_tok, float *h_out, float *y,
                                  int B, int L, int D) {
    // Поток на (батч, канал d). Состояние h и A - в shared-памяти блока:
    // индексация hh[d_local*S + s] однозначна, без регистровых массивов
    // переменного индекса при #pragma unroll.
    extern __shared__ float sh[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x;
    if (idx >= B * D) return;
    int bi = idx / D, d = idx % D;
    float *hh = sh + lane * S;
    float *AA = sh + blockDim.x * S + lane * S;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        hh[s] = h_out[(bi * D + d) * S + s];
        AA[s] = -expf(a[d * S + s]);
    }
    for (int t = 0; t < L; ++t) {
        float dt = log1pf(expf(delta_tok[t * D + d]));
        float xt = x[(bi * L + t) * D + d];
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            hh[s] = hh[s] + dt * (AA[s] * hh[s] + b_tok[t * S + s] * xt);
            acc += c_tok[t * S + s] * hh[s];
        }
        y[(bi * L + t) * D + d] = acc;
    }
#pragma unroll
    for (int s = 0; s < S; ++s) h_out[(bi * D + d) * S + s] = hh[s];
}

// Форвард с сохранением h_{t-1} по позициям: backward читает ckpt[t] как
// состояние ДО обновления на шаге t.
template <int S>
__global__ void sel_forward_ckpt_kernel(const float *x, const float *a,
                                       const float *b_tok, const float *c_tok,
                                       const float *delta_tok, float *h_out, float *y,
                                       float *ckpt, int B, int L, int D) {
    extern __shared__ float sh[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x;
    if (idx >= B * D) return;
    int bi = idx / D, d = idx % D;
    float *hh = sh + lane * S;
    float *AA = sh + blockDim.x * S + lane * S;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        hh[s] = h_out[(bi * D + d) * S + s];
        AA[s] = -expf(a[d * S + s]);
    }
    for (int t = 0; t < L; ++t) {
        float dt = log1pf(expf(delta_tok[t * D + d]));
        float xt = x[(bi * L + t) * D + d];
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            ckpt[((size_t)bi * L + t) * D * S + (size_t)d * S + s] = hh[s];
            hh[s] = hh[s] + dt * (AA[s] * hh[s] + b_tok[t * S + s] * xt);
            acc += c_tok[t * S + s] * hh[s];
        }
        y[(bi * L + t) * D + d] = acc;
    }
#pragma unroll
    for (int s = 0; s < S; ++s) h_out[(bi * D + d) * S + s] = hh[s];
}

extern "C" int mamba_sel_forward_ckpt_cuda(const float *x, const float *a,
                                          const float *b_tok, const float *c_tok,
                                          const float *delta_tok, float *h_out, float *y,
                                          float *ckpt, int B, int L, int D, int S) {
    if (B <= 0 || L <= 0 || D <= 0 || S <= 0 || S > MAX_STATE) return -1;
    int threads = 128;
    if (S == 16) {
        sel_forward_ckpt_kernel<16><<<(B * D + threads - 1) / threads, threads,
                                      2 * threads * 16 * 4>>>(
            x, a, b_tok, c_tok, delta_tok, h_out, y, ckpt, B, L, D);
    } else if (S == 8) {
        sel_forward_ckpt_kernel<8><<<(B * D + threads - 1) / threads, threads,
                                     2 * threads * 8 * 4>>>(
            x, a, b_tok, c_tok, delta_tok, h_out, y, ckpt, B, L, D);
    } else {
        return -1;
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2;
}

extern "C" int mamba_sel_forward_cuda(const float *x, const float *a,
                                     const float *b_tok, const float *c_tok,
                                     const float *delta_tok, float *h_out, float *y,
                                     int B, int L, int D, int S) {
    if (B <= 0 || L <= 0 || D <= 0 || S <= 0 || S > MAX_STATE) return -1;
    int threads = 128;
    if (S == 16) {
        sel_forward_kernel<16><<<(B * D + threads - 1) / threads, threads,
                                 2 * threads * 16 * 4>>>(
            x, a, b_tok, c_tok, delta_tok, h_out, y, B, L, D);
    } else if (S == 8) {
        sel_forward_kernel<8><<<(B * D + threads - 1) / threads, threads,
                                2 * threads * 8 * 4>>>(
            x, a, b_tok, c_tok, delta_tok, h_out, y, B, L, D);
    } else {
        return -1;
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2;
}

// Обратный проход: один поток на (батч, канал d).
//   dh_t = dy_t*C_t + dh_{t+1}*(1 + dt_t*A)
//   dB[t,s] += dh_t[s]*dt_t*x_t        (B и C - по токенам: без агрегации по d)
//   dC[t,s] += dy_t*h_t[s]
//   dx_t   = Σ_s dh_t[s]*dt_t*B[t,s]
//   ddt_t  = Σ_s dh_t[s]*(A*h_{t-1} + B*x_t);  ddelta = ddt*softplus'(delta)
//   da[d,s] = Σ_t dh_t[s]*dt_t*h_{t-1}[s] * A[d,s]
template <int S>
__global__ void sel_backward_kernel(const float *x, const float *a,
                                    const float *b_tok, const float *c_tok,
                                    const float *delta_tok, const float *dy,
                                    const float *ckpt,
                                    float *dx, float *da, float *db_tok, float *dc_tok,
                                    float *ddelta_tok, int B, int L, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int bi = idx / D, d = idx % D;
    float A[S];
#pragma unroll
    for (int s = 0; s < S; ++s) A[s] = -expf(a[d * S + s]);
    float dh[S];
#pragma unroll
    for (int s = 0; s < S; ++s) dh[s] = 0.0f;
    float da_acc[S];
#pragma unroll
    for (int s = 0; s < S; ++s) da_acc[s] = 0.0f;
    for (int t = L - 1; t >= 0; t--) {
        float dt = log1pf(expf(delta_tok[t * D + d]));
        float sp = 1.0f / (1.0f + expf(-delta_tok[t * D + d]));  // softplus'
        float xt = x[(bi * L + t) * D + d];
        float dyt = dy[(bi * L + t) * D + d];
        float ddt = 0.0f;
        float dx_acc = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float hprev = ckpt[(bi * L + t) * D * S + d * S + s];
            float coef = 1.0f + dt * A[s];
            float bs = b_tok[t * S + s];
            // dh_t сначала обновляем, затем используем (проверено FD на 9.1)
            dh[s] = dyt * c_tok[t * S + s] + coef * dh[s];
            float hcur = hprev + dt * (A[s] * hprev + bs * xt);
            // D потоков (по каналам) пишут в общий db/dc[t,s] - нужен atomicAdd
            atomicAdd(&db_tok[t * S + s], dh[s] * dt * xt);
            atomicAdd(&dc_tok[t * S + s], dyt * hcur);
            da_acc[s] += dh[s] * dt * hprev;
            ddt += dh[s] * (A[s] * hprev + bs * xt);
            dx_acc += dh[s] * dt * bs;
        }
        dx[(bi * L + t) * D + d] = dx_acc;
        ddelta_tok[t * D + d] = ddt * sp;
    }
#pragma unroll
    for (int s = 0; s < S; ++s) da[d * S + s] = da_acc[s] * A[s];
}

extern "C" int mamba_sel_backward_cuda(const float *x, const float *a,
                                      const float *b_tok, const float *c_tok,
                                      const float *delta_tok, const float *dy,
                                      const float *ckpt,
                                      float *dx, float *da, float *db_tok, float *dc_tok,
                                      float *ddelta_tok, int B, int L, int D, int S) {
    if (B <= 0 || L <= 0 || D <= 0 || S <= 0 || S > MAX_STATE) return -1;
    int threads = 128;
    if (S == 16) {
        sel_backward_kernel<16><<<(B * D + threads - 1) / threads, threads>>>(
            x, a, b_tok, c_tok, delta_tok, dy, ckpt, dx, da, db_tok, dc_tok, ddelta_tok, B, L, D);
    } else if (S == 8) {
        sel_backward_kernel<8><<<(B * D + threads - 1) / threads, threads>>>(
            x, a, b_tok, c_tok, delta_tok, dy, ckpt, dx, da, db_tok, dc_tok, ddelta_tok, B, L, D);
    } else {
        return -1;
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2;
}
