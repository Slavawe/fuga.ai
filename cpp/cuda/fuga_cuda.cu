// fuga_cuda.cu: резидентная арена VRAM и первые ядра Стадии 7 (sm_75).
#include "fuga_cuda.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

// cuBLAS не должен молча печатать в stderr: любой не-SUCCESS -> код ошибки ABI.
#define CUBLAS_CHECK(expr)                                                  \
    do {                                                                    \
        cublasStatus_t _cublas_st = (expr);                                  \
        if (_cublas_st != CUBLAS_STATUS_SUCCESS) return FUGA_CUDA_CUDA_ERR;  \
    } while (0)

namespace {

float *g_arena = nullptr;
int64_t g_arena_bytes = 0;
cublasHandle_t g_blas = nullptr;
bool g_ready = false;
// Счётчик выделений памяти в шагах: если шаг не аллоцирует, инвариант
// "один cudaMalloc при init" доказывается без опоры на cuMemGetInfo.
int64_t g_step_alloc_calls = 0;

__global__ void kan_forward_kernel(const float *x, const float *w, float *tbuf,
                                  float *out, int in_f, int out_f, int dg1) {
    // базис: один блок на in_f, поток - i
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in_f) {
        float xn = tanhf(x[i]);
        int base = i * dg1;
        tbuf[base] = 1.0f;
        if (dg1 > 1) tbuf[base + 1] = xn;
        for (int k = 1; k < dg1 - 1; ++k) {
            tbuf[base + k + 1] = 2.0f * xn * tbuf[base + k] - tbuf[base + k - 1];
        }
    }
    __syncthreads();
    // out[o] = Σ_i Σ_k w[o,i,k]·t[i,k] - порядок i,k как в Rust
    int o = blockIdx.y * blockDim.y + threadIdx.y;
    if (o < out_f) {
        float acc = 0.0f;
        int out_off = o * in_f * dg1;
        for (int ii = 0; ii < in_f; ++ii) {
            int in_off = ii * dg1;
            int w_off = out_off + in_off;
            for (int k = 0; k < dg1; ++k) acc += w[w_off + k] * tbuf[in_off + k];
        }
        out[o] = acc;
    }
}

__global__ void means_kernel(const float *z, float *means, int n, int d) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < d; j += blockDim.x * gridDim.x) {
        float m = 0.0f;
        for (int i = 0; i < n; ++i) m += z[i * d + j];
        means[j] = m / (float)n;
    }
}

__global__ void center_kernel(float *z, const float *means, int n, int d) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n * d; idx += blockDim.x * gridDim.x) {
        z[idx] -= means[idx % d];
    }
}

__global__ void scale_kernel(float *v, float factor, int len) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += blockDim.x * gridDim.x) {
        v[i] *= factor;
    }
}

// VICReg: stats (stds/brk/таргет) отдельным ядром от градиента - __syncthreads
// не синхронизирует блоки между собой.
__global__ void vicreg_stats_kernel(const float *z, const float *zt, const float *cov,
                                   float *means, float *stds, float *brk,
                                   float *tgt_means, float *tgt_stds, float *terms,
                                   int n, int d, float lam, float mu, float nu,
                                   float gamma, float eps) {
    float denom = (float)n - 1.0f;
    float var_loss = 0.0f;
    float std_sum = 0.0f;
    for (int j = 0; j < d; ++j) {
        float variance = 0.0f;
        for (int i = 0; i < n; ++i) {
            float diff = z[i * d + j] - means[j];
            variance += diff * diff;
        }
        float sd = sqrtf(variance / denom + eps);
        stds[j] = sd;
        std_sum += sd;
        var_loss += fmaxf(gamma - sd, 0.0f);
    }
    var_loss /= (float)d;
    // mean_std считается до перезаписи stds таргетом (как в Rust)
    float mean_std = std_sum / (float)d;
    // cov_loss = Σ_{j≠k} C_jk² / D: параллельно по парам j<k
    // cov_loss: порядок суммирования как в Rust (j, затем k) - иначе
    // atomicAdd даёт недетерминированную ошибку ~3e-4 на cov_hat
    float cov_loss = 0.0f;
    if (threadIdx.x == 0) {
        for (int j = 0; j < d; ++j) {
            for (int k = j + 1; k < d; ++k) {
                float c = cov[j * d + k];
                cov_loss += 2.0f * c * c;
            }
        }
        cov_loss /= (float)d;
    }
    float var_target = 0.0f;
    for (int j = 0; j < d; ++j) {
        float m = 0.0f;
        for (int i = 0; i < n; ++i) m += zt[i * d + j];
        m /= (float)n;
        tgt_means[j] = m;
        float variance = 0.0f;
        for (int i = 0; i < n; ++i) {
            float diff = zt[i * d + j] - m;
            variance += diff * diff;
        }
        float sd = sqrtf(variance / denom + eps);
        tgt_stds[j] = sd;
        var_target += fmaxf(gamma - sd, 0.0f);
    }
    var_target /= (float)d;
    // cov_target: члены посчитаны параллельно (terms), внешняя сумма - в
    // порядке Rust (j, затем k), поэтому результат побитово как в Rust
    float cov_target = 0.0f;
    for (int idx = threadIdx.x; idx < d * d; idx += blockDim.x) {
        int j = idx / d, k = idx % d;
        if (k <= j) continue;
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += (zt[i * d + j] - tgt_means[j]) * (zt[i * d + k] - tgt_means[k]);
        }
        terms[idx] = sum / denom;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 0; j < d; ++j) {
            for (int k = j + 1; k < d; ++k) {
                float c = terms[j * d + k];
                cov_target += 2.0f * c * c;
            }
        }
        cov_target /= (float)d;
    }
    float inv_loss = 0.0f;
    for (int i = 0; i < n * d; ++i) {
        float diff = z[i] - zt[i];
        inv_loss += diff * diff;
    }
    inv_loss /= fmaxf((float)n, 1.0f);
    if (threadIdx.x == 0) {
        brk[0] = lam * inv_loss + mu * (var_loss + var_target) + nu * (cov_loss + cov_target);
        brk[1] = inv_loss;
        brk[2] = var_loss;
        brk[3] = var_target;
        brk[4] = cov_loss;
        brk[5] = cov_target;
        brk[6] = mean_std;
    }
}

// Члены cov_target: каждый (j,k) - свой поток, внутренняя сумма по i в
// порядке Rust; внешняя сумма потом идёт последовательно в том же порядке.
__global__ void vicreg_cov_target_terms(const float *zt, const float *tgt_means,
                                        float *terms, int n, int d, float denom) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d * d) return;
    int j = idx / d, k = idx % d;
    if (k <= j) return;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += (zt[i * d + j] - tgt_means[j]) * (zt[i * d + k] - tgt_means[k]);
    }
    terms[idx] = sum / denom;
}

__global__ void vicreg_grad_kernel(const float *z, const float *zt, const float *cov,
                                   const float *means, const float *stds, float *grad,
                                   int n, int d, float lam, float mu, float nu,
                                   float gamma) {
    float denom = (float)n - 1.0f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n * d; idx += blockDim.x * gridDim.x) {
        int i = idx / d;
        int j = idx % d;
        float g = 0.0f;
        float diff = z[idx] - zt[idx];
        if (lam != 0.0f) g += lam * (2.0f / fmaxf((float)n, 1.0f)) * diff;
        if (mu != 0.0f && stds[j] < gamma) {
            float inv_std = 1.0f / (denom * fmaxf(stds[j], 1e-8f));
            g -= (mu / (float)d) * (z[idx] - means[j]) * inv_std;
        }
        if (nu != 0.0f) {
            float cov_scale = nu * 2.0f / ((float)d * denom);
            float cz = 0.0f;
            for (int k = 0; k < d; ++k) cz += cov[j * d + k] * (z[i * d + k] - means[k]);
            float centered_j = z[idx] - means[j];
            g += cov_scale * (cz - cov[j * d + j] * centered_j);
        }
        grad[idx] = g;
    }
}

// После градиента: means/stds <- статистика таргета (Rust перезаписывает их
// в var_cov_slice(zt)); в арене остаются значения, как после CPU-версии.
__global__ void vicreg_store_target_stats(float *means, float *stds,
                                          const float *tgt_means, const float *tgt_stds,
                                          int d) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < d; j += blockDim.x * gridDim.x) {
        means[j] = tgt_means[j];
        stds[j] = tgt_stds[j];
    }
}


// --- Полный шаг HybridCore в арене (Стадия 8.2) ---
// matvec как в Mojo: 8 полос SIMD + reduce_add - тот же порядок, что CPU
__global__ void matvec_simd_kernel(const float *m, const float *x, float *y, int d) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= d) return;
    int full = d - (d % 8);
    float lanes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float *row = m + (size_t)o * d;
    for (int i = 0; i < full; i += 8) {
        for (int l = 0; l < 8; ++l) lanes[l] += row[i + l] * x[i + l];
    }
    // reduce_add по дереву
    float s01 = lanes[0] + lanes[1], s23 = lanes[2] + lanes[3];
    float s45 = lanes[4] + lanes[5], s67 = lanes[6] + lanes[7];
    float acc = (s01 + s23) + (s45 + s67);
    float tail = 0.0f;
    for (int i = full; i < d; ++i) tail += row[i] * x[i];
    y[o] = acc + tail;
}

// apply_w: порядок i строго по возрастанию (как в Rust/HybridCore)
__global__ void apply_w_kernel(const float *m, const float *x, float *y, int d) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= d) return;
    const float *row = m + (size_t)o * d;
    float acc = 0.0f;
    for (int i = 0; i < d; ++i) acc += row[i] * x[i];
    y[o] = acc;
}

__global__ void l2_normalize_kernel(float *v, int d, float floor_v) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float acc = 0.0f;
    for (int i = 0; i < d; ++i) acc += v[i] * v[i];
    float norm = sqrtf(acc);
    if (norm < floor_v) norm = floor_v;
    for (int i = 0; i < d; ++i) v[i] /= norm;
}

// z_fused = normalize(z_ctx + beta*adapter(hv)): adapter как в Mojo
__global__ void fuse_kernel(const float *z_ctx, const unsigned long long *hv, int has_hv,
                            float beta, float *z_fused, float *adapter, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float v = z_ctx[i];
    if (beta > 0.0f && has_hv) {
        int chunk = 128 / d;
        if (chunk < 1) chunk = 1;
        int start = i * chunk;
        float total = 0.0f;
        if (start < 128) {
            int end = start + chunk;
            if (end > 128) end = 128;
            for (int c = start; c < end; ++c) {
                unsigned long long word = hv[c];
                for (int bit = 0; bit < 64; ++bit) {
                    total += ((word >> bit) & 1ULL) ? 1.0f : -1.0f;
                }
            }
            float n_chunk = (float)(end - start);
            adapter[i] = total / fmaxf(n_chunk * 64.0f, 1.0f);
        } else {
            adapter[i] = 0.0f;
        }
    } else {
        adapter[i] = 0.0f;
    }
    // z_fused пока = z_ctx; beta*adapter добавляется ПОСЛЕ нормализации adapter
    z_fused[i] = z_ctx[i];
}

// adapter нормализуется отдельно (adapt_hv в Mojo делает L2), затем
// z_fused = normalize(z_ctx + beta*adapter) - вторая нормализация.
__global__ void fuse_add_kernel(float *z_fused, const float *adapter, float beta, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) z_fused[i] += beta * adapter[i];
}

// w_local += lr_w * err ⊗ px; err = z_target − W·px
__global__ void w_update_kernel(const float *z_target, const float *w_pred, float *w_local,
                                const float *px, float lr_w, int d) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= d) return;
    float e = lr_w * (z_target[o] - w_pred[o]);
    float *row = w_local + (size_t)o * d;
    for (int i = 0; i < d; ++i) row[i] += e * px[i];
}

// kan_w[o,i,k] += lr_kan*err_kan[o]*nlms*T_k(px_i); KAN-часть VICReg-обновления
__global__ void kan_nlms_update_kernel(const float *px, const float *err, float *kan_w,
                                       float *tbuf, float lr, int d, int dg1) {
    // барьер до ранних выходов: все потоки блока должны дойти до __syncthreads
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < d) {
        float xn = tanhf(px[o]);
        int base = o * dg1;
        tbuf[base] = 1.0f;
        tbuf[base + 1] = xn;
        for (int k = 1; k < dg1 - 1; ++k) tbuf[base + k + 1] = 2.0f * xn * tbuf[base + k] - tbuf[base + k - 1];
    }
    __syncthreads();
    if (o >= d) return;
    float t2 = 0.0f;
    for (int i = 0; i < d * dg1; ++i) t2 += tbuf[i] * tbuf[i];
    float nl2 = 1.0f / fmaxf(t2, 1.0f);
    float sc = lr * err[o] * nl2;
    float *row = kan_w + (size_t)o * d * dg1;
    for (int i = 0; i < d; ++i) {
        int off = i * dg1;
        for (int k = 0; k < dg1; ++k) row[off + k] += sc * tbuf[off + k];
    }
}

// w_patch += lr · (z_target − w_patch·px) ⊗ px; errs[2] = |e|²
__global__ void patch_update_kernel(const float *z_ctx, const float *z_target,
                                    const float *p_owm, float *w_patch, float *px,
                                    float *err, float lr_patch, int d) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < d) {
        // px = P·z_ctx (порядок i как apply_w)
        float accp = 0.0f;
        const float *prow = p_owm + (size_t)o * d;
        for (int i = 0; i < d; ++i) accp += prow[i] * z_ctx[i];
        px[o] = accp;
    }
    __syncthreads();
    if (o >= d) return;
    float acc = 0.0f;
    const float *wrow = w_patch + (size_t)o * d;
    for (int i = 0; i < d; ++i) acc += wrow[i] * px[i];
    float e = z_target[o] - acc;
    err[o] = e;
    float ev = lr_patch * e;
    float *wrow_mut = w_patch + (size_t)o * d;
    for (int i = 0; i < d; ++i) wrow_mut[i] += ev * px[i];
}

__global__ void cap_kan_kernel(float *kan_w, int d, int dg1) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= d) return;
    float cap = 40.0f;
    float sq = 0.0f;
    float *row = kan_w + (size_t)o * d * dg1;
    for (int i = 0; i < d * dg1; ++i) sq += row[i] * row[i];
    float scale = sqrtf(cap / fmaxf(cap + sq, 1e-8f));
    if (fabsf(scale - 1.0f) > 1e-6f) {
        for (int i = 0; i < d * dg1; ++i) row[i] *= scale;
    }
}


// KAN forward по всей строке: порядок i,k строго возрастающий (как Rust)
// 1) базис T_k(x_i) - один блок на весь in_f: __syncthreads видит только
//    свой блок, поэтому t_buf нельзя строить параллельно в нескольких блоках
__global__ void kan_basis_kernel(const float *x, float *tbuf, int in_f, int dg1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in_f) {
        float xn = tanhf(x[i]);
        int base = i * dg1;
        tbuf[base] = 1.0f;
        if (dg1 > 1) tbuf[base + 1] = xn;
        for (int k = 1; k < dg1 - 1; ++k) tbuf[base + k + 1] = 2.0f * xn * tbuf[base + k] - tbuf[base + k - 1];
    }
}

// 2) out[o] = Σ_i Σ_k w[o,i,k]·T_k(x_i) - порядок i,k строго как в Rust
__global__ void kan_apply_kernel(const float *w, const float *tbuf, float *out,
                                 int in_f, int out_f, int dg1) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_f) return;
    float acc = 0.0f;
    int out_off = o * in_f * dg1;
    for (int ii = 0; ii < in_f; ++ii) {
        int in_off = ii * dg1;
        int w_off = out_off + in_off;
        for (int k = 0; k < dg1; ++k) acc += w[w_off + k] * tbuf[in_off + k];
    }
    out[o] = acc;
}

// ∇_W через VICReg: grow = Σ_a grad[a,o]·px_a; project OWM; w_local -= lr·grow
__global__ void vicreg_grow_kernel(const float *grad, const float *px_batch, float *grow,
                                   int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float acc = 0.0f;
    for (int a = 0; a < n; ++a) acc += grad[a * d + i] * px_batch[a * d + i];
    grow[i] = acc;
}

__global__ void w_sub_kernel(float *w_local, const float *grow, float lr, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d * d) return;
    int o = idx / d, i = idx % d;
    w_local[idx] -= lr * grow[i];
}


__global__ void err_sq_kernel(const float *target, const float *pred, float *err, float *out, int d) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float acc = 0.0f;
    for (int o = 0; o < d; ++o) {
        float e = target[o] - pred[o];
        err[o] = e;
        acc += e * e;
    }
    out[0] = acc;
}

__global__ void residual_kernel(const float *target, const float *pred, float *res, int d) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < d) res[o] = target[o] - pred[o];
}

__global__ void err_kan_kernel(const float *residual, const float *kan_out, float *err, float *out, int d) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float acc = 0.0f;
    for (int o = 0; o < d; ++o) {
        float e = residual[o] - kan_out[o];
        err[o] = e;
        acc += e * e;
    }
    out[0] = acc;
}

__global__ void z_hat_kernel(const float *w_pred, const float *kan_out, float *z_hat,
                             float alpha, int d) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < d) z_hat[o] = w_pred[o] + alpha * kan_out[o];
}

__global__ void batch_store_kernel(const float *z_hat, const float *z_target, const float *px,
                                   float *kan_batch, float *kan_tgt, float *px_batch,
                                   int slot, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) {
        kan_batch[slot * d + i] = z_hat[i];
        kan_tgt[slot * d + i] = z_target[i];
        px_batch[slot * d + i] = px[i];
    }
}

// GROW[o,i] = Σ_a grad[a,o]·px_batch[a,i]
__global__ void grow_matrix_kernel(const float *grad, const float *px_batch, float *grow,
                                   int n, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d * d) return;
    int o = idx / d, i = idx % d;
    float acc = 0.0f;
    for (int a = 0; a < n; ++a) acc += grad[a * d + o] * px_batch[a * d + i];
    grow[idx] = acc;
}

// PROJ[o,i] = Σ_k GROW[o,k]·P[k,i] - порядок k возрастающий (как project_row в Mojo)
__global__ void project_matrix_kernel(const float *grow, const float *p, float *proj, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d * d) return;
    int o = idx / d, i = idx % d;
    float acc = 0.0f;
    for (int k = 0; k < d; ++k) acc += grow[o * d + k] * p[k * d + i];
    proj[idx] = acc;
}

__global__ void w_sub_matrix_kernel(float *w_local, const float *proj, float lr, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d * d) return;
    w_local[idx] -= lr * proj[idx];
}

// ∇_KAN по одному вектору батча: Δw[o,i,k] = −lr·α·∇ẑ[o]·T_k·nlms
__global__ void kan_vicreg_update_kernel(const float *grad, float *kan_w,
                                        const float *tbuf, float lr_alpha, int d, int dg1) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= d) return;
    float t2 = 0.0f;
    for (int m = 0; m < d * dg1; ++m) t2 += tbuf[m] * tbuf[m];
    float nl2 = 1.0f / fmaxf(t2, 1.0f);
    float sc = -lr_alpha * grad[o] * nl2;
    float *row = kan_w + (size_t)o * d * dg1;
    for (int i2 = 0; i2 < d; ++i2) {
        int off = i2 * dg1;
        for (int k = 0; k < dg1; ++k) row[off + k] += sc * tbuf[off + k];
    }
}

// err_patch²: порядок o возрастающий (как Rust)
__global__ void patch_err_sq_kernel(const float *err, float *out, int d) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float acc = 0.0f;
    for (int o = 0; o < d; ++o) acc += err[o] * err[o];
    out[0] = acc;
}


// Байтовая голова: logits[256] = W (256×768) · ctx. Один блок на 256 потоков,
// каждый поток - один байт, редукция по 768 внутри потока.
__global__ void byte_head_forward_kernel(const float *ctx, const float *w, float *logits,
                                         int dim, int vocab) {
    int b = threadIdx.x;
    if (b >= vocab) return;
    const float *row = w + (size_t)b * dim;
    float acc = 0.0f;
    for (int i = 0; i < dim; ++i) acc += row[i] * ctx[i];
    logits[b] = acc;
}

// softmax CE по logits в одном блоке: loss -log p[target], grad_logits = p - onehot.
__global__ void byte_head_ce_kernel(float *logits, const float *target, float *loss,
                                    int vocab) {
    __shared__ float red[256];
    int b = threadIdx.x;
    int t = (int)target[0];
    float lt = (b < vocab) ? logits[t] : 0.0f;  // логит таргета до редукций
    // vocab ≤ 256: хвост red[vocab..255] обязан быть -inf, иначе max/сумма
    // захватывают неинициализированную разделяемую память
    red[b] = (b < vocab) ? logits[b] : -INFINITY;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (b < stride && red[b + stride] > red[b]) red[b] = red[b + stride];
        __syncthreads();
    }
    float mx = red[0];
    red[b] = (b < vocab) ? expf(logits[b] - mx) : 0.0f;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (b < stride) red[b] += red[b + stride];
        __syncthreads();
    }
    float z = red[0];
    if (b < vocab) {
        float p = expf(logits[b] - mx) / z;
        logits[b] = p - (b == t ? 1.0f : 0.0f);
    }
    if (b == 0) loss[0] = -(lt - mx - logf(z));
}

// AdamW по W: g = grad_logits[b]·ctx[i]; m,v - моменты; weight decay как в torch.
__global__ void byte_head_adamw_kernel(float *w, const float *grad_logits, const float *ctx,
                                       float *m1, float *m2, float lr, float beta1,
                                       float beta2, float eps, float wd, float bc1,
                                       float bc2, int dim, int vocab) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vocab * dim) return;
    int b = idx / dim, i = idx % dim;
    float g = grad_logits[b] * ctx[i];
    m1[idx] = beta1 * m1[idx] + (1.0f - beta1) * g;
    m2[idx] = beta2 * m2[idx] + (1.0f - beta2) * g * g;
    float mh = m1[idx] / bc1;
    float vh = m2[idx] / bc2;
    w[idx] -= lr * (mh / (sqrtf(vh) + eps) + wd * w[idx]);
}

__device__ float silu_f(float v) { return v / (1.0f + expf(-v)); }

// conv: out[t, ch] = Σ_j w[ch, j]·in[t - (dconv-1) + j, ch] (causal, depthwise)
__global__ void conv1d_causal_silu(const float *in, const float *w, float *out,
                                            int L, int C, int dconv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * C) return;
    int t = idx / C, ch = idx % C;
    float acc = 0.0f;
    for (int j = 0; j < dconv; ++j) {
        int tt = t - (dconv - 1) + j;
        if (tt >= 0) acc += w[ch * dconv + j] * in[tt * C + ch];
    }
    out[idx] = silu_f(acc);
}

// backward conv1d: d_in[t,ch] += Σ_j dw... ; dw[ch,j] = Σ_t d_out[t,ch]·in[t-(dconv-1)+j,ch]
__global__ void conv1d_backward(const float *d_out, const float *in,
                                          const float *out_pre_silu, const float *w,
                                          float *d_in, float *dw, int L, int C, int dconv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * C) return;
    int t = idx / C, ch = idx % C;
    // silu'(z) = sigmoid(z)·(1 + z·(1 - sigmoid(z)))
    float z = out_pre_silu[idx];
    float sg = 1.0f / (1.0f + expf(-z));
    float dpre = d_out[idx] * (sg * (1.0f + z * (1.0f - sg)));
    for (int j = 0; j < dconv; ++j) {
        int tt = t - (dconv - 1) + j;
        if (tt >= 0) {
            atomicAdd(&d_in[tt * C + ch], dpre * w[ch * dconv + j]);
            atomicAdd(&dw[ch * dconv + j], dpre * in[tt * C + ch]);
        }
    }
}

// z_pre = conv-сумма до silu (для производной silu)
__global__ void conv1d_raw(const float *in, const float *w, float *zpre,
                                     int L, int C, int dconv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * C) return;
    int t = idx / C, ch = idx % C;
    float acc = 0.0f;
    for (int j = 0; j < dconv; ++j) {
        int tt = t - (dconv - 1) + j;
        if (tt >= 0) acc += w[ch * dconv + j] * in[tt * C + ch];
    }
    zpre[idx] = acc;
}

// gate: y = ss * silu(u2); d_ss = dy*silu(u2); d_u2 = dy*ss*silu'(u2)
__global__ void gate_forward(const float *ss, const float *u2, float *y,
                                       float *silu_u2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = silu_f(u2[i]);
    silu_u2[i] = s;
    y[i] = ss[i] * s;
}

__global__ void gate_backward(const float *dy, const float *ss, const float *u2,
                                        const float *silu_u2, float *d_ss, float *d_u2,
                                        int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    d_ss[i] = dy[i] * silu_u2[i];
    float sg = 1.0f / (1.0f + expf(-u2[i]));
    float dsilu = sg * (1.0f + u2[i] * (1.0f - sg));
    d_u2[i] = dy[i] * ss[i] * dsilu;
}

// склейка/разбиение половин in_proj: u1 = u[0:di], u2 = u[di:2di]
// cm -> rm: C column-major (m строк, n столбцов, ld = rows) -> dst[t*n + o],
// где t - столбец (t < cols), o - строка. cm-индекс = o + t*ld.
__global__ void cm_to_rm(const float *src, float *dst, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    int t = idx / rows, o = idx % rows;   // idx = t*rows + o - как в cm
    dst[t * cols + o] = src[idx];
}

__global__ void silu_backward_kernel(const float *d_out, const float *z, float *d_z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sg = 1.0f / (1.0f + expf(-z[i]));
    d_z[i] = d_out[i] * (sg * (1.0f + z[i] * (1.0f - sg)));
}

__global__ void split_halves(const float *u, float *u1, float *u2, int L, int di) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * di) return;
    int t = idx / di, i = idx % di;
    u1[idx] = u[t * 2 * di + i];
    u2[idx] = u[t * 2 * di + di + i];
}

__global__ void join_halves(const float *d_u1, const float *d_u2, float *du,
                                      int L, int di) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * di) return;
    int t = idx / di, i = idx % di;
    du[t * 2 * di + i] = d_u1[idx];
    du[t * 2 * di + di + i] = d_u2[idx];
}


// RMSNorm по L позициям: строка t (blockIdx.x) - вектор длины d.
// y[t,i] = x[t,i] / rms_t * gain[i], rms_t = sqrt(mean(x_t²) + eps)
__global__ void rmsnorm_forward_kernel(const float *x, const float *gain, float *y,
                                      float *rms_out, int d, float eps) {
    int t = blockIdx.x;
    const float *xt = x + (size_t)t * d;
    float *yt = y + (size_t)t * d;
    __shared__ float sdata[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) acc += xt[i] * xt[i];
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float rms = sqrtf(sdata[0] / (float)d + eps);
    if (threadIdx.x == 0) rms_out[t] = rms;
    for (int i = threadIdx.x; i < d; i += blockDim.x) yt[i] = xt[i] / rms * gain[i];
}

// dy -> dx, dgain: dx = dy*gain/rms - x*(Σ dy*gain*x)/(d*rms³),
// dgain[i] += Σ_t dy[t,i]*x[t,i]/rms (atomicAdd по всем позициям).
__global__ void rmsnorm_backward_kernel(const float *dy, const float *x,
                                       const float *gain, const float *rms_in,
                                       float *dx, float *dgain, int d) {
    int t = blockIdx.x;
    const float *dyt = dy + (size_t)t * d;
    const float *xt = x + (size_t)t * d;
    float *dxt = dx + (size_t)t * d;
    float rms = rms_in[t];
    __shared__ float sdata[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) acc += dyt[i] * gain[i] * xt[i];
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float coef = sdata[0] / ((float)d * rms * rms * rms);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        dxt[i] = dyt[i] * gain[i] / rms - xt[i] * coef;
        atomicAdd(&dgain[i], dyt[i] * xt[i] / rms);
    }
}

__global__ void add_inplace_kernel(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// AdamW общего вида: m/v и веса по одному индексу, градиент уже в памяти.
__global__ void adamw_kernel(float *w, const float *grad, float *m1, float *m2,
                             float lr, float beta1, float beta2, float eps, float wd,
                             float bc1, float bc2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    m1[i] = beta1 * m1[i] + (1.0f - beta1) * g;
    m2[i] = beta2 * m2[i] + (1.0f - beta2) * g * g;
    float mh = m1[i] / bc1, vh = m2[i] / bc2;
    w[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * w[i]);
}

// Глобальная норма градиента: acc += Σ x² (double-аккумулятор в арене).
__global__ void norm2_kernel(const float *x, double *acc, int n) {
    __shared__ double sdata[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double v = (i < n) ? (double)x[i] : 0.0;
    sdata[threadIdx.x] = v * v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(acc, sdata[0]);
}

// scale = min(1, clip / max(||g||, 1e-12)) по накопленной норме.
__global__ void clip_scale_kernel(double *acc, float clip, float *scale) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double nrm = sqrt(*acc);
        *scale = (float)fmin(1.0, (double)clip / fmax(nrm, 1e-12));
    }
}

// x *= scale (клиппинг градиента на месте, без PCIe).
__global__ void grad_scale_kernel(float *x, const float *scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= *scale;
}

// d_ctx[i] = Σ_b grad_logits[b]·W[b,i] (grad_logits = p - onehot уже в logits[0:V])
__global__ void byte_head_dctx_kernel(const float *grad_logits, const float *w,
                                      float *dctx, int dim, int vocab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = 0.0f;
    for (int b = 0; b < vocab; ++b) acc += grad_logits[b] * w[b * dim + i];
    dctx[i] = acc;
}

}  // namespace

extern "C" {

int fuga_cuda_init(int64_t arena_bytes) {
    if (g_ready) {
        return arena_bytes == g_arena_bytes ? FUGA_CUDA_OK : FUGA_CUDA_BAD_ARG;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        return FUGA_CUDA_NO_GPU;
    }
    cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&g_arena), arena_bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[fuga_cuda] cudaMalloc(%lld): %s\n",
                     static_cast<long long>(arena_bytes), cudaGetErrorString(err));
        return FUGA_CUDA_CUDA_ERR;
    }
    cudaMemset(g_arena, 0, arena_bytes);
    if (cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS) {
        cudaFree(g_arena);
        g_arena = nullptr;
        return FUGA_CUDA_CUDA_ERR;
    }
    // ядра запускаются в дефолтном потоке: cuBLAS тоже в нём, без неявных sync
    cublasSetStream(g_blas, 0);
    g_arena_bytes = arena_bytes;
    g_ready = true;
    return FUGA_CUDA_OK;
}

int fuga_cuda_available(void) { return g_ready ? 1 : 0; }

// Арена для других TU (hourglass_block.cu): владелец остаётся здесь.
float *fuga_cuda_arena_ptr(void) { return g_ready ? g_arena : nullptr; }

int64_t fuga_cuda_step_alloc_calls(void) { return g_step_alloc_calls; }

int fuga_cuda_shutdown(void) {
    if (g_blas) {
        cublasDestroy(g_blas);
        g_blas = nullptr;
    }
    if (g_arena) {
        cudaFree(g_arena);
        g_arena = nullptr;
    }
    g_arena_bytes = 0;
    g_ready = false;
    return FUGA_CUDA_OK;
}

int64_t fuga_cuda_arena_bytes(void) { return g_arena_bytes; }

int fuga_cuda_mem_info(int64_t *free_bytes, int64_t *total_bytes) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return FUGA_CUDA_CUDA_ERR;
    if (free_bytes) *free_bytes = static_cast<int64_t>(free_b);
    if (total_bytes) *total_bytes = static_cast<int64_t>(total_b);
    return FUGA_CUDA_OK;
}

int fuga_cuda_upload(int64_t offset_bytes, const void *src, int64_t n_bytes) {
    if (!g_ready || offset_bytes < 0 || n_bytes < 0 || offset_bytes + n_bytes > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    return cudaMemcpy(reinterpret_cast<char *>(g_arena) + offset_bytes, src, n_bytes,
                      cudaMemcpyHostToDevice) == cudaSuccess
               ? FUGA_CUDA_OK
               : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_download(int64_t offset_bytes, void *dst, int64_t n_bytes) {
    if (!g_ready || offset_bytes < 0 || n_bytes < 0 || offset_bytes + n_bytes > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    return cudaMemcpy(dst, reinterpret_cast<char *>(g_arena) + offset_bytes, n_bytes,
                      cudaMemcpyDeviceToHost) == cudaSuccess
               ? FUGA_CUDA_OK
               : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_project_rows(const float *g_in, int64_t rows, int64_t dim,
                           const float *p, float *g_out) {
    // G_out = G_in · P: строки G_in (N×D) на P (D×D), row-major.
    if (!g_ready || rows <= 0 || dim <= 0) return FUGA_CUDA_BAD_ARG;
    float *d_g = nullptr, *d_p = nullptr, *d_out = nullptr;
    if (cudaMalloc(&d_g, rows * dim * 4) != cudaSuccess ||
        cudaMalloc(&d_p, dim * dim * 4) != cudaSuccess ||
        cudaMalloc(&d_out, rows * dim * 4) != cudaSuccess) {
        cudaFree(d_g); cudaFree(d_p); cudaFree(d_out);
        return FUGA_CUDA_CUDA_ERR;
    }
    cudaMemcpy(d_g, g_in, rows * dim * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p, p, dim * dim * 4, cudaMemcpyHostToDevice);
    const float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(dim), static_cast<int>(rows),
                static_cast<int>(dim), &alpha, d_p, static_cast<int>(dim), d_g,
                static_cast<int>(dim), &beta, d_out, static_cast<int>(dim));
    cudaMemcpy(g_out, d_out, rows * dim * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_g); cudaFree(d_p); cudaFree(d_out);
    return FUGA_CUDA_OK;
}

int fuga_cuda_project_rows_arena(int64_t g_in_off, int64_t rows, int64_t dim,
                                 int64_t p_off, int64_t g_out_off) {
    if (!g_ready || rows <= 0 || dim <= 0) return FUGA_CUDA_BAD_ARG;
    if (g_in_off < 0 || p_off < 0 || g_out_off < 0) return FUGA_CUDA_BAD_ARG;
    if (g_in_off + rows * dim * 4 > g_arena_bytes || g_out_off + rows * dim * 4 > g_arena_bytes ||
        p_off + dim * dim * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    const float alpha = 1.0f, beta = 0.0f;
    float *g_in = g_arena + g_in_off / 4;
    float *p = g_arena + p_off / 4;
    float *g_out = g_arena + g_out_off / 4;
    // G_out = G_in · P
    cublasStatus_t st = cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   static_cast<int>(dim), static_cast<int>(rows),
                                   static_cast<int>(dim), &alpha, p, static_cast<int>(dim),
                                   g_in, static_cast<int>(dim), &beta, g_out,
                                   static_cast<int>(dim));
    return st == CUBLAS_STATUS_SUCCESS ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_vicreg_arena(int64_t z_off, int64_t zt_off, int64_t cov_off,
                          int64_t means_off, int64_t stds_off, int64_t grad_off,
                          int64_t brk_off, int64_t zc_off, int64_t pair_off,
                          int64_t n, int64_t d, const float *fctrl) {
    if (!g_ready || n < 2 || d <= 0 || fctrl == nullptr) return FUGA_CUDA_BAD_ARG;
    if (z_off < 0 || zt_off < 0 || cov_off < 0 || means_off < 0 || stds_off < 0 ||
        grad_off < 0 || brk_off < 0) {
        return FUGA_CUDA_BAD_ARG;
    }
    if (z_off + n * d * 4 > g_arena_bytes || zt_off + n * d * 4 > g_arena_bytes ||
        cov_off + d * d * 4 > g_arena_bytes || means_off + d * 4 > g_arena_bytes ||
        stds_off + d * 4 > g_arena_bytes || grad_off + n * d * 4 > g_arena_bytes ||
        brk_off + 7 * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *z = g_arena + z_off / 4;
    float *zt = g_arena + zt_off / 4;
    float *cov = g_arena + cov_off / 4;
    float *means = g_arena + means_off / 4;
    float *stds = g_arena + stds_off / 4;
    float *grad = g_arena + grad_off / 4;
    float *brk = g_arena + brk_off / 4;
    // cov_hat = (Ẑᵀ·Ẑ)/(n-1): центрировать Ẑ в scratch zc (не пересекается с p!)
    if (zc_off + n * d * 4 > g_arena_bytes || pair_off + d * d * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *zc = g_arena + zc_off / 4;
    float *terms = g_arena + pair_off / 4;
    // means для центрирования считаем на CPU-стороне? нет: копируем Ẑ, вычитаем means ядром
    cudaMemcpyAsync(zc, z, n * d * 4, cudaMemcpyDeviceToDevice);
    // means временно в means (поток 0 ядром), затем центр
    int threads = 256;
    int blocks = (int)((d + threads - 1) / threads);
    // центрирование zc = Ẑ - means (means_kernel, затем center_kernel)
    means_kernel<<<blocks, threads>>>(z, means, (int)n, (int)d);
    center_kernel<<<blocks, threads>>>(zc, means, (int)n, (int)d);
    const float alpha = 1.0f, beta = 0.0f;
    // cov = (Ẑᵀ·Ẑ)/(n-1): Rust считает Σ/(n-1), поэтому масштабируем матрицу
    cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(d), static_cast<int>(d),
                static_cast<int>(n), &alpha, zc, static_cast<int>(d), zc,
                static_cast<int>(d), &beta, cov, static_cast<int>(d));
    scale_kernel<<<blocks, threads>>>(cov, 1.0f / ((float)n - 1.0f), (int)(d * d));
    // cublasSgemm работает в потоке handle, а ядра - в дефолтном: без
    // синхронизации vicreg_kernel может прочитать ещё не готовую cov
    cudaStreamSynchronize(0);
    blocks = (int)((n * d + threads - 1) / threads);
    // отдельные ядра: __syncthreads не синхронизирует блоки между собой
    vicreg_stats_kernel<<<1, threads>>>(z, zt, cov, means, stds, brk, zc, zc + d, terms,
                                       (int)n, (int)d, fctrl[0], fctrl[1], fctrl[2],
                                       fctrl[3], fctrl[4]);
    vicreg_grad_kernel<<<blocks, threads>>>(z, zt, cov, means, stds, grad,
                                           (int)n, (int)d, fctrl[0], fctrl[1],
                                           fctrl[2], fctrl[3]);
    vicreg_store_target_stats<<<blocks, threads>>>(means, stds, zc, zc + d, (int)d);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

// FP64-консолидация OWM целиком на device: p64 <- p, ap = P·a,
// G = A·APᵀ + εI (k×k), ginv = G⁻¹ (Гаусс-Жордан, вырожденный пивот - continue),
// ginv_ap = ginv·ap, P64 -= Σ apᵢᵀ·ginv_apᵢ, p <- p64.
__global__ void owm_p_to_f64(const float *p, double *p64, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d * d) p64[i] = (double)p[i];
}

__global__ void owm_ap_kernel(const double *p64, const float *a, double *ap, int k, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < k * d) {
        int i = idx / d, o = idx % d;
        double acc = 0.0;
        for (int j = 0; j < d; ++j) acc += p64[o * d + j] * (double)a[i * d + j];
        ap[idx] = acc;
    }
}

__global__ void owm_ginv_kernel(const double *ap, const float *a, double *g,
                               double *ginv, int k, int d, double eps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            double dot = 0.0;
            for (int col = 0; col < d; ++col) dot += ap[i * d + col] * (double)a[j * d + col];
            g[i * k + j] = dot;
        }
        g[i * k + i] += eps;
    }
    for (int i = 0; i < k * k; ++i) ginv[i] = 0.0;
    for (int i = 0; i < k; ++i) ginv[i * k + i] = 1.0;
    for (int col = 0; col < k; ++col) {
        int pivot_row = col;
        double pivot_val = fabs(g[col * k + col]);
        for (int row = col + 1; row < k; ++row) {
            double v = fabs(g[row * k + col]);
            if (v > pivot_val) { pivot_val = v; pivot_row = row; }
        }
        if (pivot_val < 1e-10) continue;
        if (pivot_row != col) {
            for (int c = 0; c < k; ++c) {
                double tmp = g[col * k + c];
                g[col * k + c] = g[pivot_row * k + c];
                g[pivot_row * k + c] = tmp;
                tmp = ginv[col * k + c];
                ginv[col * k + c] = ginv[pivot_row * k + c];
                ginv[pivot_row * k + c] = tmp;
            }
        }
        double inv_diag = 1.0 / g[col * k + col];
        for (int c = 0; c < k; ++c) {
            g[col * k + c] *= inv_diag;
            ginv[col * k + c] *= inv_diag;
        }
        for (int row = 0; row < k; ++row) {
            if (row == col) continue;
            double factor = g[row * k + col];
            for (int c = 0; c < k; ++c) {
                g[row * k + c] -= factor * g[col * k + c];
                ginv[row * k + c] -= factor * ginv[col * k + c];
            }
        }
    }
}

__global__ void owm_ginv_ap_kernel(const double *ginv, const double *ap,
                                  double *ginv_ap, int k, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < k * d) {
        int i = idx / d, col = idx % d;
        double acc = 0.0;
        for (int j = 0; j < k; ++j) acc += ginv[i * k + j] * ap[j * d + col];
        ginv_ap[idx] = acc;
    }
}

__global__ void owm_update_p_kernel(double *p64, const double *ap,
                                   const double *ginv_ap, int k, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d * d) {
        int r = idx / d, c = idx % d;
        for (int i = 0; i < k; ++i) p64[idx] -= ap[i * d + r] * ginv_ap[i * d + c];
    }
}

__global__ void grad_project_kernel(const float *grad, const float *p, float *out, int n, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * d) {
        int r = idx / d, c = idx % d;
        float acc = 0.0f;
        for (int k = 0; k < d; ++k) acc += grad[r * d + k] * p[k * d + c];
        out[idx] = acc;
    }
}

__global__ void owm_f64_to_p(const double *p64, float *p, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d * d) p[i] = (float)p64[i];
}

int fuga_cuda_owm_consolidate_arena(int64_t p_off, int64_t a_off, int64_t k,
                                   int64_t d, double eps) {
    if (!g_ready || k <= 0 || k > 32 || d <= 0) return FUGA_CUDA_BAD_ARG;
    if (p_off < 0 || a_off < 0 || p_off + d * d * 4 > g_arena_bytes ||
        a_off + k * d * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    // double требует 8-байтного выравнивания: поднимаем начало scratch до
    // кратного 8 (arena выровнена, а a_off + k*d*4 может дать 4 mod 8)
    int64_t off = a_off + k * d * 4;
    off = (off + 7) & ~static_cast<int64_t>(7);
    int64_t need = (k * d + k * k + k * k + k * d) * 8 + d * d * 8;
    if (off + need > g_arena_bytes) return FUGA_CUDA_BAD_ARG;
    double *ap = reinterpret_cast<double *>(g_arena + off / 4);
    off += k * d * 8;
    double *g = reinterpret_cast<double *>(g_arena + off / 4);
    off += k * k * 8;
    double *ginv = reinterpret_cast<double *>(g_arena + off / 4);
    off += k * k * 8;
    double *ginv_ap = reinterpret_cast<double *>(g_arena + off / 4);
    off += k * d * 8;
    double *p64 = reinterpret_cast<double *>(g_arena + off / 4);
    float *p = g_arena + p_off / 4;
    float *a = g_arena + a_off / 4;
    int threads = 256;
    owm_p_to_f64<<<(int)((d * d + threads - 1) / threads), threads>>>(p, p64, (int)d);
    owm_ap_kernel<<<(int)((k * d + threads - 1) / threads), threads>>>(p64, a, ap, (int)k, (int)d);
    owm_ginv_kernel<<<1, 1>>>(ap, a, g, ginv, (int)k, (int)d, eps);
    owm_ginv_ap_kernel<<<(int)((k * d + threads - 1) / threads), threads>>>(ginv, ap, ginv_ap, (int)k, (int)d);
    owm_update_p_kernel<<<(int)((d * d + threads - 1) / threads), threads>>>(p64, ap, ginv_ap, (int)k, (int)d);
    owm_f64_to_p<<<(int)((d * d + threads - 1) / threads), threads>>>(p64, p, (int)d);
    return cudaGetLastError() == cudaSuccess ? static_cast<int>(k) : FUGA_CUDA_CUDA_ERR;
}

// Сквозной шаг в арене: VICReg-батч -> проекция градиента на P -> OWM FP64.
// offsets: z, zt, cov, means, stds, grad, grad_proj, brk, p, a (a: k*d).
int fuga_cuda_step_arena(int64_t z_off, int64_t zt_off, int64_t cov_off,
                         int64_t means_off, int64_t stds_off, int64_t grad_off,
                         int64_t grad_proj_off, int64_t brk_off, int64_t pair_off,
                         int64_t p_off, int64_t a_off, int64_t n, int64_t d, int64_t k,
                         const float *fctrl) {
    int rc = fuga_cuda_vicreg_arena(z_off, zt_off, cov_off, means_off, stds_off, grad_off,
                                   brk_off, grad_proj_off + n * d * 4, pair_off, n, d, fctrl);
    if (rc != 0) return rc;
    if (k <= 0) return FUGA_CUDA_OK;  // без консолидации: только лосс и градиент
    if (grad_proj_off + n * d * 4 > g_arena_bytes) return FUGA_CUDA_BAD_ARG;
    float *grad = g_arena + grad_off / 4;
    float *p = g_arena + p_off / 4;
    float *gproj = g_arena + grad_proj_off / 4;
    int threads = 256;
    grad_project_kernel<<<(int)((n * d + threads - 1) / threads), threads>>>(
        grad, p, gproj, (int)n, (int)d);
    rc = fuga_cuda_owm_consolidate_arena(p_off, a_off, k, d, fctrl[5]);
    if (rc < 0) return rc;
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

// Обёртка mamba_scan.cu над ареной: смещения вместо device-указателей.
extern "C" int mamba_scan_cuda(const float *x, const float *a, const float *b_param,
                              const float *c_param, const float *delta,
                              float *h_out, float *y,
                              int B, int L, int D, int S);

extern "C" int mamba_scan_backward_cuda(
    const float *x, const float *a, const float *b_param, const float *c_param,
    const float *delta, const float *dy, float *dx, float *da, float *db,
    float *dc, float *ddelta, float *ckpt, int L, int D, int S);

int fuga_cuda_mamba_backward_arena(int64_t x_off, int64_t a_off, int64_t b_off,
                                  int64_t c_off, int64_t delta_off, int64_t dy_off,
                                  int64_t grads_off, int64_t ckpt_off,
                                  int64_t L, int64_t D, int64_t S) {
    if (!g_ready || L <= 0 || D <= 0 || S <= 0) return FUGA_CUDA_BAD_ARG;
    int64_t nx = L * D;
    int64_t np = D * S;
    int64_t ngrad = nx + 3 * np + D;
    int64_t nck = ((L + 63) / 64 + 1) * D * S;
    if (x_off < 0 || a_off < 0 || b_off < 0 || c_off < 0 || delta_off < 0 || dy_off < 0 ||
        grads_off < 0 || ckpt_off < 0) {
        return FUGA_CUDA_BAD_ARG;
    }
    if (x_off + nx * 4 > g_arena_bytes || a_off + np * 4 > g_arena_bytes ||
        b_off + np * 4 > g_arena_bytes || c_off + np * 4 > g_arena_bytes ||
        delta_off + D * 4 > g_arena_bytes || dy_off + nx * 4 > g_arena_bytes ||
        grads_off + ngrad * 4 > g_arena_bytes || ckpt_off + nck * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *g = g_arena + grads_off / 4;
    float *dx = g, *da = g + nx, *db = da + np, *dc = db + np, *ddelta = dc + np;
    int rc = mamba_scan_backward_cuda(g_arena + x_off / 4, g_arena + a_off / 4,
                                     g_arena + b_off / 4, g_arena + c_off / 4,
                                     g_arena + delta_off / 4, g_arena + dy_off / 4,
                                     dx, da, db, dc, ddelta, g_arena + ckpt_off / 4,
                                     (int)L, (int)D, (int)S);
    return rc == 0 ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

extern "C" int mamba_sel_backward_cuda(const float *x, const float *a,
                                      const float *b_tok, const float *c_tok,
                                      const float *delta_tok, const float *dy,
                                      const float *ckpt,
                                      float *dx, float *da, float *db_tok, float *dc_tok,
                                      float *ddelta_tok, int B, int L, int D, int S);
extern "C" int mamba_sel_forward_cuda(const float *x, const float *a,
                                     const float *b_tok, const float *c_tok,
                                     const float *delta_tok, float *h_out, float *y,
                                     int B, int L, int D, int S);
extern "C" int mamba_sel_forward_ckpt_cuda(const float *x, const float *a,
                                          const float *b_tok, const float *c_tok,
                                          const float *delta_tok, float *h_out, float *y,
                                          float *ckpt, int B, int L, int D, int S);

// Один блок Mamba в арене (forward; backward - в mamba_block_backward_arena).
// Раскладка задаётся смещениями, все буферы в одной арене:
// x[L*dm] | w_in[2di*dm] | w_conv[di*dconv] | w_out[dm*di] | a[di*ds] |
// b_tok[L*ds] | c_tok[L*ds] | delta[L*di] | u[L*2di] | u1[L*di] | u2[L*di] |
// zpre[L*di] | g[L*di] | ss[L*di] | h[di*ds] | y[L*dm] | silu_u2[L*di]
int fuga_cuda_mamba_block_arena(int64_t x_off, int64_t w_in_off, int64_t w_conv_off,
                               int64_t w_out_off, int64_t a_off, int64_t b_off,
                               int64_t c_off, int64_t delta_off, int64_t ws_off,
                               int64_t L, int64_t dm, int64_t di, int64_t ds,
                               int64_t dconv) {
    if (!g_ready || L <= 0 || dm <= 0 || di <= 0 || ds <= 0 || dconv <= 0) {
        return FUGA_CUDA_BAD_ARG;
    }
    // ws: u[L*2di] | u1[L*di] | u2[L*di] | zpre[L*di] | g[L*di] | ss[L*di] |
    //     h[di*ds] | y[L*dm] | silu_u2[L*di]
    // точно по смещениям: u | u1 | u2 | zpre | g | ss | h | y | silu_u2
    // + yo[L*dm]: отдельный выход GEMM, иначе C=h (di*ds) затирает y - свой же вход
    int64_t ws_need = (L * 2 * di + 6 * L * di + di * ds + L * dm + L * dm) * 4;
    if (x_off < 0 || w_in_off < 0 || w_conv_off < 0 || w_out_off < 0 || a_off < 0 ||
        b_off < 0 || c_off < 0 || delta_off < 0 || ws_off < 0) {
        return FUGA_CUDA_BAD_ARG;
    }
    if (x_off + L * dm * 4 > g_arena_bytes || w_in_off + 2 * di * dm * 4 > g_arena_bytes ||
        w_conv_off + di * dconv * 4 > g_arena_bytes || w_out_off + dm * di * 4 > g_arena_bytes ||
        a_off + di * ds * 4 > g_arena_bytes || b_off + L * ds * 4 > g_arena_bytes ||
        c_off + L * ds * 4 > g_arena_bytes || delta_off + L * di * 4 > g_arena_bytes ||
        ws_off + ws_need > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *x = g_arena + x_off / 4, *w_in = g_arena + w_in_off / 4;
    float *w_conv = g_arena + w_conv_off / 4, *w_out = g_arena + w_out_off / 4;
    float *a = g_arena + a_off / 4, *b = g_arena + b_off / 4, *c = g_arena + c_off / 4;
    float *delta = g_arena + delta_off / 4;
    float *u = g_arena + ws_off / 4;
    float *u1 = u + L * 2 * di, *u2 = u1 + L * di, *zpre = u2 + L * di;
    float *g = zpre + L * di, *ss = g + L * di, *h = ss + L * di;
    float *y = h + di * ds, *silu_u2 = y + L * dm, *yo = silu_u2 + L * di;
    const float alpha = 1.0f, beta = 0.0f;
    // u = x · W_inᵀ  (L×dm · dm×2di)
    // u = x·W_inᵀ: column-major C(m=L, n=2di) = Aᵀ(m×dm)·B(dm×n) с A=w_in, B=x.
    // Проверено в /tmp/gemm_variants: (N,T) с A=w даёт X·W, (T,N) - X·Wᵀ.
    // C_cm(m=2di, n=L) = Aᵀ·B: idx = o + t*2di, то есть row-major [t, o].
    // m обязан быть >= числа "строк" o (2di), иначе столбцы перекрываются.
    // u = x·W_inᵀ: C_cm(m=2di, n=L) = Aᵀ·B; A=w_in задаётся k×m -> lda = dm
    CUBLAS_CHECK(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)(2 * di), (int)L, (int)dm,
                            &alpha, w_in, (int)dm, x, (int)dm, &beta, u, (int)(2 * di)));
    // cuBLAS и ядра <<<>>> могут жить в разных потоках (per-thread default
    // stream): без явной синхронизации split_halves читает u до GEMM
    cudaDeviceSynchronize();
    // h - состояние скана: без сброса следующий вызов стартует из конечного
    // состояния предыдущего (backward всегда начинает с нуля).
    cudaMemset(h, 0, di * ds * 4);
    split_halves<<<(int)((L * di + 255) / 256), 256>>>(u, u1, u2, (int)L, (int)di);
    conv1d_raw<<<(int)((L * di + 255) / 256), 256>>>(u1, w_conv, zpre, (int)L, (int)di, (int)dconv);
    conv1d_causal_silu<<<(int)((L * di + 255) / 256), 256>>>(u1, w_conv, g, (int)L, (int)di, (int)dconv);
    int rc = mamba_sel_forward_cuda(g, a, b, c, delta, h, ss, 1, (int)L, (int)di, (int)ds);
    if (rc != 0) return FUGA_CUDA_CUDA_ERR;
    gate_forward<<<(int)((L * di + 255) / 256), 256>>>(ss, u2, y, silu_u2, (int)(L * di));
    // y_out = gate · W_outᵀ  (L×di · di×dm) - пишем поверх ss (уже не нужна)
    // y_out = gate·W_outᵀ: тот же шаблон (T,N): A=w_out (dm×di), B=gate (L×di)
    // y_out = gate·W_outᵀ: C_cm(m=dm, n=L) = Aᵀ·B, A=w_out (lda=dm), B=gate (ldb=di).
    // Выход имеет размер L*dm - пишем в y (ровно L*dm), а не в ss (L*di):
    // иначе GEMM затирает следующий буфер h.
    // B и C не должны перекрываться: пишем выход в silu_u2-область временно? нет -
    // используем ss как выход (L*di уже не нужен) нельзя: размер dm*L > L*di.
    // Поэтому выход пишем в y через отдельный буфер tmp_out = h (h уже не нужен после скана).
    // (T,N) с lda = di: A задаётся k×m = di×dm, и w_out[o*di+i] = A(i,o).
    // При lda = dm это было нелегально при di > dm (SGEMM parameter 8).
    CUBLAS_CHECK(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)dm, (int)L, (int)di,
                            &alpha, w_out, (int)di, y, (int)di, &beta, yo, (int)dm));
    cudaDeviceSynchronize();
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_mamba_scan_arena(int64_t x_off, int64_t a_off, int64_t b_off,
                              int64_t c_off, int64_t delta_off, int64_t h_off,
                              int64_t y_off, int64_t B, int64_t L, int64_t D, int64_t S) {
    if (!g_ready || B <= 0 || L <= 0 || D <= 0 || S <= 0) return FUGA_CUDA_BAD_ARG;
    if (x_off < 0 || a_off < 0 || b_off < 0 || c_off < 0 || delta_off < 0 ||
        h_off < 0 || y_off < 0) {
        return FUGA_CUDA_BAD_ARG;
    }
    if (x_off + B * L * D * 4 > g_arena_bytes || a_off + D * S * 4 > g_arena_bytes ||
        b_off + D * S * 4 > g_arena_bytes || c_off + D * S * 4 > g_arena_bytes ||
        delta_off + D * 4 > g_arena_bytes || h_off + B * D * S * 4 > g_arena_bytes ||
        y_off + B * L * D * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    int rc = mamba_scan_cuda(g_arena + x_off / 4, g_arena + a_off / 4,
                             g_arena + b_off / 4, g_arena + c_off / 4,
                             g_arena + delta_off / 4, g_arena + h_off / 4,
                             g_arena + y_off / 4, (int)B, (int)L, (int)D, (int)S);
    return rc == 0 ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}



// Полный шаг HybridCore в арене. io: z_ctx|z_target|hv[128 u64]|w_local|w_patch|
// p_owm|kan_w|patch_ctx|patch_tgt|errs[3]; sc: z_fused|px|w_pred|kan_out|residual|
// err_w|err_kan|z_hat|t_buf|kan_batch|kan_tgt|px_batch|vic_cov|vic_grad|vic_grow|
// vic_proj|vic_tmp|vic_out|means|stds|pair|zc|patch_scratch(2D)|p_err;
// ctrl как в hybrid_core.mojo (+[11] cap).
int fuga_cuda_hybrid_step_arena(int64_t io_off, int64_t sc_off, int64_t ctrl_off, int64_t d) {
    if (!g_ready || d <= 0 || d > 768) return FUGA_CUDA_BAD_ARG;
    const int64_t dg1 = 5;
    const int64_t nb = 16;
    int64_t io_need = (2 * d + 256 + 3 * d * d + d * d * dg1 + 2 * d + 3) * 4;
    int64_t sc_need = (8 * d + d * dg1 + 3 * nb * d + d * d + nb * d + 2 * d * d + d + d + 2 * d
                       + nb * d + 7 + d + d + d * d + nb * d + 2 * d + d) * 4;
    if (io_off < 0 || sc_off < 0 || ctrl_off < 0) return FUGA_CUDA_BAD_ARG;
    if (io_off + io_need > g_arena_bytes || sc_off + sc_need > g_arena_bytes ||
        ctrl_off + 12 * 8 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *io = g_arena + io_off / 4;
    float *sc = g_arena + sc_off / 4;
    // ctrl в VRAM: хост не может разыменовывать устройство - копируем на хост
    int64_t hctrl[12];
    if (cudaMemcpy(hctrl, g_arena + ctrl_off / 4, 12 * sizeof(int64_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return FUGA_CUDA_CUDA_ERR;
    }
    int64_t *ctrl = hctrl;
    float beta = (float)ctrl[0] / 1000.0f;
    float alpha = (float)ctrl[1] / 1000.0f;
    float lr_w = (float)ctrl[2] / 1000.0f;
    float lr_kan = (float)ctrl[3] / 1000.0f;
    bool vicreg_enabled = ctrl[4] != 0;
    int64_t slot = ctrl[5];
    bool do_patch = ctrl[9] != 0;
    bool has_hv = ctrl[10] != 0;
    bool do_cap = ctrl[11] != 0;
    float *z_ctx = io;
    float *z_target = io + d;
    unsigned long long *hv = reinterpret_cast<unsigned long long *>(io + 2 * d);
    float *w_local = io + 2 * d + 256;
    float *w_patch = w_local + d * d;
    float *p_owm = w_patch + d * d;
    float *kan_w = p_owm + d * d;
    float *patch_ctx = kan_w + d * d * dg1;
    float *patch_tgt = patch_ctx + d;
    float *errs = patch_tgt + d;
    float *z_fused = sc, *px = sc + d, *w_pred = sc + 2 * d, *kan_out = sc + 3 * d;
    float *residual = sc + 4 * d, *err_w = sc + 5 * d, *err_kan = sc + 6 * d;
    float *z_hat = sc + 7 * d;
    float *t_buf = sc + 8 * d;
    float *kan_batch = t_buf + d * dg1, *kan_tgt = kan_batch + nb * d, *px_batch = kan_tgt + nb * d;
    float *vic_cov = px_batch + nb * d, *vic_grad = vic_cov + d * d, *vic_grow = vic_grad + nb * d;
    float *vic_proj = vic_grow + d * d, *vic_tmp = vic_proj + d * d, *vic_out = vic_tmp + d;
    float *means = vic_out + 2 * d + nb * d + 7, *stds = means + d, *pair = stds + d;
    float *zc = pair + d * d, *patch_scratch = zc + nb * d, *p_err = patch_scratch + 2 * d;
    int threads = 256;
    int blocks = (int)((d + threads - 1) / threads);
    // 1) fuse + normalize
    fuse_kernel<<<blocks, threads>>>(z_ctx, hv, has_hv ? 1 : 0, beta, z_fused, vic_tmp, (int)d);
    if (beta > 0.0f && has_hv) {
        l2_normalize_kernel<<<1, 1>>>(vic_tmp, (int)d, 1e-8f);
        fuse_add_kernel<<<blocks, threads>>>(z_fused, vic_tmp, beta, (int)d);
    }
    l2_normalize_kernel<<<1, 1>>>(z_fused, (int)d, 1e-8f);
    // 2) px = P·z_fused
    matvec_simd_kernel<<<blocks, threads>>>(p_owm, z_fused, px, (int)d);
    // 3) W: forward, err, update
    apply_w_kernel<<<blocks, threads>>>(w_local, px, w_pred, (int)d);
    err_sq_kernel<<<1, 1>>>(z_target, w_pred, err_w, errs, (int)d);
    w_update_kernel<<<blocks, threads>>>(z_target, w_pred, w_local, px, lr_w, (int)d);
    ctrl[6] += 1;
    // 4) residual = normalize(z_target − W·px) после обновления
    apply_w_kernel<<<blocks, threads>>>(w_local, px, w_pred, (int)d);
    residual_kernel<<<blocks, threads>>>(z_target, w_pred, residual, (int)d);
    l2_normalize_kernel<<<1, 1>>>(residual, (int)d, 1e-8f);
    // 5) KAN forward на px (порядок i,k как в Rust)
    {
        kan_basis_kernel<<<(int)((d + 255) / 256), 256>>>(px, t_buf, (int)d, (int)dg1);
        kan_apply_kernel<<<(int)((d + 255) / 256), 256>>>(kan_w, t_buf, kan_out, (int)d, (int)d, (int)dg1);
    }
    // 6) err_kan и NLMS-шаг
    err_kan_kernel<<<1, 1>>>(residual, kan_out, err_kan, errs + 1, (int)d);
    kan_nlms_update_kernel<<<blocks, threads>>>(px, err_kan, kan_w, t_buf, lr_kan, (int)d, (int)dg1);
    // 7) z_hat = W·px + α·KAN(px)
    z_hat_kernel<<<blocks, threads>>>(w_pred, kan_out, z_hat, alpha, (int)d);
    // 8) VICReg-микробатч
    if (vicreg_enabled) {
        if (slot > nb - 1) slot = nb - 1;
        batch_store_kernel<<<blocks, threads>>>(z_hat, z_target, px, kan_batch, kan_tgt, px_batch,
                                                (int)slot, (int)d);
        ctrl[5] = slot + 1;
        if (slot + 1 == nb) {
            float fctrl[5] = {0.0f, 1.0f, 0.04f, 1.0f / sqrtf((float)d), 1e-4f};
            int rc = fuga_cuda_vicreg_arena((int64_t)((char*)kan_batch - (char*)g_arena),
                                           (int64_t)((char*)kan_tgt - (char*)g_arena),
                                           (int64_t)((char*)vic_cov - (char*)g_arena),
                                           (int64_t)((char*)means - (char*)g_arena),
                                           (int64_t)((char*)stds - (char*)g_arena),
                                           (int64_t)((char*)vic_grad - (char*)g_arena),
                                           (int64_t)((char*)vic_out - (char*)g_arena),
                                           (int64_t)((char*)zc - (char*)g_arena),
                                           (int64_t)((char*)pair - (char*)g_arena),
                                           (int)nb, (int)d, fctrl);
            if (rc != 0) return rc;
            grow_matrix_kernel<<<(int)((d * d + threads - 1) / threads), threads>>>(
                vic_grad, px_batch, vic_grow, (int)nb, (int)d);
            project_matrix_kernel<<<(int)((d * d + threads - 1) / threads), threads>>>(
                vic_grow, p_owm, vic_proj, (int)d);
            w_sub_matrix_kernel<<<(int)((d * d + threads - 1) / threads), threads>>>(
                w_local, vic_proj, lr_w, (int)d);
            for (int a = 0; a < nb; ++a) {
                kan_basis_kernel<<<(int)((d + 255) / 256), 256>>>(px_batch + a * d, t_buf,
                                                                 (int)d, (int)dg1);
                kan_vicreg_update_kernel<<<(int)((d + 255) / 256), 256>>>(
                    vic_grad + a * d, kan_w, t_buf, lr_kan * alpha, (int)d, (int)dg1);
            }
            ctrl[5] = 0;
            ctrl[7] += 1;
        }
    }
    // patch
    if (do_patch) {
        float lr_patch = (float)ctrl[8] / 1000.0f;
        patch_update_kernel<<<blocks, threads>>>(patch_ctx, patch_tgt, p_owm, w_patch,
                                                 patch_scratch, patch_scratch + d,
                                                 lr_patch, (int)d);
        patch_err_sq_kernel<<<1, 1>>>(patch_scratch + d, errs + 2, (int)d);
    }
    if (do_cap) {
        cap_kan_kernel<<<blocks, threads>>>(kan_w, (int)d, (int)dg1);
    }
    // вернуть обновлённое ctrl (batch_fill, updates, vicreg_steps) в арену
    if (cudaMemcpy(g_arena + ctrl_off / 4, hctrl, 12 * sizeof(int64_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        return FUGA_CUDA_CUDA_ERR;
    }
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}


// Один шаг обучения байтовой головы в арене: forward, softmax CE, backward,
// AdamW. ctx[D], w[V*D], logits[V], m1/m2[V*D], ctrl [t, lr, beta1, beta2, eps,
// wd] (float). Возврат loss через loss[0].
int fuga_cuda_byte_head_step_arena(int64_t ctx_off, int64_t w_off, int64_t logits_off,
                                  int64_t m1_off, int64_t m2_off, int64_t loss_off,
                                  int64_t target_off, int64_t ctrl_off, int64_t dim,
                                  int64_t vocab) {
    if (!g_ready || dim <= 0 || vocab <= 0 || vocab > 256) return FUGA_CUDA_BAD_ARG;
    // ctrl в VRAM: хост не может разыменовывать устройство - копируем на хост
    if (ctrl_off < 0 || ctrl_off + 8 * 4 > g_arena_bytes) return FUGA_CUDA_BAD_ARG;
    float hctrl[8];
    if (cudaMemcpy(hctrl, g_arena + ctrl_off / 4, 8 * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return FUGA_CUDA_CUDA_ERR;
    }
    int64_t t = (int64_t)hctrl[0];
    float lr = hctrl[1], beta1 = hctrl[2], beta2 = hctrl[3], eps = hctrl[4], wd = hctrl[5];
    if (ctx_off + dim * 4 > g_arena_bytes || w_off + vocab * dim * 4 > g_arena_bytes ||
        logits_off + 2 * vocab * 4 > g_arena_bytes || m1_off + vocab * dim * 4 > g_arena_bytes ||
        m2_off + vocab * dim * 4 > g_arena_bytes || loss_off + 4 > g_arena_bytes ||
        target_off + 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *ctx = g_arena + ctx_off / 4, *w = g_arena + w_off / 4;
    float *logits = g_arena + logits_off / 4, *m1 = g_arena + m1_off / 4;
    float *m2 = g_arena + m2_off / 4, *loss = g_arena + loss_off / 4;
    float *target = g_arena + target_off / 4;
    float bc1 = 1.0f - powf(beta1, (float)t), bc2 = 1.0f - powf(beta2, (float)t);
    byte_head_forward_kernel<<<1, 256>>>(ctx, w, logits, (int)dim, (int)vocab);
    // CE перезаписывает logits на градиент (p − onehot): сохраняем сырые логиты,
    // их читает byte_head_logits для генерации/диагностики
    cudaMemcpy(logits + vocab, logits, vocab * 4, cudaMemcpyDeviceToDevice);
    byte_head_ce_kernel<<<1, 256>>>(logits, target, loss, (int)vocab);
    // lr == 0 - только forward: оптимизатор (m1/m2 и шаг t) не трогаем
    if (lr != 0.0f) {
        byte_head_adamw_kernel<<<(int)((vocab * dim + 255) / 256), 256>>>(
            w, logits, ctx, m1, m2, lr, beta1, beta2, eps, wd, bc1, bc2, (int)dim, (int)vocab);
    }
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}


// Обратный проход блока Mamba в арене. Входы forward (x, w_in, w_conv, w_out, a,
// b, c, delta) и dy_out[L*dm]; выходы dx, dW_in, dW_conv, dW_out, da, db, dc,
// ddelta. ws_b - отдельная scratch-область (u, u1, u2, zpre, g, ss, h, y,
// silu_u2, d_u, d_u1, d_u2, d_gate, d_g, d_zpre, d_ckpt).
int fuga_cuda_mamba_block_backward_arena(int64_t x_off, int64_t w_in_off, int64_t w_conv_off,
                                         int64_t w_out_off, int64_t a_off, int64_t b_off,
                                         int64_t c_off, int64_t delta_off, int64_t dy_off,
                                         int64_t dx_off, int64_t dw_in_off, int64_t dw_conv_off,
                                         int64_t dw_out_off, int64_t da_off, int64_t db_off,
                                         int64_t dc_off, int64_t ddelta_off, int64_t ws_b_off,
                                         int64_t L, int64_t dm, int64_t di, int64_t ds,
                                         int64_t dconv) {
    if (!g_ready || L <= 0 || dm <= 0 || di <= 0 || ds <= 0 || dconv <= 0) return FUGA_CUDA_BAD_ARG;
    // ws_b: u[L*2di] | u1[L*di] | u2[L*di] | zpre[L*di] | g[L*di] | ss[L*di] | h[di*ds] |
    //       y[L*dm] | silu_u2[L*di] | d_u[L*2di] | d_u1[L*di] | d_u2[L*di] |
    //       d_gate[L*di] | d_g[L*di] | d_ckpt[L*di*ds]
    int64_t ws_need = (L * 2 * di + 6 * L * di + di * ds + L * dm + L * 2 * di + 3 * L * di
                       + L * di + L * di * ds) * 4;
    // границы всех регионов (EGM M1): forward их проверяет, backward - нет
    if (x_off < 0 || w_in_off < 0 || w_conv_off < 0 || w_out_off < 0 || a_off < 0 ||
        b_off < 0 || c_off < 0 || delta_off < 0 || dy_off < 0 || dx_off < 0 ||
        dw_in_off < 0 || dw_conv_off < 0 || dw_out_off < 0 || da_off < 0 ||
        db_off < 0 || dc_off < 0 || ddelta_off < 0 || ws_b_off < 0 ||
        x_off + L * dm * 4 > g_arena_bytes || w_in_off + 2 * di * dm * 4 > g_arena_bytes ||
        w_conv_off + di * dconv * 4 > g_arena_bytes ||
        w_out_off + dm * di * 4 > g_arena_bytes || a_off + di * ds * 4 > g_arena_bytes ||
        b_off + L * ds * 4 > g_arena_bytes || c_off + L * ds * 4 > g_arena_bytes ||
        delta_off + L * di * 4 > g_arena_bytes || dy_off + L * dm * 4 > g_arena_bytes ||
        dx_off + L * dm * 4 > g_arena_bytes || dw_in_off + 2 * di * dm * 4 > g_arena_bytes ||
        dw_conv_off + di * dconv * 4 > g_arena_bytes ||
        dw_out_off + dm * di * 4 > g_arena_bytes || da_off + di * ds * 4 > g_arena_bytes ||
        db_off + L * ds * 4 > g_arena_bytes || dc_off + L * ds * 4 > g_arena_bytes ||
        ddelta_off + L * di * 4 > g_arena_bytes || ws_b_off + ws_need > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *w = g_arena + ws_b_off / 4;
    float *u = w, *u1 = u + L * 2 * di, *u2 = u1 + L * di, *zpre = u2 + L * di;
    float *g = zpre + L * di, *ss = g + L * di, *h = ss + L * di;
    float *y = h + di * ds, *silu_u2 = y + L * dm;
    float *d_u = silu_u2 + L * di, *d_u1 = d_u + L * 2 * di, *d_u2 = d_u1 + L * di;
    float *d_gate = d_u2 + L * di, *d_g = d_gate + L * di;
    float *d_ckpt = d_g + L * di;
    float *x = g_arena + x_off / 4, *w_in = g_arena + w_in_off / 4;
    float *w_conv = g_arena + w_conv_off / 4, *w_out = g_arena + w_out_off / 4;
    float *a = g_arena + a_off / 4, *b = g_arena + b_off / 4, *c = g_arena + c_off / 4;
    float *delta = g_arena + delta_off / 4, *dy = g_arena + dy_off / 4;
    float *dx = g_arena + dx_off / 4, *dw_in = g_arena + dw_in_off / 4;
    float *dw_conv = g_arena + dw_conv_off / 4, *dw_out = g_arena + dw_out_off / 4;
    float *da = g_arena + da_off / 4, *db = g_arena + db_off / 4, *dc = g_arena + dc_off / 4;
    float *ddelta = g_arena + ddelta_off / 4;
    const float alpha = 1.0f, beta = 0.0f;
    int threads = 256;
    int blocks = (int)((L * dm + threads - 1) / threads);
    // 1) повторяем forward (нужны u, zpre, g, ss, silu_u2 и ckpt состояний)
    // u = x·W_inᵀ: C_cm(m=2di, n=L) = Aᵀ·B; A=w_in задаётся k×m -> lda = dm
    CUBLAS_CHECK(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)(2 * di), (int)L, (int)dm,
                            &alpha, w_in, (int)dm, x, (int)dm, &beta, u, (int)(2 * di)));
    cudaDeviceSynchronize();
    split_halves<<<(int)((L * di + 255) / 256), 256>>>(u, u1, u2, (int)L, (int)di);
    conv1d_raw<<<(int)((L * di + 255) / 256), 256>>>(u1, w_conv, zpre, (int)L, (int)di, (int)dconv);
    conv1d_causal_silu<<<(int)((L * di + 255) / 256), 256>>>(u1, w_conv, g, (int)L, (int)di, (int)dconv);
    // h стартует с нуля (backward считаем от начального состояния)
    // синхронно: <<<>>> и cudaMemsetAsync могут жить в разных потоках
    cudaMemset(h, 0, di * ds * 4);
    // ckpt обязателен backward'у: h_{t-1} по каждой позиции
    int rc = mamba_sel_forward_ckpt_cuda(g, a, b, c, delta, h, ss, d_ckpt, 1, (int)L,
                                        (int)di, (int)ds);
    if (rc != 0) return FUGA_CUDA_CUDA_ERR;
    gate_forward<<<(int)((L * di + 255) / 256), 256>>>(ss, u2, y, silu_u2, (int)(L * di));
    // 2) d_gate = dy·W_out ; dW_out = dyᵀ·gate
    // d_gate = dy·W_outᵀ: C_cm(m=L, n=di) = Aᵀ·B, A=w_out (k×m, lda=dm>=k),
    // B=dy как k×n cm: ld = dm (не L - dy row-major L×dm)
    // d_gate[t,i] = Σ_o dy[t,o]·W_out[o,i]: C_cm(m=di, n=L) = A(di×dm)·B(dm×L),
    // A = W_outᵀ (w_out row-major [dm][di] = cm [di][dm], lda=di), B = dy (ldb=dm).
    CUBLAS_CHECK(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, (int)di, (int)L, (int)dm,
                            &alpha, w_out, (int)di, dy, (int)dm, &beta, d_gate, (int)di));
    // dw_out[o,i] = Σ_t dy[t,o]·gate[t,i]: C_cm(m=di, n=dm) = A(di×L)·B(L×dm),
    // A = gate (row-major [t][i] = cm [i][t], lda=di), B = dy (ldb=dm).
    CUBLAS_CHECK(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_T, (int)di, (int)dm, (int)L,
                            &alpha, y, (int)di, dy, (int)dm, &beta, dw_out, (int)di));
    cudaDeviceSynchronize();
    // 3) гейт: d_ss = d_gate·silu_u2 ; d_u2 = d_gate·ss·silu'(u2)
    gate_backward<<<(int)((L * di + 255) / 256), 256>>>(d_gate, ss, u2, silu_u2, d_g, d_u2,
                                                       (int)(L * di));
    // 4) SSM backward: d_g -> d_g (перезапись), da/db/dc/ddelta
    rc = mamba_sel_backward_cuda(g, a, b, c, delta, d_g, d_ckpt, d_g /*dx*/, da, db, dc,
                                ddelta, 1, (int)L, (int)di, (int)ds);
    if (rc != 0) return FUGA_CUDA_CUDA_ERR;
    // 5) conv backward: conv1d_backward сам применяет silu'(zpre), поэтому
    // передаём d_g (градиент ДО silu); с d_zpre производная применялась дважды.
    cudaMemset(dw_conv, 0, di * dconv * 4);
    cudaMemset(d_u1, 0, L * di * 4);
    conv1d_backward<<<(int)((L * di + 255) / 256), 256>>>(d_g, u1, zpre, w_conv, d_u1,
                                                         dw_conv, (int)L, (int)di, (int)dconv);
    // 6) join d_u = [d_u1 | d_u2]; dW_in = d_uᵀ·x ; dx = d_u·W_in
    join_halves<<<(int)((L * di + 255) / 256), 256>>>(d_u1, d_u2, d_u, (int)L, (int)di);
    cudaDeviceSynchronize();  // M5: join_halves пишет d_u, следующий GEMM читает его
    // dw_in[o,i] = Σ_t d_u[t,o]·x[t,i]: C_cm(m=dm, n=2di) = A(dm×L)·B(L×2di),
    // A = x (lda=dm), B = d_u (ldb=2di); ldc=dm -> row-major [o][i].
    CUBLAS_CHECK(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_T, (int)dm, (int)(2 * di), (int)L,
                            &alpha, x, (int)dm, d_u, (int)(2 * di), &beta, dw_in, (int)dm));
    // dx = d_u·W_in: C_cm(m=L, n=dm) = Aᵀ·B; B=d_u как k×n cm: ld = 2di
    // dx = d_u·W_in: C_cm(m=L, n=dm) = Aᵀ·B; A=w_in -> lda = dm, B=d_u -> ldb = 2di
    // dx[t,i] = Σ_o d_u[t,o]·W_in[o,i]: C_cm(m=dm, n=L) = A(dm×2di)·B(2di×L),
    // A = w_in (lda=dm, это W_inᵀ в cm), B = d_u (ldb=2di); ldc=dm -> [t][i].
    CUBLAS_CHECK(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, (int)dm, (int)L, (int)(2 * di),
                            &alpha, w_in, (int)dm, d_u, (int)(2 * di), &beta, dx, (int)dm));
    cudaDeviceSynchronize();
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_copy_arena(int64_t dst_off, int64_t src_off, int64_t n_bytes) {
    if (!g_ready || n_bytes <= 0 || dst_off < 0 || src_off < 0 ||
        dst_off + n_bytes > g_arena_bytes || src_off + n_bytes > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    // D2D внутри арены: синхронно, чтобы порядок с ядрами был определён
    cudaError_t err = cudaMemcpy(g_arena + dst_off / 4, g_arena + src_off / 4, n_bytes,
                                cudaMemcpyDeviceToDevice);
    return err == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_rmsnorm_forward_arena(int64_t x_off, int64_t gain_off, int64_t y_off,
                                   int64_t rms_off, int64_t L, int64_t d, double eps) {
    if (!g_ready || d <= 0 || L <= 0) return FUGA_CUDA_BAD_ARG;
    if (x_off < 0 || gain_off < 0 || y_off < 0 || rms_off < 0 ||
        x_off + L * d * 4 > g_arena_bytes || gain_off + d * 4 > g_arena_bytes ||
        y_off + L * d * 4 > g_arena_bytes || rms_off + L * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    rmsnorm_forward_kernel<<<(int)L, 256>>>(g_arena + x_off / 4, g_arena + gain_off / 4,
                                           g_arena + y_off / 4, g_arena + rms_off / 4, (int)d,
                                           (float)eps);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_rmsnorm_backward_arena(int64_t dy_off, int64_t x_off, int64_t gain_off,
                                    int64_t rms_off, int64_t dx_off, int64_t dgain_off,
                                    int64_t L, int64_t d) {
    if (!g_ready || d <= 0 || L <= 0) return FUGA_CUDA_BAD_ARG;
    // отрицательные смещения: проверка "off + n > arena" их не ловит (EGM M2)
    if (dy_off < 0 || x_off < 0 || gain_off < 0 || rms_off < 0 || dx_off < 0 ||
        dgain_off < 0) return FUGA_CUDA_BAD_ARG;
    if (dy_off + L * d * 4 > g_arena_bytes || x_off + L * d * 4 > g_arena_bytes ||
        gain_off + d * 4 > g_arena_bytes || rms_off + L * 4 > g_arena_bytes ||
        dx_off + L * d * 4 > g_arena_bytes || dgain_off + d * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    rmsnorm_backward_kernel<<<(int)L, 256>>>(g_arena + dy_off / 4, g_arena + x_off / 4,
                                            g_arena + gain_off / 4, g_arena + rms_off / 4,
                                            g_arena + dx_off / 4, g_arena + dgain_off / 4,
                                            (int)d);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

// Диагностика/паритет: conv1d backward отдельно от SSM-контура.
int fuga_cuda_conv1d_backward_arena(int64_t d_out_off, int64_t in_off, int64_t zpre_off,
                                   int64_t w_off, int64_t d_in_off, int64_t dw_off,
                                   int64_t L, int64_t C, int64_t dconv) {
    if (!g_ready || L <= 0 || C <= 0 || dconv <= 0) return FUGA_CUDA_BAD_ARG;
    if (d_out_off < 0 || in_off < 0 || zpre_off < 0 || w_off < 0 || d_in_off < 0 || dw_off < 0 ||
        d_out_off + L * C * 4 > g_arena_bytes || in_off + L * C * 4 > g_arena_bytes ||
        zpre_off + L * C * 4 > g_arena_bytes || w_off + C * dconv * 4 > g_arena_bytes ||
        d_in_off + L * C * 4 > g_arena_bytes || dw_off + C * dconv * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    conv1d_backward<<<(int)((L * C + 255) / 256), 256>>>(
        g_arena + d_out_off / 4, g_arena + in_off / 4, g_arena + zpre_off / 4,
        g_arena + w_off / 4, g_arena + d_in_off / 4, g_arena + dw_off / 4,
        (int)L, (int)C, (int)dconv);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_add_arena(int64_t dst_off, int64_t src_off, int64_t n) {
    if (!g_ready || n <= 0 || dst_off < 0 || src_off < 0 ||
        dst_off + n * 4 > g_arena_bytes || src_off + n * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    add_inplace_kernel<<<(int)((n + 255) / 256), 256>>>(g_arena + dst_off / 4,
                                                       g_arena + src_off / 4, (int)n);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_adamw_arena(int64_t w_off, int64_t grad_off, int64_t m_off, int64_t v_off,
                         int64_t n, int64_t t, const float *hparams) {
    // hparams: [lr, beta1, beta2, eps, wd]
    if (!g_ready || n <= 0 || hparams == nullptr) return FUGA_CUDA_BAD_ARG;
    if (w_off < 0 || grad_off < 0 || m_off < 0 || v_off < 0) return FUGA_CUDA_BAD_ARG;
    if (w_off + n * 4 > g_arena_bytes || grad_off + n * 4 > g_arena_bytes ||
        m_off + n * 4 > g_arena_bytes || v_off + n * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float bc1 = 1.0f - powf(hparams[1], (float)t);
    float bc2 = 1.0f - powf(hparams[2], (float)t);
    adamw_kernel<<<(int)((n + 255) / 256), 256>>>(g_arena + w_off / 4, g_arena + grad_off / 4,
                                                 g_arena + m_off / 4, g_arena + v_off / 4,
                                                 hparams[0], hparams[1], hparams[2],
                                                 hparams[3], hparams[4], bc1, bc2, (int)n);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_norm2_arena(int64_t x_off, int64_t n, int64_t acc_off) {
    if (!g_ready || n <= 0) return FUGA_CUDA_BAD_ARG;
    if (x_off < 0 || acc_off < 0 || x_off + n * 4 > g_arena_bytes || acc_off + 8 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    norm2_kernel<<<(int)((n + 255) / 256), 256>>>(g_arena + x_off / 4,
                                                 (double *)(g_arena + acc_off / 4), (int)n);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_clip_scale_arena(int64_t acc_off, double clip, int64_t scale_off) {
    if (!g_ready || acc_off < 0 || scale_off < 0 || acc_off + 8 > g_arena_bytes ||
        scale_off + 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    clip_scale_kernel<<<1, 1>>>((double *)(g_arena + acc_off / 4), (float)clip,
                               g_arena + scale_off / 4);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_grad_scale_arena(int64_t x_off, int64_t n, int64_t scale_off) {
    if (!g_ready || n <= 0) return FUGA_CUDA_BAD_ARG;
    if (x_off < 0 || scale_off < 0 || x_off + n * 4 > g_arena_bytes ||
        scale_off + 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    grad_scale_kernel<<<(int)((n + 255) / 256), 256>>>(g_arena + x_off / 4,
                                                      g_arena + scale_off / 4, (int)n);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

// dctx[i] = Σ_b grad_logits[b]·W[b,i]: градиент от головы к контексту.
int fuga_cuda_byte_head_dctx_arena(int64_t logits_off, int64_t w_off, int64_t dctx_off,
                                  int64_t dim, int64_t vocab) {
    if (!g_ready || dim <= 0 || vocab <= 0) return FUGA_CUDA_BAD_ARG;
    if (logits_off < 0 || w_off < 0 || dctx_off < 0 || logits_off + vocab * 4 > g_arena_bytes ||
        w_off + vocab * dim * 4 > g_arena_bytes || dctx_off + dim * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    byte_head_dctx_kernel<<<(int)((dim + 255) / 256), 256>>>(
        g_arena + logits_off / 4, g_arena + w_off / 4, g_arena + dctx_off / 4, (int)dim, (int)vocab);
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

int fuga_cuda_kan_forward_arena(int64_t x_off, int64_t w_off, int64_t tbuf_off,
                               int64_t out_off, int64_t in_f, int64_t out_f,
                               int64_t degree) {
    if (!g_ready || in_f <= 0 || out_f <= 0 || degree < 0) return FUGA_CUDA_BAD_ARG;
    int64_t dg1 = degree + 1;
    if (x_off + in_f * 4 > g_arena_bytes || w_off + out_f * in_f * dg1 * 4 > g_arena_bytes ||
        tbuf_off + in_f * dg1 * 4 > g_arena_bytes || out_off + out_f * 4 > g_arena_bytes) {
        return FUGA_CUDA_BAD_ARG;
    }
    float *x = g_arena + x_off / 4;
    float *w = g_arena + w_off / 4;
    float *tbuf = g_arena + tbuf_off / 4;
    float *out = g_arena + out_off / 4;
    // блоки: x - один блок по in_f потоков; y - по out_f
    dim3 block(256, 1, 1);
    dim3 grid(static_cast<unsigned>((in_f + 255) / 256), static_cast<unsigned>(out_f), 1);
    kan_forward_kernel<<<grid, block>>>(x, w, tbuf, out, static_cast<int>(in_f),
                                       static_cast<int>(out_f), static_cast<int>(dg1));
    return cudaGetLastError() == cudaSuccess ? FUGA_CUDA_OK : FUGA_CUDA_CUDA_ERR;
}

}  // extern "C"
