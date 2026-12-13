// Обратный проход по Selective SSM (Стадия 9): градиенты по x, a, b, c, delta.
//
// Прямой проход: h_t = h_{t-1} + dt*(A*h_{t-1} + B*x_t), y_t = sum_s C_s*h_t[s],
// A = -exp(a), dt = sigmoid(delta).
//
// Обратный скан по времени t = L-1..0 с чекпойнтингом: состояния h сохраняются
// только на границах чанков (CHECKPOINT_EVERY шагов), внутри чанка h_t
// пересчитывается прямым проходом от чекпойнта. Память: O(L/CHECKPOINT_EVERY +
// чанк), а не O(L).
//
// Градиенты:
//   dh_t = dy_t*C + dh_{t+1}*(1 + dt*A)
//   dA  += dh_t*dt*h_{t-1}      (dA суммируется по t и батчу)
//   dB  += dh_t*dt*x_t
//   dC  += dy_t*h_t
//   dx_t = dh_t*dt*B
//   ddt  = sum_s dh_t[s]*(A*h_{t-1} + B*x_t)
//   ddelta = ddt * dt*(1-dt)
//   da  = dA * (-exp(a)) = dA * A   (A = -exp(a) -> dA/da = -exp(a) = A)
#include <cuda_runtime.h>

#define CHECKPOINT_EVERY 64
#define MAX_STATE 32

// Прямой проход с чекпойнтами: ckpt[t / CHECKPOINT_EVERY] = h на границе.
__global__ void mamba_forward_checkpoint_kernel(
    const float *x, const float *a, const float *b_param, const float *c_param,
    const float *delta, float *ckpt, int L, int D, int S, int n_ckpt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D) return;
    float h[MAX_STATE];
    float A[MAX_STATE], Bp[MAX_STATE];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        h[s] = 0.0f;
        A[s] = -expf(a[idx * S + s]);
        Bp[s] = b_param[idx * S + s];
    }
    float dt = 1.0f / (1.0f + expf(-delta[idx]));
    ckpt[idx * S + 0] = 0.0f;  // h_0 = 0 (граница перед t=0)
    for (int t = 0; t < L; ++t) {
        float xt = x[t * D + idx];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            h[s] = h[s] + dt * (A[s] * h[s] + Bp[s] * xt);
        }
        if ((t + 1) % CHECKPOINT_EVERY == 0) {
            int c = (t + 1) / CHECKPOINT_EVERY;
            for (int s = 0; s < S; ++s) ckpt[(c * D + idx) * S + s] = h[s];
        }
    }
    for (int s = 0; s < S; ++s) ckpt[(n_ckpt * D + idx) * S + s] = h[s];
}

// Обратный проход. Один поток на канал d; dy/dh читаются из памяти.
__global__ void mamba_backward_kernel(
    const float *x, const float *a, const float *b_param, const float *c_param,
    const float *delta, const float *dy, const float *ckpt,
    float *dx, float *da, float *db, float *dc, float *ddelta,
    float *h_scratch, int L, int D, int S, int n_ckpt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D) return;
    float A[MAX_STATE], Bp[MAX_STATE], C[MAX_STATE];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        A[s] = -expf(a[idx * S + s]);
        Bp[s] = b_param[idx * S + s];
        C[s] = c_param[idx * S + s];
    }
    float dt = 1.0f / (1.0f + expf(-delta[idx]));
    float dC[MAX_STATE];
#pragma unroll
    for (int s = 0; s < S; ++s) dC[s] = 0.0f;
    float dh[MAX_STATE];
#pragma unroll
    for (int s = 0; s < S; ++s) dh[s] = 0.0f;
    float ddt_total = 0.0f;
    // dA/dB: ∂L/∂A и ∂L/∂B суммируются по t, поэтому нужен накопленный обратный
    // сигнал g = Σ_{v>=t} dh_v·(∂h_v/∂h_t) - он же используется для ddt.
    float gA[MAX_STATE], gB[MAX_STATE];
#pragma unroll
    for (int s = 0; s < S; ++s) { gA[s] = 0.0f; gB[s] = 0.0f; }
    // h на границах чанков уже есть в ckpt; идём с конца чанками
    for (int t = L - 1; t >= 0; --t) {
        int c = t / CHECKPOINT_EVERY;           // чанк, содержащий t
        int start = c * CHECKPOINT_EVERY;        // первый t чанка
        // пересчёт h_{t} и h_{t-1} от чекпойнта c: h_start = состояние до start
        float h_prev[MAX_STATE], h_cur[MAX_STATE];
        for (int s = 0; s < S; ++s) h_prev[s] = ckpt[(c * D + idx) * S + s];
        for (int u = start; u <= t; ++u) {
            float xt = x[u * D + idx];
            for (int s = 0; s < S; ++s) {
                h_cur[s] = h_prev[s] + dt * (A[s] * h_prev[s] + Bp[s] * xt);
                h_prev[s] = h_cur[s];
            }
        }
        // после цикла h_prev = h_t; h_{t-1} пересчитаем ещё раз от start до t-1
        float hm[MAX_STATE];
        for (int s = 0; s < S; ++s) hm[s] = ckpt[(c * D + idx) * S + s];
        for (int u = start; u < t; ++u) {
            float xt = x[u * D + idx];
            for (int s = 0; s < S; ++s) hm[s] = hm[s] + dt * (A[s] * hm[s] + Bp[s] * xt);
        }
        float xt = x[t * D + idx];
        float dyt = dy[t * D + idx];
        float ddt = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float coef = 1.0f + dt * A[s];
            dC[s] += dyt * h_prev[s];
            // ∂L/∂h_t - сначала обновляем dh, затем используем:
            // ∂h_t/∂b = dt·x_t, ∂h_t/∂a = dt·h_{t-1}, ∂h_t/∂delta = dt'·(A·h_{t-1}+b·x_t)
            dh[s] = dyt * C[s] + dh[s] * coef;
            gA[s] += dh[s] * dt * hm[s];
            gB[s] += dh[s] * dt * xt;
            ddt += dh[s] * (A[s] * hm[s] + Bp[s] * xt);
        }
        dx[t * D + idx] = dh[0] * dt * Bp[0];
        for (int s = 1; s < S; ++s) dx[t * D + idx] += dh[s] * dt * Bp[s];
        ddt_total += ddt;
        if (t == 0) {
            for (int s = 0; s < S; ++s) {
                da[idx * S + s] = gA[s] * A[s];  // ∂A/∂a = A
                db[idx * S + s] = gB[s];
                dc[idx * S + s] = dC[s];
            }
            ddelta[idx] = ddt_total * dt * (1.0f - dt);
        }
    }
}

extern "C" int mamba_scan_backward_cuda(
    const float *x, const float *a, const float *b_param, const float *c_param,
    const float *delta, const float *dy, float *dx, float *da, float *db,
    float *dc, float *ddelta, float *ckpt, int L, int D, int S) {
    if (L <= 0 || D <= 0 || S <= 0 || S > MAX_STATE) return -1;
    int n_ckpt = (L + CHECKPOINT_EVERY - 1) / CHECKPOINT_EVERY;
    int threads = 128;
    mamba_forward_checkpoint_kernel<<<(D + threads - 1) / threads, threads>>>(
        x, a, b_param, c_param, delta, ckpt, L, D, S, n_ckpt);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -2;
    mamba_backward_kernel<<<(D + threads - 1) / threads, threads>>>(
        x, a, b_param, c_param, delta, dy, ckpt, dx, da, db, dc, ddelta, nullptr,
        L, D, S, n_ckpt);
    err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : -4;
}
