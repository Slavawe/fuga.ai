// Mamba SSM scan (заготовка Стадии 8): линейная реккурента
//   h_t = h_{t-1} + dt * (A * h_{t-1} + B * x_t),  y_t = C · h_t
// по батчу B, последовательности L и d_state. A < 0 (после -exp), dt в (0,1).
//
// Параллелизм: один поток на (батч, канал d_state) ведёт h последовательно
// по t, читая x_t для всех d_model каналов батча (x общий для d_state).
// Для d_state = 16..32 и L ~ 4096 этого достаточно: работа на поток - L*d_state.
// Альтернатива (associative scan по Блейку) даёт O(log L) шагов, но при
// d_state <= 32 её выигрыш съедается синхронизациями; заготовка оставляет
// интерфейс, чтобы заменить тело на сканирующий вариант без смены ABI.
#include <cuda_runtime.h>

// x: [B, L, D]; a: [D, S]; b_param: [D, S]; c_param: [D, S]; delta: [D];
// h_out: [B, D, S] (финальное состояние); y: [B, L, D].
// a хранится как параметр (A = -exp(a)), delta как параметр (dt = sigmoid(delta)).
// Поток на (батч, канал d): d_state состояний живут в регистрах, без atomicAdd.
// Порядок суммирования по s для y_t - возрастающий, как в mamba_ssm.mojo.
#define MAX_STATE 32

template <int S>
__global__ void mamba_scan_kernel(const float *x, const float *a,
                                  const float *b_param, const float *c_param,
                                  const float *delta, float *h_out, float *y,
                                  int B, int L, int D) {
    // Поток на (батч, канал d); S - параметр шаблона, чтобы h/A/B/C жили в
    // регистрах (без локальной памяти). Лучший из поддерживаемых S выбирается
    // на хосте: 8/16/32.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D;
    if (idx >= total) return;
    int bi = idx / D;
    int d = idx % D;
    float h[S];
    float A[S], Bp[S], C[S];
    #pragma unroll
    for (int s = 0; s < S; ++s) {
        h[s] = h_out[idx * S + s];
        A[s] = -expf(a[d * S + s]);
        Bp[s] = b_param[d * S + s];
        C[s] = c_param[d * S + s];
    }
    float dt = 1.0f / (1.0f + expf(-delta[d]));
    for (int t = 0; t < L; ++t) {
        float xt = x[(bi * L + t) * D + d];
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            h[s] = h[s] + dt * (A[s] * h[s] + Bp[s] * xt);
            acc += C[s] * h[s];
        }
        y[(bi * L + t) * D + d] = acc;
    }
    #pragma unroll
    for (int s = 0; s < S; ++s) h_out[idx * S + s] = h[s];
}

template <int S>
void launch_scan(const float *x, const float *a, const float *b_param, const float *c_param,
                 const float *delta, float *h_out, float *y, int B, int L, int D) {
    int total = B * D;
    int threads = 128;
    mamba_scan_kernel<S><<<(total + threads - 1) / threads, threads>>>(
        x, a, b_param, c_param, delta, h_out, y, B, L, D);
}

extern "C" int mamba_scan_cuda(const float *x, const float *a, const float *b_param,
                              const float *c_param, const float *delta,
                              float *h_out, float *y,
                              int B, int L, int D, int S) {
    if (B <= 0 || L <= 0 || D <= 0 || S <= 0) return -1;
    cudaError_t err = cudaMemset(y, 0, (size_t)B * L * D * sizeof(float));
    if (err != cudaSuccess) return -2;
    if (S == 16) {
        launch_scan<16>(x, a, b_param, c_param, delta, h_out, y, B, L, D);
    } else if (S == 8) {
        launch_scan<8>(x, a, b_param, c_param, delta, h_out, y, B, L, D);
    } else if (S == 32) {
        launch_scan<32>(x, a, b_param, c_param, delta, h_out, y, B, L, D);
    } else {
        return -1;
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : -4;
}
