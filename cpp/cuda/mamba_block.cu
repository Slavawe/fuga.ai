// Полный блок Mamba (Стадия 9): forward и backward через проекции.
//
//   u  = in_proj(x)            [L, 2*di]  (первая половина - в conv, вторая - gate)
//   g  = silu(conv1d(u1))      causal depthwise, ширина d_conv
//   ss = SSM(g)               селективный скан (B,C,delta зависят от токена)
//   y  = out_proj(ss * silu(u2))
//
// Все матрицы и активации - в резидентной арене; GEMM - cuBLAS (FP32).
// Здесь только ядра, не покрытые cuBLAS: silu, causal conv1d (+ backward),
// гейт, и сборка градиентов (градиент проекций - через cublasSgemm в хостовой
// функции mamba_block_step_arena).
#include <cuda_runtime.h>

// Ядра перенесены в fuga_cuda.cu: в CUDA запуск <<<>>> требует, чтобы ядро
// было видно в том же модуле компиляции, что и запуск.
