"""Паритет Стадии 7: GPU-контур (libfuga_cuda.so) против CPU Mojo.

Сборка: cmake -S cpp/cuda -B cpp/cuda/build && cmake --build cpp/cuda/build -j8
Запуск: .venv/bin/python tests/parity/cuda_core_client.py
Сверяются:
  - проекция ∇_W·P: cuBLAS sgemm против hybrid_ops.project_grad_row_owm;
  - kan_forward: CUDA-ядро против hybrid_ops.kan_forward;
  - агент ARENA: бюджет VRAM и отсутствие роста за 10 000 шагов.
"""
import array
import ctypes
import os
import struct
import sys

ROOT = "/home/slava/fuga.ai"
KERNELS_DIR = ROOT + "/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import hybrid_ops  # noqa: E402

LIB = "/home/slava/fuga.ai/cpp/cuda/build/libfuga_cuda.so"
DIM = 768
ARENA_BYTES = 128 * 1024 * 1024  # бюджет < 150 МБ VRAM


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def addr(buf):
    return buf.buffer_info()[0]


def det_values(n, mul, mod):
    return [f32(((i * mul) % mod) / mod) for i in range(n)]


class CudaCore:
    def __init__(self):
        if not os.path.exists(LIB):
            raise RuntimeError(f"нет {LIB}: соберите cpp/cuda")
        self.lib = ctypes.CDLL(LIB)
        self.lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
        self.lib.fuga_cuda_init.restype = ctypes.c_int
        self.lib.fuga_cuda_arena_bytes.restype = ctypes.c_int64
        self.lib.fuga_cuda_upload.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        self.lib.fuga_cuda_download.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        self.lib.fuga_cuda_project_rows_arena.argtypes = [ctypes.c_int64] * 5
        self.lib.fuga_cuda_kan_forward_arena.argtypes = [ctypes.c_int64] * 4 + [ctypes.c_int64] * 3
        self.lib.fuga_cuda_project_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                                   ctypes.c_void_p, ctypes.c_void_p]
        self.lib.fuga_cuda_mem_info.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
        self.lib.fuga_cuda_vicreg_arena.argtypes = [ctypes.c_int64] * 10 + [ctypes.c_void_p]
        self.lib.fuga_cuda_owm_consolidate_arena.argtypes = [ctypes.c_int64, ctypes.c_int64,
                                                             ctypes.c_int64, ctypes.c_int64,
                                                             ctypes.c_double]

    def init(self):
        assert self.lib.fuga_cuda_init(ARENA_BYTES) == 0
        assert self.lib.fuga_cuda_arena_bytes() == ARENA_BYTES

    def shutdown(self):
        assert self.lib.fuga_cuda_shutdown() == 0


def main():
    core = CudaCore()
    print(f"GPU-библиотека загружена, арена {ARENA_BYTES // (1024 * 1024)} МБ (бюджет < 150 МБ)")

    # --- 1) проекция ∇_W·P: cuBLAS против CPU Mojo на одной строке (rows=1) ---
    g = array.array("f", det_values(DIM, 40503, 997))
    p = array.array("f", det_values(DIM * DIM, 300, 10009))
    cpu = array.array("f", g)
    tmp = array.array("f", [0.0] * DIM)
    ctrl = array.array("q", [DIM])
    assert hybrid_ops.project_grad_row_owm(addr(cpu), addr(p), addr(tmp), addr(ctrl)) == 0
    gpu = array.array("f", [0.0] * DIM)
    core.init()
    # project_rows: G_out = G_in · P - проверяем на N=1 только при P симметричном?
    # Нет: CPU считает (g·P)[i] = Σ_k g[k]·P[k,i] = (Pᵀ·g)[i], а sgemm даёт g·P.
    # CPU: (g·P)[i] = Σ_k g[k]·P[k,i] = g·P (без транспонирования)
    assert core.lib.fuga_cuda_project_rows(ctypes.c_void_p(addr(g)), 1, DIM,
                                           ctypes.c_void_p(addr(p)), ctypes.c_void_p(addr(gpu))) == 0
    d = max(abs(a - b) for a, b in zip(gpu, cpu))
    print(f"проекция ∇_W·P: max|diff|={d:.3e} (CPU Mojo vs cuBLAS)")
    assert d <= 1e-4 * max(1.0, max(abs(v) for v in cpu)), d

    # --- 2) kan_forward: CUDA против CPU Mojo ---
    in_f, out_f, degree = 768, 768, 4
    dg1 = degree + 1
    x = array.array("f", det_values(in_f, 40503, 997))
    w = array.array("f", [f32(v * 0.01) for v in det_values(out_f * in_f * dg1, 2654435761, 10007)])
    tbuf = array.array("f", [0.0] * (in_f * dg1))
    cpu_out = array.array("f", [0.0] * out_f)
    c2 = array.array("q", [in_f, out_f, degree])
    assert hybrid_ops.kan_forward(addr(x), addr(w), addr(tbuf), addr(cpu_out), addr(c2)) == 0
    x_off = 0
    w_off = x_off + in_f * 4
    t_off = w_off + out_f * in_f * dg1 * 4
    o_off = t_off + in_f * dg1 * 4
    assert core.lib.fuga_cuda_upload(x_off, ctypes.c_void_p(addr(x)), in_f * 4) == 0
    assert core.lib.fuga_cuda_upload(w_off, ctypes.c_void_p(addr(w)), out_f * in_f * dg1 * 4) == 0
    assert core.lib.fuga_cuda_kan_forward_arena(x_off, w_off, t_off, o_off, in_f, out_f, degree) == 0
    gpu_out = array.array("f", [0.0] * out_f)
    assert core.lib.fuga_cuda_download(o_off, ctypes.c_void_p(addr(gpu_out)), out_f * 4) == 0
    dk = max(abs(a - b) for a, b in zip(gpu_out, cpu_out))
    print(f"kan_forward: max|diff|={dk:.3e} (CPU Mojo vs CUDA sm_75)")
    assert dk <= 1e-5 * max(1.0, max(abs(v) for v in cpu_out)), dk

    # --- 3) VICReg-батч на GPU против CPU hybrid_ops ---
    n = 16
    z = array.array("f", det_values(n * DIM, 50, 10009))
    zt = array.array("f", det_values(n * DIM, 70, 10009))
    cov_cpu = array.array("f", [0.0] * (DIM * DIM))
    out_cpu = array.array("f", [0.0] * (2 * DIM + n * DIM + 7))
    vc = array.array("q", [n, DIM])
    fc = array.array("d", [0.0, 1.0, 0.04, 1.0 / DIM ** 0.5, 1e-4])
    fcf = array.array("f", list(fc))
    assert hybrid_ops.vicreg_loss_and_grad(addr(z), addr(zt), addr(cov_cpu), addr(out_cpu),
                                          addr(vc), addr(fc)) == 0
    z_off = 0
    zt_off = z_off + n * DIM * 4
    cov_off = zt_off + n * DIM * 4
    means_off = cov_off + DIM * DIM * 4
    stds_off = means_off + DIM * 4
    grad_off = stds_off + DIM * 4
    brk_off = grad_off + n * DIM * 4
    zc_off = brk_off + 8 * 4
    pair_off = zc_off + n * DIM * 4
    assert core.lib.fuga_cuda_upload(z_off, ctypes.c_void_p(addr(z)), n * DIM * 4) == 0
    assert core.lib.fuga_cuda_upload(zt_off, ctypes.c_void_p(addr(zt)), n * DIM * 4) == 0
    assert core.lib.fuga_cuda_vicreg_arena(z_off, zt_off, cov_off, means_off, stds_off, grad_off,
                                          brk_off, zc_off, pair_off, n, DIM, ctypes.c_void_p(addr(fcf))) == 0
    brk_gpu = array.array("f", [0.0] * 7)
    assert core.lib.fuga_cuda_download(brk_off, ctypes.c_void_p(addr(brk_gpu)), 7 * 4) == 0
    brk_cpu = out_cpu[2 * DIM + n * DIM:]
    for j, key in enumerate(("total", "inv", "var_hat", "var_target", "cov_hat", "cov_target", "mean_std")):
        e = brk_cpu[j]
        assert abs(brk_gpu[j] - e) <= 1e-4 * max(1.0, abs(e)), (key, brk_gpu[j], e)
    grad_gpu = array.array("f", [0.0] * (n * DIM))
    assert core.lib.fuga_cuda_download(grad_off, ctypes.c_void_p(addr(grad_gpu)), n * DIM * 4) == 0
    grad_cpu = out_cpu[2 * DIM:2 * DIM + n * DIM]
    dg = max(abs(a - b) for a, b in zip(grad_gpu, grad_cpu))
    print(f"VICReg GPU: градиент max|diff|={dg:.3e}, breakdown в допуске")
    assert dg <= 1e-3 * max(1.0, max(abs(v) for v in grad_cpu)), dg

    # --- 4) FP64-консолидация OWM против CPU owm_consolidate ---
    dirs = array.array("f", det_values(3 * DIM, 40503, 997))
    pw = array.array("f", det_values(DIM * DIM, 300, 10009))
    for i in range(DIM):
        pw[i * DIM + i] += 1.0
    p_cpu = array.array("f", pw)
    import hybrid_core
    assert hybrid_core.consolidate(addr(dirs), 3, 0.1, addr(p_cpu)) == 0
    p_off = 0
    dirs_off = p_off + DIM * DIM * 4
    assert core.lib.fuga_cuda_upload(p_off, ctypes.c_void_p(addr(pw)), DIM * DIM * 4) == 0
    assert core.lib.fuga_cuda_upload(dirs_off, ctypes.c_void_p(addr(dirs)), 3 * DIM * 4) == 0
    k_gpu = core.lib.fuga_cuda_owm_consolidate_arena(p_off, dirs_off, 3, DIM, 0.1)
    assert k_gpu == 3, k_gpu
    p_gpu = array.array("f", [0.0] * (DIM * DIM))
    assert core.lib.fuga_cuda_download(p_off, ctypes.c_void_p(addr(p_gpu)), DIM * DIM * 4) == 0
    do = max(abs(a - b) for a, b in zip(p_gpu, p_cpu))
    print(f"OWM FP64 GPU: max|diff|={do:.3e} против CPU f32-консолидации")
    # FP64 точнее, чем f32-цепочка CPU, поэтому допуск численный, а не побитовый
    assert do <= 1e-3 * max(1.0, max(abs(v) for v in p_cpu)), do

    # --- 5) бюджет VRAM и стабильность за 10 000 шагов ---
    # арена: P[D*D] | G_in[D] | G_out[D]
    p_off = 0
    gin_off = p_off + DIM * DIM * 4
    gout_off = gin_off + DIM * 4
    assert core.lib.fuga_cuda_upload(p_off, ctypes.c_void_p(addr(p)), DIM * DIM * 4) == 0
    assert core.lib.fuga_cuda_upload(gin_off, ctypes.c_void_p(addr(g)), DIM * 4) == 0
    free0, total = ctypes.c_int64(), ctypes.c_int64()
    assert core.lib.fuga_cuda_mem_info(ctypes.byref(free0), ctypes.byref(total)) == 0
    for _ in range(10000):
        assert core.lib.fuga_cuda_project_rows_arena(gin_off, 1, DIM, p_off, gout_off) == 0
    free1 = ctypes.c_int64()
    assert core.lib.fuga_cuda_mem_info(ctypes.byref(free1), ctypes.byref(total)) == 0
    used_mb = core.lib.fuga_cuda_arena_bytes() // (1024 * 1024)
    print(f"арена VRAM: {used_mb} МБ (лимит 150 МБ)")
    assert used_mb < 150
    assert free0.value - free1.value < 1024 * 1024, f"VRAM вырос на {free0.value - free1.value} байт"
    out_arena = array.array("f", [0.0] * DIM)
    assert core.lib.fuga_cuda_download(gout_off, ctypes.c_void_p(addr(out_arena)), DIM * 4) == 0
    da = max(abs(a - b) for a, b in zip(out_arena, cpu))
    assert da <= 1e-4 * max(1.0, max(abs(v) for v in cpu)), da
    print(f"10 000 шагов в арене: VRAM не выросла (сдвиг {free0.value - free1.value} байт)")
    core.shutdown()
    print("OK")


if __name__ == "__main__":
    main()
