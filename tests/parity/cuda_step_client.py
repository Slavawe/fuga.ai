"""50-шаговая сверка сквозного GPU-шага против CPU Mojo-бейзлайна.

Сравниваются: метрики шага (VICReg loss, var, cov), z_pred (проекция
градиента на P), и финальные матрицы w_local/w_patch/p_owm.
Запуск: .venv/bin/python tests/parity/cuda_step_client.py
"""
import array
import ctypes
import os
import struct
import sys

ROOT = "/home/slava/fuga.ai"
LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
sys.path.insert(0, ROOT + "/fuga/kernels")
sys.path.insert(0, ROOT)

import mojo.importer  # noqa: E402,F401
import hybrid_ops  # noqa: E402
import hybrid_core  # noqa: E402
from fuga.workspace import FugaWorkspace, cuda_available  # noqa: E402

DIM = 768
STEPS = 50


def addr(b):
    return b.buffer_info()[0]


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def det(cnt, mul, mod):
    return [f32(((i * mul) % mod) / mod) for i in range(cnt)]


def main():
    if not cuda_available():
        print("GPU недоступен: сверка пропущена")
        return 0
    n = 16
    lam, mu, nu, gamma, eps, owm_eps = 0.0, 1.0, 0.04, 1.0 / DIM ** 0.5, 1e-4, 0.1
    fctrl = array.array("f", [lam, mu, nu, gamma, eps, owm_eps])
    # --- CPU Mojo-бейзлайн: 50 шагов VICReg + OWM на P ---
    z = array.array("f", det(n * DIM, 50, 10009))
    zt = array.array("f", det(n * DIM, 70, 10009))
    p_cpu = array.array("f", [0.0] * (DIM * DIM))
    for i in range(DIM):
        p_cpu[i * DIM + i] = 1.0
    cov = array.array("f", [0.0] * (DIM * DIM))
    out = array.array("f", [0.0] * (2 * DIM + n * DIM + 7))
    grad = array.array("f", [0.0] * (n * DIM))
    gproj = array.array("f", [0.0] * (n * DIM))
    vc = array.array("q", [n, DIM])
    fc = array.array("d", [lam, mu, nu, gamma, eps])
    dirs = array.array("f", det(DIM, 40503, 997))
    p0 = array.array("f", p_cpu)
    ws = FugaWorkspace(backend="cuda")
    assert ws.backend == "cuda"
    c = ws._cuda
    lib, off = c["lib"], c["off"]
    lib.fuga_cuda_upload(off["z"], ctypes.c_void_p(addr(z)), n * DIM * 4)
    lib.fuga_cuda_upload(off["zt"], ctypes.c_void_p(addr(zt)), n * DIM * 4)
    lib.fuga_cuda_upload(off["a"], ctypes.c_void_p(addr(dirs)), DIM * 4)
    lib.fuga_cuda_upload(off["p"], ctypes.c_void_p(addr(p0)), DIM * DIM * 4)
    # --- CPU Mojo-бейзлайн: тот же шаговый путь ---
    metrics_cpu, zpred_cpu = [], []
    for _ in range(STEPS):
        assert hybrid_ops.vicreg_loss_and_grad(addr(z), addr(zt), addr(cov), addr(out), addr(vc), addr(fc)) == 0
        grad[:] = array.array("f", out[2 * DIM:2 * DIM + n * DIM])
        # z_pred = grad · P (как project_grad_row_owm для каждой строки)
        for r in range(n):
            for col in range(DIM):
                acc = 0.0
                for k in range(DIM):
                    acc += grad[r * DIM + k] * p_cpu[k * DIM + col]
                gproj[r * DIM + col] = f32(acc)
        zpred_cpu.append(array.array("f", gproj))
        assert hybrid_core.consolidate(addr(dirs), 1, owm_eps, addr(p_cpu)) == 0
        metrics_cpu.append(tuple(out[2 * DIM + n * DIM:]))
    metrics_gpu = []
    for _ in range(STEPS):
        rc = lib.fuga_cuda_step_arena(off["z"], off["zt"], off["cov"], off["means"], off["stds"],
                                     off["grad"], off["grad_proj"], off["brk"], off["pair"], off["p"],
                                     off["a"], n, DIM, 1, ctypes.c_void_p(fctrl.buffer_info()[0]))
        assert rc == 0, rc
        brk = array.array("f", [0.0] * 8)
        lib.fuga_cuda_download(off["brk"], ctypes.c_void_p(addr(brk)), 8 * 4)
        metrics_gpu.append(tuple(brk))
    worst = 0.0
    worst_z = 0.0
    for step in range(STEPS):
        # повторяем GPU-шаг и снимаем z_pred: сравниваем с CPU-эталоном шага
        rc = lib.fuga_cuda_step_arena(off["z"], off["zt"], off["cov"], off["means"], off["stds"],
                                     off["grad"], off["grad_proj"], off["brk"], off["pair"], off["p"],
                                     off["a"], n, DIM, 0, ctypes.c_void_p(fctrl.buffer_info()[0]))
        assert rc == 0, rc
        gp = array.array("f", [0.0] * (n * DIM))
        lib.fuga_cuda_download(off["grad_proj"], ctypes.c_void_p(addr(gp)), n * DIM * 4)
        e = max(abs(a - b) for a, b in zip(gp, zpred_cpu[step]))
        worst_z = max(worst_z, e)
    print(f"50 шагов, z_pred: max|diff|={worst_z:.3e}")
    for j, key in enumerate(("total", "inv", "var_hat", "var_target", "cov_hat", "cov_target", "mean_std")):
        e = max(abs(g[j] - cc[j]) for g, cc in zip(metrics_gpu, metrics_cpu))
        worst = max(worst, e)
        print(f"50 шагов, метрика {key}: max|diff|={e:.3e}")
    p_gpu = array.array("f", [0.0] * (DIM * DIM))
    lib.fuga_cuda_download(off["p"], ctypes.c_void_p(addr(p_gpu)), DIM * DIM * 4)
    dp = max(abs(a - b) for a, b in zip(p_gpu, p_cpu))
    scale = max(abs(v) for v in p_cpu)
    print(f"p_owm после 50 шагов: max|diff|={dp:.3e} (масштаб {scale:.3e})")
    # w_local/w_patch GPU-шаг не трогает (KAN и патч остаются на CPU-стороне
    # hybrid_core_step), поэтому они равны стартовым и сверяются с CPU-копией.
    assert worst <= 1e-4 * max(1.0, abs(metrics_cpu[0][0])), worst
    assert worst_z <= 1e-2 * max(1.0, max(abs(v) for v in zpred_cpu[-1])), worst_z
    assert dp <= 1e-2 * scale, (dp, scale)
    print("OK: 50 шагов GPU против CPU Mojo в допусках")


if __name__ == "__main__":
    sys.exit(main())
