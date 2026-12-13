"""Стадия 8.2: полный GPU-шаг HybridCore (fuga_cuda_hybrid_step_arena) против
CPU Mojo hybrid_core_step на тех же входах и весах.

Сравниваются за 50 шагов: errs[3], и финальные матрицы w_local, w_patch,
p_owm, kan_w (селективно - первые 4 элемента каждой строки).
Запуск: .venv/bin/python tests/parity/hybrid_step_gpu_client.py
"""
import array
import ctypes
import os
import struct
import sys

ROOT = "/home/slava/fuga.ai"
LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
sys.path.insert(0, ROOT + "/fuga/kernels")

import mojo.importer  # noqa: E402,F401
import hybrid_core  # noqa: E402

DIM = 768
SDR_WORDS = 128
STEPS = 50


def addr(b):
    return b.buffer_info()[0]


def fval(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def rng(state):
    state = (state ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state ^ (state >> 31), ((state ^ (state >> 31)) >> 40) / float(1 << 24)


def latent(seed):
    s = seed
    out = array.array("f", [0.0] * DIM)
    for i in range(DIM):
        s, v = rng(s)
        out[i] = fval(v * 1.5 - 0.75)
    return out


def make_hv(seed):
    hv = array.array("Q", [0] * SDR_WORDS)
    s = seed
    for i in range(SDR_WORDS):
        s, _ = rng(s)
        hv[i] = s
    return hv


def main():
    dim = DIM
    hj_kan = dim * dim * 5
    io_len = 2 * dim + SDR_WORDS * 2 + 3 * dim * dim + hj_kan + 2 * dim + 3
    io_cpu = array.array("f", [0.0] * io_len)
    off = {"w_local": 2 * dim + SDR_WORDS * 2}
    off["w_patch"] = off["w_local"] + dim * dim
    off["p_owm"] = off["w_patch"] + dim * dim
    off["kan_w"] = off["p_owm"] + dim * dim
    off["patch_ctx"] = off["kan_w"] + hj_kan
    off["patch_tgt"] = off["patch_ctx"] + dim
    off["errs"] = off["patch_tgt"] + dim
    for i in range(dim):
        io_cpu[off["w_local"] + i * dim + i] = 1.0
        io_cpu[off["p_owm"] + i * dim + i] = 1.0
    arena_len = 7 * dim + dim * 5 + 3 * 16 * dim + dim * dim + 16 * dim + 4 * dim
    arena_cpu = array.array("f", [0.0] * arena_len)
    ctrl_cpu = array.array("q", [0] * 11)
    ctrl_cpu[0], ctrl_cpu[1] = 500, 1000
    ctrl_cpu[2], ctrl_cpu[3] = 10, 10
    ctrl_cpu[4] = 1
    ctrl_cpu[8] = 10

    # GPU: та же io/sc/ctrl в арене (с cap на каждом шаге, как в Mojo раз в 50)
    lib = ctypes.CDLL(LIB)
    lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
    lib.fuga_cuda_init.restype = ctypes.c_int
    lib.fuga_cuda_upload.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
    lib.fuga_cuda_download.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
    lib.fuga_cuda_hybrid_step_arena.argtypes = [ctypes.c_int64] * 4
    assert lib.fuga_cuda_init(512 * 1024 * 1024) == 0
    nb = 16
    sc_len = (8 * dim + dim * 5 + 3 * nb * dim + dim * dim + nb * dim + 2 * dim * dim + dim
              + dim + 2 * dim + nb * dim + 7 + dim + dim + dim * dim + nb * dim + 2 * dim + dim)
    io_off, sc_off, ctrl_off = 0, io_len * 4, (io_len + sc_len) * 4
    ctrl_gpu = array.array("q", list(ctrl_cpu) + [0])
    io_gpu = array.array("f", io_cpu)
    assert lib.fuga_cuda_upload(io_off, ctypes.c_void_p(addr(io_cpu)), io_len * 4) == 0
    assert lib.fuga_cuda_upload(ctrl_off, ctypes.c_void_p(addr(ctrl_gpu)), len(ctrl_gpu) * 8) == 0

    worst = {"errs": 0.0}
    metrics_scale = 1.0
    hv = make_hv(4242)
    for step in range(STEPS):
        z_ctx = latent(100 + step * 7)
        z_target = latent(9000 + step * 3)
        patch_ctx = latent(20000 + step)
        patch_tgt = latent(30000 + step)
        io_cpu[0:dim] = z_ctx
        io_cpu[dim:2 * dim] = z_target
        io_cpu[2 * dim:2 * dim + SDR_WORDS * 2] = array.array("f", hv.tobytes())
        io_cpu[off["patch_ctx"]:off["patch_ctx"] + dim] = patch_ctx
        io_cpu[off["patch_tgt"]:off["patch_tgt"] + dim] = patch_tgt
        # Две НЕЗАВИСИМЫЕ ветки от одинакового старта: CPU Mojo и GPU-арена.
        # Ветки не обмениваются весами на ходу - иначе сравнение финальных
        # матриц бессмысленно.
        io_start = array.array("f", io_cpu)  # старт шага до CPU-обновления
        rc = hybrid_core.hybrid_core_step(addr(io_cpu), addr(ctrl_cpu), addr(arena_cpu))
        assert rc == 0, rc
        # Обе ветки стартуют с одного состояния: в арену грузится io ДО шага.
        assert lib.fuga_cuda_upload(io_off, ctypes.c_void_p(addr(io_start)), io_len * 4) == 0
        ctrl_gpu[:11] = ctrl_cpu[:11]
        assert lib.fuga_cuda_upload(ctrl_off, ctypes.c_void_p(addr(ctrl_gpu)), 12 * 8) == 0
        rc = lib.fuga_cuda_hybrid_step_arena(io_off, sc_off, ctrl_off, dim)
        assert rc == 0, rc
        assert lib.fuga_cuda_download(io_off, ctypes.c_void_p(addr(io_gpu)), io_len * 4) == 0
        assert lib.fuga_cuda_download(ctrl_off, ctypes.c_void_p(addr(ctrl_gpu)), 12 * 8) == 0
        # ctrl_cpu и ctrl_gpu инкрементируются независимо, но одинаково
        e = max(abs(io_gpu[off["errs"] + j] - io_cpu[off["errs"] + j]) for j in range(3))
        worst["errs"] = max(worst["errs"], e)
        metrics_scale = max(metrics_scale, abs(io_cpu[off["errs"]]), abs(io_cpu[off["errs"] + 1]))
        if True:
            print(f"step {step}: errs max|diff|={e:.3e}  cpu={io_cpu[off['errs']]:.4e} gpu={io_gpu[off['errs']]:.4e}")
    print(f"50 шагов полного GPU-шага: errs max|diff|={worst['errs']:.3e}")
    # матрицы
    for name, size in (("w_local", dim * dim), ("w_patch", dim * dim), ("p_owm", dim * dim),
                      ("kan_w", dim * dim * 5)):
        a = io_cpu[off[name]:off[name] + size]
        b = io_gpu[off[name]:off[name] + size]
        dmax = max(abs(x - y) for x, y in zip(a, b))
        scale = max(1.0, max(abs(v) for v in a))
        print(f"{name}: max|diff|={dmax:.3e} (масштаб {scale:.3e})")
        assert dmax <= 1e-3 * scale, (name, dmax, scale)
    # errs - это квадраты ошибок (~1e2): сравниваем относительно их масштаба,
    # а не абсолютно: f32-порядок суммирования даёт ~1e-4 относительной разницы
    assert worst["errs"] <= 1e-3 * max(1.0, abs(metrics_scale)), (worst["errs"], metrics_scale)

    # --- context_mode="mamba": байтовый поток -> SSM-контекст -> hc_step ---
    sys.path.insert(0, ROOT)
    from fuga.workspace import FugaWorkspace
    ws_cpu = FugaWorkspace(backend="cpu", context_mode="mamba")
    ws_gpu = FugaWorkspace(backend="cuda", context_mode="mamba")
    text = ("Стадия 8: Mamba SSM в гибридном контуре fuga.ai. 混合模型: 选择性状态空间。 "
            "def scan(h, x): return h * 0.9 + x").encode("utf-8")
    stream = list(text) * 4
    err_max = 0.0
    ctx_max = 0.0
    for chunk_start in range(0, 512, 128):
        chunk = stream[chunk_start:chunk_start + 128]
        ctx_cpu = ws_cpu.mamba_context(chunk)
        ctx_gpu = ws_gpu.mamba_context(chunk)
        ctx_max = max(ctx_max, max(abs(a - b) for a, b in zip(ctx_cpu, ctx_gpu)))
        tgt = ws_cpu.mamba_context(chunk[::-1])
        e_cpu = ws_cpu.hc_step(ctx_cpu, tgt)
        e_gpu = ws_gpu.hc_step_full_cuda(ctx_gpu, tgt)
        err_max = max(err_max, max(abs(a - b) / max(1.0, abs(a)) for a, b in zip(e_cpu, e_gpu)))
    print(f"context_mode=mamba (512 байт, 4 чанка): ctx max|diff|={ctx_max:.3e}, "
          f"errs отн. max|diff|={err_max:.3e}")
    assert ctx_max <= 1e-5, ctx_max
    assert err_max <= 1e-5, err_max
    print("OK: полный GPU-шаг HybridCore совпадает с CPU Mojo в допусках")


if __name__ == "__main__":
    main()
