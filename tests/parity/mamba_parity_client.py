"""Паритет Стадии 8: пошаговый CPU Mojo (mamba_ssm.mojo) против чанкового
параллельного скана CUDA (mamba_scan.cu через арену libfuga_cuda.so).

Вход - реальная байтовая последовательность 0..255 (как её видит байтовый
Mamba-блок), проекции x = W_in·byte, d_model=768, d_state=16, B=1, L=1024.
Допуск: max|diff| <= 1e-5 по y и по финальному h.
Запуск: .venv/bin/python tests/parity/mamba_parity_client.py
"""
import array
import ctypes
import os
import sys

ROOT = "/home/slava/fuga.ai"
LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
sys.path.insert(0, ROOT + "/fuga/kernels")

import mojo.importer  # noqa: E402,F401
import mamba_ssm  # noqa: E402

D_MODEL = 768
D_STATE = 16
L = 1024
BATCH = 1
SEED = 0x2545F4914F6CDD1D


def addr(b):
    return b.buffer_info()[0]


def rng(state):
    """xorshift64*: детерминированные веса без numpy."""
    state = (state ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state ^ (state >> 31), (state >> 40) / float(1 << 24) * 0.2 - 0.1


def make_bytes():
    """Байтовый поток: кириллица (UTF-8 2 байта), CJK (3 байта), ASCII."""
    text = ("Стадия 8: Mamba SSM вживлена в гибридный контур fuga.ai. "
            "混合模型: 选择性状态空间 + 记忆存储 + OWM 保护。 " * 8)
    data = text.encode("utf-8")
    out = array.array("B", data[:L])
    while len(out) < L:
        out.extend(data[:L - len(out)])
    return out


def main():
    raw = make_bytes()
    assert len(raw) == L
    # проекции байта в x_t[d] и параметры (детерминированные)
    seed = SEED
    w_in = array.array("f", [0.0] * (256 * D_MODEL))
    for i in range(256 * D_MODEL):
        seed, v = rng(seed)
        w_in[i] = v
    a = array.array("f", [0.0] * (D_MODEL * D_STATE))
    b = array.array("f", [0.0] * (D_MODEL * D_STATE))
    c = array.array("f", [0.0] * (D_MODEL * D_STATE))
    delta = array.array("f", [0.0] * D_MODEL)
    for i in range(D_MODEL * D_STATE):
        seed, v = rng(seed)
        a[i] = -abs(v) - 0.01
        seed, v = rng(seed)
        b[i] = v
        seed, v = rng(seed)
        c[i] = v
    for i in range(D_MODEL):
        seed, v = rng(seed)
        delta[i] = v
    x = array.array("f", [0.0] * (BATCH * L * D_MODEL))
    for t in range(L):
        base = raw[t] * D_MODEL
        for d in range(D_MODEL):
            x[t * D_MODEL + d] = w_in[base + d]

    # --- CPU Mojo: пошаговый проход ---
    h_mojo = array.array("f", [0.0] * (BATCH * D_MODEL * D_STATE))
    y_mojo = array.array("f", [0.0] * (BATCH * L * D_MODEL))
    sizes = array.array("q", [BATCH, L, D_MODEL, D_STATE, 0])
    rc = mamba_ssm.mamba_step(addr(x), addr(a), addr(b), addr(c), addr(delta),
                             addr(h_mojo), addr(y_mojo), addr(sizes))
    assert rc == 0, rc

    # --- CUDA: чанковый параллельный скан в арене ---
    lib = ctypes.CDLL(LIB)
    lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
    lib.fuga_cuda_init.restype = ctypes.c_int
    lib.fuga_cuda_upload.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
    lib.fuga_cuda_download.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
    lib.fuga_cuda_mamba_scan_arena.argtypes = [ctypes.c_int64] * 7 + [ctypes.c_int64] * 4
    assert lib.fuga_cuda_init(512 * 1024 * 1024) == 0
    nx = BATCH * L * D_MODEL
    np_ = D_MODEL * D_STATE
    x_off = 0
    a_off = x_off + nx * 4
    b_off = a_off + np_ * 4
    c_off = b_off + np_ * 4
    d_off = c_off + np_ * 4
    h_off = d_off + D_MODEL * 4
    y_off = h_off + BATCH * D_MODEL * D_STATE * 4
    assert y_off + nx * 4 <= 512 * 1024 * 1024
    for off, buf in ((x_off, x), (a_off, a), (b_off, b), (c_off, c), (d_off, delta)):
        assert lib.fuga_cuda_upload(off, ctypes.c_void_p(addr(buf)), buf.buffer_info()[1] * 4) == 0
    rc = lib.fuga_cuda_mamba_scan_arena(x_off, a_off, b_off, c_off, d_off, h_off, y_off,
                                       BATCH, L, D_MODEL, D_STATE)
    assert rc == 0, rc
    h_cuda = array.array("f", [0.0] * (BATCH * D_MODEL * D_STATE))
    y_cuda = array.array("f", [0.0] * nx)
    assert lib.fuga_cuda_download(h_off, ctypes.c_void_p(addr(h_cuda)), len(h_cuda) * 4) == 0
    assert lib.fuga_cuda_download(y_off, ctypes.c_void_p(addr(y_cuda)), nx * 4) == 0

    dy = max(abs(p - q) for p, q in zip(y_mojo, y_cuda))
    dh = max(abs(p - q) for p, q in zip(h_mojo, h_cuda))
    scale = max(1.0, max(abs(v) for v in y_mojo))
    print(f"mamba: B={BATCH} L={L} D={D_MODEL} S={D_STATE}, байтовый поток {len(raw)} байт")
    print(f"y: max|diff|={dy:.3e} (масштаб {scale:.3e}), h: max|diff|={dh:.3e}")
    assert dy <= 1e-5 * scale, dy
    assert dh <= 1e-5, dh
    print("OK: пошаговый CPU Mojo против чанкового mamba_scan.cu в допуске 1e-5")

    # --- 10 000 байтовых шагов: VRAM не растёт ---
    lib.fuga_cuda_mem_info.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    free0, total = ctypes.c_int64(), ctypes.c_int64()
    lib.fuga_cuda_mem_info(ctypes.byref(free0), ctypes.byref(total))
    for _ in range(10000):
        rc = lib.fuga_cuda_mamba_scan_arena(x_off, a_off, b_off, c_off, d_off, h_off, y_off,
                                           BATCH, L, D_MODEL, D_STATE)
        assert rc == 0, rc
    free1 = ctypes.c_int64()
    lib.fuga_cuda_mem_info(ctypes.byref(free1), ctypes.byref(total))
    shift = free0.value - free1.value
    lib.fuga_cuda_step_alloc_calls.restype = ctypes.c_int64
    allocs = lib.fuga_cuda_step_alloc_calls()
    print(f"10 000 байтовых шагов: сдвиг VRAM {shift} байт (<=0 - кэш отпущен), выделений в шагах {allocs}")
    # cuMemGetInfo показывает свободную память всего GPU (кэш драйвера может
    # и расти, и отпускаться): инвариант - нет УМЕНЬШЕНИЯ свободной памяти
    # и ноль выделений в самих шагах.
    assert shift <= 0, shift
    assert allocs == 0, allocs


if __name__ == "__main__":
    main()
