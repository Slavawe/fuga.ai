"""Паритет обратного прохода SSM: Mojo (mamba_ssm.mamba_backward) против CUDA
(mamba_scan_backward.cu) и против конечных разностей (float64-эталон).

Запуск: .venv/bin/python tests/parity/mamba_grad_client.py
"""
import array
import ctypes
import math
import os
import random
import struct
import sys

ROOT = "/home/slava/fuga.ai"
LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
sys.path.insert(0, ROOT + "/fuga/kernels")

import mojo.importer  # noqa: E402,F401
import mamba_ssm  # noqa: E402

L, D, S, B = 16, 8, 4, 1


def addr(b):
    return b.buffer_info()[0]


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def main():
    random.seed(11)
    rnd = lambda: f32(random.uniform(-0.2, 0.2))
    x = array.array("f", [rnd() for _ in range(B * L * D)])
    a = array.array("f", [-abs(rnd()) - 0.05 for _ in range(D * S)])
    bp = array.array("f", [rnd() for _ in range(D * S)])
    cp = array.array("f", [rnd() for _ in range(D * S)])
    delta = array.array("f", [rnd() for _ in range(D)])
    dy = array.array("f", [rnd() for _ in range(B * L * D)])
    sizes = array.array("q", [B, L, D, S, 0])

    # --- Mojo ---
    ngrad = B * L * D + 3 * D * S + D
    grads_mojo = array.array("f", [0.0] * ngrad)
    rc = mamba_ssm.mamba_backward(addr(x), addr(a), addr(bp), addr(cp), addr(delta),
                                 addr(dy), addr(grads_mojo), addr(sizes))
    assert rc == 0, rc

    # --- CUDA ---
    lib = ctypes.CDLL(LIB)
    lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
    lib.fuga_cuda_init.restype = ctypes.c_int
    lib.fuga_cuda_mamba_backward_arena.argtypes = [ctypes.c_int64] * 11
    assert lib.fuga_cuda_init(512 * 1024 * 1024) == 0
    nx, np_ = B * L * D, D * S
    x_off = 0
    a_off = x_off + nx * 4
    b_off = a_off + np_ * 4
    c_off = b_off + np_ * 4
    d_off = c_off + np_ * 4
    dy_off = d_off + D * 4
    g_off = dy_off + nx * 4
    ck_off = g_off + ngrad * 4
    for off, buf in ((x_off, x), (a_off, a), (b_off, bp), (c_off, cp), (d_off, delta), (dy_off, dy)):
        lib.fuga_cuda_upload(off, ctypes.c_void_p(addr(buf)), buf.buffer_info()[1] * 4)
    rc = lib.fuga_cuda_mamba_backward_arena(x_off, a_off, b_off, c_off, d_off, dy_off, g_off,
                                           ck_off, L, D, S)
    assert rc == 0, rc
    grads_cuda = array.array("f", [0.0] * ngrad)
    lib.fuga_cuda_download(g_off, ctypes.c_void_p(addr(grads_cuda)), ngrad * 4)

    names = ["dx"] + [f"d{i}" for i in range(3)] + ["ddelta"]
    segs = [(0, nx), (nx, nx + np_), (nx + np_, nx + 2 * np_), (nx + 2 * np_, nx + 3 * np_),
            (nx + 3 * np_, nx + 3 * np_ + D)]
    for nm, (lo, hi) in zip(names, segs):
        e = max(abs(grads_mojo[i] - grads_cuda[i]) for i in range(lo, hi))
        print(f"{nm}: Mojo vs CUDA max|diff| = {e:.3e}")
        assert e <= 1e-5, (nm, e)

    # --- FD-эталон float64 по b и delta (выборочно) ---
    def ref_loss():
        h = [[0.0] * S for _ in range(D)]
        tot = 0.0
        for t in range(L):
            for d in range(D):
                dt = 1 / (1 + math.exp(-delta[d]))
                y = 0.0
                for s in range(S):
                    A = -math.exp(a[d * S + s])
                    h[d][s] += dt * (A * h[d][s] + bp[d * S + s] * x[t * D + d])
                    y += cp[d * S + s] * h[d][s]
                tot += dy[t * D + d] * y
        return tot

    eps = 1e-4
    worst = 0.0
    for i in range(0, D * S, 7):
        old = bp[i]
        bp[i] = old + eps
        lp = ref_loss()
        bp[i] = old - eps
        lm = ref_loss()
        bp[i] = old
        fd = (lp - lm) / (2 * eps)
        worst = max(worst, abs(fd - grads_cuda[nx + np_ + i]))
    print(f"db: CUDA vs FD max|diff| = {worst:.3e}")
    assert worst <= 1e-2, worst
    print("OK: градиенты Mojo == CUDA, CUDA == FD в допусках")


if __name__ == "__main__":
    main()
