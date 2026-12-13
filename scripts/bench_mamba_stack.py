"""Базовый замер 6-слойного Mamba-стека (fuga/mamba_stack.py) в резиденте.

Запуск: .venv/bin/python scripts/bench_mamba_stack.py [итераций]

Печатает время forward / backward / adamw на шаг и число выделений памяти.
Владелец арены - этот скрипт; стек занимает её начало.
"""
import array
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fuga.mamba_stack import MambaStack  # noqa: E402

LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
ARENA_BYTES = 512 * 1024 * 1024
DIM = 768
L = 64


def main():
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    lib = ctypes.CDLL(LIB)
    lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
    lib.fuga_cuda_init.restype = ctypes.c_int
    lib.fuga_cuda_step_alloc_calls.restype = ctypes.c_int64
    assert lib.fuga_cuda_init(ARENA_BYTES) == 0, "fuga_cuda_init"

    stack = MambaStack(lib, 0, dim=DIM, layers=6, L=L)
    print(f"раскладка стека: {stack.end} байт арены ({stack.layers} слоёв, L={L}, dim={DIM})")

    x = array.array("f", [0.01 * ((i % 17) - 8) for i in range(L * DIM)])
    dy = array.array("f", [0.001 * ((i % 13) - 6) for i in range(L * DIM)])

    stack.forward(x)
    stack.backward(dy)

    for name, fn in (
        ("forward", lambda: stack.forward(x)),
        ("backward", lambda: stack.backward(dy)),
        ("adamw", lambda: stack.adamw(1)),
    ):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        dt = (time.perf_counter() - t0) / iters * 1000.0
        print(f"{name:9s}: {dt:8.2f} мс/шаг")

    print("выделений памяти в шагах:", lib.fuga_cuda_step_alloc_calls())


if __name__ == "__main__":
    main()
