"""Клиент Python -> Mojo для apply_w. Эталон: examples/apply_w_ref.rs (sum_q = 27712511).

Без numpy: array.array('f') отдаёт плоский буфер Float32, адрес берётся из
buffer_info(). Владелец буфера — Python; Mojo пишет в него по адресу.
"""
import array
import math
import sys
import time

MOJO_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, MOJO_DIR)

import mojo.importer  # noqa: E402
import apply_w_py  # noqa: E402

DIM = 768
REF_SUM_Q = 27712511
TOL = 20


def mojo_matvec(w, x, y, dim):
    assert len(w) == dim * dim and len(x) == dim and len(y) == dim
    wa, _ = w.buffer_info()
    xa, _ = x.buffer_info()
    ya, _ = y.buffer_info()
    apply_w_py.matvec(wa, xa, ya, dim)


def check_dim(dim):
    """Сверка с чистым Python-эталоном на любом dim, включая не кратные 8."""
    w = array.array("f", [float((i * 2654435761) % 10007) / 10007.0 for i in range(dim * dim)])
    x = array.array("f", [float((i * 40503) % 997) / 997.0 for i in range(dim)])
    y = array.array("f", [0.0] * dim)
    mojo_matvec(w, x, y, dim)
    ref = [sum(w[o * dim + i] * x[i] for i in range(dim)) for o in range(dim)]
    scale = max(1.0, max(abs(v) for v in ref))
    worst = max(abs(a - b) for a, b in zip(y, ref))
    assert worst <= 1e-4 * scale, f"dim={dim}: max|diff|={worst} > допуска"
    print(f"dim={dim:4d}: max|diff|={worst:.3e} (scale {scale:.3e}) ok")


def main():
    for dim in (1, 5, 8, 13, 64):
        check_dim(dim)

    w = array.array("f", [float((i * 2654435761) % 10007) / 10007.0 for i in range(DIM * DIM)])
    x = array.array("f", [float((i * 40503) % 997) / 997.0 for i in range(DIM)])
    y = array.array("f", [0.0] * DIM)

    mojo_matvec(w, x, y, DIM)
    norm = math.sqrt(sum(v * v for v in y))
    sum_q = sum(round(v / norm * 1e6) for v in y)
    print(f"sum_q: {sum_q} (эталон {REF_SUM_Q}, допуск {TOL})")
    assert abs(sum_q - REF_SUM_Q) <= TOL, "расхождение с Rust-эталоном"

    reps = 100
    t0 = time.perf_counter()
    for _ in range(reps):
        mojo_matvec(w, x, y, DIM)
    dt = (time.perf_counter() - t0) / reps * 1000
    print(f"matvec через Python->Mojo: {dt:.3f} мс/вызов")
    print("OK")


if __name__ == "__main__":
    main()
