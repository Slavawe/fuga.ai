"""Сквозная сверка градиента связки stack -> norm -> byte_head -> CE.

Проверяет аналитические l5_dw_out и l0_dw_in против центральной разности
по полному лоссу. Запуск:
  .venv/bin/python tests/parity/head_stack_grad_check.py
"""
import array
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from fuga.mamba_stack import MambaStack  # noqa: E402
from fuga.workspace import FugaWorkspace  # noqa: E402

DIM, L = 768, 64
EPS_LIST = (1e-2, 1e-3)


def main():
    raw = open(os.path.join(ROOT, "data/train_mix.bin"), "rb").read(65536)
    window = raw[:L]
    target = raw[L]
    x = array.array("f", [0.0] * (L * DIM))
    for t, v in enumerate(window):
        for d in range(DIM):
            x[t * DIM + d] = v / 255.0 - 0.5

    ws = FugaWorkspace(backend="cuda", context_mode="mamba")
    lib = ws._cuda["lib"]
    stack = MambaStack(lib, (ws._cuda_layout_bytes + 255) // 256 * 256, dim=DIM, layers=6, L=L)

    def loss_ctx():
        out = stack.forward(x)
        ctx = array.array("f", out[(L - 1) * DIM:L * DIM])
        norm = math.sqrt(sum(v * v for v in ctx)) or 1.0
        for i in range(DIM):
            ctx[i] /= norm
        return ws.byte_head_loss(ctx, target), ctx, norm

    loss, ctx, norm = loss_ctx()
    print(f"loss = {loss:.6f}")

    # аналитический градиент от головы через нормировку в стек
    ws.byte_head_loss(ctx, target)  # градиент головы в bh_logits
    d_ctx = ws.byte_head_dctx()
    proj = sum(a * b for a, b in zip(ctx, d_ctx))
    for i in range(DIM):
        d_ctx[i] = (d_ctx[i] - proj * ctx[i]) / norm
    dy = array.array("f", [0.0] * (L * DIM))
    dy[(L - 1) * DIM:L * DIM] = d_ctx
    stack.backward(dy)

    for grad_name, weight_name, count in (("l5_dw_out", "l5_w_out", DIM * DIM),
                                         ("l0_dw_in", "l0_w_in", 2 * DIM * DIM)):
        grad = stack._download(grad_name, count)
        k = max(range(count), key=lambda i: abs(grad[i]))
        print(f"\n{grad_name}: max|g|={abs(grad[k]):.3e} в индексе {k}")
        weights = stack._download(weight_name, count)
        orig = weights[k]
        for eps in EPS_LIST:
            weights[k] = orig + eps
            stack._upload(weight_name, array.array("f", weights))
            lp = loss_ctx()[0]
            weights[k] = orig - eps
            stack._upload(weight_name, array.array("f", weights))
            lm = loss_ctx()[0]
            weights[k] = orig
            stack._upload(weight_name, array.array("f", weights))
            fd = (lp - lm) / (2 * eps)
            rel = abs(fd - grad[k]) / max(abs(fd), abs(grad[k]), 1e-12)
            print(f"  eps={eps:g}: fd={fd:+.6e} analytic={grad[k]:+.6e} rel={rel:.2e}")


if __name__ == "__main__":
    main()
