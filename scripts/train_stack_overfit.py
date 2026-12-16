"""Overfit 6-слойного Mamba-стека на фиксированном чанке: критерий bpb < 0.5.

Стек и байтовая голова живут в одной резидентной CUDA-арене: раскладка
FugaWorkspace идёт первой, стек - после неё. Шаг:
  окно L байт -> стек -> латент последней позиции -> байтовая голова
  (CE + AdamW головы) -> dctx -> backward стека -> AdamW стека.

Запуск: .venv/bin/python scripts/train_stack_overfit.py --steps 2000
"""
import argparse
import array
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fuga.mamba_stack import MambaStack  # noqa: E402
from train_hybrid import load_checkpoint, save_checkpoint  # noqa: E402
from fuga.workspace import FugaWorkspace  # noqa: E402

DIM = 768
L = 64
ARENA_BYTES = 2048 * 1024 * 1024  # 40M-стек не влезает в 512 МБ


def bpb(loss):
    return loss / math.log(2.0)


def fill_window(x, chunk):
    for t, v in enumerate(chunk):
        base = t * DIM
        for d in range(DIM):
            x[base + d] = v / 255.0 - 0.5


def eval_bpb(ws, stack, x, raw, starts):
    """bpb на ФИКСИРОВАННЫХ окнах: без обновления весов, те же данные всегда."""
    total, n = 0.0, 0
    for wi in starts:
        fill_window(x, raw[wi * L:(wi + 1) * L])
        out = stack.forward(x)
        for t in range(L):
            ctx = array.array("f", out[t * DIM:(t + 1) * DIM])
            norm = math.sqrt(sum(v * v for v in ctx)) or 1.0
            for i in range(DIM):
                ctx[i] /= norm
            total += ws.byte_head_loss(ctx, raw[wi * L + t + 1])
            n += 1
    return total / n


def group_grads(stack):
    """max|grad| по группам параметров слоя 0 и 5."""
    out = {}
    for l in (0, 5):
        for name, cnt in (("dw_in", 2 * stack.di * stack.dim), ("dw_out", stack.dim * stack.di),
                          ("da", stack.di * stack.ds), ("db", stack.L * stack.ds),
                          ("dc", stack.L * stack.ds), ("ddelta", stack.L * stack.di)):
            g = stack._download(f"l{l}_{name}", cnt)
            out[f"l{l}_{name}"] = max(abs(v) for v in g)
    return out


def lr_at(step, args):
    """warmup линейно, затем cosine до lr_final."""
    if step < args.warmup:
        return args.lr_stack * (step + 1) / args.warmup
    prog = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.lr_final + 0.5 * (args.lr_stack - args.lr_final) * (1 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr-stack", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--data", default="data/train_mix.bin")
    ap.add_argument("--bytes", type=int, default=65536)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--log", default="train_stack_loss.txt", help="куда писать лосс по шагам")
    ap.add_argument("--di", type=int, default=768, help="d_inner (влияет на число параметров)")
    ap.add_argument("--ckpt", default="", help="куда сохранять FUGA2CKP (пусто - не сохранять)")
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="продолжить с --ckpt")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr-final", type=float, default=5e-6)
    ap.add_argument("--target-bpb", type=float, default=0.5)
    args = ap.parse_args()

    raw = open(os.path.join(ROOT, args.data), "rb").read(args.bytes)
    windows = len(raw) // L - 1
    print(f"данные: {len(raw)} байт, окон {windows} по {L}")

    ws = FugaWorkspace(backend="cuda", context_mode="mamba")
    lib = ws._cuda["lib"]
    stack_off = (ws._cuda_layout_bytes + 255) // 256 * 256
    stack = MambaStack(lib, stack_off, dim=DIM, layers=6, L=L, di=args.di)
    total = stack_off + stack.end
    weight_names = ("w_in", "w_conv", "w_out", "a", "b", "c", "delta", "gain")
    n_params = sum(cnt for name, cnt in stack.per_layer if name in weight_names) * stack.layers
    print(f"параметров в стеке: {n_params:,} ({n_params / 1e6:.1f}M), di={args.di}")
    print(f"арена: workspace {ws._cuda_layout_bytes} + стек {stack.end} = {total} байт")
    assert total <= ARENA_BYTES, total

    x = array.array("f", [0.0] * (L * DIM))
    eval_starts = list(range(0, windows, max(1, windows // args.eval_windows)))[:args.eval_windows]
    print(f"eval: {len(eval_starts)} фиксированных окон")
    dy = array.array("f", [0.0] * (L * DIM))
    start_step = 0
    if args.resume:
        if not args.ckpt:
            raise SystemExit("--resume требует --ckpt")
        header = load_checkpoint(args.ckpt, ws, array.array("Q", [0] * (1024 * 128)),
                                 stack=(stack_off, stack.end))
        start_step = header["step"] + 1
        print(f"resume: шаг {start_step}")
    logf = open(args.log, "a")
    step = start_step
    t0 = time.perf_counter()
    losses = []
    while step < start_step + args.steps:
        wi = step % windows
        window = raw[wi * L:(wi + 1) * L]
        target = raw[(wi + 1) * L]
        for t, v in enumerate(window):
            base = t * DIM
            # байт в [-0.5, 0.5]: иначе residual-поток из сырых значений
            # (~100 на канал) подавляет выход блока и контекст не видит префикс
            for d in range(DIM):
                x[base + d] = v / 255.0 - 0.5
        out = stack.forward(x)
        # loss по всем L позициям окна: t -> байт raw[wi*L + t + 1]
        for i in range(L * DIM):
            dy[i] = 0.0
        batch_loss = 0.0
        for t in range(L):
            ctx = array.array("f", out[t * DIM:(t + 1) * DIM])
            norm = math.sqrt(sum(v * v for v in ctx)) or 1.0
            for i in range(DIM):
                ctx[i] /= norm
            batch_loss += ws.byte_head_step(ctx, raw[wi * L + t + 1], lr=args.lr_head)
            # обратный проход через y = x/||x||: dx = (dy - (y·dy)·y)/||x||
            d_ctx = ws.byte_head_dctx()
            proj = sum(a * b for a, b in zip(ctx, d_ctx))
            for i in range(DIM):
                dy[t * DIM + i] = (d_ctx[i] - proj * ctx[i]) / norm / L
        losses.append(batch_loss / L)
        logf.write(f"{step} {batch_loss / L:.6f}\n")
        logf.flush()
        stack.backward(dy)
        stack.adamw(step + 1, lr=lr_at(step, args))
        if args.ckpt and args.ckpt_every and (step + 1) % args.ckpt_every == 0:
            # стек лежит отдельным регионом арены, поэтому io чекпойнта его не
            # содержит - передаём секцию stack явно
            save_checkpoint(args.ckpt, ws, array.array("Q", [0] * (1024 * 128)), 0,
                            step, stack=(stack_off, stack.end))
            print(f"  чекпойнт: {args.ckpt} (шаг {step})")
        step += 1
        if step % args.eval_every == 0:
            ev = eval_bpb(ws, stack, x, raw, eval_starts)
            dt = time.perf_counter() - t0
            gg = group_grads(stack)
            print(f"шаг {step}: train-bpb {bpb(sum(losses[-args.eval_every:]) / args.eval_every):.4f} "
                  f"eval-bpb {bpb(ev):.4f} ({step / dt:.1f} шаг/с)")
            print("   max|grad| " + " ".join(f"{k}={v:.1e}" for k, v in gg.items()))
            if bpb(ev) < args.target_bpb:
                print(f"ЦЕЛЬ: eval-bpb {bpb(ev):.4f} < {args.target_bpb}")
                return
    logf.close()
    recent = losses[-args.eval_every:]
    mean = sum(recent) / len(recent)
    print(f"финал: bpb {bpb(mean):.4f} (цель {args.target_bpb})")


if __name__ == "__main__":
    main()
