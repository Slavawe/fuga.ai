"""CLI-прогон UnifiedStack: сравнение конфигураций backbone и full.

backbone - VSA -> W_vsa_proj -> MambaStack (петля loop_steps) -> норм. ctx ->
           байтовая голова -> backward -> AdamW стека + Adam W_vsa_proj и
           loop_step_emb (без hc_step);
full     - UnifiedStack.step: тот же путь + hc_step (KAN+OWM). H-JEPA вынесен
           в fuga/jepa_world.py и в байтовом шаге не участвует.

Одна CUDA-арена на процесс (`fuga_cuda_init` глобален), поэтому каждая
конфигурация запускается отдельным процессом. `--log` дописывается, так что два
прогона с одним и тем же `--log` дают общий отчёт.

Запуск:
  .venv/bin/python scripts/run_unified_stack.py --steps 100 --config backbone
  .venv/bin/python scripts/run_unified_stack.py --steps 100 --config full
  .venv/bin/python scripts/run_unified_stack.py --steps 100 --config backbone --loop-steps 2
"""
import argparse
import array
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fuga.cartridge_bridge import CartridgeBridge  # noqa: E402
from fuga.telemetry import (DEFAULT_DB, compare_runs, finish_run,  # noqa: E402
                            init_run, log_step, log_windows, resume_run, set_best)
from fuga.unified_stack import UnifiedStack  # noqa: E402

LN2 = math.log(2.0)
N_TRAIN_WINDOWS = 256
N_EVAL_WINDOWS = 24

# класс целевого байта для разреза bpb: пробел/таб - отступы, буквы/цифры/_ -
# идентификаторы, всё остальное (скобки, операторы, перевод строки) - синтаксис
_IDENT = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_INDENT = frozenset(b" \t")


def byte_class(b):
    if b in _INDENT:
        return "indent"
    if b in _IDENT:
        return "ident"
    return "syntax"


def load_corpus(path):
    with open(path, "rb") as f:
        return f.read()


def make_windows(data, n, start, L):
    """n невырожденных окон (>=8 разных байтов), target и позиция окна в корпусе."""
    out, pos = [], start
    while len(out) < n:
        if pos + L + 1 > len(data):
            pos = 0
        w = data[pos:pos + L]
        t = data[pos + L]
        if len(w) == L and len(set(w)) >= 8:
            out.append((w, t, pos))
        pos += L
    return out


def vram_mib():
    """Память этого процесса на GPU по nvidia-smi (None, если недоступно)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and int(parts[0]) == os.getpid():
            return int(parts[1])
    return None


class Runner:
    """Один UnifiedStack + два пути шага: backbone (свой) и full (step())."""

    def __init__(self, args, cartridge=None):
        self.full = args.config == "full"
        self.cartridge = cartridge
        # stack_lr - MambaStack AdamW; head_lr/vsa_lr - дефолты UnifiedStack
        self.us = UnifiedStack(seed=args.seed, L=args.L, stack_lr=args.lr_mamba,
                               head_lr=1e-3, vsa_lr=5e-3,
                               hybrid_every=1 if self.full else 0,
                               lambda_cos=args.lambda_cos,
                               kd_lr=args.kd_lr, loop_steps=args.loop_steps,
                               hnet=args.hnet, ratio_lambda=args.ratio_lambda,
                               hnet_init_mix=args.init_mix,
                               context_mode=args.context_mode,
                               jspace=args.jspace,
                               jepa_lambda=args.jepa_lambda,
                               coh_lambda=args.coh_lambda,
                               cartridge=cartridge)
        self.jepa_losses = []
        self.coh_losses = []
        self.owm_delta = []
        self.owm_consolidated = 0
        self.loop_ratios = []
        self.pre_norm_ratios = []
        self.cos_losses = []
        self.chunk_ratios = []
        self.boundary_ratios = []
        self.last_window_bpb = []  # per-window bpb последнего eval_bpb

    # --- общий forward до нормированного ctx (для eval) -----------------
    def _ctx(self, window):
        """Тот же forward-путь, что и в обучении (петля + H-Net), без обновлений."""
        us = self.us
        # байты окна: нужны стеку при context_mode='hourglass' (SpaceByte-маска)
        us._window = np.frombuffer(bytes(window), dtype=np.uint8)
        prefix_bits, _, _ = us._encode_prefixes(window)
        m_in = us._project_sequence(prefix_bits)
        out = us._loop_forward(m_in)
        if us.hnet is not None:
            out, _ = us.hnet.forward(out)
        return prefix_bits, us._norm_forward(out[-1].copy())

    def eval_bpb(self, windows):
        """Фиксированные окна: bpb головы на целевом байте, (mean, std) по окнам."""
        us = self.us
        losses = []
        for w, t, _ in windows:
            _, ctx_n = self._ctx(w)
            losses.append(float(us.ws.byte_head_loss(
                array.array("f", ctx_n.tobytes()), t)))
        self.last_window_bpb = [x / LN2 for x in losses]
        mean = sum(losses) / len(losses) / LN2
        if len(losses) < 2:
            return mean, 0.0
        var = sum((x / LN2 - mean) ** 2 for x in losses) / (len(losses) - 1)
        return mean, var ** 0.5

    def cart_stats(self):
        """Накопленная телеметрия картриджа: запросы, доля прошедших min_sim, слоты."""
        c = self.cartridge
        if c is None or c.searches == 0:
            return "cart: -"
        return (f"cart: req={c.searches} hit={c.hit_requests} "
                f"({c.hit_requests / c.searches:.0%}) slots={c.matched} "
                f"bytes={c.prebuffered}")

    def alloc_calls(self):
        return int(self.us.lib.fuga_cuda_step_alloc_calls())

    # --- шаг ------------------------------------------------------------
    def step(self, window, target, pos):
        if self.full:
            m = self.us.step(window, target, pos)
            self.owm_delta.append(m["owm_delta_norm"])
            self.owm_consolidated += int(m["owm_consolidated"])
            self.loop_ratios.append(m["loop_norm_ratio"])
            self.pre_norm_ratios.append(m["loop_pre_norm_ratio"])
            if self.us.hnet is not None:
                self.chunk_ratios.append(m["chunk_ratio"])
                self.boundary_ratios.append(m["boundary_ratio"])
            if m["cos_loss"] == m["cos_loss"]:
                self.cos_losses.append(m["cos_loss"])
            if m["jepa_loss"] == m["jepa_loss"]:
                self.jepa_losses.append(m["jepa_loss"])
            if m["coh_loss"] == m["coh_loss"]:
                self.coh_losses.append(m["coh_loss"])
            return m
        return self._backbone_step(window, target, pos)

    def _backbone_step(self, window, target, pos):
        """Копия пути step() без hc_step (production-код не меняем)."""
        us = self.us
        ws, dim, L = us.ws, us.dim, us.L
        prefix_bits, vsa_nnz, _ = us._encode_prefixes(window)
        m_in = us._project_sequence(prefix_bits)
        out_np = us._loop_forward(m_in)
        if us.hnet is not None:
            out_np, _ = us.hnet.forward(out_np)
            self.chunk_ratios.append(us.hnet.chunk_ratio)
            self.boundary_ratios.append(us.hnet.boundary_ratio)
        ctx_n = us._norm_forward(out_np[-1].copy())
        self.loop_ratios.append(us.loop_norm_ratio)
        self.pre_norm_ratios.append(us.loop_pre_norm_ratio)

        byte_loss = float(ws.byte_head_step(array.array("f", ctx_n.tobytes()),
                                           target, lr=us.head_lr))
        d_ctx = ws.byte_head_dctx()
        dy = np.zeros(L * dim, dtype=np.float32)
        dy[-dim:] = us._norm_backward(np.frombuffer(d_ctx, dtype=np.float32))
        cos_loss = us.kd_aux(out_np, pos, dy)
        if cos_loss == cos_loss:
            self.cos_losses.append(cos_loss)
        dy_seq = dy.reshape(L, dim)
        if us.hnet is not None:
            dy_seq = us.hnet.backward(dy_seq)
        dx_np = us._loop_backward(dy_seq)
        jepa_loss = getattr(us.stack, "last_jepa_loss", float("nan"))
        coh_loss = getattr(us.stack, "last_coh_loss", float("nan"))
        if jepa_loss == jepa_loss:
            self.jepa_losses.append(jepa_loss)
        if coh_loss == coh_loss:
            self.coh_losses.append(coh_loss)

        us._w_dw_update(prefix_bits, dx_np)
        grad_norm_vsa = float(np.linalg.norm(us._w_dw))
        grad_norm_mamba = us._mamba_grad_norm()
        us.step_count += 1
        us.stack.adamw(us.step_count, lr=us.stack_lr, wd=0.01, clip=1.0)
        us._adam_vsa()
        us._adam_kd()
        us._adam_loop()
        us._adam_beta()
        if us.hnet is not None:
            us.hnet.update(lr=us.hnet_lr)
        return {"step": us.step_count, "byte_loss": byte_loss,
                "bpb": byte_loss / LN2, "vsa_nnz": vsa_nnz,
                "grad_norm_vsa_proj": grad_norm_vsa,
                "grad_norm_mamba": grad_norm_mamba, "cos_loss": cos_loss,
                "jepa_loss": jepa_loss, "coh_loss": coh_loss,
                "alloc_calls": int(us.lib.fuga_cuda_step_alloc_calls())}


def emit(log, text):
    print(text, flush=True)
    if log is not None:
        log.write(text + "\n")
        log.flush()


def stats(xs):
    """(min, mean, max, mean последних 10) для серии значений."""
    xs = list(xs)
    tail = xs[-min(10, len(xs)):]
    return min(xs), sum(xs) / len(xs), max(xs), sum(tail) / len(tail)


def emit_ratio_stats(log, name, rows, target=None):
    """min/mean/max/last10 по каждой итерации k (rows - кортежи на шаг)."""
    k = len(rows[0])
    for i in range(k):
        lo, mean, hi, last = stats(r[i] for r in rows)
        extra = ""
        if target is not None:
            inside = sum(1 for r in rows if target[0] <= r[i] <= target[1])
            extra = f" in[{target[0]},{target[1]}]={inside}/{len(rows)}"
        emit(log, f"{name} k{i + 1}: min={lo:.4f} mean={mean:.4f} "
                  f"max={hi:.4f} last10={last:.4f}{extra}")


def lr_factor(step, steps, warmup=0, final_frac=1.0):
    """Множитель LR: линейный warmup, затем косинус до final_frac·lr.

    warmup=0 и final_frac=1 - постоянный LR (прежнее поведение).
    """
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    span = max(steps - warmup, 1)
    t = min(max((step - warmup) / span, 0.0), 1.0)
    return final_frac + (1.0 - final_frac) * 0.5 * (1.0 + math.cos(math.pi * t))


def _apply_lr_schedule(args, us, step):
    """Пересчитать LR всех оптимизаторов на шаге step (мутирует us.*_lr)."""
    if args.lr_warmup == 0 and args.lr_final == 1.0:
        return
    f = lr_factor(step, args.steps, args.lr_warmup, args.lr_final)
    us.stack_lr = args.lr_mamba * f
    us.head_lr = 1e-3 * f


def run(args):
    data = load_corpus(args.data)
    eval_data = load_corpus(args.eval_data) if args.eval_data else data
    train = make_windows(data, N_TRAIN_WINDOWS, 1024, args.L)
    eval_windows = make_windows(eval_data, args.eval_windows,
                                len(eval_data) // 2, args.L)
    cartridge = None
    if args.cartridge:
        cartridge = CartridgeBridge(args.cartridge, min_sim=args.min_sim,
                                    max_prebuffer=args.max_prebuffer)
    runner = Runner(args, cartridge=cartridge)
    first_step = 0
    if args.resume:
        hdr = runner.us.load_checkpoint(args.resume)
        first_step = runner.us.step_count
        if first_step > args.steps:
            raise ValueError(f"--resume: чекпойнт на шаге {first_step} > --steps {args.steps}")

    log = open(args.log, "a", encoding="utf-8") if args.log else None
    try:
        if args.resume:
            emit(log, f"resume: {args.resume} step={first_step}")
        emit(log, f"=== config={args.config} context_mode={args.context_mode} "
                  f"steps={args.steps} seed={args.seed} "
                  f"L={args.L} lr_mamba={args.lr_mamba} lr_jepa={args.lr_jepa} "
                  f"lr_kan={args.lr_kan} lambda_cos={args.lambda_cos} "
                  f"loop_steps={args.loop_steps} hnet={args.hnet} "
                  f"ratio_lambda={args.ratio_lambda} init_mix={args.init_mix} "
                  f"data={args.data} eval_data={args.eval_data or args.data} "
                  f"eval_windows={args.eval_windows} "
                  f"cartridge={args.cartridge or '-'} min_sim={args.min_sim} "
                  f"max_prebuffer={args.max_prebuffer} "
                  f"jspace={args.jspace} jepa_lambda={args.jepa_lambda} "
                  f"coh_lambda={args.coh_lambda} ===")
        if args.lr_jepa != 0.01 or args.lr_kan != 0.01:
            emit(log, "примечание: lr_jepa/lr_kan не применяются - H-JEPA вынесен "
                      "из step(), hc_step не принимает lr из step()")
        emit(log, "step  eval_bpb  eval_std  ms/step  alloc_calls  vram_mib  cart")

        # --eval-every вставляет eval каждые N шагов; 0 - только {0,50,100,конец}
        points = {0, 50, 100, args.steps}
        if args.eval_every > 0:
            points.update(range(0, args.steps + 1, args.eval_every))
        points = sorted(p for p in points if first_step <= p <= args.steps)
        interval_time, interval_steps = 0.0, 0
        best_bpb, best_step = float("inf"), None
        if args.resume and os.path.exists(args.best_checkpoint or ""):
            # минимум до возобновления неизвестен из чекпойнта - не перезаписываем
            best_bpb = -float("inf")
        train_bpb = [None]  # bpb последнего обучающего шага (для телеметрии)
        tele_db, run_id = None, None
        if not args.no_db:
            run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S") + "_" + args.config
            if args.resume:
                resume_run(tele_db := args.db, run_id)
            else:
                init_run(tele_db := args.db, run_id, args.context_mode,
                         vars(args), train_path=args.data, eval_path=args.eval_data)
            emit(log, f"telemetry: {args.db} run_id={run_id}")
        for i in range(first_step, args.steps + 1):
            if i in points:
                ev, ev_std = runner.eval_bpb(eval_windows)
                ms = (interval_time / interval_steps * 1000.0
                      if interval_steps else None)
                vram = vram_mib()
                emit(log, f"{i:<5} {ev:<9.4f} {ev_std:<9.4f} "
                          f"{'-' if ms is None else f'{ms:.1f}':<8} "
                          f"{runner.alloc_calls():<11} "
                          f"{'-' if vram is None else vram}  {runner.cart_stats()}")
                # строгий минимум: чекпойнт только когда bpb улучшился,
                # так что на диске всегда состояние до точки разворота
                improved = args.best_checkpoint and ev < best_bpb
                if improved:
                    best_bpb, best_step = ev, i
                    runner.us.save_checkpoint(args.best_checkpoint)
                    emit(log, f"best checkpoint: {args.best_checkpoint} "
                              f"step={i} bpb={ev:.4f}")
                # per-window bpb (те же eval-окна) для сопряжённых разностей
                for j, wb in enumerate(runner.last_window_bpb):
                    emit(log, f"perwin {i} {j} {wb:.6f}")
                if tele_db is not None:
                    cls = {"indent": [], "syntax": [], "ident": []}
                    for (_, t, _), wb in zip(eval_windows, runner.last_window_bpb):
                        cls[byte_class(t)].append(wb)
                    # eval_std - разброс bpb по окнам; в базу идёт стандартная
                    # ошибка среднего (SE = std/sqrt(N))
                    val_se = (ev_std / math.sqrt(len(eval_windows))
                              if len(eval_windows) > 1 else 0.0)
                    log_step(
                        tele_db, run_id, i,
                        train_bpb=train_bpb[0] if train_bpb[0] is not None else None,
                        val_bpb=ev, val_se=val_se,
                        bpb_indent=(sum(cls["indent"]) / len(cls["indent"])
                                    if cls["indent"] else None),
                        bpb_syntax=(sum(cls["syntax"]) / len(cls["syntax"])
                                    if cls["syntax"] else None),
                        bpb_ident=(sum(cls["ident"]) / len(cls["ident"])
                                   if cls["ident"] else None),
                        windows_over_8=sum(1 for b in runner.last_window_bpb if b > 8.0),
                        pre_norm_max=max(runner.pre_norm_ratios[-1], default=None)
                        if runner.pre_norm_ratios else None,
                        step_ms=ms)
                    log_windows(tele_db, run_id, i, runner.last_window_bpb)
                    if improved:
                        set_best(tele_db, run_id, i, ev, args.best_checkpoint)
                    if args.compare_with and args.compare_step == i:
                        emit(log, compare_runs(tele_db, run_id, args.compare_with, i))
                interval_time, interval_steps = 0.0, 0
                if i == args.steps:
                    break
            w, t, pos = train[i % len(train)]
            _apply_lr_schedule(args, runner.us, i)
            t0 = time.perf_counter()
            m = runner.step(w, t, pos)
            interval_time += time.perf_counter() - t0
            interval_steps += 1
            train_bpb[0] = m.get("bpb")
            if (args.ckpt_every > 0 and args.checkpoint
                    and runner.us.step_count % args.ckpt_every == 0):
                path = f"{args.checkpoint}.step{runner.us.step_count}"
                runner.us.save_checkpoint(path)
                emit(log, f"checkpoint: {path}")

        if runner.full:
            owm = runner.owm_delta
            emit(log, f"hybrid: owm_consolidated={runner.owm_consolidated} "
                      f"owm_delta_norm mean={sum(owm) / len(owm):.3e} "
                      f"min={min(owm):.3e}")
        if best_step is not None:
            emit(log, f"best: step={best_step} bpb={best_bpb:.4f}")
        if runner.loop_ratios:
            emit(log, f"loop: loop_steps={args.loop_steps} loop_norm_ratio")
            emit_ratio_stats(log, "loop_norm_ratio", runner.loop_ratios)
        if runner.pre_norm_ratios:
            emit(log, "loop: pre_norm_ratio (RMS остатка до post-RMSNorm "
                      "относительно входа)")
            emit_ratio_stats(log, "pre_norm_ratio", runner.pre_norm_ratios)
        if runner.chunk_ratios:
            lo, mean, hi, last = stats(runner.chunk_ratios)
            inside = sum(1 for r in runner.chunk_ratios if 0.22 <= r <= 0.28)
            emit(log, f"hnet: chunk_ratio (M/L) min={lo:.4f} mean={mean:.4f} "
                      f"max={hi:.4f} last10={last:.4f} in[0.22,0.28]="
                      f"{inside}/{len(runner.chunk_ratios)} "
                      f"boundary_ratio mean="
                      f"{sum(runner.boundary_ratios) / len(runner.boundary_ratios):.4f}")
        if runner.cos_losses:
            emit(log, f"kd: cos_loss mean="
                      f"{sum(runner.cos_losses) / len(runner.cos_losses):.6f} "
                      f"n={len(runner.cos_losses)} lambda_cos={args.lambda_cos}")
        if runner.jepa_losses:
            emit(log, f"jepa: loss mean="
                      f"{sum(runner.jepa_losses) / len(runner.jepa_losses):.6f} "
                      f"last10={sum(runner.jepa_losses[-10:]) / min(10, len(runner.jepa_losses)):.6f} "
                      f"n={len(runner.jepa_losses)} lambda={args.jepa_lambda}")
        if runner.coh_losses:
            emit(log, f"coh: loss mean="
                      f"{sum(runner.coh_losses) / len(runner.coh_losses):.6f} "
                      f"last10={sum(runner.coh_losses[-10:]) / min(10, len(runner.coh_losses)):.6f} "
                      f"n={len(runner.coh_losses)} lambda={args.coh_lambda}")
        if args.checkpoint:
            runner.us.save_checkpoint(args.checkpoint)
            emit(log, f"checkpoint: {args.checkpoint}")
    finally:
        if tele_db is not None:
            finish_run(tele_db, run_id, "DONE",
                       alloc_calls_max=runner.alloc_calls())
        if log is not None:
            log.close()
        if cartridge is not None:
            cartridge.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--L", type=int, default=64)
    p.add_argument("--lr-mamba", type=float, default=1e-3)
    p.add_argument("--lr-jepa", type=float, default=0.01)
    p.add_argument("--lr-kan", type=float, default=0.01)
    p.add_argument("--lambda-cos", type=float, default=0.0,
                   help="вес косинусного KD-лосса к кэшу учителя (0 = выкл)")
    p.add_argument("--kd-lr", type=float, default=1e-3,
                   help="lr Adam для проектора W_kd (при lambda_cos > 0)")
    p.add_argument("--data", default=os.path.join(ROOT, "data", "train_mix.bin"))
    p.add_argument("--eval-data", default=None,
                   help="корпус для eval-окон (по умолчанию --data)")
    p.add_argument("--eval-windows", type=int, default=N_EVAL_WINDOWS,
                   help="число eval-окон (SE ~ 1/sqrt(N)); для линейки val_fixed - 512")
    p.add_argument("--cartridge", default=None,
                   help="путь к .fcart: pre-buffer префикса в обучении и eval")
    p.add_argument("--min-sim", type=int, default=0,
                   help="порог сходства (биты SDR) для слотов картриджа")
    p.add_argument("--max-prebuffer", type=int, default=16,
                   help="макс. байт префикса картриджа в окне")
    p.add_argument("--config", choices=("backbone", "full"), default="full")
    p.add_argument("--context-mode", choices=("mamba", "hourglass"), default="mamba",
                   help="контекстный модуль стека: Mamba или Hourglass/SpaceByte")
    p.add_argument("--jspace", action="store_true",
                   help="J-Space Hub (K=24, Top-8) в узком месте Hourglass")
    p.add_argument("--jepa-lambda", type=float, default=0.0,
                   help="вес JEPA-лосса на J-векторе (требует --jspace)")
    p.add_argument("--coh-lambda", type=float, default=0.0,
                   help="вес штрафа когерентности слотов J-хаба (требует --jspace)")
    p.add_argument("--lr-warmup", type=int, default=0,
                   help="линейный разогрев LR на N шагов (0 - без расписания)")
    p.add_argument("--lr-final", type=float, default=1.0,
                   help="доля LR в конце косинусного затухания (1.0 - постоянный LR)")
    p.add_argument("--loop-steps", type=int, default=1,
                   help="итераций петли по MambaStack (>=1)")
    p.add_argument("--hnet", action="store_true",
                   help="включить H-Net динамический байтовый чанкер")
    p.add_argument("--ratio-lambda", type=float, default=0.2,
                   help="вес ratio loss H-Net: lambda*(M/L-0.25)^2")
    p.add_argument("--init-mix", type=float, default=0.8,
                   help="доля независимой компоненты в W_k при инициализации "
                        "(0: W_k=W_q, 1: W_k независим от W_q)")
    p.add_argument("--log", default=None)
    p.add_argument("--checkpoint", default=None,
                   help="сохранить чекпойнт UnifiedStack в этот путь после прогона")
    p.add_argument("--resume", default=None,
                   help="продолжить из чекпойнта: шаги идут от сохранённого step_count")
    p.add_argument("--ckpt-every", type=int, default=0,
                   help="периодический чекпойнт каждые N шагов (<path>.stepN); 0 - выкл")
    p.add_argument("--best-checkpoint", default=None,
                   help="перезаписывать этот чекпойнт строго при улучшении eval bpb "
                        "(сохраняется состояние до точки разворота)")
    p.add_argument("--eval-every", type=int, default=0,
                   help="eval каждые N шагов; 0 - только {0,50,100,конец}")
    p.add_argument("--max-steps", type=int, default=150,
                   help="жёсткий лимит --steps (бюджет прогона); поднимать сознательно")
    p.add_argument("--db", default=DEFAULT_DB,
                   help="SQLite-база телеметрии экспериментов")
    p.add_argument("--run-id", default=None,
                   help="имя прогона в базе (по умолчанию timestamp_конфиг)")
    p.add_argument("--no-db", action="store_true",
                   help="не писать телеметрию в базу")
    p.add_argument("--compare-with", default=None,
                   help="run_id другого прогона: напечатать парное сравнение в --compare-step")
    p.add_argument("--compare-step", type=int, default=100,
                   help="шаг для --compare-with (у обоих прогонов должен быть eval на нём)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.steps > args.max_steps:
        p.error(f"--steps > {args.max_steps} запрещено (бюджет прогона; "
                f"поднимите --max-steps сознательно)")
    run(args)


if __name__ == "__main__":
    main()
