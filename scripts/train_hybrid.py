"""Цикл прогрева гибридного движка fuga.ai (Стадия 8.3).

Потоковое обучение байтовой головы на GPU вместе с онлайн-шагами HybridCore
(VICReg + OWM) и наполнением MemoryStore. Корпус - формат train_mix.bin/.idx
(генератор: tests/ablation/make_ablation_data.py).

Запуск:
  .venv/bin/python scripts/train_hybrid.py --steps 2000 --L 1024 --batch 4
Критерии: RSS загрузчика < 1.5 ГБ (mmap-срезы), пик VRAM < 4.5 ГБ,
fuga_cuda_step_alloc_calls == 0, чекпойнт reload даёт идентичный выход.
"""
import argparse
import array
import ctypes
import json
import os
import resource
import sys
import time

ROOT = "/home/slava/fuga.ai"
sys.path.insert(0, ROOT)

from fuga.workspace import FugaWorkspace  # noqa: E402

DIM = 768


class StreamLoader:
    """mmap-срезы корпуса: RSS не растёт с размером файла."""

    def __init__(self, data_path, idx_path):
        self.data = open(data_path, "rb")
        self.idx = array.array("q")
        self.idx.frombytes(open(idx_path, "rb").read())
        self.size = os.path.getsize(data_path)

    def window(self, pos, length):
        self.data.seek(pos % (self.size - length))
        return self.data.read(length)

    def domain_at(self, pos):
        best = 0
        for n in range(0, len(self.idx), 2):
            if self.idx[n] <= pos:
                best = int(self.idx[n + 1])
            else:
                break
        return best


def valid_utf8_prefix(data):
    """Длина префикса, который не рвёт многобайтовые символы UTF-8."""
    end = len(data)
    for back in range(0, 4):
        try:
            data[:end - back].decode("utf-8")
            return end - back
        except UnicodeDecodeError:
            continue
    return end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--L", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--ckpt", default="checkpoints/fuga_v2_mamba.safetensors")
    ap.add_argument("--data", default="data/train_mix.bin")
    ap.add_argument("--idx", default="data/train_mix.idx")
    ap.add_argument("--resume", action="store_true",
                    help="продолжить с --ckpt: шаг, ctrl, голова, MemoryStore")
    args = ap.parse_args()
    if os.path.dirname(args.ckpt):
        os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    loader = StreamLoader(args.data, args.idx)
    ws = FugaWorkspace(backend="cuda", context_mode="mamba")
    lib, off = ws._cuda["lib"], ws._cuda["off"]
    dim = ws.dim
    # MemoryStore: слоты контекстов (вытеснение по кругу)
    slots_max = 1024
    entries = array.array("Q", [0] * (slots_max * 128))
    slots_used = 0
    start_step = 0
    if args.resume:
        header = load_checkpoint(args.ckpt, ws, entries)
        slots_used = header["slots_used"]
        start_step = header["step"] + 1
        print(f"resume: шаг {start_step}, слотов {slots_used}, dim {header['dim']}")
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    bytes_seen = 0
    losses = []
    pos = start_step * args.batch * args.L  # resume продолжает корпус с той же точки
    for step in range(start_step, start_step + args.steps):
        for b in range(args.batch):
            raw = loader.window(pos, args.L + 1)
            pos += args.L
            ctx = ws.mamba_context(list(raw[:args.L]))
            target = raw[args.L]
            loss = ws.byte_head_step(ctx, target, lr=args.lr)
            losses.append(loss)
            bytes_seen += args.L
        # онлайн-консолидация: HybridCore + OWM раз в 8 шагов
        if step % 8 == 7:
            z_ctx = ctx
            z_tgt = ws.mamba_context(list(raw[1:args.L + 1]))
            ws.hc_step(z_ctx, z_tgt)
            ws.hc_consolidate(array.array("f", z_tgt[:dim]), eps=0.1)
        # MemoryStore: отпечаток контекста в слот с вытеснением
        slot = slots_used % slots_max
        for i in range(128):
            v = 0
            for c in ctx[(i * 6) % dim:(i * 6) % dim + 6]:
                v = (v * 31 + int((c + 1.0) * 1000) + 7) & 0xFFFFFFFFFFFFFFFF
            entries[slot * 128 + i] = v
        slots_used += 1
        if (step + 1) % args.ckpt_every == 0:
            save_checkpoint(args.ckpt, ws, entries, slots_used, step)
            print(f"шаг {step + 1}/{start_step + args.steps}: loss {sum(losses[-args.batch:]) / args.batch:.4f} "
                  f"({bytes_seen / (time.perf_counter() - t0) / 1024:.1f} КБ/с), чекпойнт сохранён")
    dt = time.perf_counter() - t0
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    allocs = lib.fuga_cuda_step_alloc_calls()
    print(f"итого: {args.steps} шагов, {bytes_seen / dt / 1024:.1f} КБ/с, "
          f"loss {sum(losses[-min(10, len(losses)):]) / min(10, len(losses)):.4f}")
    print(f"RSS: {rss0 / 1024:.0f} -> {rss1 / 1024:.0f} МБ; выделений в шагах: {allocs}")
    # reload: чекпойнт -> арена -> тот же выход
    if args.steps > 0:
        save_checkpoint(args.ckpt, ws, entries, slots_used, start_step + args.steps - 1)
    probe = array.array("f", [0.01 * (i % 17) for i in range(dim)])
    before = ws.byte_head_loss(probe, 65)
    load_checkpoint(args.ckpt, ws)
    after = ws.byte_head_loss(probe, 65)
    print(f"reload: loss до {before:.6f}, после {after:.6f}, |diff| {abs(before - after):.3e}")
    assert abs(before - after) <= 1e-5, (before, after)
    assert allocs == 0, allocs
    # генерация с UTF-8-маской
    text = generate(ws, "def scan(h, x):\n".encode(), 48)
    print(f"генерация: {text!r}")


CHECKPOINT_VERSION = 2


def save_checkpoint(path, ws, entries, slots_used, step, stack=None):
    """Атомарный чекпойнт FUGA2CKP v2: арена + голова + AdamW + MemoryStore.

    Секции в порядке записи: io | ctrl | head | bh_m1 | bh_m2 | memory.
    `io` содержит обученные веса арены (w_local, w_patch, p_owm, kan_w),
    `bh_m1`/`bh_m2` - моменты AdamW головы, без них resume не эквивалентен
    непрерывному обучению.
    """
    tmp = path + ".tmp"
    lib, off = ws._cuda["lib"], ws._cuda["off"]

    def pull(name, count):
        buf = array.array("f", [0.0] * count)
        lib.fuga_cuda_download(off[name], ctypes.c_void_p(buf.buffer_info()[0]),
                               count * 4)
        return buf

    io = array.array("f", [0.0] * len(ws.hc_io))
    lib.fuga_cuda_download(off["io"], ctypes.c_void_p(io.buffer_info()[0]), len(io) * 4)
    ctrl = array.array("q", ws._cuda["ctrl"])
    head = pull("bh_w", 256 * ws.dim)
    m1 = pull("bh_m1", 256 * ws.dim)
    m2 = pull("bh_m2", 256 * ws.dim)
    # состояние Mamba-контекста (переносится между вызовами, поэтому без него
    # resume не эквивалентен непрерывному обучению)
    mamba_h = (array.array("f", ws._mamba_state["h"])
               if ws._mamba_state is not None else array.array("f"))
    sections = [("io", io), ("ctrl", ctrl), ("head", head),
                ("bh_m1", m1), ("bh_m2", m2), ("memory", entries),
                ("mamba_h", mamba_h)]
    if stack is not None:
        # stack = (смещение, длина) региона MambaStack в арене. В регионе сразу
        # веса, градиенты, моменты AdamW и scratch, поэтому секция одна.
        stack_off, stack_len = stack
        raw = array.array("B", bytes(stack_len))
        lib.fuga_cuda_download(stack_off, ctypes.c_void_p(raw.buffer_info()[0]), stack_len)
        sections.append(("stack", raw))
    header = json.dumps({
        "format_version": CHECKPOINT_VERSION,
        "dim": ws.dim, "io": len(io), "ctrl": len(ctrl),
        "slots_used": slots_used, "step": step, "bh_t": ws._bh_t,
        "backend": ws.backend, "context_mode": ws.context_mode,
        "sections": [[name, len(buf) * buf.itemsize] for name, buf in sections],
    }).encode()
    with open(tmp, "wb") as f:
        f.write(b"FUGA2CKP")
        f.write(len(header).to_bytes(4, "little"))
        f.write(header)
        for _, buf in sections:
            f.write(buf.tobytes())
    os.replace(tmp, path)


def load_checkpoint(path, ws, entries=None, stack=None):
    """Читает FUGA2CKP v1/v2. entries (array('Q')) восстанавливает MemoryStore.

    v1 не содержит моментов AdamW головы и bh_t: после resume оптимизатор
    головы стартует заново (печатается предупреждение).
    """
    lib, off = ws._cuda["lib"], ws._cuda["off"]
    with open(path, "rb") as f:
        assert f.read(8) == b"FUGA2CKP"
        hlen = int.from_bytes(f.read(4), "little")
        assert 0 < hlen < (1 << 20), hlen
        header = json.loads(f.read(hlen))
        version = header.get("format_version", 1)
        io = array.array("f")
        ctrl = array.array("q")
        head = array.array("f")
        m1 = m2 = None
        memory = b""
        mamba_h = b""
        stack_raw = b""
        if version == 1:
            raw = f.read(header["io"] * 4)
            assert len(raw) == header["io"] * 4, "короткое чтение io"
            io.frombytes(raw)
            raw = f.read(header["ctrl"] * 8)
            assert len(raw) == header["ctrl"] * 8, "короткое чтение ctrl"
            ctrl.frombytes(raw)
            raw = f.read(256 * header["dim"] * 4)
            assert len(raw) == 256 * header["dim"] * 4, "короткое чтение head"
            head.frombytes(raw)
            memory = f.read()
        else:
            blobs = {}
            for name, nbytes in header["sections"]:
                raw = f.read(nbytes)
                assert len(raw) == nbytes, (name, len(raw), nbytes)
                blobs[name] = raw
            io.frombytes(blobs["io"])
            ctrl.frombytes(blobs["ctrl"])
            head.frombytes(blobs["head"])
            m1 = array.array("f")
            m1.frombytes(blobs["bh_m1"])
            m2 = array.array("f")
            m2.frombytes(blobs["bh_m2"])
            memory = blobs["memory"]
            mamba_h = blobs["mamba_h"]
            stack_raw = blobs.get("stack", b"")

    assert header["dim"] == ws.dim, (header["dim"], ws.dim)
    assert header["backend"] == ws.backend, (header["backend"], ws.backend)
    assert header["context_mode"] == ws.context_mode, (header["context_mode"], ws.context_mode)
    assert header["io"] == len(ws.hc_io), (header["io"], len(ws.hc_io))
    assert header["ctrl"] == len(ws._cuda["ctrl"]), (header["ctrl"], len(ws._cuda["ctrl"]))
    ws.hc_io[:] = io
    ws._cuda["ctrl"][:] = ctrl
    lib.fuga_cuda_upload(off["io"], ctypes.c_void_p(ws.hc_io_addr), len(io) * 4)
    lib.fuga_cuda_upload(off["ctrl"], ctypes.c_void_p(ws._cuda["ctrl"].buffer_info()[0]),
                         len(ctrl) * 8)
    lib.fuga_cuda_upload(off["bh_w"], ctypes.c_void_p(head.buffer_info()[0]), len(head) * 4)
    if m1 is None:
        print("ВНИМАНИЕ: чекпойнт v1 - моменты AdamW головы и bh_t не восстановлены")
    else:
        lib.fuga_cuda_upload(off["bh_m1"], ctypes.c_void_p(m1.buffer_info()[0]), len(m1) * 4)
        lib.fuga_cuda_upload(off["bh_m2"], ctypes.c_void_p(m2.buffer_info()[0]), len(m2) * 4)
        ws._bh_t = int(header["bh_t"])
    if entries is not None:
        assert len(memory) == len(entries) * 8, (len(memory), len(entries) * 8)
        entries[:] = array.array("Q", memory)
    if stack is not None and stack_raw:
        stack_off, stack_len = stack
        assert len(stack_raw) == stack_len, (len(stack_raw), stack_len)
        buf = array.array("B", stack_raw)
        lib.fuga_cuda_upload(stack_off, ctypes.c_void_p(buf.buffer_info()[0]), stack_len)
    if mamba_h:
        restored = array.array("f")
        restored.frombytes(mamba_h)
        if ws._mamba_state is not None:
            ws._mamba_state["h"][:] = restored
        else:
            ws._pending_mamba_h = restored
    return header


def generate(ws, prompt, n_bytes, temperature=0.8, top_k=8):
    """Жадное/топ-k сэмплирование байтов с маской валидного UTF-8-префикса."""
    import math
    import random
    rng = random.Random(1234)
    out = bytearray(prompt)
    for _ in range(n_bytes):
        ctx = ws.mamba_context(list(out))
        logits = ws.byte_head_logits(ctx)
        order = sorted(range(256), key=lambda b: logits[b], reverse=True)[:top_k]
        # маска: байт допустим, если префикс остаётся валидным UTF-8
        allowed = [b for b in order if valid_utf8_prefix(bytes(out) + bytes([b])) == len(out) + 1]
        if not allowed:
            break
        mx = max(logits[b] for b in allowed)
        weights = [math.exp((logits[b] - mx) / temperature) for b in allowed]
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        for b, wt in zip(allowed, weights):
            acc += wt
            if acc >= r:
                out.append(b)
                break
    return bytes(out).decode("utf-8", errors="replace")


if __name__ == "__main__":
    main()
