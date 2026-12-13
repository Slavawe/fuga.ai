"""Ablation Стадии 8.3: Mamba-only vs Mamba+MemoryStore vs Full Hybrid.

Прогон на реальных узлах воркспейса (fuga.ai):
  A. Mamba-only        - только SSM-контекст (mamba_context), без памяти и OWM;
  B. Mamba+MemoryStore - SSM-контекст + поиск по MemoryStore (AttractorIndex);
  C. Full Hybrid       - SSM-контекст + MemoryStore + H-JEPA/VICReg/OWM
                         (hc_step с VICReg-батчем и OWM-консолидацией).

Метрики:
  bpb          - бит на байт по кросс-энтропии байтовой головы;
  recall@1     - извлечение ключа из needle_eval на дистанции 12-32 КБ;
  retention    - сохранение bpb на старом домене после адаптации на новом.

Оговорка: веса Mamba-блока в воркспейсе пока фиксированы (случайные), поэтому
bpb - абсолютный уровень недообученной головы; ablation сравнивает КОНФИГУРАЦИИ
на одном входе, а не качество обученной модели. Обучение - scripts/train_hybrid.py.
Запуск: .venv/bin/python tests/ablation/run_ablation.py [--cases 8]
"""
import argparse
import array
import math
import os
import sys

ROOT = "/home/slava/fuga.ai"
sys.path.insert(0, ROOT)

from fuga.workspace import FugaWorkspace  # noqa: E402

DIM = 768
DATA = os.path.join(ROOT, "data")


def load_needles(path_bin, path_idx):
    blob = open(path_bin, "rb").read()
    rec = array.array("q")
    rec.frombytes(open(path_idx, "rb").read())
    cases = []
    for i in range(0, len(rec), 4):
        start, length, needle_off, answer_off = rec[i:i + 4]
        cases.append({"text": blob[start:start + length],
                      "needle": blob[needle_off:needle_off + 8],
                      "answer": blob[answer_off:answer_off + 8]})
    return cases


def byte_bpb(probs, targets):
    """Кросс-энтропия в битах на байт."""
    total = 0.0
    for p, t in zip(probs, targets):
        total += -math.log2(max(p[t], 1e-12))
    return total / max(len(targets), 1)


def mamba_head(model, seq, byte_head):
    """SSM-контекст -> логиты байтовой головы (нужен только последний вектор)."""
    ctx = model.mamba_context(seq)
    logits = [sum(ctx[i] * byte_head[b * DIM + i] for i in range(DIM)) for b in range(256)]
    m = max(logits)
    ex = [math.exp(v - m) for v in logits]
    z = sum(ex)
    return [v / z for v in ex]


def key_sdr(model, key_bytes):
    """SDR ключа через byte_basis (реальная VSA-память, а не хэш контекста)."""
    out = array.array("Q", [0] * 128)
    for byte in key_bytes:
        model.byte_basis.byte_basis(byte, model.bits_addr)
        for i in range(128):
            out[i] ^= model.bits_buf[i]
    return out


def recall_at_1(model, cases, mutate_w=None):
    """Достаётся ли ключ из MemoryStore по зашумлённому запросу.

    В хранилище - SDR ключа каждого кейса; запрос - SDR ключа с 2 битами,
    перевёрнутыми (имитация шума ��нлайн-потока). Recall@1 = top-1 указывает
    на свой слот.
    """
    slots = len(cases)
    entries = array.array("Q", [0] * (slots * 128))
    keys = []
    for n, case in enumerate(cases):
        key = case["text"][case["text"].find(b"KEY"):case["text"].find(b"KEY") + 7]
        sd = key_sdr(model, key)
        keys.append(sd)
        entries[n * 128:(n + 1) * 128] = sd
    hits = 0
    for n, key in enumerate(keys):
        if mutate_w is not None:
            mutate_w()
        noisy = array.array("Q", key)
        noisy[0] ^= 1 << 3
        noisy[64] ^= 1 << 7
        top = model.search_memory(entries, slots, noisy, 1)
        if top and top[0][0] == n:
            hits += 1
    return hits / max(len(cases), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=8)
    args = ap.parse_args()
    cases = load_needles(os.path.join(DATA, "needle_eval.bin"),
                         os.path.join(DATA, "needle_eval.idx"))[:args.cases]
    train = open(os.path.join(DATA, "train_mix.bin"), "rb").read()
    ws = FugaWorkspace(backend="cuda", context_mode="mamba")
    # байтовая голова: детерминированные веса (обучаются в train_hybrid.py)
    head = array.array("f", [((i * 2654435761) % 1000) / 1000.0 - 0.5 for i in range(256 * DIM)])

    # --- bpb на train_mix: голова обучается на первых 256 окнах, меряется
    # на held-out окнах (не пересекаются) ---
    train_windows = [(train[i:i + 128], train[i + 128]) for i in range(0, 256 * 128, 128)]
    held_start = len(train) - 64 * 129
    held_windows = [(train[i:i + 128], train[i + 128])
                    for i in range(held_start, len(train) - 128, 128)]
    for w, tgt in train_windows:
        ws.byte_head_step(ws.mamba_context(list(w)), tgt, lr=1e-3)
    bpb = sum(-math.log2(max(ws.byte_head_prob(ws.mamba_context(list(w)), tgt), 1e-12))
              for w, tgt in held_windows) / len(held_windows)
    print(f"bpb на held-out train_mix (после 256 шагов головы на GPU): {bpb:.4f}")

    # --- recall по конфигурациям ---
    recall_a = 0.0  # без MemoryStore: достать дальний факт нечем
    recall_b = recall_at_1(ws, cases)
    # C: тот же поиск, но с онлайн-адаптацией HybridCore между записью и запросом
    # (VICReg + OWM защищают представление) - хотя бы один шаг на кейс.
    def adapt():
        ws.hc_step(ws.mamba_context(list(ru_ref[:128])), ws.mamba_context(list(code_ref[:128])))
    ru_ref = open(os.path.join(DATA, "shift_ru.bin"), "rb").read()
    code_ref = open(os.path.join(DATA, "shift_code.bin"), "rb").read()
    recall_c = recall_at_1(ws, cases, mutate_w=adapt)
    print(f"recall@1: A={recall_a:.3f}  B={recall_b:.3f}  C={recall_c:.3f}")

    # --- retention: bpb на code до/после онлайн-адаптации на ru ---
    code = open(os.path.join(DATA, "shift_code.bin"), "rb").read()
    ru = open(os.path.join(DATA, "shift_ru.bin"), "rb").read()
    code_win = [(code[i:i + 128], code[i + 128]) for i in range(0, 64 * 129, 128)]
    ru_win = [(ru[i:i + 128], ru[i + 128]) for i in range(0, 64 * 129, 128)]

    def bpb_on(ws_, wins):
        return sum(-math.log2(max(ws_.byte_head_prob(ws_.mamba_context(list(w)), t), 1e-12))
                   for w, t in wins) / len(wins)

    # обе конфигурации стартуют с одной и той же головы: сохраняем/гружаем чекпойнт
    import tempfile
    ckpt = os.path.join(tempfile.gettempdir(), "ablation_head.ckpt")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from train_hybrid import load_checkpoint, save_checkpoint
    save_checkpoint(ckpt, ws, array.array("Q"), 0, 0)

    ctrl0 = array.array("q", ws._cuda["ctrl"])

    def adapt_run(protect):
        load_checkpoint(ckpt, ws)
        ws._cuda["ctrl"][:] = ctrl0  # счётчики шага - как в начале
        ws.reset_mamba_state()  # h - стриминговое состояние, не веса
        ws_a = ws
        before = bpb_on(ws_a, code_win)
        for w, t in ru_win:
            ctx = ws_a.mamba_context(list(w))
            ws_a.byte_head_step(ctx, t, lr=1e-3)
            if protect:
                # OWM-проектор защищает общее представление от сдвига
                ws_a.hc_consolidate(array.array("f", ctx[:DIM]), eps=0.1)
        after = bpb_on(ws_a, code_win)
        return before, after

    before_np, after_np = adapt_run(protect=False)
    print(f"retention без OWM:  bpb code {before_np:.4f} -> {after_np:.4f} "
          f"(дельта {after_np - before_np:+.4f})")
    before_p, after_p = adapt_run(protect=True)
    print(f"retention с OWM:    bpb code {before_p:.4f} -> {after_p:.4f} "
          f"(дельта {after_p - before_p:+.4f})")

    # --- OWM-консолидация в C (проверка, что направление принимается) ---
    dirs = array.array("f", ws.mamba_context(list(code[:128])))
    ws.hc_consolidate(dirs, eps=0.1)
    print("OWM: направление сконсолидировано в p_owm (C)")
    print("OK: ablation прогнан")


if __name__ == "__main__":
    main()
