"""Генерация корпуса для ablation/прогрева Стадии 8.3 (детерминированно).

Датасетов HF в окружении нет, поэтому корпус собирается из встроенных
фрагментов RU/EN/ZH/кода - формат тот же (train_mix.bin + train_mix.idx),
на который рассчитаны run_ablation.py и scripts/train_hybrid.py.

Выход (по умолчанию data/):
  train_mix.bin / train_mix.idx   смешанный поток; idx: записи (offset, domain)
  needle_eval.bin                haystack 12-32 КБ + уникальный ключ и запрос
  needle_eval.idx                записи (offset, length, needle_off, answer)
  shift_code.bin shift_ru.bin shift_cpp.bin  пакеты доменов для сдвига
Запуск: .venv/bin/python tests/ablation/make_ablation_data.py [--mb 2]
"""
import argparse
import array
import os
import random

DOMAINS = {}

DOMAINS["ru"] = (
    "Стадия восемь: гибридный движок объединяет рекуррентную память Mamba, "
    "хранилище воспоминаний и защиту представлений от забывания. "
    "Краткое повторение сохраняет контекст на длинных дистанциях. "
)
DOMAINS["en"] = (
    "Stage eight joins recurrent memory, a memory store and representation "
    "protection against catastrophic forgetting. Rehearsal keeps the context "
    "alive across long distances. "
)
DOMAINS["zh"] = "第八阶段把循环记忆、记忆存储和防止遗忘的表示保护结合起来。复习让上下文在长距离上保持有效。"
DOMAINS["code"] = (
    "def scan(h, x, a, b):\n"
    "    return a * h + b * x\n\n"
    "int dot(const float* a, const float* b, int n) {\n"
    "    float acc = 0.0f;\n"
    "    for (int i = 0; i < n; ++i) acc += a[i] * b[i];\n"
    "    return acc;\n"
    "}\n"
)
DOMAINS["cpp"] = (
    "#include <vector>\n"
    "template <typename T> T sum(const std::vector<T>& v) {\n"
    "    T acc{};\n"
    "    for (const auto& x : v) acc += x;\n"
    "    return acc;\n"
    "}\n"
)


def make_train_mix(path_bin, path_idx, target_bytes, seed):
    rng = random.Random(seed)
    domains = ["ru", "en", "zh", "code"]
    weights = [0.25, 0.25, 0.10, 0.40]
    idx = array.array("q")
    blob = bytearray()
    while len(blob) < target_bytes:
        dom = rng.choices(domains, weights)[0]
        text = DOMAINS[dom].encode("utf-8")
        # куски разной длины, чтобы границы доменов не выравнивались
        cut = rng.randint(len(text) // 3, len(text))
        piece = text[:cut]
        idx.extend((len(blob), domains.index(dom)))
        blob.extend(piece)
    blob = blob[:target_bytes]
    with open(path_bin, "wb") as f:
        f.write(blob)
    idx.tofile(open(path_idx, "wb"))
    return len(blob), len(idx) // 2


def make_needle_eval(path_bin, path_idx, cases, seed):
    rng = random.Random(seed)
    blob = bytearray()
    rec = array.array("q")
    for c in range(cases):
        gap = rng.randint(12 * 1024, 32 * 1024)
        filler_dom = ["ru", "en", "code"][c % 3]
        filler = (DOMAINS[filler_dom].encode("utf-8") * (gap // 20 + 1))[:gap]
        key = f"KEY{c:04d}".encode()
        val = f"VAL{c:04d}x{c * 7 % 97:02d}".encode()
        start = len(blob)
        blob.extend(filler)
        needle_off = len(blob)
        blob.extend(b" " + key + b"=" + val + b" ")
        blob.extend(filler[:gap // 2])
        blob.extend(b"\n?" + key + b"->")
        answer_off = len(blob)
        blob.extend(val)
        blob.extend(b"\n")
        rec.extend((start, len(blob) - start, needle_off, answer_off))
    with open(path_bin, "wb") as f:
        f.write(blob)
    rec.tofile(open(path_idx, "wb"))
    return len(blob), cases


def make_shift(path, domain, size, seed):
    rng = random.Random(seed)
    text = DOMAINS[domain].encode("utf-8")
    blob = bytearray()
    while len(blob) < size:
        blob.extend(text)
    blob = blob[:size]
    with open(path, "wb") as f:
        f.write(blob)
    return len(blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=2.0, help="размер train_mix в МБ")
    ap.add_argument("--needles", type=int, default=32)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    target = int(args.mb * 1024 * 1024)
    n, recs = make_train_mix(os.path.join(args.out, "train_mix.bin"),
                             os.path.join(args.out, "train_mix.idx"), target, 7)
    print(f"train_mix.bin: {n} байт, {recs} записей")
    nb, cases = make_needle_eval(os.path.join(args.out, "needle_eval.bin"),
                                os.path.join(args.out, "needle_eval.idx"), args.needles, 11)
    print(f"needle_eval.bin: {nb} байт, {cases} кейсов")
    for dom in ("code", "ru", "cpp"):
        size = make_shift(os.path.join(args.out, f"shift_{dom}.bin"), dom, 256 * 1024, 13)
        print(f"shift_{dom}.bin: {size} байт")


if __name__ == "__main__":
    main()
