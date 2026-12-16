#!/usr/bin/env python3
"""Charcoal: байтовый корпус для предобучения Fuga.

Микс по байтам: 40% код, 35% проза (EN+RU), 15% связки контекст->запрос->ответ,
10% рассуждения. Всё приводится к валидному UTF-8 с "\\n", документы
дедуплицируются по хэшам n-грамм, из текста вычищаются лицензионные шапки,
длинные base64/hex-дампы и строки с высокой долей непечатных байт.

Сырьё качается ПРЯМЫМИ файлами шардов через hf_hub_download в локальный кэш
`data/charcoal/_raw_cache/` (повторный прогон берёт файл с диска, не из сети);
на 429/5xx - экспоненциальный backoff. HF datasets-server (там были 429) больше
не используется: в этом окружении нет `datasets`, `pyarrow` и `pandas`, поэтому
parquet-датасеты не читаются, и в SOURCES только json/jsonl/json.gz файлы.

Документы делятся на train/val/test целиком, по границам документов: один
документ попадает ровно в один сплит, поэтому test не пересекается с train/val.

Запуск:
  .venv/bin/python scripts/build_charcoal_dataset.py --target-mb 60 --out data/charcoal
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter

import numpy as np
from huggingface_hub import hf_hub_download

try:
    from huggingface_hub import HfHubHTTPError
except ImportError:  # старые версии huggingface_hub
    from huggingface_hub.utils import HfHubHTTPError

GROUP_WEIGHTS = {"code": 0.40, "prose": 0.35, "pairs": 0.15, "reasoning": 0.10}
MIN_DOC_BYTES = 256
MAX_DOC_BYTES = 512 * 1024
RAW_CACHE_DIR = os.path.join("data", "charcoal", "_raw_cache")
SPLIT_BYTES = 4 << 20  # val и test - по ~4 МБ
# у QA-пар общий контекст (~80% документа), поэтому порог 0.5 схлопывал группу
# почти до одной пары на контекст; 0.95 режет только реально почти одинаковые пары.
PAIR_DEDUP_THRESHOLD = 0.95


# ---------------------------------------------------------------- источники
def fmt_text(row):
    return row.get("text") or ""


def fmt_qa_row(row):
    """Контекст -> вопрос -> ответ (squad_v2)."""
    context = (row.get("context") or "").strip()
    question = (row.get("question") or "").strip()
    answers = row.get("answers") or []
    texts = [a.get("text") for a in answers if isinstance(a, dict) and a.get("text")]
    answer = (texts[0] if texts else "").strip()
    parts = []
    if context:
        parts.append("Контекст:\n" + context)
    parts.append("Вопрос:\n" + question)
    parts.append("Ответ:\n" + answer)
    return "\n\n".join(parts)


def fmt_reason_row(row):
    task = (row.get("input") or row.get("question") or row.get("problem") or "").strip()
    solution = (row.get("output") or row.get("solution") or row.get("answer") or "").strip()
    return "Задача:\n%s\n\nРешение:\n%s" % (task, solution)


def fmt_messages_row(row):
    """Диалог {"messages": [{role, content|reasoning}]} -> текст с ролями."""
    parts = []
    for msg in row.get("messages") or []:
        text = (msg.get("content") or msg.get("reasoning") or "").strip()
        if text:
            parts.append("%s:\n%s" % (msg.get("role") or "message", text))
    return "\n\n".join(parts)


def gzip_jsonl_rows(path):
    with gzip.open(path, "rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def jsonl_rows(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def json_rows(path):
    with open(path, encoding="utf-8") as fh:
        obj = json.load(fh)
    if isinstance(obj, dict):
        obj = obj.get("data") or obj.get("rows") or [obj]
    for row in obj:
        yield row


def json_stream_rows(path):
    """Поток JSON-значений: массив или склеенные объекты (pretty JSONL)."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    dec = json.JSONDecoder()
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n,":  # склеенные объекты разделены запятой
            i += 1
        if i >= n:
            return
        obj, i = dec.raw_decode(text, i)
        for row in (obj if isinstance(obj, list) else [obj]):
            yield row


def squad_json_rows(path):
    """SQuAD/SQuAD-подобный json: data -> paragraphs -> qas (контекст в para)."""
    with open(path, encoding="utf-8") as fh:
        obj = json.load(fh)
    for article in obj.get("data", []):
        for para in article.get("paragraphs", []):
            for qa in para.get("qas", []):
                yield {"context": para.get("context") or "",
                       "question": qa.get("question") or "",
                       "answers": qa.get("answers") or []}


READERS = {"gzip_jsonl": gzip_jsonl_rows, "jsonl": jsonl_rows, "json": json_rows,
           "json_stream": json_stream_rows, "squad_json": squad_json_rows}

# reader - как читается локальный файл; field/fmt - как строка превращается в текст.
SOURCES = [
    {"name": "codeparrot-valid", "group": "code", "reader": "gzip_jsonl",
     "repo": "codeparrot/codeparrot-clean-valid", "path": "file-000000000054.json.gz",
     "field": "content"},
    {"name": "c4-en", "group": "prose", "reader": "gzip_jsonl",
     "repo": "allenai/c4", "path": "en/c4-validation.00000-of-00008.json.gz",
     "field": "text"},
    {"name": "c4-ru", "group": "prose", "reader": "gzip_jsonl",
     "repo": "allenai/c4", "path": "multilingual/c4-ru-validation.tfrecord-00000-of-00032.json.gz",
     "field": "text"},
    {"name": "squad_v2", "group": "pairs", "reader": "squad_json",
     "repo": "GEM/squad_v2", "path": "squad_data/train-v2.0.json", "fmt": fmt_qa_row},
    {"name": "gsm8k-cot", "group": "reasoning", "reader": "json_stream",
     "repo": "HongzheBi/gsm8k-cot", "path": "gsm8k.json", "fmt": fmt_reason_row},
    {"name": "ru-math-dialogues", "group": "reasoning", "reader": "jsonl",
     "repo": "NelvoraAI/russian-math-dialogues", "path": "math.jsonl",
     "fmt": fmt_messages_row},
    {"name": "omni-math", "group": "reasoning", "reader": "jsonl",
     "repo": "KbsdJames/Omni-MATH", "path": "test.jsonl", "subdir": "omni-math",
     "fmt": fmt_reason_row},
    {"name": "math-500", "group": "reasoning", "reader": "jsonl",
     "repo": "HuggingFaceH4/MATH-500", "path": "test.jsonl", "subdir": "math-500",
     "fmt": fmt_reason_row},
]


# ---------------------------------------------------------------- сеть/кэш
class Budget:
    """Потолок сырых байт, скачанных из сети за один прогон."""

    def __init__(self, limit):
        self.limit = limit
        self.spent = 0

    def take(self, n):
        if self.spent + n > self.limit:
            return False
        self.spent += n
        return True


def fetch_raw(src, budget, attempts=6):
    """Локальный путь к файлу шарда; качает только если его нет в кэше.

    На 429/5xx/502/503 - экспоненциальный backoff с джиттером.
    """
    dest = os.path.join(RAW_CACHE_DIR, src["path"])
    if os.path.exists(dest):
        print("cache hit %s (%d bytes)" % (dest, os.path.getsize(dest)), flush=True)
        return dest
    for attempt in range(attempts):
        try:
            path = hf_hub_download(src["repo"], src["path"], repo_type="dataset",
                                  local_dir=RAW_CACHE_DIR)
        except HfHubHTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status not in (429, 500, 502, 503) or attempt == attempts - 1:
                raise
            delay = min(60.0, 2.0 * 2 ** attempt) * (0.5 + random.random())
            print("RETRY %s HTTP %s in %.1fs" % (src["name"], status, delay), flush=True)
            time.sleep(delay)
            continue
        size = os.path.getsize(path)
        if not budget.take(size):
            raise RuntimeError("network budget exhausted: %s needs %d bytes" % (src["name"], size))
        print("downloaded %s (%d bytes)" % (path, size), flush=True)
        return path
    raise RuntimeError("unreachable")


def source_rows(src, budget):
    return READERS[src["reader"]](fetch_raw(src, budget))


# ---------------------------------------------------------------- фильтры
LICENSE_HINT = re.compile(
    r"(copyright|all rights reserved|spdx-license|licensed under|"
    r"permission is hereby granted|this file is part of|apache license|mit license)",
    re.I)
COMMENT_LINE = re.compile(r"^\s*(#|//|/\*|\*|--|;|<!--|\"\"\"|''')")
BASE64_LINE = re.compile(r"^[A-Za-z0-9+/=]{300,}$")
HEX_LINE = re.compile(r"^[0-9a-fA-F]{300,}$")


def strip_license_header(text):
    """Убирает лицензионную шапку в начале файла, только если она там есть."""
    lines = text.split("\n")
    if not any(LICENSE_HINT.search(line) for line in lines[:30]):
        return text
    i = 0
    while i < len(lines) and i < 40:
        line = lines[i]
        if not line.strip() or COMMENT_LINE.match(line):
            i += 1
            continue
        break
    return "\n".join(lines[i:])


def blob_dump_bytes(text):
    total = 0
    for line in text.split("\n"):
        s = line.strip()
        if len(s) >= 300 and (BASE64_LINE.match(s) or HEX_LINE.match(s)):
            total += len(s)
    return total


def nonprintable_ratio(raw):
    arr = np.frombuffer(raw, np.uint8)
    if arr.size == 0:
        return 0.0
    bad = ((arr < 32) & (arr != 9) & (arr != 10) & (arr != 13)) | (arr == 127)
    return float(bad.sum()) / arr.size


def norm_text(raw, stats):
    """bytes -> валидный UTF-8 текст с \\n или None (с причиной в stats)."""
    raw = raw[:MAX_DOC_BYTES]
    if not raw.strip():
        stats["empty"] += 1
        return None
    if nonprintable_ratio(raw) > 0.10:
        stats["nonprintable"] += 1
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        stats["utf8_invalid"] += 1
        return None
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    cleaned = strip_license_header(text)
    if cleaned != text:
        stats["license_header"] += 1
        text = cleaned
    if blob_dump_bytes(text) > 2000:
        stats["blob_dump"] += 1
        return None
    if len(text.encode("utf-8")) < MIN_DOC_BYTES:
        stats["too_short"] += 1
        return None
    return text


class Deduper:
    """Точный sha1 + перекрытие по хэшам 8-грамм (MinHash-подобный отбор)."""

    def __init__(self, n=8, samples=128, threshold=0.5):
        self.n = n
        self.samples = samples
        self.threshold = threshold
        self.exact = set()
        self.seen = set()
        self.drop_exact = 0
        self.drop_near = 0

    def _hashes(self, data):
        arr = np.frombuffer(data, np.uint8).astype(np.uint64)
        n = self.n
        if arr.size < n:
            return np.empty(0, np.uint64)
        h = np.zeros(arr.size - n + 1, dtype=np.uint64)
        mul = np.uint64(0x100000001B3)
        for k in range(n):
            h *= mul
            h += arr[k:k + h.size]
        return h

    def accept(self, data, threshold=None):
        threshold = self.threshold if threshold is None else threshold
        digest = hashlib.sha1(data).digest()
        if digest in self.exact:
            self.drop_exact += 1
            return False
        self.exact.add(digest)
        hashes = self._hashes(data)
        if hashes.size:
            stride = max(1, hashes.size // self.samples)
            sample = hashes[::stride][:self.samples].tolist()
            if self.seen:
                hit = sum(1 for h in sample if h in self.seen)
                if hit / len(sample) > threshold:
                    self.drop_near += 1
                    return False
            self.seen.update(sample)
        return True


# ---------------------------------------------------------------- сборка
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_splits(docs, val_bytes, test_bytes, seed=0):
    """docs [(group, data)] -> {split: [(group, data)]}.

    Порядок документов перемешивается сидом; документ целиком уходит в один
    сплит, поэтому границы сплитов - границы документов, а test не пересекается
    с train/val.
    """
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    buckets = {"train": [], "val": [], "test": []}
    filled = {"val": 0, "test": 0}
    for i in order:
        group, data = docs[i]
        if filled["test"] < test_bytes:
            name = "test"
        elif filled["val"] < val_bytes:
            name = "val"
        else:
            name = "train"
        buckets[name].append((group, data))
        if name in filled:
            filled[name] += len(data)
    return buckets


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target-mb", type=float, default=20.0, help="полный объём train+val+test, МБ")
    ap.add_argument("--out", default="data/charcoal", help="каталог выхода")
    ap.add_argument("--overshoot", type=float, default=2.0,
                    help="во сколько раз больше сырья тянуть под отсев/дедуп")
    ap.add_argument("--max-download-mb", type=float, default=300.0,
                    help="потолок сырых байт из сети")
    ap.add_argument("--only", default="", help="список источников через запятую (для отладки)")
    args = ap.parse_args()

    started = time.time()
    target_bytes = int(args.target_mb * (1 << 20))
    budget = Budget(int(args.max_download_mb * (1 << 20)))
    stats = Counter()
    deduper = Deduper()
    source_bytes = Counter()
    source_docs = Counter()
    source_errors = {}
    source_raw = {}
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    used = [s for s in SOURCES if not only or s["name"] in only]
    per_group = Counter(s["group"] for s in used)
    docs_by_source = {s["name"]: [] for s in used}

    for src in used:
        group = src["group"]
        want = int(target_bytes * GROUP_WEIGHTS[group] * args.overshoot / per_group[group])
        try:
            for row in source_rows(src, budget):
                text = src["fmt"](row) if "fmt" in src else (row.get(src["field"]) or "")
                text = norm_text(text.encode("utf-8", "replace"), stats)
                if text is None:
                    continue
                data = text.encode("utf-8")
                if not deduper.accept(data, PAIR_DEDUP_THRESHOLD if group == "pairs" else None):
                    continue
                docs_by_source[src["name"]].append(data + b"\n")
                source_bytes[src["name"]] += len(data) + 1
                source_docs[src["name"]] += 1
                if source_bytes[src["name"]] >= want:
                    break
        except Exception as exc:  # источник может быть переименован/недоступен
            source_errors[src["name"]] = "%s: %s" % (type(exc).__name__, str(exc)[:200])
            print("WARN %s: %s" % (src["name"], source_errors[src["name"]]), flush=True)
        raw_path = os.path.join(RAW_CACHE_DIR, src["path"])
        source_raw[src["name"]] = os.path.getsize(raw_path) if os.path.exists(raw_path) else 0
        print("source=%-18s docs=%6d bytes=%9d group=%s"
              % (src["name"], source_docs[src["name"]], source_bytes[src["name"]], group), flush=True)

    # чередование документов по источникам: любой срез потока смешан по составу
    group_target = {g: int(target_bytes * w) for g, w in GROUP_WEIGHTS.items()}
    group_filled = Counter()
    cursor = {name: 0 for name in docs_by_source}
    active = [s for s in used if docs_by_source[s["name"]]]
    stream = []
    while active:
        for src in list(active):
            name, group = src["name"], src["group"]
            docs = docs_by_source[name]
            while cursor[name] < len(docs) and \
                    group_filled[group] + len(docs[cursor[name]]) > group_target[group]:
                cursor[name] += 1
            if cursor[name] < len(docs):
                doc = docs[cursor[name]]
                cursor[name] += 1
                stream.append((group, doc))
                group_filled[group] += len(doc)
            else:
                active.remove(src)
    if not stream:
        print("FAIL: ни один источник не дал валидных документов", file=sys.stderr)
        return 1
    total = sum(len(doc) for _, doc in stream)
    split_bytes = min(SPLIT_BYTES, total // 10)
    splits = assign_splits(stream, split_bytes, split_bytes, seed=0)

    os.makedirs(args.out, exist_ok=True)
    files = {}
    group_split_bytes = {name: Counter() for name in splits}
    for name in ("train", "val", "test"):
        blob = b"".join(doc for _, doc in splits[name])
        path = os.path.join(args.out, "%s_charcoal.bin" % name)
        with open(path, "wb") as fh:
            fh.write(blob)
        files[name] = {"path": path, "bytes": len(blob), "sha256": sha256_file(path)}
        for group, doc in splits[name]:
            group_split_bytes[name][group] += len(doc)

    groups = {
        g: {"target_share": GROUP_WEIGHTS[g],
            "actual_share": round(group_filled[g] / total, 4) if total else 0.0,
            "bytes": group_filled[g],
            "split_bytes": {name: group_split_bytes[name][g] for name in splits}}
        for g in GROUP_WEIGHTS
    }
    meta = {
        "target_mb": args.target_mb,
        "files": files,
        "groups": groups,
        "sources": {
            s["name"]: {"group": s["group"], "repo": s["repo"], "path": s["path"],
                        "raw_bytes": source_raw.get(s["name"], 0),
                        "bytes": source_bytes[s["name"]],
                        "docs": source_docs[s["name"]],
                        "error": source_errors.get(s["name"])}
            for s in SOURCES if not only or s["name"] in only
        },
        "dropped": {
            "utf8_invalid": stats["utf8_invalid"],
            "nonprintable": stats["nonprintable"],
            "blob_dump": stats["blob_dump"],
            "too_short": stats["too_short"],
            "empty": stats["empty"],
            "dup_exact": deduper.drop_exact,
            "dup_ngram": deduper.drop_near,
            "license_headers_stripped": stats["license_header"],
        },
        "raw_cache": RAW_CACHE_DIR,
        "downloaded_bytes": budget.spent,
        "elapsed_s": round(time.time() - started, 1),
        "seed": 0,
    }
    meta_path = os.path.join(args.out, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print("mix (target -> actual): " + ", ".join(
        "%s %.0f%%->%.0f%%" % (g, 100 * GROUP_WEIGHTS[g],
                              100 * group_filled[g] / total) for g in GROUP_WEIGHTS), flush=True)
    print("dropped: %s" % dict(meta["dropped"]), flush=True)
    print("train=%d bytes val=%d bytes test=%d bytes total=%.2f MB network=%.1f MB in %.1fs"
          % (files["train"]["bytes"], files["val"]["bytes"], files["test"]["bytes"],
             total / (1 << 20), budget.spent / (1 << 20), meta["elapsed_s"]), flush=True)
    print("meta: %s" % meta_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
