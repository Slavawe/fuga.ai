"""Потоковый сборщик 1 ГиБ корпуса кода с открытых датасетов Hugging Face.

Пишет 2 МиБ валидации (data/val_fixed_1gb.bin) и 1 ГиБ обучения
(data/code/code_train_1gb.bin) без скачивания архивов целиком: данные читаются
по батчам/строкам через HfFileSystem (диапазонные запросы), RAM ~300-500 МБ.

Источники (проверено 2026-12-18, без токена):
  - codeparrot/github-code: auto-converted parquet (1126 шардов); скрипт
    датасета в datasets>=4 не работает, колонки: repo_name, path, size,
    content, license; языка в parquet нет - фильтруем по расширению path
    (Python/C/C++/CMake) как эквивалент languages-конфигурации;
  - codeparrot/codeparrot-clean: json.gz (54 файла), колонка content;
  - nvidia/OpenCodeInstruct: parquet (50 шардов), input + output.

Запуск:
  .venv/bin/python scripts/stream_1gb_corpus.py
"""
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VAL_OUT = ROOT / "data" / "val_fixed_1gb.bin"
TRAIN_OUT = ROOT / "data" / "code" / "code_train_1gb.bin"

VAL_TARGET_BYTES = 2 * 1024 * 1024          # 2 МиБ валидации
TRAIN_TARGET_BYTES = 1024 * 1024 * 1024     # 1 ГиБ обучения
MIB = 1024 * 1024

# фильтр языков для github-code по расширению/имени файла
PY_EXT = (".py", ".pyi", ".pyw")
C_EXT = (".c", ".h")
CPP_EXT = (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".inl")
CMAKE_EXT = (".cmake",)


def github_language_ok(path: str) -> bool:
    if not path:
        return False
    low = path.lower()
    base = low.rsplit("/", 1)[-1]
    return (low.endswith(PY_EXT) or low.endswith(C_EXT) or low.endswith(CPP_EXT)
            or low.endswith(CMAKE_EXT) or base == "cmakelists.txt")


def iter_github_code(fs, files):
    for rel in files:
        f = fs.open("datasets/codeparrot/github-code/" + rel, "rb")
        try:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=64, columns=["content", "path"]):
                d = batch.to_pydict()
                for content, path in zip(d["content"], d["path"]):
                    if github_language_ok(path):
                        yield content or ""
        finally:
            f.close()


def iter_codeparrot_clean(fs, files):
    for rel in files:
        f = fs.open("datasets/codeparrot/codeparrot-clean/" + rel, "rb")
        try:
            with gzip.GzipFile(fileobj=f) as gz:
                for line in gz:
                    row = json.loads(line)
                    yield row.get("content", "")
        finally:
            f.close()


def iter_opencode_instruct(fs, files):
    for rel in files:
        f = fs.open("datasets/nvidia/OpenCodeInstruct/" + rel, "rb")
        try:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=32, columns=["input", "output"]):
                d = batch.to_pydict()
                for inp, out in zip(d["input"], d["output"]):
                    yield f"# Task:\n{inp}\n\n# Solution:\n{out}"
        finally:
            f.close()


def list_files(api, repo, prefix=None, suffix=""):
    if prefix is None:
        items = api.list_repo_tree(repo, repo_type="dataset", recursive=False)
    else:
        items = api.list_repo_tree(repo, path_in_repo=prefix, repo_type="dataset",
                                   recursive=False)
    return sorted(it.path for it in items
                  if getattr(it, "path", "").endswith(suffix))


def clean_text(raw):
    if not raw or "\x00" in raw:
        return None
    text = raw.strip()
    if len(text) < 128 or len(text) > 256_000:
        return None
    return (text + "\n\n").encode("utf-8", errors="ignore")


def train_quota_bytes():
    return [
        ("codeparrot/github-code", 650 * MIB, iter_github_code,
         lambda api, fs: list_files(api, "codeparrot/github-code", "data", ".parquet")),
        ("codeparrot/codeparrot-clean", 250 * MIB, iter_codeparrot_clean,
         lambda api, fs: list_files(api, "codeparrot/codeparrot-clean", None, ".json.gz")),
        ("nvidia/OpenCodeInstruct", 124 * MIB, iter_opencode_instruct,
         lambda api, fs: list_files(api, "nvidia/OpenCodeInstruct", "data", ".parquet")),
    ]


def main():
    VAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    fs = HfFileSystem()
    seen_hashes = set()
    val_written = 0
    train_written = 0
    t_start = time.time()

    with open(VAL_OUT, "wb") as f_val, open(TRAIN_OUT, "wb") as f_train:
        for name, quota, iterator, lister in train_quota_bytes():
            if train_written >= TRAIN_TARGET_BYTES:
                break
            print(f"Streaming {name} (quota: {quota // MIB} MiB)...", flush=True)
            files = lister(api, fs)
            print(f"  files: {len(files)}", flush=True)
            src_written = 0
            last_report = 0
            for raw in iterator(fs, files):
                chunk = clean_text(raw)
                if chunk is None:
                    continue
                h = hashlib.blake2b(chunk, digest_size=8).digest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                if val_written < VAL_TARGET_BYTES:
                    f_val.write(chunk)
                    val_written += len(chunk)
                elif train_written < TRAIN_TARGET_BYTES:
                    remain = TRAIN_TARGET_BYTES - train_written
                    if len(chunk) > remain:
                        chunk = chunk[:remain].decode("utf-8", "ignore").encode("utf-8")
                    f_train.write(chunk)
                    train_written += len(chunk)
                    src_written += len(chunk)
                else:
                    break

                if src_written - last_report >= 50 * MIB:
                    last_report = src_written
                    el = max(time.time() - t_start, 1e-6)
                    print(f"  val={val_written / 1e6:.1f} MB | "
                          f"train={train_written / 1e6:.1f} MB | "
                          f"{src_written / el / 1e6:.1f} MB/s", flush=True)

                if src_written >= quota or train_written >= TRAIN_TARGET_BYTES:
                    break

    el = time.time() - t_start
    print(f"Done in {el:.0f}s: val={val_written} bytes -> {VAL_OUT}, "
          f"train={train_written} bytes -> {TRAIN_OUT}", flush=True)
    if val_written < VAL_TARGET_BYTES or train_written < TRAIN_TARGET_BYTES:
        print("WARNING: цель не достигнута (источники исчерпаны)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
