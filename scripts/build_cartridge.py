"""build_cartridge.py: сборка/чтение Memory Cartridge (.fcart v1).

Формат v1 (little-endian):
  header 64 байта: magic[8]="FCART001", num_slots u32, hv_words u32 (=128),
    hv_table_offset u64, slot_meta_offset u64, byte_pool_offset u64,
    byte_pool_size u64, slot_meta_size u64, reserved u64
  hv_table: num_slots * 128 * u64
  slot_meta: num_slots * 16 байт (pool_offset u32, byte_len u32, doc_id u64)
  byte_pool: сырые UTF-8 байты слотов

Кодирование повторяет mojo/fuga_cartridge.mojo бит в бит (encode_reference -
эталон для тестов; encode_bytes идёт через .so).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import struct
import sys
from pathlib import Path
from typing import Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
LIB_PATH = ROOT / "build" / "libfuga_cartridge.so"

MAGIC = b"FCART001"
HV_WORDS = 128
SDR_DIM = HV_WORDS * 64  # 8192
NGRAM_MAX = 6
BASIS_BITS = 32
TARGET_BITS = 164  # 2% от 8192
IDF_SCALE = 64     # w[b] = 256*N / (N + IDF_SCALE*freq[b])
MAX_BYTE_WEIGHT = 256
MAX_NGRAM_WEIGHT = NGRAM_MAX * MAX_BYTE_WEIGHT * NGRAM_MAX  # 4096
VERSION = 1

HEADER = struct.Struct("<8sIIQQQQQQ")  # 64 байта
SLOT_META = struct.Struct("<IIQ")  # 16 байт
U64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Python-эталон кодирования (должен совпадать с fcart_encode)
# ---------------------------------------------------------------------------
def _splitmix_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & U64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & U64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & U64
    return state, z ^ (z >> 31)


def _position_shift(i: int) -> int:
    """Ротация паттерна n-граммы для позиции i (совпадает с position_shift в Mojo)."""
    _state, r = _splitmix_next((i * 0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03) & U64)
    return r % SDR_DIM


def _ngram_seed(i: int, ng: int, data: bytes) -> int:
    """Паттерн n-граммы зависит только от её содержимого (совпадает с Mojo)."""
    n = len(data)
    s = (0x9E3779B97F4A7C15 ^ ((ng * 0xD6E8FEB86659FD93) & U64)) & U64
    for j in range(ng):
        s = ((s ^ data[(i + j) % n]) * 0xBF58476D1CE4E5B9) & U64
        s ^= s >> 31
    return s


def encode_reference(data: bytes) -> list[int]:
    """128 x UInt64 hypervector для сырых байтов; эталон для тестов.

    Взвешивание (whitening): вес байта обратно пропорционален его частоте в
    окне, вклад n-граммы = ng * sum(весов её байтов). Частые шаблоны (пробелы,
    отступы, общий синтаксис) подавляются, редкие признаки выживают.
    """
    hv = [0] * HV_WORDS
    n = len(data)
    if n == 0:
        return hv
    freq = [0] * 256
    for b in data:
        freq[b] += 1
    weights = [(MAX_BYTE_WEIGHT * n) // (n + IDF_SCALE * f) for f in freq]

    counts = [0] * SDR_DIM
    for i in range(n):
        shift = _position_shift(i)
        for ng in range(1, NGRAM_MAX + 1):
            w = sum(weights[data[(i + j) % n]] for j in range(ng)) * ng
            state = _ngram_seed(i, ng, data)
            for _ in range(BASIS_BITS):
                state, r = _splitmix_next(state)
                counts[(r % SDR_DIM + shift) % SDR_DIM] += w

    lo, hi = 0, n * ((1 + NGRAM_MAX) * NGRAM_MAX // 2) * MAX_NGRAM_WEIGHT + 1
    while lo < hi:
        mid = (lo + hi) // 2
        above = sum(1 for c in counts if c > mid)
        if above <= TARGET_BITS:
            hi = mid
        else:
            lo = mid + 1
    threshold = lo

    remaining = TARGET_BITS
    for idx, c in enumerate(counts):
        if c > threshold:
            hv[idx >> 6] |= 1 << (idx & 63)
            remaining -= 1
    idx = 0
    while remaining > 0 and idx < SDR_DIM:
        if counts[idx] == threshold:
            hv[idx >> 6] |= 1 << (idx & 63)
            remaining -= 1
        idx += 1
    return hv


# ---------------------------------------------------------------------------
# Мост в .so через ctypes
# ---------------------------------------------------------------------------
_LIB: ctypes.CDLL | None = None


def load_library(path: Path | str = LIB_PATH) -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(path))
        lib.fcart_encode.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        lib.fcart_encode.restype = ctypes.c_int64
        lib.fcart_hamming.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.fcart_hamming.restype = ctypes.c_int64
        lib.fcart_search.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,  # hv_table, num_slots
            ctypes.c_void_p, ctypes.c_void_p,  # slot_meta, byte_pool
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,  # query, min_sim, top_k
            ctypes.c_void_p, ctypes.c_int64,  # out_buf, max_out_bytes
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # ids, scores, out_len
        ]
        lib.fcart_search.restype = ctypes.c_int64
        lib.fcart_version.argtypes = []
        lib.fcart_version.restype = ctypes.c_int64
        _LIB = lib
    return _LIB


def encode_bytes(data: bytes, lib: ctypes.CDLL | None = None) -> list[int]:
    """128 x UInt64 hypervector через Mojo-ядро."""
    lib = lib or load_library()
    out = (ctypes.c_uint64 * HV_WORDS)()
    if data:
        buf = ctypes.create_string_buffer(data, len(data))
        addr = ctypes.addressof(buf)
    else:
        addr = None
    rc = lib.fcart_encode(addr, len(data), ctypes.addressof(out))
    if rc != 0:
        raise RuntimeError(f"fcart_encode failed: {rc}")
    return list(out)


def hamming(hv_a: Sequence[int], hv_b: Sequence[int], lib: ctypes.CDLL | None = None) -> int:
    lib = lib or load_library()
    a = (ctypes.c_uint64 * HV_WORDS)(*hv_a)
    b = (ctypes.c_uint64 * HV_WORDS)(*hv_b)
    rc = lib.fcart_hamming(ctypes.addressof(a), ctypes.addressof(b))
    if rc < 0:
        raise RuntimeError(f"fcart_hamming failed: {rc}")
    return rc


# ---------------------------------------------------------------------------
# Картридж: mmap + ctypes-вьюхи, горячая подмена = новый объект Cartridge
# ---------------------------------------------------------------------------
class Cartridge:
    """Отображённый .fcart: поиск идёт в Mojo по адресам секций."""

    def __init__(self, path: Path | str, lib: ctypes.CDLL | None = None):
        self.path = Path(path)
        self.lib = lib or load_library()
        self._file = open(self.path, "rb")
        # ACCESS_COPY: приватная копия, from_buffer требует writable-буфер
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_COPY)
        (magic, self.num_slots, self.hv_words, hv_off, meta_off, pool_off,
         pool_size, meta_size, _reserved) = HEADER.unpack_from(self._map, 0)
        if magic != MAGIC:
            raise ValueError(f"{self.path}: bad magic {magic!r}")
        if self.hv_words != HV_WORDS:
            raise ValueError(f"{self.path}: hv_words={self.hv_words}, expected {HV_WORDS}")
        size = len(self._map)
        if (self.num_slots < 1 or meta_size != self.num_slots * SLOT_META.size
                or hv_off + self.num_slots * HV_WORDS * 8 > size
                or meta_off + meta_size > size or pool_off + pool_size > size):
            raise ValueError(f"{self.path}: inconsistent section offsets")
        self._meta_off = meta_off
        self._pool_off = pool_off
        self._hv = (ctypes.c_uint64 * (self.num_slots * HV_WORDS)).from_buffer(self._map, hv_off)
        self._meta = (ctypes.c_uint32 * (self.num_slots * 4)).from_buffer(self._map, meta_off)
        if pool_size:
            self._pool = (ctypes.c_uint8 * pool_size).from_buffer(self._map, pool_off)
        else:
            self._empty_pool = (ctypes.c_uint8 * 1)()
            self._pool = self._empty_pool
        self._closed = False

    @property
    def hv_table_addr(self) -> int:
        return ctypes.addressof(self._hv)

    @property
    def slot_meta_addr(self) -> int:
        return ctypes.addressof(self._meta)

    @property
    def byte_pool_addr(self) -> int:
        return ctypes.addressof(self._pool)

    def slot_text(self, slot: int) -> str:
        pool_off, blen, _doc_id = SLOT_META.unpack_from(self._map, self._meta_off + slot * SLOT_META.size)
        start = self._pool_off + pool_off
        return self._map[start:start + blen].decode("utf-8", "replace")

    def slot_hv(self, slot: int) -> list[int]:
        base = slot * HV_WORDS
        return list(self._hv[base:base + HV_WORDS])

    def search(self, query_hv: Sequence[int], min_sim: int = 0, top_k: int = 8,
               max_out_bytes: int = 1 << 16) -> tuple[list[int], list[int], bytes, int]:
        """Возврат: (ids, scores, упакованные байты, число результатов)."""
        q = (ctypes.c_uint64 * HV_WORDS)(*query_hv)
        out_buf = ctypes.create_string_buffer(max(max_out_bytes, 1))
        ids = (ctypes.c_uint64 * top_k)()
        scores = (ctypes.c_uint64 * top_k)()
        out_len = ctypes.c_uint64(0)
        n = self.lib.fcart_search(
            self.hv_table_addr, self.num_slots, self.slot_meta_addr, self.byte_pool_addr,
            ctypes.addressof(q), min_sim, top_k,
            ctypes.addressof(out_buf), max_out_bytes,
            ctypes.addressof(ids), ctypes.addressof(scores), ctypes.addressof(out_len))
        if n < 0:
            raise RuntimeError(f"fcart_search failed: {n}")
        return (list(ids)[:n], list(scores)[:n],
                out_buf.raw[:out_len.value], n)

    def search_text(self, text: str, min_sim: int = 0, top_k: int = 8,
                    max_out_bytes: int = 1 << 16) -> tuple[list[int], list[int], list[str]]:
        hv = encode_bytes(text.encode("utf-8"), self.lib)
        ids, scores, packed, n = self.search(hv, min_sim, top_k, max_out_bytes)
        texts = packed.split(b"\n")[:n] if n else []
        return ids, scores, [t.decode("utf-8", "replace") for t in texts]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        del self._hv, self._meta, self._pool
        self._map.close()
        self._file.close()

    def __enter__(self) -> "Cartridge":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Сборка .fcart
# ---------------------------------------------------------------------------
def write_cartridge(entries: Iterable[tuple[str | bytes, str | bytes, int]],
                    out_path: Path | str,
                    encode: Callable[[bytes], list[int]] | None = None) -> Path:
    """entries: (hv_text, stored_text, doc_id).

    hv_text кодируется в hypervector, stored_text кладётся в byte_pool.
    """
    encode = encode or encode_bytes
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hvs: list[list[int]] = []
    metas: list[tuple[int, int, int]] = []
    pool = bytearray()
    for hv_text, stored_text, doc_id in entries:
        hv_text = hv_text.encode("utf-8") if isinstance(hv_text, str) else hv_text
        stored_text = stored_text.encode("utf-8") if isinstance(stored_text, str) else stored_text
        hvs.append(encode(hv_text))
        metas.append((len(pool), len(stored_text), doc_id))
        pool.extend(stored_text)
    num_slots = len(hvs)
    if num_slots < 1:
        raise ValueError("cartridge needs at least one slot")

    hv_off = HEADER.size
    meta_off = hv_off + num_slots * HV_WORDS * 8
    pool_off = meta_off + num_slots * SLOT_META.size
    header = HEADER.pack(MAGIC, num_slots, HV_WORDS, hv_off, meta_off, pool_off,
                        len(pool), num_slots * SLOT_META.size, 0)
    with open(out_path, "wb") as f:
        f.write(header)
        for hv in hvs:
            f.write(struct.pack("<128Q", *hv))
        for meta in metas:
            f.write(SLOT_META.pack(*meta))
        f.write(pool)
    return out_path


def read_documents(path: Path | str) -> list[str]:
    return [line.rstrip("\n") for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_pairs(path: Path | str) -> list[tuple[str, str]]:
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pairs.append((str(row["context"]), str(row["answer"])))
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a .fcart v1 Memory Cartridge")
    parser.add_argument("--out", required=True, help="output .fcart path")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--docs", help="text file, one document per line")
    src.add_argument("--pairs", help='JSONL with {"context": ..., "answer": ...}')
    parser.add_argument("--reference", action="store_true",
                        help="use the pure-Python encoder instead of the .so")
    args = parser.parse_args(argv)

    if args.docs:
        texts = read_documents(args.docs)
        entries = [(text, text, i) for i, text in enumerate(texts)]
    else:
        pairs = read_pairs(args.pairs)
        entries = [(ctx, ans, i) for i, (ctx, ans) in enumerate(pairs)]
    encode = encode_reference if args.reference else encode_bytes
    out = write_cartridge(entries, args.out, encode=encode)
    print(f"wrote {out} ({len(entries)} slots, encoder="
          f"{'reference' if args.reference else 'mojo'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
