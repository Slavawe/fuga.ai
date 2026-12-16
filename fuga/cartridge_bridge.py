"""cartridge_bridge: Memory Cartridge (.fcart v1) как pre-buffer контекста.

Контракт (docs/ABI_CONTRACT.md):
  - владелец памяти: Python; .fcart отображается mmap, все буферы поиска
    предвыделены один раз в __init__;
  - поиск и упаковка байтов слотов - в Mojo (fcart_search), горячий путь
    не выделяет память (CUDA-арена не задействована: alloc_calls остаётся 0);
  - размеры в байтах/элементах явно; возврат ядра: < 0 - ошибка аргументов.

Формат .fcart v1 разбирает Python (scripts/build_cartridge.py - эталон);
ядро получает готовые адреса секций (mojo/fuga_cartridge.mojo).

Pre-buffer: отобранные байты слотов ставятся в НАЧАЛО контекстного окна;
хвост окна (непосредственный контекст перед target) сохраняется, вытесняются
самые старые байты. Длина окна не меняется.

Разделители префикса (явные, чтобы ядро выучило «опору на префикс», а не
сдвиг окна): между слотами - 0x1E (RS), между последним слотом и окном -
0x1F (US). Без разделителя байты картриджа сливаются с окном в один поток.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LIB = os.path.join(ROOT, "build", "libfuga_cartridge.so")

MAGIC = b"FCART001"
SLOT_SEP = b"\x1e"    # RS: между слотами картриджа
WINDOW_SEP = b"\x1f"  # US: между префиксом картриджа и окном
HV_WORDS = 128
SDR_DIM = HV_WORDS * 64  # 8192
HEADER = struct.Struct("<8sIIQQQQQQ")  # 64 байта
SLOT_META = struct.Struct("<IIQ")  # 16 байт на слот


def load_library(path=DEFAULT_LIB):
    """ctypes-мост к libfuga_cartridge.so с подписанными argtypes."""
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
    return lib


class CartridgeBridge:
    """Отображённый .fcart: поиск по байтам окна с предвыделенными буферами.

    select() - горячий путь: заполняет уже выделенные query/out_buf/ids/scores,
    байты слотов упаковывает fcart_search на Mojo-стороне.
    """

    def __init__(self, path, lib=None, min_sim=0, top_k=8,
                 max_out_bytes=4096, max_query_bytes=4096, max_prebuffer=16):
        if not 1 <= top_k <= 32:
            raise ValueError(f"top_k: 1..32 (MAX_TOPK ядра), есть {top_k}")
        if max_prebuffer < 0:
            raise ValueError(f"max_prebuffer: нужен >= 0, есть {max_prebuffer}")
        self.path = os.fspath(path)
        self.lib = lib or load_library()
        if self.lib.fcart_version() != 1:
            raise ValueError(f"libfuga_cartridge: версия {self.lib.fcart_version()} != 1")
        self.min_sim = int(min_sim)
        self.top_k = int(top_k)
        self.max_out_bytes = int(max_out_bytes)
        self.max_prebuffer = int(max_prebuffer)

        self._file = open(self.path, "rb")
        # ACCESS_COPY: from_buffer требует writable-буфер, файл не меняется
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_COPY)
        (magic, num_slots, hv_words, hv_off, meta_off, pool_off,
         pool_size, meta_size, _reserved) = HEADER.unpack_from(self._map, 0)
        if magic != MAGIC:
            raise ValueError(f"{self.path}: bad magic {magic!r}")
        if hv_words != HV_WORDS:
            raise ValueError(f"{self.path}: hv_words={hv_words}, ожидается {HV_WORDS}")
        size = len(self._map)
        if (num_slots < 1 or meta_size != num_slots * SLOT_META.size
                or hv_off + num_slots * HV_WORDS * 8 > size
                or meta_off + meta_size > size or pool_off + pool_size > size):
            raise ValueError(f"{self.path}: несогласованные смещения секций")
        self.num_slots = int(num_slots)
        self._hv = (ctypes.c_uint64 * (num_slots * HV_WORDS)).from_buffer(self._map, hv_off)
        self._meta = (ctypes.c_uint32 * (num_slots * 4)).from_buffer(self._map, meta_off)
        if pool_size:
            self._pool = (ctypes.c_uint8 * pool_size).from_buffer(self._map, pool_off)
        else:
            self._empty_pool = (ctypes.c_uint8 * 1)()
            self._pool = self._empty_pool

        # буферы горячего пути: выделены здесь и переиспользуются
        self._data = ctypes.create_string_buffer(max(int(max_query_bytes), 1))
        self._query = (ctypes.c_uint64 * HV_WORDS)()
        self._out_buf = ctypes.create_string_buffer(max(int(max_out_bytes), 1))
        self._ids = (ctypes.c_uint64 * self.top_k)()
        self._scores = (ctypes.c_uint64 * self.top_k)()
        self._out_len = ctypes.c_uint64(0)

        # накопленная телеметрия (для A/B-отчёта)
        self.searches = 0
        self.hit_requests = 0  # поисков, где прошёл min_sim (n > 0)
        self.matched = 0
        self.prebuffered = 0
        self.best_sim_max = 0
        self.last_n = 0
        self.last_best_sim = 0
        self.last_prebuffer = 0
        self._closed = False

    # --- горячий путь ---------------------------------------------------
    def select(self, window: bytes) -> tuple[int, bytes]:
        """Поиск по байтам окна: (число слотов, упакованные байты через '\\n')."""
        if self._closed:
            raise RuntimeError("CartridgeBridge закрыт")
        if len(window) > len(self._data):
            raise ValueError(f"окно {len(window)} > max_query_bytes {len(self._data)}")
        self._data[:len(window)] = window
        rc = self.lib.fcart_encode(
            ctypes.addressof(self._data), len(window),
            ctypes.addressof(self._query))
        if rc != 0:
            raise RuntimeError(f"fcart_encode: rc={rc}")
        n = self.lib.fcart_search(
            ctypes.addressof(self._hv), self.num_slots,
            ctypes.addressof(self._meta), ctypes.addressof(self._pool),
            ctypes.addressof(self._query), self.min_sim, self.top_k,
            ctypes.addressof(self._out_buf), self.max_out_bytes,
            ctypes.addressof(self._ids), ctypes.addressof(self._scores),
            ctypes.addressof(self._out_len))
        if n < 0:
            raise RuntimeError(f"fcart_search: rc={n}")
        n = int(n)
        self.searches += 1
        self.matched += n
        if n:
            self.hit_requests += 1
        self.last_n = n
        self.last_best_sim = int(self._scores[0]) if n else 0
        if n:
            self.best_sim_max = max(self.best_sim_max, self.last_best_sim)
        return n, bytes(self._out_buf.raw[:self._out_len.value])

    def prebuffer(self, window, L: int) -> bytes:
        """Окно длиной L с байтами слотов в начале; хвост окна сохранён.

        Байты картриджа занимают начало окна, поэтому вытесняются самые старые
        байты окна, а не непосредственный контекст перед target.
        """
        window = bytes(window)
        if len(window) != L:
            raise ValueError(f"prebuffer: окно {len(window)} != L={L}")
        _n, packed = self.select(window)
        # бюджет префикса: max_prebuffer и хотя бы 1 байт окна должны остаться
        budget = min(self.max_prebuffer, max(L - 1, 0))
        slots = packed.replace(b"\n", SLOT_SEP)[:max(budget - len(WINDOW_SEP), 0)]
        self.last_prebuffer = 0
        if not slots:
            return window
        pre = slots + WINDOW_SEP
        self.last_prebuffer = len(pre)
        self.prebuffered += len(pre)
        return pre + window[len(pre):]

    # --- чтение слотов (для сборки/отладки, не горячий путь) ------------
    def slot_text(self, slot: int) -> str:
        pool_off, blen, _doc_id = SLOT_META.unpack_from(
            self._map, HEADER.unpack_from(self._map, 0)[4] + slot * SLOT_META.size)
        start = HEADER.unpack_from(self._map, 0)[5] + pool_off
        return self._map[start:start + blen].decode("utf-8", "replace")

    def stats(self) -> dict:
        return {
            "path": self.path,
            "num_slots": self.num_slots,
            "min_sim": self.min_sim,
            "searches": self.searches,
            "hit_requests": self.hit_requests,
            "hit_frac": (self.hit_requests / self.searches if self.searches else 0.0),
            "matched": self.matched,
            "slot_frac": (self.matched / (self.searches * self.num_slots)
                          if self.searches else 0.0),
            "prebuffered_bytes": self.prebuffered,
            "best_sim_max": self.best_sim_max,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        del self._hv, self._meta, self._pool
        self._map.close()
        self._file.close()

    def __enter__(self) -> "CartridgeBridge":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
