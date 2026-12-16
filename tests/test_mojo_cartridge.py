"""Тесты Memory Cartridge (.fcart v1 + mojo/fuga_cartridge.mojo).

Требуют собранную библиотеку:
  .venv/bin/mojo build mojo/fuga_cartridge.mojo --emit shared-lib -o build/libfuga_cartridge.so
"""
from __future__ import annotations

import ctypes
import gc
import os
import random
import stat
import struct
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_cartridge as bc  # noqa: E402

LIB = ROOT / "build" / "libfuga_cartridge.so"
pytestmark = pytest.mark.skipif(
    not LIB.exists(),
    reason=f"missing {LIB}; build it with: .venv/bin/mojo build mojo/fuga_cartridge.mojo "
           f"--emit shared-lib -o build/libfuga_cartridge.so",
)

DOCS = [
    "The capital of France is Paris.",
    "Water boils at 100 degrees Celsius at sea level.",
    "Memory Cartridge stores hypervectors on disk.",
    "Mojo compiles to native code through MLIR.",
    "A cartridge is hot-swappable without restarting the process.",
    "Python owns the buffers; the kernel only reads addresses.",
    "Hamming distance counts differing bits.",
    "Popcount of a 128-word hypervector is cheap with SIMD.",
    "The byte pool keeps raw UTF-8 text.",
    "Киев - столица Украины.",
]


@pytest.fixture(scope="session")
def lib() -> ctypes.CDLL:
    return bc.load_library(LIB)


@pytest.fixture()
def cartridge(lib, tmp_path) -> bc.Cartridge:
    path = bc.write_cartridge([(d, d, i) for i, d in enumerate(DOCS)],
                              tmp_path / "docs.fcart", encode=lambda b: bc.encode_bytes(b, lib))
    c = bc.Cartridge(path, lib)
    yield c
    c.close()


# ---------------------------------------------------------------------------
# Формат и кодирование
# ---------------------------------------------------------------------------
def test_header_layout(cartridge):
    raw = Path(cartridge.path).read_bytes()
    (magic, num_slots, hv_words, hv_off, meta_off, pool_off,
     pool_size, meta_size, reserved) = bc.HEADER.unpack_from(raw, 0)
    assert magic == b"FCART001"
    assert num_slots == len(DOCS) and hv_words == 128
    assert hv_off == 64
    assert meta_off == hv_off + num_slots * 128 * 8
    assert pool_off == meta_off + num_slots * 16
    assert meta_size == num_slots * 16 and reserved == 0
    assert pool_off + pool_size == len(raw)
    for i, doc in enumerate(DOCS):
        assert cartridge.slot_text(i) == doc


def test_encode_deterministic(lib):
    data = "детерминизм ✓".encode()
    a = bc.encode_bytes(data, lib)
    b = bc.encode_bytes(data, lib)
    assert a == b
    assert sum(x.bit_count() for x in a) == bc.TARGET_BITS


@pytest.mark.parametrize("data", [
    b"", b"a", b"hello", "привет мир".encode(), bytes(range(256)),
    b"x" * 300,
])
def test_encode_matches_python_reference(lib, data):
    assert bc.encode_bytes(data, lib) == bc.encode_reference(data)


def test_hamming_symmetric(lib):
    a = bc.encode_bytes(b"alpha", lib)
    b = bc.encode_bytes(b"beta", lib)
    assert bc.hamming(a, b, lib) == bc.hamming(b, a, lib)
    assert bc.hamming(a, a, lib) == 0


# ---------------------------------------------------------------------------
# Поиск
# ---------------------------------------------------------------------------
def test_search_roundtrip(cartridge):
    for i, doc in enumerate(DOCS):
        ids, scores, texts = cartridge.search_text(doc, min_sim=0, top_k=4)
        assert ids[0] == i, (doc, ids)
        assert scores[0] == bc.SDR_DIM
        assert texts[0] == doc


def test_search_min_sim_filters(cartridge):
    # точный запрос проходит высокий порог, чужой - нет
    ids, scores, _texts = cartridge.search_text(DOCS[0], min_sim=8180, top_k=4)
    assert ids and ids[0] == 0 and all(s >= 8180 for s in scores)
    ids, _scores, _texts = cartridge.search_text(
        "completely unrelated query about quantum chromodynamics", min_sim=8180, top_k=4)
    assert ids == []


def test_search_topk_sorted(cartridge):
    ids, scores, _texts = cartridge.search_text(DOCS[0], min_sim=0, top_k=3)
    assert len(ids) <= 3
    assert scores == sorted(scores, reverse=True)


def test_search_small_out_buffer_no_overflow(cartridge):
    # буфер меньше первого результата: ничего не упаковано, но вызов безопасен
    hv = bc.encode_bytes(DOCS[0].encode(), cartridge.lib)
    ids, _scores, packed, n = cartridge.search(hv, min_sim=0, top_k=4, max_out_bytes=4)
    assert n == 0 and ids == [] and packed == b""


def test_search_bad_args(cartridge):
    hv = bc.encode_bytes(b"x", cartridge.lib)
    q = (ctypes.c_uint64 * 128)(*hv)
    out = ctypes.create_string_buffer(64)
    ids = (ctypes.c_uint64 * 4)()
    scores = (ctypes.c_uint64 * 4)()
    olen = ctypes.c_uint64(0)
    rc = cartridge.lib.fcart_search(
        cartridge.hv_table_addr, cartridge.num_slots, cartridge.slot_meta_addr,
        cartridge.byte_pool_addr, ctypes.addressof(q), 0, 0,  # top_k = 0
        ctypes.addressof(out), 64, ctypes.addressof(ids), ctypes.addressof(scores),
        ctypes.addressof(olen))
    assert rc == -1


# ---------------------------------------------------------------------------
# Горячая подмена и утечки
# ---------------------------------------------------------------------------
def _rss_bytes() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def test_hot_swap_no_leak(lib, tmp_path):
    paths = [
        bc.write_cartridge([(d, d, i) for i, d in enumerate(DOCS)],
                           tmp_path / f"swap{n}.fcart", encode=lambda b: bc.encode_bytes(b, lib))
        for n in range(2)
    ]
    query = "The capital of France is Paris."
    expected = []
    for p in paths:
        with bc.Cartridge(p, lib) as c:
            expected.append(c.search_text(query, top_k=1)[0][0])

    # прогрев
    for _ in range(5):
        for p in paths:
            with bc.Cartridge(p, lib) as c:
                c.search_text(query, top_k=1)
    gc.collect()
    rss_before, fd_before = _rss_bytes(), _fd_count()

    for k in range(50):
        for p in paths:
            with bc.Cartridge(p, lib) as c:
                ids = c.search_text(query, top_k=1)[0]
                assert ids[0] == expected[paths.index(p)]

    gc.collect()
    rss_after, fd_after = _rss_bytes(), _fd_count()
    assert fd_after == fd_before
    # допускаем шум аллокатора, но не рост на размер картриджа за итерацию
    assert rss_after - rss_before < 16 * 1024 * 1024, (rss_before, rss_after)


# ---------------------------------------------------------------------------
# Латентность: 1000 слотов
# ---------------------------------------------------------------------------
def test_search_latency_1000_slots(lib, tmp_path):
    entries = []
    for i in range(1000):
        doc = f"document {i}: topic {i % 37} mentions item {i * 7919 % 1000} and word{i}"
        entries.append((doc, doc, i))
    path = bc.write_cartridge(entries, tmp_path / "big.fcart",
                              encode=lambda b: bc.encode_bytes(b, lib))
    with bc.Cartridge(path, lib) as c:
        queries = [bc.encode_bytes(f"document {i}: topic {i % 37}".encode(), lib)
                   for i in range(100)]
        for q in queries[:10]:  # прогрев
            c.search(q, top_k=8)
        samples = []
        for q in queries:
            t0 = time.perf_counter_ns()
            ids, _scores, _packed, n = c.search(q, top_k=8)
            samples.append((time.perf_counter_ns() - t0) / 1000.0)  # мкс
            assert n > 0
        samples.sort()
        mean_us = sum(samples) / len(samples)
        p50_us = samples[len(samples) // 2]
        print(f"\nLATENCY 1000 slots: mean={mean_us:.1f} us, p50={p50_us:.1f} us, "
              f"p99={samples[int(len(samples) * 0.99)]:.1f} us")
        assert mean_us < 2000.0, mean_us


# ---------------------------------------------------------------------------
# Разделимость VSA-индекса: ключ поиска (якорь) -> payload (продолжение)
# ---------------------------------------------------------------------------
_WORDS = ("cache window buffer tensor stream vector delta sigma kernel "
          "memory index query answer context target source").split()
_TOPICS = "alpha beta gamma delta epsilon zeta eta theta".split()


def _anchor_corpus(num_slots: int, seed: int = 7):
    """(entries, queries, continuations): hv_text = якорь, stored_text = продолжение.

    Якоря делят шаблон и словарь (как реальный корпус), уникальна только деталь.
    Запрос - префикс якоря (80%) плюс маркер запроса: не совпадает с hv_text
    бит в бит, но должен попасть в свой слот.
    """
    rng = random.Random(seed)
    entries, queries, continuations = [], [], []
    for i in range(num_slots):
        topic = _TOPICS[i % len(_TOPICS)]
        detail = f"{rng.getrandbits(32):08x}"
        anchor = (f"session {i:05d} topic {topic} user {i % 13} detail {detail} "
                  f"note {rng.choice(_WORDS)} {rng.choice(_WORDS)}")
        continuation = f"reply {i:05d} {detail} {topic}"
        entries.append((anchor, continuation, i))
        continuations.append(continuation)
        queries.append(anchor[: int(len(anchor) * 0.8)] + " query")
    return entries, queries, continuations


def _mean_std(xs: list[int]) -> tuple[float, float]:
    mean = sum(xs) / len(xs)
    return mean, (sum((x - mean) ** 2 for x in xs) / len(xs)) ** 0.5


def _measure_separation(cartridge: bc.Cartridge, queries: list[str],
                        continuations: list[str]) -> dict:
    """best-sim своего слота (relevant) против лучшего чужого (foreign)."""
    relevant, foreign, latency_us, top1, payload_ok = [], [], [], 0, 0
    for slot, (q, continuation) in enumerate(zip(queries, continuations)):
        hv = bc.encode_bytes(q.encode(), cartridge.lib)
        t0 = time.perf_counter_ns()
        ids, scores, packed, n = cartridge.search(hv, min_sim=0, top_k=8)
        latency_us.append((time.perf_counter_ns() - t0) / 1000.0)
        relevant.append(bc.SDR_DIM - bc.hamming(hv, cartridge.slot_hv(slot),
                                                cartridge.lib))
        if ids and ids[0] == slot:
            top1 += 1
            foreign.append(scores[1] if n > 1 else 0)
            if packed.split(b"\n")[0] == continuation.encode():
                payload_ok += 1
        else:
            foreign.append(scores[0] if n else 0)
    m_rel, s_rel = _mean_std(relevant)
    m_for, s_for = _mean_std(foreign)
    gap = (m_rel - m_for) / (((s_rel ** 2 + s_for ** 2) / 2) ** 0.5 or 1e-9)
    latency_us.sort()
    return {
        "relevant": (m_rel, s_rel, min(relevant)),
        "foreign": (m_for, s_for, max(foreign)),
        "gap_sigma": gap,
        "separable": min(relevant) > max(foreign),
        "top1": top1,
        "payload_ok": payload_ok,
        "queries": len(queries),
        "latency_us": (sum(latency_us) / len(latency_us),
                       latency_us[len(latency_us) // 2],
                       latency_us[int(len(latency_us) * 0.99)]),
    }


@pytest.mark.parametrize("num_slots", [1024, 4096])
def test_vsa_index_separable(lib, tmp_path, num_slots):
    """Гейт качества: relevant и foreign не перекрываются, зазор >= 3 sigma."""
    entries, queries, continuations = _anchor_corpus(num_slots)
    path = bc.write_cartridge(entries, tmp_path / f"sep{num_slots}.fcart",
                              encode=lambda b: bc.encode_bytes(b, lib))
    with bc.Cartridge(path, lib) as c:
        rep = _measure_separation(c, queries, continuations)
    m_rel, s_rel, lo_rel = rep["relevant"]
    m_for, s_for, hi_for = rep["foreign"]
    lat_mean, lat_p50, lat_p99 = rep["latency_us"]
    print(f"\nSEPARABLE slots={num_slots}: relevant={m_rel:.1f}+-{s_rel:.1f} "
          f"(min {lo_rel}), foreign={m_for:.1f}+-{s_for:.1f} (max {hi_for}), "
          f"gap={rep['gap_sigma']:.1f} sigma, separable={rep['separable']}, "
          f"top1={rep['top1']}/{rep['queries']}, payload_ok={rep['payload_ok']}, "
          f"latency mean={lat_mean:.1f} us p50={lat_p50:.1f} us p99={lat_p99:.1f} us")
    assert rep["separable"], rep
    assert rep["gap_sigma"] >= 3.0, rep
    assert rep["top1"] == rep["queries"], rep
    assert rep["payload_ok"] == rep["queries"], rep
    assert lat_mean < 2000.0, lat_mean


# ---------------------------------------------------------------------------
# Мост в UnifiedStack: картридж как pre-buffer контекста
# ---------------------------------------------------------------------------
sys.path.insert(0, str(ROOT))

from fuga.cartridge_bridge import CartridgeBridge  # noqa: E402


def test_bridge_selects_exact_slot(cartridge, lib):
    b = CartridgeBridge(cartridge.path, lib=lib, min_sim=0, top_k=4)
    try:
        n, packed = b.select(DOCS[0].encode())
        assert n >= 1
        assert b.last_best_sim == bc.SDR_DIM
        assert packed.split(b"\n")[0] == DOCS[0].encode()
    finally:
        b.close()


def test_bridge_prebuffer_keeps_length_and_tail(cartridge, lib):
    L, cap = 64, 8
    window = b"x" * L
    b = CartridgeBridge(cartridge.path, lib=lib, min_sim=0, top_k=1,
                        max_prebuffer=cap)
    try:
        out = b.prebuffer(window, L)
        assert len(out) == L
        assert out[-cap:] == window[-cap:]  # хвост перед target сохранён
        assert out[:cap] != window[:cap]    # начало окна - байты слота
        assert b.last_prebuffer == cap
    finally:
        b.close()


def test_bridge_prebuffer_separators(cartridge, lib):
    """Слоты разделены 0x1E, граница картридж|окно - 0x1F; хвост и длина целы."""
    L, cap = 64, 64
    window = (DOCS[0].encode() + b" " * L)[:L]
    b = CartridgeBridge(cartridge.path, lib=lib, min_sim=0, top_k=4,
                        max_prebuffer=cap)
    try:
        out = b.prebuffer(window, L)
        pre = out[:b.last_prebuffer]
        assert len(out) == L and 0 < b.last_prebuffer <= cap
        assert pre.endswith(b"\x1f")          # явная граница префикса и окна
        assert b"\x1e" in pre                 # явный разделитель между слотами
        assert out[len(pre):] == window[len(pre):]  # хвост окна сохранён
        assert b.hit_requests == 1
    finally:
        b.close()


def test_bridge_prebuffer_no_match_has_no_separator(cartridge, lib):
    """Если min_sim не пропустил ни одного слота, окно возвращается как есть."""
    L = 64
    window = (b"completely unrelated query about quantum chromodynamics"
              + b" " * L)[:L]
    b = CartridgeBridge(cartridge.path, lib=lib, min_sim=8180, top_k=4,
                        max_prebuffer=16)
    try:
        out = b.prebuffer(window, L)
        assert out == window and b.last_prebuffer == 0 and b.hit_requests == 0
    finally:
        b.close()


def test_bridge_min_sim_filters_foreign(cartridge, lib):
    b = CartridgeBridge(cartridge.path, lib=lib, min_sim=8180, top_k=4)
    try:
        n, packed = b.select(b"completely unrelated query about quantum chromodynamics")
        assert n == 0 and packed == b""
        n, _packed = b.select(DOCS[0].encode())
        assert n >= 1
    finally:
        b.close()


def test_bridge_stats_accumulate(cartridge, lib):
    b = CartridgeBridge(cartridge.path, lib=lib, min_sim=0, top_k=2,
                        max_prebuffer=4)
    try:
        for _ in range(3):
            b.prebuffer(DOCS[1].encode()[:64].ljust(64, b" "), 64)
        s = b.stats()
        assert s["searches"] == 3 and s["matched"] >= 3
        assert 0.0 < s["slot_frac"] <= 1.0
        assert s["prebuffered_bytes"] == 3 * 4
    finally:
        b.close()
