"""DoD Фазы 1: сквозной тест FugaWorkspace против Rust-эталона.

Эталон: examples/sdr_encode_ref.rs ->
  cargo run --release --example sdr_encode_ref > /tmp/sdr_encode_ref.txt
Запуск: .venv/bin/python -m pytest tests/test_fuga_workspace.py -s
"""
import array
import os
import struct
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fuga.workspace import DIM, SDR_WORDS, FugaWorkspace  # noqa: E402

REF_PATH = "/tmp/sdr_encode_ref.txt"
SDR_INDEX_REF = "/tmp/sdr_index_ref.txt"
LATENT_JEPA_REF = "/tmp/latent_jepa_ref.txt"
MEMORY_STORE_REF = "/tmp/memory_store_ref.txt"
HIERARCHICAL_JEPA_REF = "/tmp/hierarchical_jepa_ref.txt"
HYBRID_CORE_REF = "/tmp/hybrid_core_ref.txt"
TOL = 1e-6


def load_ref():
    if not os.path.exists(REF_PATH):
        pytest.skip(f"нет Rust-эталона {REF_PATH}")
    ref = {}
    for line in open(REF_PATH):
        parts = line.split()
        if parts[0] == "LATENT_DIM":
            continue
        ref[parts[0]] = [float(x) for x in parts[1:]]
    return ref


@pytest.fixture(scope="module")
def ws():
    return FugaWorkspace()


def test_all_bytes_parity(ws):
    ref = load_ref()
    worst = 0.0
    for b in range(256):
        got = list(ws.encode_and_project(b))
        expected = ref[f"byte{b}"]
        assert len(got) == DIM
        worst = max(worst, max(abs(a - c) for a, c in zip(got, expected)))
    assert worst <= TOL, f"max|diff|={worst}"
    print(f"\nmax|diff| по 256 байтам: {worst:.3e}")


def test_no_rss_growth(ws):
    def rss_kb():
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024

    for i in range(1000):
        ws.encode_and_project(i % 256)
    before = rss_kb()
    for i in range(10000):
        ws.encode_and_project(i % 256)
    after = rss_kb()
    assert after - before < 2048, f"RSS вырос на {after - before} КиБ"
    print(f"\nRSS: {before} -> {after} КиБ на 10000 итераций")


def test_timing(ws):
    reps = 2000
    t0 = time.perf_counter()
    for i in range(reps):
        ws.encode_and_project(i % 256)
    us = (time.perf_counter() - t0) / reps * 1e6
    print(f"\nencode_and_project: {us:.1f} мкс/байт")
    assert us < 2000


def test_sdr_index(ws):
    if not os.path.exists(SDR_INDEX_REF):
        pytest.skip(f"нет Rust-эталона {SDR_INDEX_REF}")
    ref = {}
    for line in open(SDR_INDEX_REF):
        parts = line.split()
        if parts[0] == "search":
            ref[parts[1]] = (int(parts[2]), [
                (int(p.split(":")[0]), struct.unpack("<d", bytes.fromhex(p.split(":")[1])[::-1])[0])
                for p in parts[4:]
            ])
    base = [0, 65, 255, 65, 65]
    bank = array.array("Q", [0] * (len(base) * SDR_WORDS))
    bank_addr, _ = bank.buffer_info()
    for i, b in enumerate(base):
        ws.byte_basis.byte_basis(b, bank_addr + i * SDR_WORDS * 8)
    for name in ("tie", "n_gt_k", "zero_query"):
        top_k, expected = ref[name]
        ws.query_buf[:] = array.array("Q", [0] * SDR_WORDS)
        if name != "zero_query":
            ws.byte_basis.byte_basis(65, ws.query_addr)
        assert ws.search(bank, len(base), top_k) == expected, name


def test_stage2_predict(ws):
    if not os.path.exists(LATENT_JEPA_REF):
        pytest.skip(f"нет Rust-эталона {LATENT_JEPA_REF}")
    ref = None
    for line in open(LATENT_JEPA_REF):
        parts = line.split()
        if parts[0] == "predict" and parts[1] == "y":
            ref = parts[2]
    # f32-деление, как в Rust: (x as f32) / (den as f32)
    fdiv = lambda x, den: struct.unpack("f", struct.pack("f", struct.unpack("f", struct.pack("f", x))[0]
                                                       / struct.unpack("f", struct.pack("f", float(den)))[0]))[0]
    # эталон LatentPredictor::new(12345): проекция воркспейса должна быть с тем же seed
    ws = FugaWorkspace(seed=12345)
    for i in range(DIM * DIM):
        ws.w_buf[i] = fdiv((i * 2654435761) % 10007, 10007)
    ctx_bytes = [0, 65, 255, 65, 7]
    ctx = array.array("Q", [0] * (len(ctx_bytes) * SDR_WORDS))
    ctx_addr, _ = ctx.buffer_info()
    for i, b in enumerate(ctx_bytes):
        ws.byte_basis.byte_basis(b, ctx_addr + i * SDR_WORDS * 8)
    got = list(ws.predict_next(ctx, len(ctx_bytes)))
    exp = [struct.unpack("f", struct.pack("I", int(ref[i:i + 8], 16)))[0] for i in range(0, len(ref), 8)]
    d = max(abs(a - b) for a, b in zip(got, exp))
    assert d <= 1e-5 * max(1.0, max(abs(v) for v in exp)), d


def test_stage3_memory(ws):
    if not os.path.exists(MEMORY_STORE_REF):
        pytest.skip(f"нет Rust-эталона {MEMORY_STORE_REF}")
    ref = {}
    last_ctx = None
    for line in open(MEMORY_STORE_REF):
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "memory":
            ref[" ".join(parts[:2])] = [
                (int(p.split(":")[0]), struct.unpack("<d", bytes.fromhex(p.split(":")[1])[::-1])[0])
                for p in parts[3:]
            ]
        elif parts[0] == "context":
            last_ctx = " ".join(parts[:2])
            ref[last_ctx] = " ".join(parts[2:])
        elif parts[0] in ("sim", "partial"):
            last_ctx = None
        elif last_ctx is not None:
            ref[last_ctx] += "\n" + " ".join(parts)
    n = 40
    entries = array.array("Q", [0] * (n * SDR_WORDS))
    texts = [f"text {i} word{i}" for i in range(n)]
    docs = [f"doc{i % 5}" for i in range(n)]
    for i in range(n):
        ws.byte_basis.byte_basis(65, ws.bits_addr)  # warm: тот же буфер, что ниже
        seed = 1000 + i
        words = []
        for _ in range(SDR_WORDS):
            seed = (seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            z = seed
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
            words.append(z ^ (z >> 31))
        entries[i * SDR_WORDS:(i + 1) * SDR_WORDS] = array.array("Q", words)
    query = array.array("Q", [0] * SDR_WORDS)
    seed = 2000
    words = []
    for _ in range(SDR_WORDS):
        seed = (seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        words.append(z ^ (z >> 31))
    query[:] = array.array("Q", words)
    got = ws.search_memory(entries, n, query, 5)
    assert got == ref["memory top5"], (got, ref["memory top5"])
    for window in (0, 1, 2):
        got_ctx = ws.retrieve_context(entries, n, query, texts, docs, window=window)
        assert got_ctx == ref[f"context w{window}"], window


def test_stage4_hierarchical_jepa(ws):
    if not os.path.exists(HIERARCHICAL_JEPA_REF):
        pytest.skip(f"нет Rust-эталона {HIERARCHICAL_JEPA_REF}")
    ref = {}
    for line in open(HIERARCHICAL_JEPA_REF):
        parts = line.split()
        if parts[0] == "hj" and parts[1] in ("predict", "learn", "bw", "delta_ones"):
            key = " ".join(parts[:3])
            ref[key] = parts[-1]
    mask = (1 << 64) - 1
    ctx = array.array("Q")
    for i in range(10):
        seed = 100 + i
        for _ in range(SDR_WORDS):
            seed = (seed + 0x9E3779B97F4A7C15) & mask
            z = seed
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            ctx.append(z ^ (z >> 31))
    actual = array.array("Q")
    for i in range(3):
        seed = 500 + i
        for _ in range(SDR_WORDS):
            seed = (seed + 0x9E3779B97F4A7C15) & mask
            z = seed
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            actual.append(z ^ (z >> 31))
    got_out = list(ws.hj_predict(ctx, 10))
    for li in range(3):
        got = "".join(f"{w:016x}" for w in got_out[li * SDR_WORDS:(li + 1) * SDR_WORDS])
        assert got == ref[f"hj predict {li}"], li

    def rss_kb():
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024

    t0 = time.perf_counter()
    reps = 3
    for _ in range(reps):
        ws.hj_learn(ctx, 10, actual)
    ms = (time.perf_counter() - t0) / reps * 1e3
    exp = [struct.unpack("<d", bytes.fromhex(ref["hj learn 9"][i:i + 16])[::-1])[0] for i in range(0, 48, 16)]
    assert list(ws.hj_losses) == exp, (list(ws.hj_losses), exp)
    before = rss_kb()
    for _ in range(20):
        ws.hj_predict(ctx, 10)
    assert rss_kb() - before < 2048, "RSS вырос"
    print(f"\nH-JEPA learn: {ms:.2f} мс/шаг, RSS {before} -> {rss_kb()} КиБ")


def test_stage6_hybrid_core(ws):
    if not os.path.exists(HYBRID_CORE_REF):
        pytest.skip(f"нет Rust-эталона {HYBRID_CORE_REF}")
    ref = {}
    for line in open(HYBRID_CORE_REF):
        parts = line.split()
        if parts[0] == "step":
            ref[int(parts[1])] = (parts[2], parts[3], parts[4], int(parts[6]))
    mask = (1 << 64) - 1

    def splitmix(z):
        z = (z + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    def fval(i):
        return struct.unpack("f", struct.pack("I", 0x3F000000 | ((splitmix(i) >> 33) & 0x007FFFFF)))[0]

    def latent(seed):
        return array.array("f", [fval(seed + i) - 0.75 for i in range(DIM)])

    hv_buf = array.array("Q", [0] * SDR_WORDS)
    seed = 4242
    for i in range(SDR_WORDS):
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        hv_buf[i] = z ^ (z >> 31)

    def rss_kb():
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024

    t0 = time.perf_counter()
    for step in range(50):
        errs = ws.hc_step(latent(100 + step * 7), latent(9000 + step * 3), hv_buf,
                          latent(20000 + step), latent(30000 + step))
        ew, ek, ep, vsteps = ref[step]
        for got, exp, name in ((errs[0], ew, "err_w"), (errs[1], ek, "err_kan"), (errs[2], ep, "err_patch")):
            e = struct.unpack("<f", bytes.fromhex(exp)[::-1])[0]
            assert abs(got - e) <= 1e-5 * max(1.0, abs(e)), (step, name, got, e)
        assert ws.hc_ctrl[7] == vsteps, (step, ws.hc_ctrl[7], vsteps)
        if step == 24:
            dirs = array.array("f")
            for seed0 in (50000, 50001, 50002):
                dirs.extend(latent(seed0))
            ws.hc_consolidate(dirs)
    ms = (time.perf_counter() - t0) / 50 * 1e3
    before = rss_kb()
    for step in range(100):
        ws.hc_step(latent(100), latent(9000), hv_buf, latent(20000), latent(30000))
    assert rss_kb() - before < 2048, "RSS вырос"
    print(f"\nHybridCore::step: {ms:.2f} мс/шаг, RSS {before} -> {rss_kb()} КиБ")
