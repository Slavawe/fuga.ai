"""Клиент Python -> Mojo для SdrEncoder::encode. Эталон: examples/sdr_encode_ref.rs.

Буферы (владелец — Python):
  bits: array('Q', 128)          — упакованный битсет
  proj: array('f', 8192*dim)     — таблица проекций, строится один раз
  out:  array('f', dim)          — плотный латент
"""
import array
import sys
import time

MOJO_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, MOJO_DIR)

import mojo.importer  # noqa: E402
import byte_basis  # noqa: E402
import sdr_encoder  # noqa: E402

DIM = 768
SEED = 0x9E3779B97F4A7C15
REF_PATH = "/tmp/sdr_encode_ref.txt"
TOL = 1e-6


def load_ref():
    ref = {}
    for line in open(REF_PATH):
        parts = line.split()
        if parts[0] == "LATENT_DIM":
            assert int(parts[1]) == DIM
            continue
        ref[parts[0]] = [float(x) for x in parts[1:]]
    return ref


def seed_as_signed(seed):
    """ABI: seed едет как знаковый int64 (дополнение до двух), Mojo делает UInt64(...)."""
    return seed - (1 << 64) if seed >= (1 << 63) else seed


def make_projection():
    proj = array.array("f", bytes(4 * 8192 * DIM))
    addr, _ = proj.buffer_info()
    t0 = time.perf_counter()
    sdr_encoder.build_projection(seed_as_signed(SEED), addr, DIM)
    print(f"build_projection: {(time.perf_counter() - t0):.3f} с (один раз)")
    return proj


def encode(proj, bits, out):
    ba, _ = bits.buffer_info()
    pa, _ = proj.buffer_info()
    oa, _ = out.buffer_info()
    sdr_encoder.encode(ba, pa, oa, DIM)


def compare(name, ref_values, got):
    assert len(ref_values) == DIM and len(got) == DIM
    worst = max(abs(a - b) for a, b in zip(ref_values, got))
    assert worst <= TOL, f"{name}: max|diff|={worst} > {TOL}"
    print(f"{name:6s}: max|diff|={worst:.3e} ok")


def main():
    ref = load_ref()
    proj = make_projection()
    bits = array.array("Q", [0] * 128)
    bits_addr, _ = bits.buffer_info()
    out = array.array("f", [0.0] * DIM)

    for b in (0, 65, 255):
        byte_basis.byte_basis(b, bits_addr)
        encode(proj, bits, out)
        compare(f"byte{b}", ref[f"byte{b}"], out)

    for i in range(128):
        bits[i] = 0
    encode(proj, bits, out)
    compare("empty", ref["empty"], out)

    byte_basis.byte_basis(65, bits_addr)
    reps = 50
    t0 = time.perf_counter()
    for _ in range(reps):
        encode(proj, bits, out)
    us = (time.perf_counter() - t0) / reps * 1e6
    print(f"encode через Python->Mojo: {us:.2f} мкс/вызов")
    print("OK")


if __name__ == "__main__":
    main()
