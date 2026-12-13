"""Клиент Python -> Mojo для byte_basis. Эталон: examples/byte_basis_ref.rs.

Буферы: array('Q', [0]*128) для битсета (1024 байта), array('B') для входа.
Владелец памяти — Python; Mojo читает/пишет по адресу через buffer_info().
"""
import array
import sys
import time

MOJO_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, MOJO_DIR)

import mojo.importer  # noqa: E402
import byte_basis  # noqa: E402

REF_PATH = "/tmp/byte_basis_ref.txt"


def load_ref():
    ref = {}
    for line in open(REF_PATH):
        left, right = line.split("|")
        b = int(left.split()[0])
        ref[b] = [int(x, 16) for x in right.split()]
    return ref


def main():
    ref = load_ref()
    out = array.array("Q", [0] * 128)
    out_addr, out_len = out.buffer_info()
    assert out_len == 128

    for b in range(256):
        for i in range(128):
            out[i] = 0
        byte_basis.byte_basis(b, out_addr)
        assert list(out) == ref[b], f"byte {b} расходится с Rust"
    print("256/256 байт: 128 слов совпали побайтово с Rust")

    # Правило маппинга бита: k -> слово k >> 6, бит k & 63.
    for k in (0, 63, 64, 8191):
        buf = array.array("Q", [0] * 128)
        buf[k >> 6] = 1 << (k & 63)
        addr, _ = buf.buffer_info()
        assert byte_basis.popcount_bitset(addr, 128) == 1, k

    # Границы битсета через мост: пустой, полный, одиночные биты.
    cases = [
        ("пустой", array.array("Q", [0] * 128), 0),
        ("полный", array.array("Q", [0xFFFFFFFFFFFFFFFF] * 128), 8192),
        ("бит 0", array.array("Q", [0] * 128), 1),
        ("бит 63", array.array("Q", [0] * 128), 1),
        ("бит 64", array.array("Q", [0] * 128), 1),
        ("бит 8191", array.array("Q", [0] * 128), 1),
    ]
    cases[2][1][0] = 1 << 0
    cases[3][1][0] = 1 << 63
    cases[4][1][1] = 1 << 0
    cases[5][1][127] = 1 << 63
    for name, buf, expected in cases:
        addr, _ = buf.buffer_info()
        got = byte_basis.popcount_bitset(addr, 128)
        assert got == expected, f"{name}: popcount {got} != {expected}"
    print("границы битсета (пустой/полный/0/63/64/8191): ok")

    reps = 100
    t0 = time.perf_counter()
    for _ in range(reps):
        for b in range(256):
            byte_basis.byte_basis(b, out_addr)
    us = (time.perf_counter() - t0) / (reps * 256) * 1e6
    print(f"byte_basis через Python->Mojo: {us:.2f} мкс/вызов")
    print("OK")


if __name__ == "__main__":
    main()
