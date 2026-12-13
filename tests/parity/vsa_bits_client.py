"""Паритет стадии 0 (VSA над битсетами) против Rust.

Эталон: examples/vsa_bits_ref.rs ->
  cargo run --release --example vsa_bits_ref > /tmp/vsa_bits_ref.txt
Запуск: .venv/bin/python tests/parity/vsa_bits_client.py
"""
import array
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import byte_basis  # noqa: E402
import vsa_bits  # noqa: E402

WORDS = 128
BYTES = WORDS * 8
REF_PATH = "/tmp/vsa_bits_ref.txt"
BYTE_VALUES = (0, 65, 255)


def hexslot(buf, offset=0):
    return " ".join(f"{buf[offset + i]:016x}" for i in range(WORDS))


def main():
    bank = array.array("Q", [0] * (len(BYTE_VALUES) * WORDS))
    bank_addr, _ = bank.buffer_info()
    for k, b in enumerate(BYTE_VALUES):
        byte_basis.byte_basis(b, bank_addr + k * BYTES)

    def addr(byte_val):
        return bank_addr + BYTE_VALUES.index(byte_val) * BYTES

    out = array.array("Q", [0] * WORDS)
    out_addr, _ = out.buffer_info()

    checked = 0
    for line in open(REF_PATH):
        parts = line.split()
        op = parts[0]
        if op == "popcount":
            got = vsa_bits.popcount(addr(int(parts[1])))
            assert got == int(parts[2]), (op, got, parts[2])
        elif op == "bit_at":
            got = vsa_bits.bit_at(addr(int(parts[1])), int(parts[2]))
            assert got == int(parts[3]), (op, parts[2], got, parts[3])
        elif op == "overlap":
            got = vsa_bits.overlap(addr(int(parts[1])), addr(int(parts[2])))
            assert got == int(parts[3]), (op, got, parts[3])
        elif op == "soft_overlap":
            got = vsa_bits.soft_overlap(addr(int(parts[1])), addr(int(parts[2])))
            assert abs(got - float(parts[3])) <= 1e-12, (op, got, parts[3])
        elif op == "bind":
            assert vsa_bits.bind(addr(int(parts[1])), addr(int(parts[2])), out_addr) == 0
            assert hexslot(out) == " ".join(parts[-WORDS:]), op
        elif op == "union":
            n = len(parts) - 1 - WORDS
            assert vsa_bits.union(bank_addr, n, out_addr) == 0
            assert hexslot(out) == " ".join(parts[-WORDS:]), op
        elif op == "bundle":
            n = len(parts) - 2 - WORDS
            # self = слот 0, others = следующие n слотов подряд
            assert vsa_bits.bundle(addr(BYTE_VALUES[0]), addr(BYTE_VALUES[1]), n, out_addr) == 0
            assert hexslot(out) == " ".join(parts[-WORDS:]), op
        elif op == "zero":
            assert vsa_bits.zero(out_addr) == 0
            assert hexslot(out) == " ".join(parts[-WORDS:]), op
        else:
            raise AssertionError(f"неизвестная операция {op}")
        checked += 1

    print(f"{checked} проверок стадии 0 совпали с Rust")


if __name__ == "__main__":
    main()
