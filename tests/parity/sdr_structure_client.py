"""Паритет structure_sdr_from_sdrs / encode_bytes_sdr против Rust.

Эталон: examples/sdr_structure_ref.rs ->
  cargo run --release --example sdr_structure_ref > /tmp/sdr_structure_ref.txt
Запуск: .venv/bin/python tests/parity/sdr_structure_client.py
"""
import array
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import byte_basis  # noqa: E402
import sdr_structure  # noqa: E402

WORDS = 128
BYTES = WORDS * 8
REF_PATH = "/tmp/sdr_structure_ref.txt"

TOKEN_CASES = {
    "one": [65],
    "three": [0, 65, 255],
    "repeat8": [65] * 8,
    "cycle64": [(i * 37) % 256 for i in range(64)],
}
BYTE_CASES = {
    "one": b"A",
    "hello": b"HELLO WORLD",
    "repeat": b"x" * 70,
    "long": bytes(ord("a") + (i % 26) for i in range(80)),
}


def hexslot(buf):
    return " ".join(f"{buf[i]:016x}" for i in range(WORDS))


def main():
    out = array.array("Q", [0] * WORDS)
    out_addr, _ = out.buffer_info()
    checked = 0
    for line in open(REF_PATH):
        parts = line.split()
        kind, name, expected = parts[0], parts[1], " ".join(parts[2:])
        if kind == "structure":
            tokens = TOKEN_CASES.get(name, []) if name != "empty" else []
            bank = array.array("Q", [0] * (len(tokens) * WORDS))
            bank_addr, _ = bank.buffer_info()
            for k, b in enumerate(tokens):
                byte_basis.byte_basis(b, bank_addr + k * BYTES)
            n_slots = len(bank) // WORDS  # фактическое число слотов буфера, не счётчик
            assert sdr_structure.structure_sdr_from_sdrs(bank_addr, n_slots, out_addr) == 0
        else:
            data = BYTE_CASES[name] if name != "empty" else b""
            buf = array.array("B", data)
            buf_addr, _ = buf.buffer_info()
            assert sdr_structure.encode_bytes_sdr(buf_addr, len(data), out_addr) == 0
        assert hexslot(out) == expected, (kind, name)
        checked += 1
    print(f"{checked} проверок стадии 0 (structure/encode) совпали с Rust")


if __name__ == "__main__":
    main()
