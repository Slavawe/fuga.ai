"""Паритет SdrIndex::search / search_cross против Rust.

Эталон: examples/sdr_index_ref.rs ->
  cargo run --release --example sdr_index_ref > /tmp/sdr_index_ref.txt
Запуск: .venv/bin/python tests/parity/sdr_index_client.py
"""
import array
import struct
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import byte_basis  # noqa: E402
import sdr_index  # noqa: E402

WORDS = 128
BYTES = WORDS * 8
REF_PATH = "/tmp/sdr_index_ref.txt"

BASE = [0, 65, 255, 65, 65]
ZEROS = [None, None, 0]
SEARCH_CASES = {
    "empty": ([], 65, 3),
    "n_lt_k": (BASE[:3], 65, 5),
    "n_gt_k": (BASE, 65, 2),
    "tie": (BASE, 65, 4),
    "zero_overlap": (ZEROS, 65, 3),
    "zero_query": (BASE, None, 3),
    "k_zero": (BASE, 65, 0),
}
CROSS_CASES = {"cross": (200, 7), "cross2": (7, 200)}


def slot(buf, addr, b):
    if b is None:
        base, _ = buf.buffer_info()
        k = (addr - base) // 8
        buf[k:k + WORDS] = array.array("Q", [0] * WORDS)
    else:
        byte_basis.byte_basis(b, addr)


def main():
    checked = 0
    for line in open(REF_PATH):
        parts = line.split()
        kind, name, top_k, count = parts[0], parts[1], int(parts[2]), int(parts[3])
        expected = [(int(p.split(":")[0]), struct.unpack("<d", bytes.fromhex(p.split(":")[1])[::-1])[0])
                    for p in parts[4:]]
        assert len(expected) == count
        if kind == "search":
            nodes_bytes, qbyte, _ = SEARCH_CASES[name]
        else:
            nodes_bytes, qbyte = BASE, 65
        bank = array.array("Q", [0] * (len(nodes_bytes) * WORDS))
        bank_addr, _ = bank.buffer_info()
        for k, b in enumerate(nodes_bytes):
            slot(bank, bank_addr + k * BYTES, b)
        q = array.array("Q", [0] * WORDS)
        q_addr, _ = q.buffer_info()
        slot(q, q_addr, qbyte)
        k = max(top_k, 1)
        # out: Int64 idx[k] | Float64 score[k] | Int64 count
        out = array.array("q", [0] * (2 * k + 1))
        out_addr, _ = out.buffer_info()
        if kind == "search":
            rc = sdr_index.search(bank_addr, len(nodes_bytes), q_addr, top_k, out_addr)
        else:
            dq, di = CROSS_CASES[name]
            dq_buf = array.array("Q", [0] * WORDS)
            di_buf = array.array("Q", [0] * WORDS)
            dq_addr, _ = dq_buf.buffer_info()
            di_addr, _ = di_buf.buffer_info()
            slot(dq_buf, dq_addr, dq)
            slot(di_buf, di_addr, di)
            rc = sdr_index.search_cross(bank_addr, len(nodes_bytes), q_addr, dq_addr, di_addr,
                                       top_k, out_addr)
        assert rc == 0, (kind, name, rc)
        out_i = out[:k]
        out_s = array.array("d", out[k:2 * k].tobytes())
        out_c = out[2 * k]
        got = list(zip(out_i[:out_c], out_s[:out_c]))
        assert out_c == count, (kind, name, out_c, count)
        assert got == expected, (kind, name, got, expected)
        checked += 1
    print(f"{checked} проверок SdrIndex совпали с Rust (score - биты f64)")


if __name__ == "__main__":
    main()
