"""Паритет Стадии 3 (AttractorIndex::search, MemoryStore::search, retrieve_context).

Эталон: examples/memory_store_ref.rs ->
  cargo run --release --example memory_store_ref > /tmp/memory_store_ref.txt
Запуск: .venv/bin/python tests/parity/memory_store_client.py
"""
import array
import struct
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import memory_store  # noqa: E402

WORDS = 128
DIM = WORDS * 64
NUM_ATTRACTORS = 64
REF_PATH = "/tmp/memory_store_ref.txt"
MASK64 = (1 << 64) - 1


def hv(seed):
    words = []
    s = seed
    for _ in range(WORDS):
        s = (s + 0x9E3779B97F4A7C15) & MASK64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        words.append(z ^ (z >> 31))
    return array.array("Q", words)


def addr(buf):
    return buf.buffer_info()[0]


def parse_ref():
    ref = {}
    last_ctx = None
    for line in open(REF_PATH):
        parts = line.split()
        if not parts:
            continue
        if parts[0] in ("attractor", "memory"):
            ref[" ".join(parts[:2])] = [
                (int(p.split(":")[0]), struct.unpack("<d", bytes.fromhex(p.split(":")[1])[::-1])[0])
                for p in parts[3:]
            ]
        elif parts[0] == "context":
            # retrieve_context возвращает многострочную строку: продолжения
            # идут следующими физическими строками до следующего "context".
            last_ctx = " ".join(parts[:2])
            ref[last_ctx] = " ".join(parts[2:])
        elif parts[0] in ("sim", "partial"):
            ref[parts[0]] = struct.unpack("<d", bytes.fromhex(parts[1])[::-1])[0]
        elif last_ctx is not None:
            ref[last_ctx] += "\n" + " ".join(parts)
    return ref


def read_top(out, top_k):
    # раскладка: Int64 idx[top_k] | Float64 score[top_k] | Int64 count
    count = out[2 * top_k]
    scores = array.array("d", out[top_k:2 * top_k].tobytes())
    return list(zip(out[:count], scores[:count]))


def entry_text(i):
    return f"text {i} word{i}"


def entry_doc(i):
    return f"doc{i % 5}"


def format_context(indices, entries_text, entries_doc, window):
    # Rust retrieve_context (src/ai/memory_store.rs:358): дедупликация по тексту,
    # заголовок "[doc sim=..]", соседи "[doc ctx]".
    seen = set()
    lines = []
    sims = {}
    for idx, sim in entries_sims:
        sims[idx] = sim
    for code in indices:
        if code <= -2:
            idx = -2 - code
            if entries_text[idx] in seen:
                continue
            seen.add(entries_text[idx])
            lines.append(f"[{entries_doc[idx]} sim={sims[idx]:.3f}] {entries_text[idx]}")
            for delta in range(1, window + 1):
                if idx >= delta:
                    prev = idx - delta
                    if entries_text[prev] not in seen:
                        seen.add(entries_text[prev])
                        lines.append(f"[{entries_doc[prev]} ctx] {entries_text[prev]}")
                if idx + delta < len(entries_text):
                    nxt = idx + delta
                    if entries_text[nxt] not in seen:
                        seen.add(entries_text[nxt])
                        lines.append(f"[{entries_doc[nxt]} ctx] {entries_text[nxt]}")
    return "\n".join(lines)


def main():
    ref = parse_ref()
    n = 40
    entries = array.array("Q", [0] * (n * WORDS))
    texts = [entry_text(i) for i in range(n)]
    docs = [entry_doc(i) for i in range(n)]
    for i in range(n):
        entries[i * WORDS:(i + 1) * WORDS] = hv(1000 + i)
    query = hv(2000)

    va, vb = hv(1000), hv(1001)
    got_sim = memory_store.similarity(addr(va), addr(vb), WORDS)
    assert got_sim == ref["sim"], (got_sim, ref["sim"])
    print("similarity: побитово совпала")

    # attractors: кластеры (i*7) % 64, как в эталоне
    attractors = array.array("Q", [0] * (NUM_ATTRACTORS * WORDS))
    for k in range(NUM_ATTRACTORS):
        attractors[k * WORDS:(k + 1) * WORDS] = hv(3000 + k)
    clusters = [[] for _ in range(NUM_ATTRACTORS)]
    for i in range(n):
        clusters[(i * 7) % NUM_ATTRACTORS].append(i)
    offsets = array.array("q", [0])
    flat = array.array("q")
    for c in clusters:
        flat.extend(c)
        offsets.append(len(flat))
    out = array.array("q", [0] * (2 * 128 + 1))
    for name, top_k, top_a in (("full", 5, 64), ("few", 2, 3), ("one", 1, 1)):
        ctrl = array.array("q", [WORDS, NUM_ATTRACTORS, n, top_a, top_k])
        assert memory_store.attractor_search(addr(attractors), addr(entries), addr(query), addr(offsets),
                                             addr(flat), addr(ctrl), addr(out)) == 0
        got = read_top(out, top_k)
        assert got == ref[f"attractor {name}"], (name, got, ref[f"attractor {name}"])
        print(f"attractor {name}: совпал ({len(got)} записей)")

    prompts = array.array("Q", [])
    for name, top_k in (("top3", 3), ("top5", 5), ("all", 100)):
        ctrl = array.array("q", [WORDS, n, 0, top_k])
        assert memory_store.memory_search(addr(entries), addr(query), addr(prompts), addr(ctrl), addr(out)) == 0
        got = read_top(out, top_k)
        assert got == ref[f"memory {name}"], (name, got[:3], ref[f"memory {name}"][:3])
        print(f"memory {name}: совпал ({len(got)} записей)")
    empty = array.array("Q", [0] * WORDS)
    ctrl = array.array("q", [WORDS, 0, 0, 3])
    assert memory_store.memory_search(addr(empty), addr(query), addr(prompts), addr(ctrl), addr(out)) == 0
    assert read_top(out, 3) == ref["memory empty"]
    print("memory empty: совпал")

    global entries_sims
    entries_sims = ref["memory all"]
    for name, window in (("w0", 0), ("w1", 1), ("w2", 2)):
        ctrl = array.array("q", [WORDS, n, 3, window])
        out_len = memory_store.context_window(addr(entries), addr(query), addr(ctrl), addr(out))
        codes = list(out[:out_len])
        assert codes[-1] == -1
        codes = codes[:-1]
        got = format_context(codes, texts, docs, window)
        assert got == ref[f"context {name}"], (name, got, ref[f"context {name}"])
        print(f"context {name}: совпал ({len(codes) - 1} индексов)")
    print("OK")


if __name__ == "__main__":
    main()
