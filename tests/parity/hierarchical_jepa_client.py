"""Паритет Стадии 4, шаг 1: JepaLevel::predict_continuous_bundled против Rust.

Эталон: examples/hierarchical_jepa_ref.rs ->
  cargo run --release --example hierarchical_jepa_ref > /tmp/hierarchical_jepa_ref.txt
Запуск: .venv/bin/python tests/parity/hierarchical_jepa_client.py
"""
import array
import struct
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import hierarchical_jepa  # noqa: E402

PERM_EXPANSION = 4
REF_PATH = "/tmp/hierarchical_jepa_ref.txt"
MASK64 = (1 << 64) - 1


def hv(seed, dim):
    words = []
    s = seed
    for _ in range((dim + 63) // 64):
        s = (s + 0x9E3779B97F4A7C15) & MASK64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        words.append(z ^ (z >> 31))
    rem = dim % 64
    if rem:
        words[-1] &= (1 << rem) - 1
    return array.array("Q", words)


def addr(buf):
    return buf.buffer_info()[0]


TRAIN_CASES = {
    "t8192_c4_n4_k0": (8192, 4, 4, 0),
    "t8192_c4_n4_k5": (8192, 4, 4, 5),
    "t13_c4_n4_k0": (13, 4, 4, 0),
    "t13_c4_n2_k3": (13, 4, 2, 3),
}


def run_train(ref):
    checked = 0
    for name, (dim, ctx_len, n_ctx, top_k) in TRAIN_CASES.items():
        bcount = ctx_len * PERM_EXPANSION
        perm = array.array("q", [max(((i * 977 + 13) % dim), 1) for i in range(bcount)])
        bw = array.array("d", [(i - 3.0) / 7.0 for i in range(bcount)])
        ctx = array.array("Q")
        for i in range(n_ctx):
            ctx.extend(hv(100 + i, dim))
        actual = hv(777, dim)
        loss = array.array("d", [0.0])
        ctrl = array.array("q", [dim, ctx_len, n_ctx, 2, top_k, 1, 0, 0])
        assert hierarchical_jepa.train_step_bundled(
            addr(ctx), addr(actual), addr(perm), addr(bw), addr(ctrl), addr(loss)) == 0
        exp_loss = struct.unpack("<d", bytes.fromhex(ref[f"{name} loss"])[::-1])[0]
        assert loss[0] == exp_loss, (name, "loss", loss[0], exp_loss)
        assert ctrl[7] == int(ref[f"{name} delta_ones"]), (name, "delta_ones")
        got_bw = "".join(f"{struct.unpack('Q', struct.pack('d', v))[0]:016x}" for v in bw)
        assert got_bw == ref[f"{name} bw"], (name, "bundling_weights")
        checked += 1
    print(f"{checked} кейсов train_step_bundled совпали с Rust побитово")


HJ_LEVELS = [(4,), (3,), (2,)]  # context_len уровней (DEFAULT_L*_CTX)
CTX0, CTX1, CTX2 = 4, 3, 2


def setup_hj(dim):
    perms, bws, bases = [], [], []
    pos = 0
    for li, (ctx_len,) in enumerate(HJ_LEVELS):
        bcount = ctx_len * PERM_EXPANSION
        # у каждого уровня свои массивы с индексацией от 0 (Rust: level.perm_offsets)
        perms.extend(max(((i * 977 + 13 + li * 101) % dim), 1) for i in range(bcount))
        bws.extend((i - 3.0) / 7.0 for i in range(bcount))
        bases.append(pos)
        pos += bcount
    return array.array("q", perms), array.array("d", bws), bases


def run_hj(ref):
    dim = 8192
    wc = dim // 64
    perm, bw, bases = setup_hj(dim)
    ctx = array.array("Q")
    for i in range(10):
        ctx.extend(hv(100 + i, dim))
    off = array.array("q", [dim, 0] + sum([[bases[li], HJ_LEVELS[li][0], 0] for li in range(3)], []))
    out_hv = array.array("Q", [0] * (3 * wc))
    raw = array.array("d", [0.0] * dim)
    assert hierarchical_jepa.hj_predict(addr(ctx), 10, addr(off), addr(bw), addr(perm),
                                       addr(out_hv), addr(raw)) == 0
    for li in range(3):
        got = "".join(f"{w:016x}" for w in out_hv[li * wc:(li + 1) * wc])
        assert got == ref[f"hj predict {li}"], (li, "predict")
    actual = array.array("Q")
    for i in range(3):
        actual.extend(hv(500 + i, dim))
    off[1] = 10
    losses = array.array("d", [0.0] * 3)
    for step in range(10):
        assert hierarchical_jepa.hj_learn(addr(ctx), addr(actual), addr(off),
                                         addr(bw), addr(perm), addr(losses)) == 0
        exp = [struct.unpack("<d", bytes.fromhex(ref[f"hj learn {step}"][i:i + 16])[::-1])[0] for i in range(0, 48, 16)]
        assert list(losses) == exp, (step, list(losses), exp)
    for li in range(3):
        got_bw = "".join(f"{struct.unpack('Q', struct.pack('d', v))[0]:016x}"
                        for v in bw[bases[li]:bases[li] + HJ_LEVELS[li][0] * PERM_EXPANSION])
        assert got_bw == ref[f"hj bw {li}"], (li, "bw")
        assert off[4 + li * 3] == int(ref[f"hj delta_ones {li}"]), (li, "delta_ones")
    print("HierarchicalJEPA predict/learn: 10 шагов совпали с Rust побитово")


def main():
    cases = {
        "d8192_c4_n4": (8192, 4, 4),
        "d16384_c3_n3": (16384, 3, 3),
        "d32768_c2_n2": (32768, 2, 2),
        "d13_c4_n4": (13, 4, 4),
        "d13_c4_n2": (13, 4, 2),
        "d8192_c4_n0": (8192, 4, 0),
    }
    ref = {}
    lines = []
    for line in open(REF_PATH):
        parts = line.split()
        if parts[0].startswith("t") or parts[0] == "hj":
            if parts[0] == "hj":
                key = " ".join(parts[:3]) if parts[1] in ("predict", "bw", "delta_ones") else " ".join(parts[:3])
            else:
                key = " ".join(parts[:2])
            ref[key] = parts[-1]
        else:
            lines.append(line)
    checked = 0
    for line in lines:
        name, dim, n_ctx, expected = line.split()
        dim, n_ctx = int(dim), int(n_ctx)
        ctx_len = cases[name][1]
        bcount = ctx_len * PERM_EXPANSION
        perm = array.array("q", [max(((i * 977 + 13) % dim), 1) for i in range(bcount)])
        bw = array.array("d", [(i - 3.0) / 7.0 for i in range(bcount)])
        ctx = array.array("Q")
        for i in range(n_ctx):
            ctx.extend(hv(100 + i, dim))
        out = array.array("d", [0.0] * dim)
        ctrl = array.array("q", [dim, ctx_len, n_ctx, 1, 0, 1, 0])
        assert hierarchical_jepa.predict_continuous_bundled(
            addr(ctx), addr(bw), addr(perm), addr(bw), addr(ctrl), addr(out)) == 0
        got = "".join(f"{struct.unpack('Q', struct.pack('d', v))[0]:016x}" for v in out)
        assert got == expected, (name, "побитовое расхождение")
        checked += 1
    print(f"{checked} кейсов predict_continuous_bundled совпали с Rust побитово")
    run_train(ref)
    run_hj(ref)


if __name__ == "__main__":
    main()
