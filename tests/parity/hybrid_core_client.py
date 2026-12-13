"""Паритет Стадии 6: HybridCore::step 50 шагов + consolidate.

Эталон: examples/hybrid_core_ref.rs ->
  cargo run --release --example hybrid_core_ref > /tmp/hybrid_core_ref.txt
Запуск: .venv/bin/python tests/parity/hybrid_core_client.py
Входы - точные Float32 из битов (splitmix64), как в эталоне.
"""
import array
import struct
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import hybrid_core  # noqa: E402

D = 768
DG1 = 5
WORDS = 128
STEPS = 50
MASK64 = (1 << 64) - 1
REF_PATH = "/tmp/hybrid_core_ref.txt"


def splitmix(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def fval(i):
    return struct.unpack("f", struct.pack("I", 0x3F000000 | ((splitmix(i) >> 33) & 0x007FFFFF)))[0]


def latent(seed):
    return array.array("f", [fval(seed + i) - 0.75 for i in range(D)])


def hv(seed):
    words, s = [], seed
    for _ in range(WORDS):
        s = (s + 0x9E3779B97F4A7C15) & MASK64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        words.append(z ^ (z >> 31))
    return array.array("Q", words)


def addr(buf):
    return buf.buffer_info()[0]


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def main():
    ref_steps = {}
    ref_other = {}
    for line in open(REF_PATH):
        parts = line.split()
        if parts[0] == "step":
            ref_steps[int(parts[1])] = (parts[2], parts[3], parts[4], int(parts[6]))
        elif parts[0] == "consolidated":
            ref_other["consolidated"] = int(parts[1])
        elif parts[0] in ("last_vicreg", "updates", "w_local", "w_patch", "p_owm"):
            ref_other[parts[0]] = parts[1:]
        elif parts[0].endswith("_full"):
            ref_other[parts[0]] = parts[1]

    # io-арена: z_ctx[D] | z_target[D] | hv[128 u64] | w_local | w_patch |
    # p_owm | kan_w | patch_ctx | patch_tgt | errs[3]
    io_len = 2 * D + WORDS * 2 + D * D * 3 + D * D * DG1 + 2 * D + 3
    io = array.array("f", [0.0] * io_len)
    base = 0
    off_hv = 2 * D
    off_w = 2 * D + WORDS * 2
    off_wp = off_w + D * D
    off_p = off_wp + D * D
    off_k = off_p + D * D
    off_pc = off_k + D * D * DG1
    off_pt = off_pc + D
    off_err = off_pt + D
    hv_buf = hv(4242)
    hv_words = array.array("Q", hv_buf)
    io[off_hv:off_hv + WORDS * 2] = array.array("f", hv_words.tobytes())
    for i in range(D):
        io[off_w + i * D + i] = 1.0
        io[off_p + i * D + i] = 1.0
    ctrl = array.array("q", [0] * 11)
    ctrl[0] = 500
    ctrl[1] = 1000
    ctrl[2] = 10
    ctrl[3] = 10
    ctrl[4] = 1
    ctrl[8] = 10
    ctrl[9] = 1
    ctrl[10] = 1
    arena = array.array("f", [0.0] * (7 * D + D * DG1 + 3 * 16 * D + D * D + 16 * D + 2 * D + 2 * D))
    dirs = array.array("f")
    for seed in (50000, 50001, 50002):
        dirs.extend(latent(seed))

    checked = 0
    for step in range(STEPS):
        io[0:D] = latent(100 + step * 7)
        io[D:2 * D] = latent(9000 + step * 3)
        io[off_pc:off_pc + D] = latent(20000 + step)
        io[off_pt:off_pt + D] = latent(30000 + step)
        assert hybrid_core.hybrid_core_step(addr(io), addr(ctrl), addr(arena)) == 0
        ew, ek, ep, vsteps = ref_steps[step]
        errs = io[off_err:off_err + 3]
        for got, exp, name in ((errs[0], ew, "err_w"), (errs[1], ek, "err_kan"), (errs[2], ep, "err_patch")):
            e = struct.unpack("<f", bytes.fromhex(exp)[::-1])[0]
            assert abs(got - e) <= 1e-5 * max(1.0, abs(e)), (step, name, got, e)
        assert ctrl[7] == vsteps, (step, ctrl[7], vsteps)
        if step == 24:
            assert hybrid_core.consolidate(addr(dirs), 3, 0.1, addr(io) + off_p * 4) == 0
        checked += 1
    # финальные веса: поэлементно по atol + rtol·|ref| (как для численных тензоров)
    atol, rtol = 1e-5, 1e-5
    for name, off in (("w_local", off_w), ("w_patch", off_wp), ("p_owm", off_p)):
        h = ref_other[f"{name}_full"]
        exp = [struct.unpack("f", struct.pack("I", int(h[i:i + 8], 16)))[0] for i in range(0, len(h), 8)]
        bad = [(j, io[off + j], exp[j]) for j in range(D * D)
               if abs(io[off + j] - exp[j]) > atol + rtol * abs(exp[j])]
        assert not bad, (name, len(bad), bad[:3])
        print(f"{name}: 0 нарушений из {D * D}")
    print(f"{checked} шагов HybridCore::step совпали с Rust (допуск 1e-5), веса в допуске")


if __name__ == "__main__":
    main()
