"""Паритет Стадии 5: kan_forward, vicreg_loss_and_grad, project_grad_row_owm.

Эталон: examples/hybrid_ops_ref.rs ->
  cargo run --release --example hybrid_ops_ref > /tmp/hybrid_ops_ref.txt
Запуск: .venv/bin/python tests/parity/hybrid_ops_client.py
Входы - точные Float32 из битов (0x3f000000 | мантисса): одинаковы в Rust и Python.
"""
import array
import struct
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import hybrid_ops  # noqa: E402

REF_PATH = "/tmp/hybrid_ops_ref.txt"
MASK64 = (1 << 64) - 1
LATENT_DIM = 768


def splitmix(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def fbits(i):
    return 0x3F000000 | ((splitmix(i) >> 33) & 0x007FFFFF)


def fval(i):
    return struct.unpack("f", struct.pack("I", fbits(i)))[0]


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def addr(buf):
    return buf.buffer_info()[0]


def unhexf(h):
    return [struct.unpack("f", struct.pack("I", int(h[i:i + 8], 16)))[0] for i in range(0, len(h), 8)]


def scale_of(v):
    return max(1.0, max(abs(x) for x in v)) if v else 1.0


def main():
    ref = {}
    for line in open(REF_PATH):
        parts = line.split()
        key = " ".join(parts[:2])
        ref.setdefault(key, []).append(parts[2:])

    # kan_forward: численный допуск 1e-6 от масштаба (решение 09.12):
    # tanh - 1 ULP, FMA в Rust (target-cpu=native) меняет округление
    for name, out_f, in_f in (("7x13", 7, 13), ("4x768", 4, 768)):
        dg1 = 5
        x = array.array("f", [fval(100 + i) for i in range(in_f)])
        w = array.array("f", [f32(fval(1000 + i) * 0.01) for i in range(out_f * in_f * dg1)])
        scratch = array.array("f", [0.0] * (in_f * dg1))
        out = array.array("f", [0.0] * out_f)
        ctrl = array.array("q", [in_f, out_f, 4])
        assert hybrid_ops.kan_forward(addr(x), addr(w), addr(scratch), addr(out), addr(ctrl)) == 0
        exp = unhexf(ref[f"kan {name}"][0][0])
        d = max(abs(a - b) for a, b in zip(out, exp))
        assert d <= 1e-6 * scale_of(exp), (name, d)
        print(f"kan {name}: max|diff|={d:.3e} ok")

    for name, n, d in (("5x13", 5, 13), ("16x768", 16, 768)):
        z = array.array("f", [fval(50 + i) for i in range(n * d)])
        zt = array.array("f", [fval(70 + i) for i in range(n * d)])
        cov = array.array("f", [0.0] * (d * d))
        out = array.array("f", [0.0] * (2 * d + n * d + 7))
        ctrl = array.array("q", [n, d])
        fctrl = array.array("d", [0.0, 1.0, 0.04, 1.0 / LATENT_DIM ** 0.5, 1e-4])
        assert hybrid_ops.vicreg_loss_and_grad(addr(z), addr(zt), addr(cov), addr(out),
                                              addr(ctrl), addr(fctrl)) == 0
        lines = ref[f"vicreg {name}"]
        head = dict(zip(lines[0][::2], lines[0][1::2]))
        means = unhexf(lines[1][1])
        stds = unhexf(lines[2][1])
        grad = unhexf(lines[3][1])
        tol = 1e-6
        for j in range(d):
            assert abs(out[j] - means[j]) <= tol * scale_of(means), ("means", name, j)
            assert abs(out[d + j] - stds[j]) <= tol * scale_of(stds), ("stds", name, j)
        for i in range(n * d):
            assert abs(out[2 * d + i] - grad[i]) <= tol * scale_of(grad), ("grad", name, i)
        brk = out[2 * d + n * d:]
        for j, key in enumerate(("total", "inv", "var_hat", "var_target", "cov_hat", "cov_target")):
            exp = struct.unpack("<f", bytes.fromhex(head[key])[::-1])[0]
            assert abs(brk[j] - exp) <= tol * scale_of([exp]), ("breakdown", name, key, brk[j], exp)
        cov_exp = unhexf(lines[4][1])
        atol = 1e-5
        bad = [(i, cov[i], cov_exp[i]) for i in range(d * d)
               if abs(cov[i] - cov_exp[i]) > atol + tol * abs(cov_exp[i])]
        assert not bad, ("cov", name, len(bad), bad[:3])
        print(f"vicreg {name}: means/stds/grad/breakdown/cov ok")

    for name, d in (("13", 13), ("768", 768)):
        g = array.array("f", [fval(30 + i) for i in range(d)])
        p = array.array("f", [f32(fval(300 + i) * 0.001) for i in range(d * d)])
        tmp = array.array("f", [0.0] * d)
        ctrl = array.array("q", [d])
        assert hybrid_ops.project_grad_row_owm(addr(g), addr(p), addr(tmp), addr(ctrl)) == 0
        exp = unhexf(ref[f"proj {name}"][0][0])
        dd = max(abs(a - b) for a, b in zip(g, exp))
        assert dd <= 1e-6 * scale_of(exp), (name, dd)
        print(f"proj {name}: max|diff|={dd:.3e} ok")
    print("OK")


if __name__ == "__main__":
    main()
