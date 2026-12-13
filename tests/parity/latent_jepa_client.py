"""Паритет Стадии 2 (apply_p, predict_next, learn_transition_with_p, OWM) против Rust.

Эталон: examples/latent_jepa_ref.rs ->
  cargo run --release --example latent_jepa_ref > /tmp/latent_jepa_ref.txt
Запуск: .venv/bin/python tests/parity/latent_jepa_client.py
"""
import array
import struct
import sys

KERNELS_DIR = "/home/slava/fuga.ai/fuga/kernels"
sys.path.insert(0, KERNELS_DIR)

import mojo.importer  # noqa: E402,F401
import byte_basis  # noqa: E402
import latent_jepa  # noqa: E402
import sdr_encoder  # noqa: E402

DIM = 768
WORDS = 128
BYTES = WORDS * 8
REF_PATH = "/tmp/latent_jepa_ref.txt"
SEED = 12345


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def f32_div(x, den):
    # Rust: (x as f32) / (den as f32) - деление в f32, одно округление.
    return f32(f32(float(x)) / f32(float(den)))


def hexvec(vals):
    return "".join(f"{struct.unpack('I', struct.pack('f', v))[0]:08x}" for v in vals)


def unhexvec(h):
    return [struct.unpack("f", struct.pack("I", int(h[i:i + 8], 16)))[0] for i in range(0, len(h), 8)]


def addr(buf):
    return buf.buffer_info()[0]


def check_numeric(name, got, expected_hex, atol=1e-5, rtol=1e-2):
    # OWM: K×K-обращение в Float32 усиливает 1 ULP; критерий - численный.
    exp = unhexvec(expected_hex)
    assert len(got) == len(exp), (name, len(got), len(exp))
    bad = [(i, got[i], exp[i]) for i in range(len(exp))
           if abs(got[i] - exp[i]) > atol + rtol * abs(exp[i])]
    assert not bad, (name, len(bad), bad[:3])
    d = max(abs(a - b) for a, b in zip(got, exp))
    print(f"{name}: max|diff|={d:.3e} (atol={atol}, rtol={rtol}) ok")


def check(name, got, expected_hex, exact=True, tol=1e-6):
    exp = unhexvec(expected_hex)
    assert len(got) == len(exp), (name, len(got), len(exp))
    if exact:
        assert hexvec(got) == expected_hex, (name, "побитовое расхождение", max_diff(got, exp))
        print(f"{name}: побитово совпало ({len(got)} f32)")
    else:
        # порядок накопления Float32: Rust скалярный, Mojo SIMD-полосами
        d = max_diff(got, exp)
        assert d <= tol * max(1.0, max(abs(v) for v in exp)), (name, d)
        print(f"{name}: max|diff|={d:.3e} ok")


def max_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main():
    ref = {}
    for line in open(REF_PATH):
        parts = line.split()
        if parts[0] == "learn" and parts[1] == "step":
            ref[" ".join(parts[:3])] = parts[3:]
        else:
            ref[" ".join(parts[:2])] = parts[2:]

    w = array.array("f", [f32_div((i * 2654435761) % 10007, 10007) for i in range(DIM * DIM)])
    p = array.array("f", [f32_div((i * 40503) % 997, 997) for i in range(DIM * DIM)])
    x = array.array("f", [f32_div((i * 40503) % 997, 997) for i in range(DIM)])
    y = array.array("f", [0.0] * DIM)
    proj = array.array("f", bytes(4 * 8192 * DIM))
    sdr_encoder.build_projection(SEED, addr(proj), DIM)

    assert latent_jepa.apply_p(addr(p), addr(x), addr(y), DIM) == 0
    check("apply_p y", list(y), ref["apply_p y"][0], exact=False, tol=1e-5)

    ctx_bytes = [0, 65, 255, 65, 7]
    ctx = array.array("Q", [0] * (len(ctx_bytes) * WORDS))
    for i, b in enumerate(ctx_bytes):
        byte_basis.byte_basis(b, addr(ctx) + i * BYTES)
    assert latent_jepa.predict_next(addr(ctx), len(ctx_bytes), addr(proj), addr(w), addr(y), DIM) == 0
    check("predict y", list(y), ref["predict y"][0], exact=False, tol=1e-5)

    act = array.array("Q", [0] * WORDS)
    byte_basis.byte_basis(42, addr(act))
    ctrl = array.array("d", [0.01, 4.0, 50.0, 0.0])
    errs = []
    for _ in range(8):
        errs.append(latent_jepa.learn_transition_with_p(
            addr(ctx), len(ctx_bytes), addr(act), addr(proj), addr(w), addr(p), addr(ctrl), DIM))
    exp_errs = [float(ref[f"learn step {s}"][1]) for s in range(8)]
    d = max(abs(a - b) for a, b in zip(errs, exp_errs))
    assert d <= 1e-6, ("learn err", d)
    print(f"learn err: max|diff|={d:.3e} ok")
    check("learn w8", list(w), ref["learn w8"][0], exact=False, tol=1e-5)
    for _ in range(8, 50):
        latent_jepa.learn_transition_with_p(
            addr(ctx), len(ctx_bytes), addr(act), addr(proj), addr(w), addr(p), addr(ctrl), DIM)
    assert int(ctrl[3]) == 50
    check("learn w50", list(w), ref["learn w50"][0], exact=False, tol=1e-5)

    dirs = array.array("f", [0.0] * (7 * DIM))
    for j in range(6):
        for i in range(DIM):
            dirs[j * DIM + i] = f32(f32_div((i * (j + 3)) % 211, 211) - f32(0.5))
    for i in range(DIM):
        dirs[6 * DIM + i] = f32(dirs[i] * 2.0)

    out = array.array("f", [0.0] * (DIM * DIM))
    k = int(latent_jepa.owm_update(addr(p), addr(dirs), 7, 3, 0.1, addr(out), DIM))
    assert k == int(ref["owm3 k"][0]), (k, ref["owm3 k"])
    check_numeric("owm3 p", list(out), ref["owm3 p"][0])
    k = int(latent_jepa.owm_update(addr(p), addr(dirs), 7, 1, 0.1, addr(out), DIM))
    assert k == int(ref["owm1 k"][0]), (k, ref["owm1 k"])
    check_numeric("owm1 p", list(out), ref["owm1 p"][0])

    ident = array.array("f", [0.0] * (DIM * DIM))
    for i in range(DIM):
        ident[i * DIM + i] = 1.0
    k = int(latent_jepa.owm_update(addr(ident), addr(dirs), 2, 1, 0.1, addr(out), DIM))
    assert k == 1
    check_numeric("owl1 p", list(out), ref["owl1 p"][0])
    print("OK")


if __name__ == "__main__":
    main()
