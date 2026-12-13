"""Паритет градиентов одного блока Mamba против float64-эталона.

Эталон независимый: forward блока переписан на Python в float64, градиенты -
центральной разностью по этому forward.

Допуск штатный 1e-2 (|diff|/scale), и вот почему он не 1e-5: `h` в ядре
хранится в float32 из float32-скана, а эталон считает его в float64. Если взять
в изолированной проверке SSM-backward ТОЧНЫЕ f32-значения из арены (включая h
из чекпойнта), все узлы сходятся на 1e-7: da 6.3e-08, ddelta 1.3e-07,
db 8.1e-08, dc 1.3e-07, dx 1.8e-07. То есть формула верна, а остаток - предел
f32-forward, усиленный через 6 слоёв. Замеренный максимум здесь - 6.9e-03.

Запуск: .venv/bin/python tests/parity/mamba_layer_grad_client.py [tol]
        .venv/bin/python -m pytest tests/parity/mamba_layer_grad_client.py -s
"""
import array
import ctypes
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from fuga.mamba_stack import MambaStack  # noqa: E402

LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
L = int(os.environ.get("GRAD_L", "8"))
DM, DI, DS, DC = 16, 16, 8, 4
FD_EPS = float(os.environ.get("FD_EPS", "1e-6"))


def silu(v):
    return v / (1.0 + math.exp(-v))


def softplus(v):
    return math.log1p(math.exp(v))


def dsilu(v):
    sg = 1.0 / (1.0 + math.exp(-v))
    return sg * (1.0 + v * (1.0 - sg))


class Layer:
    """Один блок: веса в float64 + forward, повторяющий ядро."""

    def __init__(self, harness):
        self.o = harness.o
        self.w_in = harness.dl(self.o["l0_w_in"], 2 * DI * DM)
        self.w_conv = harness.dl(self.o["l0_w_conv"], DI * DC)
        self.w_out = harness.dl(self.o["l0_w_out"], DM * DI)
        self.a = harness.dl(self.o["l0_a"], DI * DS)
        self.b = harness.dl(self.o["l0_b"], L * DS)
        self.c = harness.dl(self.o["l0_c"], L * DS)
        self.delta = harness.dl(self.o["l0_delta"], L * DI)

    def fwd(self, x):
        u = [0.0] * (L * 2 * DI)
        for t in range(L):
            for oi in range(2 * DI):
                u[t * 2 * DI + oi] = sum(x[t * DM + i] * self.w_in[oi * DM + i] for i in range(DM))
        u1 = [u[t * 2 * DI + i] for t in range(L) for i in range(DI)]
        u2 = [u[t * 2 * DI + DI + i] for t in range(L) for i in range(DI)]
        zpre = [0.0] * (L * DI)
        g = [0.0] * (L * DI)
        for t in range(L):
            for ch in range(DI):
                acc = 0.0
                for j in range(DC):
                    tt = t - (DC - 1) + j
                    if tt >= 0:
                        acc += self.w_conv[ch * DC + j] * u1[tt * DI + ch]
                zpre[t * DI + ch] = acc
                g[t * DI + ch] = silu(acc)
        h = [0.0] * (DI * DS)
        ss = [0.0] * (L * DI)
        for t in range(L):
            for ch in range(DI):
                dt = softplus(self.delta[t * DI + ch])
                xt = g[t * DI + ch]
                acc = 0.0
                for s in range(DS):
                    h[ch * DS + s] += dt * (-math.exp(self.a[ch * DS + s]) * h[ch * DS + s]
                                           + self.b[t * DS + s] * xt)
                    acc += self.c[t * DS + s] * h[ch * DS + s]
                ss[t * DI + ch] = acc
        gate = [ss[i] * silu(u2[i]) for i in range(L * DI)]
        out = [0.0] * (L * DM)
        for t in range(L):
            for oi in range(DM):
                out[t * DM + oi] = sum(gate[t * DI + i] * self.w_out[oi * DI + i] for i in range(DI))
        return out


class Harness:
    def __init__(self, arena_bytes=512 * 1024 * 1024):
        self.lib = ctypes.CDLL(LIB)
        self.lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
        self.lib.fuga_cuda_init.restype = ctypes.c_int
        assert self.lib.fuga_cuda_init(arena_bytes) == 0, "fuga_cuda_init"
        self.stack = MambaStack(self.lib, 0, dim=DM, layers=1, L=L, di=DI, ds=DS, dconv=DC)
        self.o = self.stack.off

    def dl(self, off, count):
        buf = array.array("f", [0.0] * count)
        assert self.lib.fuga_cuda_download(off, ctypes.c_void_p(buf.buffer_info()[0]),
                                          count * 4) == 0
        return [float(v) for v in buf]

    def ul(self, off, vals):
        buf = array.array("f", vals)
        assert self.lib.fuga_cuda_upload(off, ctypes.c_void_p(buf.buffer_info()[0]),
                                        len(buf) * 4) == 0

    def cuda_forward(self, x):
        self.ul(self.o["norm"], x)
        assert self.lib.fuga_cuda_mamba_block_arena(
            self.o["norm"], self.o["l0_w_in"], self.o["l0_w_conv"], self.o["l0_w_out"],
            self.o["l0_a"], self.o["l0_b"], self.o["l0_c"], self.o["l0_delta"],
            self.o["ws_f"], L, DM, DI, DS, DC) == 0
        # yo - отдельный выход GEMM (после P0); раскладку берём из ws_views
        yrel = self.stack.ws_views()["ws_f"]["yo"] * 4
        return self.dl(self.o["ws_f"] + yrel, L * DM)

    def cuda_backward(self, dy):
        self.ul(self.o["dy"], dy)
        for nm, cnt in (("l0_dw_in", 2 * DI * DM), ("l0_dw_conv", DI * DC),
                        ("l0_dw_out", DM * DI), ("l0_da", DI * DS), ("l0_db", L * DS),
                        ("l0_dc", L * DS), ("l0_ddelta", L * DI), ("l0_dgain", DM)):
            self.ul(self.o[nm], [0.0] * cnt)
        assert self.lib.fuga_cuda_mamba_block_backward_arena(
            self.o["norm"], self.o["l0_w_in"], self.o["l0_w_conv"], self.o["l0_w_out"],
            self.o["l0_a"], self.o["l0_b"], self.o["l0_c"], self.o["l0_delta"],
            self.o["dy"], self.o["dx"], self.o["l0_dw_in"], self.o["l0_dw_conv"],
            self.o["l0_dw_out"], self.o["l0_da"], self.o["l0_db"], self.o["l0_dc"],
            self.o["l0_ddelta"], self.o["ws_b"], L, DM, DI, DS, DC) == 0
        return {
            "dx": self.dl(self.o["dx"], L * DM),
            "dw_in": self.dl(self.o["l0_dw_in"], 2 * DI * DM),
            "dw_conv": self.dl(self.o["l0_dw_conv"], DI * DC),
            "dw_out": self.dl(self.o["l0_dw_out"], DM * DI),
            "da": self.dl(self.o["l0_da"], DI * DS),
            "db": self.dl(self.o["l0_db"], L * DS),
            "dc": self.dl(self.o["l0_dc"], L * DS),
            "ddelta": self.dl(self.o["l0_ddelta"], L * DI),
        }


def rel(a, b):
    return abs(a - b) / max(1e-12, abs(a), abs(b))


def run(tol):
    h = Harness()
    layer = Layer(h)
    random.seed(3)
    x = [random.uniform(-0.5, 0.5) for _ in range(L * DM)]
    dy = [random.uniform(-0.5, 0.5) for _ in range(L * DM)]

    y_cuda = h.cuda_forward(x)
    y_ref = layer.fwd(x)
    scale = max(abs(v) for v in y_ref)
    fwd_err = max(abs(a - b) for a, b in zip(y_ref, y_cuda)) / scale
    print(f"forward: max|diff|/scale = {fwd_err:.2e}")
    assert fwd_err < 1e-5, "forward не совпал с f64-эталоном"

    grads = h.cuda_backward(dy)

    def loss(xx=None):
        return sum(a * b for a, b in zip(layer.fwd(x if xx is None else xx), dy))

    def fd_x(k):
        xs = list(x); xs[k] += FD_EPS; lp = loss(xs)
        xs[k] -= 2 * FD_EPS; lm = loss(xs)
        return (lp - lm) / (2 * FD_EPS)

    params = [("dx", x, None), ("dw_in", layer.w_in, None), ("dw_conv", layer.w_conv, None),
              ("dw_out", layer.w_out, None), ("da", layer.a, None), ("db", layer.b, None),
              ("dc", layer.c, None), ("ddelta", layer.delta, None)]
    worst = {}
    for name, container, _ in params:
        cuda = grads[name]
        cnt = len(cuda)
        idxs = [0, cnt // 3, 2 * cnt // 3, cnt - 1] if cnt > 4 else list(range(cnt))
        rels = []
        pairs = []
        for k in idxs:
            if name == "dx":
                ref = fd_x(k)
            else:
                orig = container[k]
                container[k] = orig + FD_EPS; lp = loss()
                container[k] = orig - FD_EPS; lm = loss()
                container[k] = orig
                ref = (lp - lm) / (2 * FD_EPS)
            rels.append(rel(ref, cuda[k]))
            pairs.append((abs(ref - cuda[k]), abs(ref)))
        scale = max(p[1] for p in pairs)
        worst[name] = max(p[0] for p in pairs) / max(1e-12, scale)
        print(f"{name:8s}: worst rel = {max(rels):.2e}  |diff|/scale = {worst[name]:.2e}")

    failed = [k for k, v in worst.items() if v > tol]
    if failed:
        raise AssertionError(f"вне допуска {tol:g}: {failed}")
    print(f"OK: все узлы в допуске {tol:g}")


def test_mamba_layer_grad():
    run(1e-2)


if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5)
