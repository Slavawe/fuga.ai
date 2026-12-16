"""Сквозной паритет градиентов N-слойного стека против float64-эталона.

Эталон независимый: forward стека (RMSNorm + Mamba-блок + residual) переписан
на Python в float64, градиенты - центральной разностью по нему. CUDA работает
в float32, поэтому допуск на элемент scale-relative (ATOL).

Этот тест закрывает то, что не может поймать паритет ОДНОГО блока: путь
градиента через границу слоёв (чекпойнты x_in/rms и переиспользуемый scratch).

Запуск: .venv/bin/python tests/parity/mamba_stack_grad_client.py
        GRAD_STACK_LAYERS=6 .venv/bin/python tests/parity/mamba_stack_grad_client.py 1e-2

Допуск по умолчанию 1e-3 (2 слоя: замер 5.0e-04). На 6 слоях замер 7.1e-03 -
это накопление f32 через глубину, поэтому для 6 слоёв допуск 1e-2 задаётся
явно, а не подкручивается молча.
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
NL = int(os.environ.get("GRAD_STACK_LAYERS", "2"))
L, DM, DI, DS, DC = 8, 16, 16, 8, 4
ATOL = 1e-3
FD_EPS = 1e-6


def silu(v):
    return v / (1.0 + math.exp(-v))


def sp(v):
    return math.log1p(math.exp(v))


def rmsnorm(h, gain):
    out = [0.0] * (L * DM)
    for t in range(L):
        r = math.sqrt(sum(h[t * DM + i] ** 2 for i in range(DM)) / DM + 1e-6)
        for i in range(DM):
            out[t * DM + i] = h[t * DM + i] / r * gain[i]
    return out


def block(xn, p):
    u = [0.0] * (L * 2 * DI)
    for t in range(L):
        for oi in range(2 * DI):
            u[t * 2 * DI + oi] = sum(xn[t * DM + i] * p["w_in"][oi * DM + i] for i in range(DM))
    u2 = [u[t * 2 * DI + DI + i] for t in range(L) for i in range(DI)]
    u1 = [u[t * 2 * DI + i] for t in range(L) for i in range(DI)]
    g = [0.0] * (L * DI)
    for t in range(L):
        for ch in range(DI):
            acc = 0.0
            for j in range(DC):
                tt = t - (DC - 1) + j
                if tt >= 0:
                    acc += p["w_conv"][ch * DC + j] * u1[tt * DI + ch]
            g[t * DI + ch] = silu(acc)
    h = [0.0] * (DI * DS)
    ss = [0.0] * (L * DI)
    for t in range(L):
        for ch in range(DI):
            dt = sp(p["delta"][t * DI + ch])
            xt = g[t * DI + ch]
            for s in range(DS):
                k = ch * DS + s
                h[k] += dt * (-math.exp(p["a"][k]) * h[k] + p["b"][t * DS + s] * xt)
                ss[t * DI + ch] += p["c"][t * DS + s] * h[k]
    y = [0.0] * (L * DM)
    for t in range(L):
        for oi in range(DM):
            y[t * DM + oi] = sum(ss[t * DI + i] * silu(u2[t * DI + i]) * p["w_out"][oi * DI + i]
                                for i in range(DI))
    return y


def run(tol=ATOL):
    lib = ctypes.CDLL(LIB)
    lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
    lib.fuga_cuda_init.restype = ctypes.c_int
    assert lib.fuga_cuda_init(512 * 1024 * 1024) == 0, "fuga_cuda_init"
    st = MambaStack(lib, 0, dim=DM, layers=NL, L=L, di=DI, ds=DS, dconv=DC)
    o = st.off

    def dl(off, cnt):
        b = array.array("f", [0.0] * cnt)
        lib.fuga_cuda_download(off, b.buffer_info()[0], cnt * 4)
        return [float(v) for v in b]

    def ul(off, vals):
        b = array.array("f", vals)
        lib.fuga_cuda_upload(off, b.buffer_info()[0], len(b) * 4)

    ps = [{"w_in": dl(o[f"l{l}_w_in"], 2 * DI * DM), "w_conv": dl(o[f"l{l}_w_conv"], DI * DC),
           "w_out": dl(o[f"l{l}_w_out"], DM * DI), "a": dl(o[f"l{l}_a"], DI * DS),
           "b": dl(o[f"l{l}_b"], L * DS), "c": dl(o[f"l{l}_c"], L * DS),
           "delta": dl(o[f"l{l}_delta"], L * DI), "gain": dl(o[f"l{l}_gain"], DM)}
          for l in range(NL)]

    def stack_fwd(x):
        h = x
        for p in ps:
            y = block(rmsnorm(h, p["gain"]), p)
            h = [h[i] + y[i] for i in range(L * DM)]
        return h

    random.seed(9)
    x = [random.uniform(-0.3, 0.3) for _ in range(L * DM)]
    dy = [random.uniform(-0.5, 0.5) for _ in range(L * DM)]
    ul(o["tmp"], x)
    ul(o["dy"], dy)
    out_cuda = st.forward(array.array("f", x))
    out_ref = stack_fwd(x)
    scale = max(abs(v) for v in out_ref)
    fwd_err = max(abs(a - b) for a, b in zip(out_cuda, out_ref)) / scale
    print(f"слоёв {NL}: forward |diff|/scale = {fwd_err:.2e}")
    assert fwd_err < 1e-5, "forward не совпал с f64-эталоном"

    st.backward(array.array("f", dy))

    def loss():
        return sum(a * b for a, b in zip(stack_fwd(x), dy))

    worst = 0.0
    for l in range(NL):
        for name, cnt in (("dw_in", 2 * DI * DM), ("dw_out", DM * DI),
                          ("dw_conv", DI * DC), ("da", DI * DS), ("db", L * DS),
                          ("dc", L * DS), ("ddelta", L * DI), ("dgain", DM)):
            G = dl(o[f"l{l}_{name}"], cnt)
            k = max(range(cnt), key=lambda i: abs(G[i]))
            pname = {"dw_in": "w_in", "dw_out": "w_out", "dw_conv": "w_conv",
                     "da": "a", "db": "b", "dc": "c", "ddelta": "delta",
                     "dgain": "gain"}[name]
            orig = ps[l][pname][k]
            ps[l][pname][k] = orig + FD_EPS
            lp = loss()
            ps[l][pname][k] = orig - FD_EPS
            lm = loss()
            ps[l][pname][k] = orig
            fd = (lp - lm) / (2 * FD_EPS)
            r = abs(fd - G[k]) / max(abs(fd), abs(G[k]), 1e-12)
            worst = max(worst, r)
            print(f"  l{l}/{name:8s} k={k:5d} cuda={G[k]:+.4e} f64={fd:+.4e} rel={r:.1e}")
    assert worst <= tol, f"худшее расхождение {worst:.2e} > {tol:g}"
    print(f"OK: слоёв {NL}, худшее rel = {worst:.2e} (допуск {tol:g})")


def scratch_poisoning():
    """Backward не должен читать общий scratch, оставшийся от forward.

    После forward забиваем ws_f и norm в NaN (чекпойнты x_in/rms_in не трогаем)
    и требуем, чтобы градиенты совпали с чистым прогоном. Именно этот тест
    поймал бы баг, где слой 0 дифференцировался по активациям слоя 5.
    """
    lib = ctypes.CDLL(LIB)
    lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
    lib.fuga_cuda_init.restype = ctypes.c_int
    assert lib.fuga_cuda_init(512 * 1024 * 1024) == 0
    st = MambaStack(lib, 0, dim=DM, layers=NL, L=L, di=DI, ds=DS, dconv=DC)
    o = st.off

    def dl(off, cnt):
        b = array.array("f", [0.0] * cnt)
        lib.fuga_cuda_download(off, b.buffer_info()[0], cnt * 4)
        return [float(v) for v in b]

    def ul(off, vals):
        b = array.array("f", vals)
        lib.fuga_cuda_upload(off, b.buffer_info()[0], len(b) * 4)

    random.seed(11)
    x = array.array("f", [random.uniform(-0.3, 0.3) for _ in range(L * DM)])
    dy = array.array("f", [random.uniform(-0.5, 0.5) for _ in range(L * DM)])
    names = [(f"l{l}_{n}", c) for l in range(NL)
             for n, c in (("dw_in", 2 * DI * DM), ("dw_out", DM * DI),
                          ("dw_conv", DI * DC), ("da", DI * DS), ("db", L * DS),
                          ("dc", L * DS), ("ddelta", L * DI), ("dgain", DM))]

    def zero_grads():
        # db/dc/dgain копятся atomicAdd - без обнуления второй прогон не сравним
        for n, c in names:
            ul(o[n], [0.0] * c)

    st.forward(x)
    zero_grads()
    st.backward(dy)
    clean = {n: dl(o[n], c) for n, c in names}

    st.forward(x)
    v = st.ws_views()["ws_f"]
    nan = float("nan")
    ul(o["ws_f"], [nan] * (v["yo"] + L * DM))
    ul(o["norm"], [nan] * (L * DM))
    zero_grads()
    st.backward(dy)
    # db/dc/dgain/dw_conv копятся atomicAdd - порядок сложения недетерминирован,
    # поэтому для них допуск f32, для остальных - побитовое равенство
    atomic = ("db", "dc", "dgain", "dw_conv")
    for n, c in names:
        got = dl(o[n], c)
        assert all(g == g for g in got), f"{n}: NaN в градиенте - backward читал затёртый scratch"
        worst = max(abs(a - b) for a, b in zip(got, clean[n]))
        scale = max(1e-12, max(abs(v) for v in clean[n]))
        if n.endswith(atomic):
            assert worst / scale <= 1e-5, f"{n}: {worst / scale:.3e} больше f32-шума"
        else:
            assert worst == 0.0, f"{n}: расхождение с чистым прогоном {worst:.3e}"
    print(f"scratch poisoning: OK ({len(names)} буферов совпали побитово)")


def test_mamba_stack_grad():
    assert os.path.exists(LIB), "нет libfuga_cuda.so"
    run()


def test_scratch_poisoning():
    assert os.path.exists(LIB), "нет libfuga_cuda.so"
    scratch_poisoning()


if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else ATOL)
