"""CUDA-паритет HourglassStack (cpp/cuda/hourglass_block.cu) с numpy-эталоном.

Проверки:
  - forward совпадает с numpy-эталоном с точностью float32;
  - backward: все градиенты параметров и dx против центральных конечных разностей;
  - повторный вызов forward не накапливает мусор (чекпойнты перезаписываются).

fuga_cuda_init глобален на процесс: файл запускается отдельно от других
CUDA-тестов (см. AGENTS.md). Без GPU/собранной библиотеки тесты пропускаются.
"""
import ctypes
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
ARENA_BYTES = 64 * 1024 * 1024

pytestmark = pytest.mark.skipif(not os.path.exists(LIB), reason="libfuga_cuda.so не собрана")


@pytest.fixture(scope="module")
def lib():
    from fuga.workspace import cuda_available
    if not cuda_available():
        pytest.skip("нет CUDA-устройства")
    l = ctypes.CDLL(LIB)
    l.fuga_cuda_available.restype = ctypes.c_int
    return l


D_BYTE = 16
D_MID = 8
LAYERS = 1


def _make(lib, seed=0):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, arena_off=0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=seed)
    return hg


def _numpy_model(hg, p=None):
    """numpy-эталон, параметры которого скопированы из HourglassStack (или p)."""
    from fuga.hourglass import Hourglass
    m = Hourglass(dim_byte=D_BYTE, dim_mid=D_MID, trunk_layers=hg.layers, seed=999)
    if p is None:
        p = hg.params_view()
    db, dm = D_BYTE, D_MID
    c = 0
    m.conv_byte_w = p[c:c + 4 * db].reshape(4, db).astype(np.float64); c += 4 * db
    m.conv_byte_b = p[c:c + db].astype(np.float64); c += db
    m.down_w = p[c:c + db * dm].reshape(db, dm).astype(np.float64); c += db * dm
    m.down_b = p[c:c + dm].astype(np.float64); c += dm
    m.phase = p[c:c + 4 * db].reshape(4, db).astype(np.float64); c += 4 * db
    m.up_w = p[c:c + dm * db].reshape(dm, db).astype(np.float64); c += dm * db
    m.up_b = p[c:c + db].astype(np.float64); c += db
    m.intra_w = p[c:c + 4 * db].reshape(4, db).astype(np.float64); c += 4 * db
    m.intra_b = p[c:c + db].astype(np.float64)
    for li, blk in enumerate(m.trunk):
        lo = int(hg.lib.fuga_cuda_hourglass_layer_off(db, dm, li))
        blk["norm"] = p[lo:lo + dm].astype(np.float64)
        blk["conv_w"] = p[lo + dm:lo + dm + 4 * dm].reshape(4, dm).astype(np.float64)
        blk["conv_b"] = p[lo + 5 * dm:lo + 6 * dm].astype(np.float64)
        blk["gate_w"] = p[lo + 6 * dm:lo + 10 * dm].reshape(4, dm).astype(np.float64)
        blk["gate_b"] = p[lo + 10 * dm:lo + 11 * dm].astype(np.float64)
        blk["a_logit"] = p[lo + 11 * dm:lo + 12 * dm].astype(np.float64)
        blk["out_w"] = p[lo + 12 * dm:lo + 12 * dm + dm * dm].reshape(dm, dm).astype(np.float64)
    return m


def _numpy_out(m, x):
    """Выход [L, Db] numpy-эталона (без головы): intra_conv(up) + h_byte."""
    from fuga.hourglass import _causal_depthwise_conv, P
    L = x.shape[0]
    h_byte = _causal_depthwise_conv(x, m.conv_byte_w, m.conv_byte_b)
    h_mid = h_byte[::P] @ m.down_w + m.down_b
    h_trunk = h_mid
    for p in m.trunk:
        h_trunk = m._trunk_block(h_trunk, p)
    up = np.repeat(h_trunk, P, axis=0) @ m.up_w + m.up_b
    up = up + m.phase[np.arange(L) % P]
    return _causal_depthwise_conv(up, m.intra_w, m.intra_b) + h_byte


def test_forward_matches_reference(lib):
    hg = _make(lib)
    x = np.random.default_rng(0).standard_normal((256, D_BYTE)).astype(np.float32)
    got = np.frombuffer(hg.forward(x), dtype=np.float32).reshape(256, D_BYTE)
    ref = _numpy_out(_numpy_model(hg), x.astype(np.float64))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("which", ["conv_b_w", "down_w", "phase", "up_w", "intra_w",
                                  "l0_norm", "l0_conv_w", "l0_gate_w", "l0_a_logit",
                                  "l0_out_w", "conv_b_b", "down_b", "up_b", "intra_b",
                                  "l0_conv_b", "l0_gate_b"])
def test_gradients_match_finite_differences(lib, which):
    hg = _make(lib)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x)
    hg.backward(dy)
    grads = hg.grads_view()

    # индекс параметра в p по имени
    db, dm = D_BYTE, D_MID
    idx = {"conv_b_w": np.arange(4 * db),
           "down_w": 4 * db + db + np.arange(db * dm),
           "phase": 4 * db + db + db * dm + dm + np.arange(4 * db),
           "up_w": 4 * db + db + db * dm + dm + 4 * db + np.arange(dm * db),
           "intra_w": 4 * db + db + db * dm + dm + 4 * db + dm * db + db + np.arange(4 * db),
           "conv_b_b": 4 * db + np.arange(db),
           "down_b": 4 * db + db + db * dm + np.arange(dm),
           "up_b": 4 * db + db + db * dm + dm + 4 * db + dm * db + np.arange(db),
           "intra_b": 4 * db + db + db * dm + dm + 4 * db + dm * db + db + 4 * db
                      + np.arange(db)}
    if which.startswith("l0_"):
        lo = int(lib.fuga_cuda_hourglass_layer_off(db, dm, 0))
        part = which[3:]
        sub = {"norm": (0, dm), "conv_w": (dm, 4 * dm), "conv_b": (5 * dm, dm),
               "gate_w": (6 * dm, 4 * dm), "gate_b": (10 * dm, dm),
               "a_logit": (11 * dm, dm), "out_w": (12 * dm, dm * dm)}[part]
        idx[which] = lo + sub[0] + np.arange(sub[1])

    sel = idx[which]
    p = hg.params_view()
    eps = 1e-2  # float32: при 1e-6 разность теряется в округлении (градиенты ~1e1)

    def loss(pv):
        hg.upload_at(hg.off["p"], pv)
        out = np.frombuffer(hg.forward(x), dtype=np.float32)
        return float(np.dot(out, dy.ravel()))

    num = np.zeros(len(sel))
    for i, pi in enumerate(sel):
        pp = p.copy(); pp[pi] += eps
        pm = p.copy(); pm[pi] -= eps
        num[i] = (loss(pp) - loss(pm)) / (2 * eps)
    hg.upload_at(hg.off["p"], p)  # восстановить параметры
    ana = grads[sel]
    np.testing.assert_allclose(ana, num, rtol=2e-2, atol=2e-3,
                               err_msg=f"градиент {which}")


def test_dx_matches_finite_differences(lib):
    hg = _make(lib)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x)
    dx = np.frombuffer(hg.backward(dy), dtype=np.float32)
    eps = 1e-2
    sel = rng.choice(256 * D_BYTE, 8, replace=False)
    num = np.zeros(len(sel))
    for i, j in enumerate(sel):
        xp = x.ravel().copy(); xp[j] += eps
        lp = float(np.dot(np.frombuffer(hg.forward(xp.reshape(256, D_BYTE)),
                                       dtype=np.float32), dy.ravel()))
        xm = x.ravel().copy(); xm[j] -= eps
        lm = float(np.dot(np.frombuffer(hg.forward(xm.reshape(256, D_BYTE)),
                                       dtype=np.float32), dy.ravel()))
        num[i] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(dx[sel], num, rtol=2e-2, atol=2e-3)


def test_adamw_updates_params(lib):
    hg = _make(lib)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x)
    hg.backward(dy)
    p0 = hg.params_view().copy()
    hg.adamw(step=1, lr=1e-2)
    p1 = hg.params_view()
    assert not np.array_equal(p0, p1)
    assert np.all(np.isfinite(p1))


# --- SpaceByte-разбиение в CUDA --------------------------------------------

def _tokens(seed=0):
    rng = np.random.default_rng(seed)
    # правдоподобный код: частые разделители, чтобы маска была нетривиальной
    alphabet = np.frombuffer(b'def return(){}:;\n    abcxyz', dtype=np.uint8)
    return rng.choice(alphabet, 256).astype(np.uint8)


def _numpy_out_spacebyte(m, x, tokens):
    """Выход numpy-эталона при chunking='spacebyte' (без головы)."""
    from fuga.hourglass import P, _causal_depthwise_conv, _segment_mean, _segment_repeat
    from fuga.hourglass import chunk_starts
    L = x.shape[0]
    h_byte = _causal_depthwise_conv(x, m.conv_byte_w, m.conv_byte_b)
    starts = chunk_starts(tokens.astype(np.int64), L // P)
    h_mid = _segment_mean(h_byte, starts) @ m.down_w + m.down_b
    h_trunk = h_mid
    for p in m.trunk:
        h_trunk = m._trunk_block(h_trunk, p)
    h_shift = np.concatenate([np.zeros_like(h_trunk[:1]), h_trunk[:-1]])
    up = _segment_repeat(h_shift, starts, L) @ m.up_w + m.up_b
    up = up + m.phase[np.arange(L) % P]
    return _causal_depthwise_conv(up, m.intra_w, m.intra_b) + h_byte


def test_spacebyte_forward_matches_reference(lib):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte")
    tok = _tokens(0)
    x = np.random.default_rng(0).standard_normal((256, D_BYTE)).astype(np.float32)
    got = np.frombuffer(hg.forward(x, tokens=tok), dtype=np.float32).reshape(256, D_BYTE)
    ref = _numpy_out_spacebyte(_numpy_model(hg), x.astype(np.float64), tok)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("which", ["conv_b_w", "down_w", "up_w", "l0_out_w"])
def test_spacebyte_gradients_match_finite_differences(lib, which):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte")
    rng = np.random.default_rng(1)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    tok = _tokens(1)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    hg.backward(dy)
    grads = hg.grads_view()
    db, dm = D_BYTE, D_MID
    idx = {"conv_b_w": np.arange(4 * db),
           "down_w": 4 * db + db + np.arange(db * dm),
           "up_w": 4 * db + db + db * dm + dm + 4 * db + np.arange(dm * db)}
    if which.startswith("l0_"):
        lo = int(lib.fuga_cuda_hourglass_layer_off(db, dm, 0))
        idx[which] = lo + 12 * dm + np.arange(dm * dm)  # out_w
    sel = idx[which]
    p = hg.params_view()
    # FD - в float64 на numpy-эталоне с теми же параметрами: у float32-форварда
    # CUDA шум кривизны при eps=1e-2 сопоставим с самим градиентом
    eps = 1e-5
    m = _numpy_model(hg)
    x64 = x.astype(np.float64)
    dy64 = dy.astype(np.float64)

    def loss(pv):
        m_ref = _numpy_model(hg, pv)
        return float(np.dot(_numpy_out_spacebyte(m_ref, x64, tok).ravel(), dy64.ravel()))

    num = np.zeros(len(sel))
    for i, pi in enumerate(sel):
        pp = p.copy(); pp[pi] += eps
        pm = p.copy(); pm[pi] -= eps
        num[i] = (loss(pp) - loss(pm)) / (2 * eps)
    np.testing.assert_allclose(grads[sel], num, rtol=2e-2, atol=2e-3,
                               err_msg=f"градиент {which}")


def test_spacebyte_backward_dx(lib):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte")
    rng = np.random.default_rng(2)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    tok = _tokens(2)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    dx = np.frombuffer(hg.backward(dy), dtype=np.float32)
    eps = 1e-2
    sel = rng.choice(256 * D_BYTE, 8, replace=False)
    num = np.zeros(len(sel))
    for i, j in enumerate(sel):
        xp = x.ravel().copy(); xp[j] += eps
        lp = float(np.dot(np.frombuffer(hg.forward(xp.reshape(256, D_BYTE), tokens=tok),
                                       dtype=np.float32), dy.ravel()))
        xm = x.ravel().copy(); xm[j] -= eps
        lm = float(np.dot(np.frombuffer(hg.forward(xm.reshape(256, D_BYTE), tokens=tok),
                                       dtype=np.float32), dy.ravel()))
        num[i] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(dx[sel], num, rtol=2e-2, atol=2e-3)


def test_gradients_two_layers(lib):
    """2 слоя: градиент слоя 0 должен учитывать проход через слой 1."""
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=2, seed=0, chunking="spacebyte")
    rng = np.random.default_rng(3)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    tok = _tokens(3)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    hg.backward(dy)
    grads = hg.grads_view()
    lo = int(lib.fuga_cuda_hourglass_layer_off(D_BYTE, D_MID, 0))
    sel = lo + 12 * D_MID + np.arange(D_MID * D_MID)  # out_w слоя 0
    # параметры CUDA-стека как float64-массив: numpy-эталон через FD обязан
    # стартовать с тех же весов, что и аналитический градиент CUDA
    p = hg.params_view().astype(np.float64)
    eps = 1e-5
    x64 = x.astype(np.float64)
    dy64 = dy.astype(np.float64)

    def loss(pv):
        m_ref = _numpy_model(hg, pv.astype(np.float32))
        return float(np.dot(_numpy_out_spacebyte(m_ref, x64, tok).ravel(), dy64.ravel()))

    num = np.zeros(len(sel))
    for i, pi in enumerate(sel):
        pp = p.copy(); pp[pi] += eps
        pm = p.copy(); pm[pi] -= eps
        num[i] = (loss(pp) - loss(pm)) / (2 * eps)
    np.testing.assert_allclose(grads[sel], num, rtol=2e-2, atol=2e-3,
                               err_msg="градиент out_w слоя 0 (через слой 1)")


def test_ctypes_abi_argtypes_match_c(lib):
    """Регрессия: argtypes обязан покрывать все параметры C-функций.

    Короткий список конвертировал хвостовой аргумент (layers/out_off) как
    default c_int в 64-битный слот с мусором в старших битах - отсюда
    недетерминированные rc=-1/rc=-3 в длинных и параллельных прогонах.
    """
    _make(lib)
    assert len(lib.fuga_cuda_hourglass_forward_arena.argtypes) == 9
    assert len(lib.fuga_cuda_hourglass_backward_arena.argtypes) == 11
    assert len(lib.fuga_cuda_hourglass_forward_spacebyte_arena.argtypes) == 10
    assert len(lib.fuga_cuda_hourglass_backward_spacebyte_arena.argtypes) == 12
    assert len(lib.fuga_cuda_hourglass_p_floats.argtypes) == 3
    assert len(lib.fuga_cuda_hourglass_ws_floats.argtypes) == 4
    assert len(lib.fuga_cuda_hourglass_layer_off.argtypes) == 3
    assert len(lib.fuga_cuda_hourglass_js_off.argtypes) == 3


def _numpy_out_spacebyte_js(m, x, tokens):
    """SpaceByte-выход эталона с J-Space Hub в узком месте (после ствола)."""
    from fuga.hourglass import P, _causal_depthwise_conv, _segment_mean, _segment_repeat
    from fuga.hourglass import chunk_starts
    L = x.shape[0]
    h_byte = _causal_depthwise_conv(x, m.conv_byte_w, m.conv_byte_b)
    starts = chunk_starts(tokens.astype(np.int64), L // P)
    h_mid = _segment_mean(h_byte, starts) @ m.down_w + m.down_b
    h_trunk = h_mid
    for p in m.trunk:
        h_trunk = m._trunk_block(h_trunk, p)
    h_trunk = m.jspace.forward(h_trunk)
    h_shift = np.concatenate([np.zeros_like(h_trunk[:1]), h_trunk[:-1]])
    up = _segment_repeat(h_shift, starts, L) @ m.up_w + m.up_b
    up = up + m.phase[np.arange(L) % P]
    return _causal_depthwise_conv(up, m.intra_w, m.intra_b) + h_byte


def _js_model(hg, p=None):
    """numpy-эталон с J-Space, параметры хаба - из p CUDA-стека (или пробной)."""
    from fuga.hourglass import JSpaceHub
    m = _numpy_model(hg, p)
    m.jspace = JSpaceHub(D_MID, slots=24, topk=8, seed=0)
    if p is None:
        p = hg.params_view()
    lo = int(hg.lib.fuga_cuda_hourglass_js_off(D_BYTE, D_MID, hg.layers))
    dm = D_MID
    c = lo
    m.jspace.U = p[c:c + dm * 24].reshape(dm, 24).astype(np.float64); c += dm * 24
    m.jspace.b = p[c:c + 24].astype(np.float64); c += 24
    m.jspace.W_g = p[c:c + dm * dm].reshape(dm, dm).astype(np.float64); c += dm * dm
    m.jspace.b_g = p[c:c + dm].astype(np.float64); c += dm
    m.jspace.W_b = p[c:c + dm * dm].reshape(dm, dm).astype(np.float64); c += dm * dm
    m.jspace.b_b = p[c:c + dm].astype(np.float64); c += dm
    m.jspace.W_pred = p[c:c + dm * dm].reshape(dm, dm).astype(np.float64)
    return m


def test_jspace_forward_matches_reference(lib):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte", jspace=True)
    tok = _tokens(4)
    x = np.random.default_rng(4).standard_normal((256, D_BYTE)).astype(np.float32)
    got = np.frombuffer(hg.forward(x, tokens=tok), dtype=np.float32).reshape(256, D_BYTE)
    ref = _numpy_out_spacebyte_js(_js_model(hg), x.astype(np.float64), tok)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("which", ["js_U", "js_b", "js_W_g", "js_b_g", "js_W_b",
                                  "js_b_b", "down_w"])
def test_jspace_gradients_match_finite_differences(lib, which):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte", jspace=True)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    tok = _tokens(5)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    hg.backward(dy)
    grads = hg.grads_view()
    dm = D_MID
    lo = int(lib.fuga_cuda_hourglass_js_off(D_BYTE, dm, hg.layers))
    sub = {"U": (0, dm * 24), "b": (dm * 24, 24), "W_g": (dm * 24 + 24, dm * dm),
           "b_g": (dm * 24 + 24 + dm * dm, dm),
           "W_b": (dm * 24 + 24 + dm * dm + dm, dm * dm),
           "b_b": (dm * 24 + 24 + dm * dm + dm + dm * dm, dm)}
    if which.startswith("js_"):
        off, cnt = sub[which[3:]]
        sel = lo + off + np.arange(cnt)
    else:
        sel = 4 * D_BYTE + D_BYTE + np.arange(D_BYTE * dm)  # down_w
    p = hg.params_view()
    eps = 1e-5
    x64, dy64 = x.astype(np.float64), dy.astype(np.float64)

    def loss(pv):
        return float(np.dot(_numpy_out_spacebyte_js(_js_model(hg, pv), x64, tok).ravel(),
                            dy64.ravel()))

    num = np.zeros(len(sel))
    for i, pi in enumerate(sel):
        pp = p.copy(); pp[pi] += eps
        pm = p.copy(); pm[pi] -= eps
        num[i] = (loss(pp) - loss(pm)) / (2 * eps)
    np.testing.assert_allclose(grads[sel], num, rtol=2e-2, atol=2e-3,
                               err_msg=f"градиент {which}")


def test_jspace_jepa_loss_matches_reference(lib):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte", jspace=True)
    hg.lambda_cos = 0.3
    tok = _tokens(7)
    x = np.random.default_rng(7).standard_normal((256, D_BYTE)).astype(np.float32)
    dy = np.random.default_rng(8).standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    hg.backward(dy)
    m = _js_model(hg)
    m.jspace.lambda_cos = hg.lambda_cos
    _numpy_out_spacebyte_js(m, x.astype(np.float64), tok)
    ref = m.jspace.jepa_loss()
    assert np.isfinite(hg.last_jepa_loss)
    np.testing.assert_allclose(hg.last_jepa_loss, ref, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("which", ["js_W_pred", "js_W_b", "js_U"])
def test_jspace_jepa_gradients_match_finite_differences(lib, which):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte", jspace=True)
    lam = 0.5
    hg.lambda_cos = lam
    rng = np.random.default_rng(9)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    tok = _tokens(9)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    hg.backward(dy)
    grads = hg.grads_view()
    dm = D_MID
    lo = int(lib.fuga_cuda_hourglass_js_off(D_BYTE, dm, hg.layers))
    sub = {"U": (0, dm * 24),
           "W_b": (dm * 24 + 24 + dm * dm + dm, dm * dm),
           "W_pred": (dm * 24 + 24 + 2 * dm * dm + 2 * dm, dm * dm)}
    off, cnt = sub[which[3:]]
    sel = lo + off + np.arange(cnt)
    p = hg.params_view().astype(np.float64)
    eps = 1e-5
    x64, dy64 = x.astype(np.float64), dy.astype(np.float64)

    # цель JEPA - stop-grad: в параметрическом FD j_{m+1} зависит от p, но
    # аналитический backward её не дифференцирует, поэтому фиксируем её здесь
    m_base = _js_model(hg)
    _numpy_out_spacebyte_js(m_base, x64, tok)
    tgt = m_base.jspace.j[1:].copy()

    def loss(pv):
        m_ref = _js_model(hg, pv)
        out = _numpy_out_spacebyte_js(m_ref, x64, tok)
        pred = m_ref.jspace.j[:-1] @ m_ref.jspace.W_pred.T
        num = np.sum(pred * tgt, axis=-1)
        den = (np.linalg.norm(pred, axis=-1) * np.linalg.norm(tgt, axis=-1) + 1e-12)
        jloss = lam * float(np.mean(1.0 - num / den))
        return float(np.dot(out.ravel(), dy64.ravel())) + jloss

    num = np.zeros(len(sel))
    for i, pi in enumerate(sel):
        pp = p.copy(); pp[pi] += eps
        pm = p.copy(); pm[pi] -= eps
        num[i] = (loss(pp) - loss(pm)) / (2 * eps)
    np.testing.assert_allclose(grads[sel], num, rtol=2e-2, atol=2e-3,
                               err_msg=f"JEPA-градиент {which}")


def test_jspace_coh_loss_matches_reference(lib):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte", jspace=True)
    hg.coh_lambda = 0.7
    tok = _tokens(10)
    x = np.random.default_rng(10).standard_normal((256, D_BYTE)).astype(np.float32)
    dy = np.random.default_rng(11).standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    hg.backward(dy)
    m = _js_model(hg)
    m.jspace.lambda_coh = hg.coh_lambda
    _numpy_out_spacebyte_js(m, x.astype(np.float64), tok)
    ref = m.jspace.coherence_penalty()
    assert np.isfinite(hg.last_coh_loss)
    np.testing.assert_allclose(hg.last_coh_loss, ref, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("which", ["js_U", "js_b"])
def test_jspace_coh_gradients_match_finite_differences(lib, which):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte", jspace=True)
    lam = 0.7
    hg.coh_lambda = lam
    rng = np.random.default_rng(12)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    tok = _tokens(12)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    hg.backward(dy)
    grads = hg.grads_view()
    dm = D_MID
    lo = int(lib.fuga_cuda_hourglass_js_off(D_BYTE, dm, hg.layers))
    sub = {"U": (0, dm * 24), "b": (dm * 24, 24)}
    off, cnt = sub[which[3:]]
    sel = lo + off + np.arange(cnt)
    p = hg.params_view().astype(np.float64)
    eps = 1e-5
    x64, dy64 = x.astype(np.float64), dy.astype(np.float64)

    def loss(pv):
        m_ref = _js_model(hg, pv)
        m_ref.jspace.lambda_coh = lam
        out = _numpy_out_spacebyte_js(m_ref, x64, tok)
        return float(np.dot(out.ravel(), dy64.ravel())) + m_ref.jspace.coherence_penalty()

    num = np.zeros(len(sel))
    for i, pi in enumerate(sel):
        pp = p.copy(); pp[pi] += eps
        pm = p.copy(); pm[pi] -= eps
        num[i] = (loss(pp) - loss(pm)) / (2 * eps)
    np.testing.assert_allclose(grads[sel], num, rtol=2e-2, atol=2e-3,
                               err_msg=f"coh-градиент {which}")


def test_jspace_backward_dx(lib):
    from fuga.hourglass_stack import HourglassStack
    hg = HourglassStack(lib, 0, L=256, dim_byte=D_BYTE, dim_mid=D_MID,
                        layers=LAYERS, seed=0, chunking="spacebyte", jspace=True)
    rng = np.random.default_rng(6)
    x = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    tok = _tokens(6)
    dy = rng.standard_normal((256, D_BYTE)).astype(np.float32)
    hg.forward(x, tokens=tok)
    dx = np.frombuffer(hg.backward(dy), dtype=np.float32)
    eps = 1e-2
    sel = rng.choice(256 * D_BYTE, 8, replace=False)
    num = np.zeros(len(sel))
    for i, j in enumerate(sel):
        xp = x.ravel().copy(); xp[j] += eps
        lp = float(np.dot(np.frombuffer(hg.forward(xp.reshape(256, D_BYTE), tokens=tok),
                                       dtype=np.float32), dy.ravel()))
        xm = x.ravel().copy(); xm[j] -= eps
        lm = float(np.dot(np.frombuffer(hg.forward(xm.reshape(256, D_BYTE), tokens=tok),
                                       dtype=np.float32), dy.ravel()))
        num[i] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(dx[sel], num, rtol=2e-2, atol=2e-3)
