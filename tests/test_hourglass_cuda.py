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
    assert len(lib.fuga_cuda_hourglass_forward_arena.argtypes) == 8
    assert len(lib.fuga_cuda_hourglass_backward_arena.argtypes) == 10
    assert len(lib.fuga_cuda_hourglass_forward_spacebyte_arena.argtypes) == 9
    assert len(lib.fuga_cuda_hourglass_backward_spacebyte_arena.argtypes) == 11
    assert len(lib.fuga_cuda_hourglass_p_floats.argtypes) == 3
    assert len(lib.fuga_cuda_hourglass_ws_floats.argtypes) == 4
    assert len(lib.fuga_cuda_hourglass_layer_off.argtypes) == 3
