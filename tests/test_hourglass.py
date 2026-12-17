"""CPU-тесты numpy-референса Hourglass (fuga/hourglass.py): формы, причинность, детерминизм."""
import numpy as np
import pytest

from fuga.hourglass import L, P, Hourglass

D_BYTE = 32
D_MID = 16


def _x(seed=0):
    return np.random.default_rng(seed).standard_normal((L, D_BYTE))


def _model(seed=0):
    return Hourglass(dim_byte=D_BYTE, dim_mid=D_MID, trunk_layers=2, seed=seed)


def test_shapes():
    st = _model().forward(_x(), return_stages=True)
    assert st["h_byte"].shape == (L, D_BYTE)
    assert st["h_mid"].shape == (L // P, D_MID)
    assert st["h_up"].shape == (L, D_BYTE)
    assert st["logits"].shape == (L, 256)


@pytest.mark.parametrize("t", [0, 3, 4, 5, 137, 251, 255])
def test_causality(t):
    """Подмена будущих входов не меняет выходы позиций <= t."""
    m = _model()
    x1 = _x(1)
    x2 = x1.copy()
    x2[t + 1:] += 10.0
    s1 = m.forward(x1, return_stages=True)
    s2 = m.forward(x2, return_stages=True)
    assert np.array_equal(s1["logits"][:t + 1], s2["logits"][:t + 1])
    assert np.array_equal(s1["h_up"][:t + 1], s2["h_up"][:t + 1])
    # h_mid[j] зависит только от входов <= 4j
    j_max = t // P + 1
    assert np.array_equal(s1["h_mid"][:j_max], s2["h_mid"][:j_max])
    # будущее действительно влияет - иначе тест причинности ничего не проверяет
    if t + 1 < L:
        assert not np.array_equal(s1["logits"][t + 1:], s2["logits"][t + 1:])


def test_determinism():
    x = _x(2)
    m = _model()
    y1 = m.forward(x)
    assert np.array_equal(y1, m.forward(x))          # повторный вызов
    assert np.array_equal(y1, _model().forward(x))   # тот же seed
    assert not np.array_equal(y1, _model(seed=1).forward(x))


@pytest.mark.parametrize("shape", [(L - 1, D_BYTE), (0, D_BYTE), (L, D_BYTE + 1)])
def test_invalid_input(shape):
    with pytest.raises(ValueError):
        _model().forward(np.zeros(shape))
