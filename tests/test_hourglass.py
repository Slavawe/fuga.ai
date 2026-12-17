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


# --- SpaceByte-разбиение (детерминированные границы по разделителям) --------

def _tokens(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, L, dtype=np.uint8)


def test_chunk_starts_static_count():
    from fuga.hourglass import chunk_starts
    for seed in range(20):
        s = chunk_starts(_tokens(seed), L // P)
        assert len(s) == L // P
        assert s[0] == 0
        assert np.all(np.diff(s) > 0)


def test_chunk_starts_overflow_merges_tail():
    from fuga.hourglass import chunk_starts
    tok = np.full(L, ord('\n'), dtype=np.uint8)  # 256 границ при 64 чанках
    s = chunk_starts(tok, L // P)
    assert len(s) == L // P
    assert s[-1] == L // P - 1  # хвост слит в последний чанк
    assert np.all(np.diff(s) == 1)


def test_spacebyte_chunks_end_on_boundaries():
    from fuga.hourglass import chunk_starts
    # границ больше 64: все чанки (кроме последнего) кончаются на разделителе
    tok = np.frombuffer(b'\n(x):y;' * 40, dtype=np.uint8)[:L].copy()
    starts = chunk_starts(tok, L // P)
    ends = np.concatenate([starts[1:], [L]])
    bounded = {ord(c) for c in '\n(){}:;'}
    for e in ends[:-1]:
        assert tok[e - 1] in bounded


def test_spacebyte_fills_short_windows():
    from fuga.hourglass import chunk_starts
    # границ меньше 64: длинные сегменты делятся, чанков всё равно ровно 64
    tok = np.full(L, ord('a'), dtype=np.uint8)
    tok[100] = ord('\n')
    starts = chunk_starts(tok, L // P)
    assert len(starts) == L // P
    assert np.all(np.diff(starts) > 0)


def test_spacebyte_matches_fixed_shapes():
    m = Hourglass(chunking="spacebyte")
    tok = _tokens(3)
    out = m.forward(_x(0), tokens=tok, return_stages=True)
    assert out["logits"].shape == (L, 256)
    assert out["h_mid"].shape == (L // P, D_MID)


def test_spacebyte_requires_tokens():
    with pytest.raises(ValueError):
        Hourglass(chunking="spacebyte").forward(_x(0))


def test_spacebyte_determinism():
    tok = _tokens(4)
    m = Hourglass(chunking="spacebyte")
    assert np.array_equal(m.forward(_x(1), tokens=tok),
                          Hourglass(chunking="spacebyte").forward(_x(1), tokens=tok))


@pytest.mark.parametrize("t", [0, 3, 4, 137, 255])
def test_spacebyte_causality(t):
    """Подмена будущих входов не меняет выходы <= t при SpaceByte-чанках."""
    tok = _tokens(6)
    m = Hourglass(chunking="spacebyte")
    x1 = _x(1)
    x2 = x1.copy()
    x2[t + 1:] += 10.0
    s1 = m.forward(x1, tokens=tok, return_stages=True)
    s2 = m.forward(x2, tokens=tok, return_stages=True)
    assert np.array_equal(s1["logits"][:t + 1], s2["logits"][:t + 1])
    if t + 1 < L:
        assert not np.array_equal(s1["logits"][t + 1:], s2["logits"][t + 1:])
