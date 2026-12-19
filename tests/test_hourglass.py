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


# --- J-Space Broadcast Hub (неотрицательный конус, Top-K, FiLM) -------------

def _jmodel(seed=0, topk=8):
    from fuga.hourglass import JSpaceHub
    return JSpaceHub(D_MID, slots=24, topk=topk, seed=seed)


def test_jspace_nonnegative_topk():
    hub = _jmodel()
    h = np.random.default_rng(0).standard_normal((64, D_MID))
    out = hub.forward(h)
    assert out.shape == (64, D_MID)
    assert hub.alpha.shape == (64, 24)
    assert np.all(hub.alpha >= 0)  # неотрицательный конус
    assert np.all((hub.alpha != 0).sum(-1) <= 8)  # не больше Top-K ненулевых


def test_jspace_full_slots_no_mask():
    from fuga.hourglass import JSpaceHub
    hub = JSpaceHub(D_MID, slots=4, topk=4, seed=0)
    h = np.random.default_rng(0).standard_normal((8, D_MID))
    hub.forward(h)
    # topk == slots: маска не отсекает - alpha совпадает с голым ReLU
    raw = np.maximum(h @ hub.U + hub.b, 0.0)
    assert np.allclose(hub.alpha, raw)


def test_jspace_penalties():
    hub = _jmodel()
    h = np.random.default_rng(1).standard_normal((64, D_MID))
    hub.forward(h)
    assert hub.coherence_penalty() >= 0
    assert hub.jepa_loss() > 0
    # вырожденный случай: одинаковые j -> cos = 1 -> jepa_loss = 0
    hub.j[:] = hub.j[0]
    assert hub.jepa_loss() < 1e-9


@pytest.mark.parametrize("t", [3, 137, 255])
def test_jspace_causality(t):
    """Хаб поэлементный по позициям: причинность стека сохраняется."""
    m = Hourglass(chunking="spacebyte", jspace=True)
    tok = _tokens(7)
    x1 = _x(1)
    x2 = x1.copy()
    x2[t + 1:] += 10.0
    s1 = m.forward(x1, tokens=tok, return_stages=True)
    s2 = m.forward(x2, tokens=tok, return_stages=True)
    assert np.array_equal(s1["logits"][:t + 1], s2["logits"][:t + 1])


@pytest.mark.parametrize("which", ["U", "b", "W_g", "b_g", "W_b", "b_b"])
def test_jspace_gradients_fd_two_layers(which):
    """2-слойный стек: аналитический backward хаба против центральных FD.

    Хаб стоит после 2 слоёв ствола, поэтому FD по его параметрам чист
    (ствол не пересчитывается от них) и сверяется с backward хаба точно.
    """
    m = Hourglass(chunking="spacebyte", jspace=True)
    tok = _tokens(5)
    dy = np.random.default_rng(2).standard_normal((L // P, D_MID))
    h_trunk = m.forward(_x(3), tokens=tok, return_stages=True)["h_mid"]
    hub = m.jspace
    hub.forward(h_trunk)
    d_h, grads = hub.backward(dy)

    def loss(pv):
        hub.U, hub.b, hub.W_g, hub.b_g, hub.W_b, hub.b_b = pv
        return float(np.dot(hub.forward(h_trunk).ravel(), dy.ravel()))

    p0 = (hub.U.copy(), hub.b.copy(), hub.W_g.copy(), hub.b_g.copy(),
          hub.W_b.copy(), hub.b_b.copy())
    names = ("U", "b", "W_g", "b_g", "W_b", "b_b")
    pi = names.index(which)
    eps = 1e-6
    num = np.zeros(p0[pi].size)
    for i in range(p0[pi].size):
        pv = [a.copy() for a in p0]
        pv[pi].ravel()[i] += eps
        lp = loss(pv)
        pv = [a.copy() for a in p0]
        pv[pi].ravel()[i] -= eps
        num[i] = (lp - loss(pv)) / (2 * eps)
    hub.U, hub.b, hub.W_g, hub.b_g, hub.W_b, hub.b_b = p0
    np.testing.assert_allclose(grads[which].ravel(), num, rtol=1e-5, atol=1e-8,
                               err_msg=f"градиент хаба {which}")


def test_jspace_dh_fd():
    """d_h хаба против FD по входу (при фиксированных параметрах)."""
    hub = _jmodel(seed=3)
    h = np.random.default_rng(4).standard_normal((64, D_MID))
    dy = np.random.default_rng(5).standard_normal((64, D_MID))
    hub.forward(h)
    d_h, _ = hub.backward(dy)
    eps = 1e-6
    num = np.zeros_like(h)
    for idx in np.ndindex(*h.shape):
        hp = h.copy(); hp[idx] += eps
        hm = h.copy(); hm[idx] -= eps
        num[idx] = (np.dot(hub.forward(hp).ravel(), dy.ravel())
                    - np.dot(hub.forward(hm).ravel(), dy.ravel())) / (2 * eps)
    np.testing.assert_allclose(d_h, num, rtol=1e-5, atol=1e-8)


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
