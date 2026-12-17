"""Тесты UTF-8/ASCII-валидации сэмплирования (fuga/generate.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fuga.generate import (_is_valid_prefix, allowed_bytes,  # noqa: E402
                           trim_partial_utf8)


def test_valid_prefix():
    for data in (b"", b"abc", "привет".encode()[:-1], "привет".encode()):
        assert _is_valid_prefix(data), data


def test_invalid_prefix():
    for data in (b"\x80", b"\xff", b"abc\xe0\x80", b"abc\xd0a"):
        assert not _is_valid_prefix(data), data


def test_incomplete_prefix_is_valid():
    # завершение существует: \xe0\xa0\x80 - валидный символ
    assert _is_valid_prefix(b"abc\xe0")


def test_allowed_blocks_continuation_after_ascii():
    ok = allowed_bytes(b"abc")
    assert 0xB0 not in ok
    assert ord("x") in ok


def test_allowed_ascii_only_never_widens():
    # регрессия: ascii_only не должен разрешать не-ASCII продолжающие байты
    prefix = "п".encode()[:1]  # \xd0 - ждёт продолжение
    assert all(b < 0x80 for b in allowed_bytes(prefix, ascii_only=True))


def test_allowed_list_never_empty():
    for prefix in (b"", b"abc", b"\xe0", b"\xf0\x9f"):
        assert allowed_bytes(prefix), prefix


def test_trim_partial():
    assert trim_partial_utf8(b"abc") == b"abc"
    assert trim_partial_utf8("abп".encode()[:-1]) == b"ab"
    assert trim_partial_utf8("abп".encode()) == "abп".encode()


def test_repetition_penalty_shifts_choice():
    from fuga.generate import _apply_repetition_penalty
    logits = [0.0] * 256
    logits[32] = 5.0   # пробел - самый вероятный
    logits[97] = 4.0   # 'a'
    # без штрафа лидер - пробел; после штрафа 2.0 за пробел - 'a'
    plain = _apply_repetition_penalty(logits, {32}, 1.0)
    assert plain[32] == 5.0
    pen = _apply_repetition_penalty(logits, {32}, 2.0)
    assert pen[32] == 2.5 and pen[97] == 4.0
    # отрицательный логит умножается (становится более отрицательным)
    neg = [0.0] * 256
    neg[32] = -2.0
    assert _apply_repetition_penalty(neg, {32}, 2.0)[32] == -4.0


def test_repetition_penalty_one_is_identity():
    from fuga.generate import _apply_repetition_penalty
    logits = [float(i) - 128.0 for i in range(256)]
    assert _apply_repetition_penalty(logits, {1, 2, 3}, 1.0) == logits


class _FakeStack:
    """Минимальная подделка UnifiedStack для forward-only generate()."""
    L = 8
    hnet = None

    def __init__(self, context_mode="hourglass"):
        import numpy as np
        self.np = np
        self.context_mode = context_mode
        self._window = None
        self.ws = self
        self.windows = []

    def _encode_prefixes(self, window):
        if self.context_mode == "hourglass":
            # регрессия: generate() обязан выставить _window ровно под это окно
            # (и обновлять его на каждом шаге, а не оставить от прошлого)
            assert self._window is not None, "_window не выставлен"
            assert bytes(self._window) == bytes(window), "устаревшая маска окна"
        self.windows.append(bytes(window))
        return [0] * self.L, None, None

    def _project_sequence(self, bits):
        return bits

    def _loop_forward(self, m_in):
        return self.np.zeros((self.L, 1), dtype=self.np.float32)

    def _norm_forward(self, x):
        return x

    def byte_head_logits(self, arr):
        return [0.0] * 256


def test_generate_sets_window_per_step_hourglass():
    from fuga.generate import generate
    fake = _FakeStack("hourglass")
    ctx, out = generate(fake, b"abc", max_bytes=4)
    assert out == b"\x00\x00\x00\x00"
    # окно выровнено вправо и сдвигается: каждый шаг - новое окно
    assert fake.windows[0] == b"\x00\x00\x00\x00\x00abc"
    assert fake.windows[1] == b"\x00\x00\x00\x00abc\x00"
    assert len(set(fake.windows)) == 4


def test_generate_mamba_does_not_require_window():
    from fuga.generate import generate
    fake = _FakeStack("mamba")
    _, out = generate(fake, b"abc", max_bytes=2)
    assert out == b"\x00\x00"
    assert fake._window is None
