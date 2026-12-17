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
