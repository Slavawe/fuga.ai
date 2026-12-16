"""Секция `stack` в FUGA2CKP: регион MambaStack восстанавливается после затирания.

Проверяет механизм Фазы 1: без секции resume молча оставил бы старый backbone,
потому что `io` воркспейса не содержит веса стека (стек лежит после раскладки).
"""
import array
import ctypes
import hashlib
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fuga.mamba_stack import MambaStack  # noqa: E402
from fuga.workspace import FugaWorkspace  # noqa: E402
import train_hybrid as th  # noqa: E402

LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")


@pytest.mark.skipif(not os.path.exists(LIB), reason="нет libfuga_cuda.so")
def test_stack_section_roundtrip(tmp_path):
    ws = FugaWorkspace(backend="cuda", context_mode="mamba")
    lib = ws._cuda["lib"]
    stack_off = (ws._cuda_layout_bytes + 255) // 256 * 256
    st = MambaStack(lib, stack_off, dim=768, layers=1, L=8)
    stack_len = st.end

    def upload(buf, n=None):
        n = n or len(buf) * buf.itemsize
        assert lib.fuga_cuda_upload(stack_off, ctypes.c_void_p(buf.buffer_info()[0]), n) == 0

    def digest():
        buf = array.array("B", bytes(stack_len))
        assert lib.fuga_cuda_download(stack_off, ctypes.c_void_p(buf.buffer_info()[0]),
                                     stack_len) == 0
        return hashlib.sha256(buf.tobytes()).hexdigest()

    # детерминированный «узор» на весь регион
    pattern = array.array("B", [(i * 37 + 11) & 0xFF for i in range(stack_len)])
    upload(pattern)
    before = digest()

    entries = array.array("Q", [0] * (1024 * 128))
    path = str(tmp_path / "stack.ckpt")
    th.save_checkpoint(path, ws, entries, 0, 0, stack=(stack_off, stack_len))

    # затираем регион NaN: без секции stack resume оставил бы мусор
    nan = array.array("f", [float("nan")] * (stack_len // 4))
    upload(nan)
    assert digest() != before

    th.load_checkpoint(path, ws, entries, stack=(stack_off, stack_len))
    assert digest() == before, "регион стека не восстановлен из чекпойнта"
