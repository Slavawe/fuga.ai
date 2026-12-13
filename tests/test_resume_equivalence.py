"""Resume эквивалентен непрерывному обучению: 4 шага == 2 шага + save + resume + 2.

Сравниваются секции чекпойнта (веса головы, AdamW-моменты) и номер шага.
Запускает настоящий scripts/train_hybrid.py три раза в подпроцессах.
"""
import json
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "bin", "python")
SCRIPT = os.path.join(ROOT, "scripts", "train_hybrid.py")
CUDA_LIB = os.path.join(ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")


def read_checkpoint(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"FUGA2CKP"
        n = int.from_bytes(f.read(4), "little")
        header = json.loads(f.read(n))
        blobs = {}
        for name, nbytes in header["sections"]:
            raw = f.read(nbytes)
            assert len(raw) == nbytes, name
            blobs[name] = raw
    return header, blobs


def run(args):
    r = subprocess.run([PY, SCRIPT] + args, capture_output=True, text=True,
                       cwd=ROOT, timeout=1800)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r.stdout


@pytest.mark.skipif(not os.path.exists(CUDA_LIB), reason="нет libfuga_cuda.so")
def test_resume_equivalence(tmp_path):
    continuous = str(tmp_path / "continuous.ckpt")
    resumed = str(tmp_path / "resumed.ckpt")

    run(["--steps", "4", "--ckpt", continuous, "--ckpt-every", "4"])
    run(["--steps", "2", "--ckpt", resumed, "--ckpt-every", "2"])
    run(["--steps", "2", "--resume", "--ckpt", resumed, "--ckpt-every", "2"])

    head_c, blobs_c = read_checkpoint(continuous)
    head_r, blobs_r = read_checkpoint(resumed)
    assert head_c["step"] == head_r["step"] == 3
    assert head_c["bh_t"] == head_r["bh_t"]
    for name in ("io", "head", "bh_m1", "bh_m2", "memory"):
        assert blobs_c[name] == blobs_r[name], f"секция {name} расходится"
