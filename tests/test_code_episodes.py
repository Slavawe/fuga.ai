"""Тесты контура эпизодов правки кода (fuga/code_episodes.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fuga.code_episodes import (assign_label, load_episodes, save_episodes,  # noqa: E402
                               split_episodes, verify_episode)

PY_BAD = """def f(x):
    return x +
"""
PY_OK = """def f(x):
    return x + 1
assert f(1) == 2
"""


def test_py_syntax_error_is_fail():
    ep = verify_episode({"lang": "py", "task": "t", "source": PY_BAD, "patch": PY_BAD})
    assert ep["label"] == "провал" and not ep["check"]["ok"]


def test_py_runtime_error_is_bad():
    patch = "def f(x):\n    return 1 // x\nf(0)\n"
    ep = verify_episode({"lang": "py", "task": "t", "source": patch, "patch": patch})
    assert ep["label"] == "плохо" and not ep["check"]["ok"]


def test_py_pass_is_good_or_better():
    ep = verify_episode({"lang": "py", "task": "t", "source": PY_OK, "patch": PY_OK})
    assert ep["label"] in ("хорошо", "отлично", "супер") and ep["check"]["ok"]


def test_label_by_patch_length():
    base = {"source": "a\nb\n", "patch": "a\n"}
    check = {"ok": True, "syntax_ok": True}
    assert assign_label(base, check) == "супер"
    assert assign_label({"source": "a\n", "patch": "a\nb\n"}, check) == "хорошо"
    assert assign_label({"source": "a\n", "patch": "b\n"}, check) == "отлично"


def test_split_streams_and_best_per_task():
    eps = [
        {"task": "t1", "label": "провал"},
        {"task": "t1", "label": "хорошо", "patch": "p1"},
        {"task": "t1", "label": "супер", "patch": "p2"},
        {"task": "t2", "label": "отлично", "patch": "p3"},
    ]
    failed, good = split_episodes(eps)
    assert len(failed) == 1
    assert {e["task"]: e["patch"] for e in good} == {"t1": "p2", "t2": "p3"}


def test_save_load_roundtrip(tmp_path):
    eps = [{"lang": "py", "task": "якорь", "source": "s", "patch": "p",
            "check": {"ok": True, "detail": ""}, "label": "хорошо"}]
    path = tmp_path / "eps.jsonl"
    save_episodes(path, eps)
    assert load_episodes(path) == eps
