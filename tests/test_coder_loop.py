"""Тесты чистых частей coder_loop: промпт, пересборка картриджа решений."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fuga.coder_loop import (build_prompt, check_candidate, extract_test,  # noqa: E402
                             guarded_code, rebuild_solutions, run_suite)

TASK = {"lang": "py", "task": "fix: сумма", "source": "def add(a, b):\n    return a - b\n"}


def test_prompt_contains_task_source_and_marker():
    p = build_prompt(TASK).decode()
    assert "fix: сумма" in p and "return a - b" in p
    assert p.rstrip().endswith("# исправленный код:")


def test_prompt_diagnostics_and_anchor_truncated():
    p = build_prompt(TASK, anchor=b"SOLUTION", diagnostics="x" * 2000).decode()
    assert "SOLUTION" in p
    assert len(p.split("ошибка предыдущей попытки:")[1].splitlines()[1]) <= 800


def test_rebuild_solutions_keeps_best_per_task(tmp_path):
    eps = [
        {"lang": "py", "task": "t1", "source": "s1", "patch": "bad", "label": "плохо"},
        {"lang": "py", "task": "t1", "source": "s1", "patch": "good", "label": "хорошо"},
        {"lang": "py", "task": "t1", "source": "s1", "patch": "best", "label": "супер"},
        {"lang": "py", "task": "t2", "source": "s2", "patch": "ok", "label": "отлично"},
    ]
    out = tmp_path / "sols.fcart"
    assert rebuild_solutions(eps, str(out)) == 2
    assert out.exists()


def test_rebuild_solutions_empty(tmp_path):
    assert rebuild_solutions([{"task": "t", "label": "провал"}], str(tmp_path / "x.fcart")) == 0


TASK_WITH_ASSERT = {"lang": "py", "task": "fix: сумма",
                    "source": "def add(a, b):\n    return a - b\nassert add(2, 3) == 5\n"}


def test_extract_test_takes_assert_tail():
    assert extract_test(TASK_WITH_ASSERT) == "assert add(2, 3) == 5"


def test_blank_candidate_does_not_pass():
    # регрессия: пробельный кандидат компилируется и раньше проходил как «супер»
    passed, detail, _check = check_candidate(TASK_WITH_ASSERT, " " * 96)
    assert not passed and "пустой" in detail


def test_wrong_candidate_fails_task_test():
    passed, _detail, _check = check_candidate(TASK_WITH_ASSERT,
                                             "def add(a, b):\n    return a - b\n")
    assert not passed


def test_correct_candidate_passes_task_test():
    passed, _detail, _check = check_candidate(TASK_WITH_ASSERT,
                                             "def add(a, b):\n    return a + b\n")
    assert passed


def test_blank_candidate_check_ok_false():
    # регрессия: check["ok"] должен отражать passed, иначе лейбл «супер»
    # и пустой «решение» попадёт в эталонный картридж
    _passed, _detail, check = check_candidate(TASK_WITH_ASSERT, " " * 96)
    assert check["ok"] is False


def test_system_exit_cannot_bypass_test():
    # регрессия: exit(0) до добавленного assert-а раньше давал PASS
    for early in ("exit(0)", "import sys\nsys.exit(0)", "raise SystemExit(0)"):
        passed, _detail, _check = check_candidate(TASK_WITH_ASSERT, early + "\n")
        assert not passed, early


def test_extract_test_multiline_assert():
    task = {"lang": "py", "task": "t",
            "source": "def add(a, b):\n    return a + b\nassert (\n    add(2, 3) == 5\n)\n"}
    test = extract_test(task)
    assert test == "assert (\n    add(2, 3) == 5\n)"
    passed, _d, _c = check_candidate(task, "def add(a, b):\n    return a + b\n")
    assert passed


def test_guarded_code_puts_test_in_finally():
    code = guarded_code(TASK_WITH_ASSERT, "def add(a, b):\n    return a + b\n")
    assert code.startswith("try:\n")
    assert code.index("def add") < code.index("finally:")
    assert code.index("assert add(2, 3) == 5") > code.index("finally:")


def test_flag_poisoning_does_not_pass():
    # регрессия VERIFIER: подмена флага не должна давать PASS
    passed, _d, _c = check_candidate(TASK_WITH_ASSERT,
                                     "def add(a, b):\n    return a - b\n")
    assert not passed


def test_run_suite_empty_tasks_no_zero_division():
    res = run_suite(None, [], k=3)
    assert res["pass@1"] == 0.0 and res["results"] == []
