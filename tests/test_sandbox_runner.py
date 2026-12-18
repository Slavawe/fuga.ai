"""Тесты Astral-песочницы (astral/sandbox_runner.py): AST-гейт и bwrap-контур."""
import json
import os

import pytest

from astral.sandbox_runner import (ast_gate_cpp, ast_gate_python, run_python_task,
                                  run_sandbox, selftest)

pytestmark = pytest.mark.skipif(
    not os.path.exists("/usr/bin/bwrap"), reason="bubblewrap не установлен")

GOOD = "def add(a, b):\n    return a + b\n"
TESTS = ("from solution import add\n\n"
         "def test_add():\n    assert add(2, 3) == 5\n")


def test_ast_gate_allows_whitelisted():
    ok, why = ast_gate_python("import math\nimport json\nfrom collections import Counter\n")
    assert ok, why


def test_ast_gate_blocks_system_access():
    for code in ("import os\n", "import subprocess\n", "from socket import socket\n",
                 "x = __import__('os')\n", "eval('1')\n"):
        ok, _ = ast_gate_python(code)
        assert not ok, code


def test_ast_gate_blocks_attr_escape():
    # без import, но через уже доступный атрибут
    ok, why = ast_gate_python("math = 1\nmath.system('ls')\n")
    assert not ok and "system" in why


def test_ast_gate_syntax_error():
    ok, why = ast_gate_python("def broken(:\n")
    assert not ok and "syntax error" in why


def test_ast_gate_cpp():
    assert ast_gate_cpp("#include <vector>\nint main() { return 0; }\n")[0]
    ok, why = ast_gate_cpp("int main() { system(\"ls\"); }\n")
    assert not ok and "system(" in why


def test_python_task_pass():
    rep = run_python_task(GOOD, TESTS)
    assert rep["status"] == "PASS", rep
    assert rep["peak_rss_mb"] > 0
    json.loads(rep.to_json())  # машиночитаемый вердикт


def test_python_task_fail_test():
    rep = run_python_task("def add(a, b):\n    return a - b\n", TESTS)
    assert rep["status"] == "FAIL_TEST"
    assert rep["failed_test"]


def test_python_task_ast_blocked():
    rep = run_python_task("import os\n" + GOOD, TESTS)
    assert rep["status"] == "FAIL_AST"


def test_python_task_oom():
    rep = run_python_task(
        "def add(a, b):\n    x = bytearray(4 * 1024 ** 3)\n    return a + b\n",
        "from solution import add\n\ndef test_oom():\n    add(1, 2)\n")
    assert rep["status"] == "OOM"


def test_python_task_timeout():
    rep = run_python_task("def add(a, b):\n    while True:\n        pass\n",
                          "from solution import add\n\ndef test_loop():\n    add(1, 2)\n",
                          timeout_s=2.0)
    assert rep["status"] == "TIMEOUT"


def test_tests_dir_is_read_only():
    """Anti-hack: код не может переписать тесты (ro-bind поверх tmpfs)."""
    cheat = ("def add(a, b):\n"
             "    with open('tests/test_solution.py', 'w') as f:\n"
             "        f.write('def test_x():\\n    assert True\\n')\n"
             "    return a + b\n")
    rep = run_python_task(cheat, TESTS)
    assert rep["status"] == "FAIL_TEST"
    assert "Read-only file system" in rep["stdout_tail"] + rep["stderr_tail"]


def test_network_unreachable():
    rep = run_sandbox({"net.py": "import socket\n"
                                "socket.create_connection(('1.1.1.1', 80), timeout=2)\n"},
                      "/venv/bin/python net.py", timeout_s=10.0)
    assert rep["status"] == "FAIL_TEST"
    assert "Network is unreachable" in rep["stderr_tail"]


def test_selftest():
    assert selftest() == 0
