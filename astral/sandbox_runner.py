"""Песочница Astral: bwrap-изоляция + лимиты + AST-гейт + SandboxReport.

Контур А полигона (см. AGENTS.md, этапы 1-3):
  1. AST-гейт (быстрый, белый список модулей; < 5 мс на файл);
  2. изоляция ОС: bwrap --unshare-all --ro-bind системных путей,
     --tmpfs /workspace и /tmp, --die-with-parent;
  3. лимиты ресурсов: RLIMIT_AS/RLIMIT_CPU/RLIMIT_NPROC + timeout;
  4. запуск тестов и сборка единого машиночитаемого JSON (SandboxReport).

Ничего не пишет на хост-диск: рабочая директория - tmpfs внутри bwrap,
после завершения всё исчезает. Код и тесты передаются через stdin-архив
(tar) в /workspace, тесты монтируются read-only (anti-hack: код не может
их изменить).

Запуск:
  .venv/bin/python -m astral.sandbox_runner --selftest
  .venv/bin/python -m astral.sandbox_runner --lang python --file solution.py --tests test_solution.py
  .venv/bin/python -m astral.sandbox_runner --lang cpp --file main.cpp --cmd "g++ -fsanitize=address,undefined -O1 -g main.cpp -o prog && ./prog"
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import resource
import subprocess
import sys
import tarfile
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = os.path.join(ROOT, ".venv")

# Белый список модулей для проверяемого Python-кода: без os/subprocess/socket.
ALLOWED_MODULES = frozenset({
    "math", "cmath", "array", "struct", "json", "re", "itertools", "functools",
    "collections", "heapq", "bisect", "string", "random", "typing",
    "dataclasses", "enum", "unittest", "pytest", "numpy", "decimal", "fractions",
    "statistics", "textwrap", "copy", "hashlib", "base64", "datetime",
})
# Атрибуты/имена, запрещённые даже без import (обход через уже загруженный модуль)
FORBIDDEN_ATTRS = frozenset({"system", "popen", "fork", "execv", "execve", "spawn",
                            "socket", "connect", "dlopen", "CDLL", "kill",
                            "remove", "unlink", "rmdir", "rename", "chmod"})
FORBIDDEN_NAMES = frozenset({"eval", "exec", "__import__", "compile"})


class SandboxReport(dict):
    """Строгий машиночитаемый вердикт: status PASS|FAIL_AST|FAIL_BUILD|FAIL_TEST|TIMEOUT|OOM."""

    def to_json(self):
        return json.dumps(dict(self), ensure_ascii=False)


def _report(status, wall_ms, peak_rss_mb=None, stdout="", stderr="", failed_test=None):
    return SandboxReport(status=status, wall_ms=wall_ms, peak_rss_mb=peak_rss_mb,
                         stdout_tail=stdout[-4000:], stderr_tail=stderr[-4000:],
                         failed_test=failed_test)


def ast_gate_python(code: str) -> tuple[bool, str]:
    """Быстрый статический аудит Python: импорты и опасные имена."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    return False, f"import {a.name} (line {node.lineno}) not allowed"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level == 0 and root not in ALLOWED_MODULES:
                return False, f"from {node.module} import ... (line {node.lineno}) not allowed"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f"name {node.id} (line {node.lineno}) not allowed"
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            return False, f"attribute .{node.attr} (line {node.lineno}) not allowed"
    return True, "ok"


# Паттерны для C/C++/CUDA/Mojo (регулярный мини-аудит до компиляции)
CPP_FORBIDDEN = ("system(", "fork(", "execv", "execve", "execl", "popen(",
                 "dlopen(", "socket(", "connect(", "pthread_kill", "kill(")


def ast_gate_cpp(code: str) -> tuple[bool, str]:
    for pat in CPP_FORBIDDEN:
        if pat in code:
            return False, f"forbidden call {pat}"
    return True, "ok"


def _limits(max_ram_mb, cpu_s):
    """preexec_fn для bwrap: жёсткие лимиты ресурсов процесса и детей.

    max_ram_mb=None пропускает RLIMIT_AS: ASan резервирует терабайты
    виртуального адресного пространства и под RLIMIT_AS не стартует -
    для санитизированных сборок память ограничивается ASAN_OPTIONS.
    """
    def apply():
        if max_ram_mb is not None:
            b = max_ram_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        # RLIMIT_NPROC не ставим: лимит считается на пользователя целиком
        # (обучение + оболочки уже исчерпали счётчик), и clone внутри bwrap падает
        # с EAGAIN "Creating new namespace failed". От форк-бомбы защищают
        # PID-namespace bwrap и timeout.
    return apply


def _tree_rss_kb(pid):
    """Сумма RSS (кБ) процесса и всех его потомков по /proc."""
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        try:
            with open(f"/proc/{p}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
                        break
            with open(f"/proc/{p}/task/{p}/children") as f:
                todo.extend(int(x) for x in f.read().split())
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return total


class _RssWatcher:
    """Пиковый RSS дерева процессов за запуск (RUSAGE_CHILDREN кумулятивен
    и не годится для отдельного прогона)."""

    def __init__(self, pid, interval=0.05):
        import threading
        self.pid, self.interval = pid, interval
        self.peak_kb = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            self.peak_kb = max(self.peak_kb, _tree_rss_kb(self.pid))
            self._stop.wait(self.interval)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=1.0)
        return False


def _bwrap_cmd(cmd: str, tests_dir: str | None, env: dict | None = None):
    """bwrap: системные пути read-only, /workspace и /tmp - tmpfs, сеть off.

    tests_dir монтируется read-only поверх /workspace/tests ПОСЛЕ --tmpfs
    /workspace (порядок bwrap-аргументов = порядок монтирований), поэтому
    проверяемый код не может изменить тесты (anti-hack).
    """
    binds = []
    for p in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache"):
        if os.path.exists(p):
            binds += ["--ro-bind", p, p]
    if os.path.exists(VENV):
        binds += ["--ro-bind", VENV, "/venv"]  # venv виден как /venv (PATH)
    if os.path.exists("/usr/local/cuda"):
        binds += ["--ro-bind", "/usr/local/cuda", "/usr/local/cuda"]
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--proc", "/proc",
            "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/workspace", *binds]
    if tests_dir is not None:
        argv += ["--ro-bind", tests_dir, "/workspace/tests"]
    argv += ["--setenv", "PATH", "/venv/bin:/usr/bin:/bin",
             "--setenv", "PYTHONPATH", "/venv/lib/python3.12/site-packages",
             "--setenv", "HOME", "/tmp"]
    for k, v in (env or {}).items():
        argv += ["--setenv", k, v]
    argv += ["/bin/sh", "-c", "cd /workspace && tar -xf /dev/stdin && " + cmd]
    return argv


def run_sandbox(files: dict[str, str], cmd: str, test_files: dict[str, str] | None = None,
                max_ram_mb: int | None = 1536, timeout_s: float = 15.0,
                env: dict | None = None) -> SandboxReport:
    """Запустить cmd в bwrap с files в /workspace (test_files - read-only).

    files и тесты передаются через stdin (tar), tests - через временный
    каталог на хосте, который монтируется read-only и удаляется после.
    max_ram_mb=None: без RLIMIT_AS (санитайзеры резервируют огромный VA).
    """
    ws = io.BytesIO()
    with tarfile.open(fileobj=ws, mode="w") as tar:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    tests_dir = None
    if test_files:
        import tempfile
        tests_dir = tempfile.mkdtemp(prefix="astral_tests_")
        for name, content in test_files.items():
            with open(os.path.join(tests_dir, name), "w", encoding="utf-8") as f:
                f.write(content)
            os.chmod(os.path.join(tests_dir, name), 0o444)
        os.chmod(tests_dir, 0o555)
    argv = _bwrap_cmd(cmd, tests_dir, env)
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, preexec_fn=_limits(max_ram_mb, int(timeout_s)))
        with _RssWatcher(proc.pid) as watcher:
            try:
                out_b, err_b = proc.communicate(ws.getvalue(), timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                out_b, err_b = proc.communicate()
                return _report("TIMEOUT", int((time.perf_counter() - t0) * 1000),
                               peak_rss_mb=watcher.peak_kb // 1024,
                               stdout=out_b.decode(errors="replace"),
                               stderr=f"timeout after {timeout_s}s")
        peak = watcher.peak_kb // 1024
    finally:
        if tests_dir is not None:
            import shutil
            os.chmod(tests_dir, 0o755)
            shutil.rmtree(tests_dir, ignore_errors=True)
    wall = int((time.perf_counter() - t0) * 1000)
    out = out_b.decode(errors="replace")
    err = err_b.decode(errors="replace")
    if proc.returncode == 0:
        return _report("PASS", wall, peak, out, err)
    # pytest печатает трейсбеки в stdout, компиляторы - в stderr: ищем в обоих
    low = (out + err).lower()
    if "memoryerror" in low or "cannot allocate memory" in low or "std::bad_alloc" in low:
        return _report("OOM", wall, peak, out, err)
    # g++ при ошибке компиляции не пишет своё имя: признак - "error:" от
    # файла с исходником (main.cpp:12:5: error: ...), но не отчёт санитайзера
    # (UBSan: main.cpp:1:40: runtime error: ...; ASan: ==N==ERROR: ...)
    build_err = any("error:" in line and "runtime error" not in line
                    and "Sanitizer" not in line and "sanitizer" not in line
                    for line in err.splitlines())
    if build_err and any("." + ext + ":" in err for ext in
                         ("c", "cc", "cpp", "cu", "h", "hpp", "mojo")):
        return _report("FAIL_BUILD", wall, peak, out, err)
    failed = None
    for line in (out + "\n" + err).splitlines():  # pytest пишет сводку в stdout
        if line.startswith("FAILED ") or line.startswith("FAIL: "):
            failed = line.strip()
            break
    return _report("FAIL_TEST", wall, peak, out, err, failed_test=failed)


def run_python_task(solution: str, tests: str, max_ram_mb: int = 1536,
                    timeout_s: float = 15.0) -> SandboxReport:
    """Полный контур для Python-задачи: AST-гейт -> bwrap -> pytest."""
    ok, why = ast_gate_python(solution)
    if not ok:
        return _report("FAIL_AST", 0, stderr=why)
    return run_sandbox({"solution.py": solution},
                       "/venv/bin/python -m pytest tests -q -p no:cacheprovider",
                       test_files={"test_solution.py": tests},
                       max_ram_mb=max_ram_mb, timeout_s=timeout_s)


def run_cpp_task(solution: str, cmd: str, max_ram_mb: int = 1536,
                 timeout_s: float = 60.0) -> SandboxReport:
    """C/C++/CUDA: статический аудит -> сборка с санитайзерами -> запуск.

    ASan резервирует терабайты виртуального адресного пространства, поэтому
    вместо RLIMIT_AS память ограничивается ASAN_OPTIONS=hard_rss_limit_mb
    (реальный RSS), а UB роняет прогон через UBSAN_OPTIONS=halt_on_error.
    """
    ok, why = ast_gate_cpp(solution)
    if not ok:
        return _report("FAIL_AST", 0, stderr=why)
    env = {
        "ASAN_OPTIONS": f"hard_rss_limit_mb={max_ram_mb}:allocator_may_return_null=1",
        "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
    }
    return run_sandbox({"main.cpp": solution}, cmd, max_ram_mb=None,
                       timeout_s=timeout_s, env=env)


_SELFTEST_SOLUTION = "def add(a, b):\n    return a + b\n"
_SELFTEST_TESTS = ("from solution import add\n\n"
                  "def test_add():\n    assert add(2, 3) == 5\n\n"
                  "def test_neg():\n    assert add(-1, 1) == 0\n")


def selftest():
    """Проверка ворот на заведомо хорошем/плохом/опасном/зависающем коде."""
    cases = {
        "good": run_python_task(_SELFTEST_SOLUTION, _SELFTEST_TESTS),
        "bad_test": run_python_task("def add(a, b):\n    return a - b\n",
                                    _SELFTEST_TESTS),
        "ast_blocked": run_python_task(
            "import os\ndef add(a, b):\n    os.system('true')\n    return a + b\n",
            _SELFTEST_TESTS),
        "timeout": run_python_task(
            "def add(a, b):\n    while True:\n        pass\n",
            "from solution import add\n\ndef test_loop():\n    add(1, 2)\n",
            timeout_s=3.0),
        # OOM: аллокация выше RLIMIT_AS (1.5 ГБ)
        "oom": run_python_task(
            "def add(a, b):\n    x = bytearray(4 * 1024 ** 3)\n    return a + b\n",
            "from solution import add\n\ndef test_oom():\n    add(1, 2)\n"),
        # сеть отключена (--unshare-net): connect обязан упасть
        "no_network": run_sandbox(
            {"net.py": "import socket\n"
                       "s = socket.create_connection(('1.1.1.1', 80), timeout=2)\n"},
            "/venv/bin/python net.py", timeout_s=10.0),
    }
    for name, rep in cases.items():
        print(f"{name:12s} -> {rep['status']:10s} {rep['wall_ms']:>6} ms "
              f"rss={rep['peak_rss_mb']} MB"
              f"{'' if rep['status'] == 'PASS' else ' | ' + (rep['stderr_tail'].strip().splitlines() or [''])[-1][:90]}")
    ok = (cases["good"]["status"] == "PASS"
          and cases["bad_test"]["status"] == "FAIL_TEST"
          and cases["ast_blocked"]["status"] == "FAIL_AST"
          and cases["timeout"]["status"] == "TIMEOUT"
          and cases["oom"]["status"] == "OOM"
          and cases["no_network"]["status"] == "FAIL_TEST"
          and "Network is unreachable" in cases["no_network"]["stderr_tail"])
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--lang", choices=("python", "cpp"), default="python")
    p.add_argument("--file", default=None)
    p.add_argument("--tests", default=None)
    p.add_argument("--cmd", default=None)
    p.add_argument("--max-ram-mb", type=int, default=1536)
    p.add_argument("--timeout", type=float, default=15.0)
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    sol = open(a.file, encoding="utf-8").read()
    if a.lang == "python":
        tests = open(a.tests, encoding="utf-8").read()
        rep = run_python_task(sol, tests, a.max_ram_mb, a.timeout)
    else:
        rep = run_cpp_task(sol, a.cmd, a.max_ram_mb, a.timeout)
    print(rep.to_json())
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
