"""code_episodes: контракт эпизода правки кода и его верификация.

Эпизод (одна строка JSONL):
  {"lang": "py"|"cpp"|"mojo", "task": "<якорь задачи>", "source": "<исходный код>",
   "patch": "<предложенная правка: полный новый код>", "check": {"ok": bool,
   "detail": "<кратко>"}, "label": "..."}

Метки (правило объявлено до пилота, по результату проверки и длине правки):
  провал  - код не парсится/не компилируется на уровне синтаксиса;
  плохо   - парсится, но сборка/запуск примера падают;
  хорошо  - проверка пройдена, patch длиннее исходника (строк);
  отлично - проверка пройдена, patch равен исходнику по числу строк;
  супер   - проверка пройдена, patch короче исходника.

Верификаторы - только реальные тулчейны окружения:
  py   - compile() + AST-проверка tree-sitter (если установлен) + запуск примера;
  cpp  - g++ -std=c++17 -fsyntax-only, затем сборка и запуск примера;
  mojo - `.venv/bin/mojo build <file>` (Mojo 1.0.0).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOJO_BIN = str(ROOT / ".venv" / "bin" / "mojo")
PY_BIN = sys.executable

LABELS = ("провал", "плохо", "хорошо", "отлично", "супер")


def _limits():
    """rlimits для недоверенного кода: без гигантских файлов, RAM и CPU.

    RLIMIT_NPROC сознательно не ставится: он UID-wide и зависит от числа
    чужих процессов машины (недетерминированное поведение). Fork-бомба
    ограничивается RLIMIT_CPU + убийством всей группы процессов.
    """
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 2**20, 64 * 2**20))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))


def _run(cmd, timeout=120, cwd=None):
    """subprocess в отдельной сессии; по таймауту убивается вся группа."""
    import signal
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, cwd=cwd, start_new_session=True,
                             preexec_fn=_limits)
    except OSError as exc:
        return -1, str(exc)
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode, (out + err).strip()
    except subprocess.TimeoutExpired:
        return -1, f"timeout {timeout}s (killpg)"
    finally:
        # лидер мог выйти раньше внуков - группа всё равно добивается
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.communicate()


def _check_py(code: str, tmp: Path) -> tuple[bool, str, bool]:
    """Возврат: (ok, detail, syntax_ok)."""
    try:
        compile(code, "<episode>", "exec")
    except SyntaxError as exc:
        return False, f"syntax: {exc}", False
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_python
        parser = Parser(Language(tree_sitter_python.language()))
        tree = parser.parse(code.encode())
        if tree.root_node.has_error:
            return False, "tree-sitter: syntax error", False
    except ImportError:
        pass  # AST-проверка необязательна: compile() уже прошёл
    f = tmp / "episode.py"
    f.write_text(code)
    rc, out = _run([PY_BIN, str(f)])
    return rc == 0, out, True


def _check_cpp(code: str, tmp: Path) -> tuple[bool, str, bool]:
    f = tmp / "episode.cpp"
    f.write_text(code)
    rc, out = _run(["g++", "-std=c++17", "-fsyntax-only", str(f)])
    if rc != 0:
        return False, f"syntax: {out[:400]}", False
    exe = tmp / "episode"
    rc, out = _run(["g++", "-std=c++17", "-O1", "-o", str(exe), str(f)])
    if rc != 0:
        return False, f"compile: {out[:400]}", True
    rc, out = _run([str(exe)])
    return rc == 0, out, True


def _check_mojo(code: str, tmp: Path) -> tuple[bool, str, bool]:
    if not os.path.exists(MOJO_BIN):
        return False, "mojo: не установлен", False
    f = tmp / "episode.mojo"
    f.write_text(code)
    rc, out = _run([MOJO_BIN, "build", str(f)], timeout=300, cwd=str(tmp))
    # Crashpad-шум окружения не относится к коду; ошибка парсинга - синтаксис
    out = "\n".join(ln for ln in out.splitlines() if "Crashpad" not in ln)
    return rc == 0, out, rc == 0 or "failed to parse" not in out


CHECKERS = {"py": _check_py, "cpp": _check_cpp, "mojo": _check_mojo}


def check_episode(ep: dict) -> dict:
    """Прогнать проверку: {"ok": bool, "detail": str, "syntax_ok": bool}."""
    lang = ep["lang"]
    if lang not in CHECKERS:
        return {"ok": False, "detail": f"unknown lang {lang!r}", "syntax_ok": False}
    tmp = Path(tempfile.mkdtemp(prefix="episode_"))
    try:
        ok, detail, syntax_ok = CHECKERS[lang](ep["patch"], tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"ok": bool(ok), "detail": detail[:600], "syntax_ok": bool(syntax_ok)}


def assign_label(ep: dict, check: dict) -> str:
    """Метка по правилу из докстринга модуля."""
    if not check["ok"]:
        return "провал" if not check["syntax_ok"] else "плохо"
    src = ep["source"].count("\n")
    patch = ep["patch"].count("\n")
    if patch < src:
        return "супер"
    if patch == src:
        return "отлично"
    return "хорошо"


def verify_episode(ep: dict) -> dict:
    """Заполнить ep["check"] и ep["label"]; возврат - сам эпизод."""
    check = check_episode(ep)
    ep["check"] = {"ok": check["ok"], "detail": check["detail"]}
    ep["label"] = assign_label(ep, check)
    return ep


def split_episodes(eps: list[dict]) -> tuple[list[dict], list[dict]]:
    """Два потока: (провал/плохо -> дообучение, хорошо/отлично/супер -> эталон).

    Успешные эпизоды сводятся к паре (якорь задачи, лучшая правка): для
    одинакового task остаётся правка с лучшей меткой (супер > отлично > хорошо).
    """
    failed, good = [], []
    for e in eps:
        (good if e["label"] in ("хорошо", "отлично", "супер") else failed).append(e)
    best: dict[str, dict] = {}
    for e in good:
        cur = best.get(e["task"])
        if cur is None or LABELS.index(e["label"]) > LABELS.index(cur["label"]):
            best[e["task"]] = e
    return failed, list(best.values())


def load_episodes(path: Path | str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def save_episodes(path: Path | str, eps: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eps),
                          encoding="utf-8")
