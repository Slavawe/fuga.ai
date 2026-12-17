"""coder_loop: сгенерировать -> проверить (Астрал) -> повторить -> эпизод.

Одна задача: {"lang": "py"|"cpp"|"mojo", "task": "<якорь>", "source": "<код>",
"test_cmd": "<опционально: команда с {file}>"}.

Попытка i (i = 0..K-1):
  контекст = якорь задачи + исходник + (якорь из картриджа, если sim >= min_sim)
             + диагностика предыдущей ошибки + метка «# исправленный код:»;
  генерация через fuga.generate (temperature: 0.0 -> 0.3 -> 0.5);
  проверка: L1 Tree-Sitter + L2 тулчейн (fuga.code_episodes) + test_cmd;
  метка: провал/плохо/хорошо/отлично/супер.

Эпизоды пишутся в JSONL. При успехе эталонный картридж решений
пересобирается из всех успешных эпизодов (лучший вариант на задачу).
"""
from __future__ import annotations

import json
import random
import shlex
import subprocess
import tempfile
from pathlib import Path

from fuga.code_episodes import (assign_label, check_episode, load_episodes,
                               save_episodes, split_episodes)
from fuga.generate import generate

TEMPS = (0.0, 0.3, 0.5)
CHECK_LANG = {"py": "py", "cpp": "cpp", "c": "cpp", "mojo": "mojo"}


def build_prompt(task: dict, anchor: bytes = b"", diagnostics: str = "") -> bytes:
    parts = [f"# задача: {task['task']}", f"# язык: {task['lang']}", task["source"]]
    if anchor:
        parts.append("# похожее решение:\n" + anchor.decode("utf-8", "replace"))
    if diagnostics:
        parts.append("# ошибка предыдущей попытки:\n" + diagnostics[:800])
    parts.append("# исправленный код:")
    return "\n".join(parts).encode()


def run_test_cmd(test_cmd: str, candidate: str) -> tuple[bool, str]:
    """test_cmd с {file} -> код возврата 0 = критерий пройден."""
    with tempfile.NamedTemporaryFile("w", suffix=".cand", delete=False) as f:
        f.write(candidate)
        path = f.name
    cmd = shlex.split(test_cmd.replace("{file}", path))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return r.returncode == 0, (r.stdout + r.stderr).strip()[:600]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"test_cmd: {exc}"
    finally:
        Path(path).unlink(missing_ok=True)


def extract_test(task: dict) -> str:
    """Тест против кандидата: явное поле test или assert/print-хвост из source.

    Без теста кандидат проверить нельзя: пустой/пробельный код «компилируется»,
    а критерий задачи живёт в source. Многострочные assert берутся целиком
    (до закрытия скобок), а не обрезаются до первой строки.
    """
    if task.get("test"):
        return task["test"]
    if task["lang"] != "py":
        return ""  # cpp/mojo: критерий встроен в main кандидата (exit code)
    lines = task["source"].splitlines()
    kept, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith(("assert", "print")):
            block = [ln]
            balance = ln.count("(") + ln.count("[") + ln.count("{") \
                - ln.count(")") - ln.count("]") - ln.count("}")
            while balance > 0 and i + 1 < len(lines):
                i += 1
                block.append(lines[i])
                balance += lines[i].count("(") + lines[i].count("[") + lines[i].count("{") \
                    - lines[i].count(")") - lines[i].count("]") - lines[i].count("}")
            kept.append("\n".join(block))
        i += 1
    return "\n".join(kept)


def guarded_code(task: dict, candidate: str) -> str:
    """Кандидат в try, тест в finally: ранний exit(0) тест не пропускает.

    exit(0)/sys.exit(0)/raise SystemExit исполняют finally перед выходом,
    поэтому тест выполняется всегда; провал теста даёт ненулевой код.
    Ограничение: прямой os._exit finally не исполняет.
    Для cpp/mojo и задач без теста - код без изменений.
    """
    test = extract_test(task)
    if not test or task["lang"] != "py":
        return candidate + ("\n" + test if test else "")
    body = "".join("    " + ln + "\n" for ln in candidate.splitlines())
    tail = "\n".join("    " + ln for ln in test.splitlines())
    return "try:\n" + body + "finally:\n" + tail + "\n"


def check_candidate(task: dict, candidate: str) -> tuple[bool, str, dict]:
    """(passed, detail, check) - L1 + L2 + тест задачи; check для метки."""
    from scripts.astral_check import level1_static
    l1 = level1_static(candidate, task["lang"]) if task["lang"] in ("py", "c") \
        else {"ok": True, "errors": 0}
    nonempty = bool(candidate.strip())
    code = guarded_code(task, candidate)
    chk = check_episode({"lang": CHECK_LANG.get(task["lang"], "py"), "patch": code})
    # ok в check отражает passed целиком: иначе assign_label/split_episodes
    # увидят ok=True у пустого кандидата (лейбл «супер» -> эталонный картридж)
    check = {**chk, "ok": bool(chk["ok"]) and bool(l1["ok"]) and nonempty,
             "syntax_ok": bool(l1["ok"]) and "syntax" not in chk["detail"]}
    passed = check["ok"]
    detail = chk["detail"] if nonempty else "пустой кандидат"
    if passed and task.get("test_cmd"):
        passed, test_out = run_test_cmd(task["test_cmd"], code)
        detail = test_out if not passed else ""
    return passed, detail, check


def run_task(stack, task: dict, k: int = 3, max_bytes: int = 96,
             cartridge_path: str | None = None, min_sim: int = 0,
             rng: random.Random | None = None) -> dict:
    """K попыток на задачу; возвращает {"passed", "best", "episodes"}."""
    from fuga.cartridge_bridge import CartridgeBridge
    from scripts.build_cartridge import load_library

    anchor = b""
    if cartridge_path and Path(cartridge_path).exists():
        with CartridgeBridge(cartridge_path, lib=load_library(), min_sim=min_sim,
                             top_k=1, max_prebuffer=1024) as b:
            n, packed = b.select((task["task"] + "\n" + task["source"]).encode())
            if n:
                anchor = packed
    episodes, diagnostics, best = [], "", None
    for i in range(k):
        prompt = build_prompt(task, anchor, diagnostics)
        _ctx, gen = generate(stack, prompt, max_bytes=max_bytes,
                             temperature=TEMPS[min(i, len(TEMPS) - 1)],
                             top_k=16 if i else 0, rng=rng,
                             ascii_only=task["lang"] in ("py", "cpp", "c"))
        candidate = gen.decode("utf-8", "replace")
        passed, detail, check = check_candidate(task, candidate)
        ep = {"lang": task["lang"], "task": task["task"], "source": task["source"],
              "patch": candidate, "check": {"ok": passed, "detail": detail[:600]},
              "attempt": i + 1, "temperature": TEMPS[min(i, len(TEMPS) - 1)]}
        ep["label"] = assign_label(ep, check)
        episodes.append(ep)
        if passed and best is None:
            best = ep
            break
        diagnostics = detail
    return {"passed": best is not None, "best": best, "episodes": episodes}


def rebuild_solutions(episodes: list[dict], out_path: str) -> int:
    """Эталонный картридж из успешных эпизодов (лучший на задачу); returns slots."""
    from scripts.build_cartridge import encode_bytes, load_library, write_cartridge
    _failed, good = split_episodes(episodes)
    if not good:
        return 0
    write_cartridge([(e["task"] + "\n" + e["source"], e["patch"], i)
                     for i, e in enumerate(good)], out_path,
                    encode=lambda b: encode_bytes(b, load_library()))
    return len(good)


def run_suite(stack, tasks: list[dict], k: int = 3, max_bytes: int = 96,
              cartridge_path: str | None = None, min_sim: int = 0,
              episodes_out: str | None = None, solutions_out: str | None = None,
              seed: int = 0) -> dict:
    """Контрольный мини-набор: pass@1/pass@k и запись эпизодов/картриджа."""
    rng = random.Random(seed)
    all_eps, results = [], []
    for task in tasks:
        res = run_task(stack, task, k=k, max_bytes=max_bytes,
                       cartridge_path=cartridge_path, min_sim=min_sim, rng=rng)
        all_eps.extend(res["episodes"])
        results.append({"task": task["task"], "lang": task["lang"],
                        "passed": res["passed"],
                        "attempts": len(res["episodes"]),
                        "labels": [e["label"] for e in res["episodes"]]})
    if not results:
        return {"pass@1": 0.0, f"pass@{k}": 0.0, "solutions_slots": 0, "results": []}
    # pass@1 - первая попытка (argmax, температура 0) прошла: «жадная» доля,
    # не несмещённая оценка; pass@k - решено за k попыток
    pass1 = sum(r["passed"] and r["attempts"] == 1 for r in results) / len(results)
    passk = sum(r["passed"] for r in results) / len(results)
    if episodes_out:
        save_episodes(episodes_out, all_eps)
    slots = rebuild_solutions(all_eps, solutions_out) if solutions_out else 0
    return {"pass@1": pass1, f"pass@{k}": passk, "solutions_slots": slots,
            "results": results}


def main(argv=None):
    import argparse
    import sys
    from fuga.unified_stack import UnifiedStack

    p = argparse.ArgumentParser(description="coder_loop на контрольном мини-наборе")
    p.add_argument("--ckpt", default="checkpoints/charcoal_base_v1.fuga2")
    p.add_argument("--L", type=int, default=256, help="длина окна чекпойнта")
    p.add_argument("--tasks", required=True, help="JSONL задач")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-bytes", type=int, default=96)
    p.add_argument("--cartridge", default=None)
    p.add_argument("--min-sim", type=int, default=0)
    p.add_argument("--episodes-out", default=None)
    p.add_argument("--solutions-out", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines()
             if line.strip()]
    us = UnifiedStack(seed=args.seed, L=args.L, backend="cuda",
                      context_mode="mamba", loop_steps=2)
    us.load_checkpoint(args.ckpt)
    res = run_suite(us, tasks, k=args.k, max_bytes=args.max_bytes,
                    cartridge_path=args.cartridge, min_sim=args.min_sim,
                    episodes_out=args.episodes_out, solutions_out=args.solutions_out,
                    seed=args.seed)
    for r in res["results"]:
        print(f"{r['lang']:>4} {'PASS' if r['passed'] else 'fail'} "
              f"{r['attempts']} попыток {r['labels']}  {r['task']}")
    print(f"pass@1 = {res['pass@1']:.2f}  pass@{args.k} = {res[f'pass@{args.k}']:.2f}"
          f"  слотов решений: {res['solutions_slots']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
