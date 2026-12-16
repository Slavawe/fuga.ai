"""astral_check: CLI Астрала под текущее окружение и чекпойнт charcoal_base_v1.

Проверяет файл или фрагмент кода:
  L1 - Tree-Sitter (ERROR-узлов 0) для c/python;
  L2 - реальный запуск/сборка субпроцессом (py: exec, cpp: g++, mojo: mojo build);
  якорь - поиск в эталонном картридже решений (.fcart) с откалиброванным порогом.

Пример:
  .venv/bin/python scripts/astral_check.py --lang py --file /tmp/bad.py
  .venv/bin/python scripts/astral_check.py --lang cpp --code '#include <cstdio>
  int main(){return 0;}'
  .venv/bin/python scripts/astral_check.py --lang py --file x.py \\
      --cartridge /tmp/ep4/solutions.fcart --min-sim 7893
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fuga.code_episodes import check_episode, assign_label  # noqa: E402

CALIB_DEFAULT = ROOT / "checkpoints" / "astral_calib.json"
PARSERS = {"py": "tree_sitter_python", "c": "tree_sitter_c"}


def level1_static(code: str, lang: str) -> dict:
    """Tree-Sitter: 0 ERROR-узлов. Язык без парсера - не проверен (ok=True)."""
    mod_name = PARSERS.get(lang)
    if mod_name is None:
        return {"ok": True, "errors": 0, "detail": "no parser for lang"}
    try:
        from tree_sitter import Language, Parser
        mod = __import__(mod_name)
    except ImportError as exc:
        return {"ok": True, "errors": 0, "detail": f"parser missing: {exc}"}
    tree = Parser(Language(mod.language())).parse(code.encode())
    errors = 0

    def walk(n):
        nonlocal errors
        if n.type == "ERROR" or n.is_missing:
            errors += 1
        for c in n.children:
            walk(c)

    walk(tree.root_node)
    return {"ok": errors == 0, "errors": errors}


def anchor_lookup(code: str, cartridge: Path, min_sim: int) -> dict:
    from fuga.cartridge_bridge import CartridgeBridge
    from scripts.build_cartridge import load_library
    lib = load_library()
    with CartridgeBridge(cartridge, lib=lib, min_sim=min_sim, top_k=1,
                         max_prebuffer=1024) as b:
        n, packed = b.select(code.encode())
        return {"hit": bool(n), "best_sim": int(b.last_best_sim),
                "best_sim_max": 8192, "payload_bytes": len(packed)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lang", choices=sorted({"py", "cpp", "c", "mojo"}), required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file")
    src.add_argument("--code")
    p.add_argument("--cartridge", default=None,
                   help="эталонный картридж решений (.fcart) для поиска якоря")
    p.add_argument("--min-sim", type=int, default=None,
                   help="порог якоря (по умолчанию из astral_calib.json, иначе 7893)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    code = Path(args.file).read_text() if args.file else args.code
    l1 = level1_static(code, args.lang)
    # Верификатор code_episodes: для 'c' используем cpp-компилятор gcc-совместимо
    lang = "py" if args.lang == "py" else ("mojo" if args.lang == "mojo" else "cpp")
    chk = check_episode({"lang": lang, "patch": code})
    label = assign_label({"source": code, "patch": code},
                         {**chk, "syntax_ok": l1["ok"] and "syntax" not in chk["detail"]})
    res = {"lang": args.lang, "level1": l1, "level2": chk,
           "status": "PASS" if chk["ok"] else ("REJECTED_L1" if not l1["ok"] else "FAIL"),
           "label": label}
    if args.cartridge:
        min_sim = args.min_sim
        if min_sim is None:
            import json
            min_sim = json.loads(CALIB_DEFAULT.read_text())["min_sim"] \
                if CALIB_DEFAULT.exists() else 7893
        res["anchor"] = anchor_lookup(code, Path(args.cartridge), min_sim)
    if args.json:
        import json
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"lang={res['lang']} status={res['status']} label={res['label']}")
        print(f"  L1: ok={l1['ok']} errors={l1['errors']}"
              + (f" ({l1['detail']})" if 'detail' in l1 else ""))
        print(f"  L2: ok={chk['ok']} detail={chk['detail'][:120]!r}")
        if "anchor" in res:
            a = res["anchor"]
            print(f"  anchor: hit={a['hit']} best_sim={a['best_sim']}/{a['best_sim_max']}"
                  f" payload={a['payload_bytes']}B")
    return 0 if chk["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
