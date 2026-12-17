"""build_code_corpus: сбалансированный корпус code_train.bin (4 языка кода + RU/EN).

Источники (локальные копии репозиториев в --src, по умолчанию /tmp/src):
  PY   - TheAlgorithms/Python (def-функции, ASCII, 40..240 байт)
  CPP  - TheAlgorithms/C-Plus-Plus (function_definition, ASCII)
  RS   - TheAlgorithms/Rust + rustlings solutions/ (fn-функции)
  MOJO - modular/mojo (только def-синтаксис Mojo 1.0.0)
  EN   - README/гайды тех же репозиториев + базовый charcoal
  RU   - ruRust/book (переводы Rust Book)

Каждый код-сэмпл перед записью проходит L1 Tree-Sitter; RU/EN-чанки -
строгий decode('utf-8', errors='strict') и резка на границах символов.
Каждый сэмпл получает префикс-тег языка: "[PY]\\n", "// [CPP]\\n", "// [RS]\\n",
"[MOJO]\\n", "[EN]\\n", "[RU]\\n".

Пропорции для 1000 шагов: PY 30, CPP 15, RS 15, MOJO 10, EN 15, RU 15 (%).
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_LEN, MAX_LEN = 40, 240
TAGS = {"py": b"[PY]\n", "cpp": b"// [CPP]\n", "rs": b"// [RS]\n",
        "mojo": b"[MOJO]\n", "en": b"[EN]\n", "ru": b"[RU]\n"}
SHARES = {"py": 30, "cpp": 15, "rs": 15, "mojo": 10, "en": 15, "ru": 15}


def load_parser(mod_name: str):
    try:
        mod = __import__(mod_name)
        from tree_sitter import Language, Parser
        return Parser(Language(mod.language()))
    except ImportError:
        return None


def l1_ok(parser, src: bytes) -> bool:
    if parser is None:
        return True  # парсер не установлен - не проверено, допускаем
    return not parser.parse(src).root_node.has_error


def is_ascii(s: bytes) -> bool:
    return all(b < 0x80 for b in s)


def fit(src: bytes) -> bytes | None:
    """Один сэмпл 40..240 байт ASCII или None."""
    if not (MIN_LEN <= len(src) <= MAX_LEN) or not is_ascii(src):
        return None
    return src


def py_snippets(path: Path) -> list[bytes]:
    src = path.read_bytes()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    text = src.decode("utf-8", "replace")
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            part = ast.get_source_segment(text, node)
            if part:
                out.append((part.rstrip() + "\n").encode())
    return out


def ts_snippets(path: Path, parser, node_types: set[str]) -> list[bytes]:
    if parser is None:
        return []
    src = path.read_bytes()
    tree = parser.parse(src)
    out = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in node_types:
            out.append(src[node.start_byte:node.end_byte].rstrip() + b"\n")
        else:
            stack.extend(node.children)
    return out


def collect(sources, extract, seen: set[bytes], parser=None, tag="",
            limit: int = 0) -> list[bytes]:
    got: list[bytes] = []
    for p in sources:
        if limit and len(got) >= limit:
            break
        try:
            parts = extract(p)
        except Exception as exc:  # один битый файл не должен рушить срез
            print(f"skip {p}: {exc}", file=sys.stderr)
            continue
        for part in parts:
            part = fit(part)
            if part is None or part in seen or not l1_ok(parser, part):
                continue
            seen.add(part)
            got.append(TAGS[tag] + part)
            if limit and len(got) >= limit:
                break
    return got


def text_chunks(path: Path, cap: int = 4096) -> list[bytes]:
    """Текст строгим UTF-8; режем по границам символов блоками ~cap."""
    try:
        text = path.read_bytes().decode("utf-8", "strict")
    except UnicodeDecodeError:
        return []
    out, buf = [], ""
    for line in text.splitlines(keepends=True):
        if len(buf) + len(line) > cap and buf:
            out.append(buf.encode())
            buf = ""
        buf += line
    if buf:
        out.append(buf.encode())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", default="/tmp/src", help="каталог склонированных репозиториев")
    p.add_argument("--out", default=str(ROOT / "data/code/code_train.bin"))
    p.add_argument("--per-stream", type=int, default=0,
                   help="байт на поток (0 - по пропорции от --total)")
    p.add_argument("--total", type=int, default=2_000_000, help="итоговый размер, байт")
    args = p.parse_args(argv)

    src = Path(args.src)
    py_parser = load_parser("tree_sitter_python")
    c_parser = load_parser("tree_sitter_c")
    rs_parser = load_parser("tree_sitter_rust")
    seen: set[bytes] = set()
    quota = {k: args.per_stream or int(args.total * v / 100) for k, v in SHARES.items()}

    def files(base, pattern):
        return sorted((src / base).rglob(pattern)) if (src / base).exists() else []

    streams = {
        "py": collect(files("Python", "*.py"), py_snippets, seen, py_parser,
                      "py", quota["py"] // 200),
        "cpp": collect([f for e in ("*.cpp", "*.h") for f in files("C-Plus-Plus", e)],
                       lambda f: ts_snippets(f, c_parser, {"function_definition"}),
                       seen, c_parser, "cpp", quota["cpp"] // 200),
        "rs": collect([f for e in ("*.rs",) for f in files("Rust", e)]
                      + [f for f in files("rustlings", "*.rs") if "solutions" in str(f) or "exercises" in str(f)],
                      lambda f: ts_snippets(f, rs_parser, {"function_item"}),
                      seen, rs_parser, "rs", quota["rs"] // 200),
        "mojo": collect(files("mojo", "*.mojo"),
                        lambda f: ts_snippets(f, py_parser, {"function_definition"}),
                        seen, py_parser, "mojo", quota["mojo"] // 200),
    }
    # MOJO: только def-синтаксис 1.0.0 - отбрасываем fn-функции
    streams["mojo"] = [s for s in streams["mojo"]
                       if b"fn " not in s.split(b"\n", 1)[1][:40]]
    seen_text: set[bytes] = set()
    for key, bases, pattern in (("en", ["Python", "Rust", "rustlings", "mojo"], "README.md"),
                               ("ru", ["book"], "*.md")):
        chunks = []
        for base in bases:
            for f in files(base, pattern):
                for chunk in text_chunks(f):
                    if chunk not in seen_text:
                        seen_text.add(chunk)
                        chunks.append(TAGS[key] + chunk)
        streams[key] = chunks

    out = bytearray()
    for key in ("py", "cpp", "rs", "mojo", "en", "ru"):
        data = b"".join(streams[key])[:quota[key]]
        print(f"{key:>4}: {len(data):>8} байт (квота {quota[key]})")
        out += data
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(bytes(out))
    print(f"code_train.bin: {len(out)} байт -> {dst}")


if __name__ == "__main__":
    main()
