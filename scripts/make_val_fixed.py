"""Нарезать фиксированную валидационную линейку data/val_fixed.bin.

Берёт хвостовой срез корпуса (не пересекается с обучающими окнами из начала
файла; make_windows в run_unified_stack.py стартует eval с середины файла),
с запасом под --windows окон длины до --max-L. Один раз на корпус: дальше
все прогоны меряются на одном и том же файле:
  --eval-data data/val_fixed.bin --eval-windows 512

Запуск:
  .venv/bin/python scripts/make_val_fixed.py --src data/train_mix.bin \
      --out data/val_fixed.bin --windows 512 --max-L 512
"""
import argparse


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--windows", type=int, default=512)
    p.add_argument("--max-L", type=int, default=512)
    a = p.parse_args()
    # после середины должно быть ~2x окон-слотов (запас на отбраковку вырожденных);
    # для небольших корпусов (code_train.bin, 464 КБ) берём весь файл
    with open(a.src, "rb") as f:
        f.seek(0, 2)
        total = f.tell()
        if total < 2 * a.windows * (a.max_L + 1):
            raise SystemExit(f"корпус {total} мал для {a.windows} окон "
                             f"длины {a.max_L} (нужно >= "
                             f"{2 * a.windows * (a.max_L + 1)} байт)")
        size = min(4 * a.windows * (a.max_L + 1), total)
        f.seek(total - size)
        buf = f.read(size)
    with open(a.out, "wb") as f:
        f.write(buf)
    print(f"{a.out}: {size} байт (хвост {a.src}), windows={a.windows} max_L={a.max_L}")


if __name__ == "__main__":
    main()
