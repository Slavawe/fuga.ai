"""Телеметрия экспериментов в SQLite: паспорт прогонов, метрики, пооконные bpb.

Зачем: eval по 24 окнам даёт SE ~0.32 bpb, и выигрыш 0.02-0.05 bpb в нём тонет.
Парная разность по окнам (Δ_i = bpb_A(w_i) - bpb_B(w_i)) убирает дисперсию
сложности окон, а общая база позволяет сравнивать прогоны между коммитами.

Таблицы:
  runs          - паспорт запуска (коммит, датасеты, конфиг, чекпойнт);
  metrics       - пошаговая телеметрия (train/val bpb, se, разрезы, время);
  window_scores - пооконные bpb на eval-шагах для точных A/B.

db - путь к файлу (по умолчанию data/experiments.db, в .gitignore).
Стандартная библиотека sqlite3, никаких зависимостей.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(ROOT, "data", "experiments.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    git_commit    TEXT,
    context_mode  TEXT,
    train_sha256  TEXT,
    eval_sha256   TEXT,
    config_json   TEXT,
    vram_peak_mib INTEGER,
    alloc_calls_max INTEGER,
    best_step     INTEGER,
    best_val_bpb  REAL,
    best_ckpt     TEXT,
    status        TEXT,
    started_at    REAL
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id             TEXT,
    step               INTEGER,
    train_bpb          REAL,
    val_bpb            REAL,
    val_se             REAL,
    bpb_indent         REAL,
    bpb_syntax         REAL,
    bpb_ident          REAL,
    windows_over_8     INTEGER,
    pre_norm_max       REAL,
    grad_norm_preclip  REAL,
    step_ms            REAL,
    PRIMARY KEY (run_id, step)
);
CREATE TABLE IF NOT EXISTS window_scores (
    run_id     TEXT,
    step       INTEGER,
    window_idx INTEGER,
    bpb        REAL,
    PRIMARY KEY (run_id, step, window_idx)
);
"""


def _connect(db):
    os.makedirs(os.path.dirname(os.path.abspath(db)), exist_ok=True)
    conn = sqlite3.connect(db, timeout=30)
    conn.executescript(_SCHEMA)
    return conn


def file_sha256(path):
    """SHA-256 файла (датасет-«отпечаток»); None для отсутствующего пути."""
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def init_run(db, run_id, context_mode, config, train_path=None, eval_path=None):
    """Записать паспорт прогона: коммит, хэши датасетов, конфиг."""
    conn = _connect(db)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, git_commit, context_mode,"
            " train_sha256, eval_sha256, config_json, status, started_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 'RUNNING', ?)",
            (run_id, git_commit(), context_mode,
             file_sha256(train_path), file_sha256(eval_path),
             json.dumps(config, sort_keys=True), time.time()))
        conn.commit()
    finally:
        conn.close()


def resume_run(db, run_id):
    """Вернуть существующий прогон в RUNNING при продолжении из чекпойнта."""
    conn = _connect(db)
    try:
        conn.execute("UPDATE runs SET status='RUNNING' WHERE run_id=?", (run_id,))
        conn.commit()
    finally:
        conn.close()


def log_step(db, run_id, step, train_bpb=None, val_bpb=None, val_se=None,
             bpb_indent=None, bpb_syntax=None, bpb_ident=None, windows_over_8=None,
             pre_norm_max=None, grad_norm_preclip=None, step_ms=None):
    """Пошаговая телеметрия (UPSERT: повторный eval на шаге перезаписывает)."""
    conn = _connect(db)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO metrics (run_id, step, train_bpb, val_bpb,"
            " val_se, bpb_indent, bpb_syntax, bpb_ident, windows_over_8,"
            " pre_norm_max, grad_norm_preclip, step_ms)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, step, train_bpb, val_bpb, val_se, bpb_indent, bpb_syntax,
             bpb_ident, windows_over_8, pre_norm_max, grad_norm_preclip, step_ms))
        conn.commit()
    finally:
        conn.close()


def log_windows(db, run_id, step, bpb_per_window):
    """Пооконные bpb на eval-шаге - основа точного парного A/B."""
    conn = _connect(db)
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO window_scores (run_id, step, window_idx, bpb)"
            " VALUES (?, ?, ?, ?)",
            [(run_id, step, i, float(b)) for i, b in enumerate(bpb_per_window)])
        conn.commit()
    finally:
        conn.close()


def set_best(db, run_id, step, val_bpb, ckpt_path):
    """Обновить лучший шаг/чекпойнт прогона."""
    conn = _connect(db)
    try:
        conn.execute(
            "UPDATE runs SET best_step=?, best_val_bpb=?, best_ckpt=?,"
            " status='BEST_SAVED' WHERE run_id=?",
            (step, val_bpb, ckpt_path, run_id))
        conn.commit()
    finally:
        conn.close()


def finish_run(db, run_id, status="DONE", vram_peak_mib=None, alloc_calls_max=None):
    conn = _connect(db)
    try:
        conn.execute(
            "UPDATE runs SET status=?, vram_peak_mib=COALESCE(?, vram_peak_mib),"
            " alloc_calls_max=COALESCE(?, alloc_calls_max) WHERE run_id=?",
            (status, vram_peak_mib, alloc_calls_max, run_id))
        conn.commit()
    finally:
        conn.close()


def _windows(conn, run_id, step):
    rows = conn.execute(
        "SELECT bpb FROM window_scores WHERE run_id=? AND step=? ORDER BY window_idx",
        (run_id, step)).fetchall()
    return [r[0] for r in rows]


def paired_gap(db, run_a, run_b, step):
    """Парная Δbpb (A-B) по общим окнам: (mean, se, n) или None без данных."""
    conn = _connect(db)
    try:
        a, b = _windows(conn, run_a, step), _windows(conn, run_b, step)
    finally:
        conn.close()
    n = min(len(a), len(b))
    if n < 2:
        return None
    d = [a[i] - b[i] for i in range(n)]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    return mean, math.sqrt(var / n), n


def compare_runs(db, run_a, run_b, step, threshold_sigma=2.0):
    """Таблица сравнения двух прогонов шага step с вердиктом SIGNIFICANT/NOISE."""
    conn = _connect(db)
    try:
        rows = {r[0]: r for r in conn.execute(
            "SELECT run_id, val_bpb, val_se, bpb_indent, bpb_syntax, bpb_ident"
            " FROM metrics WHERE step=? AND run_id IN (?, ?)", (step, run_a, run_b))}
    finally:
        conn.close()
    out = [f"step {step}:"]
    for rid in (run_a, run_b):
        r = rows.get(rid)
        if r is None:
            out.append(f"  {rid}: нет данных")
            continue
        _, vb, vse, bi, bs, bid = r
        out.append(f"  {rid}: val_bpb={vb} ± {vse}"
                   f" | indent={bi} syntax={bs} ident={bid}")
    g = paired_gap(db, run_a, run_b, step)
    if g is None:
        out.append("  парная Δbpb: нет пооконных данных")
        return "\n".join(out)
    mean, se, n = g
    verdict = "SIGNIFICANT" if abs(mean) > threshold_sigma * se else "NOISE"
    out.append(f"  парная Δbpb(A-B)={mean:+.4f} ± {se:.4f} (se, n={n})"
               f" | {threshold_sigma:.0f}·SE={threshold_sigma * se:.4f}"
               f" -> {verdict}")
    return "\n".join(out)
