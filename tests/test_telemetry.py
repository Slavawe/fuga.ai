"""Тесты fuga/telemetry.py: паспорт прогона, метрики, парный A/B по окнам."""
import hashlib

from fuga.telemetry import (compare_runs, finish_run, init_run, log_step,
                            log_windows, paired_gap, set_best)


def test_run_roundtrip(tmp_path):
    db = tmp_path / "exp.db"
    data = tmp_path / "train.bin"
    data.write_bytes(b"abc")
    init_run(db, "r1", "hourglass", {"L": 64, "seed": 0}, train_path=str(data))
    log_step(db, "r1", 0, val_bpb=8.0, val_se=0.3)
    log_step(db, "r1", 10, train_bpb=7.5, val_bpb=7.6, val_se=0.2, step_ms=650.0)
    set_best(db, "r1", 10, 7.6, "/tmp/r1_step10.fuga")
    finish_run(db, "r1", "DONE", vram_peak_mib=2132, alloc_calls_max=0)

    import sqlite3
    conn = sqlite3.connect(db)
    row = conn.execute(
        "SELECT git_commit, train_sha256, status, best_step, best_val_bpb,"
        " best_ckpt, vram_peak_mib FROM runs WHERE run_id='r1'").fetchone()
    n_metrics = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    conn.close()
    assert row[1] == hashlib.sha256(b"abc").hexdigest()
    # BEST_SAVED - промежуточный статус; завершённый прогон честно DONE
    assert row[2:] == ("DONE", 10, 7.6, "/tmp/r1_step10.fuga", 2132)
    assert n_metrics == 2


def test_log_step_upserts(tmp_path):
    db = tmp_path / "exp.db"
    init_run(db, "r1", "mamba", {})
    log_step(db, "r1", 5, val_bpb=7.0, val_se=0.4)
    log_step(db, "r1", 5, val_bpb=6.9, val_se=0.3)
    import sqlite3
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT val_bpb, val_se FROM metrics").fetchall()
    conn.close()
    assert rows == [(6.9, 0.3)]


def test_paired_gap_and_verdict(tmp_path):
    db = tmp_path / "exp.db"
    init_run(db, "a", "hourglass", {})
    init_run(db, "b", "hourglass", {})
    # b хуже a на ~0.02 в каждом окне - парная разность почти без дисперсии
    wa = [5.00 + 0.01 * i for i in range(16)]
    wb = [w + 0.02 + 0.001 * (i % 2) for i, w in enumerate(wa)]
    log_windows(db, "a", 100, wa)
    log_windows(db, "b", 100, wb)
    mean, se, n = paired_gap(db, "a", "b", 100)
    assert n == 16
    assert abs(mean + 0.0205) < 1e-9
    assert se < 0.001  # парность убирает разброс окон
    log_step(db, "a", 100, val_bpb=sum(wa) / 16, val_se=0.3)
    log_step(db, "b", 100, val_bpb=sum(wb) / 16, val_se=0.3)
    report = compare_runs(db, "a", "b", 100)
    assert "SIGNIFICANT" in report
    assert "NOISE" not in report


def test_paired_gap_needs_overlap(tmp_path):
    db = tmp_path / "exp.db"
    init_run(db, "a", "mamba", {})
    log_windows(db, "a", 10, [1.0, 2.0])
    assert paired_gap(db, "a", "missing", 10) is None
    assert paired_gap(db, "a", "a", 99) is None
