"""E2E единого стека: VSA -> W_vsa_proj -> MambaStack (looped) -> KAN+OWM.

H-JEPA вынесен в fuga/jepa_world.py и в байтовом шаге не участвует - его
контракт проверяется отдельным тестом JepaWorldModule.

Запуск: .venv/bin/python -m pytest tests/test_unified_stack_e2e.py -q
Тест держит одну CUDA-арену на процесс (fuga_cuda_init глобален), поэтому все
проверки идут на module-scoped фикстуре последовательно.
"""
import hashlib
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fuga.hnet_chunker import HNetChunker  # noqa: E402
from fuga.unified_stack import UnifiedStack  # noqa: E402

L = 64
N_WINDOWS = 48
VRAM_LIMIT_MIB = 4608  # 4.5 ГиБ


def _corpus():
    path = os.path.join(ROOT, "data", "train_mix.bin")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    # детерминированный запасной корпус, если data/train_mix.bin нет
    return bytes(((i * 1103515245 + 12345) >> 16) & 0xFF for i in range(1 << 16))


def _windows(n):
    """n невырожденных окон (>=8 разных байтов) и следующий байт как target."""
    data = _corpus()
    out, pos = [], 1024
    while len(out) < n:
        if pos + L + 1 > len(data):
            pos = 0
        w = data[pos:pos + L]
        t = data[pos + L]
        if len(w) == L and len(set(w)) >= 8:
            out.append((w, t))
        pos += L
    return out


def _vram_mib():
    """Память этого процесса на GPU по nvidia-smi (None, если недоступно)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and int(parts[0]) == os.getpid():
            return int(parts[1])
    return None


def _digest(*bufs):
    h = hashlib.sha256()
    for b in bufs:
        h.update(b.tobytes() if hasattr(b, "tobytes") else bytes(b))
    return h.hexdigest()


@pytest.fixture(scope="module")
def us():
    # одна CUDA-арена на процесс: loop_steps=2 и H-Net проверяются здесь же
    return UnifiedStack(seed=0, layers=6, L=L, hybrid_every=1, loop_steps=2,
                        hnet=True)


def test_e2e_vsa_mamba_kan_owm(us):
    hj_before = _digest(us.ws.hj_bw, us.ws.hj_off)
    losses, bpb, rows = [], [], []
    for w, t in _windows(N_WINDOWS):
        m = us.step(w, t)
        rows.append(m)
        losses.append(m["byte_loss"])
        bpb.append(m["bpb"])

    hj_after = _digest(us.ws.hj_bw, us.ws.hj_off)
    first = sum(losses[:10]) / 10
    last = sum(losses[-10:]) / 10
    vram = _vram_mib()
    ratios = np.array([r["loop_norm_ratio"] for r in rows])
    print(f"\nbyte_loss: first10 {first:.4f} -> last10 {last:.4f}; "
          f"bpb {sum(bpb[:10]) / 10:.4f} -> {sum(bpb[-10:]) / 10:.4f}")
    print(f"vsa_nnz min {min(r['vsa_nnz'] for r in rows)}, "
          f"grad_norm_vsa_proj min {min(r['grad_norm_vsa_proj'] for r in rows):.3e}, "
          f"grad_norm_mamba min {min(r['grad_norm_mamba'] for r in rows):.3e}, "
          f"grad_norm_loop_emb min {min(r['grad_norm_loop_emb'] for r in rows):.3e}")
    print(f"loop_norm_ratio mean {ratios.mean(axis=0)}, "
          f"owm_delta_norm min {min(r['owm_delta_norm'] for r in rows):.3e}, "
          f"alloc_calls max {max(r['alloc_calls'] for r in rows)}, "
          f"VRAM {vram} MiB")

    # VSA не пустая и адаптер получает градиент
    assert all(r["vsa_nnz"] > 0 for r in rows), "VSA-гипервектор пуст"
    assert all(r["grad_norm_vsa_proj"] > 0 for r in rows), "нет градиента W_vsa_proj"
    # H-JEPA вынесен из байтового шага (fuga/jepa_world.py): шаг его не трогает
    assert hj_before == hj_after, "байтовый шаг изменил состояние H-JEPA"
    # петля по стеку: loop_step_emb получает градиент, нормы стабилизированы
    assert us.loop_steps == 2
    assert all(r["grad_norm_loop_emb"] > 0 for r in rows), "нет градиента loop_step_emb"
    assert ratios.shape == (len(rows), us.loop_steps) and np.all(np.isfinite(ratios))
    # post-RMSNorm после обновления: loop_norm_ratio ~ 1.0 и k2/k1 ~ 1.0
    assert np.allclose(ratios, 1.0, atol=1e-3), ratios.mean(axis=0)
    # pre_norm_ratio - амплитуда остатка ДО post-RMSNorm: не единица по построению,
    # но конечная и положительная на каждой итерации (диагностика сохранена)
    pre = np.array([r["loop_pre_norm_ratio"] for r in rows])
    assert pre.shape == (len(rows), us.loop_steps) and np.all(np.isfinite(pre)), pre
    assert np.all(pre > 0.0), pre
    # гейт beta_k держит pre_norm_ratio в 0.20..0.50 (раньше было 500+)
    assert np.all((pre >= 0.20) & (pre <= 0.50)), pre
    # H-Net: чанкер упаковал последовательность в <= L чанков, голова получила
    # смешанный выход; alloc_calls остаётся 0 (буферы host, предвыделены)
    assert all(r["chunk_count"] <= us.L for r in rows)
    assert all(0.0 < r["chunk_ratio"] <= 1.0 for r in rows)
    assert all(np.isfinite(r["boundary_ratio"]) for r in rows)
    assert all(np.isfinite(r["hnet_ratio_loss"]) for r in rows)
    # KAN+OWM: p_owm в hc_step не обучается; его меняет только hc_consolidate,
    # который step() вызывает раз в consolidate_every=32 шагов. Поэтому дельта
    # ненулевая ровно на консолидированных шагах и ровно 0 на остальных.
    consolidated = [r for r in rows if r["owm_consolidated"]]
    assert consolidated, "ни одной OWM-консолидации за 48 шагов (K=32)"
    assert all(r["owm_delta_norm"] > 0.0 for r in consolidated), \
        [r["owm_delta_norm"] for r in consolidated]
    assert all(r["owm_delta_norm"] == 0.0 for r in rows if not r["owm_consolidated"]), \
        [r["owm_delta_norm"] for r in rows if not r["owm_consolidated"]][:3]
    # hc_off - индексы элементов float32, а не байты: блок OWM читается по элементу
    io = np.frombuffer(us.ws.hc_io, dtype=np.float32)
    p_owm = us.ws.hc_off["p_owm"]
    assert np.array_equal(us._hc_block("p_owm"),
                          io[p_owm:p_owm + us.dim * us.dim]), \
        "owm_delta_norm читает hc_io со сдвигом в байтах, а не в элементах"
    # в шаге нет cudaMalloc
    assert us.metrics["alloc_calls"] == 0, us.metrics["alloc_calls"]
    # пиковая VRAM < 4.5 ГиБ
    if vram is not None:
        assert vram < VRAM_LIMIT_MIB, f"VRAM {vram} MiB >= {VRAM_LIMIT_MIB}"
    else:
        pytest.skip("nvidia-smi недоступен: VRAM не измерен")
    # обучение снижает byte_loss/bpb
    assert last < first, f"byte_loss не снизился: {first:.4f} -> {last:.4f}"
    assert sum(bpb[-10:]) / 10 < sum(bpb[:10]) / 10


def test_jepa_world_module(us):
    """JepaWorldModule: predict/learn меняет H-JEPA, но не веса MambaStack."""
    import array
    n_w = 2 * us.stack.di * us.dim
    w_digest = _digest(us._pull(us.stack.off["l0_w_in"], n_w))
    hj_before = _digest(us.ws.hj_bw, us.ws.hj_off)
    sdrs = [us._encode_prefixes(w)[2] for w, _ in _windows(10)]
    preds = [us.jepa.observe(s) for s in sdrs]
    hj_after = _digest(us.ws.hj_bw, us.ws.hj_off)
    print(f"\nJEPA: traj={len(us.jepa.traj)} skips={us.jepa.skips} "
          f"pred_words={len(preds[-1])} loss={us.jepa.last_loss:.4f}")
    assert hj_before != hj_after, "H-JEPA не изменил состояние"
    assert _digest(us._pull(us.stack.off["l0_w_in"], n_w)) == w_digest, \
        "H-JEPA изменил веса MambaStack"
    assert len(us.jepa.traj) == us.jepa.traj_max, len(us.jepa.traj)
    # вырожденная пара (тот же SDR подряд) пропускает learn и считается в skips
    skips = us.jepa.skips
    us.jepa.observe(sdrs[-1])
    assert us.jepa.skips == skips + 1, us.jepa.skips
    us.jepa.reset()
    assert us.jepa.traj == [] and not any(us.jepa.pred)


def test_checkpoint_equivalence(us, tmp_path):
    wins = _windows(24)
    path = str(tmp_path / "unified.ckpt")

    # N шагов, чекпойнт
    for w, t in wins[:10]:
        us.step(w, t)
    # W_kd и его моменты сериализуются в тех же секциях v2: возмущаем состояние,
    # чтобы проверка load не была тривиальной (I == I).
    us._kd_w[0, 0] += 0.5
    us._kd_m[1, 1] = 0.25
    us._kd_v[2, 2] = 0.125
    us._kd_t = 3
    kd_before = (_digest(us._kd_w, us._kd_m, us._kd_v), us._kd_t)
    # loop_step_emb и его моменты - тоже секции v2
    us._loop_emb[0, 0] += 0.5
    us._loop_emb_m[0, 1] = 0.25
    us._loop_emb_v[0, 2] = 0.125
    us._loop_t = 3
    loop_before = (_digest(us._loop_emb, us._loop_emb_m, us._loop_emb_v), us._loop_t)
    # beta_k и его моменты Adam - тоже секции v2
    us._loop_beta[0] += 0.1
    us._loop_beta_m[0] = 0.25
    us._loop_beta_v[0] = 0.125
    us._loop_beta_t = 3
    beta_before = (_digest(us._loop_beta, us._loop_beta_m, us._loop_beta_v),
                   us._loop_beta_t)
    # H-Net-веса и моменты Adam - тоже секции v2
    us.hnet.w_q[0, 0] += 0.5
    us.hnet.w_k[1, 1] -= 0.25
    us.hnet._mq[1, 1] = 0.25
    us.hnet._vk[2, 2] = 0.125
    us.hnet._t = 3
    hnet_before = (_digest(us.hnet.w_q, us.hnet.w_k, us.hnet._mq, us.hnet._vq,
                           us.hnet._mk, us.hnet._vk), us.hnet._t)
    # boundary_bias и его моменты Adam - тоже секции v2
    us.hnet.boundary_bias += 0.05
    us.hnet._mb = 0.25
    us.hnet._vb = 0.125
    us.hnet._tb = 3
    bias_before = (_digest(np.array([us.hnet.boundary_bias]),
                           np.array([us.hnet._mb]), np.array([us.hnet._vb])),
                   us.hnet._tb)
    probe_before = us.probe()
    us.save_checkpoint(path)
    us.load_checkpoint(path)
    assert us.probe() == probe_before, "probe после load не совпал побитово"
    kd_after = (_digest(us._kd_w, us._kd_m, us._kd_v), us._kd_t)
    assert kd_after == kd_before, "W_kd/моменты/kd_t не восстановились из чекпойнта"
    loop_after = (_digest(us._loop_emb, us._loop_emb_m, us._loop_emb_v), us._loop_t)
    assert loop_after == loop_before, \
        "loop_step_emb/моменты/loop_t не восстановились из чекпойнта"
    beta_after = (_digest(us._loop_beta, us._loop_beta_m, us._loop_beta_v),
                  us._loop_beta_t)
    assert beta_after == beta_before, "beta_k/моменты/beta_t не восстановились"
    hnet_after = (_digest(us.hnet.w_q, us.hnet.w_k, us.hnet._mq, us.hnet._vq,
                          us.hnet._mk, us.hnet._vk), us.hnet._t)
    assert hnet_after == hnet_before, "H-Net-веса/моменты/hnet_t не восстановились"
    bias_after = (_digest(np.array([us.hnet.boundary_bias]),
                          np.array([us.hnet._mb]), np.array([us.hnet._vb])),
                  us.hnet._tb)
    assert bias_after == bias_before, \
        "boundary_bias/моменты/hnet_tb не восстановились из чекпойнта"

    # M шагов после чекпойнта
    a = [us.step(w, t)["byte_loss"] for w, t in wins[10:14]]
    # reload -> те же M шагов
    us.load_checkpoint(path)
    b = [us.step(w, t)["byte_loss"] for w, t in wins[10:14]]
    diffs = [abs(x - y) for x, y in zip(a, b)]
    print(f"\nN+save+load+M vs N+M: A={a}\n                       B={b}\n"
          f"max|diff|={max(diffs):.3e}")
    # точное побитовое равенство недостижимо: atomicAdd в CUDA-backward
    # (порядок суммирования плавающий), поэтому шаги сравниваются с допуском,
    # а состояние после load сверено пробником побитово выше.
    assert max(diffs) < 1e-3, diffs


def test_cos_gradient_finite_difference():
    """d/dx косинусного лосса после RMSNorm сверяется с конечными разностями f64."""
    rng = np.random.default_rng(0)
    m, d = 3, 16
    x = rng.standard_normal((m, d))
    tv = rng.standard_normal((m, d))
    _, dx = UnifiedStack._rmsnorm_cos_loss(x, tv)
    eps = 1e-6
    num = np.zeros_like(x)
    for i in range(m):
        for j in range(d):
            xp = x.copy()
            xp[i, j] += eps
            xm = x.copy()
            xm[i, j] -= eps
            lp, _ = UnifiedStack._rmsnorm_cos_loss(xp, tv)
            lm, _ = UnifiedStack._rmsnorm_cos_loss(xm, tv)
            num[i, j] = (lp - lm) / (2 * eps)
    max_err = float(np.max(np.abs(dx - num)))
    print(f"\ncos gradient max_err={max_err:.3e}")
    assert max_err < 1e-5, max_err


def test_rmsnorm_rows_gradient_finite_difference():
    """backward построчного RMSNorm (петля) сверяется с конечными разностями f64."""
    rng = np.random.default_rng(0)
    m, d = 3, 16
    x = rng.standard_normal((m, d))
    dy = rng.standard_normal((m, d))
    _, cache = UnifiedStack._rmsnorm_rows(x)
    dx = UnifiedStack._rmsnorm_rows_backward(dy, cache)
    eps = 1e-6
    num = np.zeros_like(x)
    for i in range(m):
        for j in range(d):
            xp, xm = x.copy(), x.copy()
            xp[i, j] += eps
            xm[i, j] -= eps
            yp, _ = UnifiedStack._rmsnorm_rows(xp)
            ym, _ = UnifiedStack._rmsnorm_rows(xm)
            num[i, j] = (np.sum(yp * dy) - np.sum(ym * dy)) / (2 * eps)
    max_err = float(np.max(np.abs(dx - num)))
    print(f"\nrmsnorm rows gradient max_err={max_err:.3e}")
    assert max_err < 1e-5, max_err


def test_kd_projector_gradient_finite_difference():
    """d/dW_kd и d/dx косинусного лосса через проектор сверяются с FD f64."""
    rng = np.random.default_rng(0)
    m, d = 3, 16
    x = rng.standard_normal((m, d))
    tv = rng.standard_normal((m, d))
    w = np.eye(d) + 0.1 * rng.standard_normal((d, d))
    _, dx, dw = UnifiedStack._rmsnorm_cos_loss_wkd(x, tv, w)
    eps = 1e-6
    num_w = np.zeros_like(w)
    for i in range(d):
        for j in range(d):
            wp = w.copy()
            wp[i, j] += eps
            wm = w.copy()
            wm[i, j] -= eps
            lp, _, _ = UnifiedStack._rmsnorm_cos_loss_wkd(x, tv, wp)
            lm, _, _ = UnifiedStack._rmsnorm_cos_loss_wkd(x, tv, wm)
            num_w[i, j] = (lp - lm) / (2 * eps)
    num_x = np.zeros_like(x)
    for i in range(m):
        for j in range(d):
            xp = x.copy()
            xp[i, j] += eps
            xm = x.copy()
            xm[i, j] -= eps
            lp, _, _ = UnifiedStack._rmsnorm_cos_loss_wkd(xp, tv, w)
            lm, _, _ = UnifiedStack._rmsnorm_cos_loss_wkd(xm, tv, w)
            num_x[i, j] = (lp - lm) / (2 * eps)
    max_err_w = float(np.max(np.abs(dw - num_w)))
    max_err_x = float(np.max(np.abs(dx - num_x)))
    print(f"\nkd projector gradient max_err W={max_err_w:.3e} x={max_err_x:.3e}")
    assert max_err_w < 1e-5, max_err_w
    assert max_err_x < 1e-5, max_err_x


def test_loop_gradient_finite_difference():
    """backward через стабилизированный цикл (RMSNorm дельты и остатка) vs FD f64.

    Стек подменён линейным отображением W (f64), поэтому проверяется именно
    математика петли: pre-RMSNorm -> +emb -> стек -> RMSNorm дельты ->
    x + beta_k*delta -> post-RMSNorm. UnifiedStack создаётся через
    object.__new__: CUDA-арена не нужна.
    """
    rng = np.random.default_rng(0)
    Lc, D, K = 6, 8, 2
    us = object.__new__(UnifiedStack)
    us.L, us.dim, us.loop_steps = Lc, D, K
    us._loop_emb = rng.standard_normal((K, D))
    us._loop_demb = np.zeros((K, D))
    us._loop_beta = np.array([0.25, 0.4])
    us._loop_dbeta = np.zeros(K)
    us._loop_grad_off = {}
    W = rng.standard_normal((D, D))
    us._stack_forward = lambda h: h @ W          # noqa: E731 - f64 без ABI-каста
    us._stack_backward = lambda d: d @ W.T       # noqa: E731
    x = rng.standard_normal((Lc, D))
    G = rng.standard_normal((Lc, D))
    us._loop_forward(x)
    dx = us._loop_backward(G)
    eps = 1e-5
    num = np.zeros_like(x)
    for i in range(Lc):
        for j in range(D):
            xp, xm = x.copy(), x.copy()
            xp[i, j] += eps
            xm[i, j] -= eps
            fp = float(np.sum(us._loop_forward(xp) * G))
            fm = float(np.sum(us._loop_forward(xm) * G))
            num[i, j] = (fp - fm) / (2 * eps)
    max_err = float(np.max(np.abs(dx - num)))
    print(f"\nloop gradient (K={K}) max_err={max_err:.3e}")
    assert max_err < 1e-6, max_err
    # beta_k получает градиент, совпадающий с FD по beta
    dbeta = us._loop_dbeta.copy()
    num_b = np.zeros(K)
    for k in range(K):
        saved = float(us._loop_beta[k])
        us._loop_beta[k] = saved + eps
        fp = float(np.sum(us._loop_forward(x) * G))
        us._loop_beta[k] = saved - eps
        fm = float(np.sum(us._loop_forward(x) * G))
        us._loop_beta[k] = saved
        num_b[k] = (fp - fm) / (2 * eps)
    max_err_b = float(np.max(np.abs(dbeta - num_b)))
    print(f"loop beta gradient max_err={max_err_b:.3e}")
    assert max_err_b < 1e-6, max_err_b


def test_hnet_chunker_buffers_and_packing():
    """H-Net: буферы M_max=L не пересоздаются, упаковка чанков верна, p_0=1."""
    rng = np.random.default_rng(0)
    D, Lc = 8, 6
    hn = HNetChunker(D, Lc, seed=0, ratio_lambda=0.5)
    x = rng.standard_normal((Lc, D)).astype(np.float32)
    names = ("chunk_buf", "chunk_mask", "_out", "_dx", "_p", "_cid", "_chunk_cnt")
    ptrs = {n: getattr(hn, n).__array_interface__["data"][0] for n in names}
    shapes = {n: getattr(hn, n).shape for n in names}

    out, p = hn.forward(x)
    hn.backward(np.ones_like(out))

    for n in names:  # никакой реаллокации: те же адреса и формы
        assert getattr(hn, n).__array_interface__["data"][0] == ptrs[n], n
        assert getattr(hn, n).shape == shapes[n], n
    assert hn.chunk_buf.shape == (hn.M_max, D) == (Lc, D)

    M = hn.chunk_count
    assert 1 <= M <= Lc
    assert M == 1 + int(hn._b[1:].sum()), M
    assert p[0] == 1.0 and np.all((p >= 0.0) & (p <= 1.0))
    assert np.all(hn.chunk_mask[:M] == 1.0) and np.all(hn.chunk_mask[M:] == 0.0)
    for c in range(M):  # chunk_buf[c] - среднее токенов своего чанка
        sel = hn._cid == c
        assert sel.any(), c
        assert np.allclose(hn.chunk_buf[c], x[sel].mean(axis=0), atol=1e-6), c
    # ratio loss = lambda * (M/L - 0.25)^2: цель - доля чанков, а не mean(p)
    assert abs(hn.ratio_loss - 0.5 * (hn.chunk_ratio - 0.25) ** 2) < 1e-7


def test_hnet_chunker_gradient_finite_difference():
    """backward чанкера (STE) против FD в точках, где b_t не переключается."""
    rng = np.random.default_rng(0)
    D, Lc = 8, 6
    hn = HNetChunker(D, Lc, seed=0, ratio_lambda=0.0)
    # STE-градиент совпадает с FD, пока жёсткие b_t локально постоянны:
    # берём первый x с запасом от порога 0.5 (детерминированно по seed)
    for _ in range(100):
        x = rng.standard_normal((Lc, D)).astype(np.float32)
        _, p = hn.forward(x)
        if float(np.min(np.abs(p[1:] - 0.5))) > 0.05:
            break
    assert float(np.min(np.abs(p[1:] - 0.5))) > 0.05, p
    G = rng.standard_normal((Lc, D)).astype(np.float32)
    hn._dwq.fill(0.0)
    hn._dwk.fill(0.0)
    dx = hn.backward(G)
    eps = 1e-3
    num = np.zeros_like(x)
    for i in range(Lc):
        for j in range(D):
            xp, xm = x.copy(), x.copy()
            xp[i, j] += eps
            xm[i, j] -= eps
            # .copy(): forward возвращает один и тот же буфер _out
            fp = float(np.sum(hn.forward(xp)[0].copy() * G))
            fm = float(np.sum(hn.forward(xm)[0].copy() * G))
            num[i, j] = (fp - fm) / (2 * eps)
    max_err = float(np.max(np.abs(dx - num)))
    print(f"\nhnet chunker gradient max_err={max_err:.3e}")
    assert max_err < 5e-3, max_err
