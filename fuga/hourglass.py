"""Hourglass / MegaByte-пирамида 256 -> 64 -> 256: numpy-референс.

Вход x [256, dim_byte] - по одной байтовой "скрытой" строке на позицию окна.
Схема (L=256, P=4):

  Этап 1  h_byte [256, D_byte] = causal_depthwise_conv(x; k=4),
          h_byte[t] зависит только от x[t-3..t].
  Этап 2  h_mid [64, D_mid] = h_byte[4j] @ W_down + b_down, j=0..63 -
          свёртка каждых 4 позиций в один вектор (stride P),
          h_mid[j] зависит только от x[<=4j].
  Этап 2b trunk [64, D_mid] - trunk_layers причинных блоков
          RMSNorm -> gated depthwise conv (k=4) -> диагональный SSM-скан
          h_t = a*h_{t-1} + (1-a)*u_t -> out_proj, residual.
  Этап 3  h_up [256, D_byte] = intra_causal_conv(
              repeat(h_mid, P) @ W_up + b_up + phase[t % P]) + h_byte -
          фазовая добавка p=0..3 и внутричетвёрочная свёртка k=4 строго
          причинны, поэтому h_up[t] зависит только от x[<=t].
  Выход   logits [256, 256] = RMSNorm(h_up) @ W_head + b_head.

Все параметры - np.float64-массивы, инициализированные от
np.random.default_rng(seed): два экземпляра с одним seed идентичны.

Ограничение: это CPU-референс для проверки форм, причинности и
детерминизма. CUDA-арены здесь нет, MambaStack не используется: ствол на
длине 64 заменён минимальным причинным gated-conv + диагональным SSM.
Интеграция hourglass-режима в UnifiedStack (арена, backward, AdamW) -
отдельная задача.
"""
import numpy as np

L = 256  # длина окна
P = 4    # сжатие 256 -> 64


def _rmsnorm(x, gain, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gain


def chunk_starts(tokens, n_chunks, boundary=set(b'\n(){}:;')):
    """Начала чанков SpaceByte: детерминированные границы по разделителям.

    tokens - 1-D последовательность байтовых кодов окна. Чанк кончается на
    байтах из boundary; если границ в окне больше n_chunks, берутся первые
    n_chunks-1 (переполненный хвост сливается в последний чанк) - так число
    чанков всегда ровно n_chunks и статический буфер [B, n_chunks, D_mid]
    не меняется. Возвращает int-массив [n_chunks] (первая позиция каждого).
    """
    is_b = np.isin(tokens, np.fromiter(boundary, dtype=tokens.dtype,
                                      count=len(boundary)))
    # конец чанка - после разделителя: следующий байт начинает новый чанк
    ends = np.flatnonzero(is_b) + 1
    ends = ends[ends < len(tokens)]
    if len(ends) > n_chunks - 1:
        ends = ends[:n_chunks - 1]
    starts = np.concatenate([[0], ends]).astype(np.int64)
    # границ меньше, чем чанков: делим самый длинный сегмент пополам,
    # пока не заполним ровно n_chunks (статический буфер [B, n_chunks, D_mid])
    while len(starts) < n_chunks:
        ends_full = np.concatenate([starts[1:], [len(tokens)]])
        lens = ends_full - starts
        j = int(np.argmax(lens))
        if lens[j] < 2:
            break
        starts = np.sort(np.concatenate([starts, [starts[j] + lens[j] // 2]]))
    return starts


def _segment_bounds(starts, T):
    """(starts, ends) для сегментов; конец последнего - T."""
    return starts, np.concatenate([starts[1:], [T]])


def _segment_mean(x, starts):
    """Среднее x[start:end] по каждому сегменту -> [n_chunks, C]."""
    T = x.shape[0]
    starts, ends = _segment_bounds(starts, T)
    out = np.empty((len(starts), x.shape[1]), dtype=x.dtype)
    for j, (s, e) in enumerate(zip(starts, ends)):
        out[j] = x[s:e].mean(axis=0)
    return out


def _segment_repeat(h, starts, T):
    """h[j] размноженный на весь сегмент j -> [T, C] (причинно: только назад)."""
    starts, ends = _segment_bounds(starts, T)
    out = np.empty((T, h.shape[1]), dtype=h.dtype)
    for j, (s, e) in enumerate(zip(starts, ends)):
        out[s:e] = h[j]
    return out


def _causal_depthwise_conv(x, w, b):
    """out[t] = b + sum_i w[i] * x[t-i] (i < k); x [T, C_in], w [k, C_out]."""
    T, c_in = x.shape
    k, C = w.shape
    xp = np.concatenate([np.zeros((k - 1, c_in), dtype=x.dtype), x], axis=0)
    out = np.broadcast_to(b, (T, C)).copy()
    for i in range(k):
        out += w[i] * xp[k - 1 - i:k - 1 - i + T]
    return out


K_SLOTS = 24  # слотов J-буфера по умолчанию
K_TOP = 8     # сколько из них активны (Top-K конкуренция)


class JSpaceHub:
    """J-Space Broadcast Hub узкого места: alpha >= 0, Top-K, FiLM-broadcast.

    h [M, Dm] -> alpha = TopK(ReLU(h·U + b)) [M, K] -> j = alpha·U^T [M, Dm]
    -> h_out = h·(1 + tanh(j·W_g + b_g)) + (j·W_b + b_b).
    Штраф когерентности давит переиспользование одного направления разными
    слотами; JEPA-голова линейно предсказывает латент следующей позиции.
    """

    def __init__(self, dim, slots=K_SLOTS, topk=K_TOP, seed=0, lambda_coh=0.02,
                 lambda_cos=0.1):
        if not 0 < topk <= slots:
            raise ValueError(f"topk: нужен 0 < topk <= slots, есть {topk}, {slots}")
        rng = np.random.default_rng(seed)
        d = self.dim = int(dim)
        self.slots = int(slots)
        self.topk = int(topk)
        self.lambda_coh = float(lambda_coh)
        self.lambda_cos = float(lambda_cos)
        self.U = rng.standard_normal((d, self.slots)) / np.sqrt(d)
        self.b = np.zeros(self.slots)
        self.W_g = rng.standard_normal((d, d)) / np.sqrt(d)
        self.b_g = np.zeros(d)
        self.W_b = rng.standard_normal((d, d)) / np.sqrt(d)
        self.b_b = np.zeros(d)
        self.W_pred = 0.5 * np.eye(d)
        self.alpha = np.zeros((0, self.slots))
        self.j = np.zeros((0, d))
        self._h = self._z = self._mask = None

    def encode(self, h):
        """h [M, Dm] -> alpha [M, K]: ReLU (неотрицательный конус) + Top-K."""
        a = np.maximum(h @ self.U + self.b, 0.0)
        if self.topk < self.slots:
            # Top-K конкуренция: порог - topk-е наибольшее значение строки
            thr = np.sort(a, axis=-1)[:, -self.topk][:, None]
            a = np.where(a >= thr, a, 0.0)
        return a

    def forward(self, h):
        """h [M, Dm] -> h с FiLM-модуляцией от J-вектора; копит alpha/j."""
        z = h @ self.U + self.b
        a = np.maximum(z, 0.0)
        if self.topk < self.slots:
            # точный Top-K по индексам: порог >= при ничьих держал бы больше K
            idx = np.argsort(-a, axis=-1, kind="stable")[:, :self.topk]
            mask = np.zeros_like(a, dtype=bool)
            np.put_along_axis(mask, idx, True, axis=-1)
            a = np.where(mask, a, 0.0)
        else:
            mask = np.ones_like(a, dtype=bool)
        j = a @ self.U.T
        self.alpha, self.j = a, j
        self._h, self._z, self._mask = h, z, mask
        return h * (1.0 + np.tanh(j @ self.W_g + self.b_g)) + (j @ self.W_b + self.b_b)

    def backward(self, d_out):
        """d_out [M, Dm] = dL/d(h_out) -> (d_h, grads по параметрам хаба)."""
        tanh_g = np.tanh(self.j @ self.W_g + self.b_g)
        d_pre_g = d_out * self._h * (1.0 - tanh_g * tanh_g)
        d_j = d_out @ self.W_b.T + d_pre_g @ self.W_g.T
        grads = {"W_g": self.j.T @ d_pre_g, "b_g": d_pre_g.sum(0),
                 "W_b": self.j.T @ d_out, "b_b": d_out.sum(0)}
        d_h = d_out * (1.0 + tanh_g)
        d_z = (d_j @ self.U) * self._mask * (self._z > 0.0)  # ReLU + Top-K маска
        grads["U"] = d_j.T @ self.alpha + self._h.T @ d_z
        grads["b"] = d_z.sum(0)
        return d_h + d_z @ self.U.T, grads

    def coherence_penalty(self):
        """lambda_coh · Σ_{i≠k} mean_m(alpha_mi alpha_mk) (u_i·u_k)^2 >= 0."""
        g = self.U.T @ self.U - np.eye(self.slots)  # косинусы базисов без диагонали
        pair = (self.alpha.T @ self.alpha) / max(len(self.alpha), 1)
        return self.lambda_coh * float(np.sum(pair * g * g))

    def jepa_loss(self):
        """lambda_cos · mean_t (1 - cos(W_pred·j_t, j_{t+1})) - цель планирования.

        Будущий латент участвует только в лоссе, не в forward-выходе (причинность).
        """
        if len(self.j) < 2:
            return 0.0
        pred = self.j[:-1] @ self.W_pred.T
        tgt = self.j[1:]
        num = np.sum(pred * tgt, axis=-1)
        den = (np.linalg.norm(pred, axis=-1) * np.linalg.norm(tgt, axis=-1) + 1e-12)
        return self.lambda_cos * float(np.mean(1.0 - num / den))


class Hourglass:
    """numpy-референс Hourglass-пирамиды 256 -> 64 -> 256."""

    def __init__(self, dim_byte=32, dim_mid=16, trunk_layers=2, seed=0,
                 chunking="fixed", jspace=False, j_slots=K_SLOTS, j_topk=K_TOP):
        """chunking: 'fixed' - h_byte[::P] (P=4); 'spacebyte' - сегментные пулы
        по детерминированной маске разделителей (см. chunk_starts).
        jspace=True - J-Space Broadcast Hub в узком месте (после ствола)."""
        self.dim_byte = int(dim_byte)
        self.dim_mid = int(dim_mid)
        self.trunk_layers = int(trunk_layers)
        if chunking not in ("fixed", "spacebyte"):
            raise ValueError(f"chunking: {chunking!r} (ожидается fixed|spacebyte)")
        self.chunking = chunking
        if self.dim_byte <= 0 or self.dim_mid <= 0 or self.trunk_layers < 0:
            raise ValueError(
                f"dims: нужны dim_byte>0, dim_mid>0, trunk_layers>=0; есть "
                f"{dim_byte}, {dim_mid}, {trunk_layers}")
        rng = np.random.default_rng(seed)

        def param(*shape, scale):
            return (rng.standard_normal(shape) * scale).astype(np.float64)

        db, dm = self.dim_byte, self.dim_mid
        self.conv_byte_w = param(P, db, scale=0.5)
        self.conv_byte_b = np.zeros(db)
        self.down_w = param(db, dm, scale=1.0 / np.sqrt(db))
        self.down_b = np.zeros(dm)
        self.phase = param(P, db, scale=0.02)
        self.up_w = param(dm, db, scale=1.0 / np.sqrt(dm))
        self.up_b = np.zeros(db)
        self.intra_w = param(P, db, scale=0.5)
        self.intra_b = np.zeros(db)
        self.head_gain = np.ones(db)
        self.head_w = param(db, 256, scale=1.0 / np.sqrt(db))
        self.head_b = np.zeros(256)
        self.jspace = JSpaceHub(dm, j_slots, j_topk, seed=seed + 1) if jspace else None
        self.trunk = []
        for _ in range(self.trunk_layers):
            self.trunk.append({
                "norm": np.ones(dm),
                "conv_w": param(P, dm, scale=0.5),
                "conv_b": np.zeros(dm),
                "gate_w": param(P, dm, scale=0.5),
                "gate_b": np.zeros(dm),
                # sigmoid(3) ~ 0.95: медленное затухание состояния на 64 шагах
                "a_logit": 3.0 + 0.1 * rng.standard_normal(dm),
                "out_w": param(dm, dm, scale=1.0 / np.sqrt(dm)),
            })

    def _trunk_block(self, x, p):
        """Причинный блок на длине 64: norm -> gated conv -> SSM-скан -> residual."""
        v = _rmsnorm(x, p["norm"])
        u = _causal_depthwise_conv(v, p["conv_w"], p["conv_b"])
        gate = _causal_depthwise_conv(v, p["gate_w"], p["gate_b"])
        u = u * (1.0 / (1.0 + np.exp(-gate)))
        a = 1.0 / (1.0 + np.exp(-p["a_logit"]))
        h = np.zeros_like(u[0])
        ys = np.empty_like(u)
        for t in range(u.shape[0]):
            h = a * h + (1.0 - a) * u[t]
            ys[t] = h
        return x + ys @ p["out_w"]

    def forward(self, x, tokens=None, return_stages=False):
        """x [L, dim_byte] -> logits [L, 256]; return_stages=True -> dict этапов.

        tokens [L] - байтовые коды окна; обязательны при chunking='spacebyte'.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (L, self.dim_byte):
            raise ValueError(f"x: нужен [{L}, {self.dim_byte}], есть {x.shape}")

        h_byte = _causal_depthwise_conv(x, self.conv_byte_w, self.conv_byte_b)
        if self.chunking == "spacebyte":
            if tokens is None:
                raise ValueError("spacebyte: нужен tokens (байтовые коды окна)")
            starts = chunk_starts(np.asarray(tokens), L // P)
            h_mid = _segment_mean(h_byte, starts) @ self.down_w + self.down_b
            h_trunk = h_mid
            for p in self.trunk:
                h_trunk = self._trunk_block(h_trunk, p)
            if self.jspace is not None:
                h_trunk = self.jspace.forward(h_trunk)
            # сводка чанка j отдаётся только чанку j+1: среднее по чанку
            # включает его конец, поэтому без сдвига утекло бы будущее
            h_shift = np.concatenate([np.zeros_like(h_trunk[:1]), h_trunk[:-1]])
            up = _segment_repeat(h_shift, starts, L) @ self.up_w + self.up_b
            up = up + self.phase[np.arange(L) % P]
        else:
            h_mid = h_byte[::P] @ self.down_w + self.down_b
            h_trunk = h_mid
            for p in self.trunk:
                h_trunk = self._trunk_block(h_trunk, p)
            if self.jspace is not None:
                h_trunk = self.jspace.forward(h_trunk)
            up = np.repeat(h_trunk, P, axis=0) @ self.up_w + self.up_b
            up = up + self.phase[np.arange(L) % P]
        h_up = _causal_depthwise_conv(up, self.intra_w, self.intra_b) + h_byte
        logits = _rmsnorm(h_up, self.head_gain) @ self.head_w + self.head_b
        if return_stages:
            return {"h_byte": h_byte, "h_mid": h_mid, "h_up": h_up, "logits": logits}
        return logits
