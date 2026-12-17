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


class Hourglass:
    """numpy-референс Hourglass-пирамиды 256 -> 64 -> 256."""

    def __init__(self, dim_byte=32, dim_mid=16, trunk_layers=2, seed=0,
                 chunking="fixed"):
        """chunking: 'fixed' - h_byte[::P] (P=4); 'spacebyte' - сегментные пулы
        по детерминированной маске разделителей (см. chunk_starts)."""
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
            up = np.repeat(h_trunk, P, axis=0) @ self.up_w + self.up_b
            up = up + self.phase[np.arange(L) % P]
        h_up = _causal_depthwise_conv(up, self.intra_w, self.intra_b) + h_byte
        logits = _rmsnorm(h_up, self.head_gain) @ self.head_w + self.head_b
        if return_stages:
            return {"h_byte": h_byte, "h_mid": h_mid, "h_up": h_up, "logits": logits}
        return logits
