"""H-Net: динамический байтовый чанкер на предвыделенных буферах.

Идея (H-Net, Hwang et al.): модель сама решает, где кончается «чанк» байтовой
последовательности. Boundary Predictor сравнивает очередной запрос q_t с ключом
предыдущей позиции k_{t-1}: p_t = clip(0.5 * (1 - cos(q_t, k_{t-1})) + b0, 0, 1),
p_0 = 1.0, b0 - обучаемое смещение (boundary_bias), калибруемое один раз на
первом окне бинарным поиском под стартовый chunk_ratio ~0.25.
p_t - вероятность границы; b_t = [p_t >= 0.5] - жёсткое решение с straight-
through estimator (в backward dL/dp = dL/db).

Chunker упаковывает токены в chunk_buf[M_max, D] (M_max = L) и chunk_mask[M_max]
без torch.nonzero и без реаллокаций: chunk id - префиксная сумма b_t, запись -
цикл по L с накоплением в заранее выделенные буферы.

Dechunker + Byte Skip: out_t = p_t * chunk_buf[c_t] + (1 - p_t) * x_t, т.е. на
позициях с высокой вероятностью границы остаётся сам токен, внутри чанка -
усреднённое представление чанка. Выход уходит в байтовую голову.

Ratio Loss: ratio_lambda * (M/L - 0.25)^2 - держит долю чанков около 25%
(mean(p) в лоссе не годится: при p<0.5 граница не ставится и M/L уходит к 1/L).
Плюс лёгкий L2 (weight_decay) на W_q, W_k в update().

Все буферы создаются в __init__; forward/backward пишут только в них (проверка
в тестах: адреса буферов не меняются).
"""
import math

import numpy as np

# Доля независимой компоненты в W_k: W_k = sqrt(1-mix^2) W_q + mix * B.
# mix=1 - W_k независим от W_q (M/L ~ 0.5), mix=0 - W_k = W_q (M/L ~ 1/L).
# 0.8 даёт старт около цели 0.25 и быструю сходимость ratio loss (замер offline).
INIT_MIX = 0.8


class HNetChunker:
    """Boundary Predictor + Chunker + Dechunker/Byte Skip на буферах [L, D]."""

    def __init__(self, dim, L, seed=0, ratio_lambda=0.2, init_mix=INIT_MIX):
        self.dim = int(dim)
        self.L = int(L)
        self.M_max = self.L
        self.ratio_lambda = float(ratio_lambda)
        rng = np.random.default_rng(seed + 12345)

        # обучаемые W_q, W_k [D, D] и моменты Adam
        a = (rng.standard_normal((dim, dim)) / np.sqrt(dim)).astype(np.float32)
        b = (rng.standard_normal((dim, dim)) / np.sqrt(dim)).astype(np.float32)
        c = math.sqrt(1.0 - init_mix * init_mix)
        self.w_q = a
        self.w_k = (c * a + init_mix * b).astype(np.float32)
        self._mq = np.zeros_like(self.w_q)
        self._vq = np.zeros_like(self.w_q)
        self._mk = np.zeros_like(self.w_k)
        self._vk = np.zeros_like(self.w_k)
        self._t = 0

        # boundary_bias b0: p_t = clip(0.5*(1-cos_t) + b0, 0, 1), p_0 = 1.
        # Обучается Adam; калибруется один раз на первом окне (calibrate).
        self.boundary_bias = np.float64(0.0)
        self._dbias = np.float64(0.0)
        self._mb = np.float64(0.0)
        self._vb = np.float64(0.0)
        self._tb = 0
        self._calibrated = False

        # --- предвыделенные буферы (в forward/backward не пересоздаются) ---
        self._q = np.empty((self.L, dim), dtype=np.float32)
        self._k = np.empty((self.L, dim), dtype=np.float32)
        self._na = np.empty(self.L, dtype=np.float64)   # |q_t|
        self._nb = np.empty(self.L, dtype=np.float64)   # |k_t|
        self._cos = np.empty(self.L, dtype=np.float64)
        self._p = np.empty(self.L, dtype=np.float32)
        self._kmask = np.empty(self.L, dtype=np.float64)  # 1: p не клипнут
        self._b = np.empty(self.L, dtype=np.float32)    # жёсткие b_t (STE forward)
        self._cid = np.empty(self.L, dtype=np.int64)    # id чанка на позицию
        self.chunk_buf = np.empty((self.M_max, dim), dtype=np.float32)
        self.chunk_mask = np.empty(self.M_max, dtype=np.float32)
        self._chunk_cnt = np.empty(self.M_max, dtype=np.float32)
        self._out = np.empty((self.L, dim), dtype=np.float32)
        self._dx = np.empty((self.L, dim), dtype=np.float32)
        self._dq = np.empty((self.L, dim), dtype=np.float32)
        self._dk = np.empty((self.L, dim), dtype=np.float32)
        self._dchunk = np.empty((self.M_max, dim), dtype=np.float32)
        self._dp = np.empty(self.L, dtype=np.float32)
        self._dwq = np.zeros((dim, dim), dtype=np.float32)
        self._dwk = np.zeros((dim, dim), dtype=np.float32)
        self._dw_tmp = np.empty((dim, dim), dtype=np.float32)
        self._tmp = np.empty((dim, dim), dtype=np.float32)
        self._tmp_x = np.empty((self.L, dim), dtype=np.float32)
        self._x = None

        # наблюдаемые значения последнего шага
        self.chunk_count = self.L
        self.chunk_ratio = 1.0        # M / L
        self.boundary_ratio = 1.0     # mean(p)
        self.ratio_loss = 0.0

    # --- forward --------------------------------------------------------
    def forward(self, x):
        """x [L, D] -> (out [L, D], p [L]); на первом вызове калибрует b0."""
        if not self._calibrated:
            self.calibrate(x)
        return self._forward(x)

    def calibrate(self, x, target_ratio=0.25):
        """Однократная калибровка boundary_bias бинарным поиском по первому окну.

        M(b0) (число чанков) монотонно не убывает по b0, поэтому ищем наименьший
        b0 с M >= round(target_ratio*L): в этой точке стартовый chunk_ratio
        попадает в target_ratio +- 1/L.
        """
        target = max(2, min(self.L, int(round(target_ratio * self.L))))
        lo, hi = -1.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            self.boundary_bias = np.float64(mid)
            self._forward(x)
            if self.chunk_count >= target:
                hi = mid
            else:
                lo = mid
        # 1e-9 - внутри зазора между соседними порогами base_t (порядка 1e-2)
        self.boundary_bias = np.float64(hi + 1e-9)
        self._calibrated = True

    def _forward(self, x):
        """x [L, D] -> (out [L, D], p [L]); заполняет chunk_buf/chunk_mask."""
        L, dim = self.L, self.dim
        x = np.asarray(x, dtype=np.float32)
        self._x = x
        np.matmul(x, self.w_q.T, out=self._q)
        np.matmul(x, self.w_k.T, out=self._k)
        for t in range(L):
            self._na[t] = np.sqrt(np.dot(self._q[t], self._q[t])) + 1e-8
            self._nb[t] = np.sqrt(np.dot(self._k[t], self._k[t])) + 1e-8
        p, b0 = self._p, float(self.boundary_bias)
        p[0] = 1.0
        self._cos[0] = 1.0
        self._kmask[0] = 0.0
        for t in range(1, L):
            c = float(np.dot(self._q[t], self._k[t - 1])) / (self._na[t] * self._nb[t - 1])
            c = min(max(c, -1.0), 1.0)
            self._cos[t] = c
            raw = 0.5 * (1.0 - c) + b0
            self._kmask[t] = 1.0 if 0.0 < raw < 1.0 else 0.0
            p[t] = min(max(raw, 0.0), 1.0)

        # STE: forward - жёсткий b_t, backward - тождество по p_t
        cid = self._cid
        cid[0] = 0
        self._b[0] = 1.0
        for t in range(1, L):
            b = 1.0 if p[t] >= 0.5 else 0.0
            self._b[t] = b
            cid[t] = cid[t - 1] + int(b)
        M = int(cid[-1]) + 1
        self.chunk_count = M
        self.chunk_mask[:M] = 1.0
        self.chunk_mask[M:] = 0.0

        # упаковка: среднее по чанку, без nonzero и без новых буферов
        buf, cnt = self.chunk_buf, self._chunk_cnt
        buf[:M] = 0.0
        cnt[:M] = 0.0
        for t in range(L):
            c = cid[t]
            buf[c] += x[t]
            cnt[c] += 1.0
        for c in range(M):
            buf[c] /= cnt[c]

        out = self._out
        for t in range(L):
            pt = p[t]
            out[t] = pt * buf[cid[t]] + (1.0 - pt) * x[t]

        self.boundary_ratio = float(p.mean())
        self.chunk_ratio = M / L
        self.ratio_loss = self.ratio_lambda * (self.chunk_ratio - 0.25) ** 2
        return out, p

    # --- backward -------------------------------------------------------
    def backward(self, dout):
        """dout [L, D] -> dx [L, D]; копит _dwq/_dwk и градиент ratio loss."""
        L, dim = self.L, self.dim
        dout = np.asarray(dout, dtype=np.float32)
        p, cid, buf, cnt = self._p, self._cid, self.chunk_buf, self._chunk_cnt
        M = self.chunk_count
        dchunk = self._dchunk
        dchunk[:M] = 0.0
        dp = self._dp
        dx = self._dx
        for t in range(L):
            c = cid[t]
            pt = p[t]
            dchunk[c] += pt * dout[t]
            dx[t] = (1.0 - pt) * dout[t]
            dp[t] = float(np.dot(dout[t], buf[c] - self._x[t]))
        for t in range(L):
            c = cid[t]
            # buf[c] = mean(x по чанку): ∂buf[c]/∂x_t = 1/cnt, без повторного p_t
            dx[t] += dchunk[c] / cnt[c]

        # ratio loss: d/dp_t = 2 * lambda * (M/L - 0.25) / L (STE: db/dp = 1)
        dp += np.float32(2.0 * self.ratio_lambda * (self.chunk_ratio - 0.25) / L)
        # boundary_bias: p_t = clip(base_t + b0) -> db0 = sum(dp_t), где не клипнуто
        self._dbias += float(np.dot(dp[1:], self._kmask[1:]))

        # p_t = 0.5 (1 - cos_t) -> dcos = -0.5 dp; p_0 = 1 не зависит от q/k
        dq, dk = self._dq, self._dk
        dq.fill(0.0)
        dk.fill(0.0)
        for t in range(1, L):
            dcos = -0.5 * float(dp[t]) * self._kmask[t]
            na, nb, c = self._na[t], self._nb[t - 1], self._cos[t]
            inv = dcos / (na * nb)
            # dcos/dq = (1/(na nb)) (k - cos q nb/na), dcos/dk - симметрично
            dq[t] += inv * (self._k[t - 1] - c * self._q[t] * nb / na)
            dk[t - 1] += inv * (self._q[t] - c * self._k[t - 1] * na / nb)
        np.matmul(self._dq.T, self._x, out=self._dw_tmp)
        self._dwq += self._dw_tmp
        np.matmul(self._dk.T, self._x, out=self._dw_tmp)
        self._dwk += self._dw_tmp
        # x влияет на p через q = W_q x и k = W_k x: dx += W_q^T dq + W_k^T dk
        np.matmul(self._dq, self.w_q, out=self._tmp_x)
        dx += self._tmp_x
        np.matmul(self._dk, self.w_k, out=self._tmp_x)
        dx += self._tmp_x
        return dx

    # --- оптимизация ----------------------------------------------------
    def update(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-2):
        """Adam по W_q/W_k (лёгкий L2) и boundary_bias (host, детерминированно)."""
        self._t += 1
        t = self._t
        for w, m, v, dw in ((self.w_q, self._mq, self._vq, self._dwq),
                            (self.w_k, self._mk, self._vk, self._dwk)):
            np.multiply(dw, 1.0 - beta1, out=self._tmp)
            m *= beta1
            m += self._tmp
            np.multiply(dw, dw, out=self._tmp)
            self._tmp *= 1.0 - beta2
            v *= beta2
            v += self._tmp
            # обновление на месте: без новых массивов
            np.divide(m, 1.0 - beta1 ** t, out=self._dw_tmp)
            self._dw_tmp *= lr
            np.divide(v, 1.0 - beta2 ** t, out=self._tmp)
            np.sqrt(self._tmp, out=self._tmp)
            self._tmp += eps
            self._dw_tmp /= self._tmp
            w -= self._dw_tmp
            dw.fill(0.0)
            w *= 1.0 - lr * weight_decay  # лёгкий L2 на W_q, W_k
        # boundary_bias: Adam по накопленному _dbias
        self._tb += 1
        tb = self._tb
        self._mb = beta1 * self._mb + (1.0 - beta1) * self._dbias
        self._vb = beta2 * self._vb + (1.0 - beta2) * self._dbias * self._dbias
        self.boundary_bias -= lr * (self._mb / (1.0 - beta1 ** tb)) / (
            math.sqrt(self._vb / (1.0 - beta2 ** tb)) + eps)
        self._dbias = np.float64(0.0)
