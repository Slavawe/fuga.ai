"""Единый резидентный стек: VSA -> W_vsa_proj -> MambaStack (looped) -> HybridCore.

Одна CUDA-арена: буферы FugaWorkspace (hc_step/KAN+OWM, H-JEPA, голова) лежат
после `ws._cuda_layout_bytes`, MambaStack - сразу за ними. Через PCIe едут только
вход/выход шага и скалярные метрики; веса, градиенты и моменты оптимизаторов
резидентны в арене.

Поток одного шага (`step`):
  1. VSA (stateless, fuga/kernels): префиксы окна -> SDR (sdr_structure),
     гипервектор окна = bind(SDR, role) (vsa_bits).
  2. W_vsa_proj: разреженная проекция активных битов SDR -> [L, D] вход Mamba.
  3. Петля по MambaStack (loop_steps итераций):
     delta = RMSNorm(MambaStack.forward(RMSNorm(x) + loop_step_emb[k])),
     x = RMSNorm(x + beta_k * delta), beta_k - обучаемый скаляр итерации
     (init 0.25, гейт 0.20..0.50); backward идёт через все итерации (градиенты
     весов копятся в арене).
  4. ctx = последняя позиция петли, нормируется -> HybridCore.step (KAN + OWM,
     веса в hc_io).
  5. Байтовая голова: loss/bpb, dctx -> dy -> backward петли -> AdamW стека;
     W_vsa_proj и loop_step_emb обновляются Adam.

H-JEPA вынесен в fuga/jepa_world.py (JepaWorldModule): байтовый шаг его не
вызывает, состояние H-JEPA живёт вне графа байтового лосса.

Сериализация: FUGA2CKP v2 (как scripts/train_hybrid.py) с секцией `stack` и
дополнительными секциями для W_vsa_proj, Adam-моментов, состояния H-JEPA,
loop_step_emb и hc_ctrl. Неизвестные секции старый загрузчик игнорирует, поэтому
чекпойнт читается train_hybrid.load_checkpoint.
"""
import array
import ctypes
import json
import math
import os

import numpy as np

from fuga.hnet_chunker import INIT_MIX, HNetChunker
from fuga.hourglass_stack import HourglassStack
from fuga.jepa_world import JepaWorldModule
from fuga.mamba_stack import MambaStack
from fuga.workspace import DIM, SDR_DIM, SDR_WORDS, FugaWorkspace, _CUDA_ARENA_BYTES

CHECKPOINT_VERSION = 2
CKPT_MAGIC = b"FUGA2CKP"
LN2 = math.log(2.0)


def _align256(n):
    return (n + 255) // 256 * 256


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def _active_bits(words):
    """Индексы единичных битов в массиве 128 x uint64 (без аллокаций в Mojo)."""
    bits = []
    for wi, w in enumerate(words):
        w = int(w)
        base = wi * 64
        while w:
            lsb = w & -w
            bits.append(base + lsb.bit_length() - 1)
            w ^= lsb
    return bits


class UnifiedStack:
    """VSA + Mamba (looped) + (KAN + OWM) в одной арене, сквозной step()."""

    def __init__(self, dim=DIM, seed=0, layers=6, L=64, backend="cuda",
                 context_mode="mamba", stack_lr=1e-3, head_lr=1e-3, vsa_lr=5e-3,
                 local_lr=0.01, kan_lr=0.01, patch_lr=0.01,
                 hybrid_every=0, lambda_cos=0.0, consolidate_every=32,
                 kd_lr=1e-3, kd_cache=None, loop_steps=1, loop_lr=1e-2,
                 hnet=False, hnet_lr=1e-3, ratio_lambda=0.2,
                 hnet_init_mix=INIT_MIX, cartridge=None, jspace=False,
                 jepa_lambda=0.0, coh_lambda=0.0):
        if not (backend == "cuda" and context_mode in ("mamba", "hourglass")):
            raise ValueError("UnifiedStack: нужен backend='cuda', "
                             "context_mode='mamba'|'hourglass'")
        self.context_mode = context_mode
        # байты текущего окна (SpaceByte-маска в hourglass; None - ещё не задано)
        self._window = None
        self.dim = dim
        self.L = L
        self.stack_lr = stack_lr
        self.head_lr = head_lr
        self.vsa_lr = vsa_lr
        self.local_lr = local_lr
        self.kan_lr = kan_lr
        self.patch_lr = patch_lr
        self.hybrid_every = int(hybrid_every)  # 0: без hc_step; K>=1: раз в K шагов
        self.lambda_cos = float(lambda_cos)
        # OWM-консолидация при активной гибридной ветке: раз в K шагов
        # (0 - не консолидировать). p_owm меняет только hc_consolidate.
        self.consolidate_every = int(consolidate_every)
        self.kd_lr = float(kd_lr)  # lr AdamW для проектора W_kd
        self.loop_steps = int(loop_steps)
        if self.loop_steps < 1:
            raise ValueError(f"loop_steps: нужен >= 1, есть {loop_steps}")
        self.loop_lr = float(loop_lr)
        self.step_count = 0
        self.metrics = {}
        self.metric_every = 4  # D2H-метрики читаются раз в 4 шага
        self._grad_norm_mamba = 0.0
        self._loop_emb = np.zeros((self.loop_steps, dim), dtype=np.float32)
        self._loop_emb_m = np.zeros_like(self._loop_emb)
        self._loop_emb_v = np.zeros_like(self._loop_emb)
        self._loop_demb = np.zeros_like(self._loop_emb)
        self._loop_t = 0
        # beta_k: обучаемый скаляр остатка на итерацию; гейт держит
        # pre_norm_ratio = ||beta_k*delta_normed||/||x|| в 0.20..0.50.
        self._loop_beta = np.full(self.loop_steps, 0.25, dtype=np.float32)
        self._loop_beta_m = np.zeros_like(self._loop_beta)
        self._loop_beta_v = np.zeros_like(self._loop_beta)
        self._loop_dbeta = np.zeros_like(self._loop_beta)
        self._loop_beta_t = 0
        self._loop_x = []      # вход каждой итерации [L, dim]
        self._loop_cache = []  # (y, rms) pre-RMSNorm каждой итерации
        self._loop_h = []      # вход MambaStack каждой итерации [L, dim]
        self._loop_dcache = []  # (y, rms) RMSNorm дельты стека каждой итерации
        self._loop_post = []   # (y, rms) post-RMSNorm остатка каждой итерации
        self._loop_norms = []  # RMS активаций после каждой итерации
        self._loop_pre_norms = []  # ||beta_k*delta_normed||/||x|| каждой итерации
        self.loop_norm_ratio = ()
        self.loop_pre_norm_ratio = ()
        self._loop_grad_off = {}
        # H-Net чанкер (host-буферы) - опционально, поверх выхода петли
        self.hnet = HNetChunker(dim, L, seed=seed, ratio_lambda=ratio_lambda,
                                init_mix=hnet_init_mix) \
            if hnet else None
        self.hnet_lr = float(hnet_lr)
        # Memory Cartridge (fuga/cartridge_bridge.CartridgeBridge) как pre-buffer
        # начала контекстного окна; None - поведение не меняется.
        self.cartridge = cartridge
        self._cart_last = (0, 0, 0)

        self.ws = FugaWorkspace(dim=dim, seed=seed, backend=backend,
                                context_mode=context_mode)
        if self.ws.backend != "cuda":
            raise RuntimeError("UnifiedStack: CUDA-арена недоступна (backend откатился в cpu)")
        self.lib = self.ws._cuda["lib"]
        self.jepa = JepaWorldModule(self.ws)
        # стек - сразу за раскладкой воркспейса в той же арене
        self.stack_offset = _align256(self.ws._cuda_layout_bytes)
        if (jepa_lambda or coh_lambda) and not (context_mode == "hourglass" and jspace):
            raise ValueError("jepa_lambda/coh_lambda требуют context_mode='hourglass' "
                             "и jspace=True")
        if context_mode == "hourglass":
            # Пирамида 256 -> 64 -> 256: Db = dim байтового входа, Dm - середина.
            self.stack = HourglassStack(
                self.lib, self.stack_offset, L=L, dim_byte=dim,
                dim_mid=max(dim // 2, 4), layers=layers, seed=seed,
                chunking="spacebyte", jspace=jspace)
            self.stack.lambda_cos = float(jepa_lambda)
            self.stack.coh_lambda = float(coh_lambda)
            self.stack_len = self.stack.end - self.stack_offset
        else:
            self.stack = MambaStack(self.lib, self.stack_offset, dim=dim, layers=layers,
                                    L=L, di=dim, seed=seed)
            self.stack_len = self.stack.end - self.stack_offset
        stack_end = self.stack.end
        if stack_end > _CUDA_ARENA_BYTES:
            raise RuntimeError(f"стек ({context_mode}) не влезает в арену: "
                               f"{stack_end} > {_CUDA_ARENA_BYTES}")
        self.lib.fuga_cuda_step_alloc_calls.restype = ctypes.c_int64
        if self.loop_steps > 1:
            self._init_loop_accumulator()

        # VSA-ядра (импорт после того, как workspace добавил kernels в sys.path)
        import sdr_structure
        import vsa_bits
        self._sdr_structure = sdr_structure
        self._vsa_bits = vsa_bits
        self._vsa_bytes = array.array("B", [0] * (L + 1))
        self._vsa_sdr = array.array("Q", [0] * SDR_WORDS)
        self._vsa_next = array.array("Q", [0] * SDR_WORDS)
        # Батчевый encode: все префиксы окна за один вызов, буфер предвыделен.
        self._vsa_prefix = array.array("Q", [0] * (SDR_WORDS * L))
        self._prefix_words = np.frombuffer(self._vsa_prefix, dtype=np.uint64).reshape(
            L, SDR_WORDS)
        self._prefix_bytes = self._prefix_words.view(np.uint8)

        # W_vsa_proj [D, SDR_DIM]: адаптер VSA -> Mamba (плотный, но умножение
        # разреженное - только по активным битам SDR).
        rng = np.random.default_rng(seed)
        self._w = (rng.standard_normal((dim, SDR_DIM)) / math.sqrt(164.0)).astype(np.float32)
        self._w_m = np.zeros_like(self._w)
        self._w_v = np.zeros_like(self._w)
        self._w_dw = np.zeros_like(self._w)
        # dW считается построчно в транспонированном виде [SDR_DIM, dim]:
        # строка столбца непрерывна, обратный транспоз один на шаг.
        self._w_dw_t = np.zeros((SDR_DIM, dim), dtype=np.float32)
        # Копия W в [SDR_DIM, dim]: проекция берёт непрерывные строки битов
        # (одна транспозиция на шаг), а не столбцы с шагом 32 КиБ.
        # Инвалидируется при обновлении W (Adam) и загрузке чекпойнта.
        self._w_t = np.empty((SDR_DIM, dim), dtype=np.float32)
        self._w_t_valid = False
        # Предвыделенные буферы: проекция [L, dim] и временные массивы Adam.
        self._m_in = np.empty((L, dim), dtype=np.float32)
        self._adam_tmp1 = np.empty_like(self._w)
        self._adam_tmp2 = np.empty_like(self._w)
        self._vsa_t = 0

        # W_kd [dim, dim] f32 - обучаемый проектор перед сравнением с
        # teacher_vecs (инициализация I: в нуле KD = старый косинусный лосс).
        # Живёт в Python-раскладке UnifiedStack рядом с W_vsa_proj (host), поэтому
        # шаг не делает CUDA-аллокаций (alloc_calls остаётся 0).
        self._kd_w = np.eye(dim, dtype=np.float32)
        self._kd_m = np.zeros_like(self._kd_w)
        self._kd_v = np.zeros_like(self._kd_w)
        self._kd_dw = np.zeros_like(self._kd_w, dtype=np.float64)
        self._kd_t = 0

        self._ctx_norm_cache = None
        self._kd = self._load_kd_cache(kd_cache) if self.lambda_cos > 0.0 else None
        self._kd_steps = 0

    # --- VSA-стадия -----------------------------------------------------
    def _encode_prefixes(self, window):
        """Префиксы окна -> активные биты SDR на каждую позицию; последний SDR - окно.

        Если подключён картридж, его отобранные байты ставятся в начало окна
        (длина окна сохраняется, хвост контекста перед target - тоже).
        """
        n = len(window)
        if self.cartridge is not None:
            window = self.cartridge.prebuffer(window, n)
            self._cart_last = (self.cartridge.last_n,
                               self.cartridge.last_prebuffer,
                               self.cartridge.last_best_sim)
        self._vsa_bytes[:n] = array.array("B", window)
        bytes_addr = self._vsa_bytes.buffer_info()[0]
        prefix_addr = self._vsa_prefix.buffer_info()[0]
        rc = self._sdr_structure.encode_bytes_sdr_batch(bytes_addr, n, prefix_addr)
        if rc != 0:
            raise ValueError(f"encode_bytes_sdr_batch: rc={rc}")
        # разбор битсета батчем: [n, 1024] байт -> индексы единичных битов
        packed = np.unpackbits(self._prefix_bytes[:n], axis=1, bitorder="little")
        prefix_bits = [np.flatnonzero(row) for row in packed]
        # VSA-операция над битсетом: popcount гипервектора окна (последний слот)
        nnz = int(self._vsa_bits.popcount(prefix_addr + (n - 1) * SDR_WORDS * 8))
        last = self._vsa_prefix[(n - 1) * SDR_WORDS:n * SDR_WORDS]
        return prefix_bits, nnz, array.array("Q", last)

    def _sync_w_t(self):
        """Обновить копию W в [SDR_DIM, dim] после изменения W."""
        if not self._w_t_valid:
            np.copyto(self._w_t, self._w.T)
            self._w_t_valid = True

    def _project_bits(self, bits):
        """W[:, bits].sum(axis=1): разреженная проекция одного SDR.

        Сумма по строкам W_t[bits] идёт в порядке возрастания битов - это тот же
        порядок и та же последовательность сложений, что и у среза столбцов
        W[:, bits] (проверено побитово для k=1..499).
        """
        self._sync_w_t()
        return self._w_t[bits].sum(axis=0)

    def _project_sequence(self, prefix_bits):
        """Все позиции окна: одна строка предвыделенного буфера на позицию."""
        n = len(prefix_bits)
        out = self._m_in if n == self.L else np.empty((n, self.dim), dtype=np.float32)
        self._sync_w_t()
        for t, bits in enumerate(prefix_bits):
            out[t] = self._w_t[bits].sum(axis=0)
        return out

    # --- нормировка контекста с backward --------------------------------
    def _norm_forward(self, x):
        n = float(np.linalg.norm(x)) + 1e-8
        y = x / n
        self._ctx_norm_cache = (y.copy(), n)
        return y

    def _norm_backward(self, dy):
        y, n = self._ctx_norm_cache
        return (dy - y * float(np.dot(y, dy))) / n

    # --- петля по стеку (looped recurrence) ------------------------------
    def _init_loop_accumulator(self):
        """Область арены после стека под сумму градиентов по итерациям петли.

        MambaStack.backward пишет градиенты весов (а не копит), поэтому при
        loop_steps > 1 каждый backward добавляется сюда, а перед AdamW сумма
        копируется обратно в градиентные буферы стека. Выделения CUDA нет:
        область - продолжение уже выделенной арены.
        """
        cursor = self.stack.end
        for name, count in self.stack._grad_entries():
            cursor = _align256(cursor)
            self._loop_grad_off[name] = cursor
            cursor += count * 4
        self._loop_acc_end = cursor
        cursor = _align256(cursor)
        # постоянный 0.0 в арене: обнуление аккумулятора на GPU (x *= 0.0)
        # вместо 43 MiB H2D на каждом шаге.
        self._grad_zero_off = cursor
        cursor += 4
        if cursor > _CUDA_ARENA_BYTES:
            raise RuntimeError(f"аккумулятор градиентов петли не влезает в арену: "
                               f"{cursor} > {_CUDA_ARENA_BYTES}")
        # однократная инициализация (в арене может быть мусор, в т.ч. NaN)
        self._push(self.stack.end, array.array(
            "f", [0.0] * ((self._loop_acc_end - self.stack.end) // 4)))
        self._push(self._grad_zero_off, array.array("f", [0.0]))

    def _zero_loop_grads(self):
        """Обнуление аккумулятора градиентов петли на GPU (без PCIe)."""
        n = (self._loop_acc_end - self.stack.end) // 4
        if self.lib.fuga_cuda_grad_scale_arena(self.stack.end, n,
                                              self._grad_zero_off) != 0:
            raise ValueError("fuga_cuda_grad_scale_arena(loop_grad_acc): rc != 0")

    @staticmethod
    def _rmsnorm_rows(x, eps=1e-6):
        """Построчный RMSNorm [L, dim] -> (y, (y, rms)) для backward."""
        rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)
        y = x / rms
        return y, (y, rms)

    @staticmethod
    def _rmsnorm_rows_backward(dy, cache):
        y, rms = cache
        return (dy - y * np.mean(y * dy, axis=1, keepdims=True)) / rms

    def _stack_forward(self, h):
        """h [L, dim] -> выход стека [L, dim] (единственная точка ABI)."""
        x = array.array("f", np.asarray(h, dtype=np.float32).tobytes())
        if self.context_mode == "hourglass":
            out = self.stack.forward(x, tokens=self._window)
        else:
            out = self.stack.forward(x)
        return np.frombuffer(out, dtype=np.float32).reshape(self.L, self.dim)

    def _stack_backward(self, d):
        """d [L, dim] -> dL/dh [L, dim]; копит градиенты весов стека."""
        out = self.stack.backward(
            array.array("f", np.asarray(d, dtype=np.float32).tobytes()))
        return np.frombuffer(out, dtype=np.float32).reshape(self.L, self.dim)

    def _loop_forward(self, x):
        """loop_steps итераций:
        delta = RMSNorm(стек(RMSNorm(x) + emb[k])); x = RMSNorm(x + beta_k*delta).

        Гейт beta_k (0.20..0.50) держит pre_norm_ratio = ||beta_k*delta||/||x||
        в этом же диапазоне: обе нормы построчные с RMS = 1.
        """
        x = np.array(x, copy=True)
        x, self._loop_entry = self._rmsnorm_rows(x)  # вход петли в единичном масштабе
        n0 = float(np.sqrt(np.mean(x * x))) + 1e-30
        self._loop_x, self._loop_cache, self._loop_h = [], [], []
        self._loop_dcache, self._loop_post, self._loop_norms = [], [], []
        self._loop_pre_norms = []
        for k in range(self.loop_steps):
            self._loop_x.append(x)
            h, cache = self._rmsnorm_rows(x)
            h = h + self._loop_emb[k]
            self._loop_cache.append(cache)
            self._loop_h.append(h)
            delta, dcache = self._rmsnorm_rows(self._stack_forward(h))
            self._loop_dcache.append(dcache)
            beta = float(self._loop_beta[k])
            u = x + beta * delta
            # pre_norm_ratio: амплитуда остатка до стабилизации, относительно входа
            self._loop_pre_norms.append(
                float(np.linalg.norm(beta * delta)) / (float(np.linalg.norm(x)) + 1e-30))
            x, post = self._rmsnorm_rows(u)
            self._loop_post.append(post)
            self._loop_norms.append(float(np.sqrt(np.mean(x * x))))
        self.loop_norm_ratio = tuple(n / n0 for n in self._loop_norms)
        self.loop_pre_norm_ratio = tuple(self._loop_pre_norms)
        return x

    def _loop_backward(self, g):
        """dL/dx_K -> dL/dx_0 через все итерации; копит градиенты весов, emb и beta."""
        g = np.array(g, copy=True)
        self._loop_demb.fill(0.0)
        self._loop_dbeta.fill(0.0)
        last = self.loop_steps - 1
        d = g
        for k in range(last, -1, -1):
            if k != last:
                # чекпойнты h в арене принадлежат последней итерации:
                # детерминированно пересчитываем forward этой итерации
                self._stack_forward(self._loop_h[k])
            # x_k = RMSNorm(x_{k-1} + beta_k * delta_k), delta_k = RMSNorm(стек(h_k))
            du = self._rmsnorm_rows_backward(d, self._loop_post[k])
            delta = self._loop_dcache[k][0]
            self._loop_dbeta[k] += float(np.sum(du * delta))
            ddelta = self._rmsnorm_rows_backward(
                self._loop_beta[k] * du, self._loop_dcache[k])
            dh = self._stack_backward(ddelta)
            if self.loop_steps > 1 and self._loop_grad_off:
                for name, count in self.stack._grad_entries():
                    if self.lib.fuga_cuda_add_arena(
                            self._loop_grad_off[name], self.stack.off[name], count) != 0:
                        raise ValueError(f"fuga_cuda_add_arena: {name}")
            self._loop_demb[k] += dh.sum(axis=0)
            d = du + self._rmsnorm_rows_backward(dh, self._loop_cache[k])
        if self.loop_steps > 1 and self._loop_grad_off:
            for name, count in self.stack._grad_entries():
                if self.lib.fuga_cuda_copy_arena(
                        self.stack.off[name], self._loop_grad_off[name], count * 4) != 0:
                    raise ValueError(f"fuga_cuda_copy_arena: {name}")
            self._zero_loop_grads()
        # вход петли тоже нормировался: x_0 = RMSNorm(x_in)
        return self._rmsnorm_rows_backward(d, self._loop_entry)

    def _adam_loop(self, beta1=0.9, beta2=0.999, eps=1e-8):
        """Adam-шаг loop_step_emb по накопленному _loop_demb (lr = loop_lr)."""
        self._loop_t += 1
        t = self._loop_t
        self._loop_emb_m *= beta1
        self._loop_emb_m += (1.0 - beta1) * self._loop_demb
        self._loop_emb_v *= beta2
        self._loop_emb_v += (1.0 - beta2) * self._loop_demb * self._loop_demb
        mhat = self._loop_emb_m / (1.0 - beta1 ** t)
        vhat = self._loop_emb_v / (1.0 - beta2 ** t)
        self._loop_emb -= (self.loop_lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)

    def _adam_beta(self, beta1=0.9, beta2=0.999, eps=1e-8):
        """Adam-шаг beta_k по _loop_dbeta (lr = loop_lr) с гейтом 0.20..0.50.

        Гейт - не косметика: pre_norm_ratio ~= beta_k, поэтому клип держит
        метрику в требуемом диапазоне даже при разгоне градиента.
        """
        self._loop_beta_t += 1
        t = self._loop_beta_t
        self._loop_beta_m *= beta1
        self._loop_beta_m += (1.0 - beta1) * self._loop_dbeta
        self._loop_beta_v *= beta2
        self._loop_beta_v += (1.0 - beta2) * self._loop_dbeta * self._loop_dbeta
        mhat = self._loop_beta_m / (1.0 - beta1 ** t)
        vhat = self._loop_beta_v / (1.0 - beta2 ** t)
        self._loop_beta -= (self.loop_lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)
        np.clip(self._loop_beta, 0.20, 0.50, out=self._loop_beta)

    # --- телеметрия hc_io и дистилляция учителя --------------------------
    def _hc_block(self, name):
        """Срез блока hc_io по имени; hc_off - в элементах float32, не в байтах."""
        off = self.ws.hc_off[name]
        n = self.dim * self.dim
        return np.frombuffer(self.ws.hc_io, dtype=np.float32)[off:off + n]

    def _load_kd_cache(self, path):
        """mmap кэша учителя (JSON-заголовок с offsets + memmap массивов)."""
        path = path or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "teacher_cache", "teacher_mamba2-130m_1048576.cache")
        with open(path, "rb") as f:
            hlen = int.from_bytes(f.read(4), "little")
            header = json.loads(f.read(hlen))
        if int(header.get("d_model", -1)) != self.dim:
            raise ValueError(f"{path}: d_model {header.get('d_model')} != dim {self.dim}")
        arrays = header["arrays"]
        length = int(header["input_bytes"])
        return {
            "path": path,
            "length": length,
            "span_mask": np.memmap(path, dtype=np.uint8, mode="r",
                                   offset=arrays["span_mask"]["offset"],
                                   shape=(length,)),
            "target_idx": np.memmap(path, dtype=np.int32, mode="r",
                                    offset=arrays["target_idx"]["offset"],
                                    shape=(length,)),
            "teacher_vecs": np.memmap(
                path, dtype=np.float16, mode="r",
                offset=arrays["teacher_vecs"]["offset"],
                shape=tuple(arrays["teacher_vecs"]["shape"])),
        }

    @staticmethod
    def _rmsnorm_cos_loss(x, tv, eps=1e-6):
        """L_cos = mean(1 - cos(RMSNorm(x), tv)) и dL/dx, всё в float64.

        x, tv: [M, dim]. Возвращает (loss, dx).
        """
        rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)
        y = x / rms
        ny = np.linalg.norm(y, axis=1, keepdims=True)
        nt = np.linalg.norm(tv, axis=1, keepdims=True)
        cos = np.sum(y * tv, axis=1, keepdims=True) / (ny * nt + 1e-30)
        loss = float(np.mean(1.0 - cos[:, 0]))
        m, d = x.shape
        dcos = -(tv / (ny * nt + 1e-30) - cos * y / (ny * ny + 1e-30)) / m
        return loss, (dcos - y * np.sum(y * dcos, axis=1, keepdims=True) / d) / rms

    @staticmethod
    def _rmsnorm_cos_loss_wkd(x, tv, w, eps=1e-6):
        """L_cos через проектор W_kd: xp = x @ w.T; возвращает (loss, dx, dw).

        x, tv: [M, dim]; w: [dim, dim]. dw = dL/dW = dxp.T @ x,
        dx = dL/dx = dxp @ w (цепное правило для xp = x @ w.T).
        """
        xp = x @ w.T
        loss, dxp = UnifiedStack._rmsnorm_cos_loss(xp, tv, eps=eps)
        return loss, dxp @ w, dxp.T @ x

    def kd_aux(self, ctx_seq, pos, dy):
        """Косинусный лосс к учителю; lambda_cos * dL/dctx добавляется в dy.

        ctx_seq: [L, dim] выход стека, pos: байтовая позиция окна в корпусе.
        Позиции: span_mask == 1 и есть target_idx (последний байт спана токена).
        """
        kd = self._kd
        if kd is None or self.lambda_cos == 0.0:
            return float("nan")
        end = pos + self.L
        if pos < 0 or end > kd["length"]:
            return float("nan")
        mask = ((kd["span_mask"][pos:end] == 1) &
                (kd["target_idx"][pos:end] >= 0))
        sel = np.nonzero(mask)[0]
        if sel.size == 0:
            return float("nan")
        x = ctx_seq[sel].astype(np.float64)
        tv = kd["teacher_vecs"][kd["target_idx"][pos:end][sel]].astype(np.float64)
        loss, dx, dw = self._rmsnorm_cos_loss_wkd(
            x, tv, self._kd_w.astype(np.float64))
        self._kd_dw += self.lambda_cos * dw
        dy.reshape(-1, self.dim)[sel] += (self.lambda_cos * dx).astype(np.float32)
        self._kd_steps += 1
        return loss

    def step(self, window, target, pos=None):
        """Один сквозной шаг по окну байтов и следующему байту; возвращает метрики.

        pos - байтовая позиция окна в корпусе: нужна для KD (кэш учителя).
        """
        if len(window) != self.L:
            raise ValueError(f"step: окно {len(window)} != L={self.L}")
        dim, L = self.dim, self.L
        ws, lib = self.ws, self.lib
        # байты окна: нужны стеку при context_mode='hourglass' (SpaceByte-маска)
        self._window = np.frombuffer(bytes(window), dtype=np.uint8)

        # 1) VSA
        prefix_bits, vsa_nnz, _ = self._encode_prefixes(window)

        # 2) W_vsa_proj -> вход стека
        m_in = self._project_sequence(prefix_bits)

        # 3) петля по MambaStack; ctx - последняя позиция после loop_steps.
        # H-Net (опционально) переупаковывает последовательность в чанки и
        # смешивает их с байтовым остатком перед головой.
        out_np = self._loop_forward(m_in)
        if self.hnet is not None:
            out_np, _ = self.hnet.forward(out_np)
        ctx = out_np[-1].copy()
        ctx_n = self._norm_forward(ctx)

        # 4) KAN + OWM (H-JEPA в байтовом шаге не участвует)
        z_ctx = array.array("f", ctx_n.tobytes())
        run_hybrid = (self.hybrid_every > 0 and
                      self.step_count % self.hybrid_every == 0)
        owm_delta_norm = 0.0
        owm_consolidated = False
        errs = ()
        if run_hybrid:
            p_before = self._hc_block("p_owm").copy()
            next_bits = self._encode_next(window, target)
            z_tgt = array.array("f", self._project_bits(next_bits).tobytes())
            errs = ws.hc_step(z_ctx, z_tgt)
            # p_owm обновляет только hc_consolidate (hc_step его лишь читает),
            # поэтому дельта честно ловит консолидацию раз в consolidate_every.
            owm_consolidated = (self.consolidate_every > 0 and
                                self.step_count % self.consolidate_every == 0)
            if owm_consolidated:
                ws.hc_consolidate(array.array("f", z_tgt.tobytes()), eps=0.1)
            owm_delta_norm = float(
                np.linalg.norm(self._hc_block("p_owm") - p_before))

        # 5) байтовая голова + backward через все итерации петли
        byte_loss = float(ws.byte_head_step(z_ctx, target, lr=self.head_lr))
        d_ctx = ws.byte_head_dctx()
        dy = np.zeros(L * dim, dtype=np.float32)
        dy[-dim:] = self._norm_backward(np.frombuffer(d_ctx, dtype=np.float32))
        cos_loss = (self.kd_aux(out_np, pos, dy)
                    if pos is not None else float("nan"))
        dy_seq = dy.reshape(L, dim)
        if self.hnet is not None:
            dy_seq = self.hnet.backward(dy_seq)
        dx_np = self._loop_backward(dy_seq)

        # 6) градиенты W_vsa_proj: dW[:, bits_t] += dx[t]
        self._w_dw_update(prefix_bits, dx_np)
        grad_norm_vsa = float(np.linalg.norm(self._w_dw))

        # 7) норма градиента стека (на GPU), затем AdamW
        grad_norm_mamba = self._mamba_grad_norm()
        self.step_count += 1
        self.stack.adamw(self.step_count, lr=self.stack_lr, wd=0.01, clip=1.0)
        self._adam_vsa()
        self._adam_kd()
        self._adam_loop()
        self._adam_beta()
        if self.hnet is not None:
            self.hnet.update(lr=self.hnet_lr)

        self.metrics = {
            "step": self.step_count,
            "byte_loss": byte_loss,
            "bpb": byte_loss / LN2,
            "vsa_nnz": vsa_nnz,
            "grad_norm_vsa_proj": grad_norm_vsa,
            "grad_norm_mamba": grad_norm_mamba,
            "grad_norm_loop_emb": float(np.linalg.norm(self._loop_demb)),
            "loop_norm_ratio": self.loop_norm_ratio,
            "loop_pre_norm_ratio": self.loop_pre_norm_ratio,
            "owm_delta_norm": owm_delta_norm,
            "owm_consolidated": owm_consolidated,
            "cos_loss": cos_loss,
            "jepa_loss": getattr(self.stack, "last_jepa_loss", float("nan")),
            "coh_loss": getattr(self.stack, "last_coh_loss", float("nan")),
            "chunk_ratio": self.hnet.chunk_ratio if self.hnet is not None else float("nan"),
            "chunk_count": self.hnet.chunk_count if self.hnet is not None else 0,
            "boundary_ratio": (self.hnet.boundary_ratio if self.hnet is not None
                               else float("nan")),
            "hnet_ratio_loss": (self.hnet.ratio_loss if self.hnet is not None
                                else float("nan")),
            "alloc_calls": int(lib.fuga_cuda_step_alloc_calls()),
            "cart_slots": self._cart_last[0],
            "cart_bytes": self._cart_last[1],
            "cart_best_sim": self._cart_last[2],
            "hc_err": tuple(float(e) for e in errs),
        }
        return self.metrics

    def _encode_next(self, window, target):
        seq = bytes(window[1:]) + bytes([target & 0xFF])
        self._vsa_bytes[:len(seq)] = array.array("B", seq)
        rc = self._sdr_structure.encode_bytes_sdr(
            self._vsa_bytes.buffer_info()[0], len(seq),
            self._vsa_next.buffer_info()[0])
        if rc != 0:
            raise ValueError(f"encode_bytes_sdr(next): rc={rc}")
        return _active_bits(self._vsa_next)

    def _mamba_grad_norm(self):
        """Норма градиента стека (единственная D2H-метрика) - раз в metric_every.

        Клиппинг AdamW считает норму заново на GPU, поэтому между шагами
        логгирования возвращается последнее измеренное значение.
        """
        if self.step_count % self.metric_every != 0:
            return self._grad_norm_mamba
        lib, off = self.lib, self.stack.off
        self.stack._upload("clip_acc", array.array("d", [0.0]))
        for name, count in self.stack._grad_entries():
            if lib.fuga_cuda_norm2_arena(off[name], count, off["clip_acc"]) != 0:
                raise ValueError(f"fuga_cuda_norm2_arena: {name}")
        acc = array.array("d", [0.0])
        if lib.fuga_cuda_download(off["clip_acc"], ctypes.c_void_p(acc.buffer_info()[0]), 8) != 0:
            raise ValueError("fuga_cuda_download: clip_acc")
        self._grad_norm_mamba = math.sqrt(max(float(acc[0]), 0.0))
        return self._grad_norm_mamba

    def _w_dw_update(self, prefix_bits, dx):
        """dW[:, c] += dx[t] для c в bits_t, без цикла scatter по столбцам.

        Сложение идёт строками в [SDR_DIM, dim] (непрерывная строка на столбец),
        порядок t внутри столбца сохранён - результат бит-в-бит как у цикла.
        """
        w_t = self._w_dw_t
        w_t.fill(0.0)
        for t, bits in enumerate(prefix_bits):
            w_t[bits] += dx[t]
        np.copyto(self._w_dw, w_t.T)

    def _adam_vsa(self, beta1=0.9, beta2=0.999, eps=1e-8):
        """Adam по W_vsa_proj в предвыделенных буферах (без временных аллокаций).

        Последовательность поэлементных операций та же, что у выражений с
        временными массивами, поэтому результат побитово прежний.
        """
        self._vsa_t += 1
        t = self._vsa_t
        m, v, g = self._w_m, self._w_v, self._w_dw
        t1, t2 = self._adam_tmp1, self._adam_tmp2
        m *= beta1
        np.multiply(g, 1.0 - beta1, out=t1)
        m += t1
        v *= beta2
        np.multiply(g, 1.0 - beta2, out=t2)
        t2 *= g
        v += t2
        np.divide(m, 1.0 - beta1 ** t, out=t1)
        np.divide(v, 1.0 - beta2 ** t, out=t2)
        np.sqrt(t2, out=t2)
        t2 += eps
        np.multiply(t1, self.vsa_lr, out=t1)
        np.divide(t1, t2, out=t1)
        self._w -= t1
        self._w_t_valid = False

    def _adam_kd(self, beta1=0.9, beta2=0.999, eps=1e-8):
        """Adam-шаг проектора W_kd по накопленному _kd_dw (lr = kd_lr)."""
        if self.lambda_cos == 0.0:
            return
        self._kd_t += 1
        t = self._kd_t
        g = self._kd_dw.astype(np.float32)
        self._kd_m *= beta1
        self._kd_m += (1.0 - beta1) * g
        self._kd_v *= beta2
        self._kd_v += (1.0 - beta2) * g * g
        mhat = self._kd_m / (1.0 - beta1 ** t)
        vhat = self._kd_v / (1.0 - beta2 ** t)
        self._kd_w -= (self.kd_lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)
        self._kd_dw.fill(0.0)

    # --- состояние ------------------------------------------------------
    def reset_state(self):
        """Сброс потокового состояния для TBPTT: H-JEPA и SSM-состояние.

        Веса, моменты Adam и счётчик шагов сохраняются - обучение продолжается.
        """
        self.jepa.reset()
        self.ws.reset_mamba_state()

    # --- чекпойнт -------------------------------------------------------
    def _pull(self, offset, count, elem="f"):
        buf = array.array(elem)
        buf.frombytes(bytes(count * buf.itemsize))
        rc = self.lib.fuga_cuda_download(offset, ctypes.c_void_p(buf.buffer_info()[0]),
                                        count * buf.itemsize)
        if rc != 0:
            raise ValueError(f"fuga_cuda_download(offset={offset}): rc={rc}")
        return buf

    def _push(self, offset, buf):
        rc = self.lib.fuga_cuda_upload(offset, ctypes.c_void_p(buf.buffer_info()[0]),
                                      len(buf) * buf.itemsize)
        if rc != 0:
            raise ValueError(f"fuga_cuda_upload(offset={offset}): rc={rc}")

    def save_checkpoint(self, path):
        """FUGA2CKP v2: arena io/ctrl/head/stack + W_vsa_proj, H-JEPA, KAN/OWM."""
        ws, lib, off = self.ws, self.lib, self.ws._cuda["off"]
        io = array.array("f", ws.hc_io)
        ctrl = array.array("q", ws._cuda["ctrl"])
        head = self._pull(off["bh_w"], 256 * self.dim)
        m1 = self._pull(off["bh_m1"], 256 * self.dim)
        m2 = self._pull(off["bh_m2"], 256 * self.dim)
        stack_raw = self._pull(self.stack_offset, self.stack_len, "B")
        sections = [
            ("io", io), ("ctrl", ctrl), ("head", head), ("bh_m1", m1),
            ("bh_m2", m2), ("memory", array.array("Q")),
            ("mamba_h", array.array("f")),
            ("stack", stack_raw),
            ("hc_ctrl", array.array("q", ws.hc_ctrl)),
            ("vsa_w", array.array("f", self._w.tobytes())),
            ("vsa_m", array.array("f", self._w_m.tobytes())),
            ("vsa_v", array.array("f", self._w_v.tobytes())),
            ("kd_w", array.array("f", self._kd_w.tobytes())),
            ("kd_m", array.array("f", self._kd_m.tobytes())),
            ("kd_v", array.array("f", self._kd_v.tobytes())),
            ("hj_bw", array.array("d", ws.hj_bw)),
            ("hj_off", array.array("q", ws.hj_off)),
            ("hj_traj", array.array("Q", [w for slot in self.jepa.traj for w in slot])),
            ("hj_pred", array.array("Q", self.jepa.pred)),
            ("loop_emb", array.array("f", self._loop_emb.tobytes())),
            ("loop_m", array.array("f", self._loop_emb_m.tobytes())),
            ("loop_v", array.array("f", self._loop_emb_v.tobytes())),
            ("loop_beta", array.array("f", self._loop_beta.tobytes())),
            ("loop_beta_m", array.array("f", self._loop_beta_m.tobytes())),
            ("loop_beta_v", array.array("f", self._loop_beta_v.tobytes())),
        ]
        if self.hnet is not None:
            hn = self.hnet
            sections += [
                ("hnet_wq", array.array("f", hn.w_q.tobytes())),
                ("hnet_wk", array.array("f", hn.w_k.tobytes())),
                ("hnet_mq", array.array("f", hn._mq.tobytes())),
                ("hnet_vq", array.array("f", hn._vq.tobytes())),
                ("hnet_mk", array.array("f", hn._mk.tobytes())),
                ("hnet_vk", array.array("f", hn._vk.tobytes())),
                ("hnet_bias", array.array("d", [float(hn.boundary_bias)])),
                ("hnet_mb", array.array("d", [float(hn._mb)])),
                ("hnet_vb", array.array("d", [float(hn._vb)])),
            ]
        header = json.dumps({
            "format_version": CHECKPOINT_VERSION,
            "dim": self.dim, "io": len(io), "ctrl": len(ctrl),
            "slots_used": 0, "step": self.step_count, "bh_t": ws._bh_t,
            "backend": ws.backend, "context_mode": ws.context_mode,
            "sections": [[name, len(buf) * buf.itemsize] for name, buf in sections],
            "unified": {"vsa_t": self._vsa_t, "jepa_skips": self.jepa.skips,
                        "hj_traj_len": len(self.jepa.traj), "kd_t": self._kd_t,
                        "loop_t": self._loop_t, "loop_steps": self.loop_steps,
                        "beta_t": self._loop_beta_t,
                        "hnet_t": self.hnet._t if self.hnet is not None else 0,
                        "hnet_tb": self.hnet._tb if self.hnet is not None else 0},
        }).encode()
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(CKPT_MAGIC)
            f.write(len(header).to_bytes(4, "little"))
            f.write(header)
            for _, buf in sections:
                f.write(buf.tobytes())
        os.replace(tmp, path)

    def load_checkpoint(self, path):
        """Восстанавливает арену и Python-состояние; возвращает заголовок."""
        ws, lib, off = self.ws, self.lib, self.ws._cuda["off"]
        with open(path, "rb") as f:
            if f.read(8) != CKPT_MAGIC:
                raise ValueError(f"{path}: не FUGA2CKP")
            hlen = int.from_bytes(f.read(4), "little")
            if not 0 < hlen < (1 << 20):
                raise ValueError(f"{path}: плохая длина заголовка {hlen}")
            header = json.loads(f.read(hlen))
            blobs = {}
            for name, nbytes in header["sections"]:
                raw = f.read(nbytes)
                if len(raw) != nbytes:
                    raise ValueError(f"{path}: короткое чтение секции {name}")
                blobs[name] = raw
        if header.get("format_version") != CHECKPOINT_VERSION:
            raise ValueError(f"{path}: нужен формат v2, есть {header.get('format_version')}")
        if header["dim"] != self.dim:
            raise ValueError(f"{path}: dim {header['dim']} != {self.dim}")
        if header["backend"] != ws.backend or header["context_mode"] != ws.context_mode:
            raise ValueError(f"{path}: backend/context_mode не совпадают")
        if header["io"] != len(ws.hc_io) or header["ctrl"] != len(ws._cuda["ctrl"]):
            raise ValueError(f"{path}: размеры io/ctrl не совпадают")

        io = array.array("f")
        io.frombytes(blobs["io"])
        ws.hc_io[:] = io
        self._push(off["io"], io)
        ctrl = array.array("q")
        ctrl.frombytes(blobs["ctrl"])
        ws._cuda["ctrl"][:] = ctrl
        self._push(off["ctrl"], ctrl)
        head = array.array("f")
        head.frombytes(blobs["head"])
        self._push(off["bh_w"], head)
        for name, dst in (("bh_m1", "bh_m1"), ("bh_m2", "bh_m2")):
            buf = array.array("f")
            buf.frombytes(blobs[name])
            self._push(off[dst], buf)
        ws._bh_t = int(header["bh_t"])
        if blobs.get("mamba_h"):
            restored = array.array("f")
            restored.frombytes(blobs["mamba_h"])
            if ws._mamba_state is not None:
                ws._mamba_state["h"][:] = restored
            else:
                ws._pending_mamba_h = restored

        stack_raw = blobs["stack"]
        if len(stack_raw) != self.stack_len:
            raise ValueError(f"{path}: stack {len(stack_raw)} != {self.stack_len}")
        self._push(self.stack_offset, array.array("B", stack_raw))

        hc_ctrl = array.array("q")
        hc_ctrl.frombytes(blobs["hc_ctrl"])
        ws.hc_ctrl[:] = hc_ctrl
        for name, dst, dt in (("vsa_w", self._w, np.float32),
                             ("vsa_m", self._w_m, np.float32),
                             ("vsa_v", self._w_v, np.float32)):
            buf = np.frombuffer(blobs[name], dtype=dt)
            dst[...] = buf.reshape(dst.shape)
        self._w_t_valid = False
        # W_kd: секции опциональны - старый чекпойнт без них оставляет I.
        for name, dst in (("kd_w", self._kd_w), ("kd_m", self._kd_m),
                          ("kd_v", self._kd_v)):
            if name in blobs:
                dst[...] = np.frombuffer(blobs[name], dtype=np.float32).reshape(dst.shape)
        ws.hj_bw[:] = array.array("d", blobs["hj_bw"])
        ws.hj_off[:] = array.array("q", blobs["hj_off"])
        meta = header.get("unified", {})
        traj = array.array("Q")
        traj.frombytes(blobs["hj_traj"])
        n = int(meta.get("hj_traj_len", len(traj) // len(self.jepa.pred)))
        self.jepa.traj = [array.array("Q", traj[i * len(self.jepa.pred):
                                          (i + 1) * len(self.jepa.pred)])
                          for i in range(n)]
        self.jepa.pred = array.array("Q")
        self.jepa.pred.frombytes(blobs["hj_pred"])
        self.jepa.skips = int(meta.get("jepa_skips", 0))
        # loop_step_emb, beta_k и их моменты: секции опциональны - старый
        # чекпойнт без них оставляет инициализацию.
        for name, dst in (("loop_emb", self._loop_emb), ("loop_m", self._loop_emb_m),
                          ("loop_v", self._loop_emb_v),
                          ("loop_beta", self._loop_beta),
                          ("loop_beta_m", self._loop_beta_m),
                          ("loop_beta_v", self._loop_beta_v)):
            if name in blobs:
                buf = np.frombuffer(blobs[name], dtype=np.float32)
                if buf.size != dst.size:
                    raise ValueError(f"{path}: {name} {buf.size} != {dst.size} "
                                     f"(loop_steps={self.loop_steps})")
                dst[...] = buf.reshape(dst.shape)
        self._loop_t = int(meta.get("loop_t", 0))
        self._loop_beta_t = int(meta.get("beta_t", 0))
        # H-Net-веса: секции опциональны - старый чекпойнт оставляет инициализацию.
        if self.hnet is not None:
            hn = self.hnet
            for name, dst in (("hnet_wq", hn.w_q), ("hnet_wk", hn.w_k),
                              ("hnet_mq", hn._mq), ("hnet_vq", hn._vq),
                              ("hnet_mk", hn._mk), ("hnet_vk", hn._vk)):
                if name in blobs:
                    dst[...] = np.frombuffer(blobs[name], dtype=np.float32).reshape(dst.shape)
            hn._t = int(meta.get("hnet_t", 0))
            for name, attr in (("hnet_bias", "boundary_bias"), ("hnet_mb", "_mb"),
                               ("hnet_vb", "_vb")):
                if name in blobs:
                    setattr(hn, attr, np.frombuffer(blobs[name], dtype=np.float64)[0])
            hn._tb = int(meta.get("hnet_tb", 0))
        self._vsa_t = int(meta.get("vsa_t", 0))
        self._kd_t = int(meta.get("kd_t", 0))
        self.step_count = int(header["step"])
        self.metrics = {}
        return header

    def probe(self):
        """Детерминированный forward-пробник для сверки save->load (без обучения)."""
        window = bytes(((i * 37 + 11) & 0xFF) for i in range(self.L))
        self._window = np.frombuffer(window, dtype=np.uint8)
        prefix_bits, _, _ = self._encode_prefixes(window)
        m_in = self._project_sequence(prefix_bits)
        out = self._loop_forward(m_in)
        ctx = out[-1].copy()
        ctx_n = self._norm_forward(ctx)
        return float(self.ws.byte_head_loss(array.array("f", ctx_n.tobytes()), 65))
