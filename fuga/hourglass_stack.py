"""HourglassStack: CUDA-реализация Hourglass-контекста в резидентной арене.

Зеркало раскладок cpp/cuda/hourglass_block.cu (контракт - h-файл и .cu):
  p / dp: conv_b_w[4Db] | conv_b_b[Db] | down_w[Db·Dm] | down_b[Dm] |
          phase[4Db] | up_w[Dm·Db] | up_b[Db] | intra_w[4Db] | intra_b[Db] |
          на слой: norm[Dm] | conv_w[4Dm] | conv_b[Dm] | gate_w[4Dm] |
                   gate_b[Dm] | a_logit[Dm] | out_w[Dm·Dm]
  ws:     чекпойнты forward (см. .cu), размер - lib.fuga_cuda_hourglass_ws_floats
Модуль владеет только своими участками арены; ареной - FugaWorkspace.

Интерфейс совпадает с MambaStack.forward/backward/adamw/_grad_entries, чтобы
UnifiedStack (петля, клиппинг, чекпоинты) не ветвился по context_mode.
Схема поведения - фазовый апсемплинг из numpy-эталона fuga/hourglass.py:
up[t] = tmp[t/4] + phase[t%4] (фаза по абсолютной позиции окна).
"""
import array
import ctypes

import numpy as np


class HourglassStack:
    """Один Hourglass-модуль [L, Db] -> [L, Db] в арене (веса, градиенты, AdamW)."""

    def __init__(self, lib, arena_off, L=256, dim_byte=32, dim_mid=16, layers=2, seed=0,
                 chunking="fixed", jspace=False):
        """chunking: 'fixed' - P=4; 'spacebyte' - чанки по маске разделителей.
        jspace=True - J-Space Hub (K=24, Top-8) в узком месте после ствола."""
        if L % 4 != 0:
            raise ValueError(f"L: нужен кратный 4, есть {L}")
        if chunking not in ("fixed", "spacebyte"):
            raise ValueError(f"chunking: {chunking!r} (ожидается fixed|spacebyte)")
        self.chunking = chunking
        self.jspace = bool(jspace)
        self.lambda_cos = 0.0  # множитель JEPA-лосса J-головы (0 - выключена)
        self.last_jepa_loss = float("nan")
        self.coh_lambda = 0.0  # множитель штрафа когерентности слотов
        self.last_coh_loss = float("nan")
        self.lib = lib
        self.L = int(L)
        self.dim = int(dim_byte)  # имя как у MambaStack (вход/выход [L, dim])
        self.dim_mid = int(dim_mid)
        self.layers = int(layers)
        self.seed = int(seed)
        # argtypes должен покрывать ВСЕ параметры C-сигнатуры: иначе хвостовой
        # аргумент (layers/out_off) конвертируется default c_int в 64-битный
        # слот с мусором в старших битах -> недетерминированный BAD_ARG/циклы
        lib.fuga_cuda_hourglass_forward_arena.argtypes = [ctypes.c_int64] * 9
        lib.fuga_cuda_hourglass_backward_arena.argtypes = [ctypes.c_int64] * 11
        lib.fuga_cuda_hourglass_forward_spacebyte_arena.argtypes = [ctypes.c_int64] * 10
        lib.fuga_cuda_hourglass_backward_spacebyte_arena.argtypes = [ctypes.c_int64] * 12
        lib.fuga_cuda_hourglass_p_floats.argtypes = [ctypes.c_int64] * 3
        lib.fuga_cuda_hourglass_ws_floats.argtypes = [ctypes.c_int64] * 4
        lib.fuga_cuda_hourglass_layer_off.argtypes = [ctypes.c_int64] * 3
        lib.fuga_cuda_hourglass_js_off.argtypes = [ctypes.c_int64] * 3
        lib.fuga_cuda_hourglass_p_floats.restype = ctypes.c_int64
        lib.fuga_cuda_hourglass_ws_floats.restype = ctypes.c_int64
        lib.fuga_cuda_hourglass_layer_off.restype = ctypes.c_int64
        lib.fuga_cuda_hourglass_js_off.restype = ctypes.c_int64
        lib.fuga_cuda_upload.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        lib.fuga_cuda_download.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        lib.fuga_cuda_adamw_arena.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_int64,
                                                                   ctypes.c_void_p]
        lib.fuga_cuda_norm2_arena.argtypes = [ctypes.c_int64] * 3
        lib.fuga_cuda_clip_scale_arena.argtypes = [ctypes.c_int64, ctypes.c_double,
                                                  ctypes.c_int64]
        lib.fuga_cuda_grad_scale_arena.argtypes = [ctypes.c_int64] * 3

        self.p_floats = lib.fuga_cuda_hourglass_p_floats(self.dim, self.dim_mid,
                                                        self.layers)
        self.ws_floats = lib.fuga_cuda_hourglass_ws_floats(
            self.L, self.dim, self.dim_mid, self.layers)
        if self.p_floats <= 0 or self.ws_floats <= 0:
            raise ValueError("HourglassStack: неверные размеры")

        # крупные области: p | dp | m | v | ws | clip(double+float) |
        # io: x | out | dy | dx ([L, dim] каждая) | starts [M] int32 (spacebyte)
        cursor = (arena_off + 255) // 256 * 256
        n_io = self.L * self.dim
        self.off = {}
        for name, count in (("p", self.p_floats), ("dp", self.p_floats),
                            ("m", self.p_floats), ("v", self.p_floats),
                            ("ws", self.ws_floats), ("clip", 3),
                            ("io_x", n_io), ("io_out", n_io),
                            ("io_dy", n_io), ("io_dx", n_io),
                            ("starts", self.L // 4)):
            self.off[name] = cursor
            cursor += count * 4
        self.end = cursor  # конец участка арены (как у MambaStack)

        # смещения параметров внутри p: аккумулятор петли и клиппинг адресуют
        # градиенты по именам из _grad_entries(), а не одним блоком
        self._register_param_offsets()
        self._init_weights()

    def _register_param_offsets(self):
        """off[<param>] - параметр в p; off[g_<param>] - тот же слот в dp.

        _grad_entries() отдаёт имена g_*: аккумулятор петли и клиппинг адресуют
        именно градиенты (как у MambaStack, где имена градиентов отдельные).
        """
        Db, Dm = self.dim, self.dim_mid
        head = [("conv_b_w", 4 * Db), ("conv_b_b", Db), ("down_w", Db * Dm),
                ("down_b", Dm), ("phase", 4 * Db), ("up_w", Dm * Db), ("up_b", Db),
                ("intra_w", 4 * Db), ("intra_b", Db)]
        names = [(n, c) for n, c in head]
        names += [(f"l{li}_{part}", count)
                  for li in range(self.layers) for part, count in self._layer_entries()]
        names += [(f"js_{part}", count) for part, count in self._js_entries()]
        cursor = self.off["p"]
        for name, count in names:
            self.off[name] = cursor
            self.off[f"g_{name}"] = self.off["dp"] + (cursor - self.off["p"])
            cursor += count * 4
        # "head" - весь головной блок целиком (имя записи в _grad_entries)
        self.off["g_head"] = self.off["g_conv_b_w"]
        # имена как у MambaStack: double-аккумулятор нормы и float-коэффициент клипа
        self.off["clip_acc"] = self.off["clip"]
        self.off["clip_scale"] = self.off["clip"] + 8
        if cursor != self.off["p"] + self.p_floats * 4:
            raise RuntimeError(f"HourglassStack: раскладка {cursor - self.off['p']} != p "
                               f"{self.p_floats * 4} байт")

    def _layer_entries(self):
        Dm = self.dim_mid
        return (("norm", Dm), ("conv_w", 4 * Dm), ("conv_b", Dm),
                ("gate_w", 4 * Dm), ("gate_b", Dm), ("a_logit", Dm),
                ("out_w", Dm * Dm))

    def _js_entries(self):
        """J-Space Hub: K=24 фиксирован, как kJSlots в hourglass_block.cu."""
        Dm = self.dim_mid
        return (("U", Dm * 24), ("b", 24), ("W_g", Dm * Dm), ("b_g", Dm),
                ("W_b", Dm * Dm), ("b_b", Dm), ("W_pred", Dm * Dm))

    def _init_weights(self):
        rng = np.random.default_rng(self.seed)
        p = self.params_view()
        p[:] = 0.0
        Db, Dm = self.dim, self.dim_mid

        def block(arena_off, count, scale):
            i = (arena_off - self.off["p"]) // 4
            p[i:i + count] = (rng.standard_normal(count) * scale).astype(np.float32)

        block(self.off["conv_b_w"], 4 * Db, 0.5)
        block(self.off["down_w"], Db * Dm, 1.0 / np.sqrt(Db))
        block(self.off["phase"], 4 * Db, 0.02)
        block(self.off["up_w"], Dm * Db, 1.0 / np.sqrt(Dm))
        block(self.off["intra_w"], 4 * Db, 0.5)
        for li in range(self.layers):
            self._fill(p, self.off[f"l{li}_norm"], Dm, 1.0)       # RMSNorm gain
            block(self.off[f"l{li}_conv_w"], 4 * Dm, 0.5)
            block(self.off[f"l{li}_gate_w"], 4 * Dm, 0.5)
            self._fill(p, self.off[f"l{li}_a_logit"], Dm, 3.0)    # σ(3) ≈ 0.95
            block(self.off[f"l{li}_out_w"], Dm * Dm, 1.0 / np.sqrt(Dm))
        if self.jspace:
            # как JSpaceHub в fuga/hourglass.py: U ~ N/√Dm, W_g/W_b ~ N/√Dm,
            # W_pred = 0.5·I; js-блок лежит в хвосте p (см. _js_entries)
            block(self.off["js_U"], Dm * 24, 1.0 / np.sqrt(Dm))
            block(self.off["js_W_g"], Dm * Dm, 1.0 / np.sqrt(Dm))
            block(self.off["js_W_b"], Dm * Dm, 1.0 / np.sqrt(Dm))
            # b/b_g/b_b - нули: арена общая, иначе остаётся мусор прошлого прогона
            p[self.off["js_b"]:self.off["js_b"] + 24] = 0.0
            p[self.off["js_b_g"]:self.off["js_b_g"] + Dm] = 0.0
            p[self.off["js_b_b"]:self.off["js_b_b"] + Dm] = 0.0
            i = (self.off["js_W_pred"] - self.off["p"]) // 4
            p[i:i + Dm * Dm] = (0.5 * np.eye(Dm)).ravel()
        self._upload("p", p)

    def _fill(self, p, arena_off, count, value):
        i = (arena_off - self.off["p"]) // 4
        p[i:i + count] = value

    # --- доступ к арене ---------------------------------------------------
    def params_view(self):
        """np.float32-копия параметров [p_floats]."""
        return self.download_at(self.off["p"], self.p_floats)

    def grads_view(self):
        """np.float32-копия градиентов [p_floats]."""
        return self.download_at(self.off["dp"], self.p_floats)

    def _upload(self, name, arr):
        """H2D в область name; array.array - байты как есть (double для clip_acc),
        numpy/списки - float32."""
        if isinstance(arr, array.array):
            raw = np.frombuffer(memoryview(arr), dtype=np.uint8)
        else:
            raw = np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).view(
                np.uint8).ravel()
        self._upload_to(self.off[name], raw)

    def _download(self, name, count):
        """D2H из области name -> array.array('f') (формат MambaStack)."""
        return array.array("f", self.download_at(self.off[name], count).tobytes())

    def _grad_entries(self):
        """(имя градиента, число) - имена g_*, смещения в off указывают на dp."""
        yield "g_head", self._head_params()
        for li in range(self.layers):
            for part, count in self._layer_entries():
                yield f"g_l{li}_{part}", count
        if self.jspace:
            for part, count in self._js_entries():
                yield f"g_js_{part}", count

    def _head_params(self):
        Db, Dm = self.dim, self.dim_mid
        return 4 * Db + Db + Db * Dm + Dm + 4 * Db + Dm * Db + Db + 4 * Db + Db

    # --- проход -----------------------------------------------------------
    def forward(self, x, tokens=None):
        """x [L, dim] -> array.array('f') [L·dim] (формат MambaStack).

        tokens [L] - байтовые коды окна; обязательны при chunking='spacebyte'.
        """
        x_off, out_off = self.off["io_x"], self.off["io_out"]
        xb = np.ascontiguousarray(x, dtype=np.float32).reshape(self.L, self.dim)
        self._upload_to(x_off, xb)
        js = int(self.jspace)
        if self.chunking == "spacebyte":
            self._upload_starts(tokens)
            rc = self.lib.fuga_cuda_hourglass_forward_spacebyte_arena(
                x_off, self.off["p"], self.off["ws"], self.off["starts"], self.L,
                self.dim, self.dim_mid, self.layers, out_off, js)
        else:
            rc = self.lib.fuga_cuda_hourglass_forward_arena(
                x_off, self.off["p"], self.off["ws"], self.L, self.dim, self.dim_mid,
                self.layers, out_off, js)
        assert rc == 0, f"hourglass_forward rc={rc}"
        if self.jspace:
            # хвост js-области ws: tail[0]=loss_jepa, tail[1]=lambda_cos,
            # tail[2]=loss_coh, tail[3]=lambda_coh
            self._upload_to(self._js_tail_off() + 4, np.array(
                [self.lambda_cos, 0.0, self.coh_lambda], dtype=np.float32))
        return self._download_at(out_off, self.L * self.dim)

    def _js_tail_off(self):
        """Байтовое смещение tail[0..7] js-области ws (loss, lambda_cos).

        js_ws: alpha[M·24] | jh | h_in | d_jh [M·Dm каждый] | tail[8];
        хвост js-области - конец всего ws, поэтому отсчёт от ws_floats.
        """
        M = self.L // 4
        js = self.ws_floats - (M * 24 + 4 * M * self.dim_mid + 8)
        return self.off["ws"] + (js + M * 24 + 3 * M * self.dim_mid) * 4

    def _upload_starts(self, tokens):
        """Начала чанков SpaceByte по байтам окна -> int32 в арене.

        tokens [L] - байтовые коды окна (0..255). Маска детерминирована,
        поэтому backward переиспользует starts из forward.
        """
        from fuga.hourglass import chunk_starts
        if tokens is None:
            raise ValueError("spacebyte: нужны байтовые коды окна (tokens)")
        tok = np.asarray(tokens).ravel()
        if tok.size != self.L:
            raise ValueError(f"tokens: нужен [{self.L}], есть {tok.shape}")
        starts = chunk_starts(tok.astype(np.int64), self.L // 4).astype(np.int32)
        self._upload_to(self.off["starts"], starts)

    def backward(self, d):
        """d [L, dim] -> dL/dx [L, dim] (array.array('f')); копит dp.

        Вход последнего forward должен остаться в арене (он там остаётся).
        """
        x_off, dy_off, dx_off = self.off["io_x"], self.off["io_dy"], self.off["io_dx"]
        db = np.ascontiguousarray(d, dtype=np.float32).reshape(self.L, self.dim)
        self._upload_to(dy_off, db)
        js = int(self.jspace)
        if self.chunking == "spacebyte":
            # starts загружены forward-ом: маска детерминирована по окну
            rc = self.lib.fuga_cuda_hourglass_backward_spacebyte_arena(
                x_off, self.off["p"], self.off["ws"], self.off["starts"], dy_off,
                self.off["dp"], dx_off, self.L, self.dim, self.dim_mid, self.layers,
                js)
        else:
            rc = self.lib.fuga_cuda_hourglass_backward_arena(
                x_off, self.off["p"], self.off["ws"], dy_off, self.off["dp"], dx_off,
                self.L, self.dim, self.dim_mid, self.layers, js)
        assert rc == 0, f"hourglass_backward rc={rc}"
        if self.jspace:
            base = self._js_tail_off()
            if self.lambda_cos > 0:
                self.last_jepa_loss = float(self.download_at(base, 1)[0])
            if self.coh_lambda > 0:
                self.last_coh_loss = float(self.download_at(base + 8, 1)[0])
        return self._download_at(dx_off, self.L * self.dim)

    def adamw(self, step, lr=1e-3, wd=0.01, clip=1.0):
        """AdamW по всем параметрам; clip - глобальная норма (None - без клипа)."""
        if clip is not None:
            acc, scale = self.off["clip_acc"], self.off["clip_scale"]
            self.lib.fuga_cuda_norm2_arena(self.off["dp"], self.p_floats, acc)
            self.lib.fuga_cuda_clip_scale_arena(acc, clip, scale)
            self.lib.fuga_cuda_grad_scale_arena(self.off["dp"], self.p_floats, scale)
        hparams = array.array("f", [lr, 0.9, 0.999, 1e-8, wd])
        rc = self.lib.fuga_cuda_adamw_arena(
            self.off["p"], self.off["dp"], self.off["m"], self.off["v"],
            self.p_floats, step, ctypes.c_void_p(hparams.buffer_info()[0]))
        assert rc == 0, f"adamw rc={rc}"

    # --- низкоуровневые утилиты --------------------------------------------
    def _upload_to(self, arena_off, arr):
        arr = np.ascontiguousarray(arr)
        nbytes = int(arr.size * arr.itemsize)
        rc = self.lib.fuga_cuda_upload(arena_off, arr.ctypes.data_as(ctypes.c_void_p),
                                      nbytes)
        assert rc == 0, f"upload({arena_off}) rc={rc}"

    def download_at(self, arena_off, count):
        buf = np.empty(count, dtype=np.float32)
        rc = self.lib.fuga_cuda_download(arena_off, buf.ctypes.data_as(ctypes.c_void_p),
                                        count * 4)
        assert rc == 0, f"download({arena_off}) rc={rc}"
        return buf

    def _download_at(self, arena_off, count):
        return array.array("f", self.download_at(arena_off, count).tobytes())

    def upload_at(self, arena_off, arr):
        self._upload_to(arena_off, np.ascontiguousarray(arr, dtype=np.float32))
