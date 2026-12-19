"""FugaWorkspace: единственный владелец буферов и точка входа в ядра Mojo.

Контракт обмена: docs/ABI_CONTRACT.md.
"""
import array
import ctypes
import os
import sys

DIM = 768
SEED = 0x9E3779B97F4A7C15
SDR_DIM = 8192
SDR_WORDS = 128

_KERNELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CUDA_LIB = os.path.join(_ROOT, "cpp", "cuda", "build", "libfuga_cuda.so")
def _arena_bytes():
    """Размер резидентной арены: FUGA_ARENA_MIB (MiB), по умолчанию 2048.

    Арена одна на процесс (fuga_cuda_init глобален), поэтому размер задаётся
    окружением до старта: на 6 GB GPU - 2048, на T4 15 GB - 9216.
    """
    mib = int(os.environ.get("FUGA_ARENA_MIB", "2048"))
    if mib <= 0:
        raise ValueError(f"FUGA_ARENA_MIB должен быть > 0, есть {mib}")
    return mib * 1024 * 1024


_CUDA_ARENA_BYTES = _arena_bytes()  # 40M-стек: веса+градиенты+2 момента не влезают в 512 МБ


def cuda_available():
    """GPU-бэкенд доступен, если собрана libfuga_cuda.so и init арены прошёл."""
    if not os.path.exists(_CUDA_LIB):
        return False
    try:
        lib = ctypes.CDLL(_CUDA_LIB)
        lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
        lib.fuga_cuda_init.restype = ctypes.c_int
        return lib.fuga_cuda_init(_CUDA_ARENA_BYTES) == 0
    except OSError:
        return False


def seed_as_int64(seed):
    """ABI: 64-битный seed едет как знаковый int64 (дополнение до двух)."""
    return seed - (1 << 64) if seed >= (1 << 63) else seed


def import_kernels():
    """Импортирует .mojo-ядра из fuga/kernels (компиляцию делает mojo.importer)."""
    if _KERNELS_DIR not in sys.path:
        sys.path.insert(0, _KERNELS_DIR)
    import mojo.importer  # noqa: F401

    import byte_basis
    import hierarchical_jepa
    import hybrid_core
    import latent_jepa
    import memory_store
    import sdr_encoder
    import sdr_index

    return byte_basis, sdr_encoder, sdr_index, latent_jepa, memory_store, hierarchical_jepa, hybrid_core


class FugaWorkspace:
    """Предвыделенные буферы под один проход; памятью владеет только этот объект."""

    def __init__(self, dim=DIM, seed=SEED, top_k=5, backend="cpu", context_mode="window"):
        self.dim = dim
        self.top_k = top_k
        # context_mode: "window" - прежний кольцевой контекст (эталон),
        # "mamba" - непрерывное SSM-состояние, сжатый контекст идёт в hc_step,
        # "hourglass" - пирамида 256 -> 64 -> 256 (UnifiedStack строит свой модуль)
        if context_mode not in ("window", "mamba", "hourglass"):
            raise ValueError(f"context_mode: {context_mode!r} (ожидается window|mamba|hourglass)")
        self.context_mode = context_mode
        self._mamba_state = None
        # backend="cuda" с автоматическим откатом на Mojo, если GPU недоступен
        self.backend = backend if backend == "cuda" and cuda_available() else "cpu"
        self._cuda = None
        (self.byte_basis, self.sdr_encoder, self.sdr_index, self.latent_jepa,
         self.memory_store, self.hierarchical_jepa, self.hybrid_core) = import_kernels()
        self.bits_buf = array.array("Q", [0] * SDR_WORDS)
        self.proj_table = array.array("f", bytes(4 * SDR_DIM * dim))
        self.latent_buf = array.array("f", [0.0] * dim)
        self.query_buf = array.array("Q", [0] * SDR_WORDS)
        # out: Int64 idx[top_k] | Float64 score[top_k] | Int64 count
        self.top_out = array.array("q", [0] * (2 * top_k + 1))
        # Стадия 2: W и P - единичные, как LatentPredictor::new.
        self.w_buf = array.array("f", [0.0] * (dim * dim))
        self.p_buf = array.array("f", [0.0] * (dim * dim))
        for i in range(dim):
            self.w_buf[i * dim + i] = 1.0
            self.p_buf[i * dim + i] = 1.0
        self.out_buf = array.array("f", [0.0] * dim)
        # ctrl: [lr, stride, cap_every, updates]
        self.ctrl_buf = array.array("d", [0.0, 4.0, 50.0, 0.0])
        # Стадия 3: параметры поиска в памяти и выходные буферы
        self.mem_ctrl = array.array("q", [SDR_WORDS, 0, 0, 0])
        self.mem_out = array.array("q", [0] * (2 * 128 + 1))
        self.ctx_codes = array.array("q", [0] * (2 * 128 * 17 + 1))
        # Стадия 4: H-JEPA, 3 уровня (ctx_len 4/3/2, PERM_EXPANSION 4)
        self.hj_dim = SDR_DIM
        self.hj_ctx_len = (4, 3, 2)
        # у каждого уровня свои массивы с индексацией от 0 (Rust: level.perm_offsets)
        hj_perm, hj_bw = [], []
        for li, cl in enumerate(self.hj_ctx_len):
            hj_perm.extend(max(((i * 977 + 13 + li * 101) % SDR_DIM), 1) for i in range(cl * 4))
            hj_bw.extend((i - 3.0) / 7.0 for i in range(cl * 4))
        self.hj_perm = array.array("q", hj_perm)
        self.hj_bw = array.array("d", hj_bw)
        self.hj_off = array.array("q", [SDR_DIM, 0])
        base = 0
        for cl in self.hj_ctx_len:
            self.hj_off.extend([base, cl, 0])
            base += cl * 4
        self.hj_out = array.array("Q", [0] * (3 * SDR_WORDS))
        self.hj_raw = array.array("d", [0.0] * SDR_DIM)
        self.hj_losses = array.array("d", [0.0, 0.0, 0.0])
        # Стадия 6: HybridCore. io-арена (z_ctx, z_target, hv, w_local, w_patch,
        # p_owm, kan_w, patch_ctx, patch_tgt, errs) + scratch-арена + ctrl.
        hj_kan = dim * dim * 5
        self.hc_io = array.array("f", [0.0] * (2 * dim + SDR_WORDS * 2 + 3 * dim * dim + hj_kan + 2 * dim + 3))
        self.hc_off = {
            "w_local": 2 * dim + SDR_WORDS * 2,
            "w_patch": 2 * dim + SDR_WORDS * 2 + dim * dim,
            "p_owm": 2 * dim + SDR_WORDS * 2 + 2 * dim * dim,
            "kan_w": 2 * dim + SDR_WORDS * 2 + 3 * dim * dim,
        }
        self.hc_off["patch_ctx"] = self.hc_off["kan_w"] + hj_kan
        self.hc_off["patch_tgt"] = self.hc_off["patch_ctx"] + dim
        self.hc_off["errs"] = self.hc_off["patch_tgt"] + dim
        for i in range(dim):
            self.hc_io[self.hc_off["w_local"] + i * dim + i] = 1.0
            self.hc_io[self.hc_off["p_owm"] + i * dim + i] = 1.0
        self.hc_arena = array.array("f", [0.0] * (7 * dim + dim * 5 + 3 * 16 * dim + dim * dim + 16 * dim + 4 * dim))
        self.hc_ctrl = array.array("q", [0] * 11)
        self.hc_ctrl[0], self.hc_ctrl[1] = 500, 1000
        self.hc_ctrl[2], self.hc_ctrl[3] = 10, 10
        self.hc_ctrl[4] = 1
        self.hc_ctrl[8] = 10
        self.bits_addr, _ = self.bits_buf.buffer_info()
        self.proj_addr, _ = self.proj_table.buffer_info()
        self.latent_addr, _ = self.latent_buf.buffer_info()
        self.query_addr, _ = self.query_buf.buffer_info()
        self.top_addr, _ = self.top_out.buffer_info()
        self.w_addr, _ = self.w_buf.buffer_info()
        self.p_addr, _ = self.p_buf.buffer_info()
        self.out_addr, _ = self.out_buf.buffer_info()
        self.ctrl_addr, _ = self.ctrl_buf.buffer_info()
        self.mem_ctrl_addr, _ = self.mem_ctrl.buffer_info()
        self.mem_out_addr, _ = self.mem_out.buffer_info()
        self.ctx_codes_addr, _ = self.ctx_codes.buffer_info()
        self.hj_off_addr, _ = self.hj_off.buffer_info()
        self.hj_bw_addr, _ = self.hj_bw.buffer_info()
        self.hj_perm_addr, _ = self.hj_perm.buffer_info()
        self.hj_out_addr, _ = self.hj_out.buffer_info()
        self.hj_raw_addr, _ = self.hj_raw.buffer_info()
        self.hj_losses_addr, _ = self.hj_losses.buffer_info()
        self.hc_io_addr, _ = self.hc_io.buffer_info()
        self.hc_arena_addr, _ = self.hc_arena.buffer_info()
        self.hc_ctrl_addr, _ = self.hc_ctrl.buffer_info()
        self.sdr_encoder.build_projection(seed_as_int64(seed), self.proj_addr, dim)
        if self.backend == "cuda":
            # после того как все адреса hc_* известны
            self._cuda = self._init_cuda()
            if self._cuda is None:
                self.backend = "cpu"

    def encode_and_project(self, byte_val):
        """u8 -> bits_buf -> latent_buf без аллокаций в горячем пути."""
        self.byte_basis.byte_basis(byte_val, self.bits_addr)
        self.sdr_encoder.encode(self.bits_addr, self.proj_addr, self.latent_addr, self.dim)
        return self.latent_buf

    def search(self, nodes_buf, n, top_k=None):
        """SdrIndex::search в предвыделенные буферы: [(index, score)] по убыванию."""
        if top_k is None:
            top_k = self.top_k
        k = max(top_k, 1)
        if len(self.top_out) < 2 * k + 1:
            self.top_out = array.array("q", [0] * (2 * k + 1))
            self.top_addr, _ = self.top_out.buffer_info()
        nodes_addr, _ = nodes_buf.buffer_info()
        rc = self.sdr_index.search(nodes_addr, n, self.query_addr, top_k, self.top_addr)
        if rc != 0:
            raise ValueError(f"sdr_index.search: rc={rc}")
        count = self.top_out[2 * k]
        scores = array.array("d", self.top_out[k:2 * k].tobytes())
        return list(zip(self.top_out[:count], scores[:count]))

    def apply_p(self, x_buf):
        """out_buf = P·x (без нормализации); x и out - разные буферы."""
        x_addr, _ = x_buf.buffer_info()
        rc = self.latent_jepa.apply_p(self.p_addr, x_addr, self.out_addr, self.dim)
        if rc != 0:
            raise ValueError(f"latent_jepa.apply_p: rc={rc}")
        return self.out_buf

    def predict_next(self, context_buf, n):
        """ctx[n] -> normalize(W·encode(structure(ctx))) в out_buf."""
        ctx_addr, _ = context_buf.buffer_info()
        rc = self.latent_jepa.predict_next(ctx_addr, n, self.proj_addr, self.w_addr, self.out_addr, self.dim)
        if rc != 0:
            raise ValueError(f"latent_jepa.predict_next: rc={rc}")
        return self.out_buf

    def learn_transition_with_p(self, context_buf, n, actual_buf, lr=0.01):
        """Widrow-Hoff дельта вдоль P·x; ctrl_buf хранит lr/stride/cap/updates."""
        self.ctrl_buf[0] = lr
        ctx_addr, _ = context_buf.buffer_info()
        actual_addr, _ = actual_buf.buffer_info()
        rc = self.latent_jepa.learn_transition_with_p(
            ctx_addr, n, actual_addr, self.proj_addr, self.w_addr, self.p_addr, self.ctrl_addr, self.dim)
        if rc != 0:
            raise ValueError(f"latent_jepa.learn_transition_with_p: rc={rc}")
        return float(self.ctrl_buf[3])

    def search_memory(self, entries_buf, n, query_buf, top_k, prompts_buf=None, n_prompts=0):
        """CPU-ветка MemoryStore::search: [(index, score)] по убыванию."""
        self.mem_ctrl[0] = SDR_WORDS
        self.mem_ctrl[1] = n
        self.mem_ctrl[2] = n_prompts
        self.mem_ctrl[3] = top_k
        entries_addr, _ = entries_buf.buffer_info()
        query_addr, _ = query_buf.buffer_info()
        prompts_addr, _ = (prompts_buf or array.array("Q")).buffer_info()
        rc = self.memory_store.memory_search(entries_addr, query_addr, prompts_addr,
                                             self.mem_ctrl_addr, self.mem_out_addr)
        if rc != 0:
            raise ValueError(f"memory_store.memory_search: rc={rc}")
        count = self.mem_out[2 * top_k]
        scores = array.array("d", self.mem_out[top_k:2 * top_k].tobytes())
        return list(zip(self.mem_out[:count], scores[:count]))

    def retrieve_context(self, entries_buf, n, query_buf, texts, docs, window=1, top_k=3):
        """Индексы окна отбирает Mojo, строку форматирует Python (владелец строк)."""
        self.mem_ctrl[0] = SDR_WORDS
        self.mem_ctrl[1] = n
        self.mem_ctrl[2] = top_k
        self.mem_ctrl[3] = window
        entries_addr, _ = entries_buf.buffer_info()
        query_addr, _ = query_buf.buffer_info()
        length = self.memory_store.context_window(entries_addr, query_addr,
                                                  self.mem_ctrl_addr, self.ctx_codes_addr)
        if length < 0:
            raise ValueError(f"memory_store.context_window: rc={length}")
        sims = dict(self.search_memory(entries_buf, n, query_buf, top_k))
        seen = set()
        lines = []
        for code in self.ctx_codes[:length - 1]:
            if code <= -2:
                idx = -2 - code
                if texts[idx] in seen:
                    continue
                seen.add(texts[idx])
                lines.append(f"[{docs[idx]} sim={sims[idx]:.3f}] {texts[idx]}")
                for delta in range(1, window + 1):
                    for nb in (idx - delta, idx + delta):
                        if 0 <= nb < n and texts[nb] not in seen:
                            seen.add(texts[nb])
                            lines.append(f"[{docs[nb]} ctx] {texts[nb]}")
            elif texts[code] not in seen:
                seen.add(texts[code])
                lines.append(f"[{docs[code]} ctx] {texts[code]}")
        return "\n".join(lines)

    def hj_predict(self, ctx_buf, n_ctx):
        """3 уровня H-JEPA: out_hv[3*128] и raw[dim]; -4 = ветка с RNG Rust."""
        ctx_addr, _ = ctx_buf.buffer_info()
        rc = self.hierarchical_jepa.hj_predict(ctx_addr, n_ctx, self.hj_off_addr,
                                              self.hj_bw_addr, self.hj_perm_addr,
                                              self.hj_out_addr, self.hj_raw_addr)
        if rc == -4:
            raise NotImplementedError("H-JEPA predict: RNG-ветка Rust не переносится")
        if rc != 0:
            raise ValueError(f"hierarchical_jepa.hj_predict: rc={rc}")
        return self.hj_out

    def hj_learn(self, ctx_buf, n_ctx, actual_buf):
        """Обучение 3 уровней; losses[3]; -3/-4 = неподдержанный режим/RNG."""
        self.hj_off[1] = n_ctx
        ctx_addr, _ = ctx_buf.buffer_info()
        actual_addr, _ = actual_buf.buffer_info()
        rc = self.hierarchical_jepa.hj_learn(ctx_addr, actual_addr, self.hj_off_addr,
                                            self.hj_bw_addr, self.hj_perm_addr,
                                            self.hj_losses_addr)
        if rc == -3:
            raise NotImplementedError("H-JEPA learn: режим не перенесён")
        if rc == -4:
            raise NotImplementedError("H-JEPA learn: RNG-ветка Rust не переносится")
        if rc != 0:
            raise ValueError(f"hierarchical_jepa.hj_learn: rc={rc}")
        return self.hj_losses

    def _init_cuda(self):
        """Резидентная CUDA-арена 512 МБ: веса, scratch и Mamba-поток.

        Раскладка выровнена по 256 байтам (кратно и 64, и 8 - без misaligned
        double), PCIe - только входы/выходы.
        """
        lib = ctypes.CDLL(_CUDA_LIB)
        lib.fuga_cuda_init.argtypes = [ctypes.c_int64]
        lib.fuga_cuda_init.restype = ctypes.c_int
        lib.fuga_cuda_upload.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        lib.fuga_cuda_download.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        lib.fuga_cuda_step_arena.argtypes = [ctypes.c_int64] * 11 + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
        lib.fuga_cuda_hybrid_step_arena.argtypes = [ctypes.c_int64] * 4
        lib.fuga_cuda_mamba_scan_arena.argtypes = [ctypes.c_int64] * 7 + [ctypes.c_int64] * 4
        lib.fuga_cuda_byte_head_step_arena.argtypes = [ctypes.c_int64] * 8 + [ctypes.c_int64] * 2
        lib.fuga_cuda_byte_head_dctx_arena.argtypes = [ctypes.c_int64] * 3 + [ctypes.c_int64] * 2
        if lib.fuga_cuda_init(_CUDA_ARENA_BYTES) != 0:
            return None
        dim = self.dim
        n = 16
        s_state = 16
        seq = 4096  # максимум длины последовательности для mamba_context
        off = {}
        cursor = 0

        def place(name, count, elem=4, align=256):
            nonlocal cursor
            cursor = (cursor + align - 1) // align * align
            off[name] = cursor
            cursor += count * elem

        # VICReg/OWM-шаг (hc_step_cuda)
        for name, count in (("z", n * dim), ("zt", n * dim), ("cov", dim * dim),
                            ("means", dim), ("stds", dim), ("grad", n * dim),
                            ("grad_proj", n * dim), ("brk", 8), ("zc", n * dim),
                            ("pair", dim * dim), ("p", dim * dim), ("a", 32 * dim)):
            place(name, count)
        # полный шаг HybridCore (hc_step_full_cuda)
        io_len = 2 * dim + 256 + 3 * dim * dim + dim * dim * 5 + 2 * dim + 3
        sc_len = (8 * dim + dim * 5 + 3 * n * dim + dim * dim + n * dim + 2 * dim * dim
                  + dim + dim + 2 * dim + n * dim + 7 + dim + dim + dim * dim + n * dim
                  + 2 * dim + dim)
        place("io", io_len)
        place("sc", sc_len)
        place("ctrl", 12, elem=8)
        # Mamba-поток (mamba_context)
        place("x", seq * dim)
        place("m_a", dim * s_state)
        place("m_b", dim * s_state)
        place("m_c", dim * s_state)
        place("m_delta", dim)
        place("m_h", dim * s_state)
        place("m_y", seq * dim)
        # байтовая голова (Стадия 8.3): W[256×dim], m1/m2, logits, loss, target, ctrl
        place("bh_w", 256 * dim)
        place("bh_m1", 256 * dim)
        place("bh_m2", 256 * dim)
        place("bh_logits", 512)  # градиент + сырые логиты
        place("bh_loss", 1)
        place("bh_target", 1)
        place("bh_ctrl", 8)
        place("bh_ctx", dim)
        place("bh_dctx", dim)
        if cursor > _CUDA_ARENA_BYTES:
            return None
        self._cuda_layout_bytes = cursor
        # байтовая голова инициализируется детерминированно (масштаб как nn.Linear)
        head = array.array("f", [(((i * 2654435761) % 1000) / 1000.0 - 0.5) * 0.07
                                for i in range(256 * dim)])
        zeros = array.array("f", [0.0] * (256 * dim))
        lib.fuga_cuda_upload(off["bh_w"], ctypes.c_void_p(head.buffer_info()[0]),
                             256 * dim * 4)
        lib.fuga_cuda_upload(off["bh_m1"], ctypes.c_void_p(zeros.buffer_info()[0]),
                             256 * dim * 4)
        lib.fuga_cuda_upload(off["bh_m2"], ctypes.c_void_p(zeros.buffer_info()[0]),
                             256 * dim * 4)
        self._bh_t = 1
        # веса шага стартуют как в hc_io: w_local/w_patch = 0, p_owm = I,
        # kan_w = 0 (иначе арена стартует с нулевой матрицей и врёт паритет)
        lib.fuga_cuda_upload(off["p"], ctypes.c_void_p(self.hc_io_addr + self.hc_off["p_owm"] * 4),
                             dim * dim * 4)
        lib.fuga_cuda_upload(off["io"] + self.hc_off["w_local"] * 4,
                             ctypes.c_void_p(self.hc_io_addr + self.hc_off["w_local"] * 4),
                             3 * dim * dim * 4)
        ctrl = array.array("q", [0] * 12)
        ctrl[0], ctrl[1] = self.hc_ctrl[0], self.hc_ctrl[1]
        ctrl[2], ctrl[3] = self.hc_ctrl[2], self.hc_ctrl[3]
        return {"lib": lib, "off": off, "ctrl": ctrl,
                "fctrl": array.array("f", [0.0, 1.0, 0.04, 1.0 / dim ** 0.5, 1e-4, 0.1])}

    def hc_step(self, z_ctx, z_target, hv_buf=None, patch_ctx=None, patch_tgt=None,
                lr_w=0.01, lr_kan=0.01, lr_patch=0.01):
        """HybridCore::step: (err_w², err_kan², err_patch²); буферы предвыделены."""
        dim = self.dim
        self.hc_io[0:dim] = z_ctx
        self.hc_io[dim:2 * dim] = z_target
        if hv_buf is not None:
            self.hc_io[2 * dim:2 * dim + SDR_WORDS * 2] = array.array("f", hv_buf.tobytes())
        self.hc_ctrl[10] = 1 if hv_buf is not None else 0
        self.hc_ctrl[9] = 1 if patch_ctx is not None and patch_tgt is not None else 0
        if self.hc_ctrl[9]:
            self.hc_io[self.hc_off["patch_ctx"]:self.hc_off["patch_ctx"] + dim] = patch_ctx
            self.hc_io[self.hc_off["patch_tgt"]:self.hc_off["patch_tgt"] + dim] = patch_tgt
        self.hc_ctrl[2] = int(lr_w * 1000)
        self.hc_ctrl[3] = int(lr_kan * 1000)
        self.hc_ctrl[8] = int(lr_patch * 1000)
        rc = self.hybrid_core.hybrid_core_step(self.hc_io_addr, self.hc_ctrl_addr, self.hc_arena_addr)
        if rc != 0:
            raise ValueError(f"hybrid_core.hybrid_core_step: rc={rc}")
        e = self.hc_off["errs"]
        return tuple(self.hc_io[e:e + 3])

    def hc_step_cuda(self, z_ctx, z_target, patch_ctx=None):
        """Сквозной GPU-шаг: VICReg-батч + проекция ∇_W·P + OWM FP64 в арене.

        Через PCIe - только входные/выходные векторы (768 float32 = 3 КБ) и
        скалярные метрики; веса P и батч 16x768 резидентны в арене.
        Возвращает (total_loss, var_hat, mean_std). W/KAN/патч остаются в
        hc_step (Mojo) до Стадии 8.
        """
        if self._cuda is None:
            raise RuntimeError("hc_step_cuda: backend != cuda")
        c = self._cuda
        lib, off = c["lib"], c["off"]
        dim = self.dim
        n = 16
        z = array.array("f", [0.0] * (n * dim))
        for i in range(n):
            z[i * dim:(i + 1) * dim] = array.array("f", z_ctx[i % len(z_ctx):i % len(z_ctx) + dim])
        zt = array.array("f", [0.0] * (n * dim))
        for i in range(n):
            zt[i * dim:(i + 1) * dim] = array.array("f", z_target[i % len(z_target):i % len(z_target) + dim])
        a = array.array("f", [0.0] * (dim))
        if patch_ctx is not None:
            a[0:dim] = array.array("f", patch_ctx[:dim])
        k = 1 if patch_ctx is not None else 0
        assert lib.fuga_cuda_upload(off["z"], ctypes.c_void_p(z.buffer_info()[0]), n * dim * 4) == 0
        assert lib.fuga_cuda_upload(off["zt"], ctypes.c_void_p(zt.buffer_info()[0]), n * dim * 4) == 0
        if k:
            assert lib.fuga_cuda_upload(off["a"], ctypes.c_void_p(a.buffer_info()[0]), dim * 4) == 0
        rc = lib.fuga_cuda_step_arena(off["z"], off["zt"], off["cov"], off["means"], off["stds"],
                                     off["grad"], off["grad_proj"], off["brk"], off["pair"],
                                     off["p"], off["a"], n, dim, k,
                                     ctypes.c_void_p(c["fctrl"].buffer_info()[0]))
        if rc != 0:
            raise ValueError(f"fuga_cuda_step_arena: rc={rc}")
        brk = array.array("f", [0.0] * 8)
        assert lib.fuga_cuda_download(off["brk"], ctypes.c_void_p(brk.buffer_info()[0]), 8 * 4) == 0
        return (brk[0], brk[2], 0.0)

    def hc_step_full_cuda(self, z_ctx, z_target, hv_buf=None, patch_ctx=None,
                          patch_tgt=None, lr_w=0.01, lr_kan=0.01, lr_patch=0.01,
                          vicreg=True, cap=False, read_weights=False):
        """Полный GPU-шаг HybridCore в арене (без промежуточных копий матриц).

        W/KAN/patch/VICReg-обновления и cap выполняются ядрами CUDA над
        резидентными матрицами; через PCIe - входные векторы и errs.
        Возвращает (err_w², err_kan², err_patch²).
        """
        if self._cuda is None:
            raise RuntimeError("hc_step_full_cuda: backend != cuda")
        c = self._cuda
        lib, off = c["lib"], c["off"]
        dim = self.dim
        io = self.hc_io
        io[0:dim] = z_ctx
        io[dim:2 * dim] = z_target
        if hv_buf is not None:
            io[2 * dim:2 * dim + SDR_WORDS * 2] = array.array("f", hv_buf.tobytes())
        if patch_ctx is not None and patch_tgt is not None:
            io[self.hc_off["patch_ctx"]:self.hc_off["patch_ctx"] + dim] = patch_ctx
            io[self.hc_off["patch_tgt"]:self.hc_off["patch_tgt"] + dim] = patch_tgt
        off_w = self.hc_off["w_local"]
        ctrl = c["ctrl"]
        ctrl[2] = int(lr_w * 1000)
        ctrl[3] = int(lr_kan * 1000)
        ctrl[8] = int(lr_patch * 1000)
        ctrl[4] = 1 if vicreg else 0
        ctrl[9] = 1 if (patch_ctx is not None and patch_tgt is not None) else 0
        ctrl[10] = 1 if hv_buf is not None else 0
        ctrl[11] = 1 if cap else 0
        # PCIe: только входные векторы, errs и (по флагу) веса - не вся арена
        io_base = off["io"]
        upload = lib.fuga_cuda_upload
        assert upload(io_base, ctypes.c_void_p(self.hc_io_addr), 2 * dim * 4) == 0
        if hv_buf is not None:
            assert upload(io_base + 2 * dim * 4,
                          ctypes.c_void_p(self.hc_io_addr + 2 * dim * 4), SDR_WORDS * 8) == 0
        assert upload(io_base + self.hc_off["patch_ctx"] * 4,
                      ctypes.c_void_p(self.hc_io_addr + self.hc_off["patch_ctx"] * 4),
                      2 * dim * 4) == 0
        assert upload(off["ctrl"], ctypes.c_void_p(ctrl.buffer_info()[0]), len(ctrl) * 8) == 0
        rc = lib.fuga_cuda_hybrid_step_arena(io_base, off["sc"], off["ctrl"], dim)
        if rc != 0:
            raise ValueError(f"fuga_cuda_hybrid_step_arena: rc={rc}")
        e = self.hc_off["errs"]
        assert lib.fuga_cuda_download(io_base + e * 4,
                                      ctypes.c_void_p(self.hc_io_addr + e * 4), 3 * 4) == 0
        assert lib.fuga_cuda_download(off["ctrl"], ctypes.c_void_p(ctrl.buffer_info()[0]),
                                      len(ctrl) * 8) == 0
        if read_weights:
            # w_local | w_patch | p_owm | kan_w (для сверки/чекпойнта)
            assert lib.fuga_cuda_download(io_base + off_w * 4,
                                          ctypes.c_void_p(self.hc_io_addr + off_w * 4),
                                          (3 * dim * dim + dim * dim * 5) * 4) == 0
        return tuple(io[e:e + 3])

    def reset_mamba_state(self):
        """Сброс стримингового состояния SSM (оно не часть весового чекпойнта)."""
        self._mamba_state = None

    def mamba_context(self, byte_seq, d_state=16, layers=1):
        """context_mode="mamba": байты -> скрытое состояние SSM -> сжатый контекст.

        На CPU - пошаговый mamba_ssm.mojo, на GPU - mamba_scan.cu. Возвращает
        вектор [D] (последний h по каналам d_model), который подаётся в hc_step
        как z_ctx вместо окна. Состояние (conv/ssm) сохраняется между вызовами.
        """
        if self.context_mode != "mamba":
            raise RuntimeError("mamba_context: context_mode != mamba")
        dim = self.dim
        seq = array.array("f", [float(b) for b in byte_seq])
        if self._mamba_state is None:
            self._mamba_state = {
                "a": array.array("f", [-0.5 - 0.01 * (i % d_state) for i in range(dim * d_state)]),
                "b": array.array("f", [0.01 * ((i * 7) % 13 - 6) for i in range(dim * d_state)]),
                "c": array.array("f", [0.01 * ((i * 3) % 11 - 5) for i in range(dim * d_state)]),
                "delta": array.array("f", [-0.1 + 0.001 * (i % 17) for i in range(dim)]),
                # h может быть восстановлен из чекпойнта до первого вызова
                "h": array.array("f", getattr(self, "_pending_mamba_h", None)
                                 or [0.0] * (dim * d_state)),
                # переиспользуемые буферы: аллокация 384 КБ на каждый вызов
                # дороже самого скана
                "x": array.array("f", [0.0] * (4096 * dim)),
                "y": array.array("f", [0.0] * (4096 * dim)),
            }
        st = self._mamba_state
        length = len(seq)
        if length > 4096:
            # буферы x/y рассчитаны на 4096 шагов: длинный поток - чанками,
            # состояние (h) переносится между чанками
            ctx = None
            for start in range(0, length, 4096):
                ctx = self.mamba_context(byte_seq[start:start + 4096], d_state, layers)
            return ctx
        if not st.get("params_uploaded") and self.backend == "cuda":
            # a/b/c/delta статичны - одна загрузка при создании состояния
            lib, off = self._cuda["lib"], self._cuda["off"]
            lib.fuga_cuda_upload(off["m_b"], ctypes.c_void_p(st["b"].buffer_info()[0]), len(st["b"]) * 4)
            lib.fuga_cuda_upload(off["m_c"], ctypes.c_void_p(st["c"].buffer_info()[0]), len(st["c"]) * 4)
            lib.fuga_cuda_upload(off["m_delta"], ctypes.c_void_p(st["delta"].buffer_info()[0]), dim * 4)
            st["params_uploaded"] = True
        if self.backend == "cuda":
            lib, off = self._cuda["lib"], self._cuda["off"]
            # каждый байт - шаг по времени; x[t, d] = байт t в канале d.
            # Срез-присваивание повторяет байт dim раз на уровне C.
            x = st["x"]
            for t, v in enumerate(seq):
                x[t * dim:(t + 1) * dim] = array.array("f", [v]) * dim
            y = st["y"]
            lib.fuga_cuda_upload(off["x"], ctypes.c_void_p(x.buffer_info()[0]), length * dim * 4)
            lib.fuga_cuda_upload(off["m_a"], ctypes.c_void_p(st["a"].buffer_info()[0]), len(st["a"]) * 4)
            lib.fuga_cuda_upload(off["m_b"], ctypes.c_void_p(st["b"].buffer_info()[0]), len(st["b"]) * 4)
            lib.fuga_cuda_upload(off["m_c"], ctypes.c_void_p(st["c"].buffer_info()[0]), len(st["c"]) * 4)
            lib.fuga_cuda_upload(off["m_delta"], ctypes.c_void_p(st["delta"].buffer_info()[0]), dim * 4)
            lib.fuga_cuda_upload(off["m_h"], ctypes.c_void_p(st["h"].buffer_info()[0]), len(st["h"]) * 4)
            rc = lib.fuga_cuda_mamba_scan_arena(off["x"], off["m_a"], off["m_b"], off["m_c"],
                                               off["m_delta"], off["m_h"], off["m_y"],
                                               1, length, dim, d_state)
            if rc != 0:
                raise ValueError(f"fuga_cuda_mamba_scan_arena: rc={rc}")
            lib.fuga_cuda_download(off["m_h"], ctypes.c_void_p(st["h"].buffer_info()[0]), len(st["h"]) * 4)
            # нужен только последний выход - 3 КБ вместо 384 КБ
            lib.fuga_cuda_download(off["m_y"] + (length - 1) * dim * 4,
                                   ctypes.c_void_p(y.buffer_info()[0]), dim * 4)
        else:
            import mamba_ssm
            x = st["x"]
            for t, v in enumerate(seq):
                x[t * dim:(t + 1) * dim] = array.array("f", [v]) * dim
            y = st["y"]
            sizes = array.array("q", [1, length, dim, d_state, 0])
            rc = mamba_ssm.mamba_step(x.buffer_info()[0], st["a"].buffer_info()[0],
                                     st["b"].buffer_info()[0], st["c"].buffer_info()[0],
                                     st["delta"].buffer_info()[0], st["h"].buffer_info()[0],
                                     y.buffer_info()[0], sizes.buffer_info()[0])
            if rc != 0:
                raise ValueError(f"mamba_ssm.mamba_step: rc={rc}")
        # сжатый контекст: последний выход y[D] (нормируется)
        if self.backend == "cuda":
            ctx = array.array("f", y[0:dim])
        else:
            ctx = array.array("f", y[(length - 1) * dim:length * dim])
        norm = sum(v * v for v in ctx) ** 0.5
        if norm > 0:
            for i in range(dim):
                ctx[i] /= norm
        return ctx

    def byte_head_step(self, ctx, target, lr=1e-3):
        """Один шаг обучения байтовой головы на GPU: возвращает (loss, p_target).

        ctx[D] - контекст (выход Mamba/HybridCore), target - следующий байт.
        Все тензоры головы (W, моменты AdamW) резидентны в арене; через PCIe
        едут только ctx (3 КБ) и целевой байт.
        """
        if self._cuda is None:
            raise RuntimeError("byte_head_step: backend != cuda")
        c = self._cuda
        lib, off = c["lib"], c["off"]
        dim = self.dim
        assert lib.fuga_cuda_upload(off["bh_ctx"], ctypes.c_void_p(ctx.buffer_info()[0]),
                                    dim * 4) == 0
        tgt = array.array("f", [float(target)])
        assert lib.fuga_cuda_upload(off["bh_target"], ctypes.c_void_p(tgt.buffer_info()[0]),
                                    4) == 0
        ctrl = array.array("f", [float(self._bh_t), lr, 0.9, 0.999, 1e-8, 0.01, 0.0, 0.0])
        assert lib.fuga_cuda_upload(off["bh_ctrl"], ctypes.c_void_p(ctrl.buffer_info()[0]),
                                    len(ctrl) * 4) == 0
        rc = lib.fuga_cuda_byte_head_step_arena(off["bh_ctx"], off["bh_w"], off["bh_logits"],
                                               off["bh_m1"], off["bh_m2"], off["bh_loss"],
                                               off["bh_target"], off["bh_ctrl"], dim, 256)
        if rc != 0:
            raise ValueError(f"fuga_cuda_byte_head_step_arena: rc={rc}")
        if lr != 0.0:
            self._bh_t += 1
        loss = array.array("f", [0.0])
        assert lib.fuga_cuda_download(off["bh_loss"], ctypes.c_void_p(loss.buffer_info()[0]),
                                      4) == 0
        return loss[0]

    def byte_head_dctx(self):
        """Градиент головы по контексту: dctx[i] = Σ_b grad_logits[b]·W[b,i].

        Вызывать после byte_head_step: grad_logits уже в bh_logits[0:256].
        """
        if self._cuda is None:
            raise RuntimeError("byte_head_dctx: backend != cuda")
        lib, off = self._cuda["lib"], self._cuda["off"]
        rc = lib.fuga_cuda_byte_head_dctx_arena(off["bh_logits"], off["bh_w"], off["bh_dctx"],
                                               self.dim, 256)
        if rc != 0:
            raise ValueError(f"fuga_cuda_byte_head_dctx_arena: rc={rc}")
        buf = array.array("f", [0.0] * self.dim)
        assert lib.fuga_cuda_download(off["bh_dctx"], ctypes.c_void_p(buf.buffer_info()[0]),
                                      self.dim * 4) == 0
        return buf

    def byte_head_logits(self, ctx):
        """Логиты байтов [256] для контекста (forward на GPU, без обновления)."""
        if self._cuda is None:
            raise RuntimeError("byte_head_logits: backend != cuda")
        c = self._cuda
        lib, off = c["lib"], c["off"]
        dim = self.dim
        assert lib.fuga_cuda_upload(off["bh_ctx"], ctypes.c_void_p(ctx.buffer_info()[0]),
                                    dim * 4) == 0
        # lr=0: веса не меняются, нужны только логиты; t не двигаем
        ctrl = array.array("f", [float(self._bh_t), 0.0, 0.9, 0.999, 1e-8, 0.0, 0.0, 0.0])
        assert lib.fuga_cuda_upload(off["bh_ctrl"], ctypes.c_void_p(ctrl.buffer_info()[0]),
                                    len(ctrl) * 4) == 0
        rc = lib.fuga_cuda_byte_head_step_arena(off["bh_ctx"], off["bh_w"], off["bh_logits"],
                                               off["bh_m1"], off["bh_m2"], off["bh_loss"],
                                               off["bh_target"], off["bh_ctrl"], dim, 256)
        if rc != 0:
            raise ValueError(f"fuga_cuda_byte_head_step_arena: rc={rc}")
        logits = array.array("f", [0.0] * 256)
        # сырые логиты лежат сразу за градиентом (см. byte_head step)
        assert lib.fuga_cuda_download(off["bh_logits"] + 256 * 4,
                                      ctypes.c_void_p(logits.buffer_info()[0]), 256 * 4) == 0
        return logits

    def byte_head_prob(self, ctx, target):
        """Вероятность байта target по голове (forward без обновления)."""
        import math
        logits = self.byte_head_logits(ctx)
        mx = max(logits)
        ex = [math.exp(v - mx) for v in logits]
        return ex[target] / sum(ex)

    def byte_head_loss(self, ctx, target):
        """Только forward: кросс-энтропия ctx -> target (без обновления весов)."""
        # lr=0: ядро AdamW не запускается, W и моменты не меняются
        return self.byte_head_step(ctx, target, lr=0.0)

    def hc_consolidate(self, directions, eps=0.1):
        """OWM rank-k консолидация направлений в p_owm."""
        addr = self.hc_io_addr + self.hc_off["p_owm"] * 4
        rc = self.hybrid_core.consolidate(directions.buffer_info()[0], len(directions) // self.dim,
                                         eps, addr)
        if rc != 0:
            raise ValueError(f"hybrid_core.consolidate: rc={rc}")
