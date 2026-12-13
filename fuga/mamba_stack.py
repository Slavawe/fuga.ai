"""6-слойный стек Mamba (pre-norm residual) поверх резидентной CUDA-арены.

Каждый слой в арене: w_in | w_conv | w_out | a | b | c | delta | gain (RMSNorm) |
dW_* | m_/v_ (AdamW) | x_in (чекпойнт входа слоя для backward).
Общие: dy | dx | tmp | norm | ws_f (scratch forward) | ws_b (scratch backward) |
rms_in[dm] (свой rms на слой).

Контракт: матрицы резидентны, через PCIe - вход/выход и dy.
"""
import array
import ctypes
import math

DIM = 768


# Масштабы init, подобранные по геометрии контекста (docs/ROADMAP.md):
# при этих значениях yo/x0 = 0.082, cos(x6[last]) = 0.51 для окон с разными
# префиксами и одинаковым последним байтом (до подбора: 2.5e-08 и 1.000000).
W_IN_SCALE = 20.0
BC_SCALE = 8.0
CONV_SCALE = 2.0
# dt один на блок: лог-разброс по каналам (1e-3..0.5) замерен ХУЖЕ
# (eval-bpb 3.43 против 2.86 на 3000 шагах), поэтому откачен.
DT_BIAS = -0.5
W_OUT_SCALE = 3.46


class MambaStack:
    def __init__(self, lib, arena_off, dim=DIM, layers=6, L=64, di=None, ds=16, dconv=4,
                 seed=0):
        # явные argtypes: иначе ctypes не приводит Python-int к int64/double
        lib.fuga_cuda_upload.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        lib.fuga_cuda_download.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        lib.fuga_cuda_copy_arena.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        lib.fuga_cuda_add_arena.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        lib.fuga_cuda_rmsnorm_forward_arena.argtypes = [ctypes.c_int64] * 6 + [ctypes.c_double]
        lib.fuga_cuda_rmsnorm_backward_arena.argtypes = [ctypes.c_int64] * 8
        lib.fuga_cuda_mamba_block_arena.argtypes = [ctypes.c_int64] * 9 + [ctypes.c_int64] * 5
        lib.fuga_cuda_mamba_block_backward_arena.argtypes = [ctypes.c_int64] * 18 + [ctypes.c_int64] * 5
        lib.fuga_cuda_adamw_arena.argtypes = [ctypes.c_int64] * 5 + [ctypes.c_int64, ctypes.c_void_p]
        lib.fuga_cuda_norm2_arena.argtypes = [ctypes.c_int64] * 3
        lib.fuga_cuda_clip_scale_arena.argtypes = [ctypes.c_int64, ctypes.c_double, ctypes.c_int64]
        lib.fuga_cuda_grad_scale_arena.argtypes = [ctypes.c_int64] * 3
        self.lib = lib
        self.dim = dim
        self.layers = layers
        self.L = L
        self.di = di or dim
        self.ds = ds
        self.dconv = dconv
        self.seed = seed
        self.off = {}
        cursor = arena_off

        def place(name, count, elem=4, align=256):
            nonlocal cursor
            cursor = (cursor + align - 1) // align * align
            self.off[name] = cursor
            cursor += count * elem

        dm, di_, ds_, dc, Ll = dim, self.di, ds, dconv, L
        per_layer = (("w_in", 2 * di_ * dm), ("w_conv", di_ * dc), ("w_out", dm * di_),
                     ("a", di_ * ds_), ("b", Ll * ds_), ("c", Ll * ds_), ("delta", Ll * di_),
                     ("gain", dm), ("dw_in", 2 * di_ * dm), ("dw_conv", di_ * dc),
                     ("dw_out", dm * di_), ("da", di_ * ds_), ("db", Ll * ds_),
                     ("dc", Ll * ds_), ("ddelta", Ll * di_), ("dgain", dm),
                     ("m_in", 2 * di_ * dm), ("v_in", 2 * di_ * dm),
                     ("m_conv", di_ * dc), ("v_conv", di_ * dc),
                     ("m_out", dm * di_), ("v_out", dm * di_),
                     ("m_a", di_ * ds_), ("v_a", di_ * ds_), ("m_b", Ll * ds_),
                     ("v_b", Ll * ds_), ("m_c", Ll * ds_), ("v_c", Ll * ds_),
                     ("m_delta", Ll * di_), ("v_delta", Ll * di_), ("m_gain", dm),
                     ("v_gain", dm), ("x_in", Ll * dm), ("rms_in", dm))
        for l in range(layers):
            for part, count in per_layer:
                place(f"l{l}_{part}", count)
        self.per_layer = per_layer
        place("dy", Ll * dm)
        place("dx", Ll * dm)
        place("tmp", Ll * dm)
        place("norm", Ll * dm)
        place("ws_f", Ll * 2 * di_ + 6 * Ll * di_ + di_ * ds_ + 2 * Ll * dm)
        # ровно как ws_need в fuga_cuda_mamba_block_backward_arena:
        # u|u1|u2|zpre|g|ss|h|y|silu_u2|d_u|d_u1|d_u2|d_gate|d_g|d_ckpt
        place("ws_b", (Ll * 2 * di_ + 6 * Ll * di_ + di_ * ds_ + Ll * dm
                       + Ll * 2 * di_ + 3 * Ll * di_ + Ll * di_ + Ll * di_ * ds_))
        place("clip_acc", 1, elem=8)   # double: Σ градиентов²
        place("clip_scale", 1, elem=4)  # float: коэффициент клиппинга
        self.end = cursor
        self._init_weights()

    # --- память ---
    def _upload(self, name, buf):
        rc = self.lib.fuga_cuda_upload(self.off[name],
                                       ctypes.c_void_p(buf.buffer_info()[0]),
                                       len(buf) * buf.itemsize)
        assert rc == 0, (name, rc)

    def _download(self, name, count):
        buf = array.array("f", [0.0] * count)
        rc = self.lib.fuga_cuda_download(self.off[name],
                                         ctypes.c_void_p(buf.buffer_info()[0]), count * 4)
        assert rc == 0, (name, rc)
        return buf

    def _zeros(self, name, count):
        self._upload(name, array.array("f", [0.0] * count))

    def _init_weights(self):
        dim, di, ds, L, dc = self.dim, self.di, self.ds, self.L, self.dconv
        for l in range(self.layers):
            scale = 1.0 / dim ** 0.5
            rnd = lambda i, m: (((i * 2654435761 + l * 97 + self.seed * 13) % 1000) / 1000.0 - 0.5)
            weights = {
                "w_in": array.array("f", [rnd(i, 0) * scale * W_IN_SCALE for i in range(2 * di * dim)]),
                "w_conv": array.array("f", [rnd(i, 1) * 0.5 * CONV_SCALE for i in range(di * dc)]),
                "w_out": array.array("f", [rnd(i, 2) * scale * W_OUT_SCALE for i in range(dim * di)]),
                # затухание: dt*A должно быть мало, иначе состояние не живёт окно L.
                # a ~ -0.1, dt = softplus(-4) ~ 0.018 -> 1+dt*A ~ 0.998, 0.998^64 ~ 0.88
                "a": array.array("f", [-0.1 - 0.01 * (i % ds) for i in range(di * ds)]),
                "b": array.array("f", [0.01 * BC_SCALE * (((i * 3 + l) % 11) - 5) for i in range(L * ds)]),
                "c": array.array("f", [0.01 * BC_SCALE * (((i * 5 + l) % 13) - 6) for i in range(L * ds)]),
                "delta": array.array("f", [DT_BIAS + 0.001 * (i % 17) for i in range(L * di)]),
                "gain": array.array("f", [1.0] * dim),
            }
            for part, buf in weights.items():
                self._upload(f"l{l}_{part}", buf)
            for part, count in self.per_layer:
                if part.startswith(("dw_", "d", "m_", "v_")) and part not in weights:
                    self._zeros(f"l{l}_{part}", count)
        for name, count in (("dy", L * dim), ("dx", L * dim), ("tmp", L * dim),
                            ("norm", L * dim)):
            self._zeros(name, count)

    def ws_views(self):
        """Именованные срезы scratch-арен в элементах Float32.

        Единственный источник правды для диагностики: раскладка ws_f/ws_b
        задана здесь так же, как в fuga_cuda.cu, и не считается руками.
        """
        L, di, ds, dm = self.L, self.di, self.ds, self.dim
        f, c = {}, 0
        for name, n in (("u", 2 * L * di), ("u1", L * di), ("u2", L * di),
                        ("zpre", L * di), ("g", L * di), ("ss", L * di),
                        ("h", di * ds), ("y", L * dm), ("silu_u2", L * di),
                        ("yo", L * dm)):
            f[name], c = c, c + n
        b, c = {}, 0
        for name, n in (("u", 2 * L * di), ("u1", L * di), ("u2", L * di),
                        ("zpre", L * di), ("g", L * di), ("ss", L * di),
                        ("h", di * ds), ("y", L * dm), ("silu_u2", L * di),
                        ("d_u", 2 * L * di), ("d_u1", L * di), ("d_u2", L * di),
                        ("d_gate", L * di), ("d_g", L * di), ("d_ckpt", L * di * ds)):
            b[name], c = c, c + n
        return {"ws_f": f, "ws_b": b}

    # --- forward/backward ---
    def forward(self, x):
        """x: array('f') [L*dim] -> выход стека [L*dim]."""
        lib, o, dim, di, ds, L, dc = (self.lib, self.off, self.dim, self.di, self.ds,
                                     self.L, self.dconv)
        self._upload("tmp", x)
        for l in range(self.layers):
            self._copy(f"l{l}_x_in", "tmp", L * dim)
            assert lib.fuga_cuda_rmsnorm_forward_arena(o[f"l{l}_x_in"], o[f"l{l}_gain"],
                                                      o["norm"], o[f"l{l}_rms_in"], L, dim, 1e-6) == 0
            assert lib.fuga_cuda_mamba_block_arena(o["norm"], o[f"l{l}_w_in"],
                                                  o[f"l{l}_w_conv"], o[f"l{l}_w_out"],
                                                  o[f"l{l}_a"], o[f"l{l}_b"], o[f"l{l}_c"],
                                                  o[f"l{l}_delta"], o["ws_f"],
                                                  L, dim, di, ds, dc) == 0
            # yo - выход GEMM; смещение берём из ws_views, а не считаем руками
            y_out = o["ws_f"] + self.ws_views()["ws_f"]["yo"] * 4
            assert lib.fuga_cuda_copy_arena(o["tmp"], y_out, L * dim * 4) == 0
            assert lib.fuga_cuda_add_arena(o["tmp"], o[f"l{l}_x_in"], L * dim) == 0
        return self._download("tmp", L * dim)

    def backward(self, dy):
        """dy: array('f') [L*dim] - градиент выхода -> градиенты всех весов."""
        lib, o, dim, di, ds, L, dc = (self.lib, self.off, self.dim, self.di, self.ds,
                                     self.L, self.dconv)
        self._upload("dy", dy)
        # db/dc/dgain копятся atomicAdd: без обнуления норма клиппинга растёт
        # как N·g и со 2-го шага давит остальные градиенты (EGM B1).
        for l in range(self.layers):
            for name, count in (("db", L * ds), ("dc", L * ds), ("dgain", dim)):
                self._zeros(f"l{l}_{name}", count)
        for l in range(self.layers - 1, -1, -1):
            # norm - общий scratch: после forward в нём активация ПОСЛЕДНЕГО слоя,
            # а блоку слоя l нужна своя. Пересчитываем из чекпойнта x_in.
            assert lib.fuga_cuda_rmsnorm_forward_arena(o[f"l{l}_x_in"], o[f"l{l}_gain"],
                                                      o["norm"], o[f"l{l}_rms_in"], L, dim, 1e-6) == 0
            # block backward пишет градиенты весов и dx в o["norm"]-градиент
            assert lib.fuga_cuda_mamba_block_backward_arena(
                o["norm"], o[f"l{l}_w_in"], o[f"l{l}_w_conv"], o[f"l{l}_w_out"],
                o[f"l{l}_a"], o[f"l{l}_b"], o[f"l{l}_c"], o[f"l{l}_delta"], o["dy"],
                o["dx"], o[f"l{l}_dw_in"], o[f"l{l}_dw_conv"], o[f"l{l}_dw_out"],
                o[f"l{l}_da"], o[f"l{l}_db"], o[f"l{l}_dc"], o[f"l{l}_ddelta"],
                o["ws_b"], L, dim, di, ds, dc) == 0
            # RMSNorm backward: d_x_in = rms_backward(dx, x_in, gain)
            assert lib.fuga_cuda_rmsnorm_backward_arena(o["dx"], o[f"l{l}_x_in"],
                                                        o[f"l{l}_gain"], o[f"l{l}_rms_in"],
                                                        o["norm"], o[f"l{l}_dgain"],
                                                        L, dim) == 0
            # градиент по входу слоя = d_norm + dy (residual)
            assert lib.fuga_cuda_add_arena(o["norm"], o["dy"], L * dim) == 0
            assert lib.fuga_cuda_copy_arena(o["dy"], o["norm"], L * dim * 4) == 0
        return self._download("dy", L * dim)

    def adamw(self, step, lr=3e-4, wd=0.01, clip=1.0):
        """AdamW по всем параметрам стека; clip - глобальная норма градиента."""
        lib, o = self.lib, self.off
        hparams = array.array("f", [lr, 0.9, 0.999, 1e-8, wd])
        # клиппинг целиком на GPU: норма -> scale -> масштаб градиентов.
        # Раньше норма считалась Python-циклом по ~42 млн элементов после
        # скачивания всех градиентов (3321 мс из 3353 мс шага).
        if clip is not None:
            self._upload("clip_acc", array.array("d", [0.0]))
            for name, count in self._grad_entries():
                assert lib.fuga_cuda_norm2_arena(o[name], count, o["clip_acc"]) == 0
            assert lib.fuga_cuda_clip_scale_arena(o["clip_acc"], clip, o["clip_scale"]) == 0
            for name, count in self._grad_entries():
                assert lib.fuga_cuda_grad_scale_arena(o[name], count, o["clip_scale"]) == 0
        for name, count in self._grad_entries():
            # соответствие dX -> X, а моментов AdamW -> m_/v_ (у w_in момент m_in)
            wname = {"dw_in": "w_in", "dw_conv": "w_conv", "dw_out": "w_out", "da": "a",
                     "db": "b", "dc": "c", "ddelta": "delta", "dgain": "gain"}[name.split("_", 1)[1]]
            mname = wname[2:] if wname.startswith("w_") else wname
            l = int(name[:name.index("_")][1:])
            assert lib.fuga_cuda_adamw_arena(
                o[f"l{l}_{wname}"], o[name], o[f"l{l}_m_{mname}"], o[f"l{l}_v_{mname}"],
                count, step, ctypes.c_void_p(hparams.buffer_info()[0])) == 0

    def _grad_entries(self):
        for l in range(self.layers):
            for part, count in (("dw_in", 2 * self.di * self.dim), ("dw_conv", self.di * self.dconv),
                                ("dw_out", self.dim * self.di), ("da", self.di * self.ds),
                                ("db", self.L * self.ds), ("dc", self.L * self.ds),
                                ("ddelta", self.L * self.di), ("dgain", self.dim)):
                yield f"l{l}_{part}", count

    def _copy(self, dst_name, src_name, n):
        lib, o = self.lib, self.off
        src_off = o[src_name] if isinstance(src_name, str) else src_name
        assert lib.fuga_cuda_copy_arena(o[dst_name], src_off, n * 4) == 0
