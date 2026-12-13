# hybrid_core: Стадия 6 - HybridCore::step (src/ai/vsa_jepa_kan.rs:717).
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; веса/буферы/входы/выходы - плоские по адресу
#   - def_function: не больше 8 аргументов; смещения и гиперпараметры - в ctrl
#   - локальные буферы - stack_allocation; возврат: 0 = OK, < 0 = ошибка
# Математика Rust:
#   fuse_vsa (:?)  z_fused = normalize(z_ctx + β·HypervectorAdapter(hv))
#   project_owm    px = P·z_fused
#   forward        ẑ = normalize(W·px + α·KAN(px))
#   learn_step     W += lr_w·err⊗px; KAN += lr_kan·err_kan·T_k·nlms
#   apply_vicreg   VICReg-микробатч каждые 16 шагов
#   learn_patch    w_patch += lr_patch·err⊗px (px = P·z_patch_ctx)
#   consolidate    owm_update rank-k f32 (:130), НЕ owm_update Стадии 2
#   cap_kan        мягкий кап раз в 50 шагов
from std.math import sqrt, tanh
from std.memory import stack_allocation
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from hybrid_ops import vicreg_loss_and_grad

comptime D = 768
comptime DG1 = 5  # HYBRID_KAN_DEGREE + 1
comptime SDR_WORDS = 128
comptime VICREG_BATCH = 16


def l2_norm(v: Pointer[mut=True, Float32, MutUntrackedOrigin], n: Int, floor: Float32) -> Float32:
    var acc: Float32 = 0.0
    for i in range(n):
        acc += v[i] * v[i]
    var norm = sqrt(acc)
    if norm < floor:
        return floor
    return norm


def adapt_hv(hv_obj: PythonObject, dst: Pointer[mut=True, Float32, MutUntrackedOrigin]) raises:
    # HypervectorAdapter::to_latent (:38): chunk_size = words/768 (при 128 словах
    # и 768 латентах chunk_size = max(1, 0) = 1 - каждый латент из одного слова
    # или нулевой, если слов не хватило); биполярная сумма/64, затем L2.
    var wp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=hv_obj))
    var chunk_size = SDR_WORDS // D
    if chunk_size < 1:
        chunk_size = 1
    for i in range(D):
        var start = i * chunk_size
        if start >= SDR_WORDS:
            dst[i] = 0.0
            continue
        var end = start + chunk_size
        if end > SDR_WORDS:
            end = SDR_WORDS
        var total: Float32 = 0.0
        for c in range(start, end):
            var word = wp[unsafe_offset=c]
            for bit in range(64):
                if (word >> UInt64(bit)) & 1 == 1:
                    total += 1.0
                else:
                    total -= 1.0
        var n_chunk = Float32(end - start)
        dst[i] = total / max(n_chunk * 64.0, 1.0)
    var norm = l2_norm(dst, D, Float32(1e-8))
    for i in range(D):
        dst[i] = dst[i] / norm


comptime W8 = 8  # AVX2: 8 x float32


def matvec(m: Pointer[mut=True, Float32, MutUntrackedOrigin], x: Pointer[mut=True, Float32, MutUntrackedOrigin], y: Pointer[mut=True, Float32, MutUntrackedOrigin], d: Int):
    # порядок i по возрастанию, но сумма в 8 полос SIMD (как apply_w в проекте:
    # reduce_add в конце меняет порядок в пределах допуска 1e-5).
    var full = d - (d % W8)
    for o in range(d):
        var acc = SIMD[DType.float32, W8](0.0)
        var row = o * d
        for i in range(0, full, W8):
            acc += m.unsafe_load[W8](row + i) * x.unsafe_load[W8](i)
        var tail: Float32 = 0.0
        for i in range(full, d):
            tail += m[row + i] * x[i]
        y[o] = acc.reduce_add() + tail


def kan_forward(weights: Pointer[mut=True, Float32, MutUntrackedOrigin], inp: Pointer[mut=True, Float32, MutUntrackedOrigin], dst: Pointer[mut=True, Float32, MutUntrackedOrigin], t_buf: Pointer[mut=True, Float32, MutUntrackedOrigin], d: Int):
    for i in range(d):
        var xn = tanh(inp[i])
        var base = i * DG1
        t_buf[base] = 1.0
        t_buf[base + 1] = xn
        for k in range(1, 4):
            t_buf[base + k + 1] = 2.0 * xn * t_buf[base + k] - t_buf[base + k - 1]
    for o in range(d):
        var out_off = o * d * DG1
        var acc: Float32 = 0.0
        for i in range(d):
            var in_off = i * DG1
            var w_off = out_off + in_off
            # DG1 = 5: 4 полосы SIMD + скалярный хвост; порядок k по возрастанию
            var a4 = SIMD[DType.float32, 4](0.0)
            a4 += weights.unsafe_load[4](w_off) * t_buf.unsafe_load[4](in_off)
            acc += a4.reduce_add() + weights[w_off + 4] * t_buf[in_off + 4]
        dst[o] = acc


def learn_step(z_ctx: Pointer[mut=True, Float32, MutUntrackedOrigin], z_target: Pointer[mut=True, Float32, MutUntrackedOrigin], hv_obj: PythonObject, has_hv: Bool, w_local: Pointer[mut=True, Float32, MutUntrackedOrigin], p_owm: Pointer[mut=True, Float32, MutUntrackedOrigin], kan_w: Pointer[mut=True, Float32, MutUntrackedOrigin], kan_batch: Pointer[mut=True, Float32, MutUntrackedOrigin], kan_tgt: Pointer[mut=True, Float32, MutUntrackedOrigin], px_batch: Pointer[mut=True, Float32, MutUntrackedOrigin], vic_grad: Pointer[mut=True, Float32, MutUntrackedOrigin], vic_cov: Pointer[mut=True, Float32, MutUntrackedOrigin], vic_grow: Pointer[mut=True, Float32, MutUntrackedOrigin], vic_tmp: Pointer[mut=True, Float32, MutUntrackedOrigin], t_buf: Pointer[mut=True, Float32, MutUntrackedOrigin], scratch: Pointer[mut=True, Float32, MutUntrackedOrigin], ctrl: Pointer[mut=True, Int64, MutUntrackedOrigin], errs: Pointer[mut=True, Float32, MutUntrackedOrigin]) raises:
    # ctrl: [beta, alpha, lr_w, lr_kan, vicreg_enabled, batch_fill, updates, vicreg_steps]
    # scratch: z_fused[D] | px[D] | w_pred[D] | kan_out[D] | residual[D] | err_kan[D] | z_hat_raw[D]
    # f32-параметры едут в ctrl как value*1000 (Int64) и приводятся к Float32
    var beta = Float32(Float64(ctrl[unsafe_offset=0]) / 1000.0)
    var alpha = Float32(Float64(ctrl[unsafe_offset=1]) / 1000.0)
    var lr_w = Float32(Float64(ctrl[unsafe_offset=2]) / 1000.0)
    var lr_kan = Float32(Float64(ctrl[unsafe_offset=3]) / 1000.0)
    var vicreg_enabled = ctrl[unsafe_offset=4] != 0
    var z_fused = scratch
    var px = scratch + D
    var w_pred = scratch + 2 * D
    var kan_out = scratch + 3 * D
    var residual = scratch + 4 * D
    var err_kan = scratch + 5 * D
    var z_hat_raw = scratch + 6 * D
    # 1) fuse_vsa: z_fused = normalize(z_ctx + β·adapter(hv))
    for i in range(D):
        z_fused[i] = z_ctx[i]
    if beta > 0.0 and has_hv:
        var z_vsa = stack_allocation[D, Float32]()
        adapt_hv(hv_obj, z_vsa)
        for i in range(D):
            z_fused[i] = z_fused[i] + beta * z_vsa[i]
    var fnorm = l2_norm(z_fused, D, Float32(1e-8))
    for i in range(D):
        z_fused[i] = z_fused[i] / fnorm
    # 2) project_owm: px = P·z_fused
    matvec(p_owm, z_fused, px, D)
    # 3) W_local Widrow-Hoff
    matvec(w_local, px, w_pred, D)
    var err_w_sq: Float32 = 0.0
    var err_w = stack_allocation[D, Float32]()
    for o in range(D):
        var e = z_target[o] - w_pred[o]
        err_w[o] = e
        err_w_sq += e * e
    for o in range(D):
        var ew = lr_w * err_w[o]
        var row = o * D
        var ewv = SIMD[DType.float32, W8](ew)
        for i in range(0, D - (D % W8), W8):
            w_local.unsafe_store[W8](row + i, w_local.unsafe_load[W8](row + i) + ewv * px.unsafe_load[W8](i))
        for i in range(D - (D % W8), D):
            w_local[row + i] = w_local[row + i] + ew * px[i]
    ctrl[unsafe_offset=6] += 1
    # 4) residual = normalize(z_target − W·px) после обновления
    matvec(w_local, px, w_pred, D)
    for o in range(D):
        residual[o] = z_target[o] - w_pred[o]
    var rn = l2_norm(residual, D, Float32(1e-8))
    for o in range(D):
        residual[o] = residual[o] / rn
    # 5) KAN forward на px
    kan_forward(kan_w, px, kan_out, t_buf, D)
    var err_kan_sq: Float32 = 0.0
    for o in range(D):
        var e = residual[o] - kan_out[o]
        err_kan[o] = e
        err_kan_sq += e * e
    # 6) NLMS-шаг по весам Чебышева
    var t_sq: Float32 = 0.0
    for i in range(D * DG1):
        t_sq += t_buf[i] * t_buf[i]
    var nlms = 1.0 / max(t_sq, Float32(1.0))
    for o in range(D):
        var scale = lr_kan * err_kan[o] * nlms
        var row = o * D * DG1
        var sc4 = SIMD[DType.float32, 4](scale)
        for i in range(D):
            var off = row + i * DG1
            kan_w.unsafe_store[4](off, kan_w.unsafe_load[4](off) + sc4 * t_buf.unsafe_load[4](i * DG1))
            kan_w[off + 4] = kan_w[off + 4] + scale * t_buf[i * DG1 + 4]
    # 7) z_hat_raw = W·px + α·KAN(px)
    for o in range(D):
        z_hat_raw[o] = w_pred[o] + alpha * kan_out[o]
    # 8) VICReg-микробатч
    if vicreg_enabled:
        var slot = Int(ctrl[unsafe_offset=5])
        if slot > VICREG_BATCH - 1:
            slot = VICREG_BATCH - 1
        for i in range(D):
            kan_batch[slot * D + i] = z_hat_raw[i]
            kan_tgt[slot * D + i] = z_target[i]
            px_batch[slot * D + i] = px[i]
        ctrl[unsafe_offset=5] = Int64(slot + 1)
        if slot + 1 == VICREG_BATCH:
            var fctrl = stack_allocation[5, Float64]()
            fctrl[0] = 0.0
            fctrl[1] = 1.0
            fctrl[2] = 0.04
            fctrl[3] = 1.0 / sqrt(Float64(D))
            fctrl[4] = 1e-4
            var vctrl = stack_allocation[2, Int64]()
            vctrl[0] = VICREG_BATCH
            vctrl[1] = D
            var brk = stack_allocation[7, Float32]()
            # out VICReg: means[D] | stds[D] | grad[N*D] | brk[7]
            var vic_out = stack_allocation[2 * D + VICREG_BATCH * D + 7, Float32]()
            var rc = vicreg_loss_and_grad(PythonObject(Int(kan_batch)), PythonObject(Int(kan_tgt)), PythonObject(Int(vic_cov)), PythonObject(Int(vic_out)), PythonObject(Int(vctrl)), PythonObject(Int(fctrl)))
            if rc != 0:
                abort(String("vicreg: неверные размеры"))
            var grad = vic_out + 2 * D
            # ∇_W: grow = Σ_a grad[a,o]·px_a; project OWM; w_local -= lr_w·grow
            for o in range(D):
                for i in range(D):
                    vic_grow[i] = 0.0
                for a in range(VICREG_BATCH):
                    var gz = SIMD[DType.float32, W8](grad[a * D + o])
                    for i in range(0, D - (D % W8), W8):
                        vic_grow.unsafe_store[W8](i, vic_grow.unsafe_load[W8](i) + gz * px_batch.unsafe_load[W8](a * D + i))
                    for i in range(D - (D % W8), D):
                        vic_grow[i] = vic_grow[i] + grad[a * D + o] * px_batch[a * D + i]
                project_row(vic_grow, p_owm, vic_tmp, D)
                var row = o * D
                for i in range(D):
                    w_local[row + i] = w_local[row + i] - lr_w * vic_grow[i]
            # ∇_KAN: Δw[o,i,k] = −lr·α·∇ẑ[o]·T_k·nlms
            for a in range(VICREG_BATCH):
                for i in range(D):
                    var xn = tanh(px_batch[a * D + i])
                    var base = i * DG1
                    t_buf[base] = 1.0
                    t_buf[base + 1] = xn
                    for k in range(1, 4):
                        t_buf[base + k + 1] = 2.0 * xn * t_buf[base + k] - t_buf[base + k - 1]
                var t2: Float32 = 0.0
                for i in range(D * DG1):
                    t2 += t_buf[i] * t_buf[i]
                var nl2 = 1.0 / max(t2, Float32(1.0))
                for o in range(D):
                    var sc = -lr_kan * alpha * grad[a * D + o] * nl2
                    var out_off = o * D * DG1
                    var sc4 = SIMD[DType.float32, 4](sc)
                    for i in range(D):
                        var off = out_off + i * DG1
                        kan_w.unsafe_store[4](off, kan_w.unsafe_load[4](off) + sc4 * t_buf.unsafe_load[4](i * DG1))
                        kan_w[off + 4] = kan_w[off + 4] + sc * t_buf[i * DG1 + 4]
            ctrl[unsafe_offset=5] = 0
            ctrl[unsafe_offset=7] += 1
    errs[0] = err_w_sq
    errs[1] = err_kan_sq


def project_row(g: Pointer[mut=True, Float32, MutUntrackedOrigin], p: Pointer[mut=True, Float32, MutUntrackedOrigin], tmp: Pointer[mut=True, Float32, MutUntrackedOrigin], d: Int):
    # (g·P)[i] = Σ_k g[k]·P[k,i] (src/ai/vicreg.rs:401).
    # Цикл k снаружи (последовательное чтение P), SIMD по i внутри:
    # каждая полоса tmp[i] суммирует k по возрастанию - порядок Rust сохранён.
    var full = d - (d % W8)
    for i in range(d):
        tmp[i] = 0.0
    for k in range(d):
        var gv = SIMD[DType.float32, W8](g[k])
        var row = k * d
        for i in range(0, full, W8):
            tmp.unsafe_store[W8](i, tmp.unsafe_load[W8](i) + gv * p.unsafe_load[W8](row + i))
        for i in range(full, d):
            tmp[i] = tmp[i] + g[k] * p[row + i]


def learn_patch(z_ctx: Pointer[mut=True, Float32, MutUntrackedOrigin], z_target: Pointer[mut=True, Float32, MutUntrackedOrigin], w_patch: Pointer[mut=True, Float32, MutUntrackedOrigin], p_owm: Pointer[mut=True, Float32, MutUntrackedOrigin], scratch: Pointer[mut=True, Float32, MutUntrackedOrigin], lr_patch: Float32) -> Float32:
    var px = scratch
    var err = scratch + D
    matvec(p_owm, z_ctx, px, D)
    var err_sq: Float32 = 0.0
    for o in range(D):
        var acc: Float32 = 0.0
        var row = o * D
        for i in range(D):
            acc += w_patch[row + i] * px[i]
        var e = z_target[o] - acc
        err[o] = e
        err_sq += e * e
    for o in range(D):
        var row = o * D
        var ev = SIMD[DType.float32, W8](lr_patch * err[o])
        for i in range(0, D - (D % W8), W8):
            w_patch.unsafe_store[W8](row + i, w_patch.unsafe_load[W8](row + i) + ev * px.unsafe_load[W8](i))
        for i in range(D - (D % W8), D):
            w_patch[row + i] = w_patch[row + i] + lr_patch * err[o] * px[i]
    return err_sq


def cap_kan(kan_w: Pointer[mut=True, Float32, MutUntrackedOrigin]):
    var cap: Float32 = 40.0
    for o in range(D):
        var sq: Float32 = 0.0
        var out_off = o * D * DG1
        for i in range(D * DG1):
            var v = kan_w[out_off + i]
            sq += v * v
        var scale = sqrt(cap / max(cap + sq, Float32(1e-8)))
        if abs(scale - 1.0) > Float32(1e-6):
            for i in range(D * DG1):
                kan_w[out_off + i] = kan_w[out_off + i] * scale


def owm_consolidate(p: Pointer[mut=True, Float32, MutUntrackedOrigin], dirs_obj: PythonObject, k_obj: PythonObject, eps_obj: PythonObject) raises:
    # owm_update (src/ai/vsa_jepa_kan.rs:130) rank-k: без ортонормализации,
    # G = A·P·Aᵀ + εI, P -= Σ apᵀ·ginv·ap. Вырожденный пивот - continue.
    var k = Int(py=k_obj)
    var eps = Float32(Float64(py=eps_obj))
    if k == 0:
        return
    var dp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=dirs_obj))
    var d = D
    var ap = stack_allocation[D * 32, Float32]()
    var full = d - (d % W8)
    for i in range(k):
        for o in range(d):
            var acc = SIMD[DType.float32, W8](0.0)
            for j in range(0, full, W8):
                acc += p.unsafe_load[W8](o * d + j) * dp.unsafe_load[W8](i * d + j)
            var tail: Float32 = 0.0
            for j in range(full, d):
                tail += p[o * d + j] * dp[i * d + j]
            ap[i * d + o] = acc.reduce_add() + tail
    var g = stack_allocation[32 * 32, Float32]()
    for i in range(k):
        for j in range(k):
            var acc = SIMD[DType.float32, W8](0.0)
            for col in range(0, full, W8):
                acc += ap.unsafe_load[W8](i * d + col) * dp.unsafe_load[W8](j * d + col)
            var dot: Float32 = acc.reduce_add()
            for col in range(full, d):
                dot += ap[i * d + col] * dp[j * d + col]
            g[i * k + j] = dot
        g[i * k + i] += eps
    var ginv = stack_allocation[32 * 32, Float32]()
    for i in range(k * k):
        ginv[i] = 0.0
    for i in range(k):
        ginv[i * k + i] = 1.0
    for col in range(k):
        var pivot_row = col
        var pivot_val = abs(g[col * k + col])
        for row in range(col + 1, k):
            var v = abs(g[row * k + col])
            if v > pivot_val:
                pivot_val = v
                pivot_row = row
        if pivot_val < Float32(1e-10):
            continue
        if pivot_row != col:
            for c in range(k):
                var t = g[col * k + c]
                g[col * k + c] = g[pivot_row * k + c]
                g[pivot_row * k + c] = t
                t = ginv[col * k + c]
                ginv[col * k + c] = ginv[pivot_row * k + c]
                ginv[pivot_row * k + c] = t
        var inv_diag = 1.0 / g[col * k + col]
        for c in range(k):
            g[col * k + c] *= inv_diag
            ginv[col * k + c] *= inv_diag
        for row in range(k):
            if row == col:
                continue
            var factor = g[row * k + col]
            for c in range(k):
                g[row * k + c] -= factor * g[col * k + c]
                ginv[row * k + c] -= factor * ginv[col * k + c]
    var ginv_ap = stack_allocation[32 * D, Float32]()
    for i in range(k):
        for col in range(d):
            var acc: Float32 = 0.0
            for j in range(k):
                acc += ginv[i * k + j] * ap[j * d + col]
            ginv_ap[i * d + col] = acc
    var full_w = d - (d % W8)
    for i in range(k):
        for r in range(d):
            var ar = ap[i * d + r]
            var arv = SIMD[DType.float32, W8](ar)
            for c in range(0, full_w, W8):
                p.unsafe_store[W8](r * d + c, p.unsafe_load[W8](r * d + c) - arv * ginv_ap.unsafe_load[W8](i * d + c))
            for c in range(full_w, d):
                p[r * d + c] -= ar * ginv_ap[i * d + c]


def hybrid_core_step(io_obj: PythonObject, ctrl_obj: PythonObject, arena_obj: PythonObject) raises -> PythonObject:
    # io (одна непрерывная арена Float32):
    #   z_ctx[D] | z_target[D] | hv[128 слов u64 -> как f32? нет: hv едет в arena как u64-биты]
    #   w_local[D*D] | w_patch[D*D] | p_owm[D*D] | kan_w[D*D*DG1] |
    #   patch_ctx[D] | patch_tgt[D] | errs[3]
    # hv передаётся в ctrl как адрес? нет: hv кладётся в io как 128 u64 (bitcast в f32-арене).
    # ctrl: [beta*1000, alpha*1000, lr_w*1000, lr_kan*1000, vicreg_enabled,
    #        batch_fill, updates, vicreg_steps, lr_patch*1000, do_patch, has_hv]
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var io_base = Int(py=io_obj)
    var hv_addr = io_base + 2 * D * 4
    var has_hv = ctrl[unsafe_offset=10] != 0
    var z_ctx = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=io_base)
    var z_target = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=io_base + D * 4)
    var w_local = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=io_base + (2 * D + SDR_WORDS * 2) * 4)
    var w_patch = w_local + D * D
    var p_owm = w_patch + D * D
    var kan_w = p_owm + D * D
    var patch_ctx = kan_w + D * D * DG1
    var patch_tgt = patch_ctx + D
    var errs = patch_tgt + D
    var arena = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=arena_obj))
    # layout арены:
    # [0] scratch 7*D | [7D] t_buf D*DG1 | [7D+D*DG1] z_hat_batch N*D |
    # [+N*D] z_tgt_batch N*D | [+N*D] px_batch N*D | [+N*D] vic_cov D*D |
    # [+D*D] vic_grad N*D | [+N*D] vic_grow D | [+D] vic_tmp D |
    # [+D] patch_scratch 2*D
    var o = 0
    var scratch = arena + o
    o += 7 * D
    var t_buf = arena + o
    o += D * DG1
    var kan_batch = arena + o
    o += VICREG_BATCH * D
    var kan_tgt = arena + o
    o += VICREG_BATCH * D
    var px_batch = arena + o
    o += VICREG_BATCH * D
    var vic_cov = arena + o
    o += D * D
    var vic_grad = arena + o
    o += VICREG_BATCH * D
    var vic_grow = arena + o
    o += D
    var vic_tmp = arena + o
    o += D
    var patch_scratch = arena + o
    learn_step(z_ctx, z_target, PythonObject(hv_addr), has_hv, w_local, p_owm, kan_w, kan_batch, kan_tgt,
               px_batch, vic_grad, vic_cov, vic_grow, vic_tmp, t_buf, scratch, ctrl, errs)
    var err_patch: Float32 = 0.0
    if ctrl[unsafe_offset=9] != 0:
        var lr_patch = Float32(Float64(ctrl[unsafe_offset=8]) / 1000.0)
        err_patch = learn_patch(patch_ctx, patch_tgt, w_patch, p_owm, patch_scratch, lr_patch)
    if ctrl[unsafe_offset=6] % 50 == 0:
        cap_kan(kan_w)
    errs[2] = err_patch
    return PythonObject(0)


def consolidate(dirs_obj: PythonObject, k_obj: PythonObject, eps_obj: PythonObject, p_owm_obj: PythonObject) raises -> PythonObject:
    var p_owm = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=p_owm_obj))
    owm_consolidate(p_owm, dirs_obj, k_obj, eps_obj)
    return PythonObject(0)


@export
def PyInit_hybrid_core() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("hybrid_core")
        m.def_function[hybrid_core_step]("hybrid_core_step", docstring="HybridCore::step: learn + patch + cap.")
        m.def_function[consolidate]("consolidate", docstring="OWM rank-k консолидация направлений в P.")
        return m.finalize()
    except e:
        abort(String("error creating hybrid_core:", e))
