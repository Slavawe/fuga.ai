# hybrid_ops: Стадия 5 - kan_forward, vicreg_loss_and_grad, project_grad_row_owm.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход/scratch - плоские буферы по адресу
#   - размеры и гиперпараметры - в ctrl (Int64), Float64-параметры - в fctrl
#   - локальные буферы - stack_allocation; t_buf и cov - из scratch_ptr
#   - возврат: 0 = OK, < 0 = неверные размеры
# Математика Rust (src/ai/vsa_jepa_kan.rs:83, src/ai/vicreg.rs:188, :401).
from std.math import sqrt, tanh
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime FW = 8  # AVX2: 8 x float32


def kan_forward(x_obj: PythonObject, w_obj: PythonObject, scratch_obj: PythonObject, out_obj: PythonObject, ctrl_obj: PythonObject) raises -> PythonObject:
    # ctrl: [in_f, out_f, degree]
    # t_buf = scratch[in_f * dg1]; out[o] = Σ_i Σ_k w[o,i,k]·T_k(tanh(x_i))
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var in_f = Int(ctrl[unsafe_offset=0])
    var out_f = Int(ctrl[unsafe_offset=1])
    var degree = Int(ctrl[unsafe_offset=2])
    if in_f < 0 or out_f < 0 or degree < 0 or degree > 16:
        return PythonObject(-1)
    var xp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=x_obj))
    var wp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=w_obj))
    var op = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var t = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=scratch_obj))
    var dg1 = degree + 1
    for i in range(in_f):
        var x_norm = tanh(xp[unsafe_offset=i])
        var base = i * dg1
        t[unsafe_offset=base] = 1.0
        if degree > 0:
            t[unsafe_offset=base + 1] = x_norm
        for k in range(1, degree):
            t[unsafe_offset=base + k + 1] = 2.0 * x_norm * t[unsafe_offset=base + k] - t[unsafe_offset=base + k - 1]
    var len_all = in_f * dg1
    var lfull = len_all - (len_all % FW)
    for o in range(out_f):
        var out_off = o * in_f * dg1
        var acc = SIMD[DType.float32, FW](0.0)
        for m in range(0, lfull, FW):
            acc += wp.unsafe_load[FW](out_off + m) * t.unsafe_load[FW](m)
        var sum: Float32 = acc.reduce_add()
        for m in range(lfull, len_all):
            sum += wp[unsafe_offset=out_off + m] * t[unsafe_offset=m]
        op.unsafe_store(o, sum)
    return PythonObject(0)


def vicreg_loss_and_grad(z_obj: PythonObject, zt_obj: PythonObject, scratch_obj: PythonObject, out_obj: PythonObject, ctrl_obj: PythonObject, fctrl_obj: PythonObject) raises -> PythonObject:
    # ctrl: [n, d]; fctrl: [lambda, mu, nu, gamma, eps]
    # scratch: cov[d*d] (обнуляется внутри)
    # out: means[d] | stds[d] | grad[n*d] | breakdown[6] (total, inv, var_hat,
    #      var_target, cov_hat, cov_target) | mean_std
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var n = Int(ctrl[unsafe_offset=0])
    var d = Int(ctrl[unsafe_offset=1])
    var fctrl = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=fctrl_obj))
    var lam = Float32(fctrl[unsafe_offset=0])
    var mu = Float32(fctrl[unsafe_offset=1])
    var nu = Float32(fctrl[unsafe_offset=2])
    var gamma = Float32(fctrl[unsafe_offset=3])
    var eps = Float32(fctrl[unsafe_offset=4])
    if n < 0 or d < 0 or n > 4096 or d > 1024:
        return PythonObject(-1)
    var zp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=z_obj))
    var tp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=zt_obj))
    var covp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=scratch_obj))
    var op = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var means = op
    var stds = op + d
    var grad = op + 2 * d
    var brk = op + 2 * d + n * d
    var n_f = Float32(n)
    var d_f = Float32(d)
    for j in range(n * d):
        grad.unsafe_store(j, 0.0)

    # invariance
    var inv_loss: Float32 = 0.0
    for i in range(n):
        for j in range(d):
            var diff = zp[unsafe_offset=i * d + j] - tp[unsafe_offset=i * d + j]
            inv_loss += diff * diff
            if lam != 0.0:
                grad.unsafe_store(i * d + j, grad[unsafe_offset=i * d + j] + lam * (2.0 / max(n_f, 1.0)) * diff)
    inv_loss = inv_loss / max(n_f, 1.0)

    # статистика z_hat: means, stds, cov и градиент
    var var_loss: Float32 = 0.0
    var cov_loss: Float32 = 0.0
    var mean_std: Float32 = 0.0
    if n >= 2:
        var denom = n_f - 1.0
        for j in range(d):
            means.unsafe_store(j, 0.0)
        for i in range(n):
            for j in range(d):
                means.unsafe_store(j, means[unsafe_offset=j] + zp[unsafe_offset=i * d + j])
        for j in range(d):
            means.unsafe_store(j, means[unsafe_offset=j] / n_f)
        for j in range(d):
            var variance: Float32 = 0.0
            for i in range(n):
                var diff = zp[unsafe_offset=i * d + j] - means[unsafe_offset=j]
                variance += diff * diff
            var std_dev = sqrt(variance / denom + eps)
            stds.unsafe_store(j, std_dev)
            mean_std += std_dev
            var_loss += max(gamma - std_dev, 0.0)
        var_loss = var_loss / d_f
        mean_std = mean_std / d_f
        # полная матрица, SIMD 8 по k: каждая полоса суммирует i по возрастанию,
        # поэтому значения те же, что в скалярном Rust (sym-запись не нужна)
        var kfull = d - (d % FW)
        for j in range(d):
            var mj = SIMD[DType.float32, FW](means[unsafe_offset=j])
            for kk in range(0, kfull, FW):
                var acc = SIMD[DType.float32, FW](0.0)
                for i in range(n):
                    var av = SIMD[DType.float32, FW](zp[unsafe_offset=i * d + j]) - mj
                    acc += av * (zp.unsafe_load[FW](i * d + kk) - means.unsafe_load[FW](kk))
                covp.unsafe_store[FW](j * d + kk, acc / SIMD[DType.float32, FW](denom))
            for k in range(kfull, d):
                var acc: Float32 = 0.0
                for i in range(n):
                    acc += (zp[unsafe_offset=i * d + j] - means[unsafe_offset=j]) * (zp[unsafe_offset=i * d + k] - means[unsafe_offset=k])
                covp.unsafe_store(j * d + k, acc / denom)
        for j in range(d):
            for k in range(j, d):
                if j != k:
                    # Rust: cov_loss += 2.0 * c * c (оба внедиагональных элемента)
                    var c = covp[unsafe_offset=j * d + k]
                    cov_loss += 2.0 * c * c
        cov_loss = cov_loss / d_f

        # градиент по дисперсии
        if mu != 0.0:
            var scale = mu / d_f
            for j in range(d):
                if stds[unsafe_offset=j] >= gamma:
                    continue
                var inv_std = 1.0 / (denom * max(stds[unsafe_offset=j], Float32(1e-8)))
                for i in range(n):
                    var centered = zp[unsafe_offset=i * d + j] - means[unsafe_offset=j]
                    grad.unsafe_store(i * d + j, grad[unsafe_offset=i * d + j] - scale * centered * inv_std)
        # градиент по ковариации
        if nu != 0.0:
            var cov_scale = nu * 2.0 / (d_f * denom)
            for a in range(n):
                for j in range(d):
                    var czv = SIMD[DType.float32, FW](0.0)
                    for kk in range(0, kfull, FW):
                        czv += covp.unsafe_load[FW](j * d + kk) * (zp.unsafe_load[FW](a * d + kk) - means.unsafe_load[FW](kk))
                    var cz: Float32 = czv.reduce_add()
                    for k in range(kfull, d):
                        cz += covp[unsafe_offset=j * d + k] * (zp[unsafe_offset=a * d + k] - means[unsafe_offset=k])
                    var centered_j = zp[unsafe_offset=a * d + j] - means[unsafe_offset=j]
                    grad.unsafe_store(a * d + j, grad[unsafe_offset=a * d + j] + cov_scale * (cz - covp[unsafe_offset=j * d + j] * centered_j))
    else:
        for j in range(d):
            means.unsafe_store(j, 0.0)
            stds.unsafe_store(j, 0.0)
        for j in range(d * d):
            covp.unsafe_store(j, 0.0)

    # статистика z_target - только в скалярный лосс (stop-grad)
    var var_target: Float32 = 0.0
    var cov_target: Float32 = 0.0
    if n >= 2:
        var denom_t = n_f - 1.0
        for j in range(d):
            means.unsafe_store(j, 0.0)
        for i in range(n):
            for j in range(d):
                means.unsafe_store(j, means[unsafe_offset=j] + tp[unsafe_offset=i * d + j])
        for j in range(d):
            means.unsafe_store(j, means[unsafe_offset=j] / n_f)
        for j in range(d):
            var variance: Float32 = 0.0
            for i in range(n):
                var diff = tp[unsafe_offset=i * d + j] - means[unsafe_offset=j]
                variance += diff * diff
            var std_dev = sqrt(variance / denom_t + eps)
            stds.unsafe_store(j, std_dev)
            var_target += max(gamma - std_dev, 0.0)
        var_target = var_target / d_f
        var kfull_t = d - (d % FW)
        for j in range(d):
            var mj = SIMD[DType.float32, FW](means[unsafe_offset=j])
            for kk in range(0, kfull_t, FW):
                var acc = SIMD[DType.float32, FW](0.0)
                for i in range(n):
                    var av = SIMD[DType.float32, FW](tp[unsafe_offset=i * d + j]) - mj
                    acc += av * (tp.unsafe_load[FW](i * d + kk) - means.unsafe_load[FW](kk))
                covp.unsafe_store[FW](j * d + kk, acc / SIMD[DType.float32, FW](denom_t))
            for k in range(kfull_t, d):
                var acc: Float32 = 0.0
                for i in range(n):
                    acc += (tp[unsafe_offset=i * d + j] - means[unsafe_offset=j]) * (tp[unsafe_offset=i * d + k] - means[unsafe_offset=k])
                covp.unsafe_store(j * d + k, acc / denom_t)
        for j in range(d):
            for k in range(j, d):
                if j != k:
                    var c = covp[unsafe_offset=j * d + k]
                    cov_target += 2.0 * c * c
        cov_target = cov_target / d_f

    var total = lam * inv_loss + mu * (var_loss + var_target) + nu * (cov_loss + cov_target)
    brk.unsafe_store(0, total)
    brk.unsafe_store(1, inv_loss)
    brk.unsafe_store(2, var_loss)
    brk.unsafe_store(3, var_target)
    brk.unsafe_store(4, cov_loss)
    brk.unsafe_store(5, cov_target)
    brk.unsafe_store(6, mean_std)
    return PythonObject(0)


def project_grad_row_owm(g_obj: PythonObject, p_obj: PythonObject, scratch_obj: PythonObject, ctrl_obj: PythonObject) raises -> PythonObject:
    # ctrl: [d]; out: g (на месте); tmp = scratch[d]
    # (g·P)[i] = Σ_k g[k]·P[k,i], k по возрастанию (порядок редукции Rust сохранён).
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var d = Int(ctrl[unsafe_offset=0])
    if d < 0 or d > 1024:
        return PythonObject(-1)
    var gp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=g_obj))
    var pp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=p_obj))
    var tmp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=scratch_obj))
    for i in range(d):
        var acc: Float32 = 0.0
        for k in range(d):
            acc += gp[unsafe_offset=k] * pp[unsafe_offset=k * d + i]
        tmp.unsafe_store(i, acc)
    for i in range(d):
        gp.unsafe_store(i, tmp[unsafe_offset=i])
    return PythonObject(0)


@export
def PyInit_hybrid_ops() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("hybrid_ops")
        m.def_function[kan_forward]("kan_forward", docstring="Чебышев forward: out[o] = Σ_i Σ_k w[o,i,k]·T_k(tanh(x_i)).")
        m.def_function[vicreg_loss_and_grad]("vicreg_loss_and_grad", docstring="VICReg loss + ∇z_hat; cov в scratch.")
        m.def_function[project_grad_row_owm]("project_grad_row_owm", docstring="g ← g·P (row-major P).")
        return m.finalize()
    except e:
        abort(String("error creating hybrid_ops:", e))
