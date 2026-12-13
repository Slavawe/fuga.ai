# latent_jepa: Стадия 2 - apply_p, predict_next, learn_transition_with_p, OWM.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - матрицы d x d - row-major Float32; векторы - Float32[d]
#   - def_function принимает не больше 8 аргументов: параметры и выходы
#     упакованы в плоские буферы (ctrl: Float64[4] = [lr, stride, cap_every,
#     updates_inout])
#   - возврат: 0 = OK; owm_update возвращает k (число консолидированных
#     направлений, 0 = нечего/вырождено); < 0 = неверная длина
# Математика Rust (src/ai/latent_jepa.rs):
#   apply_p (195): y = P·x, без нормализации
#   predict_next (408): x = encode(structure(ctx)); y = normalize(W·x)
#   learn_transition_with_p (295): stride/cap/ROW_NORM_CAP=2.0
#   owm_update (576): P <- P - P·Aᵀ·(A·P·Aᵀ + α·I)⁻¹·A·P
#     A - до k ортонормированных направлений (Грам-Шмидт, норма desc,
#     ничья - исходный индекс asc), обращение K×K - f32 как в Rust,
#     для побитового паритета.
from std.math import sqrt
from std.memory import stack_allocation
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from sdr_encoder import encode
from sdr_structure import structure_sdr_from_sdrs

comptime W = 8  # AVX2: 8 x float32
comptime SDR_WORDS = 128
comptime LATENT_DIM = 768
comptime MAX_K = 64  # потолок top_k для OWM (стековые буферы)
comptime MAX_DIRS = 1024  # потолок числа направлений за вызов


def matvec(m_obj: PythonObject, x_obj: PythonObject, y_obj: PythonObject, dim: Int) raises:
    var mp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=m_obj))
    var xp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=x_obj))
    var yp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=y_obj))
    var full = dim - (dim % W)
    for o in range(dim):
        var acc = SIMD[DType.float32, W](0.0)
        var row = o * dim
        for i in range(0, full, W):
            acc += mp.unsafe_load[W](row + i) * xp.unsafe_load[W](i)
        var tail: Float32 = 0.0
        for i in range(full, dim):
            tail += mp[unsafe_offset=row + i] * xp[unsafe_offset=i]
        yp.unsafe_store(o, acc.reduce_add() + tail)


def normalize(y_obj: PythonObject, dim: Int) raises:
    var yp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=y_obj))
    var norm: Float32 = 0.0
    for i in range(dim):
        var v = yp[unsafe_offset=i]
        norm += v * v
    norm = sqrt(norm)
    if norm < Float32(1e-8):
        norm = Float32(1e-8)
    for i in range(dim):
        yp[unsafe_offset=i] = yp[unsafe_offset=i] / norm


def apply_p(p_obj: PythonObject, x_obj: PythonObject, y_obj: PythonObject, dim_obj: PythonObject) raises -> PythonObject:
    var dim = Int(py=dim_obj)
    if dim < 0:
        return PythonObject(-1)
    matvec(p_obj, x_obj, y_obj, dim)
    return PythonObject(0)


def predict_next(ctx_obj: PythonObject, n_obj: PythonObject, proj_obj: PythonObject, w_obj: PythonObject, out_obj: PythonObject, dim_obj: PythonObject) raises -> PythonObject:
    var n = Int(py=n_obj)
    var dim = Int(py=dim_obj)
    if n < 0:
        return PythonObject(-1)
    # stack_allocation: адрес живёт до конца области видимости и передаётся в
    # другие функции; InlineArray для этого не годится (его хранилище может
    # быть переиспользовано, если компилятор считает значение мёртвым).
    var sdr = stack_allocation[SDR_WORDS, UInt64]()
    var enc = stack_allocation[LATENT_DIM, Float32]()
    var rc = structure_sdr_from_sdrs(ctx_obj, n_obj, PythonObject(Int(sdr)))
    if Int(py=rc) != 0:
        return rc
    encode(PythonObject(Int(sdr)), proj_obj, PythonObject(Int(enc)), dim_obj)
    matvec(w_obj, PythonObject(Int(enc)), out_obj, dim)
    normalize(out_obj, dim)
    return PythonObject(0)


def learn_transition_with_p(ctx_obj: PythonObject, n_obj: PythonObject, actual_obj: PythonObject, proj_obj: PythonObject, w_obj: PythonObject, p_obj: PythonObject, ctrl_obj: PythonObject, dim_obj: PythonObject) raises -> PythonObject:
    var n = Int(py=n_obj)
    var dim = Int(py=dim_obj)
    if n < 0:
        return PythonObject(-1)
    if n == 0:
        return PythonObject(Float64(0.0))
    var ctrl = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var lr = Float32(ctrl[unsafe_offset=0])
    var stride = Int64(ctrl[unsafe_offset=1])
    var cap_every = Int64(ctrl[unsafe_offset=2])
    var updates = Int64(ctrl[unsafe_offset=3]) + 1
    ctrl[unsafe_offset=3] = Float64(updates)
    var apply_delta = stride > 0 and updates % stride == 0

    var sdr = stack_allocation[SDR_WORDS, UInt64]()
    var rc = structure_sdr_from_sdrs(ctx_obj, n_obj, PythonObject(Int(sdr)))
    if Int(py=rc) != 0:
        return rc
    var x = stack_allocation[LATENT_DIM, Float32]()
    var target = stack_allocation[LATENT_DIM, Float32]()
    var pred = stack_allocation[LATENT_DIM, Float32]()
    var px = stack_allocation[LATENT_DIM, Float32]()
    encode(PythonObject(Int(sdr)), proj_obj, PythonObject(Int(x)), dim_obj)
    encode(actual_obj, proj_obj, PythonObject(Int(target)), dim_obj)
    if apply_delta:
        matvec(w_obj, PythonObject(Int(x)), PythonObject(Int(pred)), dim)
        normalize(PythonObject(Int(pred)), dim)
        matvec(p_obj, PythonObject(Int(x)), PythonObject(Int(px)), dim)
    else:
        for i in range(dim):
            pred[i] = x[i]
            px[i] = x[i]

    var wp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=w_obj))
    var err: Float32 = 0.0
    var full = dim - (dim % W)
    for o in range(dim):
        var e = target[o] - pred[o]
        err += e * e
        if apply_delta:
            var row = o * dim
            var le = lr * e
            for i in range(0, full, W):
                wp.unsafe_store[W](row + i, wp.unsafe_load[W](row + i) + le * px.unsafe_load[W](i))
            for i in range(full, dim):
                wp[unsafe_offset=row + i] += le * px[unsafe_offset=i]
    if apply_delta and cap_every > 0 and updates % cap_every == 0:
        for o in range(dim):
            var row = o * dim
            var sq: Float32 = 0.0
            for i in range(dim):
                sq += wp[unsafe_offset=row + i] * wp[unsafe_offset=row + i]
            if sq > Float32(2.0):
                var scale = sqrt(Float32(2.0) / sq)
                for i in range(dim):
                    wp[unsafe_offset=row + i] *= scale
    return PythonObject(Float64(sqrt(err)))


def fabs(v: Float32) -> Float32:
    if v < 0.0:
        return -v
    return v


def owm_update(start_obj: PythonObject, dirs_obj: PythonObject, m_obj: PythonObject, top_k_obj: PythonObject, alpha_obj: PythonObject, out_obj: PythonObject, dim_obj: PythonObject) raises -> PythonObject:
    # out не должен пересекаться с start: pnew читает start целиком.
    var dim = Int(py=dim_obj)
    var m = Int(py=m_obj)
    var top_k = Int(py=top_k_obj)
    var alpha = Float32(Float64(py=alpha_obj))
    if dim != LATENT_DIM or m < 0 or m > MAX_DIRS or top_k < 0 or top_k > MAX_K:
        return PythonObject(-1)
    if m == 0 or top_k == 0:
        return PythonObject(0)
    var k = top_k
    if k > m:
        k = m
    var dp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=dirs_obj))

    # нормы² один раз; отбор - max при строгом >, т.е. ничья -> индекс asc
    var norms = InlineArray[Float32, MAX_DIRS](fill=0.0)
    for i in range(m):
        var sq: Float32 = 0.0
        for j in range(dim):
            sq += dp[i * dim + j] * dp[i * dim + j]
        norms[i] = sq
    var used = InlineArray[Bool, MAX_DIRS](fill=False)
    var a = InlineArray[Float32, MAX_K * LATENT_DIM](fill=0.0)
    var nchosen = 0
    var res = InlineArray[Float32, LATENT_DIM](fill=0.0)
    for _ in range(m):
        if nchosen >= k:
            break
        var best = -1
        var best_norm: Float32 = -1.0
        for i in range(m):
            if not used[i] and (best < 0 or norms[i] > best_norm):
                best = i
                best_norm = norms[i]
        used[best] = True
        for j in range(dim):
            res[j] = dp[best * dim + j]
        for c in range(nchosen):
            var dot: Float32 = 0.0
            for j in range(dim):
                dot += a[c * dim + j] * res[j]
            for j in range(dim):
                res[j] -= dot * a[c * dim + j]
        var norm: Float32 = 0.0
        for j in range(dim):
            norm += res[j] * res[j]
        norm = sqrt(norm)
        if norm > Float32(1e-6):
            for j in range(dim):
                a[nchosen * dim + j] = res[j] / norm
            nchosen += 1
    if nchosen == 0:
        return PythonObject(0)
    k = nchosen

    # pat = P·Aᵀ (d×k); mtx = A·pat + α·I (k×k)
    var pat = InlineArray[Float32, MAX_K * LATENT_DIM](fill=0.0)
    var sp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=start_obj))
    for l in range(dim):
        for j in range(k):
            var acc: Float32 = 0.0
            for c in range(dim):
                acc += sp[l * dim + c] * a[j * dim + c]
            pat[l * k + j] = acc
    var mtx = InlineArray[Float32, MAX_K * MAX_K](fill=0.0)
    for i in range(k):
        for j in range(k):
            var acc: Float32 = 0.0
            for l in range(dim):
                acc += a[i * dim + l] * pat[l * k + j]
            mtx[i * k + j] = acc
        mtx[i * k + i] += alpha

    # обращение K×K: гаусс с частичным выбором, f32 как в Rust invert_square
    var mat = InlineArray[Float32, MAX_K * MAX_K](fill=0.0)
    var minv = InlineArray[Float32, MAX_K * MAX_K](fill=0.0)
    for i in range(k * k):
        mat[i] = mtx[i]
    for i in range(k):
        minv[i * k + i] = 1.0
    for col in range(k):
        var piv = col
        var best = fabs(mat[col * k + col])
        for r in range(col + 1, k):
            var v = fabs(mat[r * k + col])
            if v > best:
                best = v
                piv = r
        if best < Float32(1e-12):
            return PythonObject(0)
        if piv != col:
            for j in range(k):
                var t = mat[col * k + j]
                mat[col * k + j] = mat[piv * k + j]
                mat[piv * k + j] = t
                t = minv[col * k + j]
                minv[col * k + j] = minv[piv * k + j]
                minv[piv * k + j] = t
        var d = mat[col * k + col]
        for j in range(k):
            mat[col * k + j] /= d
            minv[col * k + j] /= d
        for r in range(k):
            if r == col:
                continue
            var f = mat[r * k + col]
            if fabs(f) < Float32(1e-15):
                continue
            for j in range(k):
                mat[r * k + j] -= f * mat[col * k + j]
                minv[r * k + j] -= f * minv[col * k + j]

    # tm = pat·M⁻¹ (d×k); xa = tm·A (d×d)
    var tm = InlineArray[Float32, MAX_K * LATENT_DIM](fill=0.0)
    for i in range(dim):
        for j in range(k):
            var acc: Float32 = 0.0
            for l in range(k):
                acc += pat[i * k + l] * minv[l * k + j]
            tm[i * k + j] = acc
    var xa = InlineArray[Float32, LATENT_DIM * LATENT_DIM](fill=0.0)
    for i in range(dim):
        for j in range(dim):
            var acc: Float32 = 0.0
            for l in range(k):
                acc += tm[i * k + l] * a[l * dim + j]
            xa[i * dim + j] = acc

    # P_new = P − XA·P: по j SIMD, накопление по l возрастанию - порядок
    # сложений тот же, что в скалярном Rust, поэтому бит в бит.
    var outp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var full = dim - (dim % W)
    for i in range(dim):
        for j in range(0, full, W):
            var acc = SIMD[DType.float32, W](0.0)
            for l in range(dim):
                acc += xa[i * dim + l] * sp.unsafe_load[W](l * dim + j)
            outp.unsafe_store[W](i * dim + j, sp.unsafe_load[W](i * dim + j) - acc)
        for j in range(full, dim):
            var acc: Float32 = 0.0
            for l in range(dim):
                acc += xa[i * dim + l] * sp[l * dim + j]
            outp[unsafe_offset=i * dim + j] = sp[i * dim + j] - acc
    return PythonObject(k)


@export
def PyInit_latent_jepa() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("latent_jepa")
        m.def_function[apply_p]("apply_p", docstring="y = P·x (no normalize).")
        m.def_function[predict_next]("predict_next", docstring="ctx[n] -> normalize(W·encode(structure(ctx))).")
        m.def_function[learn_transition_with_p]("learn_transition_with_p", docstring="Widrow-Hoff delta along P·x; ctrl = [lr, stride, cap_every, updates].")
        m.def_function[owm_update]("owm_update", docstring="P <- P - P·Aᵀ·(A·P·Aᵀ+αI)⁻¹·A·P; out != start.")
        return m.finalize()
    except e:
        abort(String("error creating latent_jepa:", e))
