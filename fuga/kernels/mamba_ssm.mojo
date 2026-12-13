# mamba_ssm: Стадия 8 - пошаговый (стриминговый) проход Selective SSM.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; веса/буферы/входы/выходы - плоские по адресу
#   - def_function: не больше 8 аргументов; размеры - в sizes[5]
#   - возврат: 0 = OK, < 0 = нулевой указатель / неверная длина
# Математика (astral/mamba_jepa_hybrid.py::MambaSSM.forward, mamba_scan.cu):
#   A = -exp(a[d,s]); dt = sigmoid(delta[d]);
#   h_t = h_{t-1} + dt * (A*h_{t-1} + B[d,s]*x_t[d]);  y_t[d] = sum_s C[d,s]*h_t[s]
# Чанковый параллельный скан (mamba_scan.cu) считает ту же рекурренту, поэтому
# расхождение - только порядок округления; паритет проверяет mamba_parity_client.
from std.math import exp
from std.memory import stack_allocation
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime BAD_ARG: Int = -1


def sigmoid(v: Float32) -> Float32:
    return 1.0 / (1.0 + exp(-v))


def mamba_step(
    x_obj: PythonObject,
    a_obj: PythonObject,
    b_obj: PythonObject,
    c_obj: PythonObject,
    delta_obj: PythonObject,
    h_obj: PythonObject,
    y_obj: PythonObject,
    sizes_obj: PythonObject,
) raises -> PythonObject:
    # sizes: [B, L, D, S, 0]
    var sizes = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=sizes_obj))
    var nb = Int(sizes[unsafe_offset=0])
    var nl = Int(sizes[unsafe_offset=1])
    var nd = Int(sizes[unsafe_offset=2])
    var ns = Int(sizes[unsafe_offset=3])
    if nb <= 0 or nl <= 0 or nd <= 0 or ns <= 0:
        return PythonObject(BAD_ARG)
    var xp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=x_obj))
    var ap = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var cp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=c_obj))
    var dp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=delta_obj))
    var hp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=h_obj))
    var yp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=y_obj))
    # h: [B, D, S] - стартовое состояние, перезаписывается финальным
    for bi in range(nb):
        for d in range(nd):
            var dt = sigmoid(dp[unsafe_offset=d])
            for s in range(ns):
                var av = -exp(ap[unsafe_offset=d * ns + s])
                var bv = bp[unsafe_offset=d * ns + s]
                var cv = cp[unsafe_offset=d * ns + s]
                var h = hp[unsafe_offset=(bi * nd + d) * ns + s]
                for t in range(nl):
                    var xt = xp[unsafe_offset=(bi * nl + t) * nd + d]
                    h = h + dt * (av * h + bv * xt)
                    yp[unsafe_offset=(bi * nl + t) * nd + d] += cv * h
                hp[unsafe_offset=(bi * nd + d) * ns + s] = h
    return PythonObject(0)


def mamba_backward(
    x_obj: PythonObject,
    a_obj: PythonObject,
    b_obj: PythonObject,
    c_obj: PythonObject,
    delta_obj: PythonObject,
    dy_obj: PythonObject,
    grads_obj: PythonObject,
    sizes_obj: PythonObject,
) raises -> PythonObject:
    # sizes: [B, L, D, S, 0]
    # grads: dx[B*L*D] | da[D*S] | db[D*S] | dc[D*S] | ddelta[D]
    # Тот же обратный скан, что mamba_scan_backward.cu; состояния h_before[t]
    # хранятся явно (тест на малых L, чекпойнтинг не нужен).
    var sizes = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=sizes_obj))
    var nb = Int(sizes[unsafe_offset=0])
    var nl = Int(sizes[unsafe_offset=1])
    var nd = Int(sizes[unsafe_offset=2])
    var ns = Int(sizes[unsafe_offset=3])
    if nb <= 0 or nl <= 0 or nd <= 0 or ns <= 0 or ns > 32 or nl > 4096:
        return PythonObject(BAD_ARG)
    var xp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=x_obj))
    var ap = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var cp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=c_obj))
    var dp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=delta_obj))
    var dyp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=dy_obj))
    var gp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=grads_obj))
    var dx = gp
    var da = gp + nb * nl * nd
    var db = da + nd * ns
    var dc = db + nd * ns
    var ddelta = dc + nd * ns
    for i in range(nd * ns):
        da[unsafe_offset=i] = 0.0
        db[unsafe_offset=i] = 0.0
        dc[unsafe_offset=i] = 0.0
    for i in range(nd):
        ddelta[unsafe_offset=i] = 0.0
    for i in range(nb * nl * nd):
        dx[unsafe_offset=i] = 0.0
    # h_before[(bi*L + t)*D*S + d*S + s] - состояние ДО шага t
    var hbuf = stack_allocation[4096 * 32, Float32]()
    for bi in range(nb):
        for d in range(nd):
            var dt = sigmoid(dp[unsafe_offset=d])
            for s in range(ns):
                var av = -exp(ap[unsafe_offset=d * ns + s])
                var bv = bp[unsafe_offset=d * ns + s]
                var h: Float32 = 0.0
                for t in range(nl):
                    hbuf[unsafe_offset=((bi * nl + t) * nd + d) * ns + s] = h
                    h = h + dt * (av * h + bv * xp[unsafe_offset=(bi * nl + t) * nd + d])
    var dh = stack_allocation[32, Float32]()
    for bi in range(nb):
        for d in range(nd):
            for s in range(ns):
                dh[unsafe_offset=s] = 0.0
            var ddt_total: Float32 = 0.0
            var dt = sigmoid(dp[unsafe_offset=d])
            for t in range(nl - 1, -1, -1):
                var xt = xp[unsafe_offset=(bi * nl + t) * nd + d]
                var dyt = dyp[unsafe_offset=(bi * nl + t) * nd + d]
                var dx_acc: Float32 = 0.0
                for s in range(ns):
                    var av = -exp(ap[unsafe_offset=d * ns + s])
                    var cv = cp[unsafe_offset=d * ns + s]
                    var bv = bp[unsafe_offset=d * ns + s]
                    var coef = 1.0 + dt * av
                    var hp = hbuf[unsafe_offset=((bi * nl + t) * nd + d) * ns + s]
                    dh[unsafe_offset=s] = dyt * cv + coef * dh[unsafe_offset=s]
                    # h_t = h_{t-1} + dt*(A*h_{t-1} + B*x_t): для c нужен h_t
                    var hcur = hp + dt * (av * hp + bv * xt)
                    da[unsafe_offset=d * ns + s] += dh[unsafe_offset=s] * dt * hp
                    db[unsafe_offset=d * ns + s] += dh[unsafe_offset=s] * dt * xt
                    dc[unsafe_offset=d * ns + s] += dyt * hcur
                    ddt_total += dh[unsafe_offset=s] * (av * hp + bv * xt)
                    dx_acc += dh[unsafe_offset=s] * dt * bv
                dx[unsafe_offset=(bi * nl + t) * nd + d] = dx_acc
            ddelta[unsafe_offset=d] += ddt_total * dt * (1.0 - dt)
    for d in range(nd):
        for s in range(ns):
            da[unsafe_offset=d * ns + s] = da[unsafe_offset=d * ns + s] * (-exp(ap[unsafe_offset=d * ns + s]))
    return PythonObject(0)


@export
def PyInit_mamba_ssm() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mamba_ssm")
        m.def_function[mamba_step]("mamba_step", docstring="Пошаговый SSM: h_t = h + dt*(A*h + B*x), y = C*h.")
        m.def_function[mamba_backward]("mamba_backward", docstring="Обратный скан SSM: dx/da/db/dc/ddelta.")
        return m.finalize()
    except e:
        abort(String("error creating mamba_ssm:", e))
