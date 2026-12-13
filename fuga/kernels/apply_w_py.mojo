# Контракт Python -> Mojo для apply_w (плоские буферы Float32, владелец — Python).
#
# Буферы: непрерывный Float32[dim] для x/y и Float32[dim*dim] row-major для W.
# Python передаёт адреса и dim как int; Mojo не аллоцирует и не освобождает
# память, только читает/пишет по адресу, пока вызов активен.
#
# Правило ширины записи (обязательно):
#   - скалярный выход  -> unsafe_store(ptr, scalar)
#   - векторный выход  -> unsafe_store[W](ptr, simd) только при выровненном
#     указателе и запасе длины >= W; иначе хвост цикла обрабатывается отдельно
#     скалярно. Выходной буфер никогда не должен получать больше, чем dim
#     элементов: unsafe_store[W] на каждый скаляр переполняет буфер и бьёт по
#     метаданным аллокатора (поймано как "corrupted size vs. prev_size").
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime W = 8  # AVX2: 8 x float32


def matvec(w_obj: PythonObject, x_obj: PythonObject, y_obj: PythonObject, dim_obj: PythonObject) raises:
    var dim = Int(py=dim_obj)
    var wp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=w_obj))
    var xp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=x_obj))
    var yp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=y_obj))
    var full = dim - (dim % W)
    for o in range(dim):
        var acc = SIMD[DType.float32, W](0.0)
        var row = o * dim
        for i in range(0, full, W):
            acc += wp.unsafe_load[W](row + i) * xp.unsafe_load[W](i)
        # хвост: dim не кратен W -> только скалярные чтения в границах буфера
        var tail: Float32 = 0.0
        for i in range(full, dim):
            tail += wp[unsafe_offset=row + i] * xp[unsafe_offset=i]
        yp.unsafe_store(o, acc.reduce_add() + tail)


@export
def PyInit_apply_w_py() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("apply_w_py")
        m.def_function[matvec]("matvec", docstring="y[dim] = W[dim,dim] @ x[dim], flat float32.")
        return m.finalize()
    except e:
        abort(String("error creating apply_w_py:", e))
