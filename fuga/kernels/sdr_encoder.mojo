# SdrEncoder::encode: битсет 128 x UInt64 (8192 бита) -> плотный Float32[dim].
#
# Математика Rust (src/ai/latent_jepa.rs:77):
#   для каждого установленного бита (по возрастанию) и каждого латента:
#     h = splitmix-подобный hash(seed, latent, bit); v[latent] += ±1
#   затем L2-норма.
# Здесь hash вынесен в таблицу проекций Float32[8192 x dim] (строится один раз),
# поэтому горячий вызов — только сложение строк: порядок обхода (биты и латенты
# по возрастанию) тот же, что в Rust, значит результат совпадает бит в бит.
#
# Контракт буферов: владелец памяти — Python (array / mmap), Mojo читает и пишет
# по адресу, не аллоцирует и не освобождает. Размеры передаются явно (dim).
# seed едет как знаковый int64 (дополнение до двух): UInt64(Int(py=...)).
from std.bit import count_trailing_zeros
from std.math import sqrt
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime SDR_DIM = 8192
comptime SDR_WORDS = 128
comptime W = 8  # AVX2: 8 x float32


def hash_latent(seed: UInt64, latent: Int, bit: Int) -> UInt64:
    var x = seed + UInt64(latent) * 0x9E3779B97F4A7C15 + UInt64(bit)
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    return x ^ (x >> 31)


def build_projection(seed_obj: PythonObject, proj_obj: PythonObject, dim_obj: PythonObject) raises:
    var seed = UInt64(Int(py=seed_obj))
    var dim = Int(py=dim_obj)
    var p = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=proj_obj))
    for bit in range(SDR_DIM):
        var row = bit * dim
        for latent in range(dim):
            var value: Float32 = -1.0
            if (hash_latent(seed, latent, bit) & 1) == 0:
                value = 1.0
            p[unsafe_offset=row + latent] = value


def encode(bits_obj: PythonObject, proj_obj: PythonObject, out_obj: PythonObject, dim_obj: PythonObject) raises:
    var dim = Int(py=dim_obj)
    var bp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=bits_obj))
    var pp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=proj_obj))
    var yp = Pointer[mut=True, Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    # блок латентов копит по битам в SIMD-регистре: для каждого латента порядок
    # сложений (биты по возрастанию) тот же, что в Rust, поэтому результат
    # совпадает с точностью до 1 ulp. Запись — только скалярная.
    var full = dim - (dim % W)
    for base in range(0, full, W):
        var acc = SIMD[DType.float32, W](0.0)
        for wi in range(SDR_WORDS):
            var w = bp[unsafe_offset=wi]
            while w != 0:
                var bit = wi * 64 + Int(count_trailing_zeros(w))
                w &= w - 1
                acc += pp.unsafe_load[W](bit * dim + base)
        for k in range(W):
            yp[unsafe_offset=base + k] = acc[k]
    for base in range(full, dim):
        var tail: Float32 = 0.0
        for wi in range(SDR_WORDS):
            var w = bp[unsafe_offset=wi]
            while w != 0:
                var bit = wi * 64 + Int(count_trailing_zeros(w))
                w &= w - 1
                tail += pp[unsafe_offset=bit * dim + base]
        yp[unsafe_offset=base] = tail
    var norm: Float32 = 0.0
    for i in range(dim):
        var v = yp[unsafe_offset=i]
        norm += v * v
    norm = sqrt(norm)
    if norm < Float32(1e-8):
        norm = Float32(1e-8)
    for i in range(dim):
        yp[unsafe_offset=i] = yp[unsafe_offset=i] / norm


@export
def PyInit_sdr_encoder() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("sdr_encoder")
        m.def_function[build_projection]("build_projection", docstring="seed -> Float32[8192,dim] at proj_addr.")
        m.def_function[encode]("encode", docstring="bits[128] x proj[8192,dim] -> out[dim], normalized.")
        return m.finalize()
    except e:
        abort(String("error creating sdr_encoder:", e))
