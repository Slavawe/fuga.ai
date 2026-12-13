# Пилот Mojo: apply_w (768x768 matvec + норма) против Rust-эталона.
# Запуск: .venv/bin/mojo run mojo/apply_w_pilot.mojo
from std.math import sqrt
from std.time import perf_counter_ns

comptime LATENT_DIM = 768
comptime REPS = 100
comptime W = 8  # AVX2: 8 x float32


def matvec(w: List[Float32], x: List[Float32]) -> List[Float32]:
    var y = List[Float32]()
    for o in range(LATENT_DIM):
        var acc: Float32 = 0.0
        for i in range(LATENT_DIM):
            acc += w[o * LATENT_DIM + i] * x[i]
        y.append(acc)
    return y^


def matvec_simd(w: List[Float32], x: List[Float32]) -> List[Float32]:
    var y = List[Float32](capacity=LATENT_DIM)
    var wp = w.unsafe_ptr()
    var xp = x.unsafe_ptr()
    for o in range(LATENT_DIM):
        var acc = SIMD[DType.float32, W](0.0)
        var row = o * LATENT_DIM
        for i in range(0, LATENT_DIM, W):
            acc += wp.unsafe_load[W](row + i) * xp.unsafe_load[W](i)
        y.append(acc.reduce_add())
    return y^


def report(name: String, y: List[Float32]):
    var norm: Float32 = 0.0
    for v in y:
        norm += v * v
    norm = sqrt(norm)
    if norm < Float32(1e-8):
        norm = Float32(1e-8)
    var q: Int = 0
    for v in y:
        q += Int(v / norm * 1000000.0 + 0.5)
    print(name, "sum_q:", q)


def main():
    var w = List[Float32](capacity=LATENT_DIM * LATENT_DIM)
    for i in range(LATENT_DIM * LATENT_DIM):
        w.append(Float32((UInt64(i) * 2654435761) % 10007) / 10007.0)
    var x = List[Float32](capacity=LATENT_DIM)
    for i in range(LATENT_DIM):
        x.append(Float32((UInt64(i) * 40503) % 997) / 997.0)
    print("LATENT_DIM:", LATENT_DIM, "simd width:", W)

    report("scalar", matvec(w, x))
    report("simd  ", matvec_simd(w, x))

    var sink: Float32 = 0.0
    var t0 = perf_counter_ns()
    for rep in range(REPS):
        var yy = matvec(w, x)
        sink += yy[rep % LATENT_DIM]
    var t1 = perf_counter_ns()
    print("scalar matvec:", Float64(t1 - t0) / Float64(REPS) / 1e6, "ms")

    sink = 0.0
    t0 = perf_counter_ns()
    for rep in range(REPS):
        var yy = matvec_simd(w, x)
        sink += yy[rep % LATENT_DIM]
    t1 = perf_counter_ns()
    print("simd   matvec:", Float64(t1 - t0) / Float64(REPS) / 1e6, "ms (sink:", sink, ")")
