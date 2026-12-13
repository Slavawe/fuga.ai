# sdr_index: SdrIndex::search / search_cross - top-k слотов по soft_overlap.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - слот: 128 слов UInt64; N слотов - непрерывный массив N*128
#   - размеры в элементах явно; возврат: 0 = OK, < 0 = ошибка
# Математика Rust (src/ai/sdr.rs:502, :524):
#   score = soft_overlap(a, b) = overlap / max(popcount(a), popcount(b)),
#   0.0 если max popcount == 0.
#   Порядок: score desc; ничья - индекс asc (стабильная сортировка Rust),
#   нули не отсекаются, в выдачу попадает min(N, top_k) записей.
#   search_cross: a = query ^ domain_q, b = node ^ domain_i.
from std.bit import pop_count
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime SDR_WORDS = 128
comptime W = 8  # AVX2: 8 x UInt64
comptime BAD_ARG: Int = -1


def better(score_a: Float64, idx_a: Int, score_b: Float64, idx_b: Int) -> Bool:
    # Rust: sort_by(b.1.partial_cmp(&a.1)) стабильна -> при равенстве индекс asc.
    return score_a > score_b or (score_a == score_b and idx_a < idx_b)


def run(nodes_obj: PythonObject, n_obj: PythonObject, query_obj: PythonObject, dom_q_obj: PythonObject, dom_i_obj: PythonObject, cross: Bool, top_k_obj: PythonObject, out_obj: PythonObject) raises -> Int:
    var n = Int(py=n_obj)
    var top_k = Int(py=top_k_obj)
    if n < 0 or top_k < 0:
        return BAD_ARG
    # out: Int64 idx[top_k] | Float64 score[top_k] | Int64 count
    var base_out = Int(py=out_obj)
    var oi = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=base_out)
    var os = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=base_out + top_k * 8)
    var cp = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=base_out + top_k * 16)
    if n == 0 or top_k == 0:
        cp[unsafe_offset=0] = 0
        return 0
    var np = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=nodes_obj))
    var qp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=query_obj))
    var dqp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=dom_q_obj))
    var dip = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=dom_i_obj))

    # popcount связанного запроса постоянен по узлам
    var pc_q = 0
    for base in range(0, SDR_WORDS, W):
        var qv = qp.unsafe_load[W](base)
        if cross:
            qv = qv ^ dqp.unsafe_load[W](base)
        pc_q += Int(pop_count(qv).reduce_add())

    # вставка в отсортированные out-буферы: O(N*top_k), без аллокаций
    var k = 0
    for i in range(n):
        var inter = 0
        var pc_n = 0
        for base in range(0, SDR_WORDS, W):
            var nv = np.unsafe_load[W](i * SDR_WORDS + base)
            var qv = qp.unsafe_load[W](base)
            if cross:
                nv = nv ^ dip.unsafe_load[W](base)
                qv = qv ^ dqp.unsafe_load[W](base)
            inter += Int(pop_count(qv & nv).reduce_add())
            pc_n += Int(pop_count(nv).reduce_add())
        var denom = max(pc_q, pc_n)
        var score: Float64 = 0.0
        if denom >= 1:
            score = Float64(inter) / Float64(denom)
        var pos = k
        if k == top_k:
            if not better(score, i, os[unsafe_offset=k - 1], Int(oi[unsafe_offset=k - 1])):
                continue
            pos = top_k - 1
        while pos > 0 and better(score, i, os[unsafe_offset=pos - 1], Int(oi[unsafe_offset=pos - 1])):
            if pos < top_k:
                os[unsafe_offset=pos] = os[unsafe_offset=pos - 1]
                oi[unsafe_offset=pos] = oi[unsafe_offset=pos - 1]
            pos -= 1
        os[unsafe_offset=pos] = score
        oi[unsafe_offset=pos] = Int64(i)
        if k < top_k:
            k += 1
    cp[unsafe_offset=0] = Int64(k)
    return 0


def search(nodes_obj: PythonObject, n_obj: PythonObject, query_obj: PythonObject, top_k_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    return PythonObject(run(nodes_obj, n_obj, query_obj, query_obj, query_obj, False, top_k_obj, out_obj))


# def_function принимает максимум 8 аргументов, поэтому выходы упакованы в out_obj.
def search_cross(nodes_obj: PythonObject, n_obj: PythonObject, query_obj: PythonObject, dom_q_obj: PythonObject, dom_i_obj: PythonObject, top_k_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    return PythonObject(run(nodes_obj, n_obj, query_obj, dom_q_obj, dom_i_obj, True, top_k_obj, out_obj))


@export
def PyInit_sdr_index() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("sdr_index")
        m.def_function[search]("search", docstring="top-k nodes by soft_overlap; out: Int64 idx[k] | Float64 score[k] | Int64 count.")
        m.def_function[search_cross]("search_cross", docstring="top-k by soft_overlap of bound query/node.")
        return m.finalize()
    except e:
        abort(String("error creating sdr_index:", e))
