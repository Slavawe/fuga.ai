# VSA над битсетами SDR: 128 x UInt64 = 1 КБ на слот.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - слот: ровно 128 слов UInt64; N слотов - непрерывный массив N*128
#   - размеры в элементах явно; выход за границы индекса возвращает 0
#   - возврат: 0 = OK, < 0 = нулевой указатель / неверная длина
from std.bit import pop_count
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime SDR_WORDS = 128
comptime SDR_DIM = SDR_WORDS * 64
comptime BAD_ARG: Int = -1


def zero(out_obj: PythonObject) raises -> PythonObject:
    var outp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    for i in range(SDR_WORDS):
        outp[unsafe_offset=i] = 0
    return PythonObject(0)


def popcount(a_obj: PythonObject) raises -> PythonObject:
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var total = 0
    for i in range(SDR_WORDS):
        total += Int(pop_count(ap[unsafe_offset=i]))
    return PythonObject(total)


def bit_at(a_obj: PythonObject, idx_obj: PythonObject) raises -> PythonObject:
    var idx = Int(py=idx_obj)
    if idx < 0 or idx >= SDR_DIM:
        return PythonObject(0)
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    return PythonObject(Int((ap[unsafe_offset=idx >> 6] >> UInt64(idx & 63)) & 1))


def overlap(a_obj: PythonObject, b_obj: PythonObject) raises -> PythonObject:
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var total = 0
    for i in range(SDR_WORDS):
        total += Int(pop_count(ap[unsafe_offset=i] & bp[unsafe_offset=i]))
    return PythonObject(total)


def soft_overlap(a_obj: PythonObject, b_obj: PythonObject) raises -> PythonObject:
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var inter = 0
    var pc_a = 0
    var pc_b = 0
    for i in range(SDR_WORDS):
        var wa = ap[unsafe_offset=i]
        var wb = bp[unsafe_offset=i]
        inter += Int(pop_count(wa & wb))
        pc_a += Int(pop_count(wa))
        pc_b += Int(pop_count(wb))
    var denom = max(pc_a, pc_b)
    if denom < 1:
        return PythonObject(Float64(0.0))
    return PythonObject(Float64(inter) / Float64(denom))


def bind(a_obj: PythonObject, b_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var outp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    for i in range(SDR_WORDS):
        outp[unsafe_offset=i] = ap[unsafe_offset=i] ^ bp[unsafe_offset=i]
    return PythonObject(0)


def union(sdrs_obj: PythonObject, n_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    var n = Int(py=n_obj)
    if n < 1:
        return PythonObject(BAD_ARG)
    var base = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=sdrs_obj))
    var outp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    for i in range(SDR_WORDS):
        var acc: UInt64 = 0
        for k in range(n):
            acc |= base[unsafe_offset=k * SDR_WORDS + i]
        outp[unsafe_offset=i] = acc
    return PythonObject(0)


def bundle(self_obj: PythonObject, others_obj: PythonObject, n_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    var n = Int(py=n_obj)
    if n < 0:
        return PythonObject(BAD_ARG)
    var sp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=self_obj))
    var base = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=others_obj))
    var outp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var mid = (n + 1) // 2  # Rust: (others.len() + 1) / 2, порог строго >
    for i in range(SDR_WORDS):
        var selfw = sp[unsafe_offset=i]
        var word: UInt64 = 0
        for bi in range(64):
            var ones = Int((selfw >> UInt64(bi)) & 1)
            for k in range(n):
                ones += Int((base[unsafe_offset=k * SDR_WORDS + i] >> UInt64(bi)) & 1)
            if ones > mid:
                word |= UInt64(1) << UInt64(bi)
        outp[unsafe_offset=i] = word
    return PythonObject(0)


@export
def PyInit_vsa_bits() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("vsa_bits")
        m.def_function[zero]("zero", docstring="out[128] = 0.")
        m.def_function[popcount]("popcount", docstring="popcount over 128 words.")
        m.def_function[bit_at]("bit_at", docstring="bit idx (0 if out of range).")
        m.def_function[overlap]("overlap", docstring="popcount(a & b).")
        m.def_function[soft_overlap]("soft_overlap", docstring="overlap / max(popcount).")
        m.def_function[bind]("bind", docstring="out = a ^ b.")
        m.def_function[union]("union", docstring="out = OR of n slots.")
        m.def_function[bundle]("bundle", docstring="out = majority(self + n others).")
        return m.finalize()
    except e:
        abort(String("error creating vsa_bits:", e))
