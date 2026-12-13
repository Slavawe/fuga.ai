# byte_basis(b): u8 -> упакованный битсет 128 x UInt64 (SDR 8192).
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; буферы принимаются по адресу
#   - 64-битные seed/hash: знаковый int64 -> UInt64(Int(py=...))
#   - возврат: 0 = OK, < 0 = ошибка
# Алгоритм: byte_basis_core.mojo.
from std.bit import pop_count
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from byte_basis_core import SDR_WORDS, deterministic_hv, fnv1a_byte, sparsify

def byte_basis_into(b_obj: PythonObject, out_obj: PythonObject) raises:
    var sdr = sparsify(deterministic_hv(fnv1a_byte(UInt8(Int(py=b_obj)))))
    var outp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    for i in range(SDR_WORDS):
        outp.unsafe_store(i, sdr[i])


def popcount_bitset(addr_obj: PythonObject, words_obj: PythonObject) raises -> PythonObject:
    var words = Int(py=words_obj)
    var p = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=addr_obj))
    var total = 0
    for i in range(words):
        total += Int(pop_count(p.unsafe_load(i)))
    return PythonObject(total)


@export
def PyInit_byte_basis() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("byte_basis")
        m.def_function[byte_basis_into]("byte_basis", docstring="b -> 128 x UInt64 SDR at out_addr.")
        m.def_function[popcount_bitset]("popcount_bitset", docstring="popcount over words at addr.")
        return m.finalize()
    except e:
        abort(String("error creating byte_basis:", e))
