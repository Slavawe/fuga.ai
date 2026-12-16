# structure_sdr_from_sdrs и encode_bytes_sdr: позиционная свёртка SDR.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - слот: 128 слов UInt64; n слотов - непрерывный массив n*128
#   - размеры в элементах явно; возврат: 0 = OK, < 0 = ошибка
# Математика Rust (src/ai/sdr.rs:379, :451):
#   shift(pos) = pos * 977 % 8192
#   counts[(bit + shift) % 8192] += 1 по всем активным битам всех слотов
#   отбор: count desc, fnv1a(bit as u64 LE) asc; target = 492 (structure)
#   или 164 (encode_bytes); нулевые счётчики отбрасываются до отбора.
from std.bit import count_trailing_zeros
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from byte_basis_core import SDR_DIM, SDR_WORDS, deterministic_hv, fnv1a_byte, sparsify

comptime STRUCTURE_STRIDE = 977
comptime STRUCTURE_TARGET = 492  # ceil(8192 * 0.06)
comptime ENCODE_TARGET = 164  # ceil(8192 * 0.02)
comptime MASK = SDR_DIM - 1  # SDR_DIM - степень двойки


def fnv1a_index(bit: Int) -> UInt64:
    # Rust: crystal::fnv1a(&(bit as u64).to_le_bytes()) - 8 байт little-endian.
    var h: UInt64 = 0xCBF29CE484222325
    var v = UInt64(bit)
    for i in range(8):
        h ^= (v >> UInt64(i * 8)) & 0xFF
        h *= 0x100000001B3
    return h


def accumulate(mut counts: List[UInt32], src_addr: Int, shift: Int):
    var sp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=src_addr)
    for wi in range(SDR_WORDS):
        var w = sp[unsafe_offset=wi]
        var base = wi * 64
        while w != 0:
            var bit = base + Int(count_trailing_zeros(w))
            w &= w - 1
            counts[(bit + shift) & MASK] += 1


def select_top(counts: List[UInt32], target: Int, out_addr: Int, mut hist: List[Int]):
    var outp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=out_addr)
    for i in range(SDR_WORDS):
        outp[unsafe_offset=i] = 0

    var maxc = 0
    for i in range(SDR_DIM):
        var c = Int(counts[i])
        if c > maxc:
            maxc = c
    if maxc == 0:
        return

    # hist переиспользуется между вызовами: растём до maxc+1 и обнуляем только
    # используемый префикс (в батче это убирает 128 аллокаций на шаг).
    while len(hist) < maxc + 1:
        hist.append(0)
    for i in range(maxc + 1):
        hist[i] = 0
    for i in range(SDR_DIM):
        var c = Int(counts[i])
        if c > 0:
            hist[c] += 1

    var cum = 0
    var threshold = maxc
    while threshold > 1 and cum + hist[threshold] < target:
        cum += hist[threshold]
        threshold -= 1
    var need = target - cum

    var tie_bits = List[Int]()
    var tie_hash = List[UInt64]()
    for i in range(SDR_DIM):
        var c = Int(counts[i])
        if c > threshold:
            outp[unsafe_offset=i >> 6] |= UInt64(1) << UInt64(i & 63)
        elif c == threshold and c > 0:
            tie_bits.append(i)
            tie_hash.append(fnv1a_index(i))

    # граница: hash asc (полный порядок, ничьих нет), берём первые need
    for i in range(1, len(tie_bits)):
        var h = tie_hash[i]
        var b = tie_bits[i]
        var j = i - 1
        while j >= 0 and tie_hash[j] > h:
            tie_hash[j + 1] = tie_hash[j]
            tie_bits[j + 1] = tie_bits[j]
            j -= 1
        tie_hash[j + 1] = h
        tie_bits[j + 1] = b
    var take = need
    if take > len(tie_bits):
        take = len(tie_bits)
    for k in range(take):
        var bit = tie_bits[k]
        outp[unsafe_offset=bit >> 6] |= UInt64(1) << UInt64(bit & 63)


def structure_sdr_from_sdrs(tokens_obj: PythonObject, n_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    var n = Int(py=n_obj)
    if n < 0:
        return PythonObject(-1)
    var counts = List[UInt32](capacity=SDR_DIM)
    for _ in range(SDR_DIM):
        counts.append(0)
    var tokens_addr = Int(py=tokens_obj)
    for pos in range(n):
        accumulate(counts, tokens_addr + pos * SDR_WORDS * 8, (pos * STRUCTURE_STRIDE) & MASK)
    var hist = List[Int]()
    select_top(counts, STRUCTURE_TARGET, Int(py=out_obj), hist)
    return PythonObject(0)


def encode_bytes_sdr(bytes_obj: PythonObject, n_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    var n = Int(py=n_obj)
    if n < 0:
        return PythonObject(-1)
    var bp = Pointer[mut=True, UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=bytes_obj))
    var counts = List[UInt32](capacity=SDR_DIM)
    for _ in range(SDR_DIM):
        counts.append(0)
    for pos in range(n):
        var sdr = sparsify(deterministic_hv(fnv1a_byte(bp[unsafe_offset=pos])))
        var shift = (pos * STRUCTURE_STRIDE) & MASK
        for wi in range(SDR_WORDS):
            var w = sdr[wi]
            var base = wi * 64
            while w != 0:
                var bit = base + Int(count_trailing_zeros(w))
                w &= w - 1
                counts[(bit + shift) & MASK] += 1
    var hist = List[Int]()
    select_top(counts, ENCODE_TARGET, Int(py=out_obj), hist)
    return PythonObject(0)


def encode_bytes_sdr_batch(bytes_obj: PythonObject, n_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    # Все префиксы окна за один переход Python->Mojo: счётчики копятся
    # инкрементально (O(n) вместо O(n^2)), слот t - SDR префикса длиной t+1.
    var n = Int(py=n_obj)
    if n < 0:
        return PythonObject(-1)
    var bp = Pointer[mut=True, UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=bytes_obj))
    var out_addr = Int(py=out_obj)
    var counts = List[UInt32](capacity=SDR_DIM)
    for _ in range(SDR_DIM):
        counts.append(0)
    var hist = List[Int]()
    for pos in range(n):
        var sdr = sparsify(deterministic_hv(fnv1a_byte(bp[unsafe_offset=pos])))
        var shift = (pos * STRUCTURE_STRIDE) & MASK
        for wi in range(SDR_WORDS):
            var w = sdr[wi]
            var base = wi * 64
            while w != 0:
                var bit = base + Int(count_trailing_zeros(w))
                w &= w - 1
                counts[(bit + shift) & MASK] += 1
        select_top(counts, ENCODE_TARGET, out_addr + pos * SDR_WORDS * 8, hist)
    return PythonObject(0)


@export
def PyInit_sdr_structure() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("sdr_structure")
        m.def_function[structure_sdr_from_sdrs]("structure_sdr_from_sdrs", docstring="tokens[n] -> SDR at out_addr.")
        m.def_function[encode_bytes_sdr]("encode_bytes_sdr", docstring="bytes[n] -> SDR at out_addr.")
        m.def_function[encode_bytes_sdr_batch]("encode_bytes_sdr_batch", docstring="bytes[n] -> n prefix SDRs at out_addr.")
        return m.finalize()
    except e:
        abort(String("error creating sdr_structure:", e))
