# byte_basis_core: чистый алгоритм byte_basis (без Python-биндинга).
# Повторяет Rust-эталон бит в бит:
#   fnv1a(&[b]) -> StdRng::seed_from_u64 (PCG32 -> 32-байтный ключ)
#   -> ChaCha12, 128 x next_u64 -> SdrVector::from_hypervector
# Контракт: docs/ABI_CONTRACT.md. Бит k (0..8191) живет в слове k >> 6
# по смещению k & 63: UInt64(1) << (k & 63).
from std.bit import count_trailing_zeros

comptime SDR_DIM = 8192
comptime SDR_WORDS = 128
comptime SDR_DENSITY_NUM = 2  # 0.02
comptime SDR_DENSITY_DEN = 100


def rotl32(x: UInt32, n: UInt32) -> UInt32:
    return (x << n) | (x >> ((32 - n) & 31))


def quarter_round(mut x: List[UInt32], a: Int, b: Int, c: Int, d: Int):
    x[a] += x[b]
    x[d] ^= x[a]
    x[d] = rotl32(x[d], 16)
    x[c] += x[d]
    x[b] ^= x[c]
    x[b] = rotl32(x[b], 12)
    x[a] += x[b]
    x[d] ^= x[a]
    x[d] = rotl32(x[d], 8)
    x[c] += x[d]
    x[b] ^= x[c]
    x[b] = rotl32(x[b], 7)


def chacha12_block(key: List[UInt32], counter: UInt64, mut out: List[UInt32]):
    var s = List[UInt32](capacity=16)
    s.append(0x61707865)
    s.append(0x3320646E)
    s.append(0x79622D32)
    s.append(0x6B206574)
    for i in range(8):
        s.append(key[i])
    s.append(UInt32(counter & 0xFFFFFFFF))
    s.append(UInt32(counter >> 32))
    s.append(0)
    s.append(0)
    var x = s.copy()
    for _ in range(6):  # 12 раундов = 6 двойных
        quarter_round(x, 0, 4, 8, 12)
        quarter_round(x, 1, 5, 9, 13)
        quarter_round(x, 2, 6, 10, 14)
        quarter_round(x, 3, 7, 11, 15)
        quarter_round(x, 0, 5, 10, 15)
        quarter_round(x, 1, 6, 11, 12)
        quarter_round(x, 2, 7, 8, 13)
        quarter_round(x, 3, 4, 9, 14)
    for i in range(16):
        out.append(x[i] + s[i])


def fnv1a_byte(b: UInt8) -> UInt64:
    var h: UInt64 = 0xCBF29CE484222325
    h ^= UInt64(b)
    h *= 0x100000001B3
    return h


def deterministic_hv(seed: UInt64) -> List[UInt64]:
    # rand_core seed_from_u64: PCG32 заполняет 32-байтный ключ
    var state = seed
    var key = List[UInt32](capacity=8)
    for _ in range(8):
        state = state * 6364136223846793005 + 11634580027462260723
        var xorshifted = UInt32((((state >> 18) ^ state) >> 27) & 0xFFFFFFFF)
        var rot = UInt32(state >> 59)
        key.append((xorshifted >> rot) | (xorshifted << ((32 - rot) & 31)))
    # 16 блоков ChaCha12 (4 блока за refill, counter = номер блока)
    var words32 = List[UInt32](capacity=256)
    for block in range(16):
        chacha12_block(key, UInt64(block), words32)
    var words = List[UInt64](capacity=128)
    for i in range(128):
        words.append(UInt64(words32[2 * i]) | (UInt64(words32[2 * i + 1]) << 32))
    return words^


comptime NBUCKETS = 1024
comptime BUCKET_SHIFT = 54  # 64 - 10 бит


def score_of(hv_seed: UInt64, bit: Int) -> UInt64:
    var x = hv_seed + UInt64(bit)
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    return x ^ (x >> 31)


def sparsify(hv: List[UInt64]) -> List[UInt64]:
    # отбор top-target по score без полной сортировки 4096 кандидатов:
    # гистограмма по старшим 10 битам, затем второй проход по границе.
    var target = (SDR_DIM * SDR_DENSITY_NUM + SDR_DENSITY_DEN - 1) // SDR_DENSITY_DEN
    var hv_seed: UInt64 = 0
    for w in hv:
        hv_seed = hv_seed * 31 + w

    var counts = List[UInt32](capacity=NBUCKETS)
    for _ in range(NBUCKETS):
        counts.append(0)
    for wi in range(SDR_WORDS):
        var w = hv[wi]
        var base = wi * 64
        while w != 0:
            var bit = base + Int(count_trailing_zeros(w))
            w &= w - 1
            counts[Int(score_of(hv_seed, bit) >> BUCKET_SHIFT)] += 1

    # Rust: select_nth_unstable_by(target) + truncate(target) -> берутся
    # target НАИМЕНЬШИХ score (комментарий там говорит "top", код берёт низ).
    var cum = 0
    var threshold = 0
    while cum + Int(counts[threshold]) < target:
        cum += Int(counts[threshold])
        threshold += 1
    var need = target - cum

    var tie_scores = List[UInt64](capacity=64)
    var tie_bits = List[UInt32](capacity=64)
    var sdr = List[UInt64](capacity=128)
    for _ in range(128):
        sdr.append(0)
    for wi in range(SDR_WORDS):
        var w = hv[wi]
        var base = wi * 64
        while w != 0:
            var bit = base + Int(count_trailing_zeros(w))
            w &= w - 1
            var sc = score_of(hv_seed, bit)
            var bucket = Int(sc >> BUCKET_SHIFT)
            if bucket < threshold:
                sdr[bit >> 6] |= UInt64(1) << UInt64(bit & 63)
            elif bucket == threshold:
                tie_scores.append(sc)
                tie_bits.append(UInt32(bit))

    # на границе обычно 0-8 кандидатов: сортировка вставками по возрастанию score
    for i in range(1, len(tie_scores)):
        var sc = tie_scores[i]
        var bt = tie_bits[i]
        var j = i - 1
        while j >= 0 and tie_scores[j] > sc:
            tie_scores[j + 1] = tie_scores[j]
            tie_bits[j + 1] = tie_bits[j]
            j -= 1
        tie_scores[j + 1] = sc
        tie_bits[j + 1] = bt
    for k in range(need):
        var bit = Int(tie_bits[k])
        sdr[bit >> 6] |= UInt64(1) << UInt64(bit & 63)
    return sdr^


# ---------------------------------------------------------------------------
# Python-биндинг: владелец буферов — Python, Mojo только читает/пишет по адресу.
#   byte_basis(b: int, out_addr: int)          -> out: 128 x UInt64
#   popcount_bitset(addr: int, words: int)     -> int
