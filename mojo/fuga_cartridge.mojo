# fuga_cartridge: съёмная память Memory Cartridge (.fcart v1) на Mojo.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - hypervector: ровно 128 слов UInt64 (8192 бита); размеры в элементах явно
#   - возврат: 0 = OK, < 0 = нулевой указатель / неверная длина
#   - горячий путь поиска не выделяет память: out_buf/out_ids/out_scores
#     предвыделяет вызывающий
#
# Формат .fcart v1 (заголовок 64 байта, little-endian) разбирает Python;
# ядро получает уже готовые адреса секций:
#   0  magic[8] = "FCART001"
#   8  num_slots: u32, 12 hv_words: u32 (=128)
#   16 hv_table_offset u64, 24 slot_meta_offset u64,
#   32 byte_pool_offset u64, 40 byte_pool_size u64,
#   48 slot_meta_size u64, 56 reserved u64
# slot_meta: по 16 байт на слот - pool_offset u32, byte_len u32, doc_id u64.
#
# Кодирование (детерминированное, повторяется в Python-эталоне
# scripts/build_cartridge.py:encode_reference):
#   - паттерн n-граммы: 32 позиции из splitmix64(seed(content)); seed -
#     свёртка байтов n-граммы (одна и та же n-грамма -> один паттерн);
#   - привязка к позиции i: весь паттерн циклически сдвинут на
#     position_shift(i) % 8192 (одна ротация, а не по-байтовая: иначе счётчики
#     определяются структурой коллизий, а не содержимым);
#   - взвешивание (whitening): вес байта обратно пропорционален его частоте
#     в окне - w[b] = 256*N / (N + 64*freq[b]) (Q8, редкий ~256, самый частый ~4);
#     вклад n-граммы = ng * sum(w[байт n-граммы]) - частые шаблоны (пробелы,
#     отступы, общий синтаксис) подавляются, редкие признаки выживают;
#   - bundling: взвешенные счётчики попаданий по битам, затем порог,
#     оставляющий ровно TARGET_BITS (2%) старших битов (тай на пороге - по
#     возрастанию индекса бита).
# ABI не передаёт корпусные частоты в запрос (fcart_encode получает только
# data/len/out), поэтому IDF оценивается по самому окну: для якоря длиной в
# контекст это приближение корпусного IDF по слотам картриджа.
from std.bit import pop_count
from std.collections import InlineArray
from std.memory import stack_allocation

comptime SDR_WORDS = 128
comptime SDR_DIM = SDR_WORDS * 64  # 8192
comptime NGRAM_MAX = 6
comptime BASIS_BITS = 32
comptime TARGET_BITS = 164  # 2% от 8192
comptime IDF_SCALE = 64    # подавление: w[b] = 256*N / (N + IDF_SCALE*freq[b])
comptime MAX_BYTE_WEIGHT = 256
comptime MAX_NGRAM_WEIGHT = NGRAM_MAX * MAX_BYTE_WEIGHT * NGRAM_MAX  # 4096
comptime MAX_TOPK = 32
comptime SIMD_W = 4
comptime VERSION = 1

comptime OK = 0
comptime ERR_ARGS = -1


def splitmix_next(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


# position_shift: привязка n-граммы в позиции i к месту в 8192-битном SDR.
def position_shift(i: Int) -> Int:
    var state = UInt64(i) * 0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03
    return Int(splitmix_next(state) % UInt64(SDR_DIM))


# ngram_seed: паттерн n-граммы зависит только от её содержимого.
def ngram_seed(i: Int, ng: Int, data: Pointer[mut=True, UInt8, MutUntrackedOrigin],
               n: Int) -> UInt64:
    var s = UInt64(0x9E3779B97F4A7C15) ^ (UInt64(ng) * 0xD6E8FEB86659FD93)
    for j in range(ng):
        s = (s ^ UInt64(data[unsafe_offset=(i + j) % n])) * 0xBF58476D1CE4E5B9
        s ^= s >> 31
    return s


def add_ngram_bits(counts_addr: Int, seed: UInt64, shift: Int, weight: UInt64):
    var counts = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=counts_addr)
    var state = seed
    for _ in range(BASIS_BITS):
        var r = splitmix_next(state)
        var idx = (Int(r % UInt64(SDR_DIM)) + shift) % SDR_DIM
        counts[unsafe_offset=idx] += weight


# encode_bytes_to_hv: взвешенные n-граммы 1..4 -> 128 x UInt64.
# data_addr/data_len - сырые UTF-8 байты; out_addr - 128 слов.
@export
def fcart_encode(data_addr: Int, data_len: Int, out_addr: Int) abi("C") -> Int:
    if out_addr == 0 or data_len < 0:
        return ERR_ARGS
    if data_addr == 0 and data_len > 0:
        return ERR_ARGS
    var out = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=out_addr)
    for i in range(SDR_WORDS):
        out[unsafe_offset=i] = 0
    if data_len == 0:
        return OK

    var data = Pointer[mut=True, UInt8, MutUntrackedOrigin](unsafe_from_address=data_addr)
    var n = data_len

    # 1) частоты байтов в окне и их веса (Q8): редкий байт ~256, самый частый ~4
    var freq = InlineArray[UInt32, 256](fill=0)
    for i in range(n):
        freq[Int(data[unsafe_offset=i])] += 1
    var weights = InlineArray[UInt32, 256](fill=0)
    for b in range(256):
        weights[b] = UInt32((MAX_BYTE_WEIGHT * n) // (n + IDF_SCALE * Int(freq[b])))

    # 2) взвешенный bundling n-грамм 1..4
    var counts = stack_allocation[SDR_DIM, UInt64]()
    for i in range(SDR_DIM):
        counts[i] = 0
    for i in range(n):
        var shift = position_shift(i)
        for ng in range(1, NGRAM_MAX + 1):
            var wsum = 0
            for j in range(ng):
                wsum += Int(weights[Int(data[unsafe_offset=(i + j) % n])])
            add_ngram_bits(Int(counts), ngram_seed(i, ng, data, n), shift,
                           UInt64(wsum * ng))

    # 3) порог: минимальный c, при котором битов со счётчиком > c не больше TARGET_BITS
    var lo = 0
    var hi = n * ((1 + NGRAM_MAX) * NGRAM_MAX // 2) * MAX_NGRAM_WEIGHT + 1
    while lo < hi:
        var mid = (lo + hi) // 2
        var above = 0
        for i in range(SDR_DIM):
            if Int(counts[i]) > mid:
                above += 1
        if above <= TARGET_BITS:
            hi = mid
        else:
            lo = mid + 1
    var threshold = lo
    var remaining = TARGET_BITS
    for i in range(SDR_DIM):
        if Int(counts[i]) > threshold:
            out[unsafe_offset=i >> 6] |= UInt64(1) << UInt64(i & 63)
            remaining -= 1
    var i = 0
    while remaining > 0 and i < SDR_DIM:
        if Int(counts[i]) == threshold:
            out[unsafe_offset=i >> 6] |= UInt64(1) << UInt64(i & 63)
            remaining -= 1
        i += 1
    return OK


# hamming: popcount(a ^ b) по 128 словам (SIMD 4 x UInt64).
@export
def fcart_hamming(a_addr: Int, b_addr: Int) abi("C") -> Int:
    if a_addr == 0 or b_addr == 0:
        return ERR_ARGS
    var a = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=a_addr)
    var b = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=b_addr)
    var acc = SIMD[DType.uint64, SIMD_W](0)
    for i in range(0, SDR_WORDS, SIMD_W):
        acc += pop_count(a.unsafe_load[SIMD_W](i) ^ b.unsafe_load[SIMD_W](i))
    return Int(acc.reduce_add())


# retrieve_topk: Hamming по hv_table, порог min_sim (similarity = 8192 - dist),
# top-k без аллокаций; байты слотов пакуются в out_buf через '\n'.
# Возврат: число упакованных результатов (>= 0) или ERR_ARGS.
@export
def fcart_search(
    hv_table_addr: Int,
    num_slots: Int,
    slot_meta_addr: Int,
    byte_pool_addr: Int,
    query_addr: Int,
    min_sim: Int,
    top_k: Int,
    out_buf_addr: Int,
    max_out_bytes: Int,
    out_ids_addr: Int,
    out_scores_addr: Int,
    out_len_addr: Int,
) abi("C") -> Int:
    if hv_table_addr == 0 or query_addr == 0 or slot_meta_addr == 0 or byte_pool_addr == 0:
        return ERR_ARGS
    if out_buf_addr == 0 or out_ids_addr == 0 or out_scores_addr == 0 or out_len_addr == 0:
        return ERR_ARGS
    if num_slots < 0 or max_out_bytes < 0 or top_k < 1 or top_k > MAX_TOPK:
        return ERR_ARGS

    var table = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=hv_table_addr)
    var query = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=query_addr)
    var meta = Pointer[mut=True, UInt32, MutUntrackedOrigin](unsafe_from_address=slot_meta_addr)
    var pool = Pointer[mut=True, UInt8, MutUntrackedOrigin](unsafe_from_address=byte_pool_addr)
    var obuf = Pointer[mut=True, UInt8, MutUntrackedOrigin](unsafe_from_address=out_buf_addr)
    var oids = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=out_ids_addr)
    var oscores = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=out_scores_addr)
    var olen = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=out_len_addr)

    var best_scores = InlineArray[UInt64, MAX_TOPK](fill=0)
    var best_ids = InlineArray[Int, MAX_TOPK](fill=0)
    var found = 0

    for slot in range(num_slots):
        var base = slot * SDR_WORDS
        var acc = SIMD[DType.uint64, SIMD_W](0)
        for i in range(0, SDR_WORDS, SIMD_W):
            acc += pop_count(table.unsafe_load[SIMD_W](base + i) ^ query.unsafe_load[SIMD_W](i))
        var sim = SDR_DIM - Int(acc.reduce_add())
        if sim < min_sim:
            continue
        var pos = 0
        if found < top_k:
            pos = found
            found += 1
        else:
            if sim <= Int(best_scores[top_k - 1]):
                continue
            pos = top_k - 1
        # вставка по убыванию similarity; равные - раньше меньший slot
        while pos > 0 and Int(best_scores[pos - 1]) < sim:
            best_scores[pos] = best_scores[pos - 1]
            best_ids[pos] = best_ids[pos - 1]
            pos -= 1
        best_scores[pos] = UInt64(sim)
        best_ids[pos] = slot

    var written = 0
    var packed = 0
    for r in range(found):
        var slot = best_ids[r]
        var off = Int(meta[unsafe_offset=slot * 4])
        var blen = Int(meta[unsafe_offset=slot * 4 + 1])
        if written + blen + 1 > max_out_bytes:
            break
        for k in range(blen):
            obuf[unsafe_offset=written] = pool[unsafe_offset=off + k]
            written += 1
        obuf[unsafe_offset=written] = UInt8(10)  # '\n'
        written += 1
        oids[unsafe_offset=r] = UInt64(slot)
        oscores[unsafe_offset=r] = best_scores[r]
        packed += 1
    olen[unsafe_offset=0] = UInt64(written)
    return packed


@export
def fcart_version() abi("C") -> Int:
    return VERSION
