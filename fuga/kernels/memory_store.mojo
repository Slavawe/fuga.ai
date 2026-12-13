# memory_store: Стадия 3 - AttractorIndex::search, MemoryStore::search (CPU-ветка),
# отбор окна контекста MemoryStore::retrieve_context.
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - гипервектор: 128 слов UInt64 (dim = 8192); банка - непрерывный N*128
#   - параметры - Int64-буфер ctrl (def_function: не больше 8 аргументов)
#   - возврат: 0 = OK, < 0 = ошибка
# Математика Rust:
#   Hypervector::similarity (src/core/hypervector.rs:131):
#     1 - popcount(xor)/dim
#   Hypervector::partial_similarity (:144): 1 - popcount(xor первых 8 слов)/(8*64)
#   MemoryStore::search_with_prompts (src/ai/memory_store.rs:253), CPU-ветка:
#     modulated = query XOR prompt_0 XOR ...; partial по 8 словам;
#     score = similarity, если partial >= 0.53, иначе partial * 0.3;
#     порядок: score desc, ничья - порядок индексов (стабильная сортировка).
#   AttractorIndex::search (:94): top_a аттракторов (similarity desc, ничья -
#     индекс asc), затем записи их кластеров (CSR) без повторов; порядок
#     score desc, ничья - порядок вставки (ранг аттрактора, порядок кластера).
#     Fallback с fastrand::shuffle недетерминирован и НЕ переносится: паритетные
#     кейсы подобраны так, чтобы кандидатов хватало на top_k.
#   retrieve_context (:358): для top-3 - запись, затем соседи idx±delta,
#     delta = 1..window, без повторов по тексту; порядок вывода.
from std.bit import pop_count
from std.memory import stack_allocation
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime SDR_WORDS = 128
comptime W = 8
comptime PARTIAL_WORDS = 8
comptime PARTIAL_THRESHOLD = Float64(0.53)
comptime LOW_SCALE = Float64(0.3)
comptime MAX_TOP = 128
comptime MAX_ATTR = 64
comptime MAX_ENTRIES = 4096


def similarity(a_obj: PythonObject, b_obj: PythonObject, words_obj: PythonObject) raises -> PythonObject:
    var words = Int(py=words_obj)
    if words < 0 or words > SDR_WORDS:
        return PythonObject(Float64(0.0))
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var mism = 0
    for i in range(words):
        mism += Int(pop_count(ap[unsafe_offset=i] ^ bp[unsafe_offset=i]))
    return PythonObject(Float64(1.0) - Float64(mism) / Float64(words * 64))


def better(score_a: Float64, pos_a: Int, score_b: Float64, pos_b: Int) -> Bool:
    # стабильная сортировка Rust: при равенстве score сохраняется порядок вставки
    return score_a > score_b or (score_a == score_b and pos_a < pos_b)


def insert_top(mut scores: InlineArray[Float64, MAX_TOP], mut indices: InlineArray[Int64, MAX_TOP], k: Int, top_k: Int, score: Float64, idx: Int, pos: Int) -> Int:
    # возвращает новое k; scores/indices обновляются по указателю
    var sp = scores.unsafe_ptr()
    var ip = indices.unsafe_ptr()
    var at = k
    if k == top_k:
        if not better(score, pos, sp[k - 1], Int(ip[k - 1])):
            return k
        at = top_k - 1
    while at > 0 and better(score, pos, sp[at - 1], Int(ip[at - 1])):
        if at < top_k:
            sp[at] = sp[at - 1]
            ip[at] = ip[at - 1]
        at -= 1
    sp[at] = score
    ip[at] = Int64(idx)
    if k < top_k:
        return k + 1
    return k


def store_top(scores: InlineArray[Float64, MAX_TOP], indices: InlineArray[Int64, MAX_TOP], k: Int, top_k: Int, out_obj: PythonObject) raises:
    # фиксированная раскладка: Int64 idx[top_k] | Float64 score[top_k] | Int64 count
    var op = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var sp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj) + top_k * 8)
    var cp = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj) + top_k * 16)
    for i in range(k):
        op[unsafe_offset=i] = indices[i]
        sp[unsafe_offset=i] = scores[i]
    cp[unsafe_offset=0] = Int64(k)


def full_similarity(qp: Pointer[mut=True, UInt64, MutUntrackedOrigin], bank: Pointer[mut=True, UInt64, MutUntrackedOrigin], slot: Int, words: Int) -> Float64:
    var mism = 0
    for i in range(words):
        mism += Int(pop_count(qp[unsafe_offset=i] ^ bank[unsafe_offset=slot * SDR_WORDS + i]))
    return Float64(1.0) - Float64(mism) / Float64(words * 64)


def attractor_search(attractors_obj: PythonObject, entries_obj: PythonObject, query_obj: PythonObject, offsets_obj: PythonObject, indices_obj: PythonObject, ctrl_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    # ctrl: [words, n_attr, n_entries, top_a, top_k]
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var words = Int(ctrl[unsafe_offset=0])
    var n_attr = Int(ctrl[unsafe_offset=1])
    var n_entries = Int(ctrl[unsafe_offset=2])
    var top_a = Int(ctrl[unsafe_offset=3])
    var top_k = Int(ctrl[unsafe_offset=4])
    if words < 1 or words > SDR_WORDS or n_attr < 0 or n_attr > MAX_ATTR or n_entries < 0 or n_entries > MAX_ENTRIES or top_a < 0 or top_a > MAX_ATTR or top_k < 0 or top_k > MAX_TOP:
        return PythonObject(-1)
    var qp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=query_obj))
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=attractors_obj))
    var ip = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=indices_obj))
    var offp = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=offsets_obj))
    var ep = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=entries_obj))
    var a_scores = InlineArray[Float64, MAX_TOP](fill=0.0)
    var a_idx = InlineArray[Int64, MAX_TOP](fill=0)
    var ka = 0
    for ai in range(n_attr):
        var sim = full_similarity(qp, ap, ai, words)
        ka = insert_top(a_scores, a_idx, ka, top_a, sim, ai, ai)
    var seen = stack_allocation[MAX_ENTRIES, UInt8]()
    for i in range(n_entries):
        seen[i] = 0
    var scores = InlineArray[Float64, MAX_TOP](fill=0.0)
    var idxs = InlineArray[Int64, MAX_TOP](fill=0)
    var ke = 0
    var pos = 0
    for r in range(ka):
        var ai = Int(a_idx[r])
        for e in range(Int(offp[unsafe_offset=ai]), Int(offp[unsafe_offset=ai + 1])):
            var ei = Int(ip[unsafe_offset=e])
            if seen[ei] != 0:
                continue
            seen[ei] = 1
            var sim = full_similarity(qp, ep, ei, words)
            ke = insert_top(scores, idxs, ke, top_k, sim, ei, pos)
            pos += 1
    store_top(scores, idxs, ke, top_k, out_obj)
    return PythonObject(0)


def memory_search(entries_obj: PythonObject, query_obj: PythonObject, prompts_obj: PythonObject, ctrl_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    # ctrl: [words, n_entries, n_prompts, top_k]
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var words = Int(ctrl[unsafe_offset=0])
    var n_entries = Int(ctrl[unsafe_offset=1])
    var n_prompts = Int(ctrl[unsafe_offset=2])
    var top_k = Int(ctrl[unsafe_offset=3])
    if words < PARTIAL_WORDS or words > SDR_WORDS or n_entries < 0 or n_prompts < 0 or top_k < 0 or top_k > MAX_TOP:
        return PythonObject(-1)
    var ep = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=entries_obj))
    var qp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=query_obj))
    var pp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=prompts_obj))
    var mod = stack_allocation[SDR_WORDS, UInt64]()
    for i in range(words):
        mod[i] = qp[unsafe_offset=i]
    for k in range(n_prompts):
        for i in range(words):
            mod[i] = mod[i] ^ pp[unsafe_offset=k * SDR_WORDS + i]
    var mp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(mod))
    var scores = InlineArray[Float64, MAX_TOP](fill=0.0)
    var idxs = InlineArray[Int64, MAX_TOP](fill=0)
    var ke = 0
    for ei in range(n_entries):
        var mism_p = 0
        for i in range(PARTIAL_WORDS):
            mism_p += Int(pop_count(mp[unsafe_offset=i] ^ ep[unsafe_offset=ei * SDR_WORDS + i]))
        var partial = Float64(1.0) - Float64(mism_p) / Float64(PARTIAL_WORDS * 64)
        var score: Float64 = 0.0
        if partial >= PARTIAL_THRESHOLD:
            score = full_similarity(mp, ep, ei, words)
        else:
            score = partial * LOW_SCALE
        ke = insert_top(scores, idxs, ke, top_k, score, ei, ei)
    store_top(scores, idxs, ke, top_k, out_obj)
    return PythonObject(0)


def context_window(entries_obj: PythonObject, query_obj: PythonObject, ctrl_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    # ctrl: [words, n, top_k, window]
    # out: индексы в порядке вывода; заголовок записи помечен -2-idx,
    # соседи - положительные индексы, конец - -1. Дедупликация по тексту - в Python.
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var words = Int(ctrl[unsafe_offset=0])
    var n = Int(ctrl[unsafe_offset=1])
    var top_k = Int(ctrl[unsafe_offset=2])
    var window = Int(ctrl[unsafe_offset=3])
    if words < PARTIAL_WORDS or words > SDR_WORDS or n < 0 or top_k < 0 or top_k > MAX_TOP or window < 0:
        return PythonObject(-1)
    var ep = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=entries_obj))
    var qp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=query_obj))
    var scores = InlineArray[Float64, MAX_TOP](fill=0.0)
    var idxs = InlineArray[Int64, MAX_TOP](fill=0)
    var ke = 0
    for ei in range(n):
        var mism_p = 0
        for i in range(PARTIAL_WORDS):
            mism_p += Int(pop_count(qp[unsafe_offset=i] ^ ep[unsafe_offset=ei * SDR_WORDS + i]))
        var partial = Float64(1.0) - Float64(mism_p) / Float64(PARTIAL_WORDS * 64)
        var score: Float64 = 0.0
        if partial >= PARTIAL_THRESHOLD:
            score = full_similarity(qp, ep, ei, words)
        else:
            score = partial * LOW_SCALE
        ke = insert_top(scores, idxs, ke, top_k, score, ei, ei)
    var op = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var pos = 0
    for r in range(ke):
        var idx = Int(idxs[r])
        op[unsafe_offset=pos] = Int64(-2 - idx)
        pos += 1
        for delta in range(1, window + 1):
            if idx >= delta:
                op[unsafe_offset=pos] = Int64(idx - delta)
                pos += 1
            if idx + delta < n:
                op[unsafe_offset=pos] = Int64(idx + delta)
                pos += 1
    op[unsafe_offset=pos] = Int64(-1)
    return PythonObject(pos + 1)  # len включает терминатор -1


@export
def PyInit_memory_store() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("memory_store")
        m.def_function[similarity]("similarity", docstring="1 - popcount(xor)/dim.")
        m.def_function[attractor_search]("attractor_search", docstring="top-k по кластерам top-a аттракторов.")
        m.def_function[memory_search]("memory_search", docstring="CPU-ветка MemoryStore::search.")
        m.def_function[context_window]("context_window", docstring="индексы окна контекста в порядке вывода.")
        return m.finalize()
    except e:
        abort(String("error creating memory_store:", e))
