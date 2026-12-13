# hierarchical_jepa: Стадия 4 - JepaLevel::predict_continuous_bundled и
# train_step_bundled (mode 2).
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - гипервектор: wc = (dim + 63) // 64 слов UInt64; банка контекста - n*wc
#   - веса уровней - Float64; ctrl: [dim, context_len, n_ctx, mode, top_k,
#     num_expert_group, topk_group, delta_ones]
#   - возврат: 0 = OK, < 0 = ошибка
# Математика Rust (src/ai/hierarchical_jepa.rs:224, mode >= 1):
#   permute(offset): бит i -> (i + offset) % dim
#   bcount = min(n_ctx, context_len) * PERM_EXPANSION
#   если top_k > 0 и top_k < bcount: keep = grouped_topk_mask по |bundling_weights|,
#     отброшенные проекции не дают вклада; иначе все
#   raw[bit] += bundling_weights[idx] по всем активным битам permuted
# Порядок накопления: проекции idx по возрастанию, внутри - биты по возрастанию.
from std.bit import count_trailing_zeros, pop_count
from std.math import sqrt
from std.memory import stack_allocation
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

comptime FW = 4  # AVX2: ширина Float64 равна 4
comptime PERM_EXPANSION = 4
comptime MAX_CTX = 8
comptime MAX_GROUPS = 32


def grouped_keep(scores: Pointer[mut=True, Float64, MutUntrackedOrigin], bcount: Int, top_k: Int, num_groups: Int, topk_group: Int, keep: Pointer[mut=True, UInt8, MutUntrackedOrigin]):
    # Rust grouped_topk_mask (:171): ng = num_expert_group, если 1 < tg < ng <= bcount
    var ng = 1
    if num_groups > 1 and topk_group > 0 and topk_group < num_groups and num_groups <= bcount:
        ng = num_groups
    if ng == 1:
        var kmax = top_k
        if kmax > bcount:
            kmax = bcount
        # top-k по score desc, ничья - индекс asc (стабильная сортировка Rust)
        var chosen = stack_allocation[256, UInt8]()
        for i in range(bcount):
            chosen[i] = 0
        for _ in range(kmax):
            var best = -1
            for i in range(bcount):
                if chosen[i] == 0 and (best < 0 or scores[i] > scores[best]):
                    best = i
            if best < 0:
                break
            chosen[best] = 1
        for i in range(bcount):
            keep[i] = chosen[i]
        return
    # групповой маршрут: score группы = сумма двух максимумов
    var gsize = bcount // ng
    var gscore = stack_allocation[MAX_GROUPS, Float64]()
    for g in range(ng):
        var base = g * gsize
        var end = base + gsize
        if g == ng - 1:
            end = bcount
        var m0: Float64 = 0.0
        var m1: Float64 = 0.0
        for i in range(base, end):
            var v = scores[i]
            if v > m0:
                m1 = m0
                m0 = v
            elif v > m1:
                m1 = v
        gscore[g] = m0 + m1
    var gkeep = stack_allocation[MAX_GROUPS, UInt8]()
    for g in range(ng):
        gkeep[g] = 0
    var take = topk_group
    if take > ng:
        take = ng
    for _ in range(take):
        var best = -1
        for g in range(ng):
            if gkeep[g] == 0 and (best < 0 or gscore[g] > gscore[best]):
                best = g
        gkeep[best] = 1
    # top_k внутри выживших групп
    var cand = stack_allocation[256, Int64]()
    var ncand = 0
    for g in range(ng):
        if gkeep[g] == 0:
            continue
        var base = g * gsize
        var end = base + gsize
        if g == ng - 1:
            end = bcount
        for i in range(base, end):
            cand[ncand] = Int64(i)
            ncand += 1
    var keepc = stack_allocation[256, UInt8]()
    for i in range(ncand):
        keepc[i] = 0
    var kmax = top_k
    if kmax > ncand:
        kmax = ncand
    for _ in range(kmax):
        var best = -1
        for i in range(ncand):
            if keepc[i] == 0 and (best < 0 or scores[Int(cand[i])] > scores[Int(cand[best])]):
                best = i
        keepc[best] = 1
    for i in range(bcount):
        keep[i] = 0
    for i in range(ncand):
        if keepc[i] != 0:
            keep[Int(cand[i])] = 1


def predict_continuous_bundled(ctx_obj: PythonObject, weights_obj: PythonObject, perm_obj: PythonObject, bw_obj: PythonObject, ctrl_obj: PythonObject, out_obj: PythonObject) raises -> PythonObject:
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var dim = Int(ctrl[unsafe_offset=0])
    var context_len = Int(ctrl[unsafe_offset=1])
    var n_ctx = Int(ctrl[unsafe_offset=2])
    var mode = Int(ctrl[unsafe_offset=3])
    var top_k = Int(ctrl[unsafe_offset=4])
    var num_groups = Int(ctrl[unsafe_offset=5])
    var topk_group = Int(ctrl[unsafe_offset=6])
    if dim < 1 or dim > 32768 or context_len < 0 or context_len > MAX_CTX or n_ctx < 0:
        return PythonObject(-1)
    if mode < 1:
        return PythonObject(-2)  # шаг 1 переносит только bundled-путь
    var wc = (dim + 63) // 64
    var cp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctx_obj))
    var pp = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=perm_obj))
    var bwp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=bw_obj))
    var outp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var n = n_ctx
    if n > context_len:
        n = context_len
    var bcount = n * PERM_EXPANSION
    for i in range(dim):
        outp[unsafe_offset=i] = 0.0
    if bcount == 0:
        return PythonObject(0)
    var keep = stack_allocation[256, UInt8]()
    for i in range(bcount):
        keep[i] = 1
    if top_k > 0 and top_k < bcount:
        var scores = stack_allocation[256, Float64]()
        for i in range(bcount):
            var w = bwp[unsafe_offset=i]
            if w < 0.0:
                w = -w
            scores[i] = w
        grouped_keep(scores, bcount, top_k, num_groups, topk_group, keep)
    # raw[bit] += w по активным битам permuted; проекции по возрастанию
    for i in range(n):
        for k in range(PERM_EXPANSION):
            var idx = i * PERM_EXPANSION + k
            if keep[idx] == 0:
                continue
            var offset = Int(pp[unsafe_offset=idx]) % dim
            var w = bwp[unsafe_offset=idx]
            for wi in range(wc):
                var word = cp[unsafe_offset=i * wc + wi]
                var base = wi * 64
                while word != 0:
                    var bit = base + Int(count_trailing_zeros(word))
                    word &= word - 1
                    if bit >= dim:
                        break
                    var dst = bit + offset
                    if dst >= dim:
                        dst -= dim
                    outp[unsafe_offset=dst] = outp[unsafe_offset=dst] + w
    return PythonObject(0)


def dot_bipolar(a_obj: PythonObject, b_obj: PythonObject, dim: Int) raises -> Float64:
    # Rust dot_bipolar (src/ai/hierarchical_jepa.rs:62): сумма ai*bi по ВСЕМ 64 битам
    # каждого слова (dim не учитывается: паддинговые биты дают +1 при 0 и 0),
    # бит = ±1; порядок - слова по возрастанию, внутри биты по возрастанию.
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var wc = (dim + 63) // 64
    var total: Float64 = 0.0
    for wi in range(wc):
        var wa = ap[unsafe_offset=wi]
        var wb = bp[unsafe_offset=wi]
        for bi in range(64):
            var ai: Float64 = 1.0
            if (wa >> UInt64(bi)) & 1 == 0:
                ai = -1.0
            var bi_v: Float64 = 1.0
            if (wb >> UInt64(bi)) & 1 == 0:
                bi_v = -1.0
            total += ai * bi_v
    return total


def count_ones(v_obj: PythonObject, dim: Int) raises -> Int:
    var vp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=v_obj))
    var wc = (dim + 63) // 64
    var total = 0
    for wi in range(wc):
        total += Int(pop_count(vp[unsafe_offset=wi]))
    return total


def bind_bits(a_obj: PythonObject, b_obj: PythonObject, out_obj: PythonObject, dim: Int) raises:
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=a_obj))
    var bp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=b_obj))
    var op = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_obj))
    var wc = (dim + 63) // 64
    for i in range(wc):
        op[unsafe_offset=i] = ap[unsafe_offset=i] ^ bp[unsafe_offset=i]


def raw_from_context(ctx_obj: PythonObject, perm_obj: PythonObject, bw_obj: PythonObject, keep: Pointer[mut=True, UInt8, MutUntrackedOrigin], n: Int, dim: Int, raw_obj: PythonObject) raises:
    var wc = (dim + 63) // 64
    var cp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctx_obj))
    var pp = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=perm_obj))
    var bwp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=bw_obj))
    var rawp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=raw_obj))
    for i in range(dim):
        rawp[unsafe_offset=i] = 0.0
    for i in range(n):
        for k in range(PERM_EXPANSION):
            var idx = i * PERM_EXPANSION + k
            if keep[idx] == 0:
                continue
            var offset = Int(pp[unsafe_offset=idx]) % dim
            var w = bwp[unsafe_offset=idx]
            for wi in range(wc):
                var word = cp[unsafe_offset=i * wc + wi]
                var base = wi * 64
                while word != 0:
                    var bit = base + Int(count_trailing_zeros(word))
                    word &= word - 1
                    if bit >= dim:
                        break
                    var dst = bit + offset
                    if dst >= dim:
                        dst -= dim
                    rawp[unsafe_offset=dst] = rawp[unsafe_offset=dst] + w


def train_step_bundled(ctx_obj: PythonObject, actual_obj: PythonObject, perm_obj: PythonObject, bw_obj: PythonObject, ctrl_obj: PythonObject, loss_obj: PythonObject) raises -> PythonObject:
    # ctrl in:  [dim, context_len, n_ctx, mode, top_k, num_expert_group, topk_group, delta_ones]
    # ctrl out: [.., delta_ones] обновлён; bw обновляется на месте.
    # mode != 2 (SGD-ветка) не перенесён: возврат -3.
    var ctrl = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctrl_obj))
    var dim = Int(ctrl[unsafe_offset=0])
    var context_len = Int(ctrl[unsafe_offset=1])
    var n_ctx = Int(ctrl[unsafe_offset=2])
    var mode = Int(ctrl[unsafe_offset=3])
    var top_k = Int(ctrl[unsafe_offset=4])
    var num_groups = Int(ctrl[unsafe_offset=5])
    var topk_group = Int(ctrl[unsafe_offset=6])
    var delta_ones = Int(ctrl[unsafe_offset=7])
    if dim < 1 or dim > 32768 or context_len < 0 or context_len > MAX_CTX or n_ctx < 0:
        return PythonObject(-1)
    if mode != 2:
        return PythonObject(-3)
    var n = n_ctx
    if n > context_len:
        n = context_len
    if n == 0:
        return PythonObject(-1)
    # baseline = последний элемент ОКНА (Rust: context[context.len()-1] при
    # context = win из ctx_len элементов), а не всего переданного вида
    var wc = (dim + 63) // 64
    var cp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctx_obj))
    var baseline_addr = Int(py=ctx_obj) + (n - 1) * wc * 8
    var actual_addr = Int(py=actual_obj)
    var delta = stack_allocation[512, UInt64]()
    bind_bits(PythonObject(baseline_addr), actual_obj, PythonObject(Int(delta)), dim)
    var ones = count_ones(PythonObject(Int(delta)), dim)
    if delta_ones == 0:
        delta_ones = ones
    else:
        delta_ones = (delta_ones * 99 + ones) // 100
    ctrl[unsafe_offset=7] = Int64(delta_ones)
    # resonance: bundling_weights[idx] = dot_bipolar(permuted, delta) / dim
    var pp = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=perm_obj))
    var bwp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=bw_obj))
    var perm = stack_allocation[512, UInt64]()
    for i in range(n):
        for k in range(PERM_EXPANSION):
            var idx = i * PERM_EXPANSION + k
            var offset = Int(pp[unsafe_offset=idx]) % dim
            for wi in range(wc):
                perm[wi] = 0
            for wi in range(wc):
                var word = cp[unsafe_offset=i * wc + wi]
                var base = wi * 64
                while word != 0:
                    var bit = base + Int(count_trailing_zeros(word))
                    word &= word - 1
                    if bit >= dim:
                        break
                    var dst = bit + offset
                    if dst >= dim:
                        dst -= dim
                    perm[dst >> 6] = perm[dst >> 6] | (UInt64(1) << UInt64(dst & 63))
            bwp[unsafe_offset=idx] = dot_bipolar(PythonObject(Int(perm)), PythonObject(Int(delta)), dim) / Float64(dim)
    var bcount = n * PERM_EXPANSION
    var keep = stack_allocation[256, UInt8]()
    for i in range(bcount):
        keep[i] = 1
    if top_k > 0 and top_k < bcount:
        var scores = stack_allocation[256, Float64]()
        for i in range(bcount):
            var wv = bwp[unsafe_offset=i]
            if wv < 0.0:
                wv = -wv
            scores[i] = wv
        grouped_keep(scores, bcount, top_k, num_groups, topk_group, keep)
        for i in range(bcount):
            if keep[i] == 0:
                bwp[unsafe_offset=i] = 0.0
    # raw и loss
    var raw = stack_allocation[32768, Float64]()
    raw_from_context(ctx_obj, perm_obj, bw_obj, keep, n, dim, PythonObject(Int(raw)))
    var raw_norm: Float64 = 0.0
    for i in range(dim):
        raw_norm += raw[i] * raw[i]
    raw_norm = sqrt(raw_norm)
    var lp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=loss_obj))
    if raw_norm < 1e-9:
        lp[unsafe_offset=0] = 1.0
        return PythonObject(0)
    var dot: Float64 = 0.0
    var ap = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=actual_addr)
    var wc2 = (dim + 63) // 64
    for wi in range(wc2):
        var aw = ap[unsafe_offset=wi]
        var limit = 64
        if wi == wc2 - 1 and dim % 64 != 0:
            limit = dim % 64
        for bi in range(limit):
            var target: Float64 = 1.0
            if (aw >> UInt64(bi)) & 1 == 0:
                target = -1.0
            dot += raw[wi * 64 + bi] * target
    var cos = dot / (raw_norm * sqrt(Float64(dim)))
    if cos > 1.0:
        cos = 1.0
    if cos < -1.0:
        cos = -1.0
    lp[unsafe_offset=0] = 1.0 - cos
    return PythonObject(0)


@export
def PyInit_hierarchical_jepa() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("hierarchical_jepa")
        m.def_function[predict_continuous_bundled]("predict_continuous_bundled", docstring="mode>=1: raw[dim] из разреженных весов уровня.")
        m.def_function[train_step_bundled]("train_step_bundled", docstring="mode 2: resonance + top-k + loss.")
        m.def_function[hj_predict]("hj_predict", docstring="HierarchicalJEPA::predict: 3 hv + raw.")
        m.def_function[hj_learn]("hj_learn", docstring="HierarchicalJEPA::learn: 3 losses.")
        return m.finalize()
    except e:
        abort(String("error creating hierarchical_jepa:", e))


# ---------------- Шаг 3: склейка уровней ----------------

comptime NUM_LEVELS = 3
comptime CTX0 = 4  # DEFAULT_L0_CTX
comptime CTX1 = 3  # DEFAULT_L1_CTX
comptime CTX2 = 2  # DEFAULT_L2_CTX
comptime BLOCK_BITS = 32
comptime MAX_TRAJ = 64

# off (Int64):
#   [0] = dim
#   [1] = n_ctx (вход hj_learn; hj_predict берёт n_ctx явно)
#   [2 + li*3]     = base проекций уровня в perm/bw (в элементах)
#   [3 + li*3]     = context_len уровня
#   [4 + li*3]     = delta_ones уровня (обновляется hj_learn)


def permute(src: Pointer[mut=True, UInt64, MutUntrackedOrigin], dst: Pointer[mut=True, UInt64, MutUntrackedOrigin], dim: Int, shift: Int):
    # Rust Hypervector::permute (src/core/hypervector.rs:103): бит i -> (i+s) % dim
    var wc = (dim + 63) // 64
    var sh = shift % dim
    for i in range(wc):
        dst[i] = 0
    if sh == 0:
        for i in range(wc):
            dst[i] = src[i]
        return
    for i in range(dim):
        var bit = (src[i >> 6] >> UInt64(i & 63)) & 1
        var d = i + sh
        if d >= dim:
            d -= dim
        dst[d >> 6] = dst[d >> 6] | (bit << UInt64(d & 63))


def ls_bind(a: Pointer[mut=True, UInt64, MutUntrackedOrigin], b: Pointer[mut=True, UInt64, MutUntrackedOrigin], dst: Pointer[mut=True, UInt64, MutUntrackedOrigin], dim: Int, block_bits: Int):
    # Rust vsa::topology::ls_bind (:3): фаза блока из b, сдвиг битов a внутри блока
    var wc = (dim + 63) // 64
    var n_blocks = dim // block_bits
    var phase_bits = 0
    var q = block_bits
    while q > 1:
        q >>= 1
        phase_bits += 1
    var mask = block_bits - 1
    for i in range(wc):
        dst[i] = 0
    var step = block_bits // phase_bits
    for blk in range(n_blocks):
        var base = blk * block_bits
        var phase = 0
        for pi in range(phase_bits):
            var src = base + pi * step
            if src < dim and ((b[src >> 6] >> UInt64(src & 63)) & 1) == 1:
                phase |= 1 << pi
        phase &= mask
        for bi in range(block_bits):
            var src_bit = base + bi
            if src_bit >= dim:
                break
            if ((a[src_bit >> 6] >> UInt64(src_bit & 63)) & 1) == 1:
                var dst_bit = base + (bi + phase) % block_bits
                dst[dst_bit >> 6] = dst[dst_bit >> 6] | (UInt64(1) << UInt64(dst_bit & 63))


def bundle(self: Pointer[mut=True, UInt64, MutUntrackedOrigin], others: Pointer[mut=True, UInt64, MutUntrackedOrigin], n: Int, dst: Pointer[mut=True, UInt64, MutUntrackedOrigin], wc: Int):
    # Rust Hypervector::bundle (src/core/hypervector.rs:66): порог total/2, строго >
    var threshold = (n + 1) // 2
    for w in range(wc):
        var selfw = self[w]
        var word: UInt64 = 0
        for bi in range(64):
            var ones = Int((selfw >> UInt64(bi)) & 1)
            for k in range(n):
                ones += Int((others[k * wc + w] >> UInt64(bi)) & 1)
            if ones > threshold:
                word |= UInt64(1) << UInt64(bi)
        dst[w] = word


def balance_density(v: Pointer[mut=True, UInt64, MutUntrackedOrigin], dim: Int):
    # Rust Hypervector::balance_density (src/core/hypervector.rs:175)
    var wc = (dim + 63) // 64
    var ones = 0
    for i in range(wc):
        ones += Int(pop_count(v[i]))
    var half = dim // 2
    if ones == half:
        return
    var need_ones = ones < half
    var needed = half - ones
    if not need_ones:
        needed = ones - half
    var remaining = needed
    for bit in range(dim):
        if remaining == 0:
            break
        var wi = bit >> 6
        var bi = bit & 63
        var current = (v[wi] >> UInt64(bi)) & 1
        if need_ones and current == 1:
            continue
        if not need_ones and current == 0:
            continue
        v[wi] = v[wi] ^ (UInt64(1) << UInt64(bi))
        remaining -= 1


def phase_smooth(v: Pointer[mut=True, UInt64, MutUntrackedOrigin], dim: Int, radius: Int):
    # Rust vsa::topology::phase_smooth (:87): bundle(v, permute(v,1..radius)) + balance
    if radius == 0:
        return
    var wc = (dim + 63) // 64
    var perms = stack_allocation[512 * 8, UInt64]()
    for k in range(1, radius + 1):
        permute(v, perms + (k - 1) * wc, dim, k)
    bundle(v, perms, radius, v, wc)
    balance_density(v, dim)


def hv_to_topk_bits(cont: Pointer[mut=True, Float64, MutUntrackedOrigin], dim: Int, k_in: Int, bits: Pointer[mut=True, UInt8, MutUntrackedOrigin]):
    # Rust hv_to_topk_bits (src/ai/hierarchical_jepa.rs:44): top-k по value desc,
    # ничья - индекс asc (стабильная сортировка); bits по умолчанию 0.
    for i in range(dim):
        bits[i] = 0
    var k = k_in
    if k > dim:
        k = dim
    for _ in range(k):
        var best = -1
        for i in range(dim):
            if bits[i] == 0 and (best < 0 or cont[i] > cont[best]):
                best = i
        if best < 0:
            break
        bits[best] = 1


def from_i8_bits(bits: Pointer[mut=True, UInt8, MutUntrackedOrigin], dst: Pointer[mut=True, UInt64, MutUntrackedOrigin], dim: Int):
    var wc = (dim + 63) // 64
    for i in range(wc):
        dst[i] = 0
    for i in range(dim):
        if bits[i] == 1:
            dst[i >> 6] = dst[i >> 6] | (UInt64(1) << UInt64(i & 63))


def level_predict(level: Int, ctx: Pointer[mut=True, UInt64, MutUntrackedOrigin], n_view: Int, off_obj: PythonObject, bw_obj: PythonObject, perm_obj: PythonObject, out_hv: Pointer[mut=True, UInt64, MutUntrackedOrigin], raw_obj: PythonObject, dim: Int) raises:
    # predict_with_temp(temperature = 1.0) на виде ctx[0..n_view]:
    # baseline = последний hv вида; cont = raw; bits = topk(delta_ones) при
    # 0 < delta_ones < dim, иначе threshold (v >= 0); pred = baseline XOR bits.
    # Rust: predict получает весь контекст и берёт ПЕРВЫЕ ctx_len, learn - последние.
    var off = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=off_obj))
    var base = Int(off[unsafe_offset=2 + level * 3])
    var ctx_len = Int(off[unsafe_offset=3 + level * 3])
    var delta_ones = Int(off[unsafe_offset=4 + level * 3])
    var wc = (dim + 63) // 64
    var ctrl = stack_allocation[16, Int64]()
    ctrl[0] = Int64(dim)
    ctrl[1] = Int64(ctx_len)
    ctrl[2] = Int64(n_view)
    ctrl[3] = 2
    ctrl[4] = 0
    ctrl[5] = 1
    ctrl[6] = 0
    # weights в bundled-режиме не используются: передаём bundling_weights
    var rc = predict_continuous_bundled(
        PythonObject(Int(ctx)), bw_obj,
        PythonObject(Int(py=perm_obj) + base * 8), PythonObject(Int(py=bw_obj) + base * 8),
        PythonObject(Int(ctrl)), raw_obj)
    if Int(py=rc) != 0:
        return
    var rawp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=raw_obj))
    var bits = stack_allocation[32768, UInt8]()
    if delta_ones > 0 and delta_ones < dim:
        hv_to_topk_bits(rawp, dim, delta_ones, bits)
    else:
        for i in range(dim):
            bits[i] = 0
            if rawp[i] >= 0.0:
                bits[i] = 1
    var pred_delta = stack_allocation[512, UInt64]()
    from_i8_bits(bits, pred_delta, dim)
    for i in range(wc):
        out_hv[i] = ctx[(n_view - 1) * wc + i] ^ pred_delta[i]


def hj_predict(ctx_obj: PythonObject, n_ctx_obj: PythonObject, off_obj: PythonObject, bw_obj: PythonObject, perm_obj: PythonObject, out_hv_obj: PythonObject, out_raw_obj: PythonObject) raises -> PythonObject:
    # HierarchicalJEPA::predict (src/ai/hierarchical_jepa.rs:742); dim = off[0]
    var off = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=off_obj))
    var dim = Int(off[unsafe_offset=0])
    var n_ctx = Int(py=n_ctx_obj)
    if dim < 1 or dim > 32768 or n_ctx < 0 or n_ctx > MAX_TRAJ:
        return PythonObject(-1)
    if n_ctx < CTX0:
        return PythonObject(-4)  # Rust: Hypervector::random - недетерминирован
    var wc = (dim + 63) // 64
    var cp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctx_obj))
    var traj = stack_allocation[MAX_TRAJ * 512, UInt64]()
    var l0_needed = CTX0 + CTX1
    var traj_len = n_ctx
    for i in range(n_ctx * wc):
        traj[i] = cp[i]
    var l0_pred = stack_allocation[512, UInt64]()
    var l1_pred = stack_allocation[512, UInt64]()
    var raw = stack_allocation[32768, Float64]()
    level_predict(0, cp, n_ctx, off_obj, bw_obj, perm_obj, l0_pred, PythonObject(Int(raw)), dim)
    for i in range(wc):
        traj[traj_len * wc + i] = l0_pred[i]
    traj_len += 1
    while traj_len < l0_needed:
        level_predict(0, traj, traj_len, off_obj, bw_obj, perm_obj, l0_pred, PythonObject(Int(raw)), dim)
        for i in range(wc):
            traj[traj_len * wc + i] = l0_pred[i]
        traj_len += 1
    level_predict(1, traj + (traj_len - CTX1) * wc, CTX1, off_obj, bw_obj, perm_obj, l1_pred, PythonObject(Int(raw)), dim)
    var err = stack_allocation[MAX_TRAJ * 512, UInt64]()
    var err_len = 0
    var bufa = stack_allocation[512, UInt64]()
    var tmp = stack_allocation[512, UInt64]()
    for i in range(traj_len - CTX1):
        level_predict(1, traj + i * wc, CTX1, off_obj, bw_obj, perm_obj, bufa, PythonObject(Int(raw)), dim)
        ls_bind(bufa, traj + (i + CTX1) * wc, tmp, dim, BLOCK_BITS)
        phase_smooth(tmp, dim, 2)
        for j in range(wc):
            err[err_len * wc + j] = tmp[j]
        err_len += 1
    ls_bind(l1_pred, l0_pred, tmp, dim, BLOCK_BITS)
    phase_smooth(tmp, dim, 2)
    for j in range(wc):
        err[err_len * wc + j] = tmp[j]
    err_len += 1
    if err_len < CTX2:
        return PythonObject(-4)  # Rust: Hypervector::random
    var l2_corr = stack_allocation[512, UInt64]()
    level_predict(2, err + (err_len - CTX2) * wc, CTX2, off_obj, bw_obj, perm_obj, l2_corr, PythonObject(Int(raw)), dim)
    # dampen_correction(l1_pred, l2_corr) = bundle(base, [base, base, base^corr])
    var oth = stack_allocation[3 * 512, UInt64]()
    for i in range(wc):
        oth[i] = l1_pred[i]
        oth[wc + i] = l1_pred[i]
        oth[2 * wc + i] = l1_pred[i] ^ l2_corr[i]
    var corr = stack_allocation[512, UInt64]()
    bundle(l1_pred, oth, 3, corr, wc)
    var ohp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=out_hv_obj))
    for i in range(wc):
        ohp[i] = l0_pred[i]
        ohp[wc + i] = l1_pred[i]
        ohp[2 * wc + i] = corr[i]
    return PythonObject(0)


def hj_learn(ctx_obj: PythonObject, actual_obj: PythonObject, off_obj: PythonObject, bw_obj: PythonObject, perm_obj: PythonObject, loss_obj: PythonObject) raises -> PythonObject:
    # HierarchicalJEPA::learn (:856): по уровням train_step в окне последних ctx_len;
    # корректор (li=2) проходит через circuit breaker. Ветка CriticalResetRequired
    # (thread_rng) не переносится: возврат -4. loss - в loss_obj[3].
    var off = Pointer[mut=True, Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=off_obj))
    var dim = Int(off[unsafe_offset=0])
    var n_ctx = Int(off[unsafe_offset=1])
    if dim < 1 or dim > 32768 or n_ctx < 0:
        return PythonObject(-1)
    var wc = (dim + 63) // 64
    var lp = Pointer[mut=True, Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=loss_obj))
    var cp = Pointer[mut=True, UInt64, MutUntrackedOrigin](unsafe_from_address=Int(py=ctx_obj))
    for li in range(NUM_LEVELS):
        var base = Int(off[unsafe_offset=2 + li * 3])
        var ctx_len = Int(off[unsafe_offset=3 + li * 3])
        if n_ctx < ctx_len:
            lp[unsafe_offset=li] = 1.0
            continue
        var ctrl = stack_allocation[16, Int64]()
        ctrl[0] = Int64(dim)
        ctrl[1] = Int64(ctx_len)
        ctrl[2] = Int64(n_ctx)
        ctrl[3] = 2
        ctrl[4] = 0
        ctrl[5] = 1
        ctrl[6] = 0
        ctrl[7] = off[unsafe_offset=4 + li * 3]
        var one_loss = stack_allocation[1, Float64]()
        var rc = train_step_bundled(
            PythonObject(Int(cp) + (n_ctx - ctx_len) * wc * 8),
            PythonObject(Int(py=actual_obj) + li * wc * 8),
            PythonObject(Int(py=perm_obj) + base * 8), PythonObject(Int(py=bw_obj) + base * 8),
            PythonObject(Int(ctrl)), PythonObject(Int(one_loss)))
        if Int(py=rc) != 0:
            return rc
        off[unsafe_offset=4 + li * 3] = ctrl[7]
        var loss = one_loss[0]
        if li == 2:
            var l32 = Float32(loss)
            if l32 > Float32(1.15):
                return PythonObject(-4)  # Rust: thread_rng reset - недетерминирован
        lp[unsafe_offset=li] = loss
    return PythonObject(0)
