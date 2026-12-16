// Эталон Стадии 4, шаг 1: JepaLevel::predict_continuous_bundled (mode >= 1).
// Запуск: cargo run --release --example hierarchical_jepa_ref > /tmp/hierarchical_jepa_ref.txt
// Поля уровня задаются вручную: JepaLevel::new берёт thread_rng.
use fuga::ai::hierarchical_jepa::{HierarchicalJEPA, JepaLevel, PERM_EXPANSION};
use fuga::core::hypervector::Hypervector;

fn hv(seed: u64, dim: usize) -> Hypervector {
    let mut words = vec![0u64; (dim + 63) / 64];
    let mut s = seed;
    for w in words.iter_mut() {
        s = s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        *w = z ^ (z >> 31);
    }
    let rem = dim % 64;
    if rem != 0 {
        let last = words.len() - 1;
        words[last] &= (1u64 << rem) - 1;
    }
    Hypervector { dim, words }
}

fn hex(v: &[f64]) -> String {
    v.iter().map(|x| format!("{:016x}", x.to_bits())).collect()
}

fn case(name: &str, dim: usize, ctx_len: usize, n_ctx: usize) {
    let mut level = JepaLevel::new("T", dim, ctx_len, 1);
    level.mode = 1;
    let bcount = ctx_len * PERM_EXPANSION;
    level.perm_offsets = (0..bcount).map(|i| ((i * 977 + 13) % dim).max(1)).collect();
    level.bundling_weights = (0..bcount).map(|i| ((i as f64) - 3.0) / 7.0).collect();
    let ctx: Vec<Hypervector> = (0..n_ctx).map(|i| hv(100 + i as u64, dim)).collect();
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    let raw = level.predict_continuous(&refs);
    println!("{name} {dim} {n_ctx} {}", hex(&raw));
}

fn train_case(name: &str, dim: usize, ctx_len: usize, n_ctx: usize, top_k: usize) {
    let mut level = JepaLevel::new("T", dim, ctx_len, 1);
    level.mode = 2;
    level.top_k = top_k;
    let bcount = ctx_len * PERM_EXPANSION;
    level.perm_offsets = (0..bcount).map(|i| ((i * 977 + 13) % dim).max(1)).collect();
    level.bundling_weights = (0..bcount).map(|i| ((i as f64) - 3.0) / 7.0).collect();
    let ctx: Vec<Hypervector> = (0..n_ctx).map(|i| hv(100 + i as u64, dim)).collect();
    let actual = hv(777, dim);
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    let loss = level.train_step(&refs, &actual, 1.0);
    println!("{name} loss {:016x}", loss.to_bits());
    println!("{name} delta_ones {}", level.delta_ones);
    println!("{name} bw {}", hex(&level.bundling_weights));
}

fn build_hj(dim: usize) -> HierarchicalJEPA {
    let mut hj = HierarchicalJEPA::new(dim);
    for (li, level) in hj.levels.iter_mut().enumerate() {
        let bcount = level.context_len * PERM_EXPANSION;
        level.mode = 2;
        level.perm_offsets = (0..bcount).map(|i| ((i * 977 + 13 + li * 101) % dim).max(1)).collect();
        level.bundling_weights = (0..bcount).map(|i| ((i as f64) - 3.0) / 7.0).collect();
    }
    hj
}

// Диагностика: повторяемая пара actual = ctx (последний контекст) на всех уровнях.
// Цель: проверить, «замерзает» ли H-JEPA (loss=1, bw=0, delta_ones=0) в Rust так же,
// как в Mojo-порте. Строки с префиксом "hj diag" клиент парсит как hj-ключи и не использует.
fn repeat_pair_case() {
    let dim = 8192;
    let mut hj = build_hj(dim);
    let ctx: Vec<Hypervector> = (0..10).map(|i| hv(100 + i as u64, dim)).collect();
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    let same = vec![ctx[9].clone(), ctx[9].clone(), ctx[9].clone()];
    let arefs: Vec<&Hypervector> = same.iter().collect();
    for step in 0..10 {
        let losses = hj.learn(&refs, &arefs);
        println!("hj diag repeat_loss {step} {}", hex(&losses));
    }
    for (li, level) in hj.levels.iter().enumerate() {
        println!("hj diag repeat_delta_ones {li} {}", level.delta_ones);
        println!("hj diag repeat_bw {li} {}", hex(&level.bundling_weights));
    }
    let pred = hj.predict(&refs);
    for (li, p) in pred.iter().enumerate() {
        println!("hj diag repeat_predict {li} {}", p.words.iter().map(|w| format!("{w:016x}")).collect::<String>());
    }
}

// Невырожденная пара для обучающего пути H-JEPA: actual != baseline окна.
// use_ctx0 = true -> actual = ctx[0]; иначе actual = hv(seed) (следующий вектор).
fn diag_learn_case(label: &str, seed: u64, use_ctx0: bool) {
    let dim = 8192;
    let mut hj = build_hj(dim);
    let ctx: Vec<Hypervector> = (0..10).map(|i| hv(100 + i as u64, dim)).collect();
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    let a = if use_ctx0 { ctx[0].clone() } else { hv(seed, dim) };
    let same = vec![a.clone(), a.clone(), a];
    let arefs: Vec<&Hypervector> = same.iter().collect();
    for step in 0..10 {
        let losses = hj.learn(&refs, &arefs);
        println!("hj diag {label} loss {step} {}", hex(&losses));
    }
    for (li, level) in hj.levels.iter().enumerate() {
        println!("hj diag {label} delta_ones {li} {}", level.delta_ones);
        println!("hj diag {label} bw {li} {}", hex(&level.bundling_weights));
    }
    let pred = hj.predict(&refs);
    for (li, p) in pred.iter().enumerate() {
        println!("hj diag {label} predict {li} {}", p.words.iter().map(|w| format!("{w:016x}")).collect::<String>());
    }
}

// Один шаг JepaLevel::train_step (mode 2) с top_k: путь, где top_k доступен и в клиенте
// (ctrl[4] у train_step_bundled), в отличие от hj_learn (off без top_k).
fn diag_train_case(label: &str, seed: u64, use_ctx0: bool, top_k: usize) {
    let dim = 8192;
    let mut level = JepaLevel::new("T", dim, 4, 1);
    level.mode = 2;
    level.top_k = top_k;
    let bcount = 4 * PERM_EXPANSION;
    level.perm_offsets = (0..bcount).map(|i| ((i * 977 + 13) % dim).max(1)).collect();
    level.bundling_weights = (0..bcount).map(|i| ((i as f64) - 3.0) / 7.0).collect();
    let ctx: Vec<Hypervector> = (0..4).map(|i| hv(100 + i as u64, dim)).collect();
    let actual = if use_ctx0 { ctx[0].clone() } else { hv(seed, dim) };
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    let loss = level.train_step(&refs, &actual, 1.0);
    println!("hj diag {label} train_loss {:016x}", loss.to_bits());
    println!("hj diag {label} train_delta_ones {}", level.delta_ones);
    println!("hj diag {label} train_bw {}", hex(&level.bundling_weights));
}

// Меняющийся батч: actual разный на каждом шаге, поэтому EMA delta_ones и bw
// проверяются пошагово (на неизменном батче EMA неотличима от тождества).
fn diag_change_case(label: &str, dim: usize) {
    let mut hj = build_hj(dim);
    let ctx: Vec<Hypervector> = (0..10).map(|i| hv(100 + i as u64, dim)).collect();
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    for step in 0..10 {
        let a = hv(200 + step as u64, dim);
        let same = vec![a.clone(), a.clone(), a];
        let arefs: Vec<&Hypervector> = same.iter().collect();
        let losses = hj.learn(&refs, &arefs);
        println!("hj diag {label} step {step} loss {}", hex(&losses));
        for (li, level) in hj.levels.iter().enumerate() {
            println!("hj diag {label} step {step} delta_ones {li} {}", level.delta_ones);
            println!("hj diag {label} step {step} bw {li} {}", hex(&level.bundling_weights));
        }
        let pred = hj.predict(&refs);
        for (li, p) in pred.iter().enumerate() {
            println!("hj diag {label} step {step} predict {li} {}", p.words.iter().map(|w| format!("{w:016x}")).collect::<String>());
        }
    }
}

// То же для уровня с top_k: 10 шагов с меняющимся actual.
fn diag_train_change_case(label: &str, top_k: usize) {
    let dim = 8192;
    let mut level = JepaLevel::new("T", dim, 4, 1);
    level.mode = 2;
    level.top_k = top_k;
    let bcount = 4 * PERM_EXPANSION;
    level.perm_offsets = (0..bcount).map(|i| ((i * 977 + 13) % dim).max(1)).collect();
    level.bundling_weights = (0..bcount).map(|i| ((i as f64) - 3.0) / 7.0).collect();
    let ctx: Vec<Hypervector> = (0..4).map(|i| hv(100 + i as u64, dim)).collect();
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    for step in 0..10 {
        let actual = hv(200 + step as u64, dim);
        let loss = level.train_step(&refs, &actual, 1.0);
        println!("hj diag {label} step {step} train_loss {:016x}", loss.to_bits());
        println!("hj diag {label} step {step} train_delta_ones {}", level.delta_ones);
        println!("hj diag {label} step {step} train_bw {}", hex(&level.bundling_weights));
    }
}

// Дамп level-2 weights/velocity (dim=67, меняющийся батч): breaker в Rust меняет
// именно weights/velocity, а в Mojo-ABI этих полей нет.
fn diag_state67() {
    let dim = 67;
    let mut hj = build_hj(dim);
    let ctx: Vec<Hypervector> = (0..10).map(|i| hv(100 + i as u64, dim)).collect();
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    for step in 0..10 {
        let a = hv(200 + step as u64, dim);
        let same = vec![a.clone(), a.clone(), a];
        let arefs: Vec<&Hypervector> = same.iter().collect();
        let losses = hj.learn(&refs, &arefs);
        let l2 = &hj.levels[2];
        println!("hj diag state67 step {step} loss {}", hex(&losses));
        println!("hj diag state67 step {step} lr {:016x}", l2.lr.to_bits());
        println!("hj diag state67 step {step} weights {}", hex(&l2.weights));
        println!("hj diag state67 step {step} velocity {}", hex(&l2.velocity));
    }
}

fn main() {
    for (name, dim, ctx_len, n_ctx) in [
        ("d8192_c4_n4", 8192usize, 4usize, 4usize),
        ("d16384_c3_n3", 16384, 3, 3),
        ("d32768_c2_n2", 32768, 2, 2),
        ("d13_c4_n4", 13, 4, 4),
        ("d13_c4_n2", 13, 4, 2),
        ("d8192_c4_n0", 8192, 4, 0),
    ] {
        case(name, dim, ctx_len, n_ctx);
    }
    for (name, dim, ctx_len, n_ctx, top_k) in [
        ("t8192_c4_n4_k0", 8192usize, 4usize, 4usize, 0usize),
        ("t8192_c4_n4_k5", 8192, 4, 4, 5),
        ("t13_c4_n4_k0", 13, 4, 4, 0),
        ("t13_c4_n2_k3", 13, 4, 2, 3),
    ] {
        train_case(name, dim, ctx_len, n_ctx, top_k);
    }
    // Шаг 3: склейка уровней. Контекст длиннее ctx0, чтобы не было ветки
    // Hypervector::random; loss в пределах circuit breaker.
    let mut hj = build_hj(8192);
    let ctx: Vec<Hypervector> = (0..10).map(|i| hv(100 + i as u64, 8192)).collect();
    let refs: Vec<&Hypervector> = ctx.iter().collect();
    let pred = hj.predict(&refs);
    for (li, p) in pred.iter().enumerate() {
        println!("hj predict {li} {}", p.words.iter().map(|w| format!("{w:016x}")).collect::<String>());
    }
    let actual: Vec<Hypervector> = (0..3).map(|i| hv(500 + i as u64, 8192)).collect();
    let arefs: Vec<&Hypervector> = actual.iter().collect();
    for step in 0..10 {
        if step == 0 {
            println!("hj dbg actual1 {}", actual[1].words.iter().take(2).map(|w| format!("{w:016x}")).collect::<String>());
            println!("hj dbg ctx9 {}", ctx[9].words.iter().take(2).map(|w| format!("{w:016x}")).collect::<String>());
            println!("hj dbg ctx7 {}", ctx[7].words.iter().take(2).map(|w| format!("{w:016x}")).collect::<String>());
        }
        let losses = hj.learn(&refs, &arefs);
        println!("hj learn {step} {}", hex(&losses));
    }
    for (li, level) in hj.levels.iter().enumerate() {
        println!("hj bw {li} {}", hex(&level.bundling_weights));
        println!("hj delta_ones {li} {}", level.delta_ones);
    }
    repeat_pair_case();
    diag_learn_case("ctx0", 0, true);
    diag_learn_case("next", 110, false);
    diag_train_case("ctx0_k0", 0, true, 0);
    diag_train_case("ctx0_k4", 0, true, 4);
    diag_train_case("next_k0", 110, false, 0);
    diag_train_case("next_k4", 110, false, 4);
    diag_change_case("change8192", 8192);
    for d in [64usize, 65, 67, 71, 96, 131] {
        diag_change_case(&format!("change{d}"), d);
    }
    diag_change_case("change100", 100);
    diag_train_change_case("traink0", 0);
    diag_train_change_case("traink4", 4);
    diag_state67();
}
