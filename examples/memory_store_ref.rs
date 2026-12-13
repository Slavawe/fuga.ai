// Эталон для Mojo-ядра Стадии 3: AttractorIndex::search, MemoryStore::search
// (CPU-ветка), отбор окна контекста MemoryStore::retrieve_context.
// Запуск: cargo run --release --example memory_store_ref > /tmp/memory_store_ref.txt
// GPU в этой сборке не инициализируется (PTX пуст, src/gpu.rs:62), поэтому
// MemoryStore::search идёт по CPU-ветке.
use fuga::ai::memory_store::{AttractorIndex, MemoryEntry, MemoryStore, NUM_ATTRACTORS};
use fuga::core::hypervector::Hypervector;

const DIM: usize = 8192;

// Детерминированный «случайный» вектор: splitmix64 по индексу.
fn hv(seed: u64) -> Hypervector {
    let mut words = vec![0u64; DIM / 64];
    let mut s = seed;
    for w in words.iter_mut() {
        s = s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        *w = z ^ (z >> 31);
    }
    Hypervector { dim: DIM, words }
}

fn entry(seed: u64, text: &str, doc: &str) -> MemoryEntry {
    MemoryEntry {
        vector: hv(seed),
        text: text.to_string(),
        source_doc: doc.to_string(),
        role_hint: String::new(),
    }
}

fn report(kind: &str, name: &str, res: &[(usize, f64)]) {
    print!("{kind} {name} {}", res.len());
    for (i, s) in res {
        print!(" {i}:{:016x}", s.to_bits());
    }
    println!();
}

fn main() {
    let entries: Vec<MemoryEntry> = (0..40u64)
        .map(|i| entry(1000 + i, &format!("text {i} word{i}"), &format!("doc{}", i % 5)))
        .collect();
    let query = hv(2000);

    // AttractorIndex собираем вручную: build() берёт Hypervector::random
    // (thread_rng), а поля публичные. Кластеры - round-robin, чтобы были
    // пустые и непустые корзины; порядок внутри кластера - порядок вставки.
    let attractors: Vec<Hypervector> = (0..NUM_ATTRACTORS).map(|k| hv(3000 + k as u64)).collect();
    let mut clusters: Vec<Vec<u32>> = vec![Vec::new(); NUM_ATTRACTORS];
    for i in 0..entries.len() {
        clusters[(i * 7) % NUM_ATTRACTORS].push(i as u32);
    }
    let ai = AttractorIndex { attractors, clusters };
    // top_a и top_k выбраны так, чтобы fallback (fastrand::shuffle) не срабатывал:
    // всего кандидатов в выбранных кластерах >= top_k.
    for (name, top_k, top_a) in [("full", 5, 64usize), ("few", 2, 3), ("one", 1, 1)] {
        report("attractor", name, &ai.search(&query, top_k, &entries, top_a));
    }

    // MemoryStore::search (CPU-ветка)
    let mut store = MemoryStore::new();
    for e in &entries {
        store.store_raw(&e.vector, &e.text, &e.source_doc, "");
    }
    for (name, k) in [("top3", 3), ("top5", 5), ("all", 100)] {
        let res: Vec<(usize, f64)> = store.search(&query, k).into_iter().map(|(i, s, _)| (i, s)).collect();
        report("memory", name, &res);
    }
    let empty = MemoryStore::new();
    let empty_res: Vec<(usize, f64)> = empty.search(&query, 3).into_iter().map(|(i, s, _)| (i, s)).collect();
    report("memory", "empty", &empty_res);

    // retrieve_context: строка целиком; Python форматирует её тем же алгоритмом
    // из индексов, которые отбирает Mojo.
    for (name, window) in [("w0", 0usize), ("w1", 1), ("w2", 2)] {
        println!("context {name} {}", store.retrieve_context(&query, window));
    }

    let a = hv(1000);
    let b = hv(1001);
    println!("sim {:016x}", a.similarity(&b).to_bits());
    println!("partial {:016x}", a.partial_similarity(&b, 8).to_bits());
}
