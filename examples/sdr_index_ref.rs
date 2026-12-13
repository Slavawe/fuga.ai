// Эталон для Mojo-ядра SdrIndex::search / search_cross.
// Запуск: cargo run --release --example sdr_index_ref > /tmp/sdr_index_ref.txt
use fuga::ai::sdr::{byte_basis, SdrIndex, SdrVector};

fn build(bytes: &[Option<u8>]) -> SdrIndex {
    let mut idx = SdrIndex::new();
    for (i, b) in bytes.iter().enumerate() {
        let v = match b {
            Some(x) => byte_basis(*x),
            None => SdrVector::zero(),
        };
        idx.nodes.push(v);
        idx.texts.push(format!("n{i}"));
    }
    idx
}

fn report(kind: &str, name: &str, top_k: usize, res: &[(usize, f64, &str)]) {
    print!("{kind} {name} {top_k} {}", res.len());
    for (i, s, _) in res {
        print!(" {i}:{:016x}", s.to_bits());
    }
    println!();
}

fn main() {
    let base: [Option<u8>; 5] = [Some(0), Some(65), Some(255), Some(65), Some(65)];
    let zeros: [Option<u8>; 3] = [None, None, Some(0)];
    let q = byte_basis(65);
    let qz = SdrVector::zero();

    let cases: Vec<(&str, &[Option<u8>], &SdrVector, usize)> = vec![
        ("empty", &[], &q, 3),
        ("n_lt_k", &base[..3], &q, 5),
        ("n_gt_k", &base, &q, 2),
        ("tie", &base, &q, 4),
        ("zero_overlap", &zeros, &q, 3),
        ("zero_query", &base, &qz, 3),
        ("k_zero", &base, &q, 0),
    ];
    for (name, nodes, query, top_k) in cases {
        let idx = build(nodes);
        report("search", name, top_k, &idx.search(query, top_k));
    }

    let idx = build(&base);
    for (name, dq, di) in [("cross", 200u8, 7u8), ("cross2", 7, 200)] {
        let res = idx.search_cross(&q, &byte_basis(dq), &byte_basis(di), 4);
        report("cross", name, 4, &res);
    }
}
