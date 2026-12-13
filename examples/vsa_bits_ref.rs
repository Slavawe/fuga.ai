// Эталон для Mojo-пилота VSA над битсетами (стадия 0).
// Запуск: cargo run --release --example vsa_bits_ref > /tmp/vsa_bits_ref.txt
use fuga::ai::sdr::{byte_basis, SdrVector};

fn hex(v: &SdrVector) -> String {
    v.bits
        .iter()
        .map(|w| format!("{w:016x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() {
    let a = byte_basis(0);
    let b = byte_basis(65);
    let c = byte_basis(255);

    println!("popcount 0 {}", a.popcount());
    for idx in [0usize, 63, 64, 8191, 8192] {
        println!("bit_at 0 {idx} {}", a.bit_at(idx));
    }
    println!("overlap 0 65 {}", a.overlap(&b));
    println!("soft_overlap 0 65 {}", a.soft_overlap(&b));
    println!("overlap 0 0 {}", a.overlap(&a));
    println!("soft_overlap 0 0 {}", a.soft_overlap(&a));
    println!("bind 0 65 {}", hex(&a.bind(&b)));
    println!("union 0 65 255 {}", hex(&SdrVector::union(&[a.clone(), b.clone(), c.clone()])));
    println!("bundle 0 65 255 {}", hex(&a.bundle(&[&b, &c])));
    println!("zero {}", hex(&SdrVector::zero()));
}
