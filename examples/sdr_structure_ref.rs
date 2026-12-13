// Эталон для Mojo-пилота structure_sdr_from_sdrs / encode_bytes_sdr.
// Запуск: cargo run --release --example sdr_structure_ref > /tmp/sdr_structure_ref.txt
use fuga::ai::sdr::{byte_basis, encode_bytes_sdr, structure_sdr_from_sdrs, SdrVector};

fn hex(v: &SdrVector) -> String {
    v.bits
        .iter()
        .map(|w| format!("{w:016x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() {
    let token_cases: Vec<(&str, Vec<SdrVector>)> = vec![
        ("empty", vec![]),
        ("one", vec![byte_basis(65)]),
        ("three", vec![byte_basis(0), byte_basis(65), byte_basis(255)]),
        ("repeat8", vec![byte_basis(65); 8]),
        ("cycle64", (0..64).map(|i| byte_basis((i * 37 % 256) as u8)).collect()),
    ];
    for (name, toks) in &token_cases {
        println!("structure {name} {}", hex(&structure_sdr_from_sdrs(toks)));
    }

    let long: Vec<u8> = (0..80).map(|i| b'a' + (i % 26) as u8).collect();
    let byte_cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("one", b"A".to_vec()),
        ("hello", b"HELLO WORLD".to_vec()),
        ("repeat", vec![b'x'; 70]),
        ("long", long),
    ];
    for (name, bytes) in &byte_cases {
        println!("encode {name} {}", hex(&encode_bytes_sdr(bytes)));
    }
}
