// Эталон для Mojo-пилота SdrEncoder::encode (без кэша) по всем 256 байтам.
// Запуск: cargo run --release --example sdr_encode_ref > /tmp/sdr_encode_ref.txt
use fuga::ai::latent_jepa::{SdrEncoder, LATENT_DIM};
use fuga::ai::sdr::{byte_basis, SdrVector};

const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

fn dump(name: &str, values: &[f32]) {
    print!("{name}");
    for v in values {
        print!(" {v:?}");
    }
    println!();
}

fn main() {
    println!("LATENT_DIM {LATENT_DIM}");
    let enc = SdrEncoder::new(SEED);
    for b in 0..=255u8 {
        let v = enc.encode_no_cache(&byte_basis(b));
        dump(&format!("byte{b}"), &v.values);
    }
    let v = enc.encode_no_cache(&SdrVector::zero());
    dump("empty", &v.values);
}
