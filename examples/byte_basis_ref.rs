// Эталон для Mojo-пилота byte_basis:
//   b  fnv1a(seed)  128 слов StdRng::seed_from_u64(seed)  128 слов итогового SdrVector
// Запуск: cargo run --release --example byte_basis_ref > /tmp/byte_basis_ref.txt
use fuga::ai::crystal::fnv1a;
use fuga::ai::sdr::byte_basis;
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};

fn main() {
    for b in 0..=255u8 {
        let seed = fnv1a(&[b]);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut words = [0u64; 128];
        for w in words.iter_mut() {
            *w = rng.next_u64();
        }
        let sdr = byte_basis(b);
        print!("{b} {seed:016x}");
        for w in words {
            print!(" {w:016x}");
        }
        print!(" |");
        for w in sdr.bits {
            print!(" {w:016x}");
        }
        println!();
    }
}
