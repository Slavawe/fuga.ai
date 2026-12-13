// Эталон для Mojo-пилота: apply_w на детерминированных W и x.
// Запуск: cargo run --release --example apply_w_ref
use fuga::ai::latent_jepa::{LatentPredictor, LatentVector, LATENT_DIM};

fn main() {
    let mut lp = LatentPredictor::new(12345);
    for i in 0..LATENT_DIM * LATENT_DIM {
        lp.w[i] = ((i as u64).wrapping_mul(2_654_435_761) % 10007) as f32 / 10007.0;
    }
    let x = LatentVector {
        values: (0..LATENT_DIM)
            .map(|i| ((i as u64) * 40503 % 997) as f32 / 997.0)
            .collect(),
    };
    let y = lp.apply_w(&x);
    let q: i64 = y.values.iter().map(|v| (v * 1e6).round() as i64).sum();
    println!("LATENT_DIM: {LATENT_DIM}");
    println!("sum_q: {q}");
    for (i, v) in y.values.iter().take(8).enumerate() {
        println!("y[{i}]: {v:?}");
    }
}
