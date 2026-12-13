// Микробенч горячего пути: где уходит время в fuga.
// Запуск: cargo run --release --example bench_core
use std::time::Instant;

use fuga::ai::latent_jepa::{LatentPredictor, SdrEncoder, LATENT_DIM};
use fuga::ai::sdr::{byte_basis, encode_bytes_sdr};

fn popcount(s: &fuga::ai::sdr::SdrVector) -> u32 {
    s.bits.iter().map(|w| w.count_ones()).sum()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn main() {
    println!("LATENT_DIM = {LATENT_DIM}");
    let data: Vec<u8> = (0..512).map(|i| (i * 37 + 11) as u8).collect();

    // 1. encode_bytes_sdr: 512 байт, 5 повторов
    let t = Instant::now();
    let mut bits = 0;
    for _ in 0..5 {
        bits = popcount(&encode_bytes_sdr(&data));
    }
    println!("encode_bytes_sdr(512B) x5 : {:8.2} ms ({bits} bits)", ms(t));

    // 2. byte_basis: 256 значений
    let t = Instant::now();
    let mut total = 0;
    for b in 0..=255u8 {
        total += popcount(&byte_basis(b));
    }
    println!("byte_basis x256           : {:8.2} ms ({total} bits)", ms(t));

    // 3. SdrEncoder::encode: 1000 различных SDR (промахи кэша)
    let enc = SdrEncoder::new(0x9E37_79B9_7F4A_7C15);
    let mut s = encode_bytes_sdr(&data[..32]);
    let t = Instant::now();
    let mut sum = 0.0;
    for i in 0..1000 {
        s.bits[i % 128] ^= 1 << ((i / 128) % 64);
        sum += enc.encode(&s).values[0];
    }
    println!("encode (1000 уникальных)  : {:8.2} ms (sum={sum:.2})", ms(t));

    // 4. SdrEncoder::encode_no_cache: те же 1000
    let t = Instant::now();
    let mut sum = 0.0;
    for i in 0..1000 {
        s.bits[i % 128] ^= 1 << ((i / 128) % 64);
        sum += enc.encode_no_cache(&s).values[0];
    }
    println!("encode_no_cache x1000     : {:8.2} ms (sum={sum:.2})", ms(t));

    // 5. learn_transition: 200 различных окон
    let mut lp = LatentPredictor::new(0x9E37_79B9_7F4A_7C15);
    let mut ctx: Vec<_> = (0..8).map(|i| encode_bytes_sdr(&data[i * 8..i * 8 + 16])).collect();
    let mut actual = encode_bytes_sdr(&data[..16]);
    let t = Instant::now();
    let mut err = 0.0;
    for i in 0..200 {
        ctx[i % 8].bits[i % 128] ^= 1 << ((i / 8) % 64);
        actual.bits[i % 128] ^= 1 << ((i / 200) % 64);
        err += lp.learn_transition(&ctx, &actual, 0.01);
    }
    println!("learn_transition x200     : {:8.2} ms (err={err:.3}, updates={})", ms(t), lp.updates);

    // 6. apply_w: 1000 раз
    let x = lp.encoder.encode(&s);
    let t = Instant::now();
    let mut sum = 0.0;
    for _ in 0..1000 {
        sum += lp.apply_w(&x).values[0];
    }
    println!("apply_w x1000             : {:8.2} ms (sum={sum:.2})", ms(t));

    // 7. клон проектора P (learn_transition делает его на каждый вызов)
    let p = lp.p.clone();
    let t = Instant::now();
    let mut sink = 0.0;
    for _ in 0..1000 {
        let q = p.clone();
        sink += q[0];
    }
    println!("clone P x1000             : {:8.2} ms (sink={sink:.2})", ms(t));
}
