// Эталон для Mojo-ядра Стадии 2: apply_p, predict_next,
// learn_transition_with_p, consolidate_owm, local_owm_projector.
// Запуск: cargo run --release --example latent_jepa_ref > /tmp/latent_jepa_ref.txt
use fuga::ai::latent_jepa::{LatentPredictor, LatentVector, LATENT_DIM};
use fuga::ai::sdr::{byte_basis, SdrVector};

fn hexvec(v: &[f32]) -> String {
    v.iter().map(|x| format!("{:08x}", x.to_bits())).collect()
}

fn ctx_of(bytes: &[u8]) -> Vec<SdrVector> {
    bytes.iter().map(|b| byte_basis(*b)).collect()
}

fn main() {
    let mut lp = LatentPredictor::new(12345);
    for i in 0..LATENT_DIM * LATENT_DIM {
        lp.w[i] = ((i as u64).wrapping_mul(2_654_435_761) % 10007) as f32 / 10007.0;
        lp.p[i] = ((i as u64).wrapping_mul(40_503) % 997) as f32 / 997.0;
    }

    // apply_p: без нормализации (P - проектор).
    let x = LatentVector {
        values: (0..LATENT_DIM).map(|i| ((i as u64) * 40503 % 997) as f32 / 997.0).collect(),
    };
    println!("apply_p y {}", hexvec(&lp.apply_p(&x).values));

    // predict_next: structure fold окна -> encode -> W -> normalize.
    let ctx = ctx_of(&[0, 65, 255, 65, 7]);
    let folded = fuga::ai::sdr::structure_sdr_from_sdrs(&ctx);
    println!("predict sdr {}", folded.bits.iter().map(|w| format!("{w:016x}")).collect::<String>());
    println!("predict x {}", hexvec(&lp.encoder.encode(&folded).values));
    println!("predict y {}", hexvec(&lp.predict_next(&ctx).values));
    println!("predict manual {}", hexvec(&lp.apply_w(&lp.encoder.encode(&folded)).values));
    let raw = {
        let mut out = LatentVector::zero();
        for o in 0..LATENT_DIM {
            let mut acc = 0.0f32;
            for i in 0..LATENT_DIM {
                acc += lp.w[o * LATENT_DIM + i] * lp.encoder.encode(&folded).values[i];
            }
            out.values[o] = acc;
        }
        out
    };
    println!("predict raw {}", hexvec(&raw.values));

    // learn_transition_with_p: stride 4, cap каждые 50 обновлений.
    let actual = byte_basis(42);
    let p = lp.p.clone();
    for step in 0..8 {
        let err = lp.learn_transition_with_p(&ctx, &actual, 0.01, &p);
        println!("learn step {step} err {err:?}");
    }
    println!("learn w8 {}", hexvec(&lp.w));
    for _ in 8..50 {
        lp.learn_transition_with_p(&ctx, &actual, 0.01, &p);
    }
    println!("learn cap {}", lp.cap_firings);
    println!("learn w50 {}", hexvec(&lp.w));

    // OWM: 6 неколлинеарных направлений + одно коллинеарное (2 * dirs[0]).
    let mut dirs: Vec<LatentVector> = (0..6)
        .map(|j| LatentVector {
            values: (0..LATENT_DIM)
                .map(|i| (((i * (j + 3)) % 211) as f32 / 211.0) - 0.5)
                .collect(),
        })
        .collect();
    dirs.push(LatentVector { values: dirs[0].values.iter().map(|v| v * 2.0).collect() });

    let p0 = lp.p.clone();
    let k = lp.consolidate_owm(&dirs, 3, 0.1);
    println!("owm3 k {k}");
    println!("owm3 p {}", hexvec(&lp.p));
    lp.p = p0.clone();
    let k = lp.consolidate_owm(&dirs, 1, 0.1);
    println!("owm1 k {k}");
    println!("owm1 p {}", hexvec(&lp.p));
    let pw = lp.local_owm_projector(&dirs[..2], 1, 0.1);
    println!("owl1 p {}", hexvec(&pw));
}
