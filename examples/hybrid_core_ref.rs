// Эталон Стадии 6: HybridCore::step 50 шагов + consolidate (OWM rank-k).
// Запуск: cargo run --release --example hybrid_core_ref > /tmp/hybrid_core_ref.txt
// Все входы детерминированы (splitmix64, точные Float32 из битов), RNG нет.
use fuga::ai::latent_jepa::LatentVector;
use fuga::ai::vsa_jepa_kan::HybridCore;
use fuga::core::hypervector::Hypervector;

const D: usize = 768;
const STEPS: usize = 50;

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn fval(i: u64) -> f32 {
    f32::from_bits(0x3f000000 | ((splitmix(i) >> 33) as u32 & 0x007fffff))
}

fn latent(seed: u64) -> LatentVector {
    LatentVector {
        values: (0..D).map(|i| fval(seed + i as u64) - 0.75).collect(),
    }
}

fn hv(seed: u64) -> Hypervector {
    let mut words = vec![0u64; 8192 / 64];
    let mut s = seed;
    for w in words.iter_mut() {
        s = s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        *w = z ^ (z >> 31);
    }
    Hypervector { dim: 8192, words }
}

fn digest(v: &[f32]) -> String {
    let sum: f64 = v.iter().map(|x| *x as f64).sum();
    let head: String = v[..8].iter().map(|x| format!("{:08x}", x.to_bits())).collect();
    format!("{:016x} {head}", sum.to_bits())
}

fn full(v: &[f32]) -> String {
    v.iter().map(|x| format!("{:08x}", x.to_bits())).collect()
}

fn main() {
    let mut core = HybridCore::new(0.5, 1.0);
    let hv0 = hv(4242);
    for step in 0..STEPS {
        let z_ctx = latent(100 + step as u64 * 7);
        let z_target = latent(9000 + step as u64 * 3);
        let z_patch_ctx = latent(20000 + step as u64);
        let z_patch_tgt = latent(30000 + step as u64);
        let (ew, ek, ep) = core.step(
            &z_ctx, &z_target, Some(&hv0),
            Some((&z_patch_ctx, &z_patch_tgt)),
            0.01, 0.01, 0.01,
        );
        println!(
            "step {step} {:08x} {:08x} {:08x} vicreg_steps {}",
            ew.to_bits(), ek.to_bits(), ep.to_bits(), core.vicreg_steps
        );
        if step == 24 {
            let dirs = vec![latent(50000), latent(50001), latent(50002)];
            core.consolidate(&dirs, 0.1);
            println!("consolidated 3");
        }
    }
    println!("last_vicreg total {:08x} cov_hat {:08x}", core.last_vicreg.total.to_bits(), core.last_vicreg.cov_hat.to_bits());
    println!("updates {} kan_updates {} vicreg_steps {}", core.updates, core.kan_updates, core.vicreg_steps);
    println!("w_local {}", digest(&core.w_local));
    println!("w_patch {}", digest(&core.w_patch));
    println!("p_owm {}", digest(&core.p_owm));
    println!("w_local_full {}", full(&core.w_local));
    println!("w_patch_full {}", full(&core.w_patch));
    println!("p_owm_full {}", full(&core.p_owm));
}
