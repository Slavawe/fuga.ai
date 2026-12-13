// Эталон Стадии 5: kan_forward, vicreg_loss_and_grad, project_grad_row_owm.
// Запуск: cargo run --release --example hybrid_ops_ref > /tmp/hybrid_ops_ref.txt
// Входы детерминированы и заданы битами Float32 (splitmix64), без RNG.
use fuga::ai::vicreg::{project_grad_row_owm, vicreg_loss_and_grad, VicRegConfig};

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

// Мантисса в [0.5, 1.0): точное значение битов, одинаково в Rust и Python.
fn fval(i: u64) -> f32 {
    f32::from_bits(0x3f000000 | ((splitmix(i) >> 33) as u32 & 0x007fffff))
}

fn hexf(v: &[f32]) -> String {
    v.iter().map(|x| format!("{:08x}", x.to_bits())).collect()
}

// Точная копия FastKanLayer::forward (src/ai/vsa_jepa_kan.rs:83): тип приватный.
fn kan_forward(
    input: &[f32],
    weights: &[f32],
    in_features: usize,
    out_features: usize,
    degree: usize,
    output: &mut [f32],
    t_buf: &mut [f32],
) {
    let dg1 = degree + 1;
    let in_f = in_features.min(input.len());
    for i in 0..in_f {
        let x_norm = input[i].tanh();
        let base = i * dg1;
        t_buf[base] = 1.0;
        if degree > 0 {
            t_buf[base + 1] = x_norm;
        }
        for k in 1..degree {
            t_buf[base + k + 1] = 2.0 * x_norm * t_buf[base + k] - t_buf[base + k - 1];
        }
    }
    let out_f = out_features.min(output.len());
    for (o, out_o) in output[..out_f].iter_mut().enumerate() {
        let out_off = o * in_features * dg1;
        let mut sum = 0.0f32;
        for i in 0..in_f {
            let in_off = i * dg1;
            let w_off = out_off + in_off;
            for k in 0..dg1 {
                sum += weights[w_off + k] * t_buf[in_off + k];
            }
        }
        *out_o = sum;
    }
}

fn kan_case(name: &str, out_f: usize, in_f: usize, degree: usize) {
    let dg1 = degree + 1;
    let input: Vec<f32> = (0..in_f).map(|i| fval(100 + i as u64)).collect();
    let weights: Vec<f32> = (0..out_f * in_f * dg1).map(|i| fval(1000 + i as u64) * 0.01).collect();
    let mut output = vec![0.0f32; out_f];
    let mut t_buf = vec![0.0f32; in_f * dg1];
    kan_forward(&input, &weights, in_f, out_f, degree, &mut output, &mut t_buf);
    println!("kan {name} {}", hexf(&output));
    println!("kan {name} tbuf {}", hexf(&t_buf));
}

fn vicreg_case(name: &str, n: usize, d: usize) {
    let cfg = VicRegConfig::hybrid_latent();
    let z_hat: Vec<f32> = (0..n * d).map(|i| fval(50 + i as u64)).collect();
    let z_target: Vec<f32> = (0..n * d).map(|i| fval(70 + i as u64)).collect();
    let mut means = vec![0.0f32; d];
    let mut stds = vec![0.0f32; d];
    let mut cov = vec![0.0f32; d * d];
    let mut grad = vec![0.0f32; n * d];
    let br = vicreg_loss_and_grad(&z_hat, &z_target, n, d, &cfg, &mut means, &mut stds, &mut cov, &mut grad);
    println!(
        "vicreg {name} total {:08x} inv {:08x} var_hat {:08x} var_target {:08x} cov_hat {:08x} cov_target {:08x} mean_std {:08x}",
        br.total.to_bits(), br.inv.to_bits(), br.var_hat.to_bits(), br.var_target.to_bits(),
        br.cov_hat.to_bits(), br.cov_target.to_bits(), br.mean_std_hat.to_bits()
    );
    println!("vicreg {name} means {}", hexf(&means));
    println!("vicreg {name} stds {}", hexf(&stds));
    println!("vicreg {name} grad {}", hexf(&grad));
    // полный cov в hex (d = 768: 2.36 МБ) - сверка поэлементно по atol + rtol·|ref|
    println!("vicreg {name} cov {}", hexf(&cov));
}

fn proj_case(name: &str, d: usize) {
    let mut g: Vec<f32> = (0..d).map(|i| fval(30 + i as u64)).collect();
    let p: Vec<f32> = (0..d * d).map(|i| fval(300 + i as u64) * 0.001).collect();
    let mut tmp = vec![0.0f32; d];
    project_grad_row_owm(&mut g, &p, &mut tmp);
    println!("proj {name} {}", hexf(&g));
}

fn main() {
    kan_case("7x13", 7, 13, 4);
    kan_case("4x768", 4, 768, 4);
    vicreg_case("5x13", 5, 13);
    vicreg_case("16x768", 16, 768);
    proj_case("13", 13);
    proj_case("768", 768);
}
