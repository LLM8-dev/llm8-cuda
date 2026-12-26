// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! GPU gradient proof using only verified kernels.
//!
//! A linear layer `y = x @ W` with a fixed linear loss `L = sum(y * g)`:
//!   dL/dW = x^T @ g
//!   dL/dx = g @ W^T
//!
//! Both are `matmul_ex` calls. We check the analytic gradients against finite
//! differences computed **on GPU**, which is the same discipline used to find
//! the three CPU gradient bugs - now applied to the device path.

use cuda::{Device, GpuBuffer};

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

#[test]
fn linear_layer_gradients_match_fd_on_gpu() {
    let mut dev = match Device::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let mm = cuda::kernels::MatmulEx::new(&mut dev).expect("matmul_ex");

    let (rows, in_f, out_f) = (8usize, 16usize, 12usize);
    let x = det(rows * in_f, 101);
    let w = det(in_f * out_f, 103);
    let g = det(rows * out_f, 107); // dL/dy, fixed

    let dx = GpuBuffer::from_slice(&dev, &x).unwrap();
    let dw = GpuBuffer::from_slice(&dev, &w).unwrap();
    let dg = GpuBuffer::from_slice(&dev, &g).unwrap();

    // forward: y = x @ W  -> [rows, out_f]
    let y = mm
        .forward(&dev, &dx, &dw, rows, in_f, out_f, false, false)
        .unwrap();
    // loss = sum(y * g) in host (cheap, avoids an extra kernel)
    let (yv, gv) = (y.to_vec(&dev).unwrap(), g);
    let loss: f32 = yv.iter().zip(gv.iter()).map(|(a, b)| a * b).sum();

    // analytic dW = x^T @ g   (x^T is [in_f, rows]) -> [in_f, out_f]
    let dw_analytic = mm
        .forward(&dev, &dx, &dg, in_f, rows, out_f, true, false)
        .unwrap()
        .to_vec(&dev)
        .unwrap();
    // analytic dx = g @ W^T   (W^T is [out_f, in_f]) -> [rows, in_f]
    let dx_analytic = mm
        .forward(&dev, &dg, &dw, rows, out_f, in_f, false, true)
        .unwrap()
        .to_vec(&dev)
        .unwrap();

    // FD on a few W entries (on GPU: perturb host, re-upload, recompute y)
    let eps = 1e-2f32;
    let mut worst = 0.0f32;
    for &idx in &[0usize, 5, 37, 90] {
        let mut wp = w.clone();
        wp[idx] += eps;
        let mut wm = w.clone();
        wm[idx] -= eps;

        let loss_of = |wv: &Vec<f32>| -> f32 {
            let mut b = GpuBuffer::zeros(&dev, in_f * out_f).unwrap();
            b.upload(&dev, wv).unwrap();
            let yy = mm
                .forward(&dev, &dx, &b, rows, in_f, out_f, false, false)
                .unwrap();
            let yv = yy.to_vec(&dev).unwrap();
            yv.iter().zip(gv.iter()).map(|(a, b)| a * b).sum()
        };
        let fd = (loss_of(&wp) - loss_of(&wm)) / (2.0 * eps);
        let ana = dw_analytic[idx];
        let rel = (fd - ana).abs() / fd.abs().max(ana.abs()).max(1e-8);
        eprintln!("dW[{idx}]: fd {fd:+.6} ana {ana:+.6} rel {rel:.4}");
        worst = worst.max(rel);
    }

    // FD on a few x entries -> check dx
    for &idx in &[0usize, 11, 60] {
        let mut xp = x.clone();
        xp[idx] += eps;
        let mut xm = x.clone();
        xm[idx] -= eps;
        let loss_of = |xv: &Vec<f32>| -> f32 {
            let mut b = GpuBuffer::zeros(&dev, rows * in_f).unwrap();
            b.upload(&dev, xv).unwrap();
            let yy = mm
                .forward(&dev, &b, &dw, rows, in_f, out_f, false, false)
                .unwrap();
            let yv = yy.to_vec(&dev).unwrap();
            yv.iter().zip(gv.iter()).map(|(a, b)| a * b).sum()
        };
        let fd = (loss_of(&xp) - loss_of(&xm)) / (2.0 * eps);
        let ana = dx_analytic[idx];
        let rel = (fd - ana).abs() / fd.abs().max(ana.abs()).max(1e-8);
        eprintln!("dx[{idx}]: fd {fd:+.6} ana {ana:+.6} rel {rel:.4}");
        worst = worst.max(rel);
    }

    eprintln!("linear layer: loss {loss:.4}, worst grad rel {worst:.4}");
    assert!(worst < 5e-3, "GPU gradients mismatch: worst rel {worst:.4}");
}

/// Full causal-attention forward + backward against CPU and finite differences.
/// This is the kernel that had the MISSING d_v bug on CPU - so we check d_v
/// explicitly against FD, not just d_q/d_k.
#[test]
fn attention_forward_backward_matches_cpu_and_fd() {
    let mut dev = match Device::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let attn = cuda::kernels::Attention::new(&mut dev).expect("attn");

    let (seq, t, heads, hd) = (1usize, 5usize, 2usize, 4usize);
    let d = heads * hd;
    let qkv = det(seq * t * 3 * d, 211);

    // ---- CPU forward ----
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut want = vec![0.0f32; seq * t * d];
    for s in 0..seq {
        for h in 0..heads {
            let base = h * hd;
            for i in 0..t {
                let mut logits = vec![0.0f32; t];
                for j in 0..=i {
                    let mut dot = 0.0;
                    for c in 0..hd {
                        dot += qkv[(s * t + i) * 3 * d + base + c]
                            * qkv[(s * t + j) * 3 * d + d + base + c];
                    }
                    logits[j] = dot * scale;
                }
                let mx = logits[..=i]
                    .iter()
                    .cloned()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for j in 0..=i {
                    logits[j] = (logits[j] - mx).exp();
                    sum += logits[j];
                }
                for c in 0..hd {
                    let mut acc = 0.0;
                    for j in 0..=i {
                        acc += logits[j] / sum * qkv[(s * t + j) * 3 * d + 2 * d + base + c];
                    }
                    want[(s * t + i) * d + base + c] = acc;
                }
            }
        }
    }

    let dqkv = GpuBuffer::from_slice(&dev, &qkv).unwrap();
    let got = attn.forward(&dev, &dqkv, seq, t, heads, hd).unwrap();
    let gotv = got.to_vec(&dev).unwrap();
    let dmax = gotv
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("attn forward: max abs diff {dmax:.3e}");
    assert!(dmax < 1e-5, "attn forward: {dmax:.3e}");

    // ---- backward vs FD (loss = sum(attn * g)) ----
    let g = det(seq * t * d, 223);
    // analytic d_qkv
    let mut d_qkv = GpuBuffer::zeros(&dev, seq * t * 3 * d).unwrap();
    let dattn = GpuBuffer::from_slice(&dev, &g).unwrap();
    attn.backward(
        &dev,
        &dattn,
        &dqkv_ref(&dev, &qkv),
        &mut d_qkv,
        seq,
        t,
        heads,
        hd,
    )
    .unwrap();
    let ana = d_qkv.to_vec(&dev).unwrap();

    use cuda::GpuBuffer as GB;
    fn dqkv_ref(dev: &Device, qkv: &[f32]) -> GB {
        GB::from_slice(dev, qkv).unwrap()
    }

    // FD on a spread of qkv entries, covering q, k AND v regions
    let eps = 1e-2f32;
    let mut worst = 0.0f32;
    let mut labels: Vec<(usize, &str)> = Vec::new();
    for &idx in &[0usize, 9] {
        labels.push((idx, "q")); // q region
    }
    for &idx in &[d, d + 9] {
        labels.push((idx, "k")); // k region
    }
    for &idx in &[2 * d, 2 * d + 9] {
        labels.push((idx, "v")); // v region <-- the bug that shipped on CPU
    }

    for (idx, which) in labels {
        let loss_of = |vals: &Vec<f32>| -> f32 {
            let b = GB::from_slice(&dev, vals).unwrap();
            let a = attn.forward(&dev, &b, seq, t, heads, hd).unwrap();
            let av = a.to_vec(&dev).unwrap();
            av.iter().zip(g.iter()).map(|(x, y)| x * y).sum()
        };
        let mut p = qkv.clone();
        p[idx] += eps;
        let mut m = qkv.clone();
        m[idx] -= eps;
        let fd = (loss_of(&p) - loss_of(&m)) / (2.0 * eps);
        let a = ana[idx];
        let rel = (fd - a).abs() / fd.abs().max(a.abs()).max(1e-8);
        eprintln!("d_qkv[{idx}] ({which}): fd {fd:+.5} ana {a:+.5} rel {rel:.4}");
        worst = worst.max(rel);
    }
    eprintln!("attn backward: worst rel {worst:.4}");
    assert!(worst < 2e-2, "attn backward mismatch: worst rel {worst:.4}");
}
