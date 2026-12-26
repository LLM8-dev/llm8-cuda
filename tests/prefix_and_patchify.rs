// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! VIS-5 / VIS-6 gates (`design/llm8-vision-design.md`):
//! - prefix-LM attention: rows before the prefix boundary attend to every
//!   prefix row, later rows stay causal, forward and backward vs CPU;
//! - device-side patchify: patch rows match the host patchify oracle.
//!
//! Skips cleanly when no CUDA device is present.

use cuda::kernels::{Attention, Support};
use cuda::{Device, GpuBuffer};

fn device() -> Option<Device> {
    match Device::new() {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// CPU prefix-LM attention oracle: row i attends to 0..=lim with
/// lim = n_img - 1 when i < n_img, else i.
fn cpu_prefix_attention(
    qkv: &[f32],
    seq: usize,
    t: usize,
    heads: usize,
    hd: usize,
    n_img: usize,
) -> Vec<f32> {
    let d = heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; seq * t * d];
    for s in 0..seq {
        for h in 0..heads {
            let base = h * hd;
            for i in 0..t {
                let lim = if n_img > 0 && i < n_img { n_img - 1 } else { i };
                let mut logits = vec![0.0f32; t];
                for j in 0..=lim {
                    let mut dot = 0.0;
                    for c in 0..hd {
                        dot += qkv[(s * t + i) * 3 * d + base + c]
                            * qkv[(s * t + j) * 3 * d + d + base + c];
                    }
                    logits[j] = dot * scale;
                }
                let mx = logits[..=lim]
                    .iter()
                    .cloned()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for j in 0..=lim {
                    logits[j] = (logits[j] - mx).exp();
                    sum += logits[j];
                }
                for c in 0..hd {
                    let mut acc = 0.0;
                    for j in 0..=lim {
                        acc += logits[j] / sum * qkv[(s * t + j) * 3 * d + 2 * d + base + c];
                    }
                    out[(s * t + i) * d + base + c] = acc;
                }
            }
        }
    }
    out
}

#[test]
fn prefix_attention_forward_matches_cpu() {
    let Some(mut dev) = device() else { return };
    let attn = Attention::new(&mut dev).expect("attn");
    let (seq, t, heads, hd) = (2usize, 6usize, 2usize, 4usize);
    let d = heads * hd;
    for n_img in [1usize, 2, 3, 6] {
        let qkv = det(seq * t * 3 * d, 300 + n_img as u64);
        let want = cpu_prefix_attention(&qkv, seq, t, heads, hd, n_img);
        let dqkv = GpuBuffer::from_slice(&dev, &qkv).unwrap();
        let got = attn
            .forward_prefix(&dev, &dqkv, seq, t, heads, hd, n_img)
            .unwrap()
            .to_vec(&dev)
            .unwrap();
        let diff = max_abs_diff(&got, &want);
        eprintln!("prefix attn n_img {n_img}: max abs diff {diff:.3e}");
        assert!(diff < 1e-5, "prefix attn n_img {n_img}: {diff:.3e}");
    }
}

#[test]
fn prefix_attention_backward_matches_cpu() {
    let Some(mut dev) = device() else { return };
    let attn = Attention::new(&mut dev).expect("attn");
    let (seq, t, heads, hd) = (1usize, 5usize, 2usize, 4usize);
    let d = heads * hd;
    let n_img = 2usize;
    let qkv = det(seq * t * 3 * d, 401);
    let g = det(seq * t * d, 402);

    // CPU analytic backward for the prefix mask.
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut want_dqkv = vec![0.0f32; seq * t * 3 * d];
    for s in 0..seq {
        for h in 0..heads {
            let base = h * hd;
            for i in 0..t {
                let lim = if i < n_img { n_img - 1 } else { i };
                let mut logits = vec![0.0f32; t];
                for j in 0..=lim {
                    let mut dot = 0.0;
                    for c in 0..hd {
                        dot += qkv[(s * t + i) * 3 * d + base + c]
                            * qkv[(s * t + j) * 3 * d + d + base + c];
                    }
                    logits[j] = dot * scale;
                }
                let mx = logits[..=lim]
                    .iter()
                    .cloned()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for j in 0..=lim {
                    logits[j] = (logits[j] - mx).exp();
                    sum += logits[j];
                }
                let p: Vec<f32> = (0..=lim).map(|j| logits[j] / sum).collect();
                let mut dsc = vec![0.0f32; t];
                for j in 0..=lim {
                    let mut acc = 0.0;
                    for c in 0..hd {
                        acc += g[(s * t + i) * d + base + c]
                            * qkv[(s * t + j) * 3 * d + 2 * d + base + c];
                    }
                    dsc[j] = acc;
                }
                let rowsum: f32 = (0..=lim).map(|j| p[j] * dsc[j]).sum();
                let dpre: Vec<f32> = (0..=lim).map(|j| p[j] * (dsc[j] - rowsum)).collect();
                for j in 0..=lim {
                    for c in 0..hd {
                        let qv = qkv[(s * t + i) * 3 * d + base + c];
                        let kv = qkv[(s * t + j) * 3 * d + d + base + c];
                        want_dqkv[(s * t + i) * 3 * d + base + c] += dpre[j] * kv * scale;
                        want_dqkv[(s * t + j) * 3 * d + d + base + c] += dpre[j] * qv * scale;
                        want_dqkv[(s * t + j) * 3 * d + 2 * d + base + c] +=
                            p[j] * g[(s * t + i) * d + base + c];
                    }
                }
            }
        }
    }

    let dqkv = GpuBuffer::from_slice(&dev, &qkv).unwrap();
    let dg = GpuBuffer::from_slice(&dev, &g).unwrap();
    let mut got = GpuBuffer::zeros(&dev, seq * t * 3 * d).unwrap();
    attn.backward_prefix(&dev, &dg, &dqkv, &mut got, seq, t, heads, hd, n_img)
        .unwrap();
    let gotv = got.to_vec(&dev).unwrap();
    let diff = max_abs_diff(&gotv, &want_dqkv);
    eprintln!("prefix attn backward: max abs diff {diff:.3e}");
    assert!(diff < 1e-5, "prefix attn backward: {diff:.3e}");
}

#[test]
fn device_patchify_matches_host_oracle() {
    let Some(mut dev) = device() else { return };
    let sup = Support::new(&mut dev).expect("support");
    // Exercise odd sizes: patch does not divide the patch_dim evenly into 4s.
    for (batch, h, w, c, patch) in [(2usize, 8, 8, 1, 4), (1, 4, 8, 3, 2), (2, 6, 9, 1, 3)] {
        let npix = h * w * c;
        let pixels: Vec<f32> = (0..batch * npix).map(|i| i as f32 * 0.25 - 2.0).collect();
        let dp = GpuBuffer::from_slice(&dev, &pixels).unwrap();
        let got = sup
            .patchify(&dev, &dp, batch, h, w, c, patch)
            .unwrap()
            .to_vec(&dev)
            .unwrap();

        let gw = w / patch;
        let gh = h / patch;
        let patch_dim = patch * patch * c;
        let mut want = Vec::with_capacity(batch * gh * gw * patch_dim);
        for b in 0..batch {
            let img = &pixels[b * npix..(b + 1) * npix];
            for py in 0..gh {
                for px in 0..gw {
                    for dy in 0..patch {
                        for dx in 0..patch {
                            let iy = py * patch + dy;
                            let ix = px * patch + dx;
                            for ch in 0..c {
                                want.push(img[(iy * w + ix) * c + ch]);
                            }
                        }
                    }
                }
            }
        }
        let diff = max_abs_diff(&got, &want);
        eprintln!("patchify {batch}x{h}x{w}x{c} p{patch}: max abs diff {diff:.3e}");
        assert_eq!(got.len(), want.len());
        assert!(diff < 1e-6, "patchify mismatch: {diff:.3e}");
    }
}
