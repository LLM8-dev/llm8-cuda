// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! Vision support kernels vs CPU oracles (`design/llm8-vision-design.md` §6.1):
//! gather_mixed, scatter_mixed, collect_prefix_rows, ce_loss_sum_ign and
//! ce_dlogits_ign. Skips cleanly when no CUDA device is present.

use cuda::kernels::Support;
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

#[test]
fn gather_and_collect_mixed_match_cpu() {
    let Some(mut dev) = device() else { return };
    let sup = Support::new(&mut dev).expect("support");
    let (n, dim, t, n_img) = (6usize, 4usize, 3usize, 1usize);
    let batch = n / t;
    let vocab = 8usize;
    let wte = det(vocab * dim, 11);
    let prefix = det(batch * n_img * dim, 12);
    let ids: Vec<i32> = vec![2, 5, 6, 1, 4, 7];
    let dx = det(n * dim, 13);

    let d_wte = GpuBuffer::from_slice(&dev, &wte).unwrap();
    let d_prefix = GpuBuffer::from_slice(&dev, &prefix).unwrap();
    let x = sup
        .gather_mixed(&dev, &d_wte, &ids, &d_prefix, n, dim, t, n_img)
        .unwrap();
    let got = x.to_vec(&dev).unwrap();

    // CPU oracle.
    let mut want = vec![0.0f32; n * dim];
    for row in 0..n {
        let pos = row % t;
        if pos < n_img {
            let src = (row / t) * n_img + pos;
            want[row * dim..(row + 1) * dim].copy_from_slice(&prefix[src * dim..(src + 1) * dim]);
        } else {
            let id = ids[row] as usize;
            want[row * dim..(row + 1) * dim].copy_from_slice(&wte[id * dim..(id + 1) * dim]);
        }
    }
    assert!(max_abs_diff(&got, &want) < 1e-6, "gather_mixed mismatch");

    // collect_prefix_rows gathers image rows into a contiguous buffer.
    let d_dx = GpuBuffer::from_slice(&dev, &dx).unwrap();
    let col = sup
        .collect_prefix_rows(&dev, &d_dx, n, dim, t, n_img)
        .unwrap();
    let got_col = col.to_vec(&dev).unwrap();
    let mut want_col = Vec::new();
    for row in 0..n {
        if row % t < n_img {
            want_col.extend_from_slice(&dx[row * dim..(row + 1) * dim]);
        }
    }
    assert_eq!(got_col.len(), want_col.len());
    assert!(max_abs_diff(&got_col, &want_col) < 1e-6, "collect mismatch");
}

#[test]
fn scatter_mixed_routes_text_rows_only() {
    let Some(mut dev) = device() else { return };
    let sup = Support::new(&mut dev).expect("support");
    let (n, dim, t, n_img) = (6usize, 4usize, 3usize, 1usize);
    let vocab = 8usize;
    let dx = det(n * dim, 21);
    let ids: Vec<i32> = vec![2, 5, 6, 1, 4, 7];

    let mut d_gw = GpuBuffer::zeros(&dev, vocab * dim).unwrap();
    let d_dx = GpuBuffer::from_slice(&dev, &dx).unwrap();
    sup.scatter_mixed(&dev, &d_dx, &ids, &mut d_gw, n, dim, t, n_img)
        .unwrap();
    let got = d_gw.to_vec(&dev).unwrap();

    let mut want = vec![0.0f32; vocab * dim];
    for row in 0..n {
        if row % t < n_img {
            continue;
        }
        let id = ids[row] as usize;
        for c in 0..dim {
            want[id * dim + c] += dx[row * dim + c];
        }
    }
    assert!(
        max_abs_diff(&got, &want) < 1e-5,
        "scatter_mixed mismatch: {}",
        max_abs_diff(&got, &want)
    );
}

#[test]
fn ce_ignore_kernels_match_cpu() {
    let Some(mut dev) = device() else { return };
    let sup = Support::new(&mut dev).expect("support");
    let (n, vocab) = (5usize, 7usize);
    let logits = det(n * vocab, 31);
    let targets: Vec<i32> = vec![-1, 2, -1, 5, 0];
    let inv_n = 1.0 / 3.0;

    let d_logits = GpuBuffer::from_slice(&dev, &logits).unwrap();
    let mut d_loss = GpuBuffer::zeros(&dev, 1).unwrap();
    sup.ce_loss_sum_ign(&dev, &d_logits, &targets, &mut d_loss, n, vocab)
        .unwrap();
    let got_loss = d_loss.to_vec(&dev).unwrap()[0];

    let mut d_dl = GpuBuffer::zeros(&dev, n * vocab).unwrap();
    sup.ce_dlogits_ign(&dev, &d_logits, &targets, &mut d_dl, n, vocab, inv_n)
        .unwrap();
    let got_dl = d_dl.to_vec(&dev).unwrap();

    // CPU oracle.
    let mut want_loss = 0.0f32;
    let mut want_dl = vec![0.0f32; n * vocab];
    for row in 0..n {
        let tgt = targets[row];
        if tgt < 0 {
            continue;
        }
        let lr = &logits[row * vocab..(row + 1) * vocab];
        let mx = lr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = lr.iter().map(|v| (v - mx).exp()).sum();
        let lse = sum.ln() + mx;
        want_loss += lse - lr[tgt as usize];
        for v in 0..vocab {
            let p = (lr[v] - lse).exp();
            let g = if v == tgt as usize { p - 1.0 } else { p };
            want_dl[row * vocab + v] = g * inv_n;
        }
    }
    assert!(
        (got_loss - want_loss).abs() < 1e-4,
        "ce_loss_sum_ign mismatch: {got_loss} vs {want_loss}"
    );
    assert!(
        max_abs_diff(&got_dl, &want_dl) < 1e-5,
        "ce_dlogits_ign mismatch: {}",
        max_abs_diff(&got_dl, &want_dl)
    );
}
