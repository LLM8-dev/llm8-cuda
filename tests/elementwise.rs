// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! CPU-oracle tests for the element-wise / reduction kernels.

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn device() -> Option<Device> {
    match Device::new() {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

#[test]
fn softmax_matches_cpu() {
    let Some(mut dev) = device() else { return };
    let sm = cuda::kernels::Softmax::new(&mut dev).expect("softmax");
    for (rows, cols) in [(1, 1), (4, 4), (7, 9), (32, 64)] {
        let scores = det(rows * cols, 13);
        let mut want = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let limit = (r + 1).min(cols);
            let row = &scores[r * cols..r * cols + limit];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for j in 0..limit {
                want[r * cols + j] = exps[j] / sum;
            }
            for j in limit..cols {
                want[r * cols + j] = 0.0;
            }
        }
        let ds = GpuBuffer::from_slice(&dev, &scores).unwrap();
        let dp = sm.forward(&dev, &ds, rows, cols).unwrap();
        let got = dp.to_vec(&dev).unwrap();
        let d = max_abs_diff(&got, &want);
        eprintln!("softmax {rows}x{cols}: max abs diff {d:.3e}");
        assert!(d < 1e-5, "softmax {rows}x{cols}: {d:.3e}");
    }
}

#[test]
fn rope_matches_cpu() {
    let Some(mut dev) = device() else { return };
    let rope = cuda::kernels::Rope::new(&mut dev).expect("rope");
    let (rows, heads, hd, max_seq) = (6, 2, 8, 16);
    assert_eq!(rows, max_seq.min(rows)); // rows used as positions here
    let x = det(rows * heads * hd, 17);
    let mut want = x.clone();
    let half = hd / 2;
    for pos in 0..rows {
        for h in 0..heads {
            let base = (pos * heads + h) * hd;
            for i in 0..half {
                let freq = 1.0f32 / 10000f32.powf(i as f32 / half as f32);
                let a = pos as f32 * freq;
                let (c, s) = (a.cos(), a.sin());
                let (x0, x1) = (want[base + 2 * i], want[base + 2 * i + 1]);
                want[base + 2 * i] = x0 * c - x1 * s;
                want[base + 2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
    let mut dx = GpuBuffer::from_slice(&dev, &x).unwrap();
    rope.forward_inplace(&dev, &mut dx, rows, heads, hd, max_seq)
        .unwrap();
    let got = dx.to_vec(&dev).unwrap();
    let d = max_abs_diff(&got, &want);
    eprintln!("rope {rows}x{heads}x{hd}: max abs diff {d:.3e}");
    assert!(d < 1e-5, "rope: {d:.3e}");
}

#[test]
fn swiglu_matches_cpu() {
    let Some(mut dev) = device() else { return };
    let sg = cuda::kernels::SwiGlu::new(&mut dev).expect("swiglu");
    let n = 1000;
    let gate = det(n, 19);
    let up = det(n, 23);
    let want: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let dg = GpuBuffer::from_slice(&dev, &gate).unwrap();
    let du = GpuBuffer::from_slice(&dev, &up).unwrap();
    let dout = sg.forward(&dev, &dg, &du).unwrap();
    let got = dout.to_vec(&dev).unwrap();
    let d = max_abs_diff(&got, &want);
    eprintln!("swiglu {n}: max abs diff {d:.3e}");
    assert!(d < 1e-5, "swiglu: {d:.3e}");
}

#[test]
fn adamw_matches_cpu() {
    let Some(mut dev) = device() else { return };
    let aw = cuda::kernels::AdamW::new(&mut dev).expect("adamw");
    let n = 500;
    let p0 = det(n, 29);
    let grad = det(n, 31);
    let (lr, b1, b2, eps, wd) = (1e-3f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);

    // CPU reference, 3 steps
    let mut wp = p0.clone();
    let mut wm = vec![0.0f32; n];
    let mut wv = vec![0.0f32; n];
    let (mut gp, mut gm, mut gv) = (
        GpuBuffer::from_slice(&dev, &p0).unwrap(),
        GpuBuffer::zeros(&dev, n).unwrap(),
        GpuBuffer::zeros(&dev, n).unwrap(),
    );
    let dg = GpuBuffer::from_slice(&dev, &grad).unwrap();

    for step in 1..=3u32 {
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        for i in 0..n {
            let g = grad[i];
            wm[i] = b1 * wm[i] + (1.0 - b1) * g;
            wv[i] = b2 * wv[i] + (1.0 - b2) * g * g;
            let mh = wm[i] / bc1;
            let vh = wv[i] / bc2;
            wp[i] -= lr * (mh / (vh.sqrt() + eps) + wd * wp[i]);
        }
        aw.step(
            &dev, &mut gp, &dg, &mut gm, &mut gv, lr, b1, b2, eps, wd, bc1, bc2,
        )
        .unwrap();
    }
    let got = gp.to_vec(&dev).unwrap();
    let d = max_abs_diff(&got, &wp);
    eprintln!("adamw 3 steps: max abs diff {d:.3e}");
    assert!(d < 1e-6, "adamw: {d:.3e}");
}

#[test]
fn matmul_ex_transpose_matches_cpu() {
    let Some(mut dev) = device() else { return };
    let mm = cuda::kernels::MatmulEx::new(&mut dev).expect("matmul_ex");

    // (m, k, n, ta, tb)
    let cases = [
        (2usize, 3usize, 4usize, false, false),
        (2, 3, 4, true, false), // A stored [k,m]
        (2, 3, 4, false, true), // B stored [n,k]
        (5, 7, 3, true, true),
    ];
    for (m, k, n, ta, tb) in cases {
        let a = det(m * k, 37);
        let b = det(k * n, 41);
        // CPU: build logical A[m,k], B[k,n]
        let la = |i: usize, p: usize| if ta { a[p * m + i] } else { a[i * k + p] };
        let lb = |p: usize, j: usize| if tb { b[j * k + p] } else { b[p * n + j] };
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += la(i, p) * lb(p, j);
                }
                want[i * n + j] = acc;
            }
        }
        let da = GpuBuffer::from_slice(&dev, &a).unwrap();
        let db = GpuBuffer::from_slice(&dev, &b).unwrap();
        let dc = mm.forward(&dev, &da, &db, m, k, n, ta, tb).unwrap();
        let got = dc.to_vec(&dev).unwrap();
        let d = max_abs_diff(&got, &want);
        eprintln!("matmul_ex {m}x{k}@{k}x{n} ta={ta} tb={tb}: max abs diff {d:.3e}");
        assert!(d < 1e-5, "matmul_ex ta={ta} tb={tb}: {d:.3e}");
    }
}
