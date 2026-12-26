// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! GPU kernels must match a plain CPU reference. This is the gate that keeps
//! the CUDA path honest — same discipline as the finite-difference gradcheck.

use cuda::{Device, GpuBuffer};

/// Naive CPU matmul, the oracle.
fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
    c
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
fn matmul_matches_cpu() {
    let mut dev = match Device::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    eprintln!(
        "device: {} ({} MiB free)",
        dev.name(),
        dev.mem_info().1 / 1024 / 1024
    );

    let mm = cuda::kernels::Matmul::new(&mut dev).expect("matmul kernel");

    // Sizes that exercise partial tiles: not multiples of 16.
    for (m, k, n) in [
        (1, 1, 1),
        (4, 3, 5),
        (16, 16, 16),
        (17, 33, 19),
        (64, 64, 64),
    ] {
        let a = det(m * k, 11);
        let b = det(k * n, 29);
        let want = cpu_matmul(&a, &b, m, k, n);

        let da = GpuBuffer::from_slice(&dev, &a).expect("upload a");
        let db = GpuBuffer::from_slice(&dev, &b).expect("upload b");
        let dc = mm.forward(&dev, &da, &db, m, k, n).expect("launch");
        let got = dc.to_vec(&dev).expect("download c");

        let diff = max_abs_diff(&got, &want);
        eprintln!("matmul {m}x{k} @ {k}x{n}: max abs diff {diff:.3e}");
        assert!(diff < 1e-4, "matmul {m}x{k}@{k}x{n} mismatch: {diff:.3e}");
    }
}
#[test]
fn rmsnorm_matches_cpu() {
    let mut dev = match Device::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let rms = cuda::kernels::RmsNorm::new(&mut dev).expect("rmsnorm kernel");
    let eps = 1e-5f32;

    for (rows, dim) in [(1, 4), (3, 8), (5, 33), (16, 64), (64, 256)] {
        let x = det(rows * dim, 5);
        let g = det(dim, 9);

        // CPU oracle, same formula as Model::rmsnorm_row.
        let mut want = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ss: f32 = row.iter().map(|v| v * v).sum();
            let inv = 1.0 / ((ss / dim as f32 + eps).sqrt());
            for c in 0..dim {
                want[r * dim + c] = row[c] * inv * g[c];
            }
        }

        let dx = GpuBuffer::from_slice(&dev, &x).unwrap();
        let dg = GpuBuffer::from_slice(&dev, &g).unwrap();
        let dout = rms.forward(&dev, &dx, &dg, rows, dim, eps).unwrap();
        let got = dout.to_vec(&dev).unwrap();

        let diff = max_abs_diff(&got, &want);
        eprintln!("rmsnorm {rows}x{dim}: max abs diff {diff:.3e}");
        assert!(diff < 1e-4, "rmsnorm {rows}x{dim} mismatch: {diff:.3e}");
    }
}
