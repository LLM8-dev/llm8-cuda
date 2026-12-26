// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! Timing: GPU matmul vs the same CPU matmul, at model-relevant sizes.
//! Run with: cargo test -p cuda --release --test bench_matmul -- --nocapture

use cuda::{Device, GpuBuffer};
use std::time::Instant;

fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let brow = &b[p * n..(p + 1) * n];
            let crow = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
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

#[test]
fn bench_gpu_vs_cpu() {
    let mut dev = match Device::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU benchmark: {e}");
            return;
        }
    };
    let mm = cuda::kernels::Matmul::new(&mut dev).expect("kernel");

    // Transformer-relevant shapes (batch*seq rows, dim cols).
    let shapes = [
        (256, 256, 256),
        (512, 256, 768),
        (512, 768, 256),
        (1024, 256, 256),
    ];

    for (m, k, n) in shapes {
        let a = det(m * k, 3);
        let b = det(k * n, 7);

        // CPU
        let t = Instant::now();
        let cpu = cpu_matmul(&a, &b, m, k, n);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        // GPU: warm up once, then time. Kernel launches are ASYNC, so we must
        // synchronize before stopping the clock or we only measure the launch.
        let da = GpuBuffer::from_slice(&dev, &a).unwrap();
        let db = GpuBuffer::from_slice(&dev, &b).unwrap();
        let _ = mm.forward(&dev, &da, &db, m, k, n).unwrap();
        dev.ctx.synchronize().unwrap();

        let reps = 20;
        let t = Instant::now();
        let mut dc = None;
        for _ in 0..reps {
            dc = Some(mm.forward(&dev, &da, &db, m, k, n).unwrap());
        }
        dev.ctx.synchronize().unwrap();
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;

        let got = dc.unwrap().to_vec(&dev).unwrap();
        let maxd = got
            .iter()
            .zip(cpu.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);

        let gflops = 2.0 * (m * k * n) as f64 / (gpu_ms / 1000.0) / 1e9;
        let _ = maxd;
        eprintln!(
            "{m:>4}x{k:<4} @ {k:<4}x{n:<4}: cpu {cpu_ms:8.2} ms | gpu {gpu_ms:8.3} ms | \
             speedup {:6.1}x | {gflops:6.1} GFLOP/s | maxdiff {:.1e}",
            cpu_ms / gpu_ms,
            maxd
        );
    }
}
