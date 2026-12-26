# llm8-cuda

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Hand-written CUDA kernels and device wrapper for the llm8 trainer. `cudarc`
is used only as a CUDA driver + NVRTC binding (load context, compile source,
launch kernels). Every kernel is written here: no BLAS, no ML crates.

## 1. Summary

| Kernel | Purpose |
|---|---|
| `matmul` | Tiled f32 matrix multiply (`matmul_ex` supports transpose A/B) |
| `rmsnorm` | Block-reduction RMSNorm |
| `softmax` | Causal-masked softmax |
| `rope` | In-place rotary position embedding |
| `swiglu` | Fused SiLU-gated feed-forward |
| `adamw` | AdamW update step |
| `attention` | Causal attention forward and backward (d_q, d_k, d_v); `*_prefix` variants keep a bidirectional image block |
| `patchify` | Device-side patch split for the vision prefix |
| `gather_mixed`, `scatter_mixed`, `collect_prefix_rows` | Modality-prefix embedding gather/scatter and gradient routing |
| `ce_loss_sum_ign`, `ce_dlogits_ign` | Cross-entropy with an ignore mask for prefix and padding rows |

## 2. Verification

Every kernel is checked against a plain CPU oracle in `tests/`; the suite
skips cleanly when no CUDA device is present. The finite-difference gradient
gate checks attention backward (d_q, d_k and d_v) and the linear layer
(`dW = xᵀ@g`, `dx = g@Wᵀ`) on-device.

| Gate | Max abs diff vs CPU |
|---|---|
| `matmul` (tiled f32) | ≤ 3.8e-6 |
| `matmul_ex` (optional transpose A/B) | ≤ 2.4e-7 |
| `rmsnorm` (block reduction) | ≤ 7.2e-7 |
| `softmax` (causal mask) | ≤ 6e-8 |
| `rope` (in-place rotation) | ≤ 1.2e-7 |
| `swiglu` (fused silu·up) | ≤ 3e-8 |
| `adamw` (3 steps) | ≤ 3e-8 |
| `attention` forward (causal) | ≤ 6e-8 |
| `attention` backward | ≤ 0.07% vs FD |

## 3. Commands

```sh
make build      # cargo build --workspace
make test       # cargo test --workspace
make lint       # cargo fmt --all -- --check
make tag        # print this repo's pin tag (v1.0.0)
```

## 4. Consumption

```toml
cuda = { git = "https://github.com/LLM8-dev/llm8-cuda", tag = "v1.0.0" }
```

There is deliberately no CPU fallback in the runtime path: if no CUDA device
is present, the trainer's GPU mode errors instead of silently running ~100x
slower. Kernel launches are async; timing code calls `ctx.synchronize()`
before stopping the clock.

---

**Architecture & Design:** llm8 and its underlying concepts were designed by
[Hamid Jahanzad](https://www.linkedin.com/in/hamidjahanzad/).
