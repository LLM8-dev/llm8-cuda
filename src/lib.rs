// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! Hand-written CUDA kernels for the Path-2 trainer.
//!
//! `cudarc` is used only as a CUDA driver + NVRTC binding (load context, compile
//! source, launch kernels). Every kernel is written here; no BLAS, no ML crates.

pub mod device;
pub mod kernels;

pub use device::{Device, GpuBuffer};
