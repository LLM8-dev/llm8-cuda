// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! Device handle and RAII buffer wrapper.
//!
//! Deliberately thin: the context is created once, kernels are compiled from
//! source with NVRTC and cached by name, and `GpuBuffer<T>` owns one
//! `CudaSlice<T>`. All arithmetic lives in real CUDA kernels (see `kernels`).

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchArgs};
use cudarc::nvrtc::Ptx;

/// Owning handle to the CUDA context + default stream + compiled kernels.
pub struct Device {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    modules: HashMap<&'static str, Arc<cudarc::driver::CudaModule>>,
}

impl Device {
    /// Open device 0. Fails loudly if no CUDA device is present — there is
    /// deliberately no silent CPU fallback, since a 100x slowdown that looks
    /// like success is worse than an error.
    pub fn new() -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e:?}"))?;
        let stream = ctx.default_stream();
        Ok(Self {
            ctx,
            stream,
            modules: HashMap::new(),
        })
    }

    pub fn name(&self) -> String {
        self.ctx.name().unwrap_or_else(|_| "unknown".into())
    }

    pub fn total_mem(&self) -> usize {
        self.ctx.total_mem().unwrap_or(0)
    }

    pub fn mem_info(&self) -> (usize, usize) {
        self.ctx.mem_get_info().unwrap_or((0, 0))
    }

    /// Compile a CUDA C source string to PTX and cache the module under `key`.
    /// Each module should hold one entry point family (matmul, norm, …).
    pub fn module(&mut self, key: &'static str, src: &str) -> Result<(), String> {
        if self.modules.contains_key(key) {
            return Ok(());
        }
        let ptx: Ptx =
            cudarc::nvrtc::compile_ptx(src).map_err(|e| format!("nvrtc compile {key}: {e:?}"))?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|e| format!("load module {key}: {e:?}"))?;
        self.modules.insert(key, module);
        Ok(())
    }

    pub fn function(&self, key: &str, fname: &str) -> Result<CudaFunction, String> {
        let module = self
            .modules
            .get(key)
            .ok_or_else(|| format!("module {key} not loaded"))?;
        module
            .load_function(fname)
            .map_err(|e| format!("load function {fname}: {e:?}"))
    }
}

/// Typed device buffer.
pub struct GpuBuffer {
    buf: CudaSlice<f32>,
    len: usize,
}

impl GpuBuffer {
    pub fn zeros(dev: &Device, len: usize) -> Result<Self, String> {
        let buf = dev
            .stream
            .alloc_zeros::<f32>(len)
            .map_err(|e| format!("alloc_zeros({len}): {e:?}"))?;
        Ok(Self { buf, len })
    }

    pub fn from_slice(dev: &Device, data: &[f32]) -> Result<Self, String> {
        let buf = dev
            .stream
            .clone_htod(data)
            .map_err(|e| format!("clone_htod({} elems): {e:?}", data.len()))?;
        Ok(Self {
            buf,
            len: data.len(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copy to host (synchronizes).
    pub fn to_vec(&self, dev: &Device) -> Result<Vec<f32>, String> {
        dev.stream
            .clone_dtoh(&self.buf)
            .map_err(|e| format!("clone_dtoh: {e:?}"))
    }

    /// Overwrite an existing device buffer from host data (must match length).
    pub fn upload(&mut self, dev: &Device, data: &[f32]) -> Result<(), String> {
        assert_eq!(data.len(), self.len, "upload length mismatch");
        dev.stream
            .memcpy_htod(data, &mut self.buf)
            .map_err(|e| format!("memcpy_htod: {e:?}"))
    }

    pub(crate) fn slice(&self) -> &CudaSlice<f32> {
        &self.buf
    }

    pub(crate) fn slice_mut(&mut self) -> &mut CudaSlice<f32> {
        &mut self.buf
    }
}

/// Convenience: launch a kernel with a flat slice of operand pointers.
///
/// `LaunchArgs` in cudarc is a builder over a fixed arity of arguments, so each
/// kernel launcher below spells out its own launch. This helper exists only for
/// the common grid/block computation.
pub(crate) fn grid_for(total: usize, block: u32) -> u32 {
    ((total as u32).div_ceil(block)).max(1)
}

// Keep the import used even when a build has no launchers yet.
#[allow(dead_code)]
fn _launch_type_hint(_: LaunchArgs<'_>) {}
