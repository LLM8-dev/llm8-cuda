// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the LLM8:CUDA
// SPDX-License-Identifier: Apache-2.0

//! CUDA kernels, written by hand. Each kernel has a Rust launcher and a CPU
//! reference in the test suite so correctness is proven, not assumed.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::device::{grid_for, Device, GpuBuffer};

/// CUDA source for the tiled f32 matmul: C[m,n] = A[m,k] @ B[k,n].
///
/// Simple shared-memory tiling (16x16). fp32, so no tensor-core path; this is
/// the honest "from scratch" kernel. A tensor-core version would be a separate
/// kernel with `mma.sync` and TF32 inputs.
pub const MATMUL_SRC: &str = r#"
#define TILE 16
extern "C" __global__ void matmul(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m, int k, int n)
{
    __shared__ float as[TILE][TILE];
    __shared__ float bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int t = 0; t < (k + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        as[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        bs[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < TILE; ++i) {
            acc += as[threadIdx.y][i] * bs[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}
"#;

pub struct Matmul {
    func: cudarc::driver::CudaFunction,
}

impl Matmul {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("matmul", MATMUL_SRC)?;
        let func = dev.function("matmul", "matmul")?;
        Ok(Self { func })
    }

    /// C[m,n] = A[m,k] @ B[k,n]. Returns a new device buffer for C.
    pub fn forward(
        &self,
        dev: &Device,
        a: &GpuBuffer,
        b: &GpuBuffer,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<GpuBuffer, String> {
        assert_eq!(a.len(), m * k, "matmul: A shape");
        assert_eq!(b.len(), k * n, "matmul: B shape");
        let mut c = GpuBuffer::zeros(dev, m * n)?;

        let cfg = LaunchConfig {
            grid_dim: (grid_for(n, 16), grid_for(m, 16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };

        // Kernel scalar args are passed by reference; they must outlive the
        // launch call, so bind them to named locals.
        let (mi, ki, ni) = (m as i32, k as i32, n as i32);
        let mut launch = dev.stream.launch_builder(&self.func);
        launch.arg(a.slice()).arg(b.slice()).arg(c.slice_mut());
        launch.arg(&mi).arg(&ki).arg(&ni);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("matmul launch: {e:?}"))?;
        }
        Ok(c)
    }
}

/// CUDA source for RMSNorm over rows of a [rows, dim] tensor.
///
/// One block per row; each thread strides over the row to accumulate the sum of
/// squares, then the block cooperatively normalizes and scales by `g`.
pub const RMSNORM_SRC: &str = r#"
extern "C" __global__ void rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ g,
    float* __restrict__ out,
    int rows, int dim, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* xr = x + (long)row * dim;
    float* orow = out + (long)row * dim;

    // sum of squares, strided across the block
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }

    // block reduce
    __shared__ float red[256];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float mean_sq = red[0] / (float)dim;
    float inv = rsqrtf(mean_sq + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv * g[i];
    }
}
"#;

pub struct RmsNorm {
    func: cudarc::driver::CudaFunction,
}

impl RmsNorm {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("rmsnorm", RMSNORM_SRC)?;
        let func = dev.function("rmsnorm", "rmsnorm")?;
        Ok(Self { func })
    }

    /// out[i,j] = x[i,j] * inv_rms(x[i]) * g[j]
    pub fn forward(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        g: &GpuBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<GpuBuffer, String> {
        assert_eq!(x.len(), rows * dim, "rmsnorm: x shape");
        assert_eq!(g.len(), dim, "rmsnorm: g shape");
        let mut out = GpuBuffer::zeros(dev, rows * dim)?;

        let block = 256u32.min(dim.next_power_of_two() as u32).max(1);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, di) = (rows as i32, dim as i32);
        let mut launch = dev.stream.launch_builder(&self.func);
        launch.arg(x.slice()).arg(g.slice()).arg(out.slice_mut());
        launch.arg(&ri).arg(&di).arg(&eps);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("rmsnorm launch: {e:?}"))?;
        }
        Ok(out)
    }
}

/// Causal softmax over the last dim of [rows, cols], masking j>i per row.
/// In training we softmax over `cols` positions starting at row index `off`.
pub const SOFTMAX_SRC: &str = r#"
extern "C" __global__ void softmax_causal(
    const float* __restrict__ scores,
    float* __restrict__ probs,
    int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* sr = scores + (long)row * cols;
    float* pr = probs + (long)row * cols;

    // max over j <= row (causal)
    float mx = -3.402823466e38f; // -FLT_MAX (INFINITY needs math.h in NVRTC)
    for (int j = threadIdx.x; j <= row && j < cols; j += blockDim.x) {
        mx = fmaxf(mx, sr[j]);
    }
    __shared__ float red[256];
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];

    float sum = 0.0f;
    for (int j = threadIdx.x; j <= row && j < cols; j += blockDim.x) {
        float e = expf(sr[j] - mx);
        pr[j] = e;
        sum += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = 1.0f / red[0];

    for (int j = threadIdx.x; j <= row && j < cols; j += blockDim.x) {
        pr[j] *= inv;
    }
    // zero masked-out entries
    for (int j = row + 1 + threadIdx.x; j < cols; j += blockDim.x) {
        pr[j] = 0.0f;
    }
}
"#;

pub struct Softmax {
    func: cudarc::driver::CudaFunction,
}

impl Softmax {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("softmax", SOFTMAX_SRC)?;
        let func = dev.function("softmax", "softmax_causal")?;
        Ok(Self { func })
    }

    pub fn forward(
        &self,
        dev: &Device,
        scores: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer, String> {
        assert_eq!(scores.len(), rows * cols, "softmax: shape");
        let mut probs = GpuBuffer::zeros(dev, rows * cols)?;
        let block = 256u32.min(cols.next_power_of_two() as u32);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, ci) = (rows as i32, cols as i32);
        let mut launch = dev.stream.launch_builder(&self.func);
        launch.arg(scores.slice()).arg(probs.slice_mut());
        launch.arg(&ri).arg(&ci);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("softmax launch: {e:?}"))?;
        }
        Ok(probs)
    }
}

/// RoPE applied in place to a [rows, heads, head_dim] view of Q or K.
pub const ROPE_SRC: &str = r#"
// RoPE over the interleaved qkv layout [rows, 3D]:
//   q at [r*3D + base], k at [r*3D + D + base], v untouched.
// `pos` for row r is r % max_seq (rows are laid out seq-major, pos-minor).
extern "C" __global__ void rope_qkv(
    float* __restrict__ qkv,
    int rows, int heads, int hd, int max_seq)
{
    int D = heads * hd;
    int half = hd / 2;
    int total = rows * heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int pair = idx % half;
    int t = idx / half;
    int head = t % heads;
    int row = t / heads;
    int pos = row % max_seq;
    int base = head * hd;

    float freq = 1.0f / powf(10000.0f, (float)pair / (float)half);
    float a = (float)pos * freq;
    float c = cosf(a), s = sinf(a);

    float* q = qkv + (long)row * 3 * D + base;
    float q0 = q[2 * pair], q1 = q[2 * pair + 1];
    q[2 * pair]     = q0 * c - q1 * s;
    q[2 * pair + 1] = q0 * s + q1 * c;

    float* k = q + D;
    float k0 = k[2 * pair], k1 = k[2 * pair + 1];
    k[2 * pair]     = k0 * c - k1 * s;
    k[2 * pair + 1] = k0 * s + k1 * c;
}

extern "C" __global__ void rope_qkv_inv(
    float* __restrict__ qkv,
    int rows, int heads, int hd, int max_seq)
{
    int D = heads * hd;
    int half = hd / 2;
    int total = rows * heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int pair = idx % half;
    int t = idx / half;
    int head = t % heads;
    int row = t / heads;
    int pos = row % max_seq;
    int base = head * hd;

    float freq = 1.0f / powf(10000.0f, (float)pair / (float)half);
    float a = (float)pos * freq;
    float c = cosf(a), s = -sinf(a);   // inverse rotation

    float* q = qkv + (long)row * 3 * D + base;
    float q0 = q[2 * pair], q1 = q[2 * pair + 1];
    q[2 * pair]     = q0 * c - q1 * s;
    q[2 * pair + 1] = q0 * s + q1 * c;

    float* k = q + D;
    float k0 = k[2 * pair], k1 = k[2 * pair + 1];
    k[2 * pair]     = k0 * c - k1 * s;
    k[2 * pair + 1] = k0 * s + k1 * c;
}

extern "C" __global__ void rope(
    float* __restrict__ x,
    int rows, int heads, int head_dim, int max_seq)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = head_dim / 2;
    // one thread per (row, head, pair)
    int total = rows * heads * half;
    if (idx >= total) return;

    int pair = idx % half;
    int t = idx / half;
    int head = t % heads;
    int pos = (t / heads) % max_seq;

    float freq = 1.0f / powf(10000.0f, (float)pair / (float)half);
    float a = (float)pos * freq;
    float c = cosf(a), s = sinf(a);

    float* base = x + ((long)(t / heads) * heads + head) * head_dim;
    float x0 = base[2 * pair];
    float x1 = base[2 * pair + 1];
    base[2 * pair]     = x0 * c - x1 * s;
    base[2 * pair + 1] = x0 * s + x1 * c;
}
"#;

pub struct Rope {
    func: cudarc::driver::CudaFunction,
    fwd_qkv: cudarc::driver::CudaFunction,
    inv_qkv: cudarc::driver::CudaFunction,
}

impl Rope {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("rope", ROPE_SRC)?;
        let func = dev.function("rope", "rope")?;
        let fwd_qkv = dev.function("rope", "rope_qkv")?;
        let inv_qkv = dev.function("rope", "rope_qkv_inv")?;
        Ok(Self {
            func,
            fwd_qkv,
            inv_qkv,
        })
    }

    /// Rotate in place. `x` is [rows, heads, head_dim] laid out contiguously.
    pub fn forward_inplace(
        &self,
        dev: &Device,
        x: &mut GpuBuffer,
        rows: usize,
        heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        assert_eq!(x.len(), rows * heads * head_dim, "rope: shape");
        let total = rows * heads * (head_dim / 2);
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, hi, di, si) = (rows as i32, heads as i32, head_dim as i32, max_seq as i32);
        let mut launch = dev.stream.launch_builder(&self.func);
        launch
            .arg(x.slice_mut())
            .arg(&ri)
            .arg(&hi)
            .arg(&di)
            .arg(&si);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("rope launch: {e:?}"))?;
        }
        Ok(())
    }
}

impl Rope {
    /// RoPE over an interleaved qkv buffer `[rows, 3*heads*hd]`.
    pub fn forward_qkv(
        &self,
        dev: &Device,
        qkv: &mut GpuBuffer,
        rows: usize,
        heads: usize,
        hd: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        self.run_qkv(dev, &self.fwd_qkv, qkv, rows, heads, hd, max_seq)
    }

    /// Inverse RoPE over an interleaved qkv buffer (for backward).
    pub fn backward_qkv(
        &self,
        dev: &Device,
        qkv: &mut GpuBuffer,
        rows: usize,
        heads: usize,
        hd: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        self.run_qkv(dev, &self.inv_qkv, qkv, rows, heads, hd, max_seq)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qkv(
        &self,
        dev: &Device,
        f: &cudarc::driver::CudaFunction,
        qkv: &mut GpuBuffer,
        rows: usize,
        heads: usize,
        hd: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        let total = rows * heads * (hd / 2);
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, hi, hdi, si) = (rows as i32, heads as i32, hd as i32, max_seq as i32);
        let mut launch = dev.stream.launch_builder(f);
        launch
            .arg(qkv.slice_mut())
            .arg(&ri)
            .arg(&hi)
            .arg(&hdi)
            .arg(&si);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("rope_qkv launch: {e:?}"))?;
        }
        Ok(())
    }
}

/// Fused SwiGLU: act = silu(gate) * up, elementwise.
pub const SWIGLU_SRC: &str = r#"
extern "C" __global__ void swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float s = g / (1.0f + expf(-g));
    out[i] = s * up[i];
}
"#;

pub struct SwiGlu {
    func: cudarc::driver::CudaFunction,
}

impl SwiGlu {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("swiglu", SWIGLU_SRC)?;
        let func = dev.function("swiglu", "swiglu")?;
        Ok(Self { func })
    }

    pub fn forward(
        &self,
        dev: &Device,
        gate: &GpuBuffer,
        up: &GpuBuffer,
    ) -> Result<GpuBuffer, String> {
        let n = gate.len();
        assert_eq!(up.len(), n, "swiglu: shape");
        let mut out = GpuBuffer::zeros(dev, n)?;
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let mut launch = dev.stream.launch_builder(&self.func);
        launch
            .arg(gate.slice())
            .arg(up.slice())
            .arg(out.slice_mut());
        launch.arg(&ni);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("swiglu launch: {e:?}"))?;
        }
        Ok(out)
    }
}

/// AdamW update, elementwise: param -= lr * (m_hat/(sqrt(v_hat)+eps) + wd*param)
pub const ADAMW_SRC: &str = r#"
extern "C" __global__ void adamw(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    int n, float lr, float b1, float b2, float eps, float wd,
    float bc1, float bc2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float mi = b1 * m[i] + (1.0f - b1) * g;
    float vi = b2 * v[i] + (1.0f - b2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi / bc1;
    float vhat = vi / bc2;
    float update = mhat / (sqrtf(vhat) + eps);
    param[i] -= lr * (update + wd * param[i]);
}
"#;

pub struct AdamW {
    func: cudarc::driver::CudaFunction,
}

impl AdamW {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("adamw", ADAMW_SRC)?;
        let func = dev.function("adamw", "adamw")?;
        Ok(Self { func })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        dev: &Device,
        param: &mut GpuBuffer,
        grad: &GpuBuffer,
        m: &mut GpuBuffer,
        v: &mut GpuBuffer,
        lr: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        wd: f32,
        bc1: f32,
        bc2: f32,
    ) -> Result<(), String> {
        let n = param.len();
        assert_eq!(grad.len(), n, "adamw: grad shape");
        assert_eq!(m.len(), n, "adamw: m shape");
        assert_eq!(v.len(), n, "adamw: v shape");
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let mut launch = dev.stream.launch_builder(&self.func);
        launch
            .arg(param.slice_mut())
            .arg(grad.slice())
            .arg(m.slice_mut())
            .arg(v.slice_mut());
        launch
            .arg(&ni)
            .arg(&lr)
            .arg(&b1)
            .arg(&b2)
            .arg(&eps)
            .arg(&wd)
            .arg(&bc1)
            .arg(&bc2);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("adamw launch: {e:?}"))?;
        }
        Ok(())
    }
}

/// General matmul with optional transpose on either operand.
/// C[m,n] = op(A) @ op(B), where op(X) = X^T if the flag is set.
pub const MATMUL_EX_SRC: &str = r#"
#define TILE 16
extern "C" __global__ void matmul_ex(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m, int k, int n, int ta, int tb)
{
    __shared__ float as[TILE][TILE];
    __shared__ float bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int t = 0; t < (k + TILE - 1) / TILE; ++t) {
        int ac = t * TILE + threadIdx.x;   // index along k
        int br = t * TILE + threadIdx.y;   // index along k

        float av = 0.0f, bv = 0.0f;
        if (row < m && ac < k) {
            // A stored [m,k] if !ta, else [k,m]
            av = ta ? a[ac * m + row] : a[row * k + ac];
        }
        if (br < k && col < n) {
            // B stored [k,n] if !tb, else [n,k]
            bv = tb ? b[col * k + br] : b[br * n + col];
        }
        as[threadIdx.y][threadIdx.x] = av;
        bs[threadIdx.y][threadIdx.x] = bv;

        __syncthreads();
        #pragma unroll
        for (int i = 0; i < TILE; ++i) {
            acc += as[threadIdx.y][i] * bs[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) c[row * n + col] = acc;
}
"#;

pub struct MatmulEx {
    func: cudarc::driver::CudaFunction,
}

impl MatmulEx {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("matmul_ex", MATMUL_EX_SRC)?;
        let func = dev.function("matmul_ex", "matmul_ex")?;
        Ok(Self { func })
    }

    /// C[m,n] = op(A) @ op(B). `a` has shape [m,k] (or [k,m] if `ta`),
    /// `b` has shape [k,n] (or [n,k] if `tb`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &Device,
        a: &GpuBuffer,
        b: &GpuBuffer,
        m: usize,
        k: usize,
        n: usize,
        ta: bool,
        tb: bool,
    ) -> Result<GpuBuffer, String> {
        let alen = if ta { k * m } else { m * k };
        assert_eq!(a.len(), alen, "matmul_ex: A shape");
        let blen = if tb { n * k } else { k * n };
        assert_eq!(b.len(), blen, "matmul_ex: B shape");
        let mut c = GpuBuffer::zeros(dev, m * n)?;

        let cfg = LaunchConfig {
            grid_dim: (grid_for(n, 16), grid_for(m, 16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let (mi, ki, ni) = (m as i32, k as i32, n as i32);
        let (tai, tbi) = (ta as i32, tb as i32);
        let mut launch = dev.stream.launch_builder(&self.func);
        launch.arg(a.slice()).arg(b.slice()).arg(c.slice_mut());
        launch.arg(&mi).arg(&ki).arg(&ni).arg(&tai).arg(&tbi);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("matmul_ex launch: {e:?}"))?;
        }
        Ok(c)
    }
}

/// Causal attention over a [seq*t, 3D] qkv buffer, one block per (seq, head).
///
/// Layout matches the CPU model: for row `r`, q is at `[r*3D + base]`,
/// k at `[r*3D + D + base]`, v at `[r*3D + 2D + base]`, base = head*hd.
/// Reductions run serially on thread 0 - simple and exact; optimise later.
pub const ATTN_SRC: &str = r#"
#define MAXT 1024

extern "C" __global__ void attn_forward(
    const float* __restrict__ qkv,
    float* __restrict__ attn,
    int t, int heads, int hd, float scale)
{
    int seq = blockIdx.x;
    int head = blockIdx.y;
    int D = heads * hd;
    int base = head * hd;
    int tid = threadIdx.x;

    __shared__ float srow[MAXT];
    __shared__ float red;

    for (int i = 0; i < t; ++i) {
        long rowi = (long)(seq * t + i);
        const float* qi = qkv + rowi * 3 * D + base;

        if (tid <= i) {
            float dot = 0.0f;
            for (int c = 0; c < hd; ++c) {
                dot += qi[c] * qkv[(long)(seq * t + tid) * 3 * D + D + base + c];
            }
            srow[tid] = dot * scale;
        }
        __syncthreads();

        if (tid == 0) {
            float mx = -3.402823466e38f;
            for (int j = 0; j <= i; ++j) mx = fmaxf(mx, srow[j]);
            float s = 0.0f;
            for (int j = 0; j <= i; ++j) s += expf(srow[j] - mx);
            red = 1.0f / s;
            for (int j = 0; j <= i; ++j) srow[j] = expf(srow[j] - mx) * red;
        }
        __syncthreads();

        if (tid < hd) {
            float acc = 0.0f;
            for (int j = 0; j <= i; ++j) {
                acc += srow[j] * qkv[(long)(seq * t + j) * 3 * D + 2 * D + base + tid];
            }
            attn[rowi * D + base + tid] = acc;
        }
        __syncthreads();
    }
}

extern "C" __global__ void attn_backward(
    const float* __restrict__ d_attn,
    const float* __restrict__ qkv,
    float* __restrict__ d_qkv,
    int t, int heads, int hd, float scale)
{
    int seq = blockIdx.x;
    int head = blockIdx.y;
    int D = heads * hd;
    int base = head * hd;
    int tid = threadIdx.x;

    __shared__ float p[MAXT];     // probs, then d_pre
    __shared__ float dsc[MAXT];   // d_scores
    __shared__ float red;

    for (int i = 0; i < t; ++i) {
        long rowi = (long)(seq * t + i);
        const float* qi = qkv + rowi * 3 * D + base;
        const float* dai = d_attn + rowi * D + base;

        // 1) scores + softmax -> p
        if (tid <= i) {
            float dot = 0.0f;
            for (int c = 0; c < hd; ++c) {
                dot += qi[c] * qkv[(long)(seq * t + tid) * 3 * D + D + base + c];
            }
            p[tid] = dot * scale;
        }
        __syncthreads();
        if (tid == 0) {
            float mx = -3.402823466e38f;
            for (int j = 0; j <= i; ++j) mx = fmaxf(mx, p[j]);
            float s = 0.0f;
            for (int j = 0; j <= i; ++j) s += expf(p[j] - mx);
            red = 1.0f / s;
            for (int j = 0; j <= i; ++j) p[j] = expf(p[j] - mx) * red;
        }
        __syncthreads();

        // 2) d_v[j] += p[j] * d_attn[i]     (thread j owns j)
        if (tid <= i) {
            float pj = p[tid];
            for (int c = 0; c < hd; ++c) {
                d_qkv[(long)(seq * t + tid) * 3 * D + 2 * D + base + c] += pj * dai[c];
            }
        }
        __syncthreads();

        // 3) d_scores[j] = d_attn[i] . v[j]
        if (tid <= i) {
            float ds = 0.0f;
            for (int c = 0; c < hd; ++c) {
                ds += dai[c] * qkv[(long)(seq * t + tid) * 3 * D + 2 * D + base + c];
            }
            dsc[tid] = ds;
        }
        __syncthreads();

        // 4) rowsum = sum_j p_j d_scores_j ; d_pre[j] = p_j (d_scores_j - rowsum)
        if (tid == 0) {
            float rs = 0.0f;
            for (int j = 0; j <= i; ++j) rs += p[j] * dsc[j];
            for (int j = 0; j <= i; ++j) p[j] = p[j] * (dsc[j] - rs);
        }
        __syncthreads();

        // 5) d_q[i] += sum_j d_pre[j] k_j * scale      (thread c owns channel)
        if (tid < hd) {
            float acc = 0.0f;
            for (int j = 0; j <= i; ++j) {
                acc += p[j] * qkv[(long)(seq * t + j) * 3 * D + D + base + tid];
            }
            d_qkv[rowi * 3 * D + base + tid] += acc * scale;
        }
        // 6) d_k[j] += d_pre[j] q_i * scale
        if (tid < hd) {
            float qc = qi[tid];
            for (int j = 0; j <= i; ++j) {
                d_qkv[(long)(seq * t + j) * 3 * D + D + base + tid] += p[j] * qc * scale;
            }
        }
        __syncthreads();
    }
}

// Prefix-LM attention (design/llm8-vision-design.md V-5): rows with pos < n_img
// attend to every row with pos < n_img (bidirectional image block); later rows
// keep the causal mask. n_img == 0 is the plain causal attention.
extern "C" __global__ void attn_forward_prefix(
    const float* __restrict__ qkv,
    float* __restrict__ attn,
    int t, int heads, int hd, float scale, int n_img)
{
    int seq = blockIdx.x;
    int head = blockIdx.y;
    int D = heads * hd;
    int base = head * hd;
    int tid = threadIdx.x;

    __shared__ float srow[MAXT];
    __shared__ float red;

    for (int i = 0; i < t; ++i) {
        int lim = (i < n_img) ? (n_img - 1) : i;
        long rowi = (long)(seq * t + i);
        const float* qi = qkv + rowi * 3 * D + base;

        if (tid <= lim) {
            float dot = 0.0f;
            for (int c = 0; c < hd; ++c) {
                dot += qi[c] * qkv[(long)(seq * t + tid) * 3 * D + D + base + c];
            }
            srow[tid] = dot * scale;
        }
        __syncthreads();

        if (tid == 0) {
            float mx = -3.402823466e38f;
            for (int j = 0; j <= lim; ++j) mx = fmaxf(mx, srow[j]);
            float s = 0.0f;
            for (int j = 0; j <= lim; ++j) s += expf(srow[j] - mx);
            red = 1.0f / s;
            for (int j = 0; j <= lim; ++j) srow[j] = expf(srow[j] - mx) * red;
        }
        __syncthreads();

        if (tid < hd) {
            float acc = 0.0f;
            for (int j = 0; j <= lim; ++j) {
                acc += srow[j] * qkv[(long)(seq * t + j) * 3 * D + 2 * D + base + tid];
            }
            attn[rowi * D + base + tid] = acc;
        }
        __syncthreads();
    }
}

extern "C" __global__ void attn_backward_prefix(
    const float* __restrict__ d_attn,
    const float* __restrict__ qkv,
    float* __restrict__ d_qkv,
    int t, int heads, int hd, float scale, int n_img)
{
    int seq = blockIdx.x;
    int head = blockIdx.y;
    int D = heads * hd;
    int base = head * hd;
    int tid = threadIdx.x;

    __shared__ float p[MAXT];
    __shared__ float dsc[MAXT];
    __shared__ float red;

    for (int i = 0; i < t; ++i) {
        int lim = (i < n_img) ? (n_img - 1) : i;
        long rowi = (long)(seq * t + i);
        const float* qi = qkv + rowi * 3 * D + base;
        const float* dai = d_attn + rowi * D + base;

        // 1) scores + softmax -> p
        if (tid <= lim) {
            float dot = 0.0f;
            for (int c = 0; c < hd; ++c) {
                dot += qi[c] * qkv[(long)(seq * t + tid) * 3 * D + D + base + c];
            }
            p[tid] = dot * scale;
        }
        __syncthreads();
        if (tid == 0) {
            float mx = -3.402823466e38f;
            for (int j = 0; j <= lim; ++j) mx = fmaxf(mx, p[j]);
            float s = 0.0f;
            for (int j = 0; j <= lim; ++j) s += expf(p[j] - mx);
            red = 1.0f / s;
            for (int j = 0; j <= lim; ++j) p[j] = expf(p[j] - mx) * red;
        }
        __syncthreads();

        // 2) d_v[j] += p[j] * d_attn[i]
        if (tid <= lim) {
            float pj = p[tid];
            for (int c = 0; c < hd; ++c) {
                d_qkv[(long)(seq * t + tid) * 3 * D + 2 * D + base + c] += pj * dai[c];
            }
        }
        __syncthreads();

        // 3) d_scores[j] = d_attn[i] . v[j]
        if (tid <= lim) {
            float ds = 0.0f;
            for (int c = 0; c < hd; ++c) {
                ds += dai[c] * qkv[(long)(seq * t + tid) * 3 * D + 2 * D + base + c];
            }
            dsc[tid] = ds;
        }
        __syncthreads();

        // 4) rowsum and d_pre
        if (tid == 0) {
            float rs = 0.0f;
            for (int j = 0; j <= lim; ++j) rs += p[j] * dsc[j];
            for (int j = 0; j <= lim; ++j) p[j] = p[j] * (dsc[j] - rs);
        }
        __syncthreads();

        // 5) d_q[i]
        if (tid < hd) {
            float acc = 0.0f;
            for (int j = 0; j <= lim; ++j) {
                acc += p[j] * qkv[(long)(seq * t + j) * 3 * D + D + base + tid];
            }
            d_qkv[rowi * 3 * D + base + tid] += acc * scale;
        }
        // 6) d_k[j]
        if (tid < hd) {
            float qc = qi[tid];
            for (int j = 0; j <= lim; ++j) {
                d_qkv[(long)(seq * t + j) * 3 * D + D + base + tid] += p[j] * qc * scale;
            }
        }
        __syncthreads();
    }
}
"#;

pub struct Attention {
    fwd: cudarc::driver::CudaFunction,
    bwd: cudarc::driver::CudaFunction,
    fwd_prefix: cudarc::driver::CudaFunction,
    bwd_prefix: cudarc::driver::CudaFunction,
}

impl Attention {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("attn", ATTN_SRC)?;
        let fwd = dev.function("attn", "attn_forward")?;
        let bwd = dev.function("attn", "attn_backward")?;
        let fwd_prefix = dev.function("attn", "attn_forward_prefix")?;
        let bwd_prefix = dev.function("attn", "attn_backward_prefix")?;
        Ok(Self {
            fwd,
            bwd,
            fwd_prefix,
            bwd_prefix,
        })
    }

    /// attn = causal_attention(qkv). Shapes: qkv [seq*t, 3D], attn [seq*t, D].
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        dev: &Device,
        qkv: &GpuBuffer,
        seq: usize,
        t: usize,
        heads: usize,
        hd: usize,
    ) -> Result<GpuBuffer, String> {
        let d = heads * hd;
        assert_eq!(qkv.len(), seq * t * 3 * d, "attn: qkv shape");
        assert!(t <= 1024, "attn: t must be <= 1024 (shared buffer)");
        let mut attn = GpuBuffer::zeros(dev, seq * t * d)?;
        let cfg = LaunchConfig {
            grid_dim: (seq as u32, heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let (ti, hi, hdi) = (t as i32, heads as i32, hd as i32);
        let mut launch = dev.stream.launch_builder(&self.fwd);
        launch.arg(qkv.slice()).arg(attn.slice_mut());
        launch.arg(&ti).arg(&hi).arg(&hdi).arg(&scale);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("attn_forward launch: {e:?}"))?;
        }
        Ok(attn)
    }

    /// Backward: given d_attn, accumulate d_qkv (pre-zeroed by caller).
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        dev: &Device,
        d_attn: &GpuBuffer,
        qkv: &GpuBuffer,
        d_qkv: &mut GpuBuffer,
        seq: usize,
        t: usize,
        heads: usize,
        hd: usize,
    ) -> Result<(), String> {
        let d = heads * hd;
        assert_eq!(d_attn.len(), seq * t * d, "attn_bwd: d_attn shape");
        assert_eq!(qkv.len(), seq * t * 3 * d, "attn_bwd: qkv shape");
        assert_eq!(d_qkv.len(), seq * t * 3 * d, "attn_bwd: d_qkv shape");
        let cfg = LaunchConfig {
            grid_dim: (seq as u32, heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let (ti, hi, hdi) = (t as i32, heads as i32, hd as i32);
        let mut launch = dev.stream.launch_builder(&self.bwd);
        launch
            .arg(d_attn.slice())
            .arg(qkv.slice())
            .arg(d_qkv.slice_mut());
        launch.arg(&ti).arg(&hi).arg(&hdi).arg(&scale);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("attn_backward launch: {e:?}"))?;
        }
        Ok(())
    }

    /// Prefix-LM forward (VIS V-5): rows with `pos < n_img` attend to every
    /// prefix row, later rows stay causal. `n_img == 0` is causal attention.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefix(
        &self,
        dev: &Device,
        qkv: &GpuBuffer,
        seq: usize,
        t: usize,
        heads: usize,
        hd: usize,
        n_img: usize,
    ) -> Result<GpuBuffer, String> {
        let d = heads * hd;
        assert_eq!(qkv.len(), seq * t * 3 * d, "attn: qkv shape");
        assert!(t <= 1024, "attn: t must be <= 1024 (shared buffer)");
        if n_img == 0 {
            return self.forward(dev, qkv, seq, t, heads, hd);
        }
        let mut attn = GpuBuffer::zeros(dev, seq * t * d)?;
        let cfg = LaunchConfig {
            grid_dim: (seq as u32, heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let (ti, hi, hdi, ni) = (t as i32, heads as i32, hd as i32, n_img as i32);
        let mut launch = dev.stream.launch_builder(&self.fwd_prefix);
        launch.arg(qkv.slice()).arg(attn.slice_mut());
        launch.arg(&ti).arg(&hi).arg(&hdi).arg(&scale).arg(&ni);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("attn_forward_prefix launch: {e:?}"))?;
        }
        Ok(attn)
    }

    /// Prefix-LM backward (VIS V-5); mirrors `forward_prefix`'s mask.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_prefix(
        &self,
        dev: &Device,
        d_attn: &GpuBuffer,
        qkv: &GpuBuffer,
        d_qkv: &mut GpuBuffer,
        seq: usize,
        t: usize,
        heads: usize,
        hd: usize,
        n_img: usize,
    ) -> Result<(), String> {
        let d = heads * hd;
        assert_eq!(d_attn.len(), seq * t * d, "attn_bwd: d_attn shape");
        assert_eq!(qkv.len(), seq * t * 3 * d, "attn_bwd: qkv shape");
        assert_eq!(d_qkv.len(), seq * t * 3 * d, "attn_bwd: d_qkv shape");
        if n_img == 0 {
            return self.backward(dev, d_attn, qkv, d_qkv, seq, t, heads, hd);
        }
        let cfg = LaunchConfig {
            grid_dim: (seq as u32, heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let (ti, hi, hdi, ni) = (t as i32, heads as i32, hd as i32, n_img as i32);
        let mut launch = dev.stream.launch_builder(&self.bwd_prefix);
        launch
            .arg(d_attn.slice())
            .arg(qkv.slice())
            .arg(d_qkv.slice_mut());
        launch.arg(&ti).arg(&hi).arg(&hdi).arg(&scale).arg(&ni);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("attn_backward_prefix launch: {e:?}"))?;
        }
        Ok(())
    }
}

/// Support kernels needed by the training step's backward pass.
///
/// All are element-wise or per-row and mirror the CPU implementations in
/// crates/trainer/src/model.rs exactly.
pub const SUPPORT_SRC: &str = r#"
extern "C" __global__ void add_inplace(float* __restrict__ out, const float* __restrict__ in, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += in[i];
}

// Softmax backward for cross-entropy: d_logits = (p - onehot(t)) / n
extern "C" __global__ void ce_dlogits(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ d_logits,
    int n, int vocab, float inv_n)
{
    int row = blockIdx.x;
    if (row >= n) return;
    const float* lr = logits + (long)row * vocab;
    float* dr = d_logits + (long)row * vocab;

    __shared__ float red[256];
    int tid = threadIdx.x;

    float mx = -3.402823466e38f;
    for (int v = tid; v < vocab; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    red[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    mx = red[0];

    float ssum = 0.0f;
    for (int v = tid; v < vocab; v += blockDim.x) ssum += expf(lr[v] - mx);
    red[tid] = ssum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float lse = logf(red[0]) + mx;

    int tgt = targets[row];
    for (int v = tid; v < vocab; v += blockDim.x) {
        float p = expf(lr[v] - lse);
        float g = p - (v == tgt ? 1.0f : 0.0f);
        dr[v] = g * inv_n;
    }
}

// RMSNorm backward: per row. dy is dL/d(out); produces dx and accumulates dg.
extern "C" __global__ void rmsnorm_backward(
    const float* __restrict__ x,
    const float* __restrict__ g,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ dg,
    int rows, int dim, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (long)row * dim;
    const float* dyr = dy + (long)row * dim;
    float* dxr = dx + (long)row * dim;
    int tid = threadIdx.x;

    __shared__ float red[256];
    __shared__ float inv_s;
    __shared__ float coef_s;

    // sum of squares
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    red[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) inv_s = 1.0f / sqrtf(red[0] / (float)dim + eps);
    __syncthreads();
    float inv = inv_s;

    // dot = sum_j g_j * dy_j * x_j
    float dot = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) dot += g[i] * dyr[i] * xr[i];
    red[tid] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) coef_s = red[0] * powf(inv, 3.0f) / (float)dim;
    __syncthreads();
    float coef = coef_s;

    for (int i = tid; i < dim; i += blockDim.x) {
        dxr[i] = g[i] * inv * dyr[i] - xr[i] * coef;
        atomicAdd(&dg[i], dyr[i] * inv * xr[i]);
    }
}

// SwiGLU backward: d_gate = d_act * up * silu'(gate); d_up = d_act * silu(gate)
extern "C" __global__ void swiglu_backward(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ d_act,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = gate[i];
    float u = up[i];
    float s = gv / (1.0f + expf(-gv));      // silu(g)
    float sg = 1.0f / (1.0f + expf(-gv));   // sigmoid(g)
    float ds = sg * (1.0f + gv * (1.0f - sg)); // silu'(g)
    d_gate[i] = d_act[i] * u * ds;
    d_up[i] = d_act[i] * s;
}

// Embedding gather: out[row] = wte[ids[row]]
extern "C" __global__ void gather_rows(
    const float* __restrict__ wte,
    const int* __restrict__ ids,
    float* __restrict__ out,
    int n, int dim)
{
    int row = blockIdx.y;
    if (row >= n) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int id = ids[row];
    out[(long)row * dim + c] = wte[(long)id * dim + c];
}

// Embedding gradient scatter-add: gw[id] += dx[row]  (atomic; ids may repeat)
extern "C" __global__ void scatter_add_rows(
    const float* __restrict__ dx,
    const int* __restrict__ ids,
    float* __restrict__ gw,
    int n, int dim)
{
    int row = blockIdx.y;
    if (row >= n) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int id = ids[row];
    atomicAdd(&gw[(long)id * dim + c], dx[(long)row * dim + c]);
}

// copy: dst[i] = src[i]
extern "C" __global__ void copy_f32(const float* __restrict__ src, float* __restrict__ dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// ===== Vision prefix support (design/llm8-vision-design.md §6.1) =====

// Mixed embedding gather: rows with pos < n_img come from the prefix matrix
// (patch projection), the remaining rows from wte[ids[row]].
// n_img == 0 is the plain gather.
extern "C" __global__ void gather_mixed_rows(
    const float* __restrict__ wte,
    const int* __restrict__ ids,
    const float* __restrict__ prefix,
    float* __restrict__ out,
    int n, int dim, int t, int n_img)
{
    int row = blockIdx.y;
    if (row >= n) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int pos = row % t;
    if (pos < n_img) {
        int prefix_row = (row / t) * n_img + pos;
        out[(long)row * dim + c] = prefix[(long)prefix_row * dim + c];
    } else {
        int id = ids[row];
        out[(long)row * dim + c] = wte[(long)id * dim + c];
    }
}

// Mixed embedding gradient scatter: text rows (pos >= n_img) accumulate into
// g_wte; image rows are routed to g_w_img by the caller via collect_prefix.
extern "C" __global__ void scatter_add_mixed_rows(
    const float* __restrict__ dx,
    const int* __restrict__ ids,
    float* __restrict__ gw,
    int n, int dim, int t, int n_img)
{
    int row = blockIdx.y;
    if (row >= n) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    if (row % t < n_img) return;
    int id = ids[row];
    atomicAdd(&gw[(long)id * dim + c], dx[(long)row * dim + c]);
}

// Collect the image-prefix rows (pos < n_img) into a contiguous [batch*n_img, dim]
// buffer so the patch-projection gradient is one matmul: dW_img = patches^T @ dx_img.
extern "C" __global__ void collect_prefix_rows(
    const float* __restrict__ dx,
    float* __restrict__ out,
    int n, int dim, int t, int n_img)
{
    int row = blockIdx.y;
    if (row >= n) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int pos = row % t;
    if (pos >= n_img) return;
    int dst = (row / t) * n_img + pos;
    out[(long)dst * dim + c] = dx[(long)row * dim + c];
}

// Cross-entropy with an ignore mask: target == -1 rows are skipped.
// out[0] += sum_rows with target != -1 of lse - logits[row][target]
extern "C" __global__ void ce_loss_sum_ign(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out,
    int n, int vocab)
{
    int row = blockIdx.x;
    if (row >= n) return;
    int tgt = targets[row];
    if (tgt < 0) return;
    const float* lr = logits + (long)row * vocab;
    int tid = threadIdx.x;

    __shared__ float red[256];
    float mx = -3.402823466e38f;
    for (int v = tid; v < vocab; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    red[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    float m = red[0];

    float ssum = 0.0f;
    for (int v = tid; v < vocab; v += blockDim.x) ssum += expf(lr[v] - m);
    red[tid] = ssum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float lse = logf(red[0]) + m;
        atomicAdd(&out[0], lse - lr[tgt]);
    }
}

// Cross-entropy gradient with an ignore mask: target == -1 rows stay zero.
extern "C" __global__ void ce_dlogits_ign(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ d_logits,
    int n, int vocab, float inv_n)
{
    int row = blockIdx.x;
    if (row >= n) return;
    const float* lr = logits + (long)row * vocab;
    float* dr = d_logits + (long)row * vocab;
    int tgt = targets[row];
    int tid = threadIdx.x;
    if (tgt < 0) {
        for (int v = tid; v < vocab; v += blockDim.x) dr[v] = 0.0f;
        return;
    }

    __shared__ float red[256];
    float mx = -3.402823466e38f;
    for (int v = tid; v < vocab; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    red[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    mx = red[0];

    float ssum = 0.0f;
    for (int v = tid; v < vocab; v += blockDim.x) ssum += expf(lr[v] - mx);
    red[tid] = ssum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float lse = logf(red[0]) + mx;

    for (int v = tid; v < vocab; v += blockDim.x) {
        float p = expf(lr[v] - lse);
        float g = p - (v == tgt ? 1.0f : 0.0f);
        dr[v] = g * inv_n;
    }
}

// Sum cross-entropy loss over rows (one block per row), into a single scalar.
// out[0] += sum_rows logsumexp(logits[row]) - logits[row][target[row]]
extern "C" __global__ void ce_loss_sum(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ out,
    int n, int vocab)
{
    int row = blockIdx.x;
    if (row >= n) return;
    const float* lr = logits + (long)row * vocab;
    int tid = threadIdx.x;

    __shared__ float red[256];
    float mx = -3.402823466e38f;
    for (int v = tid; v < vocab; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    red[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    float m = red[0];

    float ssum = 0.0f;
    for (int v = tid; v < vocab; v += blockDim.x) ssum += expf(lr[v] - m);
    red[tid] = ssum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float lse = logf(red[0]) + m;
        atomicAdd(&out[0], lse - lr[targets[row]]);
    }
}

// RoPE inverse (transpose of the rotation): sign = -1.
extern "C" __global__ void rope_inv(
    float* __restrict__ x,
    int rows, int heads, int head_dim, int max_seq)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = head_dim / 2;
    int total = rows * heads * half;
    if (idx >= total) return;

    int pair = idx % half;
    int t = idx / half;
    int head = t % heads;
    int row = t / heads;

    float freq = 1.0f / powf(10000.0f, (float)pair / (float)half);
    float a = (float)row * freq;
    float c = cosf(a), s = -sinf(a);

    // Layout is [rows, heads, head_dim]; this row/head starts at
    // (row*heads + head) * head_dim. Must match `rope` above.
    float* base = x + ((long)row * heads + head) * head_dim;
    float x0 = base[2 * pair];
    float x1 = base[2 * pair + 1];
    base[2 * pair]     = x0 * c - x1 * s;
    base[2 * pair + 1] = x0 * s + x1 * c;
}

// Device-side patchify (design/llm8-vision-design.md V-6): every patch row
// is flattened in (dy, dx, ch) order and emitted left-to-right, top-to-bottom.
extern "C" __global__ void patchify_rows(
    const float* __restrict__ img,
    float* __restrict__ out,
    int n_patches, int img_w, int img_c, int patch, int patch_dim)
{
    int row = blockIdx.y;
    if (row >= n_patches) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= patch_dim) return;
    int gw = img_w / patch;
    int py = row / gw;
    int px = row % gw;
    int ch = c % img_c;
    int t = c / img_c;
    int dx = t % patch;
    int dy = t / patch;
    int iy = py * patch + dy;
    int ix = px * patch + dx;
    out[(long)row * patch_dim + c] = img[((long)iy * img_w + ix) * img_c + ch];
}
"#;

pub struct Support {
    pub add_inplace: cudarc::driver::CudaFunction,
    pub gather_rows: cudarc::driver::CudaFunction,
    pub scatter_add_rows: cudarc::driver::CudaFunction,
    pub copy_f32: cudarc::driver::CudaFunction,
    pub ce_loss_sum: cudarc::driver::CudaFunction,
    pub ce_dlogits: cudarc::driver::CudaFunction,
    pub rmsnorm_backward: cudarc::driver::CudaFunction,
    pub swiglu_backward: cudarc::driver::CudaFunction,
    pub rope_inv: cudarc::driver::CudaFunction,
    // Vision prefix support (VIS §6.1).
    pub gather_mixed_rows: cudarc::driver::CudaFunction,
    pub scatter_add_mixed_rows: cudarc::driver::CudaFunction,
    pub collect_prefix_rows: cudarc::driver::CudaFunction,
    pub ce_loss_sum_ign: cudarc::driver::CudaFunction,
    pub ce_dlogits_ign: cudarc::driver::CudaFunction,
    pub patchify_rows: cudarc::driver::CudaFunction,
}

impl Support {
    pub fn new(dev: &mut Device) -> Result<Self, String> {
        dev.module("support", SUPPORT_SRC)?;
        Ok(Self {
            add_inplace: dev.function("support", "add_inplace")?,
            gather_rows: dev.function("support", "gather_rows")?,
            scatter_add_rows: dev.function("support", "scatter_add_rows")?,
            copy_f32: dev.function("support", "copy_f32")?,
            ce_loss_sum: dev.function("support", "ce_loss_sum")?,
            ce_dlogits: dev.function("support", "ce_dlogits")?,
            rmsnorm_backward: dev.function("support", "rmsnorm_backward")?,
            swiglu_backward: dev.function("support", "swiglu_backward")?,
            rope_inv: dev.function("support", "rope_inv")?,
            gather_mixed_rows: dev.function("support", "gather_mixed_rows")?,
            scatter_add_mixed_rows: dev.function("support", "scatter_add_mixed_rows")?,
            collect_prefix_rows: dev.function("support", "collect_prefix_rows")?,
            ce_loss_sum_ign: dev.function("support", "ce_loss_sum_ign")?,
            ce_dlogits_ign: dev.function("support", "ce_dlogits_ign")?,
            patchify_rows: dev.function("support", "patchify_rows")?,
        })
    }

    /// out += in, elementwise.
    pub fn add(&self, dev: &Device, out: &mut GpuBuffer, inc: &GpuBuffer) -> Result<(), String> {
        let n = out.len();
        assert_eq!(inc.len(), n, "add: shape");
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let mut launch = dev.stream.launch_builder(&self.add_inplace);
        launch.arg(out.slice_mut()).arg(inc.slice()).arg(&ni);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("add launch: {e:?}"))?;
        }
        Ok(())
    }

    /// d_logits = (softmax(logits) - onehot(t)) / n
    pub fn ce_dlogits(
        &self,
        dev: &Device,
        logits: &GpuBuffer,
        targets: &[i32],
        d_logits: &mut GpuBuffer,
        n: usize,
        vocab: usize,
        inv_n: f32,
    ) -> Result<(), String> {
        assert_eq!(logits.len(), n * vocab, "ce_dlogits: logits shape");
        assert_eq!(targets.len(), n, "ce_dlogits: targets len");
        // upload targets as i32 device buffer
        let dt = dev
            .stream
            .clone_htod(targets)
            .map_err(|e| format!("ce_dlogits: upload targets: {e:?}"))?;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, vi) = (n as i32, vocab as i32);
        let mut launch = dev.stream.launch_builder(&self.ce_dlogits);
        launch
            .arg(logits.slice())
            .arg(&dt)
            .arg(d_logits.slice_mut())
            .arg(&ni)
            .arg(&vi)
            .arg(&inv_n);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("ce_dlogits launch: {e:?}"))?;
        }
        Ok(())
    }

    /// RMSNorm backward: dx = f(x, g, dy); dg accumulates (atomicAdd).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_backward(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        g: &GpuBuffer,
        dy: &GpuBuffer,
        dx: &mut GpuBuffer,
        dg: &mut GpuBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), String> {
        assert_eq!(x.len(), rows * dim, "rmsnorm_bwd: x");
        assert_eq!(dy.len(), rows * dim, "rmsnorm_bwd: dy");
        assert_eq!(dx.len(), rows * dim, "rmsnorm_bwd: dx");
        assert_eq!(dg.len(), dim, "rmsnorm_bwd: dg");
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, di) = (rows as i32, dim as i32);
        let mut launch = dev.stream.launch_builder(&self.rmsnorm_backward);
        launch
            .arg(x.slice())
            .arg(g.slice())
            .arg(dy.slice())
            .arg(dx.slice_mut())
            .arg(dg.slice_mut());
        launch.arg(&ri).arg(&di).arg(&eps);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("rmsnorm_bwd launch: {e:?}"))?;
        }
        Ok(())
    }

    /// SwiGLU backward.
    pub fn swiglu_backward(
        &self,
        dev: &Device,
        gate: &GpuBuffer,
        up: &GpuBuffer,
        d_act: &GpuBuffer,
        d_gate: &mut GpuBuffer,
        d_up: &mut GpuBuffer,
    ) -> Result<(), String> {
        let n = gate.len();
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let mut launch = dev.stream.launch_builder(&self.swiglu_backward);
        launch
            .arg(gate.slice())
            .arg(up.slice())
            .arg(d_act.slice())
            .arg(d_gate.slice_mut())
            .arg(d_up.slice_mut())
            .arg(&ni);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("swiglu_bwd launch: {e:?}"))?;
        }
        Ok(())
    }

    /// RoPE inverse, in place (transpose of the forward rotation).
    pub fn rope_inv(
        &self,
        dev: &Device,
        x: &mut GpuBuffer,
        rows: usize,
        heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> Result<(), String> {
        let total = rows * heads * (head_dim / 2);
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, hi, di, si) = (rows as i32, heads as i32, head_dim as i32, max_seq as i32);
        let mut launch = dev.stream.launch_builder(&self.rope_inv);
        launch
            .arg(x.slice_mut())
            .arg(&ri)
            .arg(&hi)
            .arg(&di)
            .arg(&si);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("rope_inv launch: {e:?}"))?;
        }
        Ok(())
    }
}

impl Support {
    /// out[row] = wte[ids[row]]  - device-side embedding lookup.
    pub fn gather(
        &self,
        dev: &Device,
        wte: &GpuBuffer,
        ids: &[i32],
        dim: usize,
    ) -> Result<GpuBuffer, String> {
        let n = ids.len();
        let mut out = GpuBuffer::zeros(dev, n * dim)?;
        let dids = dev
            .stream
            .clone_htod(ids)
            .map_err(|e| format!("gather: upload ids: {e:?}"))?;
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(dim, block), n as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di) = (n as i32, dim as i32);
        let mut launch = dev.stream.launch_builder(&self.gather_rows);
        launch.arg(wte.slice()).arg(&dids).arg(out.slice_mut());
        launch.arg(&ni).arg(&di);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("gather launch: {e:?}"))?;
        }
        Ok(out)
    }

    /// gw[ids[row]] += dx[row]  - device-side embedding gradient scatter.
    pub fn scatter_add(
        &self,
        dev: &Device,
        dx: &GpuBuffer,
        ids: &[i32],
        gw: &mut GpuBuffer,
        dim: usize,
    ) -> Result<(), String> {
        let n = ids.len();
        let dids = dev
            .stream
            .clone_htod(ids)
            .map_err(|e| format!("scatter: upload ids: {e:?}"))?;
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(dim, block), n as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di) = (n as i32, dim as i32);
        let mut launch = dev.stream.launch_builder(&self.scatter_add_rows);
        launch.arg(dx.slice()).arg(&dids).arg(gw.slice_mut());
        launch.arg(&ni).arg(&di);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("scatter launch: {e:?}"))?;
        }
        Ok(())
    }
}

impl Support {
    /// dst = src (device-side copy, no host round-trip).
    pub fn copy(&self, dev: &Device, src: &GpuBuffer, dst: &mut GpuBuffer) -> Result<(), String> {
        let n = src.len();
        assert_eq!(dst.len(), n, "copy: shape");
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(n, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let mut launch = dev.stream.launch_builder(&self.copy_f32);
        launch.arg(src.slice()).arg(dst.slice_mut()).arg(&ni);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("copy launch: {e:?}"))?;
        }
        Ok(())
    }

    /// Mixed embedding gather: prefix rows for `pos < n_img`, `wte` rows for
    /// the rest (`design/llm8-vision-design.md` §6.1).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_mixed(
        &self,
        dev: &Device,
        wte: &GpuBuffer,
        ids: &[i32],
        prefix: &GpuBuffer,
        n: usize,
        dim: usize,
        t: usize,
        n_img: usize,
    ) -> Result<GpuBuffer, String> {
        assert_eq!(ids.len(), n, "gather_mixed: ids len");
        let mut out = GpuBuffer::zeros(dev, n * dim)?;
        let dids = dev
            .stream
            .clone_htod(ids)
            .map_err(|e| format!("gather_mixed: upload ids: {e:?}"))?;
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(dim, block), n as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di, ti, nii) = (n as i32, dim as i32, t as i32, n_img as i32);
        let mut launch = dev.stream.launch_builder(&self.gather_mixed_rows);
        launch
            .arg(wte.slice())
            .arg(&dids)
            .arg(prefix.slice())
            .arg(out.slice_mut());
        launch.arg(&ni).arg(&di).arg(&ti).arg(&nii);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("gather_mixed launch: {e:?}"))?;
        }
        Ok(out)
    }

    /// Mixed embedding gradient scatter: text rows only (`pos >= n_img`).
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_mixed(
        &self,
        dev: &Device,
        dx: &GpuBuffer,
        ids: &[i32],
        gw: &mut GpuBuffer,
        n: usize,
        dim: usize,
        t: usize,
        n_img: usize,
    ) -> Result<(), String> {
        assert_eq!(ids.len(), n, "scatter_mixed: ids len");
        assert_eq!(dx.len(), n * dim, "scatter_mixed: dx shape");
        let dids = dev
            .stream
            .clone_htod(ids)
            .map_err(|e| format!("scatter_mixed: upload ids: {e:?}"))?;
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(dim, block), n as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di, ti, nii) = (n as i32, dim as i32, t as i32, n_img as i32);
        let mut launch = dev.stream.launch_builder(&self.scatter_add_mixed_rows);
        launch.arg(dx.slice()).arg(&dids).arg(gw.slice_mut());
        launch.arg(&ni).arg(&di).arg(&ti).arg(&nii);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("scatter_mixed launch: {e:?}"))?;
        }
        Ok(())
    }

    /// Collect image-prefix rows (`pos < n_img`) into a contiguous
    /// `[batch * n_img, dim]` buffer.
    pub fn collect_prefix_rows(
        &self,
        dev: &Device,
        dx: &GpuBuffer,
        n: usize,
        dim: usize,
        t: usize,
        n_img: usize,
    ) -> Result<GpuBuffer, String> {
        assert_eq!(dx.len(), n * dim, "collect_prefix: dx shape");
        let batch = n / t;
        let mut out = GpuBuffer::zeros(dev, batch * n_img * dim)?;
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(dim, block), n as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, di, ti, nii) = (n as i32, dim as i32, t as i32, n_img as i32);
        let mut launch = dev.stream.launch_builder(&self.collect_prefix_rows);
        launch.arg(dx.slice()).arg(out.slice_mut());
        launch.arg(&ni).arg(&di).arg(&ti).arg(&nii);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("collect_prefix launch: {e:?}"))?;
        }
        Ok(out)
    }

    /// Sum of per-row cross-entropy losses with an ignore mask (`target == -1`).
    pub fn ce_loss_sum_ign(
        &self,
        dev: &Device,
        logits: &GpuBuffer,
        targets: &[i32],
        out: &mut GpuBuffer,
        n: usize,
        vocab: usize,
    ) -> Result<(), String> {
        assert_eq!(targets.len(), n, "ce_loss_sum_ign: targets len");
        let dt = dev
            .stream
            .clone_htod(targets)
            .map_err(|e| format!("ce_loss_sum_ign: upload targets: {e:?}"))?;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, vi) = (n as i32, vocab as i32);
        let mut launch = dev.stream.launch_builder(&self.ce_loss_sum_ign);
        launch.arg(logits.slice()).arg(&dt).arg(out.slice_mut());
        launch.arg(&ni).arg(&vi);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("ce_loss_sum_ign launch: {e:?}"))?;
        }
        Ok(())
    }

    /// Cross-entropy gradient with an ignore mask (`target == -1` rows stay 0).
    #[allow(clippy::too_many_arguments)]
    pub fn ce_dlogits_ign(
        &self,
        dev: &Device,
        logits: &GpuBuffer,
        targets: &[i32],
        d_logits: &mut GpuBuffer,
        n: usize,
        vocab: usize,
        inv_n: f32,
    ) -> Result<(), String> {
        assert_eq!(logits.len(), n * vocab, "ce_dlogits_ign: logits shape");
        assert_eq!(targets.len(), n, "ce_dlogits_ign: targets len");
        assert_eq!(d_logits.len(), n * vocab, "ce_dlogits_ign: d_logits shape");
        let dt = dev
            .stream
            .clone_htod(targets)
            .map_err(|e| format!("ce_dlogits_ign: upload targets: {e:?}"))?;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, vi) = (n as i32, vocab as i32);
        let mut launch = dev.stream.launch_builder(&self.ce_dlogits_ign);
        launch
            .arg(logits.slice())
            .arg(&dt)
            .arg(d_logits.slice_mut())
            .arg(&ni)
            .arg(&vi)
            .arg(&inv_n);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("ce_dlogits_ign launch: {e:?}"))?;
        }
        Ok(())
    }

    /// Device-side patchify (VIS V-6): `[batch * n_img, patch_dim]` from
    /// `[batch, img_h * img_w * img_c]` pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn patchify(
        &self,
        dev: &Device,
        pixels: &GpuBuffer,
        batch: usize,
        img_h: usize,
        img_w: usize,
        img_c: usize,
        patch: usize,
    ) -> Result<GpuBuffer, String> {
        let gw = img_w / patch;
        let gh = img_h / patch;
        let n_img = gh * gw;
        let patch_dim = patch * patch * img_c;
        assert_eq!(
            pixels.len(),
            batch * img_h * img_w * img_c,
            "patchify: pixel count"
        );
        let n_patches = batch * n_img;
        let mut out = GpuBuffer::zeros(dev, n_patches * patch_dim)?;
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(patch_dim, block), n_patches as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (np, iw, ic, pi, pd) = (
            n_patches as i32,
            img_w as i32,
            img_c as i32,
            patch as i32,
            patch_dim as i32,
        );
        let mut launch = dev.stream.launch_builder(&self.patchify_rows);
        launch
            .arg(pixels.slice())
            .arg(out.slice_mut())
            .arg(&np)
            .arg(&iw)
            .arg(&ic)
            .arg(&pi)
            .arg(&pd);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("patchify launch: {e:?}"))?;
        }
        Ok(out)
    }

    /// Sum of per-row cross-entropy losses, accumulated into `out[0]` on device.
    pub fn ce_loss_sum(
        &self,
        dev: &Device,
        logits: &GpuBuffer,
        targets: &[i32],
        out: &mut GpuBuffer,
        n: usize,
        vocab: usize,
    ) -> Result<(), String> {
        let dt = dev
            .stream
            .clone_htod(targets)
            .map_err(|e| format!("ce_loss_sum: upload targets: {e:?}"))?;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, vi) = (n as i32, vocab as i32);
        let mut launch = dev.stream.launch_builder(&self.ce_loss_sum);
        launch.arg(logits.slice()).arg(&dt).arg(out.slice_mut());
        launch.arg(&ni).arg(&vi);
        unsafe {
            launch
                .launch(cfg)
                .map_err(|e| format!("ce_loss_sum launch: {e:?}"))?;
        }
        Ok(())
    }
}
