//! Metal GPU kernels via mlx-c 0.7 for long-context prefill: BF16 GEMM,
//! QSA indexer top-k, and gathered sparse attention.
//!
//! Signatures are taken from the mlx-c headers (`include/mlx/c/ops.h`).
//! MLX streams are not thread-safe: every method must be called from the
//! thread that drives the forward pass.

use crate::math::{round_bf16, W};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::io;

const GPU: c_int = 1;
const I32: c_int = 7;
const F32: c_int = 10;
const BF16: c_int = 12;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct H(*mut c_void);

extern "C" {
    fn mlx_set_error_handler(handler: extern "C" fn(*const c_char, *mut c_void), data: *mut c_void, dtor: Option<extern "C" fn(*mut c_void)>);
    fn mlx_metal_is_available(available: *mut bool) -> c_int;
    fn mlx_device_new_type(kind: c_int, index: c_int) -> H;
    fn mlx_device_free(d: H) -> c_int;
    fn mlx_stream_new_device(d: H) -> H;
    fn mlx_array_new() -> H;
    fn mlx_array_new_data(data: *const c_void, shape: *const c_int, dim: c_int, dtype: c_int) -> H;
    fn mlx_array_new_float(v: f32) -> H;
    fn mlx_array_free(a: H) -> c_int;
    fn mlx_array_eval(a: H) -> c_int;
    fn mlx_array_size(a: H) -> usize;
    fn mlx_array_data_float32(a: H) -> *const f32;
    fn mlx_array_data_int32(a: H) -> *const i32;
    fn mlx_matmul(r: *mut H, a: H, b: H, s: H) -> c_int;
    fn mlx_astype(r: *mut H, a: H, dtype: c_int, s: H) -> c_int;
    fn mlx_transpose(r: *mut H, a: H, s: H) -> c_int;
    fn mlx_transpose_axes(r: *mut H, a: H, axes: *const c_int, n: usize, s: H) -> c_int;
    fn mlx_reshape(r: *mut H, a: H, shape: *const c_int, n: usize, s: H) -> c_int;
    fn mlx_take_axis(r: *mut H, a: H, idx: H, axis: c_int, s: H) -> c_int;
    fn mlx_softmax_axis(r: *mut H, a: H, axis: c_int, precise: bool, s: H) -> c_int;
    fn mlx_add(r: *mut H, a: H, b: H, s: H) -> c_int;
    fn mlx_multiply(r: *mut H, a: H, b: H, s: H) -> c_int;
    fn mlx_maximum(r: *mut H, a: H, b: H, s: H) -> c_int;
    fn mlx_negative(r: *mut H, a: H, s: H) -> c_int;
    fn mlx_sum_axis(r: *mut H, a: H, axis: c_int, keepdims: bool, s: H) -> c_int;
    fn mlx_argpartition_axis(r: *mut H, a: H, kth: c_int, axis: c_int, s: H) -> c_int;
    fn mlx_slice(r: *mut H, a: H, start: *const c_int, sn: usize, stop: *const c_int, en: usize, strides: *const c_int, tn: usize, s: H) -> c_int;
    fn mlx_clear_cache() -> c_int;
    fn mlx_set_memory_limit(res: *mut usize, limit: usize) -> c_int;
    fn mlx_set_cache_limit(res: *mut usize, limit: usize) -> c_int;
    fn mlx_set_wired_limit(res: *mut usize, limit: usize) -> c_int;
    fn mlx_get_peak_memory(res: *mut usize) -> c_int;
    fn mlx_get_active_memory(res: *mut usize) -> c_int;
    fn mlx_contiguous(r: *mut H, a: H, allow_col_major: bool, s: H) -> c_int;
    fn mlx_array_new_data_managed(data: *mut c_void, shape: *const c_int, dim: c_int, dtype: c_int, dtor: extern "C" fn(*mut c_void)) -> H;
    fn mlx_vector_string_new() -> H;
    fn mlx_vector_string_append_value(v: H, val: *const c_char) -> c_int;
    fn mlx_vector_string_free(v: H) -> c_int;
    fn mlx_vector_array_new() -> H;
    fn mlx_vector_array_append_value(v: H, a: H) -> c_int;
    fn mlx_vector_array_get(r: *mut H, v: H, idx: usize) -> c_int;
    fn mlx_vector_array_free(v: H) -> c_int;
    fn mlx_fast_metal_kernel_new(name: *const c_char, inputs: H, outputs: H, source: *const c_char, header: *const c_char, row_contig: bool, atomic: bool) -> H;
    fn mlx_fast_metal_kernel_config_new() -> H;
    fn mlx_fast_metal_kernel_config_free(c: H);
    fn mlx_fast_metal_kernel_config_add_output_arg(c: H, shape: *const c_int, n: usize, dtype: c_int) -> c_int;
    fn mlx_fast_metal_kernel_config_set_grid(c: H, a: c_int, b: c_int, d: c_int) -> c_int;
    fn mlx_fast_metal_kernel_config_set_thread_group(c: H, a: c_int, b: c_int, d: c_int) -> c_int;
    fn mlx_fast_metal_kernel_config_set_verbose(c: H, v: bool) -> c_int;
    fn mlx_fast_metal_kernel_apply(out: *mut H, k: H, inputs: H, cfg: H, s: H) -> c_int;
    fn mlx_subtract(r: *mut H, a: H, b: H, s: H) -> c_int;
    fn mlx_divide(r: *mut H, a: H, b: H, s: H) -> c_int;
    fn mlx_sigmoid(r: *mut H, a: H, s: H) -> c_int;
    fn mlx_exp(r: *mut H, a: H, s: H) -> c_int;
    fn mlx_rsqrt(r: *mut H, a: H, s: H) -> c_int;
    fn mlx_square(r: *mut H, a: H, s: H) -> c_int;
    fn mlx_logaddexp(r: *mut H, a: H, b: H, s: H) -> c_int;
    fn mlx_mean_axis(r: *mut H, a: H, axis: c_int, keepdims: bool, s: H) -> c_int;
    fn mlx_concatenate_axis(r: *mut H, arrays: H, axis: c_int, s: H) -> c_int;
    fn mlx_eval(outputs: H) -> c_int;
    fn mlx_gather_mm(r: *mut H, a: H, b: H, li: H, ri: H, sorted: bool, s: H) -> c_int;
    fn mlx_async_eval(outputs: H) -> c_int;
    fn mlx_fast_rms_norm(r: *mut H, x: H, w: H, eps: f32, s: H) -> c_int;
}

const U16: c_int = 2;
const U32: c_int = 3;
const F16: c_int = 9;

const U8: c_int = 1;

extern "C" fn no_free(_: *mut c_void) {}

pub struct A(H);
// SAFETY: arrays are only used from the forward-pass thread, like the stream.
unsafe impl Send for A {}
impl Drop for A {
    fn drop(&mut self) {
        unsafe { mlx_array_free(self.0) };
    }
}

pub struct Gpu {
    s: H,
    /// Fused FP8 expert kernels (gate_up + SiLU, down + weighted sum), built on first use.
    moe_k: std::sync::Mutex<Vec<(H, H, bool, usize, usize, usize)>>,
    /// Custom kernels keyed by name.
    kern_k: std::sync::Mutex<Vec<(String, H)>>,
}
// SAFETY: the stream is only used from the forward-pass thread (see module docs).
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

extern "C" fn report(msg: *const c_char, _: *mut c_void) {
    if !msg.is_null() {
        eprintln!("MLX: {}", unsafe { CStr::from_ptr(msg) }.to_string_lossy());
    }
}

fn ok(code: c_int, what: &str) -> io::Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("MLX {what} failed")))
    }
}

/// Dequantizes (if FP8) and returns the matrix as BF16 words.
pub fn bf16_words(w: W<'_>) -> std::borrow::Cow<'_, [u16]> {
    match w {
        W::Bf16 { data, .. } => std::borrow::Cow::Borrowed(data),
        W::Fp8 { rows, cols, .. } => {
            let mut out = vec![0u16; rows * cols];
            let mut row = vec![0f32; cols];
            for r in 0..rows {
                w.decode_row(r, &mut row);
                for (o, v) in out[r * cols..(r + 1) * cols].iter_mut().zip(&row) {
                    *o = (round_bf16(*v).to_bits() >> 16) as u16;
                }
            }
            std::borrow::Cow::Owned(out)
        }
    }
}

macro_rules! op {
    ($f:ident, $what:expr $(, $arg:expr)*) => {{
        let mut r = A(unsafe { mlx_array_new() });
        ok(unsafe { $f(&mut r.0 $(, $arg)*) }, $what)?;
        r
    }};
}

impl Gpu {
    /// `mem_limit` bounds MLX allocations (it waits and frees its cache
    /// before exceeding it); the buffer cache is kept small and nothing is
    /// wired, so GPU memory stays reclaimable by the OS.
    pub fn new(mem_limit: usize) -> io::Result<Gpu> {
        unsafe {
            mlx_set_error_handler(report, std::ptr::null_mut(), None);
            let mut prev = 0usize;
            mlx_set_memory_limit(&mut prev, mem_limit);
            mlx_set_cache_limit(&mut prev, 128 << 20);
            mlx_set_wired_limit(&mut prev, 0);
            let mut avail = false;
            ok(mlx_metal_is_available(&mut avail), "metal check")?;
            if !avail {
                return Err(io::Error::other("Metal GPU unavailable"));
            }
            let d = mlx_device_new_type(GPU, 0);
            let s = mlx_stream_new_device(d);
            mlx_device_free(d);
            Ok(Gpu { s, moe_k: std::sync::Mutex::new(Vec::new()), kern_k: std::sync::Mutex::new(Vec::new()) })
        }
    }

    fn arr<T>(&self, d: &[T], shape: &[i32], dtype: c_int) -> A {
        debug_assert_eq!(d.len(), shape.iter().product::<i32>() as usize);
        A(unsafe { mlx_array_new_data(d.as_ptr().cast(), shape.as_ptr(), shape.len() as c_int, dtype) })
    }

    pub fn upload_bf16(&self, d: &[u16], shape: &[i32]) -> A {
        self.arr(d, shape, BF16)
    }

    pub fn upload_f32(&self, d: &[f32], shape: &[i32]) -> A {
        self.arr(d, shape, F32)
    }

    fn read_f32(&self, a: &A) -> io::Result<Vec<f32>> {
        let c = op!(mlx_astype, "astype", a.0, F32, self.s);
        // Views (transposes, slices) are strided; force a row-major buffer before reading.
        let f = op!(mlx_contiguous, "contiguous", c.0, false, self.s);
        ok(unsafe { mlx_array_eval(f.0) }, "eval")?;
        let n = unsafe { mlx_array_size(f.0) };
        let p = unsafe { mlx_array_data_float32(f.0) };
        if p.is_null() {
            return Err(io::Error::other("MLX returned no data"));
        }
        Ok(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
    }

    fn read_i32(&self, a: &A) -> io::Result<Vec<i32>> {
        let c = op!(mlx_astype, "astype", a.0, I32, self.s);
        // Views (transposes, slices) are strided; force a row-major buffer before reading.
        let f = op!(mlx_contiguous, "contiguous", c.0, false, self.s);
        ok(unsafe { mlx_array_eval(f.0) }, "eval")?;
        let n = unsafe { mlx_array_size(f.0) };
        let p = unsafe { mlx_array_data_int32(f.0) };
        if p.is_null() {
            return Err(io::Error::other("MLX returned no data"));
        }
        Ok(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
    }

    fn reshape(&self, a: &A, shape: &[i32]) -> io::Result<A> {
        Ok(op!(mlx_reshape, "reshape", a.0, shape.as_ptr(), shape.len(), self.s))
    }

    fn permute(&self, a: &A, axes: &[i32]) -> io::Result<A> {
        Ok(op!(mlx_transpose_axes, "transpose", a.0, axes.as_ptr(), axes.len(), self.s))
    }

    /// `x [t, cols] @ w^T` in BF16 with f32 accumulation (activations rounded to BF16, as in the reference).
    pub fn gemm(&self, w: W, x: &[f32], t: usize) -> io::Result<Vec<f32>> {
        let (rows, cols) = (w.rows() as i32, w.cols() as i32);
        let words = bf16_words(w);
        let wa = self.upload_bf16(&words, &[rows, cols]);
        let xa = self.upload_f32(x, &[t as i32, cols]);
        let xb = op!(mlx_astype, "astype", xa.0, BF16, self.s);
        let wt = op!(mlx_transpose, "transpose", wa.0, self.s);
        let y = op!(mlx_matmul, "matmul", xb.0, wt.0, self.s);
        self.read_f32(&y)
    }

    /// QSA indexer: for `b` queries (`qi [b, heads, dim]`, normed + roped) and
    /// compressed keys `ck [g, dim]`, returns the top-`k` group ids per query
    /// (`[b, k]`) by `sum_h relu(q_h . k_g)`, with `mask [b, g]` (0 or -inf).
    pub fn index_topk(&self, ck: &A, g: usize, qi: &[f32], heads: usize, dim: usize, mask: &[f32], b: usize, k: usize) -> io::Result<Vec<i32>> {
        let q = self.upload_f32(qi, &[(b * heads) as i32, dim as i32]);
        let ckt = op!(mlx_transpose, "transpose", ck.0, self.s);
        let sc = op!(mlx_matmul, "matmul", q.0, ckt.0, self.s);
        let zero = A(unsafe { mlx_array_new_float(0.0) });
        let relu = op!(mlx_maximum, "maximum", sc.0, zero.0, self.s);
        let r3 = self.reshape(&relu, &[b as i32, heads as i32, g as i32])?;
        let sum = op!(mlx_sum_axis, "sum", r3.0, 1, false, self.s);
        let m = self.upload_f32(mask, &[b as i32, g as i32]);
        let masked = op!(mlx_add, "add", sum.0, m.0, self.s);
        let neg = op!(mlx_negative, "negative", masked.0, self.s);
        let part = op!(mlx_argpartition_axis, "argpartition", neg.0, (k - 1) as c_int, 1, self.s);
        let (start, stop, step) = ([0, 0], [b as i32, k as i32], [1, 1]);
        let top = op!(mlx_slice, "slice", part.0, start.as_ptr(), 2, stop.as_ptr(), 2, step.as_ptr(), 2, self.s);
        self.read_i32(&top)
    }

    /// Block-sparse GQA attention for a block of `b` queries sharing one
    /// gathered key set: `union [u]` token ids are gathered once from
    /// `k, v [p, kvh, hd]` (BF16, on device) and every query attends to its own
    /// subset through `mask [b, u]` (0 / -inf). `q [b, heads, hd]`; returns `[b, heads, hd]`.
    /// Neighbouring queries select mostly the same QSA blocks, so `u` stays
    /// close to the per-query budget and the gather traffic is paid once per block.
    #[allow(clippy::too_many_arguments)]
    pub fn block_attention(&self, k: &A, v: &A, kvh: usize, hd: usize, q: &[f32], heads: usize, union: &[i32], mask: &[f32], b: usize, scale: f32) -> io::Result<Vec<f32>> {
        let u = union.len() as i32;
        let (bi, kh, hdi, rep) = (b as i32, kvh as i32, hd as i32, (heads / kvh) as i32);
        let ia = self.arr(union, &[u], I32);
        let gather = |src: &A| -> io::Result<A> {
            let g = op!(mlx_take_axis, "take", src.0, ia.0, 0, self.s); // [u, kvh, hd]
            self.permute(&g, &[1, 0, 2]) // [kvh, u, hd]
        };
        let ks = gather(k)?;
        let vs = gather(v)?;
        let qa = self.upload_f32(q, &[bi, kh, rep, hdi]);
        let qp = self.permute(&qa, &[1, 0, 2, 3])?; // [kvh, b, rep, hd]
        let qr = self.reshape(&qp, &[kh, bi * rep, hdi])?;
        let qb = op!(mlx_astype, "astype", qr.0, BF16, self.s);
        let kt = self.permute(&ks, &[0, 2, 1])?; // [kvh, hd, u]
        let sc = op!(mlx_matmul, "matmul", qb.0, kt.0, self.s); // [kvh, b*rep, u]
        let sc32 = op!(mlx_astype, "astype", sc.0, F32, self.s);
        let sc4 = self.reshape(&sc32, &[kh, bi, rep, u])?;
        let scl = A(unsafe { mlx_array_new_float(scale) });
        let scaled = op!(mlx_multiply, "multiply", sc4.0, scl.0, self.s);
        let m = self.upload_f32(mask, &[1, bi, 1, u]);
        let masked = op!(mlx_add, "add", scaled.0, m.0, self.s);
        let p = op!(mlx_softmax_axis, "softmax", masked.0, -1, true, self.s);
        let pb = op!(mlx_astype, "astype", p.0, BF16, self.s);
        let p3 = self.reshape(&pb, &[kh, bi * rep, u])?;
        let o = op!(mlx_matmul, "matmul", p3.0, vs.0, self.s); // [kvh, b*rep, hd]
        let o4 = self.reshape(&o, &[kh, bi, rep, hdi])?;
        let ob = self.permute(&o4, &[1, 0, 2, 3])?; // [b, kvh, rep, hd]
        self.read_f32(&ob)
    }

    /// Decode-time MoE on the GPU for one token: the `k` selected FP8 experts
    /// (`data[e]` = gate_up `[2i, h]` then down `[h, i]`, E4M3, row-major;
    /// `scales[e]` = their 128x128 block scales, gate_up blocks then down blocks)
    /// applied to `x [h]` and combined with routing weights `wts`. Weights are
    /// decoded to FP16 in registers and multiplied in half precision with f32
    /// accumulation; the FP8 bytes are read once, straight from the expert cache.
    pub fn moe_fp8(&self, data: &[&[u8]], scales: &[&[f32]], wts: &[f32], x: &[f32], h: usize, i: usize) -> io::Result<Vec<f32>> {
        self.moe_experts(false, data, scales, wts, x, h, i)
    }

    /// Same as [`Gpu::moe_fp8`] for BF16 experts (`scales` ignored; math in f32).
    pub fn moe_bf16(&self, data: &[&[u8]], wts: &[f32], x: &[f32], h: usize, i: usize) -> io::Result<Vec<f32>> {
        self.moe_experts(true, data, &[], wts, x, h, i)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts(&self, bf16: bool, data: &[&[u8]], scales: &[&[f32]], wts: &[f32], x: &[f32], h: usize, i: usize) -> io::Result<Vec<f32>> {
        let xa = self.upload_f32(x, &[h as i32]);
        let y = self.moe_arr(bf16, data, scales, wts, &xa, h, i)?;
        // The kernel output is already a contiguous f32 buffer: evaluate and copy it out directly.
        ok(unsafe { mlx_array_eval(y.0) }, "eval")?;
        let p = unsafe { mlx_array_data_float32(y.0) };
        if p.is_null() {
            return Err(io::Error::other("MLX returned no data"));
        }
        Ok(unsafe { std::slice::from_raw_parts(p, h) }.to_vec())
    }

    /// Lazy MoE for one token on a device input `xa [h]`; returns `y [h]` without evaluating.
    /// The expert buffers are wrapped in place, so they must stay alive until `y` is evaluated.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_arr(&self, bf16: bool, data: &[&[u8]], scales: &[&[f32]], wts: &[f32], xa: &A, h: usize, i: usize) -> io::Result<A> {
        let ws: Vec<A> = data.iter().map(|d| self.wrap_u8(d)).collect();
        let wr: Vec<&A> = ws.iter().collect();
        self.moe_arr_w(bf16, &wr, scales, wts, xa, h, i)
    }

    /// Wraps an expert buffer in place (no copy); the buffer must outlive every use of the array.
    pub fn wrap_u8(&self, d: &[u8]) -> A {
        let shape = [d.len() as c_int];
        A(unsafe { mlx_array_new_data_managed(d.as_ptr() as *mut c_void, shape.as_ptr(), 1, U8, no_free) })
    }

    /// As `moe_arr`, with the expert buffers already wrapped (e.g. kept per cache entry).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_arr_w(&self, bf16: bool, ws: &[&A], scales: &[&[f32]], wts: &[f32], xa: &A, h: usize, i: usize) -> io::Result<A> {
        let k = ws.len();
        if h % 128 != 0 || i % 128 != 0 {
            return Err(io::Error::other("moe_fp8 needs 128-aligned shapes"));
        }
        let (k1, k2) = self.moe_kernels(bf16, k, h, i)?;
        let mut sc = Vec::new();
        for s in scales {
            sc.extend_from_slice(s);
        }
        if sc.is_empty() {
            sc.push(1.0);
        }
        let sa = self.upload_f32(&sc, &[sc.len() as i32]);
        let wa = self.upload_f32(wts, &[k as i32]);
        let run = |kern: H, ins: &[&A], out: i32, threads: i32| -> io::Result<A> {
            unsafe {
                let v = mlx_vector_array_new();
                for a in ins {
                    mlx_vector_array_append_value(v, a.0);
                }
                let cfg = mlx_fast_metal_kernel_config_new();
                let shape = [out];
                mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.as_ptr(), 1, F32);
                mlx_fast_metal_kernel_config_set_grid(cfg, threads, 1, 1);
                mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
                mlx_fast_metal_kernel_config_set_verbose(cfg, std::env::var_os("MOE_GPU_DEBUG").is_some());
                let mut outs = mlx_vector_array_new();
                let rc = mlx_fast_metal_kernel_apply(&mut outs, kern, v, cfg, self.s);
                mlx_fast_metal_kernel_config_free(cfg);
                mlx_vector_array_free(v);
                if rc != 0 {
                    mlx_vector_array_free(outs);
                    return Err(io::Error::other("MLX metal kernel failed"));
                }
                let mut r = A(mlx_array_new());
                mlx_vector_array_get(&mut r.0, outs, 0);
                mlx_vector_array_free(outs);
                Ok(r)
            }
        };
        let mut ins: Vec<&A> = ws.to_vec();
        ins.push(&sa);
        ins.push(xa);
        let act = run(k1, &ins, (k * i) as i32, (k * i * 32) as i32)?;
        let mut ins2: Vec<&A> = ws.to_vec();
        ins2.push(&sa);
        ins2.push(&act);
        ins2.push(&wa);
        run(k2, &ins2, h as i32, (h * 32) as i32)
    }

    fn moe_kernels(&self, bf16: bool, k: usize, h: usize, i: usize) -> io::Result<(H, H)> {
        let mut g = self.moe_k.lock().unwrap();
        if let Some(&(a, b, ..)) = g.iter().find(|c| (c.2, c.3, c.4, c.5) == (bf16, k, h, i)) {
            return Ok((a, b));
        }
        let gus = (2 * i / 128) * (h / 128);
        let nsc = gus + (h / 128) * (i / 128);
        let pick = (0..k).map(|e| format!("e == {e} ? w{e} : ")).collect::<String>() + "w0";
        let header = r#"
inline half4 fp8x4(uchar4 b) {
    half4 r;
    for (int q = 0; q < 4; q++) {
        uint v = b[q];
        uint e = (v >> 3) & 15u, m = v & 7u;
        float f = e == 0u ? float(m) * 0.001953125f : as_type<float>(((e + 120u) << 23) | (m << 20));
        r[q] = half((v & 128u) ? -f : f);
    }
    return r;
}
inline float4 bf16x4(const device uchar* p) {
    ushort4 b = *((const device ushort4*)p);
    return float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16), as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
}
"#;
        // Kernel 1: one SIMD group per (expert, j); lanes cover one 128-column scale block per step.
        let src1 = format!(
            r#"
uint gid = thread_position_in_grid.x;
uint lane = gid & 31u;
uint r = gid >> 5;
if (r >= {k}u * {i}u) return;
uint e = r / {i}u, j = r % {i}u;
const device uchar* W = {pick};
auto S = sc + e * {nsc}u;
float ag = 0.0f, au = 0.0f;
for (uint cb = 0; cb < {hb}u; cb++) {{
    uint c = cb * 128u + lane * 4u;
    {load1}
}}
ag = simd_sum(ag);
au = simd_sum(au);
if (lane == 0u) act[r] = ag / (1.0f + exp(-ag)) * au;
"#,
            hb = h / 128,
            load1 = if bf16 {
                format!("float4 xv = float4(x[c], x[c + 1], x[c + 2], x[c + 3]);\n    ag += dot(bf16x4(W + (j * {h}u + c) * 2u), xv);\n    au += dot(bf16x4(W + ((j + {i}u) * {h}u + c) * 2u), xv);")
            } else {
                format!("half4 xv = half4(float4(x[c], x[c + 1], x[c + 2], x[c + 3]));\n    ag += float(dot(fp8x4(*((const device uchar4*)(W + j * {h}u + c))), xv)) * S[(j / 128u) * {hb}u + cb];\n    au += float(dot(fp8x4(*((const device uchar4*)(W + (j + {i}u) * {h}u + c))), xv)) * S[((j + {i}u) / 128u) * {hb}u + cb];", hb = h / 128)
            },
            nsc = if bf16 { 0 } else { nsc },
        );
        // Kernel 2: one SIMD group per output row, summing all experts with their routing weights.
        let src2 = format!(
            r#"
uint gid = thread_position_in_grid.x;
uint lane = gid & 31u;
uint r = gid >> 5;
if (r >= {h}u) return;
float acc = 0.0f;
for (uint e = 0; e < {k}u; e++) {{
    const device uchar* W = ({pick}) + {gu}u;
    auto S = sc + e * {nsc}u + {gus}u;
    float a = 0.0f;
    for (uint cb = 0; cb < {ib}u; cb++) {{
        uint c = cb * 128u + lane * 4u;
        const device float* av = act + e * {i}u + c;
        {load2}
    }}
    acc += wt[e] * a;
}}
acc = simd_sum(acc);
if (lane == 0u) y[r] = acc;
"#,
            ib = i / 128,
            gu = if bf16 { 4 * i * h } else { 2 * i * h },
            load2 = if bf16 {
                format!("float4 xv = float4(av[0], av[1], av[2], av[3]);\n        a += dot(bf16x4(W + (r * {i}u + c) * 2u), xv);")
            } else {
                format!("half4 xv = half4(float4(av[0], av[1], av[2], av[3]));\n        a += float(dot(fp8x4(*((const device uchar4*)(W + r * {i}u + c))), xv)) * S[(r / 128u) * {ib}u + cb];", ib = i / 128)
            },
            nsc = if bf16 { 0 } else { nsc },
            gus = if bf16 { 0 } else { gus },
        );
        let mk = |name: &str, ins: &[String], out: &str, src: &str| -> io::Result<H> {
            let c = |s: &str| std::ffi::CString::new(s).unwrap();
            unsafe {
                let vi = mlx_vector_string_new();
                let cs: Vec<_> = ins.iter().map(|s| c(s)).collect();
                for s in &cs {
                    mlx_vector_string_append_value(vi, s.as_ptr());
                }
                let vo = mlx_vector_string_new();
                let o = c(out);
                mlx_vector_string_append_value(vo, o.as_ptr());
                let (n, sr, hd) = (c(name), c(src), c(header));
                let kern = mlx_fast_metal_kernel_new(n.as_ptr(), vi, vo, sr.as_ptr(), hd.as_ptr(), true, false);
                mlx_vector_string_free(vi);
                mlx_vector_string_free(vo);
                if kern.0.is_null() {
                    return Err(io::Error::other("cannot build metal kernel"));
                }
                Ok(kern)
            }
        };
        let mut in1: Vec<String> = (0..k).map(|e| format!("w{e}")).collect();
        in1.extend(["sc".to_string(), "x".to_string()]);
        let mut in2: Vec<String> = (0..k).map(|e| format!("w{e}")).collect();
        in2.extend(["sc".to_string(), "act".to_string(), "wt".to_string()]);
        let tag = if bf16 { "bf16" } else { "fp8" };
        let a = mk(&format!("moe_{tag}_gate_up_{k}_{h}_{i}"), &in1, "act", &src1)?;
        let b = mk(&format!("moe_{tag}_down_{k}_{h}_{i}"), &in2, "y", &src2)?;
        g.push((a, b, bf16, k, h, i));
        Ok((a, b))
    }

    // ---- Small tensor API for the GPU decode path (all lazy until `eval`/`read`). ----

    /// Wraps BF16 words without copying when the buffer is page-aligned and page-sized
    /// (`d` may include padding beyond the logical matrix); otherwise copies.
    pub fn wrap_u16(&self, d: &[u16]) -> A {
        let shape = [d.len() as c_int];
        if (d.as_ptr() as usize) % 16384 == 0 && (d.len() * 2) % 16384 == 0 {
            A(unsafe { mlx_array_new_data_managed(d.as_ptr() as *mut c_void, shape.as_ptr(), 1, U16, no_free) })
        } else {
            self.arr(d, &shape, U16)
        }
    }
    pub fn vec(&self, d: &[f32]) -> A {
        self.upload_f32(d, &[d.len() as i32])
    }
    pub fn scalar(&self, v: f32) -> A {
        A(unsafe { mlx_array_new_float(v) })
    }
    pub fn add(&self, a: &A, b: &A) -> io::Result<A> {
        Ok(op!(mlx_add, "add", a.0, b.0, self.s))
    }
    pub fn sub(&self, a: &A, b: &A) -> io::Result<A> {
        Ok(op!(mlx_subtract, "subtract", a.0, b.0, self.s))
    }
    pub fn mul(&self, a: &A, b: &A) -> io::Result<A> {
        Ok(op!(mlx_multiply, "multiply", a.0, b.0, self.s))
    }
    pub fn div(&self, a: &A, b: &A) -> io::Result<A> {
        Ok(op!(mlx_divide, "divide", a.0, b.0, self.s))
    }
    pub fn sigmoid(&self, a: &A) -> io::Result<A> {
        Ok(op!(mlx_sigmoid, "sigmoid", a.0, self.s))
    }
    pub fn exp(&self, a: &A) -> io::Result<A> {
        Ok(op!(mlx_exp, "exp", a.0, self.s))
    }
    pub fn rsqrt(&self, a: &A) -> io::Result<A> {
        Ok(op!(mlx_rsqrt, "rsqrt", a.0, self.s))
    }
    pub fn square(&self, a: &A) -> io::Result<A> {
        Ok(op!(mlx_square, "square", a.0, self.s))
    }
    pub fn silu(&self, a: &A) -> io::Result<A> {
        let g = self.sigmoid(a)?;
        self.mul(a, &g)
    }
    /// log(1 + e^x)
    pub fn softplus(&self, a: &A) -> io::Result<A> {
        let z = self.scalar(0.0);
        Ok(op!(mlx_logaddexp, "logaddexp", a.0, z.0, self.s))
    }
    pub fn shape(&self, a: &A, shape: &[i32]) -> io::Result<A> {
        self.reshape(a, shape)
    }
    pub fn axes(&self, a: &A, axes: &[i32]) -> io::Result<A> {
        self.permute(a, axes)
    }
    /// `a[start..stop]` along every axis (`start`/`stop` per axis).
    pub fn slice(&self, a: &A, start: &[i32], stop: &[i32]) -> io::Result<A> {
        let step = vec![1i32; start.len()];
        Ok(op!(mlx_slice, "slice", a.0, start.as_ptr(), start.len(), stop.as_ptr(), stop.len(), step.as_ptr(), step.len(), self.s))
    }
    pub fn concat(&self, parts: &[&A], axis: i32) -> io::Result<A> {
        unsafe {
            let v = mlx_vector_array_new();
            for p in parts {
                mlx_vector_array_append_value(v, p.0);
            }
            let mut r = A(mlx_array_new());
            let rc = mlx_concatenate_axis(&mut r.0, v, axis, self.s);
            mlx_vector_array_free(v);
            ok(rc, "concatenate")?;
            Ok(r)
        }
    }
    pub fn sum(&self, a: &A, axis: i32, keep: bool) -> io::Result<A> {
        Ok(op!(mlx_sum_axis, "sum", a.0, axis, keep, self.s))
    }
    pub fn mean(&self, a: &A, axis: i32, keep: bool) -> io::Result<A> {
        Ok(op!(mlx_mean_axis, "mean", a.0, axis, keep, self.s))
    }
    pub fn take(&self, a: &A, idx: &[i32], axis: i32) -> io::Result<A> {
        let ia = self.arr(idx, &[idx.len() as i32], I32);
        Ok(op!(mlx_take_axis, "take", a.0, ia.0, axis, self.s))
    }
    pub fn matmul(&self, a: &A, b: &A) -> io::Result<A> {
        Ok(op!(mlx_matmul, "matmul", a.0, b.0, self.s))
    }
    /// RMSNorm over the last axis: `x * rsqrt(mean(x^2) + eps) * w`.
    pub fn rms_norm(&self, x: &A, w: &A, eps: f32) -> io::Result<A> {
        Ok(op!(mlx_fast_rms_norm, "rms_norm", x.0, w.0, eps, self.s))
    }
    /// Evaluates several arrays in one submission.
    pub fn eval(&self, xs: &[&A]) -> io::Result<()> {
        unsafe {
            let v = mlx_vector_array_new();
            for a in xs {
                mlx_vector_array_append_value(v, a.0);
            }
            let rc = mlx_eval(v);
            mlx_vector_array_free(v);
            ok(rc, "eval")
        }
    }
    /// Copies out a contiguous f32 array (evaluating it if needed), without extra ops.
    pub fn data(&self, a: &A, n: usize) -> io::Result<Vec<f32>> {
        ok(unsafe { mlx_array_eval(a.0) }, "eval")?;
        let p = unsafe { mlx_array_data_float32(a.0) };
        if p.is_null() {
            return Err(io::Error::other("MLX returned no data"));
        }
        Ok(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
    }
    /// Starts evaluating `a` without waiting.
    pub fn submit(&self, a: &A) -> io::Result<()> {
        unsafe {
            let v = mlx_vector_array_new();
            mlx_vector_array_append_value(v, a.0);
            let rc = mlx_async_eval(v);
            mlx_vector_array_free(v);
            ok(rc, "async_eval")
        }
    }
    pub fn read(&self, a: &A) -> io::Result<Vec<f32>> {
        self.read_f32(a)
    }

    /// Builds (once, cached by `name`) a custom Metal kernel whose body is `src`.
    pub fn kernel(&self, name: &str, inputs: &[&str], outputs: &[&str], src: &str) -> io::Result<H> {
        let mut g = self.kern_k.lock().unwrap();
        if let Some((_, k)) = g.iter().find(|e| e.0 == name) {
            return Ok(*k);
        }
        let k = unsafe {
            let c = |s: &str| std::ffi::CString::new(s).unwrap();
            let vi = mlx_vector_string_new();
            let ni: Vec<_> = inputs.iter().map(|n| c(n)).collect();
            for n in &ni {
                mlx_vector_string_append_value(vi, n.as_ptr());
            }
            let vo = mlx_vector_string_new();
            let no: Vec<_> = outputs.iter().map(|n| c(n)).collect();
            for n in &no {
                mlx_vector_string_append_value(vo, n.as_ptr());
            }
            let (nm, sr, hd) = (c(name), c(src), c(""));
            let k = mlx_fast_metal_kernel_new(nm.as_ptr(), vi, vo, sr.as_ptr(), hd.as_ptr(), true, false);
            mlx_vector_string_free(vi);
            mlx_vector_string_free(vo);
            k
        };
        if k.0.is_null() {
            return Err(io::Error::other(format!("cannot build kernel {name}")));
        }
        g.push((name.to_owned(), k));
        Ok(k)
    }

    /// Launches `k` over `grid` threads (threadgroups of `tg`); f32 outputs of the given lengths.
    pub fn launch(&self, k: H, ins: &[&A], outs: &[usize], grid: usize, tg: usize) -> io::Result<Vec<A>> {
        self.launch_dt(k, ins, outs, grid, tg, F32)
    }

    fn launch_dt(&self, k: H, ins: &[&A], outs: &[usize], grid: usize, tg: usize, dt: c_int) -> io::Result<Vec<A>> {
        unsafe {
            let v = mlx_vector_array_new();
            for a in ins {
                mlx_vector_array_append_value(v, a.0);
            }
            let cfg = mlx_fast_metal_kernel_config_new();
            for &n in outs {
                let shape = [n as c_int];
                mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.as_ptr(), 1, dt);
            }
            mlx_fast_metal_kernel_config_set_grid(cfg, grid as c_int, 1, 1);
            mlx_fast_metal_kernel_config_set_thread_group(cfg, tg as c_int, 1, 1);
            mlx_fast_metal_kernel_config_set_verbose(cfg, std::env::var_os("MOE_GPU_DEBUG").is_some());
            let mut o = mlx_vector_array_new();
            let rc = mlx_fast_metal_kernel_apply(&mut o, k, v, cfg, self.s);
            mlx_fast_metal_kernel_config_free(cfg);
            mlx_vector_array_free(v);
            if rc != 0 {
                mlx_vector_array_free(o);
                return Err(io::Error::other("metal kernel launch failed"));
            }
            let mut r = Vec::new();
            for i in 0..outs.len() {
                let mut a = A(mlx_array_new());
                mlx_vector_array_get(&mut a.0, o, i);
                r.push(a);
            }
            mlx_vector_array_free(o);
            Ok(r)
        }
    }

    /// `y [rows] = W x` for a BF16 matrix `w` (wrapped words, row-major `[rows, cols]`, possibly padded)
    /// with f32 accumulation. `pro` transforms the input element `x[c]` on load:
    /// "" (none), "silu_n" (`silu(x / n)` with `n = arg`), "swiglu" (`silu(x[c]) * x[c + cols]`).
    pub fn gemv_p(&self, w: &A, rows: usize, cols: usize, x: &A, pro: &str, arg: f32) -> io::Result<A> {
        if cols % 128 != 0 {
            return Err(io::Error::other(format!("gemv needs cols % 128 == 0 (cols {cols})")));
        }
        let xv = match pro {
            "" => "float4(x[c], x[c + 1], x[c + 2], x[c + 3])".to_owned(),
            "silu_n" => format!("SN(x[c] * {arg:e}f, x[c + 1] * {arg:e}f, x[c + 2] * {arg:e}f, x[c + 3] * {arg:e}f)"),
            "swiglu" => format!("SN(x[c], x[c + 1], x[c + 2], x[c + 3]) * float4(x[c + {cols}u], x[c + 1 + {cols}u], x[c + 2 + {cols}u], x[c + 3 + {cols}u])"),
            _ => return Err(io::Error::other("unknown gemv prologue")),
        };
        let src = format!(
            r#"
#define SV(v) ((v) / (1.0f + metal::exp(-(v))))
#define SN(a, b, c2, d) float4(SV(a), SV(b), SV(c2), SV(d))
uint gid = thread_position_in_grid.x;
uint lane = gid & 31u;
uint r = gid >> 5;
if (r >= {rows}u) return;
const device ushort* wr = w + (ulong)r * {cols}u;
float acc = 0.0f;
for (uint c = lane * 4u; c < {cols}u; c += 128u) {{
    ushort4 b = *((const device ushort4*)(wr + c));
    float4 wv = float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16), as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
    acc += dot(wv, {xv});
}}
acc = simd_sum(acc);
if (lane == 0u) y[r] = acc;
"#
        );
        let name = format!("gemv_{pro}_{}_{rows}_{cols}", arg.to_bits());
        let k = self.kernel(&name, &["w", "x"], &["y"], &src)?;
        Ok(self.launch(k, &[w, x], &[rows], rows * 32, 256)?.remove(0))
    }

    /// Prefill experts (FP8) for up to 16 experts at once. Rows `x [N, h]` are grouped by expert
    /// (`st [k+1]` row offsets), `wt [N]` routing weights; returns `y [N*h]` f32 (weighted outputs).
    /// The experts are dequantized to FP16 on the GPU and multiplied with MLX's gather_mm.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill(&self, ws: &[&A], sc: &[f32], st: &[i32], x: &[f32], wt: &[f32], h: usize, i: usize) -> io::Result<A> {
        let k = ws.len();
        let n = wt.len();
        let (hb, ib) = (h / 128, i / 128);
        let gus = (2 * i / 128) * hb;
        let nsc = gus + hb * ib;
        let pick = (0..k).map(|e| format!("e == {e} ? w{e} : ")).collect::<String>() + "w0";
        let (gu, dn) = (2 * i * h, h * i);
        let src = format!(
            r#"
uint gid = thread_position_in_grid.x;
uint per = {tot}u / 4u;
if (gid >= {k}u * per) return;
uint e = gid / per;
uint o = (gid % per) * 4u;
const device uchar* W = {pick};
uchar4 b = *((const device uchar4*)(W + o));
float s;
if (o < {gu}u) {{
    uint r = o / {h}u, c = o % {h}u;
    s = sc[e * {nsc}u + (r / 128u) * {hb}u + c / 128u];
}} else {{
    uint r = (o - {gu}u) / {i}u, c = (o - {gu}u) % {i}u;
    s = sc[e * {nsc}u + {gus}u + (r / 128u) * {ib}u + c / 128u];
}}
for (uint q = 0; q < 4u; q++) {{
    uint v = b[q];
    uint ex = (v >> 3) & 15u, m = v & 7u;
    float f = ex == 0u ? float(m) * 0.001953125f : as_type<float>(((ex + 120u) << 23) | (m << 20));
    f = (v & 128u) ? -f : f;
    uint oo = o + q;
    if (oo < {gu}u) wgu[e * {gu}u + oo] = half(f * s);
    else wd[e * {dn}u + oo - {gu}u] = half(f * s);
}}
"#,
            tot = gu + dn
        );
        let wn: Vec<String> = (0..k).map(|e| format!("w{e}")).collect();
        let mut names: Vec<&str> = wn.iter().map(|s| s.as_str()).collect();
        names.push("sc");
        let kd = self.kernel(&format!("pfdq_{k}_{h}_{i}"), &names, &["wgu", "wd"], &src)?;
        let sa = self.upload_f32(sc, &[sc.len() as i32]);
        let mut ins: Vec<&A> = ws.to_vec();
        ins.push(&sa);
        let mut w = self.launch_dt(kd, &ins, &[k * gu, k * dn], k * (gu + dn) / 4, 256, F16)?;
        let wd = w.pop().unwrap();
        let wgu = w.pop().unwrap();
        let (ki, hi, ii, ni) = (k as i32, h as i32, i as i32, n as i32);
        let wgu_t = self.permute(&self.reshape(&wgu, &[ki, 2 * ii, hi])?, &[0, 2, 1])?;
        let wd_t = self.permute(&self.reshape(&wd, &[ki, hi, ii])?, &[0, 2, 1])?;
        let idx: Vec<u32> = (0..k).flat_map(|e| std::iter::repeat_n(e as u32, (st[e + 1] - st[e]) as usize)).collect();
        let ia = self.arr(&idx, &[ni], U32);
        let xa = self.upload_f32(x, &[ni, 1, hi]);
        let xh = op!(mlx_astype, "astype", xa.0, F16, self.s);
        let gmm = |a: &A, b: &A| -> io::Result<A> {
            let mut r = A(unsafe { mlx_array_new() });
            ok(unsafe { mlx_gather_mm(&mut r.0, a.0, b.0, H(std::ptr::null_mut()), ia.0, true, self.s) }, "gather_mm")?;
            Ok(r)
        };
        let g = gmm(&xh, &wgu_t)?;
        let g32 = op!(mlx_astype, "astype", g.0, F32, self.s);
        let gate = self.slice(&g32, &[0, 0, 0], &[ni, 1, ii])?;
        let up = self.slice(&g32, &[0, 0, ii], &[ni, 1, 2 * ii])?;
        let act = self.mul(&self.silu(&gate)?, &up)?;
        let acth = op!(mlx_astype, "astype", act.0, F16, self.s);
        let y = gmm(&acth, &wd_t)?;
        let y32 = op!(mlx_astype, "astype", y.0, F32, self.s);
        let wa = self.upload_f32(wt, &[ni, 1, 1]);
        let yw = self.mul(&y32, &wa)?;
        let c = op!(mlx_contiguous, "contiguous", yw.0, false, self.s);
        self.reshape(&c, &[ni * hi])
    }

    pub fn gemv(&self, w: &A, rows: usize, cols: usize, x: &A) -> io::Result<A> {
        self.gemv_p(w, rows, cols, x, "", 0.0)
    }

    pub fn clear_cache(&self) {
        unsafe { mlx_clear_cache() };
    }

    /// (active, peak) bytes held by MLX.
    pub fn memory(&self) -> (usize, usize) {
        let (mut a, mut p) = (0usize, 0usize);
        unsafe {
            mlx_get_active_memory(&mut a);
            mlx_get_peak_memory(&mut p);
        }
        (a, p)
    }
}
