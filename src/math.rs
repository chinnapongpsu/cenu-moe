//! CPU kernels: BF16/FP8 matrix products (multi-threaded), norms, activations.
//!
//! Everything accumulates in f32. Weights stay in their checkpoint encoding
//! (BF16 or FP8-E4M3 with 128x128 block scales) and are decoded one row at a
//! time, so resident memory is the checkpoint size, not 2x.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

static THREADS: AtomicUsize = AtomicUsize::new(0);

pub fn set_threads(n: usize) {
    THREADS.store(n.max(1), Ordering::Relaxed);
}

pub fn threads() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism().map_or(4, |n| n.get()),
        n => n,
    }
}

#[inline]
pub fn bf16(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Round-to-nearest-even to BF16 precision.
#[inline]
pub fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1))) & 0xffff_0000)
}

pub fn bf16_vec(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| bf16(u16::from_le_bytes([c[0], c[1]]))).collect()
}

pub fn u16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// FP8 E4M3 (fn variant: no infinities, 0x7f/0xff are NaN) decode table.
pub fn fp8_table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let sign = if i & 0x80 != 0 { -1.0 } else { 1.0 };
            let exp = ((i >> 3) & 0xf) as i32;
            let man = (i & 7) as f32;
            *v = if i & 0x7f == 0x7f {
                f32::NAN
            } else if exp == 0 {
                sign * man / 8.0 * 2f32.powi(-6)
            } else {
                sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
            };
        }
        t
    })
}

/// A row-addressable weight matrix `[rows, cols]` in checkpoint encoding.
#[derive(Clone, Copy)]
pub enum W<'a> {
    Bf16 { data: &'a [u16], rows: usize, cols: usize },
    /// `scale` is `[ceil(rows/128), ceil(cols/128)]`, multiplied in (`weight_scale_inv`).
    Fp8 { data: &'a [u8], scale: &'a [f32], rows: usize, cols: usize },
}

impl<'a> W<'a> {
    pub fn rows(&self) -> usize {
        match *self {
            W::Bf16 { rows, .. } | W::Fp8 { rows, .. } => rows,
        }
    }
    pub fn cols(&self) -> usize {
        match *self {
            W::Bf16 { cols, .. } | W::Fp8 { cols, .. } => cols,
        }
    }
    /// Rows `[start, start+n)` as a sub-matrix.
    #[allow(dead_code)]
    pub fn slice(&self, start: usize, n: usize) -> W<'a> {
        match *self {
            W::Bf16 { data, cols, .. } => W::Bf16 { data: &data[start * cols..(start + n) * cols], rows: n, cols },
            W::Fp8 { data, scale, cols, .. } => {
                assert!(start % 128 == 0, "fp8 slices must be block aligned");
                let bc = cols.div_ceil(128);
                W::Fp8 { data: &data[start * cols..(start + n) * cols], scale: &scale[start / 128 * bc..], rows: n, cols }
            }
        }
    }
    #[inline]
    pub fn decode_row(&self, r: usize, out: &mut [f32]) {
        self.decode(r, out)
    }
    #[inline]
    fn decode(&self, r: usize, out: &mut [f32]) {
        match *self {
            W::Bf16 { data, cols, .. } => {
                for (o, &w) in out.iter_mut().zip(&data[r * cols..(r + 1) * cols]) {
                    *o = bf16(w);
                }
            }
            W::Fp8 { data, scale, cols, .. } => {
                let t = fp8_table();
                let bc = cols.div_ceil(128);
                let srow = &scale[r / 128 * bc..r / 128 * bc + bc];
                let row = &data[r * cols..(r + 1) * cols];
                for (b, s) in srow.iter().enumerate() {
                    let end = ((b + 1) * 128).min(cols);
                    for c in b * 128..end {
                        out[c] = t[row[c] as usize] * s;
                    }
                }
            }
        }
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 16];
    let chunks = n / 16;
    for i in 0..chunks {
        let (x, y) = (&a[i * 16..i * 16 + 16], &b[i * 16..i * 16 + 16]);
        for j in 0..16 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 16..n {
        s += a[i] * b[i];
    }
    s
}

/// `x [t, cols] @ w^T -> [t, rows]`, parallel over output rows.
pub fn matmul(w: W, x: &[f32], t: usize) -> Vec<f32> {
    let (rows, cols) = (w.rows(), w.cols());
    debug_assert_eq!(x.len(), t * cols);
    let n = threads().min(rows.div_ceil(64)).max(1);
    let per = rows.div_ceil(n);
    let mut out = vec![0f32; t * rows];
    let parts: Vec<Vec<f32>> = if n == 1 {
        vec![rows_block(w, x, t, 0, rows)]
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..n)
                .map(|i| {
                    let (a, b) = (i * per, ((i + 1) * per).min(rows));
                    s.spawn(move || rows_block(w, x, t, a, b))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    for (i, p) in parts.iter().enumerate() {
        let a = i * per;
        let m = p.len() / t.max(1);
        for ti in 0..t {
            out[ti * rows + a..ti * rows + a + m].copy_from_slice(&p[ti * m..(ti + 1) * m]);
        }
    }
    out
}

/// Single-threaded `matmul`, for callers that parallelise at a coarser grain.
pub fn matmul_st(w: W, x: &[f32], t: usize) -> Vec<f32> {
    let p = rows_block(w, x, t, 0, w.rows());
    if t <= 1 {
        return p;
    }
    let rows = w.rows();
    let mut out = vec![0f32; t * rows];
    for ti in 0..t {
        out[ti * rows..(ti + 1) * rows].copy_from_slice(&p[ti * rows..(ti + 1) * rows]);
    }
    out
}

fn rows_block(w: W, x: &[f32], t: usize, a: usize, b: usize) -> Vec<f32> {
    let cols = w.cols();
    let m = b.saturating_sub(a);
    let mut out = vec![0f32; t * m];
    let mut row = vec![0f32; cols];
    for r in a..b {
        w.decode(r, &mut row);
        for ti in 0..t {
            out[ti * m + r - a] = dot(&row, &x[ti * cols..(ti + 1) * cols]);
        }
    }
    out
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Qwen RMSNorm with `(1 + w)` scaling, applied independently to each
/// `group`-sized slice of `x` (group == w.len() for a plain norm).
pub fn rms_norm_1p(x: &mut [f32], w: &[f32], group: usize, eps: f32) {
    for (gi, g) in x.chunks_mut(group).enumerate() {
        let ms = g.iter().map(|v| v * v).sum::<f32>() / group as f32;
        let r = 1.0 / (ms + eps).sqrt();
        let wg = &w[(gi * group) % w.len()..];
        for (v, w) in g.iter_mut().zip(wg) {
            *v = *v * r * (1.0 + w);
        }
    }
}

pub fn l2_normalize(x: &mut [f32], eps: f32) {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x {
        *v *= r;
    }
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    for v in x.iter_mut() {
        *v /= s;
    }
}

/// Partial rotary embedding (rotate-half convention) on the first `2*half`
/// dims of `x`, with `cos/sin` of length `half`.
pub fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos[i] - b * sin[i];
        x[i + half] = b * cos[i] + a * sin[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_table_known_values() {
        let t = fp8_table();
        assert_eq!(t[0x38], 1.0); // exp 7, man 0
        assert_eq!(t[0xb8], -1.0);
        assert_eq!(t[0x7e], 448.0); // max finite
        assert_eq!(t[0x01], 2f32.powi(-9)); // smallest subnormal
        assert!(t[0x7f].is_nan());
    }

    #[test]
    fn matmul_matches_naive() {
        let (rows, cols, t) = (300, 70, 3);
        let w: Vec<u16> = (0..rows * cols).map(|i| (f32::to_bits((i % 13) as f32 - 6.0) >> 16) as u16).collect();
        let x: Vec<f32> = (0..t * cols).map(|i| (i % 7) as f32 * 0.5).collect();
        let y = matmul(W::Bf16 { data: &w, rows, cols }, &x, t);
        for ti in 0..t {
            for r in 0..rows {
                let e: f32 = (0..cols).map(|c| bf16(w[r * cols + c]) * x[ti * cols + c]).sum();
                assert!((y[ti * rows + r] - e).abs() < 1e-3);
            }
        }
    }
}
