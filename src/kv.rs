//! Per-layer key/value storage for the full-attention (QSA) layers.
//!
//! A token's record is `[k (kvh*hd) | v (kvh*hd)]`. Three placements:
//! - `RamF32`: exact f32, for correctness checks;
//! - `Ram`: BF16 (as in the reference implementation), 2 KB/token/layer;
//! - `Ssd`: BF16 records appended to a scratch file. Decode reads only the
//!   blocks the QSA indexer selected (groups of `group` tokens, one positioned
//!   read each), through an LRU block cache, so a 256k-token context needs
//!   only the compressed indexer keys resident.

use crate::math::{bf16, round_bf16};
use crate::st::no_cache;
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum KvMode {
    RamF32,
    Ram,
    /// FP8 (E4M3) with one f32 scale per token, per K/V, per head: 1 KB/token/layer (half of BF16).
    RamFp8,
    Ssd(PathBuf),
}

/// E4M3 bit pattern for `x` (|x| <= 448 expected; saturates), round to nearest.
fn to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if !(a > 0.0) {
        return sign;
    }
    let a = a.min(448.0);
    let mut e = a.log2().floor() as i32;
    if e < -6 {
        // Subnormal: m * 2^-9, m in 0..=7 (8 rolls into the smallest normal).
        let m = (a * 512.0).round() as u8;
        return sign | m.min(8);
    }
    let mut m = ((a / (e as f32).exp2() - 1.0) * 8.0).round() as i32;
    if m == 8 {
        m = 0;
        e += 1;
    }
    let code = (((e + 7) as u8) << 3) | m as u8;
    sign | code.min(0x7E)
}

fn e4m3_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let (s, e, m) = ((i >> 7) & 1, (i >> 3) & 15, i & 7);
            let mag = if e == 0 { m as f32 * (2f32).powi(-9) } else { (1.0 + m as f32 / 8.0) * (2f32).powi(e as i32 - 7) };
            *v = if s == 1 { -mag } else { mag };
        }
        t[0x7F] = f32::NAN;
        t[0xFF] = f32::NAN;
        t
    })
}

#[derive(Default, Clone, Debug)]
pub struct KvStats {
    pub block_hits: u64,
    pub block_reads: u64,
    pub bytes_read: u64,
}

enum Data {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    /// Records of E4M3 bytes `[n, 2*width]` and scales `[n, 2*heads]` (K heads then V heads).
    Fp8 { q: Vec<u8>, sc: Vec<f32>, hd: usize },
    Ssd { writer: File, reader: File, path: PathBuf, cache: HashMap<usize, Arc<Vec<u16>>>, order: VecDeque<usize>, cap: usize },
}

/// Head size used to group FP8 scales (set by the model before creating sessions).
pub static HEAD_DIM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(128);

/// Quantizes `x` in head-sized pieces: pushes bytes to `q`, one scale per piece to `sc`.
fn push_fp8(x: &[f32], hd: usize, q: &mut Vec<u8>, sc: &mut Vec<f32>) {
    for piece in x.chunks(hd) {
        let amax = piece.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = if amax > 0.0 { amax / 448.0 } else { 1.0 };
        sc.push(s);
        q.extend(piece.iter().map(|&v| to_e4m3(v / s)));
    }
}

/// Dequantizes one stored half-record (`width` bytes, `width / hd` scales).
fn get_fp8(q: &[u8], sc: &[f32], hd: usize, out: &mut Vec<f32>) {
    let t = e4m3_table();
    for (i, &b) in q.iter().enumerate() {
        out.push(t[b as usize] * sc[i / hd]);
    }
}

pub struct LayerKv {
    pub n: usize,
    /// Values per token for K (and for V): kvh * hd.
    pub width: usize,
    pub group: usize,
    data: Data,
    pub stats: KvStats,
}

fn to_bf16(x: f32) -> u16 {
    (round_bf16(x).to_bits() >> 16) as u16
}

impl LayerKv {
    pub fn new(mode: &KvMode, width: usize, group: usize, layer: usize, cache_blocks: usize) -> io::Result<LayerKv> {
        let data = match mode {
            KvMode::RamF32 => Data::F32(Vec::new()),
            KvMode::Ram => Data::Bf16(Vec::new()),
            KvMode::RamFp8 => Data::Fp8 { q: Vec::new(), sc: Vec::new(), hd: crate::kv::HEAD_DIM.load(std::sync::atomic::Ordering::Relaxed).max(1) },
            KvMode::Ssd(dir) => {
                std::fs::create_dir_all(dir)?;
                let path = dir.join(format!("kv-{}-{layer}.bin", std::process::id()));
                let writer = OpenOptions::new().create(true).truncate(true).write(true).open(&path)?;
                let reader = File::open(&path)?;
                no_cache(&reader);
                Data::Ssd { writer, reader, path, cache: HashMap::new(), order: VecDeque::new(), cap: cache_blocks }
            }
        };
        Ok(LayerKv { n: 0, width, group, data, stats: KvStats::default() })
    }

    fn rec(&self) -> usize {
        2 * self.width
    }

    /// Appends `t` tokens: `k, v` are `[t, width]`.
    pub fn append(&mut self, k: &[f32], v: &[f32]) -> io::Result<()> {
        let (w, t) = (self.width, k.len() / self.width);
        match &mut self.data {
            Data::F32(d) => {
                for i in 0..t {
                    d.extend_from_slice(&k[i * w..(i + 1) * w]);
                    d.extend_from_slice(&v[i * w..(i + 1) * w]);
                }
            }
            Data::Bf16(d) => {
                for i in 0..t {
                    d.extend(k[i * w..(i + 1) * w].iter().map(|&x| to_bf16(x)));
                    d.extend(v[i * w..(i + 1) * w].iter().map(|&x| to_bf16(x)));
                }
            }
            Data::Fp8 { q, sc, hd } => {
                for i in 0..t {
                    push_fp8(&k[i * w..(i + 1) * w], *hd, q, sc);
                    push_fp8(&v[i * w..(i + 1) * w], *hd, q, sc);
                }
            }
            Data::Ssd { writer, .. } => {
                let mut buf = Vec::with_capacity(t * 4 * w);
                for i in 0..t {
                    for &x in k[i * w..(i + 1) * w].iter().chain(&v[i * w..(i + 1) * w]) {
                        buf.extend_from_slice(&to_bf16(x).to_le_bytes());
                    }
                }
                writer.write_all(&buf)?;
            }
        }
        self.n += t;
        Ok(())
    }

    /// All keys and values as BF16 `[n, width]` each (prefill upload to the GPU).
    pub fn all_bf16(&mut self) -> io::Result<(Vec<u16>, Vec<u16>)> {
        let (w, n, r) = (self.width, self.n, self.rec());
        let mut k = Vec::with_capacity(n * w);
        let mut v = Vec::with_capacity(n * w);
        let split = |rec: &mut dyn Iterator<Item = u16>, k: &mut Vec<u16>, v: &mut Vec<u16>| {
            for (i, x) in rec.enumerate() {
                if i % r < w {
                    k.push(x)
                } else {
                    v.push(x)
                }
            }
        };
        match &mut self.data {
            Data::F32(d) => split(&mut d.iter().map(|&x| to_bf16(x)), &mut k, &mut v),
            Data::Bf16(d) => split(&mut d.iter().copied(), &mut k, &mut v),
            Data::Fp8 { q, sc, hd } => {
                let mut f = Vec::with_capacity(r);
                let ns = 2 * w / *hd;
                for t in 0..n {
                    f.clear();
                    get_fp8(&q[t * r..(t + 1) * r], &sc[t * ns..(t + 1) * ns], *hd, &mut f);
                    k.extend(f[..w].iter().map(|&x| to_bf16(x)));
                    v.extend(f[w..].iter().map(|&x| to_bf16(x)));
                }
            }
            Data::Ssd { writer, reader, .. } => {
                writer.flush()?;
                let bytes = n * r * 2;
                let mut buf = vec![0u8; bytes];
                const PIECE: usize = 32 << 20;
                let reader = &*reader;
                std::thread::scope(|s| {
                    let hs: Vec<_> = buf.chunks_mut(PIECE).enumerate().map(|(i, c)| s.spawn(move || reader.read_exact_at(c, (i * PIECE) as u64))).collect();
                    hs.into_iter().try_for_each(|h| h.join().unwrap())
                })?;
                self.stats.bytes_read += bytes as u64;
                split(&mut buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])), &mut k, &mut v);
            }
        }
        Ok((k, v))
    }

    /// Keys and values (f32, `[tokens.len(), width]` each) of the given tokens.
    /// `tokens` must be sorted; SSD reads are done per QSA block.
    pub fn gather(&mut self, tokens: &[usize]) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let (w, r) = (self.width, self.rec());
        let mut k = Vec::with_capacity(tokens.len() * w);
        let mut v = Vec::with_capacity(tokens.len() * w);
        match &mut self.data {
            Data::F32(d) => {
                for &t in tokens {
                    k.extend_from_slice(&d[t * r..t * r + w]);
                    v.extend_from_slice(&d[t * r + w..(t + 1) * r]);
                }
            }
            Data::Bf16(d) => {
                for &t in tokens {
                    k.extend(d[t * r..t * r + w].iter().map(|&x| bf16(x)));
                    v.extend(d[t * r + w..(t + 1) * r].iter().map(|&x| bf16(x)));
                }
            }
            Data::Fp8 { q, sc, hd } => {
                let ns = 2 * w / *hd;
                let nh = w / *hd;
                for &t in tokens {
                    get_fp8(&q[t * r..t * r + w], &sc[t * ns..t * ns + nh], *hd, &mut k);
                    get_fp8(&q[t * r + w..(t + 1) * r], &sc[t * ns + nh..(t + 1) * ns], *hd, &mut v);
                }
            }
            Data::Ssd { writer, reader, cache, order, cap, .. } => {
                writer.flush()?;
                let g = self.group;
                let n = self.n;
                let mut blocks: Vec<usize> = tokens.iter().map(|t| t / g).collect();
                blocks.dedup();
                // Complete blocks are immutable and cacheable; the open tail block is re-read.
                let missing: Vec<usize> = blocks.iter().copied().filter(|b| !cache.contains_key(b) || (b + 1) * g > n).collect();
                self.stats.block_hits += (blocks.len() - missing.len()) as u64;
                self.stats.block_reads += missing.len() as u64;
                let reader = &*reader;
                let threads = 16.min(missing.len()).max(1);
                let fetched: io::Result<Vec<(usize, Vec<u16>)>> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..threads)
                        .map(|i| {
                            let missing = &missing;
                            s.spawn(move || -> io::Result<Vec<(usize, Vec<u16>)>> {
                                let mut out = Vec::new();
                                for &b in missing.iter().skip(i).step_by(threads) {
                                    let len = ((b + 1) * g).min(n) - b * g;
                                    let mut buf = vec![0u8; len * r * 2];
                                    reader.read_exact_at(&mut buf, (b * g * r * 2) as u64)?;
                                    out.push((b, buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()));
                                }
                                Ok(out)
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect::<io::Result<Vec<_>>>().map(|v| v.into_iter().flatten().collect())
                });
                let mut local: HashMap<usize, Arc<Vec<u16>>> = HashMap::new();
                for (b, d) in fetched? {
                    self.stats.bytes_read += (d.len() * 2) as u64;
                    let d = Arc::new(d);
                    if (b + 1) * g <= n {
                        if cache.insert(b, d.clone()).is_none() {
                            order.push_back(b);
                        }
                    }
                    local.insert(b, d);
                }
                for &t in tokens {
                    let b = t / g;
                    let d = local.get(&b).or_else(|| cache.get(&b)).expect("block fetched");
                    let o = (t - b * g) * r;
                    k.extend(d[o..o + w].iter().map(|&x| bf16(x)));
                    v.extend(d[o + w..o + r].iter().map(|&x| bf16(x)));
                }
                while order.len() > *cap {
                    if let Some(b) = order.pop_front() {
                        cache.remove(&b);
                    }
                }
            }
        }
        Ok((k, v))
    }

    pub fn resident_bytes(&self) -> usize {
        match &self.data {
            Data::F32(d) => d.len() * 4,
            Data::Bf16(d) => d.len() * 2,
            Data::Fp8 { q, sc, .. } => q.len() + sc.len() * 4,
            Data::Ssd { cache, .. } => cache.values().map(|b| b.len() * 2).sum(),
        }
    }
}

impl Drop for LayerKv {
    fn drop(&mut self) {
        if let Data::Ssd { path, .. } = &self.data {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn e4m3_roundtrip() {
        let t = e4m3_table();
        for b in 0u8..=0x7E {
            assert_eq!(to_e4m3(t[b as usize]), b, "code {b:#x}");
            assert_eq!(to_e4m3(-t[b as usize]), if b == 0 { 0x80 } else { b | 0x80 });
        }
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let (mut q, mut sc, mut y) = (Vec::new(), Vec::new(), Vec::new());
        push_fp8(&x, 128, &mut q, &mut sc);
        get_fp8(&q, &sc, 128, &mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() <= 3.0 * 0.07, "{a} vs {b}");
        }
    }
}
