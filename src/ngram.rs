//! Hashed n-gram embedding rows (Qwen4 PLE), read on demand from the shards.
//!
//! The table is 16 heads x ~10M rows (41 GB BF16 / 20.5 GB FP8) split into
//! 128 shards. A token needs 16 rows of 128 values, addressed purely by the
//! token ids at positions p, p-1, p-2, so the reads can be issued as soon as
//! the token is known.

use crate::math::{bf16, fp8_table};
use crate::st::{fail, Shards, Tensor};
use std::io;
use std::sync::RwLock;

/// Rows preloaded for a whole prompt: sorted ids and their raw bytes.
struct Table {
    ids: Vec<u64>,
    bytes: Vec<u8>,
}

pub struct NGram {
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    heads_per_ngram: usize,
    ngram_size: usize,
    eos: u32,
    shards: Vec<Tensor>,
    rows_per_shard: usize,
    pub dim: usize,
    fp8_scale: Option<f32>,
    table: RwLock<Option<Table>>,
}

impl NGram {
    pub fn open(sh: &Shards, prefix: &str, parts: usize, heads_per_ngram: usize, ngram_size: usize, eos: u32) -> io::Result<Self> {
        let p = format!("{prefix}.ple.ple_embedding");
        let multipliers = sh.i64s(&format!("{p}.layer_multipliers"))?;
        let offsets = sh.i64s(&format!("{p}.ngram_heads_offsets"))?;
        let sizes = sh.i64s(&format!("{p}.ngram_heads_vocab_sizes"))?;
        if multipliers.len() != ngram_size || offsets.len() != (ngram_size - 1) * heads_per_ngram || sizes.len() != offsets.len() {
            return Err(fail("n-gram buffers do not match config"));
        }
        let mut shards = Vec::new();
        for s in 0..parts {
            shards.push(sh.get(&format!("{p}.ngram_embedding.shard_{s}.weight"))?.clone());
        }
        let rows_per_shard = shards[0].shape[0];
        let dim = shards[0].shape[1];
        let fp8_scale = match shards[0].dtype.as_str() {
            "BF16" => None,
            "F8_E4M3" => Some(sh.vector(&format!("{p}.ngram_embedding.weight_scale"))?[0]),
            d => return Err(fail(format!("unsupported n-gram dtype {d}"))),
        };
        if shards.iter().any(|t| t.shape != [rows_per_shard, dim]) {
            return Err(fail("n-gram shards differ in shape"));
        }
        Ok(NGram { multipliers, offsets, sizes, heads_per_ngram, ngram_size, eos, shards, rows_per_shard, dim, fp8_scale, table: RwLock::new(None) })
    }

    pub fn heads(&self) -> usize {
        self.offsets.len()
    }

    /// Row ids for position `p` of `tokens`. A shifted token is replaced by EOS
    /// when it lies before the sequence start or across an EOS boundary.
    pub fn ids(&self, tokens: &[u32], p: usize) -> Vec<u64> {
        let shifted = |s: usize| -> i64 {
            if s > p || tokens[p - s..p].contains(&self.eos) {
                self.eos as i64
            } else {
                tokens[p - s] as i64
            }
        };
        let mut out = Vec::with_capacity(self.heads());
        for n in 2..=self.ngram_size {
            let mut mixed = shifted(0).wrapping_mul(self.multipliers[0]);
            for pos in 1..n {
                mixed ^= shifted(pos).wrapping_mul(self.multipliers[pos]);
            }
            for h in (n - 2) * self.heads_per_ngram..(n - 1) * self.heads_per_ngram {
                out.push((mixed.rem_euclid(self.sizes[h]) + self.offsets[h]) as u64);
            }
        }
        out
    }

    fn row_bytes(&self) -> usize {
        self.dim * if self.fp8_scale.is_some() { 1 } else { 2 }
    }

    fn decode(&self, buf: &[u8], out: &mut Vec<f32>) {
        match self.fp8_scale {
            None => out.extend(buf.chunks_exact(2).map(|c| bf16(u16::from_le_bytes([c[0], c[1]])))),
            Some(s) => out.extend(buf.iter().map(|&b| fp8_table()[b as usize] * s)),
        }
    }

    /// Reads every row a prompt will need, once. Per shard, rows are fetched
    /// either by a sequential scan (dense demand) or by positioned reads of
    /// the 16 KB pages that hold them (sparse demand), whichever moves fewer
    /// device-seconds at the measured USB rates (0.83 GB/s seq, 0.36 GB/s 16 KB random).
    pub fn preload(&self, sh: &Shards, mut ids: Vec<u64>) -> io::Result<(usize, usize)> {
        ids.sort_unstable();
        ids.dedup();
        let rb = self.row_bytes();
        let page = 16384usize;
        let mut by_shard: Vec<Vec<u64>> = vec![Vec::new(); self.shards.len()];
        for &id in &ids {
            let s = id as usize / self.rows_per_shard;
            by_shard.get_mut(s).ok_or_else(|| fail("n-gram id out of range"))?.push(id);
        }
        let mut bytes = vec![0u8; ids.len() * rb];
        let mut slots: Vec<&mut [u8]> = bytes.chunks_mut(rb).collect();
        let mut work: Vec<(usize, Vec<u64>, Vec<&mut [u8]>)> = Vec::new();
        for (s, list) in by_shard.into_iter().enumerate() {
            let rest = slots.split_off(list.len());
            let mine = std::mem::replace(&mut slots, rest);
            if !list.is_empty() {
                work.push((s, list, mine));
            }
        }
        let seq_bytes = std::sync::atomic::AtomicUsize::new(0);
        let rand_bytes = std::sync::atomic::AtomicUsize::new(0);
        let threads = 8.min(work.len()).max(1);
        let queue = std::sync::Mutex::new(work);
        std::thread::scope(|sc| -> io::Result<()> {
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    let (queue, seq_bytes, rand_bytes) = (&queue, &seq_bytes, &rand_bytes);
                    sc.spawn(move || -> io::Result<()> {
                        loop {
                            let Some((s, list, mut dst)) = queue.lock().unwrap().pop() else { return Ok(()) };
                            let t = &self.shards[s];
                            let local = |id: u64| (id as usize - s * self.rows_per_shard) * rb;
                            let mut pages: Vec<usize> = list.iter().map(|&id| local(id) / page).collect();
                            pages.dedup();
                            let random_cost = pages.len() as f64 * page as f64 / 0.36e9;
                            let seq_cost = t.len as f64 / 0.83e9;
                            if seq_cost < random_cost {
                                let mut buf = vec![0u8; t.len];
                                sh.read_at(t.file, t.offset, &mut buf)?;
                                seq_bytes.fetch_add(t.len, std::sync::atomic::Ordering::Relaxed);
                                for (i, &id) in list.iter().enumerate() {
                                    dst[i].copy_from_slice(&buf[local(id)..local(id) + rb]);
                                }
                            } else {
                                let mut buf = vec![0u8; page + rb];
                                let mut cur = usize::MAX;
                                for (i, &id) in list.iter().enumerate() {
                                    let o = local(id);
                                    if o / page != cur || o + rb > cur * page + page {
                                        cur = o / page;
                                        let start = cur * page;
                                        let len = (page + rb).min(t.len - start);
                                        sh.read_at(t.file, t.offset + start as u64, &mut buf[..len])?;
                                        rand_bytes.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    let at = o - cur * page;
                                    dst[i].copy_from_slice(&buf[at..at + rb]);
                                }
                            }
                        }
                    })
                })
                .collect();
            hs.into_iter().try_for_each(|h| h.join().unwrap())
        })?;
        *self.table.write().unwrap() = Some(Table { ids, bytes });
        Ok((seq_bytes.into_inner(), rand_bytes.into_inner()))
    }

    /// Embeddings (`heads * dim` floats) for each position: from the preload
    /// table when present, otherwise with parallel positioned reads.
    pub fn embed(&self, sh: &Shards, ids: &[Vec<u64>]) -> io::Result<Vec<Vec<f32>>> {
        let rb = self.row_bytes();
        let w = self.heads() * self.dim;
        if let Some(tab) = self.table.read().unwrap().as_ref() {
            if ids.iter().flatten().all(|id| tab.ids.binary_search(id).is_ok()) {
                return Ok(ids
                    .iter()
                    .map(|row| {
                        let mut out = Vec::with_capacity(w);
                        for id in row {
                            let i = tab.ids.binary_search(id).unwrap();
                            self.decode(&tab.bytes[i * rb..(i + 1) * rb], &mut out);
                        }
                        out
                    })
                    .collect());
            }
        }
        let flat: Vec<u64> = ids.iter().flatten().copied().collect();
        let n = 16.min(flat.len()).max(1);
        let per = flat.len().div_ceil(n);
        let rows: io::Result<Vec<Vec<f32>>> = std::thread::scope(|s| {
            let hs: Vec<_> = flat
                .chunks(per.max(1))
                .map(|chunk| {
                    s.spawn(move || -> io::Result<Vec<f32>> {
                        let mut out = Vec::with_capacity(chunk.len() * self.dim);
                        let mut buf = vec![0u8; rb];
                        for &id in chunk {
                            let (si, r) = (id as usize / self.rows_per_shard, id as usize % self.rows_per_shard);
                            let t = self.shards.get(si).ok_or_else(|| fail("n-gram id out of range"))?;
                            sh.read_at(t.file, t.offset + (r * rb) as u64, &mut buf)?;
                            self.decode(&buf, &mut out);
                        }
                        Ok(out)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let all: Vec<f32> = rows?.into_iter().flatten().collect();
        Ok(all.chunks(w).map(<[f32]>::to_vec).collect())
    }
}
