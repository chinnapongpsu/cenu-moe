//! SSD-backed routed-expert store: byte-budgeted cache, a pool of I/O workers
//! issuing whole-expert reads at queue depth N, demand-first scheduling with
//! asynchronous prefetch, and counters for every outcome.
//!
//! Experts are read straight from the original checkpoint shards (no repack):
//! BF16 `gate_up_proj [E, 2I, H]` / `down_proj [E, H, I]` slabs are already
//! contiguous per expert, and FP8 checkpoints store one tensor per projection
//! with block scales that are kept resident (≈8 MB for all 10,240 experts).
//!
//! In memory each expert is `[gate_up (2I x H)][down (H x I)]` in checkpoint
//! encoding, so BF16 and FP8 share one compute path (see [`ExpertView`]).

use crate::math::W;
use crate::st::{fail, Shards};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    Bf16,
    Fp8,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Policy {
    Lru,
    /// Frequency with periodic halving (aging), ties broken by recency.
    Lfu,
    /// Cycle-aware expected next use. Each (layer, expert) keeps a decayed
    /// per-token use rate p whether resident or not; the victim is the entry
    /// whose expected next request, (steps until its layer recurs) +
    /// layers * (1/p - 1), is furthest away.
    Cycle,
}

/// Per-token decay of the Cycle policy's use rates.
const CYCLE_ALPHA: f32 = 0.8;

#[derive(Clone)]
struct Part {
    file: usize,
    offset: u64,
    len: usize,
}

pub struct ExpertView<'a> {
    pub gate_up: W<'a>,
    pub down: W<'a>,
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub lookups: u64,
    pub hits: u64,
    pub prefetch_hits: u64,
    pub inflight_hits: u64,
    pub misses: u64,
    pub reads: u64,
    pub bytes_read: u64,
    pub prefetch_issued: u64,
    pub prefetch_dropped: u64,
    pub prefetch_wasted: u64,
    pub evictions: u64,
    /// Budget reductions applied by the elastic controller.
    pub shrinks: u64,
    pub stall: Duration,
    pub io_busy: Duration,
}

impl Stats {
    pub fn line(&self) -> String {
        let l = self.lookups.max(1) as f64;
        format!(
            "lookups={} hit={:.1}% prefetch_hit={:.1}% inflight={:.1}% miss={:.1}% read={:.2}GB stall={:.2}s prefetch(issued={} dropped={} wasted={}) evict={} shrinks={}",
            self.lookups,
            100.0 * self.hits as f64 / l,
            100.0 * self.prefetch_hits as f64 / l,
            100.0 * self.inflight_hits as f64 / l,
            100.0 * self.misses as f64 / l,
            self.bytes_read as f64 / 1e9,
            self.stall.as_secs_f64(),
            self.prefetch_issued,
            self.prefetch_dropped,
            self.prefetch_wasted,
            self.evictions,
            self.shrinks,
        )
    }
}

struct Entry {
    data: Arc<Vec<u8>>,
    last: u64,
    freq: u32,
    prefetched_unused: bool,
}

struct Job {
    key: usize,
    prefetch: bool,
}

struct Inner {
    cache: HashMap<usize, Entry>,
    bytes: usize,
    queue: VecDeque<Job>,
    queued: HashSet<usize>,
    inflight: HashSet<usize>,
    pinned: HashSet<usize>,
    clock: u64,
    /// Layer of the latest demand; prefetches more than `depth` layers
    /// behind it are dropped before they consume bandwidth.
    layer: usize,
    stats: Stats,
    shutdown: bool,
    /// Buffers of evicted experts, reused to avoid zero-filling fresh pages.
    free: Vec<Vec<u8>>,
    /// Cycle policy: decayed use count per key and the token it was last
    /// updated at; `tok` advances whenever the demand stream wraps to layer 0.
    gv: Vec<f32>,
    gt: Vec<u32>,
    tok: u32,
    /// Capped OS page-cache tier (`--os-cache-gb`): expert keys whose bytes were
    /// last read through the page cache, with the read clock, and their total.
    os_last: HashMap<usize, u64>,
    os_bytes: usize,
}

pub struct Store {
    shards: Arc<Shards>,
    pub format: Format,
    pub layers: usize,
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    parts: Vec<Vec<Part>>,
    /// FP8 only: per expert `[gate_up scales (2I/128 x H/128)][down scales (H/128 x I/128)]`.
    scales: Vec<Vec<f32>>,
    pub expert_bytes: usize,
    /// Byte budget of the cache; changed at run time by the elastic controller.
    capacity: std::sync::atomic::AtomicUsize,
    policy: Policy,
    depth: usize,
    inner: Mutex<Inner>,
    cv: Condvar,
    /// Capped OS page cache: byte cap (0 = off) and read-only maps of the
    /// shards used to drop an expert's pages (msync MS_INVALIDATE).
    os_cap: std::sync::atomic::AtomicUsize,
    os_maps: Mutex<Vec<(usize, usize)>>,
    /// Every expert part as (file, offset, len, key), sorted, to find the
    /// experts in the read-ahead window after a read.
    os_index: Mutex<Vec<(usize, u64, usize, usize)>>,
}

impl Store {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        shards: Arc<Shards>,
        prefix: &str,
        layers: usize,
        experts: usize,
        hidden: usize,
        inter: usize,
        capacity: usize,
        policy: Policy,
        depth: usize,
    ) -> io::Result<Arc<Self>> {
        let fused = format!("{prefix}.layers.0.mlp.experts.gate_up_proj");
        let format = if shards.has(&fused) { Format::Bf16 } else { Format::Fp8 };
        let mut parts = Vec::with_capacity(layers * experts);
        let mut scale_names = Vec::new();
        let gu = 2 * inter * hidden;
        let dn = hidden * inter;
        for l in 0..layers {
            let p = format!("{prefix}.layers.{l}.mlp.experts");
            match format {
                Format::Bf16 => {
                    let a = shards.get(&format!("{p}.gate_up_proj"))?;
                    let b = shards.get(&format!("{p}.down_proj"))?;
                    if a.dtype != "BF16" || a.shape != [experts, 2 * inter, hidden] || b.shape != [experts, hidden, inter] {
                        return Err(fail(format!("{p}: unexpected expert layout {:?} {:?}", a.shape, b.shape)));
                    }
                    for e in 0..experts {
                        parts.push(vec![
                            Part { file: a.file, offset: a.offset + (e * gu * 2) as u64, len: gu * 2 },
                            Part { file: b.file, offset: b.offset + (e * dn * 2) as u64, len: dn * 2 },
                        ]);
                    }
                }
                Format::Fp8 => {
                    for e in 0..experts {
                        let mut v = Vec::new();
                        for (proj, shape) in [("gate_proj", [inter, hidden]), ("up_proj", [inter, hidden]), ("down_proj", [hidden, inter])] {
                            let t = shards.get(&format!("{p}.{e}.{proj}.weight"))?;
                            if t.dtype != "F8_E4M3" || t.shape != shape {
                                return Err(fail(format!("{p}.{e}.{proj}: unexpected {} {:?}", t.dtype, t.shape)));
                            }
                            v.push(Part { file: t.file, offset: t.offset, len: t.len });
                            scale_names.push(format!("{p}.{e}.{proj}.weight_scale_inv"));
                        }
                        parts.push(v);
                    }
                }
            }
        }
        let scales = if format == Format::Fp8 { load_scales(&shards, &scale_names)? } else { Vec::new() };
        let expert_bytes = parts[0].iter().map(|p| p.len).sum();
        let store = Arc::new(Store {
            shards,
            format,
            layers,
            experts,
            hidden,
            inter,
            parts,
            scales,
            expert_bytes,
            capacity: std::sync::atomic::AtomicUsize::new(capacity),
            policy,
            depth,
            inner: Mutex::new(Inner {
                cache: HashMap::new(),
                bytes: 0,
                queue: VecDeque::new(),
                queued: HashSet::new(),
                inflight: HashSet::new(),
                pinned: HashSet::new(),
                clock: 0,
                layer: 0,
                stats: Stats::default(),
                shutdown: false,
                free: Vec::new(),
                gv: vec![0.0; layers * experts],
                gt: vec![0; layers * experts],
                tok: 0,
                os_last: HashMap::new(),
                os_bytes: 0,
            }),
            cv: Condvar::new(),
            os_cap: std::sync::atomic::AtomicUsize::new(0),
            os_maps: Mutex::new(Vec::new()),
            os_index: Mutex::new(Vec::new()),
        });
        Ok(store)
    }

    /// Starts `n` I/O workers (the effective queue depth).
    pub fn start(self: &Arc<Self>, n: usize) {
        for _ in 0..n.max(1) {
            let s = self.clone();
            std::thread::spawn(move || s.worker());
        }
    }

    pub fn stop(&self) {
        self.inner.lock().unwrap().shutdown = true;
        self.cv.notify_all();
    }

    pub fn stats(&self) -> Stats {
        self.inner.lock().unwrap().stats.clone()
    }

    pub fn reset_stats(&self) {
        self.inner.lock().unwrap().stats = Stats::default();
    }

    pub fn capacity(&self) -> usize {
        self.capacity.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Changes the byte budget; shrinking evicts immediately and returns
    /// recycled buffers to the OS.
    pub fn set_capacity(&self, bytes: usize) {
        let old = self.capacity.swap(bytes, std::sync::atomic::Ordering::Relaxed);
        let mut g = self.inner.lock().unwrap();
        if bytes < old {
            g.free.clear();
            g.stats.shrinks += 1;
        }
        self.evict(&mut g);
    }

    pub fn cached(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        (g.cache.len(), g.bytes)
    }

    pub fn view<'a>(&'a self, key: usize, data: &'a [u8]) -> ExpertView<'a> {
        let (h, i) = (self.hidden, self.inter);
        let gu = 2 * i * h;
        match self.format {
            Format::Bf16 => {
                // SAFETY-free reinterpretation: decode via u16 slices built from aligned Vec<u8>.
                let words: &[u16] = bytes_as_u16(data);
                ExpertView {
                    gate_up: W::Bf16 { data: &words[..gu], rows: 2 * i, cols: h },
                    down: W::Bf16 { data: &words[gu..gu + h * i], rows: h, cols: i },
                }
            }
            Format::Fp8 => {
                let s = &self.scales[key];
                let gus = (2 * i).div_ceil(128) * h.div_ceil(128);
                ExpertView {
                    gate_up: W::Fp8 { data: &data[..gu], scale: &s[..gus], rows: 2 * i, cols: h },
                    down: W::Fp8 { data: &data[gu..gu + h * i], scale: &s[gus..], rows: h, cols: i },
                }
            }
        }
    }

    pub fn key(&self, layer: usize, expert: usize) -> usize {
        layer * self.experts + expert
    }

    /// Queues background reads for `experts` of `layer` (no-op for cached,
    /// queued or in-flight experts).
    pub fn prefetch(&self, layer: usize, experts: &[usize]) {
        let mut g = self.inner.lock().unwrap();
        let mut any = false;
        for &e in experts {
            let k = self.key(layer, e);
            if g.cache.contains_key(&k) || g.inflight.contains(&k) || g.queued.contains(&k) {
                continue;
            }
            g.queue.push_back(Job { key: k, prefetch: true });
            g.queued.insert(k);
            g.stats.prefetch_issued += 1;
            any = true;
        }
        drop(g);
        if any {
            self.cv.notify_all();
        }
    }

    /// Returns the data of every requested expert, reading misses first.
    pub fn get(&self, layer: usize, experts: &[usize]) -> Vec<Arc<Vec<u8>>> {
        let t0 = Instant::now();
        let keys: Vec<usize> = experts.iter().map(|&e| self.key(layer, e)).collect();
        let mut g = self.inner.lock().unwrap();
        g.clock += 1;
        if layer < g.layer {
            g.tok += 1;
        }
        g.layer = layer;
        for &k in &keys {
            let tok = g.tok;
            let v = g.gv[k] * CYCLE_ALPHA.powi((tok - g.gt[k]) as i32);
            g.gv[k] = v + 1.0;
            g.gt[k] = tok;
        }
        let clock = g.clock;
        // Drop prefetches that fell behind the demand stream.
        let (layers, depth) = (self.layers, self.depth);
        let mut dropped = 0;
        let experts_n = self.experts;
        let mut kept = VecDeque::new();
        let mut removed = Vec::new();
        for j in g.queue.drain(..) {
            let jl = j.key / experts_n;
            let ahead = (jl + layers - layer) % layers;
            if j.prefetch && ahead > depth {
                dropped += 1;
                removed.push(j.key);
            } else {
                kept.push_back(j);
            }
        }
        g.queue = kept;
        for k in removed {
            g.queued.remove(&k);
        }
        g.stats.prefetch_dropped += dropped;
        let mut out: Vec<Option<Arc<Vec<u8>>>> = vec![None; keys.len()];
        let mut waiting = false;
        for (i, &k) in keys.iter().enumerate() {
            g.stats.lookups += 1;
            g.pinned.insert(k);
            if let Some(e) = g.cache.get_mut(&k) {
                e.last = clock;
                e.freq += 1;
                let pre = std::mem::replace(&mut e.prefetched_unused, false);
                out[i] = Some(e.data.clone());
                if pre {
                    g.stats.prefetch_hits += 1;
                } else {
                    g.stats.hits += 1;
                }
            } else if g.inflight.contains(&k) {
                g.stats.inflight_hits += 1;
                waiting = true;
            } else {
                g.stats.misses += 1;
                waiting = true;
                if g.queued.contains(&k) {
                    g.queue.retain(|j| j.key != k);
                } else {
                    g.queued.insert(k);
                }
                g.queue.push_front(Job { key: k, prefetch: false });
            }
        }
        if waiting {
            self.cv.notify_all();
        }
        while out.iter().any(Option::is_none) {
            for (i, &k) in keys.iter().enumerate() {
                if out[i].is_none() {
                    if let Some(e) = g.cache.get_mut(&k) {
                        e.last = clock;
                        e.freq += 1;
                        e.prefetched_unused = false;
                        out[i] = Some(e.data.clone());
                    }
                }
            }
            if out.iter().any(Option::is_none) {
                g = self.cv.wait(g).unwrap();
            }
        }
        for k in &keys {
            g.pinned.remove(k);
        }
        // Aging for LFU: halve every frequency once per 4096 lookups.
        if self.policy == Policy::Lfu && g.stats.lookups % 4096 < keys.len() as u64 {
            for e in g.cache.values_mut() {
                e.freq /= 2;
            }
        }
        self.evict(&mut g);
        g.stats.stall += t0.elapsed();
        out.into_iter().map(Option::unwrap).collect()
    }

    fn evict(&self, g: &mut Inner) {
        let cap = self.capacity();
        while g.bytes > cap {
            // Never evict a prefetch that has not been consumed yet and whose
            // layer is current or still ahead of the demand stream.
            let (layers, experts, cur, depth) = (self.layers, self.experts, g.layer, self.depth);
            let protected = |k: usize, e: &Entry| {
                let ahead = (k / experts + layers - cur) % layers;
                e.prefetched_unused && ahead <= depth
            };
            let (gv, gt, tok) = (&g.gv, &g.gt, g.tok);
            let order = |k: usize, e: &Entry| -> (u64, u64) {
                match self.policy {
                    Policy::Lru => (0, e.last),
                    Policy::Lfu => (e.freq as u64, e.last),
                    Policy::Cycle => {
                        let p = (gv[k] * CYCLE_ALPHA.powi((tok - gt[k]) as i32) * (1.0 - CYCLE_ALPHA)).clamp(1e-4, 1.0);
                        let d = (k / experts + layers - cur - 1) % layers + 1;
                        let next = d as f32 + layers as f32 * (1.0 / p - 1.0);
                        // Furthest expected use first: invert into an ascending key.
                        (u64::MAX - (next * 16.0) as u64, e.last)
                    }
                }
            };
            // The budget is a hard limit: when only protected prefetches are
            // left, drop the one whose layer is furthest ahead.
            let victim = g
                .cache
                .iter()
                .filter(|(k, e)| !g.pinned.contains(k) && !protected(**k, e))
                .min_by_key(|(k, e)| order(**k, e))
                .map(|(k, _)| *k)
                .or_else(|| g.cache.keys().filter(|k| !g.pinned.contains(k)).max_by_key(|&&k| (k / experts + layers - cur) % layers).copied());
            let Some(k) = victim else { break };
            let e = g.cache.remove(&k).unwrap();
            g.bytes -= e.data.len();
            if (g.free.len() + 1) * self.expert_bytes <= (32 * self.expert_bytes).min(cap / 8) {
                if let Ok(buf) = Arc::try_unwrap(e.data) {
                    g.free.push(buf);
                }
            }
            g.stats.evictions += 1;
            if e.prefetched_unused {
                g.stats.prefetch_wasted += 1;
            }
        }
    }

    /// Caps the OS page cache at `bytes` of expert data (buffered reads only):
    /// the page cache becomes a second, kernel-held LRU tier below the engine
    /// cache. Experts are evicted from it by recency of their reads.
    pub fn set_os_cap(&self, bytes: usize) -> io::Result<()> {
        extern "C" {
            fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
        }
        use std::os::fd::AsRawFd;
        let mut maps = self.os_maps.lock().unwrap();
        if maps.is_empty() {
            for f in &self.shards.files {
                let len = f.metadata()?.len() as usize;
                // PROT_READ, MAP_SHARED: address space only, nothing is faulted in.
                let p = unsafe { mmap(std::ptr::null_mut(), len.max(1), 1, 1, f.as_raw_fd(), 0) };
                if p as isize == -1 {
                    return Err(io::Error::last_os_error());
                }
                maps.push((p as usize, len));
            }
        }
        let mut idx = self.os_index.lock().unwrap();
        if idx.is_empty() {
            for (key, ps) in self.parts.iter().enumerate() {
                for p in ps {
                    idx.push((p.file, p.offset, p.len, key));
                }
            }
            idx.sort_unstable();
        }
        self.os_cap.store(bytes, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Drops the page-cache copy of every shard (e.g. hot-set pages after loading).
    pub fn os_drop_all(&self) {
        let maps = self.os_maps.lock().unwrap();
        for &(p, len) in maps.iter() {
            os_invalidate(p, 0, len);
        }
    }

    fn os_tier(&self, g: &mut Inner, key: usize) {
        let cap = self.os_cap.load(std::sync::atomic::Ordering::Relaxed);
        if cap == 0 {
            return;
        }
        let clock = g.clock;
        if g.os_last.insert(key, clock).is_none() {
            g.os_bytes += self.expert_bytes;
        }
        // Read-ahead pulls in bytes the cap does not account for: drop the
        // window after each part except experts that are in the tier.
        const WIN: u64 = 8 << 20;
        {
            let maps = self.os_maps.lock().unwrap();
            let idx = self.os_index.lock().unwrap();
            for p in &self.parts[key] {
                let (a, b) = (p.offset + p.len as u64, p.offset + p.len as u64 + WIN);
                let mut cur = a;
                let start = idx.partition_point(|e| (e.0, e.1 + e.2 as u64) <= (p.file, a));
                for e in &idx[start..] {
                    if e.0 != p.file || e.1 >= b {
                        break;
                    }
                    if g.os_last.contains_key(&e.3) {
                        if e.1 > cur {
                            os_invalidate(maps[p.file].0, cur as usize, (e.1 - cur) as usize);
                        }
                        cur = cur.max(e.1 + e.2 as u64);
                    }
                }
                if b > cur {
                    let end = b.min(maps[p.file].1 as u64);
                    if end > cur {
                        os_invalidate(maps[p.file].0, cur as usize, (end - cur) as usize);
                    }
                }
            }
        }
        while g.os_bytes > cap {
            let Some((&victim, _)) = g.os_last.iter().filter(|(k, _)| **k != key).min_by_key(|(_, t)| **t) else { break };
            g.os_last.remove(&victim);
            g.os_bytes -= self.expert_bytes;
            let maps = self.os_maps.lock().unwrap();
            for p in &self.parts[victim] {
                os_invalidate(maps[p.file].0, p.offset as usize, p.len);
            }
        }
    }

    fn worker(self: Arc<Self>) {
        loop {
            let (job, buf) = {
                let mut g = self.inner.lock().unwrap();
                loop {
                    if g.shutdown {
                        return;
                    }
                    if let Some(j) = g.queue.pop_front() {
                        g.queued.remove(&j.key);
                        if g.cache.contains_key(&j.key) || g.inflight.contains(&j.key) {
                            continue;
                        }
                        // Admission control: unconsumed prefetches plus reads in
                        // flight may use at most 3/4 of the budget.
                        if j.prefetch {
                            let unused: usize = g.cache.values().filter(|e| e.prefetched_unused).map(|e| e.data.len()).sum();
                            if unused + (g.inflight.len() + 1) * self.expert_bytes > self.capacity() / 4 * 3 {
                                g.stats.prefetch_dropped += 1;
                                continue;
                            }
                        }
                        g.inflight.insert(j.key);
                        break (j, g.free.pop());
                    }
                    g = self.cv.wait(g).unwrap();
                }
            };
            let t0 = Instant::now();
            let mut data = buf.unwrap_or_else(|| vec![0u8; self.expert_bytes]);
            let mut at = 0;
            let mut res = Ok(());
            for p in &self.parts[job.key] {
                res = self.shards.read_at(p.file, p.offset, &mut data[at..at + p.len]);
                if res.is_err() {
                    break;
                }
                at += p.len;
            }
            if let Err(e) = res {
                eprintln!("expert read failed (layer {}, expert {}): {e}", job.key / self.experts, job.key % self.experts);
                std::process::exit(1);
            }
            let mut g = self.inner.lock().unwrap();
            g.inflight.remove(&job.key);
            g.stats.reads += 1;
            g.stats.bytes_read += data.len() as u64;
            self.os_tier(&mut g, job.key);
            g.stats.io_busy += t0.elapsed();
            let clock = g.clock;
            g.bytes += data.len();
            g.cache.insert(job.key, Entry { data: Arc::new(data), last: clock, freq: 0, prefetched_unused: job.prefetch });
            if job.prefetch {
                self.evict(&mut g);
            }
            drop(g);
            self.cv.notify_all();
        }
    }
}

fn bytes_as_u16(b: &[u8]) -> &[u16] {
    assert!(b.as_ptr() as usize % 2 == 0 && b.len() % 2 == 0);
    // Checkpoints are little-endian, as is every supported target.
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }
}

fn load_scales(shards: &Shards, names: &[String]) -> io::Result<Vec<Vec<f32>>> {
    // Three scale tensors per expert -> one concatenated vector per expert.
    let n = names.len() / 3;
    let threads = 16;
    let per = n.div_ceil(threads);
    let parts: io::Result<Vec<Vec<Vec<f32>>>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || -> io::Result<Vec<Vec<f32>>> {
                    let mut out = Vec::new();
                    for e in t * per..((t + 1) * per).min(n) {
                        let mut v = Vec::new();
                        for name in &names[e * 3..e * 3 + 3] {
                            let t = shards.get(name)?;
                            // Qwen4 ships F32 block scales, Qwen3.6 BF16 (both decoded to f32).
                            if t.dtype != "F32" && t.dtype != "BF16" {
                                return Err(fail(format!("{name}: expected F32 or BF16 scales")));
                            }
                            v.extend(shards.vector(name)?);
                        }
                        out.push(v);
                    }
                    Ok(out)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    Ok(parts?.into_iter().flatten().collect())
}

/// Drops the cached pages fully inside `[off, off+len)` of a mapped file.
fn os_invalidate(base: usize, off: usize, len: usize) {
    extern "C" {
        fn msync(addr: *mut std::ffi::c_void, len: usize, flags: i32) -> i32;
    }
    const PAGE: usize = 16384;
    const MS_INVALIDATE: i32 = 2;
    let (a, b) = (off.div_ceil(PAGE) * PAGE, (off + len) / PAGE * PAGE);
    if b > a {
        unsafe {
            msync((base + a) as *mut std::ffi::c_void, b - a, MS_INVALIDATE);
        }
    }
}
