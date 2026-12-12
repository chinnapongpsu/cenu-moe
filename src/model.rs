//! Qwen4-MoE text decoder (qwen4_moe / Qwen4-35B-A3B) on CPU with SSD-streamed
//! routed experts.
//!
//! Resident ("hot") weights: hyper-connection mixers, Gated DeltaNet and gated
//! attention projections, QSA indexer, routers, shared experts, PLE
//! projections and the LM head (≈4.6 GB BF16). Streamed: routed experts
//! ([`Store`]), n-gram rows and token-embedding rows (positioned reads).
//!
//! The math follows transformers' `modeling_qwen4_moe.py` (5.27.0).

use crate::gpu::{Gpu, A};
use crate::kv::{KvMode, KvStats, LayerKv};
use crate::math::*;
use crate::ngram::NGram;
use crate::st::{fail, Shards, Tensor};
use crate::store::{Policy, Store};
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct Cfg {
    pub hidden: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub layers: usize,
    pub full: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot_half: usize,
    pub theta: f32,
    pub lk: usize,
    pub lv: usize,
    pub dk: usize,
    pub dv: usize,
    pub kernel: usize,
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub shared_inter: usize,
    pub norm_topk: bool,
    pub vocab: usize,
    pub eps: f32,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_group: usize,
    pub ple_layer: Option<usize>,
    pub ple_dim: usize,
    pub ple_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_parts: usize,
    pub eos: u32,
    pub sigmoid_gate: bool,
    /// Qwen3.5/3.6 (`qwen3_5_moe`): plain pre-norm residual instead of hyper-connections,
    /// dense attention (no QSA indexer), no PLE.
    pub plain: bool,
}

impl Cfg {
    pub fn parse(root: &json::JsonValue) -> io::Result<Cfg> {
        let c = if root["text_config"].is_object() { &root["text_config"] } else { root };
        let mt = c["model_type"].as_str().unwrap_or("");
        let plain = mt.starts_with("qwen3_5_moe");
        if !mt.starts_with("qwen4_moe") && !plain {
            return Err(fail(format!("unsupported model_type {mt:?} (expected qwen4_moe_text or qwen3_5_moe_text)")));
        }
        if plain && (c["hc_count"].as_usize().is_some() || c["indexer_n_heads"].as_usize().is_some() || c["ple_layer_ids"].len() > 0) {
            return Err(fail("config: qwen3_5_moe with Qwen4-only fields"));
        }
        if plain && c["attn_output_gate"].as_bool() == Some(false) {
            return Err(fail("config: ungated attention is not supported"));
        }
        let u = |k: &str| c[k].as_usize().ok_or_else(|| fail(format!("config: missing {k}")));
        let layers = u("num_hidden_layers")?;
        let full: Vec<bool> = c["layer_types"].members().map(|t| t.as_str() == Some("full_attention")).collect();
        if full.len() != layers {
            return Err(fail("config: layer_types length mismatch"));
        }
        let head_dim = u("head_dim")?;
        let rope = &c["rope_parameters"];
        let partial = rope["partial_rotary_factor"].as_f32().or(c["partial_rotary_factor"].as_f32()).unwrap_or(1.0);
        let ple: Vec<usize> = c["ple_layer_ids"].members().filter_map(|v| v.as_usize()).collect();
        if ple.len() > 1 {
            return Err(fail("config: more than one PLE layer is not supported"));
        }
        let eos = if c["eos_token_id"].is_array() { c["eos_token_id"][0].as_u32() } else { c["eos_token_id"].as_u32() };
        let gate = c["output_gate_type"].as_str().unwrap_or("silu");
        if !matches!(gate, "silu" | "sigmoid") || c["hidden_act"].as_str() != Some("silu") {
            return Err(fail("config: unsupported activation"));
        }
        if c["attention_bias"].as_bool() == Some(true) || c["tie_word_embeddings"].as_bool() == Some(true) {
            return Err(fail("config: attention bias / tied embeddings not supported"));
        }
        Ok(Cfg {
            hidden: u("hidden_size")?,
            hc: if plain { 1 } else { u("hc_count")? },
            hc_rank: if plain { 0 } else { u("hc_lowrank")? },
            layers,
            full,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim,
            rot_half: ((head_dim as f32 * partial) as usize) / 2,
            theta: rope["rope_theta"].as_f32().unwrap_or(1e7),
            lk: u("linear_num_key_heads")?,
            lv: u("linear_num_value_heads")?,
            dk: u("linear_key_head_dim")?,
            dv: u("linear_value_head_dim")?,
            kernel: u("linear_conv_kernel_dim")?,
            experts: u("num_experts")?,
            top_k: u("num_experts_per_tok")?,
            inter: u("moe_intermediate_size")?,
            shared_inter: u("shared_expert_intermediate_size")?,
            norm_topk: c["norm_topk_prob"].as_bool().unwrap_or(true),
            vocab: u("vocab_size")?,
            eps: c["rms_norm_eps"].as_f32().unwrap_or(1e-6),
            // Plain models: no indexer (idx_dim 0) and an unlimited budget, so every
            // query attends to every past token; idx_group only sizes KV blocks.
            idx_heads: if plain { 0 } else { u("indexer_n_heads")? },
            idx_dim: if plain { 0 } else { u("indexer_head_dim")? },
            idx_budget: if plain { usize::MAX / 2 } else { u("indexer_budget")? },
            idx_group: if plain { 4 } else { u("indexer_compress_ratio")? },
            ple_layer: ple.first().map(|&p| p - 1),
            ple_dim: c["ple_embed_dim"].as_usize().unwrap_or(0),
            ple_kernel: c["ple_conv_kernel_size"].as_usize().unwrap_or(4),
            ngram_size: c["ngram_size"].as_usize().unwrap_or(3),
            heads_per_ngram: c["heads_per_ngram"].as_usize().unwrap_or(8),
            ngram_parts: c["split_ngram_parts"].as_usize().unwrap_or(512),
            eos: eos.ok_or_else(|| fail("config: missing eos_token_id"))?,
            sigmoid_gate: gate == "sigmoid",
            plain,
        })
    }
}

/// BF16 words in a 16 KiB-aligned allocation padded to whole pages, so Metal can
/// use it in place (no second copy of the resident weights for the GPU decode path).
pub struct ABuf {
    ptr: *mut u16,
    len: usize,
    bytes: usize,
}
unsafe impl Send for ABuf {}
unsafe impl Sync for ABuf {}
impl ABuf {
    const ALIGN: usize = 16384;
    fn from_vec(v: Vec<u16>) -> ABuf {
        let bytes = (v.len() * 2).div_ceil(Self::ALIGN).max(1) * Self::ALIGN;
        let layout = std::alloc::Layout::from_size_align(bytes, Self::ALIGN).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) } as *mut u16;
        assert!(!ptr.is_null(), "out of memory");
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), ptr, v.len()) };
        ABuf { ptr, len: v.len(), bytes }
    }
    /// The whole padded allocation (for wrapping as a Metal buffer).
    pub fn padded(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes / 2) }
    }
}
impl Drop for ABuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr as *mut u8, std::alloc::Layout::from_size_align(self.bytes, Self::ALIGN).unwrap()) };
    }
}
impl std::ops::Deref for ABuf {
    type Target = [u16];
    fn deref(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

struct Mat {
    data: ABuf,
    rows: usize,
    cols: usize,
}
impl Mat {
    fn w(&self) -> W<'_> {
        W::Bf16 { data: &self.data[..], rows: self.rows, cols: self.cols }
    }
    /// Loads and row-concatenates BF16 matrices that share `cols`.
    fn load(sh: &Shards, names: &[String], cols: usize) -> io::Result<Mat> {
        let mut data = Vec::new();
        let mut rows = 0;
        for n in names {
            let t = sh.get(n)?;
            if t.shape.len() != 2 || t.shape[1] != cols {
                return Err(fail(format!("{n}: expected [_, {cols}], found {:?}", t.shape)));
            }
            rows += t.shape[0];
            if t.dtype == "F8_E4M3" {
                data.extend(fp8_to_bf16(sh, n, t.shape[0], cols)?);
            } else {
                data.extend(sh.bf16(n, &[])?);
            }
        }
        Ok(Mat { data: ABuf::from_vec(data), rows, cols })
    }
}

/// Dequantizes a block-scaled (128x128) FP8 matrix to BF16 bits:
/// `bf16(fp8 * scale_inv[r/128][c/128])`, as transformers' FP8 dequantization.
fn fp8_to_bf16(sh: &Shards, name: &str, rows: usize, cols: usize) -> io::Result<Vec<u16>> {
    const B: usize = 128;
    let raw = sh.read(name)?;
    let scale = sh.vector(&format!("{name}_scale_inv"))?;
    let sc = cols.div_ceil(B);
    if scale.len() != rows.div_ceil(B) * sc || raw.len() != rows * cols {
        return Err(fail(format!("{name}: unexpected FP8 block-scale layout")));
    }
    let tab = fp8_table();
    Ok((0..rows * cols)
        .map(|i| {
            let (r, c) = (i / cols, i % cols);
            (round_bf16(tab[raw[i] as usize] * scale[(r / B) * sc + c / B]).to_bits() >> 16) as u16
        })
        .collect())
}

extern "C" {
    fn mlock(addr: *const std::ffi::c_void, len: usize) -> i32;
}

/// Pins a resident weight buffer so memory pressure cannot page it out.
fn pin<T>(v: &[T]) -> bool {
    v.is_empty() || unsafe { mlock(v.as_ptr().cast(), std::mem::size_of_val(v)) } == 0
}

struct Hc {
    norm: Vec<f32>,
    down: Mat,
    up: Mat,
    inject: Option<Mat>,
}

struct Delta {
    proj: Mat, // qkv | z | b | a
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out: Mat,
}

struct Attn {
    proj: Mat, // q(+gate) | k | v | indexer qk
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    iq_norm: Vec<f32>,
    ik_norm: Vec<f32>,
    out: Mat,
}

struct Ple {
    proj: Mat, // key | value
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
    ngram: NGram,
}

enum Mixer {
    Delta(Delta),
    Attn(Attn),
}

struct Layer {
    mixer: Mixer,
    attn_hc: Hc,
    mlp_hc: Hc,
    router: Mat,
    shared_gate_up: Mat,
    shared_down: Mat,
    shared_gate: Vec<f32>,
    ple: Option<Ple>,
}

enum LState {
    Delta { conv: Vec<Vec<f32>>, s: Vec<f32> },
    Attn(AttnState),
}

struct AttnState {
    kv: LayerKv,
    /// Compressed, normed, roped indexer keys of complete groups `[groups, idx_dim]`.
    ck: Vec<f32>,
    /// Raw indexer keys of the open group.
    pending: Vec<f32>,
}

pub struct Session {
    pub tokens: Vec<u32>,
    layers: Vec<LState>,
    ple_hist: Vec<Vec<f32>>,
    /// DeltaNet state held on the GPU while decoding there (moved back before any CPU pass).
    gstate: Option<GState>,
}

impl Session {
    pub fn kv_resident_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LState::Attn(a) => a.kv.resident_bytes() + a.ck.len() * 4,
                LState::Delta { s, .. } => s.len() * 4,
            })
            .sum()
    }
}

#[derive(Default, Clone, Debug)]
pub struct Predict {
    pub predicted: u64,
    pub correct: u64,
    pub actual: u64,
}

pub struct Model {
    pub cfg: Cfg,
    pub shards: Arc<Shards>,
    pub store: Arc<Store>,
    layers: Vec<Layer>,
    final_hc: Hc,
    lm_head: Mat,
    embed: Tensor,
    inv_freq: Vec<f32>,
    /// Router-lookahead width (experts predicted per token for layer l+1); 0 disables.
    pub lookahead: usize,
    pending_pred: Mutex<Vec<Option<Vec<usize>>>>,
    pub predict: Mutex<Predict>,
    gpu: Option<Gpu>,
    kv_mode: KvMode,
    /// Prefill chunk (tokens whose MoE shares one sweep over the experts).
    pub chunk: usize,
    /// Sub-chunk for the dense stages (bounds activation memory).
    pub sub: usize,
    pub kv_stats: Mutex<KvStats>,
    trace: Mutex<Option<RouteTrace>>,
    /// Resident weights wrapped for the GPU decode path (built on first use).
    gw: Mutex<Option<GW>>,
    /// Expert buffers wrapped as GPU arrays, kept while the store still caches them
    /// (keyed by buffer address; the Arc keeps the address valid).
    wrapped: Mutex<std::collections::HashMap<usize, (Arc<Vec<u8>>, A)>>,
}

/// Routing trace: for every processed token and layer, the routed experts
/// (descending gate) and the experts predicted for that layer by applying its
/// router to the previous layer's MoE input (descending score).
pub struct RouteTrace {
    pub top_k: usize,
    pub pred_width: usize,
    /// Per layer, token-major `[tokens][top_k]`.
    pub routes: Vec<Vec<u8>>,
    /// Per layer, token-major `[tokens][pred_width]` (layer 0: 0xFF).
    pub preds: Vec<Vec<u8>>,
}

impl RouteTrace {
    /// File layout: b"QRT1", u32 layers, u32 top_k, u32 pred_width, u32 experts,
    /// u64 tokens, then per token, per layer: top_k route bytes, pred_width prediction bytes.
    pub fn write(&self, path: &std::path::Path, experts: usize) -> io::Result<()> {
        let layers = self.routes.len();
        let t = self.routes[0].len() / self.top_k;
        let mut out = Vec::with_capacity(28 + t * layers * (self.top_k + self.pred_width));
        out.extend_from_slice(b"QRT1");
        for v in [layers, self.top_k, self.pred_width, experts] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.extend_from_slice(&(t as u64).to_le_bytes());
        for ti in 0..t {
            for l in 0..layers {
                out.extend_from_slice(&self.routes[l][ti * self.top_k..(ti + 1) * self.top_k]);
                let w = self.pred_width;
                match self.preds[l].get(ti * w..(ti + 1) * w) {
                    Some(p) => out.extend_from_slice(p),
                    None => out.extend(std::iter::repeat_n(0xFF, w)),
                }
            }
        }
        std::fs::write(path, out)
    }
}

/// Wall-clock accumulators (ns) for a per-component profile.
pub static PROF: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
/// Run decode-time routed experts on the GPU (fused FP8 kernels) when available.
pub static GPU_MOE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Layers whose experts are queued ahead during prefill.
pub static PREFILL_AHEAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
/// Compute prefill experts on the GPU (batched FP8 kernels) when available.
pub static GPU_PREFILL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Run the whole single-token decode step on the GPU (MLX graph per layer, one sync for routing).
pub static GPU_DECODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ASYNC: std::sync::LazyLock<std::sync::atomic::AtomicBool> = std::sync::LazyLock::new(|| std::sync::atomic::AtomicBool::new(std::env::var_os("GDEC_SYNC").is_none()));

pub const PROF_NAMES: [&str; 10] = ["hc", "delta", "attn", "router", "expert_wait", "experts", "shared", "ple", "lm_head", "embed"];
fn prof(i: usize, t: std::time::Instant) {
    PROF[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

pub struct LoadOptions {
    pub cache_bytes: usize,
    pub policy: Policy,
    pub io_depth: usize,
    pub lookahead: usize,
    pub mlock: bool,
    pub gpu: bool,
    /// MLX allocation limit in bytes.
    pub gpu_mem: usize,
    pub kv: KvMode,
    pub chunk: usize,
    pub sub_chunk: usize,
}

const PREFIX: &str = "model.language_model";
/// Row counts at or above this run their GEMMs on the GPU (when enabled).
const GPU_MIN_ROWS: usize = 64;
/// Queries per indexer launch and per attention block on the GPU.
const INDEX_BLOCK: usize = 256;
const ATTN_BLOCK: usize = 64;
const MAX_UNION: usize = 16384;

/// Runs `f(row, out_row)` over rows of `out` on all cores (inline when small).
fn par_rows<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], width: usize, f: F) {
    let rows = out.len() / width.max(1);
    if rows < 8 {
        for (i, r) in out.chunks_mut(width).enumerate() {
            f(i, r);
        }
        return;
    }
    let n = threads().min(rows);
    let per = rows.div_ceil(n);
    std::thread::scope(|s| {
        for (ci, c) in out.chunks_mut(per * width).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, r) in c.chunks_mut(width).enumerate() {
                    f(ci * per + j, r);
                }
            });
        }
    });
}

impl Model {
    pub fn load(dir: &Path, opt: &LoadOptions) -> io::Result<Model> {
        let cfg = Cfg::parse(&json::parse(&std::fs::read_to_string(dir.join("config.json"))?).map_err(io::Error::other)?)?;
        let sh = Arc::new(Shards::open(dir)?);
        let (h, hw) = (cfg.hidden, cfg.hidden * cfg.hc);
        let hc = |p: &str, combine: bool| -> io::Result<Hc> {
            if cfg.plain {
                // `p` names the RMSNorm weight of the plain pre-norm residual.
                let empty = || Mat { data: ABuf::from_vec(Vec::new()), rows: 0, cols: 0 };
                return Ok(Hc { norm: sh.vector(&format!("{p}.weight"))?, down: empty(), up: empty(), inject: None });
            }
            Ok(Hc {
                norm: sh.vector(&format!("{p}.hc_norm.weight"))?,
                down: Mat::load(&sh, &[format!("{p}.input_mix_weight_down.weight")], hw)?,
                up: Mat::load(&sh, &[format!("{p}.input_mix_weight_up.weight")], cfg.hc_rank)?,
                inject: if combine { Some(Mat::load(&sh, &[format!("{p}.block_inject_weight.weight")], hw)?) } else { None },
            })
        };
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let p = format!("{PREFIX}.layers.{l}");
            let mixer = if cfg.full[l] {
                let a = format!("{p}.self_attn");
                Mixer::Attn(Attn {
                    proj: Mat::load(
                        &sh,
                        &[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight"), format!("{a}.indexer.index_qk_proj.weight")]
                            [..if cfg.plain { 3 } else { 4 }],
                        h,
                    )?,
                    q_norm: sh.vector(&format!("{a}.q_norm.weight"))?,
                    k_norm: sh.vector(&format!("{a}.k_norm.weight"))?,
                    iq_norm: if cfg.plain { Vec::new() } else { sh.vector(&format!("{a}.indexer.q_layernorm.weight"))? },
                    ik_norm: if cfg.plain { Vec::new() } else { sh.vector(&format!("{a}.indexer.k_layernorm.weight"))? },
                    out: Mat::load(&sh, &[format!("{a}.o_proj.weight")], cfg.heads * cfg.head_dim)?,
                })
            } else {
                let a = format!("{p}.linear_attn");
                Mixer::Delta(Delta {
                    proj: Mat::load(
                        &sh,
                        &[
                            format!("{a}.in_proj_qkv.weight"),
                            format!("{a}.in_proj_z.weight"),
                            format!("{a}.in_proj_b.weight"),
                            format!("{a}.in_proj_a.weight"),
                        ],
                        h,
                    )?,
                    conv: sh.vector(&format!("{a}.conv1d.weight"))?,
                    a_log: sh.vector(&format!("{a}.A_log"))?,
                    dt_bias: sh.vector(&format!("{a}.dt_bias"))?,
                    norm: sh.vector(&format!("{a}.norm.weight"))?,
                    out: Mat::load(&sh, &[format!("{a}.out_proj.weight")], cfg.lv * cfg.dv)?,
                })
            };
            let m = format!("{p}.mlp");
            let ple = if cfg.ple_layer == Some(l) {
                Some(Ple {
                    proj: Mat::load(&sh, &[format!("{p}.ple.key_proj.weight"), format!("{p}.ple.value_proj.weight")], cfg.ple_dim)?,
                    norm_key: sh.vector(&format!("{p}.ple.norm_key.weight"))?,
                    norm_query: sh.vector(&format!("{p}.ple.norm_query.weight"))?,
                    norm_conv: sh.vector(&format!("{p}.ple.norm_conv.weight"))?,
                    conv: sh.vector(&format!("{p}.ple.conv1d.weight"))?,
                    ngram: NGram::open(&sh, &p, cfg.ngram_parts, cfg.heads_per_ngram, cfg.ngram_size, cfg.eos)?,
                })
            } else {
                None
            };
            layers.push(Layer {
                mixer,
                attn_hc: hc(&if cfg.plain { format!("{p}.input_layernorm") } else { format!("{p}.attn_hyper_connection") }, true)?,
                mlp_hc: hc(&if cfg.plain { format!("{p}.post_attention_layernorm") } else { format!("{p}.mlp_hyper_connection") }, true)?,
                router: Mat::load(&sh, &[format!("{m}.gate.weight")], h)?,
                shared_gate_up: Mat::load(&sh, &[format!("{m}.shared_expert.gate_proj.weight"), format!("{m}.shared_expert.up_proj.weight")], h)?,
                shared_down: Mat::load(&sh, &[format!("{m}.shared_expert.down_proj.weight")], cfg.shared_inter)?,
                shared_gate: sh.vector(&format!("{m}.shared_expert_gate.weight"))?,
                ple,
            });
            eprint!("\rloaded layer {}/{}", l + 1, cfg.layers);
        }
        eprintln!();
        let final_hc = hc(&if cfg.plain { format!("{PREFIX}.norm") } else { format!("{PREFIX}.hyper_connection_mixer") }, false)?;
        let lm_head = Mat::load(&sh, &["lm_head.weight".to_owned()], h)?;
        let embed = sh.get(&format!("{PREFIX}.embed_tokens.weight"))?.clone();
        if embed.dtype != "BF16" || embed.shape != [cfg.vocab, h] {
            return Err(fail("unexpected embed_tokens layout"));
        }
        let rd = 2 * cfg.rot_half;
        let inv_freq = (0..cfg.rot_half).map(|i| 1.0 / cfg.theta.powf((2 * i) as f32 / rd as f32)).collect();
        if opt.mlock {
            let mut mats: Vec<&Mat> = vec![&lm_head, &final_hc.down, &final_hc.up];
            for l in &layers {
                for hc in [&l.attn_hc, &l.mlp_hc] {
                    mats.extend([&hc.down, &hc.up]);
                    mats.extend(hc.inject.iter());
                }
                mats.extend([&l.router, &l.shared_gate_up, &l.shared_down]);
                match &l.mixer {
                    Mixer::Delta(d) => mats.extend([&d.proj, &d.out]),
                    Mixer::Attn(a) => mats.extend([&a.proj, &a.out]),
                }
                if let Some(p) = &l.ple {
                    mats.push(&p.proj);
                }
            }
            let total: usize = mats.iter().map(|m| m.data.len() * 2).sum();
            let ok = mats.iter().all(|m| pin(&m.data[..]));
            eprintln!("mlock {:.2} GB of resident weights: {}", total as f64 / 1e9, if ok { "ok" } else { "FAILED (continuing unpinned)" });
        }
        let store = Store::open(sh.clone(), PREFIX, cfg.layers, cfg.experts, h, cfg.inter, opt.cache_bytes, opt.policy, 1)?;
        store.start(opt.io_depth);
        let n = cfg.layers;
        Ok(Model {
            cfg,
            shards: sh,
            store,
            layers,
            final_hc,
            lm_head,
            embed,
            inv_freq,
            lookahead: opt.lookahead,
            pending_pred: Mutex::new(vec![None; n]),
            predict: Mutex::new(Predict::default()),
            gpu: if opt.gpu { Some(Gpu::new(opt.gpu_mem)?) } else { None },
            trace: Mutex::new(None),
            kv_mode: opt.kv.clone(),
            chunk: opt.chunk.max(1),
            sub: opt.sub_chunk.max(1),
            kv_stats: Mutex::new(KvStats::default()),
            gw: Mutex::new(None),
            wrapped: Mutex::new(std::collections::HashMap::new()),
        })
    }

    pub fn new_session(&self) -> io::Result<Session> {
        let c = &self.cfg;
        if std::env::var_os("QWEN4_GPU_PREFILL").is_some() {
            GPU_PREFILL.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(v) = std::env::var("QWEN4_PREFILL_AHEAD").ok().and_then(|v| v.parse().ok()) {
            PREFILL_AHEAD.store(v, std::sync::atomic::Ordering::Relaxed);
        }
        crate::kv::HEAD_DIM.store(c.head_dim, std::sync::atomic::Ordering::Relaxed);
        let mut layers = Vec::new();
        for l in 0..c.layers {
            layers.push(if c.full[l] {
                LState::Attn(AttnState { kv: LayerKv::new(&self.kv_mode, c.kv_heads * c.head_dim, c.idx_group, l, 8192)?, ck: Vec::new(), pending: Vec::new() })
            } else {
                LState::Delta { conv: Vec::new(), s: vec![0.0; c.lv * c.dk * c.dv] }
            });
        }
        Ok(Session { tokens: Vec::new(), layers, ple_hist: Vec::new(), gstate: None })
    }

    /// Starts recording routes (with next-layer predictions of `pred_width`).
    pub fn start_trace(&self, pred_width: usize) {
        let l = self.cfg.layers;
        *self.trace.lock().unwrap() = Some(RouteTrace { top_k: self.cfg.top_k, pred_width, routes: vec![Vec::new(); l], preds: vec![Vec::new(); l] });
    }

    pub fn take_trace(&self) -> Option<RouteTrace> {
        self.trace.lock().unwrap().take()
    }

    pub fn gpu_memory(&self) -> Option<(usize, usize)> {
        self.gpu.as_ref().map(Gpu::memory)
    }

    pub fn has_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// GEMM on the GPU for large row counts, otherwise on the CPU.
    fn mm(&self, w: W, x: &[f32], t: usize) -> Vec<f32> {
        if let (Some(g), true) = (&self.gpu, t >= GPU_MIN_ROWS) {
            match g.gemm(w, x, t) {
                Ok(y) => return y,
                Err(e) => eprintln!("GPU gemm failed ({e}); falling back to CPU"),
            }
        }
        matmul(w, x, t)
    }

    /// cos/sin (rounded to BF16, as in the reference) at position `p`.
    fn rope_at(&self, p: usize) -> (Vec<f32>, Vec<f32>) {
        let a: Vec<f32> = self.inv_freq.iter().map(|f| p as f32 * f).collect();
        // QWEN4_EXACT_ROPE=1 keeps f32 tables (to compare with a float32 reference run).
        static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let r = if *EXACT.get_or_init(|| std::env::var_os("QWEN4_EXACT_ROPE").is_some()) { |x: f32| x } else { round_bf16 };
        (a.iter().map(|x| r(x.cos())).collect(), a.iter().map(|x| r(x.sin())).collect())
    }

    /// Token-embedding rows, one positioned read per distinct token.
    fn embed_rows(&self, ids: &[u32]) -> io::Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut uniq: Vec<u32> = ids.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        if let Some(&bad) = uniq.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            return Err(fail(format!("token id {bad} out of range")));
        }
        let n = 16.min(uniq.len()).max(1);
        let rows: io::Result<Vec<Vec<f32>>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..n)
                .map(|i| {
                    let uniq = &uniq;
                    s.spawn(move || -> io::Result<Vec<f32>> {
                        let mut out = Vec::new();
                        let mut buf = vec![0u8; h * 2];
                        for &id in uniq.iter().skip(i).step_by(n) {
                            self.shards.read_at(self.embed.file, self.embed.offset + (id as usize * h * 2) as u64, &mut buf)?;
                            out.extend(bf16_vec(&buf));
                        }
                        Ok(out)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let rows = rows?;
        let mut table = std::collections::HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            for (j, id) in uniq.iter().skip(i).step_by(n).enumerate() {
                table.insert(*id, &r[j * h..(j + 1) * h]);
            }
        }
        let mut out = Vec::with_capacity(ids.len() * h);
        for id in ids {
            out.extend_from_slice(table[id]);
        }
        Ok(out)
    }

    /// Loads the n-gram rows for a whole prompt up front (their addresses
    /// depend only on token ids), choosing sequential or random reads per shard.
    pub fn preload_ngrams(&self, tokens: &[u32]) -> io::Result<()> {
        for layer in &self.layers {
            if let Some(p) = &layer.ple {
                let ids: Vec<u64> = (0..tokens.len()).flat_map(|q| p.ngram.ids(tokens, q)).collect();
                p.ngram.preload(&self.shards, ids)?;
            }
        }
        Ok(())
    }

    /// Runs `new` tokens (any length: long prompts are processed in chunks).
    /// Returns logits of the last token and, if `trace_from` is set, the
    /// hyper-stream state of positions >= trace_from after embedding and after
    /// every layer (`[layers+1][rows * hc * hidden]`).
    pub fn forward(&self, s: &mut Session, new: &[u32], trace_from: Option<usize>) -> io::Result<(Vec<f32>, Vec<Vec<f32>>)> {
        if let Some(g) = &self.gpu {
            if new.len() == 1 && trace_from.is_none() && GPU_DECODE.load(std::sync::atomic::Ordering::Relaxed) && self.trace.lock().unwrap().is_none() {
                return Ok((self.decode_gpu(g, s, new[0])?, Vec::new()));
            }
            if s.gstate.is_some() {
                self.gstate_to_cpu(g, s)?;
            }
            // A CPU pass (prefill) cycles the expert cache: do not keep evicted buffers alive.
            self.wrapped.lock().unwrap().clear();
        }
        let mut traces: Vec<Vec<f32>> = Vec::new();
        let mut logits = Vec::new();
        let total = new.len();
        let mut done = 0;
        for chunk in new.chunks(self.chunk) {
            let t0 = std::time::Instant::now();
            let (lg, tr) = self.forward_chunk(s, chunk, trace_from)?;
            logits = lg;
            if traces.is_empty() {
                traces = tr;
            } else {
                for (a, b) in traces.iter_mut().zip(tr) {
                    a.extend(b);
                }
            }
            done += chunk.len();
            if total > self.chunk {
                eprintln!("  prefill {done}/{total} tokens, chunk {:.1}s | {}", t0.elapsed().as_secs_f64(), self.store.stats().line());
            }
        }
        Ok((logits, traces))
    }

    fn forward_chunk(&self, s: &mut Session, new: &[u32], trace_from: Option<usize>) -> io::Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let c = &self.cfg;
        let (h, hw, t) = (c.hidden, c.hidden * c.hc, new.len());
        let p0 = s.tokens.len();
        s.tokens.extend_from_slice(new);
        let tp = std::time::Instant::now();
        let e = self.embed_rows(new)?;
        let mut x = vec![0f32; t * hw];
        par_rows(&mut x, hw, |ti, r| {
            for g in 0..c.hc {
                r[g * h..(g + 1) * h].copy_from_slice(&e[ti * h..(ti + 1) * h]);
            }
        });
        drop(e);
        prof(9, tp);
        let tf = trace_from.map(|f| f.saturating_sub(p0).min(t));
        let mut traces = Vec::new();
        if let Some(f) = tf {
            traces.push(x[f * hw..].to_vec());
        }
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let tp = std::time::Instant::now();
                self.ple(ple, s, &mut x, p0, t)?;
                prof(7, tp);
            }
            let (mixed, inj) = self.hc_all(&layer.attn_hc, &x, t);
            let tp = std::time::Instant::now();
            let out = match (&layer.mixer, &mut s.layers[l]) {
                (Mixer::Delta(d), LState::Delta { conv, s: st }) => {
                    let o = self.delta(d, conv, st, &mixed, t);
                    prof(1, tp);
                    o
                }
                (Mixer::Attn(a), LState::Attn(st)) => {
                    let o = if self.gpu.is_some() && t >= GPU_MIN_ROWS { self.attn_gpu(a, st, &mixed, p0, t)? } else { self.attn_cpu(a, st, &mixed, p0, t)? };
                    prof(2, tp);
                    o
                }
                _ => unreachable!(),
            };
            drop(mixed);
            inject(&mut x, &out, &inj, c.hc, h);
            let (mixed, inj) = self.hc_all(&layer.mlp_hc, &x, t);
            let out = self.moe(l, layer, &mixed, t);
            inject(&mut x, &out, &inj, c.hc, h);
            if let Some(f) = tf {
                traces.push(x[f * hw..].to_vec());
            }
            if let Some(g) = &self.gpu {
                g.clear_cache();
            }
        }
        let tp = std::time::Instant::now();
        let (last, _) = self.hc(&self.final_hc, &x[(t - 1) * hw..], 1);
        let logits = matmul(self.lm_head.w(), &last, 1);
        prof(8, tp);
        Ok((logits, traces))
    }

    fn hc_all(&self, p: &Hc, x: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
        let tp = std::time::Instant::now();
        let hw = self.cfg.hidden * self.cfg.hc;
        let mut mixed = Vec::with_capacity(t * self.cfg.hidden);
        let mut inj = Vec::with_capacity(t * self.cfg.hc);
        for a in (0..t).step_by(self.sub) {
            let n = self.sub.min(t - a);
            let (m, i) = self.hc(p, &x[a * hw..(a + n) * hw], n);
            mixed.extend(m);
            inj.extend(i);
        }
        prof(0, tp);
        (mixed, inj)
    }

    /// Gated residual: returns the mixed block input `[t, h]` and the
    /// per-stream injection weights `[t, hc]`.
    fn hc(&self, p: &Hc, x: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let (h, n) = (c.hidden, c.hc);
        let hw = h * n;
        if c.plain {
            // Pre-norm residual: block input RMSNorm(x), output added with weight 1.
            let mut xn = x[..t * h].to_vec();
            par_rows(&mut xn, h, |_, r| rms_norm_1p(r, &p.norm, h, c.eps));
            return (xn, vec![1.0; t]);
        }
        let mut xn = x[..t * hw].to_vec();
        par_rows(&mut xn, hw, |_, r| rms_norm_1p(r, &p.norm, h, c.eps));
        let mut d = self.mm(p.down.w(), &xn, t);
        for v in &mut d {
            *v = silu(*v / n as f32);
        }
        let u = self.mm(p.up.w(), &d, t);
        let mut mixed = vec![0f32; t * h];
        par_rows(&mut mixed, h, |ti, m| {
            for g in 0..n {
                let o = ti * hw + g * h;
                for i in 0..h {
                    m[i] += sigmoid(u[o + i]) * xn[o + i];
                }
            }
            for v in m.iter_mut() {
                *v /= n as f32;
            }
        });
        let inj = match &p.inject {
            Some(m) => self.mm(m.w(), &xn, t).into_iter().map(|v| 2.0 * sigmoid(v / n as f32)).collect(),
            None => Vec::new(),
        };
        (mixed, inj)
    }

    fn ple(&self, p: &Ple, s: &mut Session, x: &mut [f32], p0: usize, t: usize) -> io::Result<()> {
        let c = &self.cfg;
        let (h, n, hw) = (c.hidden, c.hc, c.hidden * c.hc);
        let dil = c.ngram_size;
        let k = c.ple_kernel;
        let hist_len = (k - 1) * dil;
        for a in (0..t).step_by(self.sub) {
            let m = self.sub.min(t - a);
            let ids: Vec<Vec<u64>> = (p0 + a..p0 + a + m).map(|q| p.ngram.ids(&s.tokens, q)).collect();
            let emb: Vec<f32> = p.ngram.embed(&self.shards, &ids)?.concat();
            let kv = self.mm(p.proj.w(), &emb, m); // [m, hw + h]
            let xs = &x[a * hw..(a + m) * hw];
            let mut gv = vec![0f32; m * hw];
            par_rows(&mut gv, hw, |ti, out| {
                let row = &kv[ti * (hw + h)..(ti + 1) * (hw + h)];
                let mut key = row[..hw].to_vec();
                rms_norm_1p(&mut key, &p.norm_key, h, c.eps);
                let mut q = xs[ti * hw..(ti + 1) * hw].to_vec();
                rms_norm_1p(&mut q, &p.norm_query, h, c.eps);
                let value = &row[hw..];
                for g in 0..n {
                    let gate = dot(&key[g * h..(g + 1) * h], &q[g * h..(g + 1) * h]) / (h as f32).sqrt();
                    let gate = gate.abs().max(1e-6).sqrt() * gate.signum();
                    let sg = sigmoid(gate);
                    for i in 0..h {
                        out[g * h + i] = sg * value[i];
                    }
                }
            });
            let mut gvn = gv.clone();
            par_rows(&mut gvn, hw, |_, r| rms_norm_1p(r, &p.norm_conv, h, c.eps));
            // ext = previous normed rows (up to hist_len) followed by this sub-chunk's.
            let prev = s.ple_hist.len();
            let ext_at = |i: usize| -> &[f32] { if i < prev { &s.ple_hist[i] } else { &gvn[(i - prev) * hw..(i - prev + 1) * hw] } };
            let mut add = vec![0f32; m * hw];
            par_rows(&mut add, hw, |ti, o| {
                let cur = prev + ti;
                for ch in 0..hw {
                    let mut acc = 0.0;
                    for j in 0..k {
                        let back = (k - 1 - j) * dil;
                        if back <= cur {
                            acc += p.conv[ch * k + j] * ext_at(cur - back)[ch];
                        }
                    }
                    o[ch] = gv[ti * hw + ch] + silu(acc);
                }
            });
            let total = prev + m;
            let keep_from = total.saturating_sub(hist_len);
            let new_hist: Vec<Vec<f32>> = (keep_from..total).map(|i| ext_at(i).to_vec()).collect();
            s.ple_hist = new_hist;
            for (xv, av) in x[a * hw..(a + m) * hw].iter_mut().zip(&add) {
                *xv += av;
            }
        }
        Ok(())
    }

    fn delta(&self, d: &Delta, conv: &mut Vec<Vec<f32>>, st: &mut [f32], x: &[f32], t: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (lk, lv, dk, dv, kern) = (c.lk, c.lv, c.dk, c.dv, c.kernel);
        let qkv_w = 2 * lk * dk + lv * dv;
        let zw = lv * dv;
        let width = qkv_w + zw + 2 * lv;
        let group = lv / lk;
        let qs = 1.0 / (dk as f32).sqrt();
        let mut out = Vec::with_capacity(t * c.hidden);
        for a in (0..t).step_by(self.sub) {
            let m = self.sub.min(t - a);
            let proj = self.mm(d.proj.w(), &x[a * c.hidden..(a + m) * c.hidden], m);
            // Causal depthwise conv over [state rows | new rows], then SiLU and q/k L2 norms.
            let prev = conv.len();
            let row_at = |i: usize| -> &[f32] { if i < prev { &conv[i] } else { &proj[(i - prev) * width..(i - prev) * width + qkv_w] } };
            let mut mixed = vec![0f32; m * qkv_w];
            par_rows(&mut mixed, qkv_w, |ti, mrow| {
                let cur = prev + ti;
                for (ch, mv) in mrow.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for j in 0..kern {
                        let back = kern - 1 - j;
                        if back <= cur {
                            acc += d.conv[ch * kern + j] * row_at(cur - back)[ch];
                        }
                    }
                    *mv = silu(acc);
                }
                let (qa, rest) = mrow.split_at_mut(lk * dk);
                let (ka, _) = rest.split_at_mut(lk * dk);
                for hh in 0..lk {
                    l2_normalize(&mut qa[hh * dk..(hh + 1) * dk], 1e-6);
                    for v in &mut qa[hh * dk..(hh + 1) * dk] {
                        *v *= qs;
                    }
                    l2_normalize(&mut ka[hh * dk..(hh + 1) * dk], 1e-6);
                }
            });
            let total = prev + m;
            let new_conv: Vec<Vec<f32>> = (total.saturating_sub(kern - 1)..total).map(|i| row_at(i).to_vec()).collect();
            *conv = new_conv;
            // Recurrence: sequential over tokens, parallel over value heads.
            let nt = threads().min(lv);
            let per = lv.div_ceil(nt);
            let mixed = &mixed;
            let proj_ref = &proj;
            let parts: Vec<(usize, Vec<f32>)> = std::thread::scope(|sc| {
                let hs: Vec<_> = st
                    .chunks_mut(per * dk * dv)
                    .enumerate()
                    .map(|(ci, sts)| {
                        sc.spawn(move || {
                            let h0 = ci * per;
                            let nh = sts.len() / (dk * dv);
                            let mut o = vec![0f32; m * nh * dv];
                            let mut mem = vec![0f32; dv];
                            let mut delta = vec![0f32; dv];
                            for ti in 0..m {
                                let mrow = &mixed[ti * qkv_w..(ti + 1) * qkv_w];
                                let prow = &proj_ref[ti * width..(ti + 1) * width];
                                let z = &prow[qkv_w..qkv_w + zw];
                                let b = &prow[qkv_w + zw..qkv_w + zw + lv];
                                let av = &prow[qkv_w + zw + lv..];
                                for j in 0..nh {
                                    let hv = h0 + j;
                                    let kh = hv / group;
                                    let q = &mrow[kh * dk..(kh + 1) * dk];
                                    let k = &mrow[lk * dk + kh * dk..lk * dk + (kh + 1) * dk];
                                    let v = &mrow[2 * lk * dk + hv * dv..2 * lk * dk + (hv + 1) * dv];
                                    let decay = (-d.a_log[hv].exp() * softplus(av[hv] + d.dt_bias[hv])).exp();
                                    let beta = sigmoid(b[hv]);
                                    let s = &mut sts[j * dk * dv..(j + 1) * dk * dv];
                                    mem.fill(0.0);
                                    for (kk, &kv) in k.iter().enumerate() {
                                        let srow = &s[kk * dv..(kk + 1) * dv];
                                        for jj in 0..dv {
                                            mem[jj] += srow[jj] * kv;
                                        }
                                    }
                                    for jj in 0..dv {
                                        delta[jj] = (v[jj] - decay * mem[jj]) * beta;
                                    }
                                    let oh = &mut o[(ti * nh + j) * dv..(ti * nh + j + 1) * dv];
                                    for kk in 0..dk {
                                        let srow = &mut s[kk * dv..(kk + 1) * dv];
                                        let (kv, qv) = (k[kk], q[kk]);
                                        for jj in 0..dv {
                                            srow[jj] = srow[jj] * decay + kv * delta[jj];
                                            oh[jj] += srow[jj] * qv;
                                        }
                                    }
                                    let ms = oh.iter().map(|v| v * v).sum::<f32>() / dv as f32;
                                    let r = 1.0 / (ms + c.eps).sqrt();
                                    for jj in 0..dv {
                                        let zg = z[hv * dv + jj];
                                        let g = if c.sigmoid_gate { sigmoid(zg) } else { silu(zg) };
                                        oh[jj] = oh[jj] * r * d.norm[jj] * g;
                                    }
                                }
                            }
                            (h0, o)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut core = vec![0f32; m * zw];
            for (h0, o) in parts {
                let nh = o.len() / (m * dv);
                for ti in 0..m {
                    core[ti * zw + h0 * dv..ti * zw + (h0 + nh) * dv].copy_from_slice(&o[ti * nh * dv..(ti + 1) * nh * dv]);
                }
            }
            out.extend(self.mm(d.out.w(), &core, m));
        }
        out
    }

    /// Per-token projections of an attention layer: q (normed, roped), gate,
    /// k (normed, roped), v, indexer q (normed, roped), raw indexer k.
    fn attn_rows(&self, a: &Attn, proj: &[f32], p: usize) -> [Vec<f32>; 6] {
        let c = &self.cfg;
        let (nh, kvh, hd, ih, id) = (c.heads, c.kv_heads, c.head_dim, c.idx_heads, c.idx_dim);
        let (qw, kw) = (nh * hd * 2, kvh * hd);
        let (cos, sin) = self.rope_at(p);
        let mut q = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for hh in 0..nh {
            q[hh * hd..(hh + 1) * hd].copy_from_slice(&proj[hh * 2 * hd..hh * 2 * hd + hd]);
            gate[hh * hd..(hh + 1) * hd].copy_from_slice(&proj[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
        }
        rms_norm_1p(&mut q, &a.q_norm, hd, c.eps);
        for hh in 0..nh {
            rope(&mut q[hh * hd..(hh + 1) * hd], &cos, &sin);
        }
        let mut k = proj[qw..qw + kw].to_vec();
        rms_norm_1p(&mut k, &a.k_norm, hd, c.eps);
        for hh in 0..kvh {
            rope(&mut k[hh * hd..(hh + 1) * hd], &cos, &sin);
        }
        let v = proj[qw + kw..qw + 2 * kw].to_vec();
        if id == 0 {
            return [q, gate, k, v, Vec::new(), Vec::new()];
        }
        let mut iq = proj[qw + 2 * kw..qw + 2 * kw + ih * id].to_vec();
        rms_norm_1p(&mut iq, &a.iq_norm, id, c.eps);
        for hh in 0..ih {
            rope(&mut iq[hh * id..(hh + 1) * id], &cos, &sin);
        }
        let ik = proj[qw + 2 * kw + ih * id..qw + 2 * kw + (ih + 1) * id].to_vec();
        [q, gate, k, v, iq, ik]
    }

    /// Adds a raw indexer key; closes a compressed group when it fills.
    fn push_index_key(&self, a: &Attn, st: &mut AttnState, ik: &[f32], p: usize) {
        let c = &self.cfg;
        let (id, gs) = (c.idx_dim, c.idx_group);
        if id == 0 {
            return;
        }
        st.pending.extend_from_slice(ik);
        if st.pending.len() == gs * id {
            let mut m = vec![0f32; id];
            for r in st.pending.chunks(id) {
                for (a, b) in m.iter_mut().zip(r) {
                    *a += b;
                }
            }
            for v in &mut m {
                *v /= gs as f32;
            }
            rms_norm_1p(&mut m, &a.ik_norm, id, c.eps);
            let (gc, gsn) = self.rope_at(p + 1 - gs);
            rope(&mut m, &gc, &gsn);
            st.ck.extend_from_slice(&m);
            st.pending.clear();
        }
    }

    /// QSA token selection for one query at position `p` (sorted token ids).
    fn select_cpu(&self, ck: &[f32], iq: &[f32], p: usize) -> Vec<usize> {
        let c = &self.cfg;
        let (ih, id, gs) = (c.idx_heads, c.idx_dim, c.idx_group);
        let budget = c.idx_budget / gs;
        let complete = (p + 1) / gs;
        if complete <= budget {
            return (0..=p).collect();
        }
        let mut sc = vec![(0f32, 0usize); complete];
        let score = |g: usize| -> f32 {
            let kg = &ck[g * id..(g + 1) * id];
            (0..ih).map(|hh| dot(&iq[hh * id..(hh + 1) * id], kg).max(0.0)).sum()
        };
        let n = if complete > 8192 { threads() } else { 1 };
        let per = complete.div_ceil(n);
        std::thread::scope(|s| {
            for (ci, ch) in sc.chunks_mut(per).enumerate() {
                let score = &score;
                s.spawn(move || {
                    for (j, v) in ch.iter_mut().enumerate() {
                        let g = ci * per + j;
                        *v = (score(g), g);
                    }
                });
            }
        });
        sc.select_nth_unstable_by(budget - 1, |a, b| b.0.total_cmp(&a.0));
        let mut groups: Vec<usize> = sc[..budget].iter().map(|x| x.1).collect();
        groups.sort_unstable();
        let mut v: Vec<usize> = groups.iter().flat_map(|g| g * gs..(g + 1) * gs).collect();
        v.extend(complete * gs..=p);
        v
    }

    /// Attention on the CPU, token by token (decode and exact checks).
    fn attn_cpu(&self, a: &Attn, st: &mut AttnState, x: &[f32], p0: usize, t: usize) -> io::Result<Vec<f32>> {
        let c = &self.cfg;
        let (nh, kvh, hd) = (c.heads, c.kv_heads, c.head_dim);
        let width = nh * hd * 2 + 2 * kvh * hd + (c.idx_heads + 1) * c.idx_dim;
        let proj = self.mm(a.proj.w(), x, t);
        let mut core = vec![0f32; t * nh * hd];
        let scale = 1.0 / (hd as f32).sqrt();
        let rep = nh / kvh;
        for ti in 0..t {
            let p = p0 + ti;
            let [q, gate, k, v, iq, ik] = self.attn_rows(a, &proj[ti * width..(ti + 1) * width], p);
            st.kv.append(&k, &v)?;
            self.push_index_key(a, st, &ik, p);
            let tokens = self.select_cpu(&st.ck, &iq, p);
            let (ks, vs) = st.kv.gather(&tokens)?;
            let w = kvh * hd;
            par_rows(&mut core[ti * nh * hd..(ti + 1) * nh * hd], hd, |hh, oh| {
                let kv = hh / rep;
                let qh = &q[hh * hd..(hh + 1) * hd];
                let mut sw: Vec<f32> = (0..tokens.len()).map(|i| dot(qh, &ks[i * w + kv * hd..i * w + (kv + 1) * hd]) * scale).collect();
                softmax(&mut sw);
                for (i, pw) in sw.iter().enumerate() {
                    let vr = &vs[i * w + kv * hd..i * w + (kv + 1) * hd];
                    for d in 0..hd {
                        oh[d] += pw * vr[d];
                    }
                }
                for d in 0..hd {
                    oh[d] *= sigmoid(gate[hh * hd + d]);
                }
            });
        }
        Ok(self.mm(a.out.w(), &core, t))
    }

    /// Attention on the GPU for long chunks: (1) project and store K/V and
    /// compressed indexer keys for the chunk; (2) upload the layer's K/V once;
    /// (3) per query block: indexer top-k on the GPU, then block-union sparse attention.
    fn attn_gpu(&self, a: &Attn, st: &mut AttnState, x: &[f32], p0: usize, t: usize) -> io::Result<Vec<f32>> {
        let g = self.gpu.as_ref().unwrap();
        let c = &self.cfg;
        let (nh, kvh, hd, ih, id, gs) = (c.heads, c.kv_heads, c.head_dim, c.idx_heads, c.idx_dim, c.idx_group);
        let width = nh * hd * 2 + 2 * kvh * hd + (ih + 1) * id;
        let h = c.hidden;
        let budget = c.idx_budget / gs;
        // Pass 1: K/V and indexer keys.
        for a0 in (0..t).step_by(self.sub) {
            let m = self.sub.min(t - a0);
            let proj = self.mm(a.proj.w(), &x[a0 * h..(a0 + m) * h], m);
            let rows: Vec<[Vec<f32>; 6]> = (0..m).map(|i| self.attn_rows(a, &proj[i * width..(i + 1) * width], p0 + a0 + i)).collect();
            let ks: Vec<f32> = rows.iter().flat_map(|r| r[2].iter().copied()).collect();
            let vs: Vec<f32> = rows.iter().flat_map(|r| r[3].iter().copied()).collect();
            st.kv.append(&ks, &vs)?;
            for (i, r) in rows.iter().enumerate() {
                self.push_index_key(a, st, &r[5], p0 + a0 + i);
            }
        }
        // Device copies of this layer's K/V and compressed keys.
        let (kb, vb) = st.kv.all_bf16()?;
        let n = st.kv.n as i32;
        let kd = g.upload_bf16(&kb, &[n, kvh as i32, hd as i32]);
        let vd = g.upload_bf16(&vb, &[n, kvh as i32, hd as i32]);
        drop((kb, vb));
        let groups = if id == 0 { 0 } else { st.ck.len() / id };
        let ckd = if groups > budget { Some(g.upload_f32(&st.ck, &[groups as i32, id as i32])) } else { None };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = Vec::with_capacity(t * h);
        // Pass 2: queries.
        for a0 in (0..t).step_by(self.sub) {
            let m = self.sub.min(t - a0);
            let proj = self.mm(a.proj.w(), &x[a0 * h..(a0 + m) * h], m);
            let mut qs = vec![0f32; m * nh * hd];
            let mut gates = vec![0f32; m * nh * hd];
            let mut iqs = vec![0f32; m * ih * id];
            for i in 0..m {
                let [q, gate, _, _, iq, _] = self.attn_rows(a, &proj[i * width..(i + 1) * width], p0 + a0 + i);
                qs[i * nh * hd..(i + 1) * nh * hd].copy_from_slice(&q);
                gates[i * nh * hd..(i + 1) * nh * hd].copy_from_slice(&gate);
                iqs[i * ih * id..(i + 1) * ih * id].copy_from_slice(&iq);
            }
            drop(proj);
            // Token selections for every query of the sub-chunk.
            let mut sel: Vec<Vec<usize>> = Vec::with_capacity(m);
            for b0 in (0..m).step_by(INDEX_BLOCK) {
                let bn = INDEX_BLOCK.min(m - b0);
                let need: Vec<usize> = (b0..b0 + bn).filter(|&i| (p0 + a0 + i + 1) / gs > budget).collect();
                let mut top: Vec<i32> = Vec::new();
                if let (false, Some(ckd)) = (need.is_empty(), &ckd) {
                    let mut mask = vec![f32::NEG_INFINITY; need.len() * groups];
                    let mut qsel = Vec::with_capacity(need.len() * ih * id);
                    for (r, &i) in need.iter().enumerate() {
                        let complete = (p0 + a0 + i + 1) / gs;
                        mask[r * groups..r * groups + complete].fill(0.0);
                        qsel.extend_from_slice(&iqs[i * ih * id..(i + 1) * ih * id]);
                    }
                    top = g.index_topk(ckd, groups, &qsel, ih, id, &mask, need.len(), budget)?;
                }
                let mut r = 0;
                for i in b0..b0 + bn {
                    let p = p0 + a0 + i;
                    let complete = (p + 1) / gs;
                    if complete <= budget {
                        sel.push((0..=p).collect());
                    } else {
                        let mut gsel: Vec<usize> = top[r * budget..(r + 1) * budget].iter().map(|&x| x as usize).collect();
                        r += 1;
                        gsel.sort_unstable();
                        let mut v: Vec<usize> = gsel.iter().flat_map(|g| g * gs..(g + 1) * gs).collect();
                        v.extend(complete * gs..=p);
                        sel.push(v);
                    }
                }
            }
            // Block-union attention.
            let mut core = vec![0f32; m * nh * hd];
            let mut b0 = 0;
            while b0 < m {
                let mut bn = ATTN_BLOCK.min(m - b0);
                let union = loop {
                    let mut u: Vec<usize> = sel[b0..b0 + bn].iter().flatten().copied().collect();
                    u.sort_unstable();
                    u.dedup();
                    if u.len() <= MAX_UNION || bn == 1 {
                        break u;
                    }
                    bn /= 2;
                };
                let pos: std::collections::HashMap<usize, usize> = union.iter().enumerate().map(|(i, &tk)| (tk, i)).collect();
                let mut mask = vec![f32::NEG_INFINITY; bn * union.len()];
                for (r, s) in sel[b0..b0 + bn].iter().enumerate() {
                    for tk in s {
                        mask[r * union.len() + pos[tk]] = 0.0;
                    }
                }
                let ui: Vec<i32> = union.iter().map(|&x| x as i32).collect();
                let o = g.block_attention(&kd, &vd, kvh, hd, &qs[b0 * nh * hd..(b0 + bn) * nh * hd], nh, &ui, &mask, bn, scale)?;
                let dst = &mut core[b0 * nh * hd..(b0 + bn) * nh * hd];
                for (i, (d, v)) in dst.iter_mut().zip(&o).enumerate() {
                    *d = v * sigmoid(gates[b0 * nh * hd + i]);
                }
                b0 += bn;
            }
            out.extend(self.mm(a.out.w(), &core, m));
        }
        Ok(out)
    }

    fn moe(&self, l: usize, layer: &Layer, x: &[f32], t: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (h, ne, k) = (c.hidden, c.experts, c.top_k);
        let tp = std::time::Instant::now();
        let logits = self.mm(layer.router.w(), x, t);
        let mut route: Vec<Vec<(usize, f32)>> = vec![Vec::new(); t];
        std::thread::scope(|s| {
            let n = if t >= 256 { threads() } else { 1 };
            let per = t.div_ceil(n);
            for (ci, ch) in route.chunks_mut(per).enumerate() {
                let logits = &logits;
                s.spawn(move || {
                    for (j, r) in ch.iter_mut().enumerate() {
                        let ti = ci * per + j;
                        let mut p = logits[ti * ne..(ti + 1) * ne].to_vec();
                        softmax(&mut p);
                        let mut idx: Vec<usize> = (0..ne).collect();
                        idx.select_nth_unstable_by(k - 1, |&a, &b| p[b].total_cmp(&p[a]));
                        let mut top: Vec<(usize, f32)> = idx[..k].iter().map(|&e| (e, p[e])).collect();
                        if c.norm_topk {
                            let s: f32 = top.iter().map(|x| x.1).sum();
                            for v in &mut top {
                                v.1 /= s;
                            }
                        }
                        *r = top;
                    }
                });
            }
        });
        if let Some(tr) = self.trace.lock().unwrap().as_mut() {
            for r in &route {
                let mut r = r.clone();
                r.sort_by(|a, b| b.1.total_cmp(&a.1));
                tr.routes[l].extend(r.iter().map(|x| x.0 as u8));
            }
            if l + 1 < c.layers {
                let nl = self.mm(self.layers[l + 1].router.w(), x, t);
                let w = tr.pred_width;
                for ti in 0..t {
                    let r = &nl[ti * ne..(ti + 1) * ne];
                    let mut idx: Vec<usize> = (0..ne).collect();
                    idx.sort_by(|&a, &b| r[b].total_cmp(&r[a]));
                    tr.preds[l + 1].extend(idx[..w].iter().map(|&e| e as u8));
                }
            }
        }
        // Tokens per expert.
        let mut lists: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for (ti, r) in route.iter().enumerate() {
            for &(e, w) in r {
                lists[e].push((ti, w));
            }
        }
        let needed: Vec<usize> = (0..ne).filter(|&e| !lists[e].is_empty()).collect();
        let prefill = t > 16;
        if let Some(pred) = self.pending_pred.lock().unwrap()[l].take() {
            let mut st = self.predict.lock().unwrap();
            st.predicted += pred.len() as u64;
            st.actual += needed.len() as u64;
            st.correct += needed.iter().filter(|e| pred.binary_search(e).is_ok()).count() as u64;
        }
        if prefill {
            // Every expert of this layer is read once for the whole chunk; the
            // next layer (which a long chunk also touches almost entirely) is queued behind it.
            self.store.prefetch(l, &needed);
            // PREFILL_AHEAD (default 1; moe-serve uses 2) layers are queued behind it.
            for d in 1..=PREFILL_AHEAD.load(std::sync::atomic::Ordering::Relaxed) {
                if l + d < c.layers {
                    self.store.prefetch(l + d, &(0..ne).collect::<Vec<_>>());
                }
            }
        } else if self.lookahead > 0 && l + 1 < c.layers {
            let nl = matmul(self.layers[l + 1].router.w(), x, t);
            let mut pred = Vec::new();
            for ti in 0..t {
                let r = &nl[ti * ne..(ti + 1) * ne];
                let mut idx: Vec<usize> = (0..ne).collect();
                let kk = self.lookahead.min(ne);
                idx.select_nth_unstable_by(kk - 1, |&a, &b| r[b].total_cmp(&r[a]));
                pred.extend_from_slice(&idx[..kk]);
            }
            pred.sort_unstable();
            pred.dedup();
            self.store.prefetch(l + 1, &pred);
            self.pending_pred.lock().unwrap()[l + 1] = Some(pred);
        }
        prof(3, tp);
        // Shared expert (resident).
        let tp = std::time::Instant::now();
        let si = c.shared_inter;
        let mut out = vec![0f32; t * h];
        for a0 in (0..t).step_by(self.sub) {
            let m = self.sub.min(t - a0);
            let xs = &x[a0 * h..(a0 + m) * h];
            let su = self.mm(layer.shared_gate_up.w(), xs, m);
            let act: Vec<f32> = (0..m).flat_map(|ti| (0..si).map(move |j| (ti, j))).map(|(ti, j)| silu(su[ti * 2 * si + j]) * su[ti * 2 * si + si + j]).collect();
            let sd = self.mm(layer.shared_down.w(), &act, m);
            par_rows(&mut out[a0 * h..(a0 + m) * h], h, |ti, o| {
                let gg = sigmoid(dot(&layer.shared_gate, &xs[ti * h..(ti + 1) * h]));
                for i in 0..h {
                    o[i] = gg * sd[ti * h + i];
                }
            });
        }
        prof(6, tp);
        let i2 = c.inter;
        let run = |e: usize, data: &[u8], rows: &[(usize, f32)], st: bool| -> Vec<f32> {
            let xe: Vec<f32> = rows.iter().flat_map(|&(ti, _)| x[ti * h..(ti + 1) * h].iter().copied()).collect();
            let v = self.store.view(self.store.key(l, e), data);
            let n = rows.len();
            let (gu, act_in);
            if st {
                gu = matmul_st(v.gate_up, &xe, n);
            } else {
                gu = self.mm(v.gate_up, &xe, n);
            }
            act_in = (0..n).flat_map(|r| (0..i2).map(move |j| (r, j))).map(|(r, j)| silu(gu[r * 2 * i2 + j]) * gu[r * 2 * i2 + i2 + j]).collect::<Vec<f32>>();
            if st {
                matmul_st(v.down, &act_in, n)
            } else {
                self.mm(v.down, &act_in, n)
            }
        };
        if !prefill {
            let tp = std::time::Instant::now();
            let data = self.store.get(l, &needed);
            prof(4, tp);
            let tp = std::time::Instant::now();
            if t == 1 && GPU_MOE.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(g) = &self.gpu {
                    let views: Vec<_> = needed.iter().zip(&data).map(|(&e, d)| self.store.view(self.store.key(l, e), d)).collect();
                    let scales: Vec<Vec<f32>> = views
                        .iter()
                        .map(|v| match (v.gate_up, v.down) {
                            (W::Fp8 { scale: a, .. }, W::Fp8 { scale: b, .. }) => [a, b].concat(),
                            _ => Vec::new(),
                        })
                        .collect();
                    let bytes: Vec<&[u8]> = data.iter().map(|d| &d[..]).collect();
                    let sref: Vec<&[f32]> = scales.iter().map(|v| &v[..]).collect();
                    let wts: Vec<f32> = needed.iter().map(|&e| lists[e][0].1).collect();
                    let r = if self.store.format == crate::store::Format::Fp8 { g.moe_fp8(&bytes, &sref, &wts, &x[..h], h, i2) } else { g.moe_bf16(&bytes, &wts, &x[..h], h, i2) };
                    match r {
                        Ok(y) => {
                            for j in 0..h {
                                out[j] += y[j];
                            }
                            prof(5, tp);
                            return out;
                        }
                        Err(e) => {
                            eprintln!("GPU MoE failed ({e}); using the CPU path");
                            GPU_MOE.store(false, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
            let nt = threads().min(needed.len()).max(1);
            let results: Vec<Vec<f32>> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..nt)
                    .map(|w| {
                        let (needed, data, lists, run) = (&needed, &data, &lists, &run);
                        sc.spawn(move || (w..needed.len()).step_by(nt).map(|i| (i, run(needed[i], &data[i], &lists[needed[i]], true))).collect::<Vec<_>>())
                    })
                    .collect();
                let mut all: Vec<(usize, Vec<f32>)> = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
                all.sort_by_key(|x| x.0);
                all.into_iter().map(|x| x.1).collect()
            });
            for (i, d) in results.iter().enumerate() {
                for (ri, &(ti, wgt)) in lists[needed[i]].iter().enumerate() {
                    for j in 0..h {
                        out[ti * h + j] += wgt * d[ri * h + j];
                    }
                }
            }
            prof(5, tp);
        } else {
            if let Some(g) = &self.gpu {
                if GPU_PREFILL.load(std::sync::atomic::Ordering::Relaxed) && self.store.format == crate::store::Format::Fp8 {
                    match self.moe_prefill_gpu(g, l, &needed, &lists, x, t) {
                        Ok(add) => {
                            for (o, a) in out.iter_mut().zip(&add) {
                                *o += a;
                            }
                            return out;
                        }
                        Err(e) => {
                            eprintln!("GPU prefill experts failed ({e}); using the CPU path");
                            GPU_PREFILL.store(false, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
            for &e in &needed {
                let tp = std::time::Instant::now();
                let data = self.store.get(l, &[e]);
                prof(4, tp);
                let tp = std::time::Instant::now();
                let rows = &lists[e];
                let d = run(e, &data[0], rows, false);
                for (ri, &(ti, wgt)) in rows.iter().enumerate() {
                    let o = &mut out[ti * h..(ti + 1) * h];
                    for j in 0..h {
                        o[j] += wgt * d[ri * h + j];
                    }
                }
                prof(5, tp);
            }
        }
        out
    }
}

fn inject(x: &mut [f32], out: &[f32], inj: &[f32], n: usize, h: usize) {
    par_rows(x, h * n, |ti, xr| {
        for g in 0..n {
            let w = inj[ti * n + g];
            for i in 0..h {
                xr[g * h + i] += w * out[ti * h + i];
            }
        }
    });
}

// ---------------------------------------------------------------------------
// GPU decode path (one token): the resident weights are shared with Metal in place
// (ABuf), every dense stage runs as a lazy MLX graph, and the CPU only synchronises
// to read the router logits of each layer (to fetch the routed experts), the
// attention projections (KV cache, sparse selection) and the PLE layer input.
// ---------------------------------------------------------------------------

struct GMat {
    a: A,
    rows: usize,
    cols: usize,
}
impl GMat {
    fn new(g: &Gpu, m: &Mat) -> GMat {
        GMat { a: g.wrap_u16(m.data.padded()), rows: m.rows, cols: m.cols }
    }
    fn mv(&self, g: &Gpu, x: &A) -> io::Result<A> {
        g.gemv(&self.a, self.rows, self.cols, x)
    }
}

struct GHc {
    norm1p: A,
    /// Length of the norm weight (h, or n*h for per-stream weights).
    nlen: usize,
    down: Option<GMat>,
    up: Option<GMat>,
    inject: Option<GMat>,
}

struct GDelta {
    proj: GMat,
    conv_t: A,
    neg_a: A,
    dt_bias: A,
    norm: A,
    out: GMat,
}

struct GAttn {
    proj: GMat,
    out: GMat,
}

enum GMix {
    Delta(GDelta),
    Attn(GAttn),
}

struct GLayer {
    attn_hc: GHc,
    mlp_hc: GHc,
    mixer: GMix,
    router: GMat,
    sgu: GMat,
    sd: GMat,
    sgate: A,
}

struct GW {
    layers: Vec<GLayer>,
    final_hc: GHc,
    lm_head: GMat,
}

struct GState {
    conv: Vec<Option<A>>,
    st: Vec<Option<A>>,
}

impl Model {
    fn gw_build(&self, g: &Gpu) -> GW {
        let c = &self.cfg;
        let one_p = |w: &[f32]| g.vec(&w.iter().map(|v| 1.0 + v).collect::<Vec<_>>());
        let ghc = |p: &Hc| GHc {
            norm1p: one_p(&p.norm),
            nlen: p.norm.len(),
            down: (p.down.rows > 0).then(|| GMat::new(g, &p.down)),
            up: (p.up.rows > 0).then(|| GMat::new(g, &p.up)),
            inject: p.inject.as_ref().map(|m| GMat::new(g, m)),
        };
        let layers = self
            .layers
            .iter()
            .map(|l| GLayer {
                attn_hc: ghc(&l.attn_hc),
                mlp_hc: ghc(&l.mlp_hc),
                mixer: match &l.mixer {
                    Mixer::Delta(d) => {
                        let kern = c.kernel;
                        let ch = d.conv.len() / kern;
                        let mut ct = vec![0f32; kern * ch];
                        for i in 0..ch {
                            for j in 0..kern {
                                ct[j * ch + i] = d.conv[i * kern + j];
                            }
                        }
                        GMix::Delta(GDelta {
                            proj: GMat::new(g, &d.proj),
                            conv_t: g.upload_f32(&ct, &[kern as i32, ch as i32]),
                            neg_a: g.vec(&d.a_log.iter().map(|v| -v.exp()).collect::<Vec<_>>()),
                            dt_bias: g.vec(&d.dt_bias),
                            norm: g.vec(&d.norm),
                            out: GMat::new(g, &d.out),
                        })
                    }
                    Mixer::Attn(a) => GMix::Attn(GAttn { proj: GMat::new(g, &a.proj), out: GMat::new(g, &a.out) }),
                },
                router: GMat::new(g, &l.router),
                sgu: GMat::new(g, &l.shared_gate_up),
                sd: GMat::new(g, &l.shared_down),
                sgate: g.vec(&l.shared_gate),
            })
            .collect();
        GW { layers, final_hc: ghc(&self.final_hc), lm_head: GMat::new(g, &self.lm_head) }
    }

    fn gstate_from_cpu(&self, g: &Gpu, s: &Session) -> GState {
        let c = &self.cfg;
        let qkv_w = 2 * c.lk * c.dk + c.lv * c.dv;
        let rows = c.kernel - 1;
        let mut gs = GState { conv: Vec::new(), st: Vec::new() };
        for st in &s.layers {
            match st {
                LState::Delta { conv, s: sv } => {
                    let mut buf = vec![0f32; rows * qkv_w];
                    let keep: Vec<&Vec<f32>> = conv.iter().rev().take(rows).collect();
                    for (i, r) in keep.iter().rev().enumerate() {
                        let at = rows - keep.len() + i;
                        buf[at * qkv_w..(at + 1) * qkv_w].copy_from_slice(&r[..qkv_w]);
                    }
                    gs.conv.push(Some(g.upload_f32(&buf, &[rows as i32, qkv_w as i32])));
                    gs.st.push(Some(g.upload_f32(sv, &[c.lv as i32, c.dk as i32, c.dv as i32])));
                }
                LState::Attn(_) => {
                    gs.conv.push(None);
                    gs.st.push(None);
                }
            }
        }
        gs
    }

    fn gstate_to_cpu(&self, g: &Gpu, s: &mut Session) -> io::Result<()> {
        let c = &self.cfg;
        let qkv_w = 2 * c.lk * c.dk + c.lv * c.dv;
        let Some(gs) = s.gstate.take() else { return Ok(()) };
        for (l, st) in s.layers.iter_mut().enumerate() {
            if let LState::Delta { conv, s: sv } = st {
                let cv = g.read(gs.conv[l].as_ref().unwrap())?;
                *conv = cv.chunks(qkv_w).map(|r| r.to_vec()).collect();
                *sv = g.read(gs.st[l].as_ref().unwrap())?;
            }
        }
        Ok(())
    }

    /// RMSNorm of each of the `n` streams of `x` (weights already `1 + w`, length h or n*h).
    fn rms_gpu(&self, g: &Gpu, x: &A, w: &A, n: usize, wl: usize, eps: f32) -> io::Result<A> {
        let h = self.cfg.hidden;
        let src = format!(
            r#"
uint gi = threadgroup_position_in_grid.x;
uint t = thread_position_in_threadgroup.x;
threadgroup float red[8];
float s = 0.0f;
for (uint i = t; i < {h}u; i += 256u) {{ float v = x[gi * {h}u + i]; s += v * v; }}
s = simd_sum(s);
if ((t & 31u) == 0u) red[t >> 5] = s;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot = 0.0f;
for (uint j = 0; j < 8u; j++) tot += red[j];
float r = metal::rsqrt(tot / {h}.0f + {eps:e}f);
for (uint i = t; i < {h}u; i += 256u) {{ uint o = gi * {h}u + i; y[o] = x[o] * r * w[o % {wl}u]; }}
"#
        );
        let k = g.kernel(&format!("rms_{n}_{h}_{wl}_{}", eps.to_bits()), &["x", "w"], &["y"], &src)?;
        Ok(g.launch(k, &[x, w], &[n * h], n * 256, 256)?.remove(0))
    }

    /// Hyper-connection read: returns the block input `[h]` and the raw inject logits `[n]`.
    fn hc_gpu(&self, g: &Gpu, p: &GHc, x: &A) -> io::Result<(A, Option<A>)> {
        let c = &self.cfg;
        let (h, n) = (c.hidden, c.hc);
        if c.plain {
            return Ok((self.rms_gpu(g, x, &p.norm1p, 1, p.nlen, c.eps)?, None));
        }
        let xn = self.rms_gpu(g, x, &p.norm1p, n, p.nlen, c.eps)?;
        let (down, up) = (p.down.as_ref().unwrap(), p.up.as_ref().unwrap());
        let d = down.mv(g, &xn)?;
        let u = g.gemv_p(&up.a, up.rows, up.cols, &d, "silu_n", 1.0 / n as f32)?;
        let src = format!(
            r#"
uint i = thread_position_in_grid.x;
if (i >= {h}u) return;
float m = 0.0f;
for (uint gi = 0; gi < {n}u; gi++) {{ float uv = u[gi * {h}u + i]; m += xn[gi * {h}u + i] / (1.0f + metal::exp(-uv)); }}
y[i] = m / {n}.0f;
"#
        );
        let k = g.kernel(&format!("hcmix_{n}_{h}"), &["u", "xn"], &["y"], &src)?;
        let mixed = g.launch(k, &[&u, &xn], &[h], h, 256)?.remove(0);
        let inj = match &p.inject {
            Some(m) => Some(m.mv(g, &xn)?),
            None => None,
        };
        Ok((mixed, inj))
    }

    /// `x + w_g * (gate(gd) * a + b)` per stream, with `w_g = 2 sigmoid(v_g / n)` (or 1 without `v`),
    /// `gate = sigmoid` when `gd` is given (shared-expert gate logit), else 1; `b` optional.
    fn inject_gpu(&self, g: &Gpu, x: &A, a: &A, b: Option<&A>, gd: Option<&A>, v: Option<&A>) -> io::Result<A> {
        let c = &self.cfg;
        let h = c.hidden;
        let n = if v.is_some() { c.hc } else { 1 };
        let mut names = vec!["x", "a"];
        let mut ins = vec![x, a];
        if let Some(b) = b {
            names.push("b");
            ins.push(b);
        }
        if let Some(gd) = gd {
            names.push("gd");
            ins.push(gd);
        }
        if let Some(v) = v {
            names.push("v");
            ins.push(v);
        }
        let wg = if v.is_some() { format!("2.0f / (1.0f + metal::exp(-v[gi] / {n}.0f))") } else { "1.0f".into() };
        let ga = if gd.is_some() { "a[i] / (1.0f + metal::exp(-gd[0]))" } else { "a[i]" };
        let gb = if b.is_some() { " + b[i]" } else { "" };
        let src = format!(
            r#"
uint id = thread_position_in_grid.x;
if (id >= {nh}u) return;
uint gi = id / {h}u;
uint i = id % {h}u;
y[id] = x[id] + ({wg}) * ({ga}{gb});
"#,
            nh = n * h
        );
        let k = g.kernel(&format!("inject_{n}_{h}_{}{}{}", b.is_some() as u8, gd.is_some() as u8, v.is_some() as u8), &names, &["y"], &src)?;
        Ok(g.launch(k, &ins, &[n * h], n * h, 256)?.remove(0))
    }

    /// One Gated DeltaNet step fused in a kernel (threadgroup per value head, thread per channel).
    fn delta_gpu(&self, g: &Gpu, d: &GDelta, gs: &mut GState, l: usize, x: &A) -> io::Result<A> {
        let c = &self.cfg;
        let (lk, lv, dk, dv, kern) = (c.lk, c.lv, c.dk, c.dv, c.kernel);
        if dk != 128 || dv != 128 || kern < 2 {
            return Err(fail("GPU decode needs DeltaNet head dims of 128"));
        }
        let qkv = 2 * lk * dk + lv * dv;
        let zw = lv * dv;
        let group = lv / lk;
        let qs = 1.0 / (dk as f32).sqrt();
        let proj = d.proj.mv(g, x)?;
        let gate = if c.sigmoid_gate { "1.0f / (1.0f + metal::exp(-z))" } else { "z / (1.0f + metal::exp(-z))" };
        let src = format!(
            r#"
#define QKV {qkv}u
#define KM1 {km1}u
uint hv = threadgroup_position_in_grid.x;
uint t = thread_position_in_threadgroup.x;
uint kh = hv / {group}u;
uint sg = t >> 5, ln = t & 31u;
threadgroup float qsh[128], ksh[128], rq[4], rk[4], ro[4];
uint chq = kh * 128u + t, chk = {lkdk}u + kh * 128u + t, chv = {lkdk2}u + hv * 128u + t;
float aq = 0.0f, ak = 0.0f, av = 0.0f;
for (uint j = 0; j < KM1; j++) {{
    aq += cw[j * QKV + chq] * conv[j * QKV + chq];
    ak += cw[j * QKV + chk] * conv[j * QKV + chk];
    av += cw[j * QKV + chv] * conv[j * QKV + chv];
}}
aq += cw[KM1 * QKV + chq] * proj[chq];
ak += cw[KM1 * QKV + chk] * proj[chk];
av += cw[KM1 * QKV + chv] * proj[chv];
// New conv state: rows shift up by one, the new row last. q/k channels are written by the first head of a group.
for (uint r = 0; r < KM1; r++) {{
    float nv = (r + 1u < KM1) ? conv[(r + 1u) * QKV + chv] : proj[chv];
    conv2[r * QKV + chv] = nv;
    if (hv % {group}u == 0u) {{
        conv2[r * QKV + chq] = (r + 1u < KM1) ? conv[(r + 1u) * QKV + chq] : proj[chq];
        conv2[r * QKV + chk] = (r + 1u < KM1) ? conv[(r + 1u) * QKV + chk] : proj[chk];
    }}
}}
float qv = aq / (1.0f + metal::exp(-aq));
float kv = ak / (1.0f + metal::exp(-ak));
float vv = av / (1.0f + metal::exp(-av));
float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
if (ln == 0u) {{ rq[sg] = sq; rk[sg] = sk; }}
threadgroup_barrier(mem_flags::mem_threadgroup);
float nq = rq[0] + rq[1] + rq[2] + rq[3];
float nk = rk[0] + rk[1] + rk[2] + rk[3];
qsh[t] = qv * metal::rsqrt(nq + 1e-6f) * {qs:e}f;
ksh[t] = kv * metal::rsqrt(nk + 1e-6f);
threadgroup_barrier(mem_flags::mem_threadgroup);
float ain = proj[QKV + {zw}u + {lv}u + hv] + dtb[hv];
float sp = metal::max(ain, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(ain)));
float decay = metal::exp(nega[hv] * sp);
float beta = 1.0f / (1.0f + metal::exp(-proj[QKV + {zw}u + hv]));
const device float* S = st + hv * 16384u;
device float* S2 = st2 + hv * 16384u;
float mem = 0.0f;
for (uint kk = 0; kk < 128u; kk++) mem += S[kk * 128u + t] * ksh[kk];
float dl = (vv - decay * mem) * beta;
float o = 0.0f;
for (uint kk = 0; kk < 128u; kk++) {{
    float sn = S[kk * 128u + t] * decay + ksh[kk] * dl;
    S2[kk * 128u + t] = sn;
    o += sn * qsh[kk];
}}
float so = simd_sum(o * o);
if (ln == 0u) ro[sg] = so;
threadgroup_barrier(mem_flags::mem_threadgroup);
float r = metal::rsqrt((ro[0] + ro[1] + ro[2] + ro[3]) / 128.0f + {eps:e}f);
float z = proj[QKV + hv * 128u + t];
core[hv * 128u + t] = o * r * nrm[t] * ({gate});
"#,
            km1 = kern - 1,
            lkdk = lk * dk,
            lkdk2 = 2 * lk * dk,
            eps = c.eps
        );
        let k = g.kernel(&format!("delta_{lk}_{lv}_{kern}_{}", c.sigmoid_gate as u8), &["proj", "conv", "cw", "st", "nega", "dtb", "nrm"], &["core", "st2", "conv2"], &src)?;
        let conv = gs.conv[l].take().unwrap();
        let st = gs.st[l].take().unwrap();
        let mut o = g.launch(k, &[&proj, &conv, &d.conv_t, &st, &d.neg_a, &d.dt_bias, &d.norm], &[zw, lv * dk * dv, (kern - 1) * qkv], lv * 128, 128)?;
        gs.conv[l] = Some(o.pop().unwrap());
        gs.st[l] = Some(o.pop().unwrap());
        let core = o.pop().unwrap();
        d.out.mv(g, &core)
    }

    /// dot(a, b) over `n` elements as a 1-element array.
    fn dot_gpu(&self, g: &Gpu, a: &A, b: &A, n: usize) -> io::Result<A> {
        let src = format!("uint l = thread_position_in_grid.x;\nfloat s = 0.0f;\nfor (uint i = l; i < {n}u; i += 32u) s += a[i] * b[i];\ns = simd_sum(s);\nif (l == 0u) y[0] = s;\n");
        let k = g.kernel(&format!("dot_{n}"), &["a", "b"], &["y"], &src)?;
        Ok(g.launch(k, &[a, b], &[1], 32, 32)?.remove(0))
    }

    /// Attention for one token from its projection row (CPU: KV cache and sparse selection).
    fn attn_one(&self, a: &Attn, st: &mut AttnState, proj: &[f32], p: usize) -> io::Result<Vec<f32>> {
        let c = &self.cfg;
        let (nh, kvh, hd) = (c.heads, c.kv_heads, c.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        let rep = nh / kvh;
        let mut core = vec![0f32; nh * hd];
        let [q, gate, k, v, iq, ik] = self.attn_rows(a, proj, p);
        st.kv.append(&k, &v)?;
        self.push_index_key(a, st, &ik, p);
        let tokens = self.select_cpu(&st.ck, &iq, p);
        let (ks, vs) = st.kv.gather(&tokens)?;
        let w = kvh * hd;
        par_rows(&mut core, hd, |hh, oh| {
            let kv = hh / rep;
            let qh = &q[hh * hd..(hh + 1) * hd];
            let mut sw: Vec<f32> = (0..tokens.len()).map(|i| dot(qh, &ks[i * w + kv * hd..i * w + (kv + 1) * hd]) * scale).collect();
            softmax(&mut sw);
            for (i, pw) in sw.iter().enumerate() {
                let vr = &vs[i * w + kv * hd..i * w + (kv + 1) * hd];
                for d in 0..hd {
                    oh[d] += pw * vr[d];
                }
            }
            for d in 0..hd {
                oh[d] *= sigmoid(gate[hh * hd + d]);
            }
        });
        Ok(core)
    }

    /// Prefill MoE on the GPU: experts in batches of 16 (fetched while the previous batch runs),
    /// one read-back per layer. Returns the routed-expert contribution `[t, h]`.
    fn moe_prefill_gpu(&self, g: &Gpu, l: usize, needed: &[usize], lists: &[Vec<(usize, f32)>], x: &[f32], t: usize) -> io::Result<Vec<f32>> {
        use std::time::Instant;
        let (h, i2) = (self.cfg.hidden, self.cfg.inter);
        let mut pending: Vec<(A, Vec<usize>, Vec<A>, Vec<Arc<Vec<u8>>>)> = Vec::new();
        for batch in needed.chunks(16) {
            let tp = Instant::now();
            let data = self.store.get(l, batch);
            prof(4, tp);
            let tp = Instant::now();
            let (mut xg, mut wt, mut st, mut sc, mut rows) = (Vec::new(), Vec::new(), vec![0i32], Vec::new(), Vec::new());
            for (&e, d) in batch.iter().zip(&data) {
                match (self.store.view(self.store.key(l, e), d).gate_up, self.store.view(self.store.key(l, e), d).down) {
                    (W::Fp8 { scale: a, .. }, W::Fp8 { scale: b, .. }) => {
                        sc.extend_from_slice(a);
                        sc.extend_from_slice(b);
                    }
                    _ => return Err(fail("GPU prefill expects FP8 experts")),
                }
                for &(ti, w) in &lists[e] {
                    xg.extend_from_slice(&x[ti * h..(ti + 1) * h]);
                    wt.push(w);
                    rows.push(ti);
                }
                st.push(rows.len() as i32);
            }
            let ws: Vec<A> = data.iter().map(|d| g.wrap_u8(&d[..])).collect();
            let wr: Vec<&A> = ws.iter().collect();
            let y = g.moe_prefill(&wr, &sc, &st, &xg, &wt, h, i2)?;
            g.submit(&y)?;
            drop(wr);
            pending.push((y, rows, ws, data));
            prof(5, tp);
        }
        let tp = Instant::now();
        let mut add = vec![0f32; t * h];
        for (y, rows, _ws, _data) in &pending {
            let v = g.data(y, rows.len() * h)?;
            for (ri, &ti) in rows.iter().enumerate() {
                for (o, a) in add[ti * h..(ti + 1) * h].iter_mut().zip(&v[ri * h..(ri + 1) * h]) {
                    *o += a;
                }
            }
        }
        drop(pending);
        g.clear_cache();
        prof(5, tp);
        Ok(add)
    }

    fn decode_gpu(&self, g: &Gpu, s: &mut Session, id: u32) -> io::Result<Vec<f32>> {
        use std::time::Instant;
        let c = &self.cfg;
        let (h, ne, k, i2) = (c.hidden, c.experts, c.top_k, c.inter);
        let mut gwl = self.gw.lock().unwrap();
        if gwl.is_none() {
            let t0 = Instant::now();
            *gwl = Some(self.gw_build(g));
            eprintln!("GPU decode: resident weights shared with Metal in {:.2}s", t0.elapsed().as_secs_f64());
        }
        let gw = gwl.as_ref().unwrap();
        if s.gstate.is_none() {
            s.gstate = Some(self.gstate_from_cpu(g, s));
        }
        let p0 = s.tokens.len();
        s.tokens.push(id);
        let tp = Instant::now();
        let e = self.embed_rows(&[id])?;
        let xv: Vec<f32> = (0..c.hc).flat_map(|_| e.iter().copied()).collect();
        let mut x = g.vec(&xv);
        prof(9, tp);
        // Expert buffers wrapped by the pending (unevaluated) graph; released after the next sync.
        let mut held: Vec<Arc<Vec<u8>>> = Vec::new();
        // GDEC_PROF=1: synchronise after every stage and report where the GPU time goes.
        static GP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let gp = *GP.get_or_init(|| std::env::var_os("GDEC_PROF").is_some());
        let mut gt = [0f64; 6];
        let mut mark = |i: usize, a: &A, t: &mut Instant| {
            if gp {
                let _ = g.eval(&[a]);
                gt[i] += t.elapsed().as_secs_f64();
                *t = Instant::now();
            }
        };
        for (l, layer) in self.layers.iter().enumerate() {
            let gl = &gw.layers[l];
            if let Some(ple) = &layer.ple {
                let tp = Instant::now();
                let mut xc = g.read(&x)?;
                held.clear();
                self.ple(ple, s, &mut xc, p0, 1)?;
                x = g.vec(&xc);
                prof(7, tp);
            }
            let tp = Instant::now();
            let mut tq = Instant::now();
            mark(5, &x, &mut tq);
            let (mixed, inj) = self.hc_gpu(g, &gl.attn_hc, &x)?;
            mark(0, &mixed, &mut tq);
            let out = match (&layer.mixer, &gl.mixer) {
                (Mixer::Delta(_), GMix::Delta(d)) => self.delta_gpu(g, d, s.gstate.as_mut().unwrap(), l, &mixed)?,
                (Mixer::Attn(a), GMix::Attn(ga)) => {
                    let pr = ga.proj.mv(g, &mixed)?;
                    let pv = g.data(&pr, ga.proj.rows)?;
                    held.clear();
                    let LState::Attn(st) = &mut s.layers[l] else { unreachable!() };
                    let core = self.attn_one(a, st, &pv, p0)?;
                    ga.out.mv(g, &g.vec(&core))?
                }
                _ => unreachable!(),
            };
            mark(if matches!(layer.mixer, Mixer::Delta(_)) { 1 } else { 2 }, &out, &mut tq);
            x = self.inject_gpu(g, &x, &out, None, None, inj.as_ref())?;
            let (mixed, inj) = self.hc_gpu(g, &gl.mlp_hc, &x)?;
            mark(0, &mixed, &mut tq);
            let logits = gl.router.mv(g, &mixed)?;
            let nl = if self.lookahead > 0 && l + 1 < c.layers { Some(gw.layers[l + 1].router.mv(g, &mixed)?) } else { None };
            prof(0, tp);
            // The one sync of the layer: evaluates the layer (and the previous layer's experts).
            let tp = Instant::now();
            match &nl {
                Some(n) => g.eval(&[&logits, n])?,
                None => g.eval(&[&logits])?,
            }
            held.clear();
            prof(5, tp);
            let tp = Instant::now();
            let mut pl = g.data(&logits, ne)?;
            softmax(&mut pl);
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.select_nth_unstable_by(k - 1, |&a, &b| pl[b].total_cmp(&pl[a]));
            let mut top: Vec<(usize, f32)> = idx[..k].iter().map(|&e| (e, pl[e])).collect();
            if c.norm_topk {
                let sum: f32 = top.iter().map(|x| x.1).sum();
                for v in &mut top {
                    v.1 /= sum;
                }
            }
            top.sort_by_key(|x| x.0);
            let needed: Vec<usize> = top.iter().map(|x| x.0).collect();
            if let Some(pred) = self.pending_pred.lock().unwrap()[l].take() {
                let mut st = self.predict.lock().unwrap();
                st.predicted += pred.len() as u64;
                st.actual += needed.len() as u64;
                st.correct += needed.iter().filter(|e| pred.binary_search(e).is_ok()).count() as u64;
            }
            if let Some(n) = &nl {
                let r = g.data(n, ne)?;
                let mut ix: Vec<usize> = (0..ne).collect();
                let kk = self.lookahead.min(ne);
                ix.select_nth_unstable_by(kk - 1, |&a, &b| r[b].total_cmp(&r[a]));
                let mut pred = ix[..kk].to_vec();
                pred.sort_unstable();
                self.store.prefetch(l + 1, &pred);
                self.pending_pred.lock().unwrap()[l + 1] = Some(pred);
            }
            prof(3, tp);
            let tp = Instant::now();
            let si = c.shared_inter as i32;
            let su = gl.sgu.mv(g, &mixed)?;
            let _ = si;
            let sd = g.gemv_p(&gl.sd.a, gl.sd.rows, gl.sd.cols, &su, "swiglu", 0.0)?;
            let gd = self.dot_gpu(g, &gl.sgate, &mixed, h)?;
            let shared = &sd;
            let mut tq = Instant::now();
            mark(3, &shared, &mut tq);
            prof(6, tp);
            let tp = Instant::now();
            let data = self.store.get(l, &needed);
            prof(4, tp);
            let tp = Instant::now();
            tq = Instant::now();
            let views: Vec<_> = needed.iter().zip(&data).map(|(&e, d)| self.store.view(self.store.key(l, e), d)).collect();
            let scales: Vec<Vec<f32>> = views
                .iter()
                .map(|v| match (v.gate_up, v.down) {
                    (W::Fp8 { scale: a, .. }, W::Fp8 { scale: b, .. }) => [a, b].concat(),
                    _ => Vec::new(),
                })
                .collect();
            let bytes: Vec<&[u8]> = data.iter().map(|d| &d[..]).collect();
            let sref: Vec<&[f32]> = scales.iter().map(|v| &v[..]).collect();
            let wts: Vec<f32> = top.iter().map(|x| x.1).collect();
            let mut wm = self.wrapped.lock().unwrap();
            for d in &data {
                wm.entry(d.as_ptr() as usize).or_insert_with(|| (d.clone(), g.wrap_u8(&d[..])));
            }
            let wr: Vec<&A> = data.iter().map(|d| &wm[&(d.as_ptr() as usize)].1).collect();
            let _ = &bytes;
            let y = if self.store.format == crate::store::Format::Fp8 { g.moe_arr_w(false, &wr, &sref, &wts, &mixed, h, i2)? } else { g.moe_arr_w(true, &wr, &[], &wts, &mixed, h, i2)? };
            drop(wr);
            drop(wm);
            mark(4, &y, &mut tq);
            held = data;
            x = self.inject_gpu(g, &x, shared, Some(&y), Some(&gd), inj.as_ref())?;
            if ASYNC.load(std::sync::atomic::Ordering::Relaxed) {
                g.submit(&x)?;
            }
            prof(5, tp);
        }
        let tp = Instant::now();
        let (last, _) = self.hc_gpu(g, &gw.final_hc, &x)?;
        let logits = gw.lm_head.mv(g, &last)?;
        let out = g.data(&logits, c.vocab)?;
        // Forget wrappers of buffers the store has evicted (only our Arc is left).
        self.wrapped.lock().unwrap().retain(|_, v| Arc::strong_count(&v.0) > 1);
        if gp {
            eprintln!("gdec ms: hc {:.1} delta {:.1} attn {:.1} shared {:.1} experts {:.1} ple/other {:.1} lm_head+final {:.1}", gt[0] * 1e3, gt[1] * 1e3, gt[2] * 1e3, gt[3] * 1e3, gt[4] * 1e3, gt[5] * 1e3, tp.elapsed().as_secs_f64() * 1e3);
        }
        drop(held);
        g.clear_cache();
        prof(8, tp);
        Ok(out)
    }
}
