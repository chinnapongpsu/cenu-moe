//! cenu-moe: chat with or serve a Qwen4 / Qwen3.6 MoE checkpoint on a laptop.
//!
//! It decides the memory mode at start-up:
//! * **full**: every routed expert fits in the RAM budget -> all experts are read into RAM once
//!   (warm-up) and nothing is evicted afterwards.
//! * **stream**: they do not fit -> the dense part stays resident, experts are streamed from the SSD
//!   into an expert cache with the CENU (cycle) eviction policy. The cache budget follows free
//!   memory (shrinks when other applications need RAM, grows back when they release it).
//!
//!   cenu-moe chat  --model ~/models/Qwen4-35B-A3B-FP8
//!   cenu-moe serve --model ~/models/Qwen4-35B-A3B-FP8 --port 8000
//!
//! `serve` exposes an OpenAI-compatible subset: POST /v1/chat/completions (stream or not),
//! GET /v1/models, GET /health. One request runs at a time; a conversation that continues the
//! previous one reuses its KV state, so only the new turn is prefilled.
#![allow(dead_code)]

mod gpu;
mod kv;
mod math;
mod model;
mod ngram;
mod pressure;
mod st;
mod store;
mod tokenizer;

use json::{object, JsonValue};
use model::{LoadOptions, Model, Session};
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use store::Policy;
use tokenizer::Tokenizer;

const GB: f64 = (1u64 << 30) as f64;

struct Args {
    cmd: String,
    model: PathBuf,
    host: String,
    port: u16,
    opt: LoadOptions,
    /// Explicit expert-cache budget; None = automatic from free memory.
    cache: Option<usize>,
    reserve: u64,
    mode: String,
    warm: bool,
    gpu_experts: bool,
    gpu_decode: bool,
    elastic: bool,
    context: usize,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    think: bool,
    system: Option<String>,
    name: String,
}

fn usage() -> ! {
    eprintln!(
        "usage: cenu-moe chat|serve --model DIR [options]\n\
         \n\
         memory:\n\
         \x20 --mode auto|full|stream   auto (default): full if all experts fit in RAM, else stream\n\
         \x20 --cache-gb G              fixed expert-cache budget (default: free RAM - reserve)\n\
         \x20 --reserve-gb G            RAM left for other applications (default 3)\n\
         \x20 --policy cycle|lru|lfu    eviction policy in stream mode (default cycle = CENU)\n\
         \x20 --lookahead K             router-lookahead prefetch width (default 4; 0 = off)\n\
         \x20 --no-elastic              keep the cache budget fixed instead of following free memory\n\
         \x20 --no-warm                 full mode: load experts lazily instead of all at start-up\n\
         \x20 --gpu-mem-gb G            MLX memory limit (default 2), --cpu to disable the GPU\n\
         \x20 --gpu-experts             compute routed experts with the Metal kernel (default: CPU, faster at batch 1 today)\n\
         \x20 --gpu-decode              run the whole decode step on the GPU (default; MLX + fused Metal kernels)\n\
         \x20 --kv fp8|bf16             KV cache in RAM: fp8 (default, 1 KB/token/layer) or bf16 (exact, 2x)\n\
         \x20 --cpu-decode              decode and prefill experts on the CPU instead (slower; for comparison)\n\
         generation:\n\
         \x20 --max-tokens N (default 1024)  --context N (default 131072)\n\
         \x20 --temperature T (default 0.7; 0 = greedy)  --top-p P (0.8)  --top-k K (20)\n\
         \x20 --think                   let the model think (<think> block) before answering\n\
         \x20 --system TEXT             system prompt (chat mode)\n\
         server:\n\
         \x20 --host H (default 127.0.0.1)  --port N (default 8000)  --name NAME (model id)"
    );
    std::process::exit(2)
}

fn gb(v: String) -> f64 {
    v.parse::<f64>().unwrap_or_else(|_| usage())
}

fn parse() -> Args {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_else(|| usage());
    if cmd != "chat" && cmd != "serve" {
        usage();
    }
    let mut a = Args {
        cmd,
        model: PathBuf::new(),
        host: "127.0.0.1".into(),
        port: 8000,
        opt: LoadOptions { cache_bytes: 256 << 20, policy: Policy::Cycle, io_depth: 4, lookahead: 4, mlock: false, gpu: true, gpu_mem: 2 << 30, kv: kv::KvMode::RamFp8, chunk: 4096, sub_chunk: 2048 },
        cache: None,
        reserve: 3 << 30,
        mode: "auto".into(),
        warm: true,
        gpu_experts: false,
        gpu_decode: true,
        elastic: true,
        context: 131072,
        max_tokens: 1024,
        temperature: 0.7,
        top_p: 0.8,
        top_k: 20,
        think: false,
        system: None,
        name: String::new(),
    };
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| usage());
        match k.as_str() {
            "--model" => a.model = v().into(),
            "--host" => a.host = v(),
            "--port" => a.port = v().parse().unwrap_or_else(|_| usage()),
            "--name" => a.name = v(),
            "--mode" => {
                a.mode = v();
                if !matches!(a.mode.as_str(), "auto" | "full" | "stream") {
                    usage()
                }
            }
            "--cache-gb" => a.cache = Some((gb(v()) * GB) as usize),
            "--reserve-gb" => a.reserve = (gb(v()) * GB) as u64,
            "--policy" => {
                a.opt.policy = match v().as_str() {
                    "cycle" | "cenu" => Policy::Cycle,
                    "lru" => Policy::Lru,
                    "lfu" => Policy::Lfu,
                    _ => usage(),
                }
            }
            "--lookahead" => a.opt.lookahead = v().parse().unwrap_or_else(|_| usage()),
            "--io-depth" => a.opt.io_depth = v().parse().unwrap_or_else(|_| usage()),
            "--no-elastic" => a.elastic = false,
            "--no-warm" => a.warm = false,
            "--gpu-mem-gb" => a.opt.gpu_mem = (gb(v()) * GB) as usize,
            "--cpu" => a.opt.gpu = false,
            "--gpu-experts" => a.gpu_experts = true,
            "--cpu-experts" => a.gpu_experts = false,
            "--gpu-decode" => a.gpu_decode = true,
            "--kv" => {
                a.opt.kv = match v().as_str() {
                    "fp8" => kv::KvMode::RamFp8,
                    "bf16" => kv::KvMode::Ram,
                    _ => usage(),
                }
            }
            "--cpu-decode" => a.gpu_decode = false,
            "--max-tokens" => a.max_tokens = v().parse().unwrap_or_else(|_| usage()),
            "--context" => a.context = v().parse().unwrap_or_else(|_| usage()),
            "--temperature" => a.temperature = v().parse().unwrap_or_else(|_| usage()),
            "--top-p" => a.top_p = v().parse().unwrap_or_else(|_| usage()),
            "--top-k" => a.top_k = v().parse().unwrap_or_else(|_| usage()),
            "--think" => a.think = true,
            "--system" => a.system = Some(v()),
            "--mlock" => {
                eprintln!("--mlock is disabled: wired memory starved the system and caused a kernel watchdog panic");
                std::process::exit(2)
            }
            _ => usage(),
        }
    }
    if a.model.as_os_str().is_empty() {
        eprintln!("--model DIR is required (a Hugging Face checkpoint directory)");
        usage();
    }
    if a.name.is_empty() {
        a.name = a.model.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    }
    a
}

/// Loaded model plus the one live conversation state.
struct Engine {
    m: Model,
    tok: Tokenizer,
    stops: [u32; 2],
    session: Option<Session>,
    think: bool,
    context: usize,
    rng: u64,
}

struct Params {
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
}

struct Usage {
    prompt: usize,
    reused: usize,
    completion: usize,
    prefill_s: f64,
    decode_s: f64,
    finish: &'static str,
    hit_rate: f64,
    gb_per_token: f64,
    /// Decode seconds waiting for experts, computing experts, and everything else.
    wait_s: f64,
    expert_s: f64,
}

impl Engine {
    /// ChatML prompt for `msgs` (role, content), ending with an open assistant turn. Past assistant
    /// turns carry the same empty think block the model saw while generating them, so a continued
    /// conversation tokenizes to an extension of the previous state and can reuse it.
    fn prompt(&self, msgs: &[(String, String)]) -> String {
        let mut s = String::new();
        for (role, content) in msgs {
            s.push_str("<|im_start|>");
            s.push_str(role);
            s.push('\n');
            if role == "assistant" {
                s.push_str("<think>\n\n</think>\n\n");
            }
            s.push_str(content.trim());
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>assistant\n");
        if !self.think {
            s.push_str("<think>\n\n</think>\n\n");
        }
        s
    }

    /// Generates a reply, calling `emit` with each piece of UTF-8 text as it is produced.
    fn generate(&mut self, msgs: &[(String, String)], p: &Params, emit: &mut dyn FnMut(&str) -> io::Result<()>) -> io::Result<Usage> {
        let text = self.prompt(msgs);
        let mut ids = Vec::new();
        self.tok.encode_with_added(&text, &mut ids)?;
        let ids: Vec<u32> = ids.into_iter().map(|i| i as u32).collect();
        if ids.len() + p.max_tokens.min(1) > self.context {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("prompt is {} tokens; context is {}", ids.len(), self.context)));
        }
        // Reuse the previous state when the new prompt extends it (DeltaNet state cannot rewind).
        let reuse = matches!(&self.session, Some(s) if !s.tokens.is_empty() && s.tokens.len() < ids.len() && ids.starts_with(&s.tokens));
        if !reuse {
            self.session = Some(self.m.new_session()?);
        }
        let s = self.session.as_mut().unwrap();
        let reused = s.tokens.len();
        self.m.store.reset_stats();
        let t0 = Instant::now();
        let (mut logits, _) = self.m.forward(s, &ids[reused..], None)?;
        let prefill_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let mut n = 0;
        let mut pending = Vec::new();
        let mut finish = "length";
        let max = p.max_tokens.min(self.context.saturating_sub(ids.len()));
        let mut decode_stats = None;
        while n < max {
            let next = sample(&logits, p, &mut self.rng) as u32;
            if self.stops.contains(&next) {
                finish = "stop";
                break;
            }
            n += 1;
            pending.extend_from_slice(self.tok.bytes(next as usize));
            let valid = match std::str::from_utf8(&pending) {
                Ok(_) => pending.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid > 0 {
                let piece = String::from_utf8_lossy(&pending[..valid]).into_owned();
                pending.drain(..valid);
                if let Err(e) = emit(&piece) {
                    // Client went away: keep the state consistent by not forwarding further.
                    self.session = None;
                    return Err(e);
                }
            }
            if n == 1 {
                // Prefill statistics end here; decode statistics start after the first token.
                decode_stats = Some(self.m.store.stats());
                for p in &model::PROF {
                    p.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
            logits = self.m.forward(s, &[next], None)?.0;
        }
        if !pending.is_empty() {
            emit(&String::from_utf8_lossy(&pending))?;
        }
        let decode_s = t1.elapsed().as_secs_f64();
        let st = self.m.store.stats();
        let base = decode_stats.unwrap_or_default();
        let lookups = st.lookups.saturating_sub(base.lookups).max(1);
        let hits = (st.hits + st.prefetch_hits + st.inflight_hits).saturating_sub(base.hits + base.prefetch_hits + base.inflight_hits);
        let toks = n.saturating_sub(1).max(1);
        Ok(Usage {
            prompt: ids.len(),
            reused,
            completion: n,
            prefill_s,
            decode_s,
            finish,
            hit_rate: hits as f64 / lookups as f64,
            gb_per_token: st.bytes_read.saturating_sub(base.bytes_read) as f64 / 1e9 / toks as f64,
            wait_s: model::PROF[4].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
            expert_s: model::PROF[5].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
        })
    }
}

/// Temperature / top-k / top-p sampling; temperature 0 is greedy.
fn sample(logits: &[f32], p: &Params, rng: &mut u64) -> usize {
    let argmax = || logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    if p.temperature <= 0.0 {
        return argmax();
    }
    let k = if p.top_k == 0 { 64 } else { p.top_k.min(logits.len()) };
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let mx = logits[idx[0]];
    let mut w: Vec<f32> = idx.iter().map(|&i| ((logits[i] - mx) / p.temperature).exp()).collect();
    let sum: f32 = w.iter().sum();
    let mut acc = 0.0;
    let mut cut = w.len();
    for (j, x) in w.iter_mut().enumerate() {
        *x /= sum;
        acc += *x;
        if acc >= p.top_p {
            cut = j + 1;
            break;
        }
    }
    let total: f32 = w[..cut].iter().sum();
    // xorshift64*
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let r = ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u64 << 24) as f32) * total;
    let mut acc = 0.0;
    for j in 0..cut {
        acc += w[j];
        if r < acc {
            return idx[j];
        }
    }
    idx[cut - 1]
}

fn main() -> io::Result<()> {
    let a = parse();
    let free = pressure::sample(Instant::now()).avail;
    let need = (4.6e9 as u64) + a.reserve;
    if free < need {
        eprintln!(
            "memory guard: only {:.1} GB available, need {:.1} GB (dense weights + reserve); close applications or lower --reserve-gb",
            free as f64 / 1e9,
            need as f64 / 1e9
        );
        std::process::exit(3);
    }
    model::GPU_MOE.store(a.gpu_experts && a.opt.gpu, std::sync::atomic::Ordering::Relaxed);
    model::GPU_DECODE.store(a.gpu_decode && a.opt.gpu, std::sync::atomic::Ordering::Relaxed);
    model::GPU_PREFILL.store(a.gpu_decode && a.opt.gpu, std::sync::atomic::Ordering::Relaxed);
    eprintln!("loading {} ...", a.model.display());
    let t0 = Instant::now();
    let m = Model::load(&a.model, &a.opt)?;
    let total = m.cfg.layers * m.cfg.experts * m.store.expert_bytes;
    let w = m.cfg.layers * m.cfg.top_k * m.store.expert_bytes;
    // Free memory after the dense part is resident, minus the reserve and the MLX working memory.
    let avail = pressure::sample(Instant::now()).avail;
    let gpu = if a.opt.gpu { a.opt.gpu_mem as u64 } else { 0 };
    let budget = avail.saturating_sub(a.reserve + gpu + (512 << 20)) as usize;
    let full = match a.mode.as_str() {
        "full" => true,
        "stream" => false,
        _ => a.cache.unwrap_or(budget) >= total,
    };
    let cap = if full { total } else { a.cache.unwrap_or(budget).min(total) };
    m.store.set_capacity(cap);
    eprintln!(
        "dense part loaded in {:.1}s | experts {:.1} GB total ({} x {} x {:.2} MB), per-token working set W = {:.2} GB",
        t0.elapsed().as_secs_f64(),
        total as f64 / 1e9,
        m.cfg.layers,
        m.cfg.experts,
        m.store.expert_bytes as f64 / 1e6,
        w as f64 / 1e9
    );
    if full {
        eprintln!("mode FULL: all experts fit in RAM ({:.1} GB budget)", cap as f64 / 1e9);
    } else {
        eprintln!(
            "mode STREAM: expert cache {:.2} GB = {:.1} W, policy {:?}, lookahead {}{}",
            cap as f64 / 1e9,
            cap as f64 / w as f64,
            a.opt.policy,
            a.opt.lookahead,
            if a.elastic && a.cache.is_none() { ", follows free memory" } else { "" }
        );
        if cap < w {
            eprintln!(
                "  note: cache < W. {} gets almost no hits below W (LRU cliff); expect mostly SSD-bound speed",
                if a.opt.policy == Policy::Cycle { "LRU would" } else { "this policy" }
            );
        }
    }
    if full && a.warm {
        let t = Instant::now();
        let all: Vec<usize> = (0..m.cfg.experts).collect();
        for l in 0..m.cfg.layers {
            for c in all.chunks(32) {
                m.store.get(l, c);
            }
            eprint!("\rwarm-up: layer {}/{} ({:.1} GB)", l + 1, m.cfg.layers, m.store.cached().1 as f64 / 1e9);
        }
        eprintln!(" in {:.0}s", t.elapsed().as_secs_f64());
    }
    // Elastic budget: give memory back when other applications need it, and stop before the system
    // runs out (the same guard the benchmark engine uses).
    let ctl = pressure::Controller {
        reserve: a.reserve,
        min: 256 << 20,
        max: cap as u64,
        step: 128 << 20,
        elastic: a.elastic && a.cache.is_none(),
        abort_ticks: 8,
        swap_rate: 8 << 20,
    };
    let (s1, s2) = (m.store.clone(), m.store.clone());
    let _monitor = pressure::Monitor::start(ctl, std::time::Duration::from_millis(250), move |x| s1.set_capacity(x as usize), move || (s2.capacity() as u64, s2.cached().1 as u64));

    // Qwen4 keeps a compatible tokenizer copy in tokenizer-compat/; Qwen3.6 has it at the top level.
    let compat = a.model.join("tokenizer-compat");
    let tok = Tokenizer::load(if compat.is_dir() { &compat } else { &a.model })?;
    let stops = [tok.special("<|im_end|>") as u32, tok.special("<|endoftext|>") as u32];
    let seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) | 1;
    let mut e = Engine { m, tok, stops, session: None, think: a.think, context: a.context, rng: seed };
    let p = Params { max_tokens: a.max_tokens, temperature: a.temperature, top_p: a.top_p, top_k: a.top_k };
    let r = if a.cmd == "chat" { chat(&mut e, &a, &p) } else { serve(&mut e, &a, &p) };
    e.m.store.stop();
    r
}

fn stats_line(e: &Engine, u: &Usage) -> String {
    format!(
        "[{} tok in {:.1}s = {:.2} tok/s | prompt {} tok ({} reused) {:.1}s | expert hit {:.0}%, {:.2} GB/tok read | cache {:.2}/{:.2} GB | per token: wait {:.0} ms, experts {:.0} ms, other {:.0} ms]",
        u.completion,
        u.decode_s,
        u.completion as f64 / u.decode_s.max(1e-9),
        u.prompt,
        u.reused,
        u.prefill_s,
        100.0 * u.hit_rate,
        u.gb_per_token,
        e.m.store.cached().1 as f64 / 1e9,
        e.m.store.capacity() as f64 / 1e9,
        1e3 * u.wait_s / u.completion.saturating_sub(1).max(1) as f64,
        1e3 * u.expert_s / u.completion.saturating_sub(1).max(1) as f64,
        1e3 * (u.decode_s - u.wait_s - u.expert_s) / u.completion.max(1) as f64
    )
}

fn chat(e: &mut Engine, a: &Args, p: &Params) -> io::Result<()> {
    eprintln!("chat ready. commands: /reset (new conversation), /exit. Ctrl-D also exits.");
    let mut msgs: Vec<(String, String)> = a.system.iter().map(|s| ("system".to_string(), s.clone())).collect();
    let stdin = io::stdin();
    let mut out = io::stdout();
    loop {
        write!(out, "\n> ")?;
        out.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                msgs.truncate(a.system.is_some() as usize);
                e.session = None;
                eprintln!("(new conversation)");
                continue;
            }
            _ => {}
        }
        msgs.push(("user".into(), line.to_string()));
        let mut reply = String::new();
        let r = e.generate(&msgs, p, &mut |piece| {
            reply.push_str(piece);
            out.write_all(piece.as_bytes())?;
            out.flush()
        });
        match r {
            Ok(u) => {
                println!();
                eprintln!("{}", stats_line(e, &u));
                msgs.push(("assistant".into(), reply));
            }
            Err(err) => {
                eprintln!("\nerror: {err}");
                msgs.pop();
            }
        }
    }
    Ok(())
}

fn respond(w: &mut impl Write, status: &str, body: JsonValue) -> io::Result<()> {
    let data = body.dump();
    write!(w, "HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{data}", data.len())
}

fn fail(w: &mut impl Write, status: &str, msg: &str) -> io::Result<()> {
    respond(w, status, object! {error: object!{message: msg, "type": if status.starts_with('4') { "invalid_request_error" } else { "api_error" }}})
}

fn serve(e: &mut Engine, a: &Args, p: &Params) -> io::Result<()> {
    let l = TcpListener::bind((a.host.as_str(), a.port))?;
    eprintln!("serving {} on http://{}:{}/v1 (OpenAI-compatible; one request at a time)", a.name, a.host, a.port);
    for c in l.incoming() {
        let Ok(mut c) = c else { continue };
        if let Err(err) = handle(&mut c, e, a, p) {
            eprintln!("request error: {err}");
        }
    }
    Ok(())
}

fn handle(sock: &mut TcpStream, e: &mut Engine, a: &Args, p: &Params) -> io::Result<()> {
    let mut buf = Vec::new();
    let mut block = [0u8; 8192];
    let end = loop {
        if let Some(i) = buf.windows(4).position(|v| v == b"\r\n\r\n") {
            break i + 4;
        }
        if buf.len() > 65536 {
            return fail(sock, "431 Request Header Fields Too Large", "oversized headers");
        }
        let n = sock.read(&mut block)?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&block[..n]);
    };
    let mut hdr = [httparse::EMPTY_HEADER; 64];
    let mut r = httparse::Request::new(&mut hdr);
    if !matches!(r.parse(&buf[..end]), Ok(httparse::Status::Complete(_))) {
        return fail(sock, "400 Bad Request", "invalid HTTP headers");
    }
    let path = r.path.unwrap_or("").split('?').next().unwrap_or("").to_string();
    let method = r.method.unwrap_or("").to_string();
    let len = r
        .headers
        .iter()
        .find(|h| h.name.eq_ignore_ascii_case("content-length"))
        .and_then(|h| std::str::from_utf8(h.value).ok()?.trim().parse::<usize>().ok())
        .unwrap_or(0);
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let mode = if e.m.store.capacity() >= e.m.cfg.layers * e.m.cfg.experts * e.m.store.expert_bytes { "full" } else { "stream" };
            return respond(sock, "200 OK", object! {status: "ready", model: a.name.as_str(), mode: mode, cache_gb: e.m.store.capacity() as f64 / 1e9, cached_gb: e.m.store.cached().1 as f64 / 1e9});
        }
        ("GET", "/v1/models") => {
            return respond(sock, "200 OK", object! {object: "list", data: [object!{id: a.name.as_str(), object: "model", created: 0, owned_by: "local", max_model_len: a.context}]});
        }
        ("OPTIONS", _) => {
            return write!(sock, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
        }
        ("POST", "/v1/chat/completions") => {}
        _ => return fail(sock, "404 Not Found", "unknown endpoint"),
    }
    if len > 16 << 20 {
        return fail(sock, "413 Payload Too Large", "body too large");
    }
    let mut body = buf[end..].to_vec();
    if body.len() < len {
        let have = body.len();
        body.resize(len, 0);
        sock.read_exact(&mut body[have..])?;
    }
    body.truncate(len);
    let Some(j) = std::str::from_utf8(&body).ok().and_then(|s| json::parse(s).ok()) else {
        return fail(sock, "400 Bad Request", "invalid JSON");
    };
    let mut msgs = Vec::new();
    for m in j["messages"].members() {
        let role = m["role"].as_str().unwrap_or("user");
        if !matches!(role, "system" | "user" | "assistant") {
            return fail(sock, "400 Bad Request", &format!("unsupported role {role}"));
        }
        // Content may be a string or a list of {type: "text", text} parts.
        let content = if let Some(s) = m["content"].as_str() {
            s.to_string()
        } else {
            m["content"].members().filter_map(|part| part["text"].as_str()).collect::<Vec<_>>().join("")
        };
        msgs.push((role.to_string(), content));
    }
    if msgs.is_empty() {
        return fail(sock, "400 Bad Request", "messages is required");
    }
    let num = |k: &str| j[k].as_f64();
    let rp = Params {
        max_tokens: num("max_completion_tokens").or(num("max_tokens")).map(|v| v as usize).unwrap_or(p.max_tokens),
        temperature: num("temperature").map(|v| v as f32).unwrap_or(p.temperature),
        top_p: num("top_p").map(|v| v as f32).unwrap_or(p.top_p),
        top_k: num("top_k").map(|v| v as usize).unwrap_or(p.top_k),
    };
    let stream = j["stream"].as_bool().unwrap_or(false);
    let id = format!("chatcmpl-{}", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0));
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let name = a.name.clone();
    eprintln!("POST /v1/chat/completions ({} messages, stream {stream})", msgs.len());
    if stream {
        write!(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?;
        let chunk = |delta: JsonValue, finish: Option<&str>| {
            let mut choice = object! {index: 0, finish_reason: finish};
            choice["delta"] = delta;
            let c = object! {id: id.as_str(), object: "chat.completion.chunk", created: created, model: name.as_str(), choices: [choice]};
            format!("data: {}\n\n", c.dump())
        };
        sock.write_all(chunk(object! {role: "assistant", content: ""}, None).as_bytes())?;
        let mut w = sock.try_clone()?;
        let u = e.generate(&msgs, &rp, &mut |piece| {
            w.write_all(chunk(object! {content: piece}, None).as_bytes())?;
            w.flush()
        });
        match u {
            Ok(u) => {
                eprintln!("{}", stats_line(e, &u));
                sock.write_all(chunk(object! {}, Some(u.finish)).as_bytes())?;
            }
            Err(err) => {
                eprintln!("generation error: {err}");
                let _ = sock.write_all(format!("data: {}\n\n", object! {error: object!{message: err.to_string()}}.dump()).as_bytes());
            }
        }
        sock.write_all(b"data: [DONE]\n\n")?;
        return sock.flush();
    }
    let mut text = String::new();
    match e.generate(&msgs, &rp, &mut |piece| {
        text.push_str(piece);
        Ok(())
    }) {
        Ok(u) => {
            eprintln!("{}", stats_line(e, &u));
            respond(
                sock,
                "200 OK",
                object! {
                    id: id.as_str(), object: "chat.completion", created: created, model: name.as_str(),
                    choices: [object!{index: 0, message: object!{role: "assistant", content: text.as_str()}, finish_reason: u.finish}],
                    usage: object!{prompt_tokens: u.prompt, completion_tokens: u.completion, total_tokens: u.prompt + u.completion},
                },
            )
        }
        Err(err) if err.kind() == io::ErrorKind::InvalidInput => fail(sock, "400 Bad Request", &err.to_string()),
        Err(err) => fail(sock, "500 Internal Server Error", &err.to_string()),
    }
}
