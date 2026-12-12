# cenu-moe

Run a 35B Mixture-of-Experts LLM on a laptop that has **less RAM than the model**.

`cenu-moe` keeps the dense part of the model in RAM and streams the routed experts from the SSD into
an expert cache managed by **CENU** (Cycle-aware Expected Next Use), a replacement policy built for
the layer-by-layer access pattern of MoE decoding. Decoding runs on the Apple GPU through Metal.
You get a terminal chat and an OpenAI-compatible HTTP API.

- Pure Rust. Two small vendored crates (`json`, `httparse`); Metal through [mlx-c](https://github.com/ml-explore/mlx-c).
- Works with the original checkpoints, **no conversion or re-quantization**: weights are read straight
  from the Hugging Face `safetensors` files.
- **Automatic memory mode.** If every expert fits in RAM, it loads them all (`full`). Otherwise it
  streams them (`stream`), and the cache budget follows free memory: it shrinks when other apps need RAM.
- **Up to 128k tokens of context in RAM**, using an FP8 KV cache.

## Why CENU (and not LRU)

MoE decoding visits layers `0, 1, …, L−1, 0, 1, …` for every token, and each layer uses `k` of its
experts. Under this cyclic access, **LRU gets a hit rate of exactly 0 whenever the cache holds at most
`(L−1)·k` experts**. Each expert is evicted just before the cycle comes back to it. This is the *LRU cliff*.

For Qwen-35B-A3B that threshold is 312 experts, about 1 GB. Below it, an LRU cache is useless.

CENU ranks each cached expert by its expected time to next use: the distance (in layers) until the
cycle reaches the expert's layer, divided by a decayed estimate of how often that expert is routed.
It evicts the expert needed furthest in the future. It needs no training and no model changes.

In our measurements at equal memory, it matches or beats LRU and LFU, and it reads 5–8% fewer bytes
per token than LRU. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Supported models

| Model | `model_type` | Expert size | Notes |
|---|---|---|---|
| Qwen4-35B-A3B-FP8 | `qwen4_moe_text` | 3.1 MB | Recommended. Hyper-connections, Gated DeltaNet, sparse (QSA) attention, n-gram embeddings |
| Qwen4-35B-A3B (BF16) | `qwen4_moe_text` | 6.3 MB | Twice the SSD traffic. The GPU decode path for BF16 is less tested |
| Qwen3.6-35B-A3B-FP8 | `qwen3_5_moe_text` | 3.1 MB | Pre-norm variant |

All three have 40 layers × 256 experts, with 8 routed experts per token. Only text input is supported.

## Requirements

- Apple silicon Mac (M1 or newer), macOS 14+. Tested on an M3 Pro with 18 GB.
- About 40 GB of free SSD space for an FP8 checkpoint. An internal SSD is much faster than USB.
- Rust 1.80+ and mlx-c:
  ```bash
  brew install mlx-c          # or set MLX_C_PREFIX to your mlx-c installation
  ```

## Build

```bash
git clone https://github.com/chinnapongpsu/cenu-moe.git && cd cenu-moe
cargo build --release
# binary: target/release/cenu-moe
```

## Get a model

Download a checkpoint directory from Hugging Face, for example:

```bash
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
```

The directory needs `config.json`, the `*.safetensors` shards with `model.safetensors.index.json`,
and `tokenizer.json`. If the checkpoint ships a `tokenizer-compat/` folder, that folder is used.

## Quick start

### Chat in the terminal

```bash
target/release/cenu-moe chat --model ~/models/Qwen4-35B-A3B-FP8
```

`/reset` starts a new conversation and `/exit` quits; Ctrl-D also quits. Each later turn reuses the
conversation's state, so only the new message is processed.

### OpenAI-compatible server

```bash
target/release/cenu-moe serve --model ~/models/Qwen4-35B-A3B-FP8 --port 8000
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Explain mixture-of-experts in two sentences."}],
  "max_tokens": 200, "stream": false
}'
```

Python (official `openai` client):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(
        model="Qwen4-35B-A3B-FP8", stream=True,
        messages=[{"role": "user", "content": "Write a haiku about SSDs."}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

See [docs/API.md](docs/API.md) for the endpoints and fields.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model DIR` | (required) | Checkpoint directory |
| `--mode auto\|full\|stream` | `auto` | `full` if all experts fit in RAM, else `stream` |
| `--cache-gb G` | free RAM − reserve | Fixed expert-cache size |
| `--reserve-gb G` | `3` | RAM left for other applications |
| `--policy cycle\|lru\|lfu` | `cycle` | Cache replacement policy (`cycle` = CENU) |
| `--lookahead K` | `4` | Prefetch the `K` experts the next layer's router predicts (`0` = off) |
| `--io-depth N` | `4` | Parallel SSD reads |
| `--no-elastic` | off | Keep the cache size fixed instead of following free memory |
| `--no-warm` | off | Full mode: load experts on first use instead of at start-up |
| `--kv fp8\|bf16` | `fp8` | KV cache precision in RAM (`bf16` is exact but uses twice the memory) |
| `--context N` | `131072` | Maximum context length in tokens |
| `--cpu-decode` | off | Decode and prefill on the CPU instead of the GPU |
| `--gpu-mem-gb G` | `2` | Memory limit for MLX temporaries; `--cpu` disables the GPU |
| `--max-tokens N` | `1024` | Default completion length |
| `--temperature T` / `--top-p P` / `--top-k K` | `0.7` / `0.8` / `20` | Sampling (`--temperature 0` = greedy) |
| `--think` | off | Let the model reason in a `<think>` block first |
| `--system TEXT` | — | System prompt (chat mode) |
| `--host H` / `--port N` / `--name NAME` | `127.0.0.1` / `8000` / dir name | Server address and model id |

`--mlock` is refused on purpose. Wiring several GB of weights starved macOS and caused a kernel
watchdog panic in testing.

## Performance

Measured on a MacBook Pro M3 Pro (18 GB). Single request, greedy decoding, 96 generated tokens.
Expert cache 5 GB, checkpoint on the internal SSD.

| Qwen4-35B-A3B-FP8 | tok/s | SSD wait / token |
|---|---|---|
| GPU decode (default) | **5.0 – 5.3** | ~85 ms |
| CPU decode (`--cpu-decode`) | 3.9 – 4.0 | ~80 ms |

- **Time to first token.** Processing a prompt touches almost every expert once. A cold
  700-token prompt takes about 15–20 s. Anything up to ~4k tokens costs about the same, because it
  is one pass over the experts. A follow-up turn only processes the new message.
- **SSD speed matters most.** The same model on a USB 3 SSD (~0.8 GB/s) decodes at 1.5–2.8 tok/s.
- **More cache helps.** A larger `--cache-gb` raises the hit rate, but leave room for macOS. If the
  memory guard stops the run, lower it.

The numbers vary run to run (±10–25%) with what else the machine is doing.

## Memory safety

A guard watches system memory pressure and free swap. It stops generation cleanly before macOS would
start killing applications. In `stream` mode the cache budget shrinks when free memory drops, and
grows back later. Start with the defaults and raise `--cache-gb` gradually.

## Limitations

- Apple silicon only (Metal through mlx-c). Linux/CUDA is not supported in this release.
- One request at a time. A new conversation replaces the cached state of the previous one.
- Text only (no image input). Tool calling is not implemented.
- Prompt processing is bound by SSD bandwidth. Expect a pause before the first token on a long paste.

## Project layout

```
src/main.rs       CLI, chat loop, HTTP server (OpenAI subset), sampling
src/model.rs      Qwen4 / Qwen3.6 decoder: CPU path, GPU decode path, GPU prefill experts
src/store.rs      SSD expert store: I/O worker pool, byte-budgeted cache, CENU / LRU / LFU
src/pressure.rs   memory-pressure monitor and elastic cache controller
src/gpu.rs        mlx-c FFI and custom Metal kernels (fused FP8 experts, DeltaNet step, GEMV)
src/kv.rs         KV cache (FP8 / BF16 in RAM)
src/ngram.rs      Qwen4 n-gram (PLE) embeddings
src/st.rs         safetensors reader
src/math.rs       CPU kernels (BF16/FP8 matmul, norms, RoPE)
src/tokenizer.rs  byte-level BPE tokenizer (ICU for normalisation and pre-tokenization)
vendor/           json, httparse (MIT / Apache-2.0)
```

## Citation

The LRU cliff and CENU are described in a paper currently under review. A BibTeX entry will be added
here once it is published.

## License

MIT, see [LICENSE](LICENSE). The vendored crates keep their own licenses; see
[THIRD_PARTY.md](THIRD_PARTY.md). Model weights are subject to their own licenses.
