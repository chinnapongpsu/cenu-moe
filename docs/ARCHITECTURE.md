# Architecture

This page explains how `cenu-moe` runs a model whose routed experts do not fit in RAM.

## 1. What lives where

| Part | Qwen4-35B-A3B-FP8 | Where |
|---|---|---|
| Dense weights: attention, DeltaNet, hyper-connections, routers, shared experts, `lm_head` | ~4.6 GB BF16 | RAM. Shared with the GPU in place, with no second copy |
| Routed experts: 40 layers × 256 | 32.2 GB (3.1 MB each) | SSD, streamed into the expert cache |
| Per-token expert working set `W = L·k·s` | 40 × 8 × 3.1 MB ≈ 1.0 GB | — |
| DeltaNet state (30 layers) | ~60 MB, fixed | RAM / GPU |
| KV cache (10 attention layers) | 1 KB / token / layer (FP8) | RAM |

The checkpoint is read in place with positioned reads. Each expert of the FP8 checkpoint is three
contiguous 1 MB ranges (`gate`, `up`, `down`) plus small block-scale tensors. The scales are loaded
once at start-up.

## 2. Memory modes

At start-up the budget is `free RAM − --reserve-gb − GPU memory − 0.5 GB`.

- **full.** All experts fit in the budget, so they are read once at start-up and never evicted.
- **stream.** Experts are fetched on demand into a byte-budgeted cache. A pool of I/O workers serves
  demand misses first, then prefetches.

In `stream` mode a controller (`src/pressure.rs`) treats the expert cache as the only elastic part of
memory. When macOS starts swapping out or memory pressure becomes critical, it shrinks the budget
multiplicatively. After a quiet period with headroom, it grows the budget back additively. If the
system stays critical while the cache is already at its floor, a guard stops generation cleanly.

## 3. The LRU cliff and CENU

During decoding, every token visits layers `0 … L−1` in order and touches `k` experts per layer.
Between two visits to the same layer, a cache sees the `(L−1)·k` expert references of the other
layers. With capacity `C ≤ (L−1)·k`, LRU has always evicted an expert by the time its layer comes
round again, so **its hit rate is exactly 0**. Above the threshold, the hit rate rises quickly. For
40 layers with 8 experts each, the threshold is 312 experts.

**CENU** (Cycle-aware Expected Next Use) evicts the cached expert with the largest expected time to
its next use:

```
ENU(j) = d_l + L · (1/p_j − 1)
```

- `d_l` is the number of layer steps until the cycle reaches layer `l`, the layer of expert `j`.
- `p_j` is the decayed routing frequency of expert `j` (decay `α = 0.8`).

An expert whose layer comes soon and that is routed often is kept. It costs a few arithmetic
operations per eviction and needs no training.

Router lookahead (`--lookahead K`, default 4) applies layer `l+1`'s router to layer `l`'s MoE input
and prefetches the top `K` experts. This helps when routing is predictable and the SSD has spare
bandwidth. On a slow USB drive a wide prefetch can cost more than it saves.

## 4. Decode on the GPU

Each generated token runs as one MLX graph per layer, built from custom Metal kernels (`src/gpu.rs`,
`src/model.rs::decode_gpu`):

- the hyper-connection RMSNorm, stream mixing and inject weights;
- the whole Gated DeltaNet step in one kernel (causal conv, SiLU, L2 norms, gated recurrent state
  update, gated RMSNorm), with one threadgroup per value head;
- BF16 GEMV kernels with fused prologues (`silu(x/n)`, SwiGLU) for projections and the shared expert;
- fused FP8 routed-expert kernels: gate/up + SiLU in one kernel, then down plus the weighted sum.
  FP8 is decoded to FP16 with f32 accumulation.

The CPU synchronises once per layer to read the router logits, picks the top-8 experts, and fetches
any missing experts from the store. The attention layers' KV cache and sparse (QSA) token selection,
and the n-gram embedding layer, also stay on the CPU. Layers are submitted asynchronously, so the GPU
works while the CPU prepares the next step.

Weights are never copied for the GPU:

- dense matrices are allocated 16 KB-aligned and wrapped as Metal buffers;
- each cached expert buffer is wrapped once and released when CENU evicts it.

Because the FP8 experts are multiplied in FP16, the output can drift slightly from the CPU path after
a few dozen tokens. Use `--cpu-decode` for the reference arithmetic.

## 5. Prompt processing (prefill)

The prompt is processed in chunks of up to 4096 tokens. In each layer, a chunk needs almost every
expert. The store reads each expert once per chunk and queues the next layer behind it. On the GPU,
experts are dequantised to FP16 in batches of 16 and multiplied with MLX `gather_mm`. Prefill is
bounded by SSD bandwidth: about one full pass over the 32 GB of experts per chunk, minus what is
already cached.

## 6. Long context

Qwen4 has only 10 full-attention layers, and they use sparse attention. Each query attends to at most
2048 tokens, chosen by a small indexer over compressed keys. The other 30 layers are Gated DeltaNet,
with a fixed-size state.

The KV cache is stored as FP8 (E4M3, one scale per token and head). At 128k tokens it uses about
1.3 GB, plus 0.16 GB of indexer keys. `--kv bf16` stores exact BF16 values at twice the size.

## 7. Correctness

The CPU path follows transformers' `modeling_qwen4_moe.py`. In float32 mode it was checked against
reference runs layer by layer (relative error ≤ 2e-6 on the layers checked); the default BF16
activations follow the reference's rounding. The GPU paths were checked against the CPU path by comparing greedy outputs.
