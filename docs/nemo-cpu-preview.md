# NemoChonk-Nano-95B-A7B-Preview on the CPU (preview)

A **compatibility preview**: the open-weight Mistral 5 Nano preview model runs in B-Line through a
CPU (host) forward, with a one-command path, so you can try it on any x86-64 machine with enough RAM
and disk — no Intel GPU needed. It is a reference implementation (the same arithmetic the port was
validated against), not a fast engine: a single greedy stream, text prompts, no chat template, no
GPU kernels yet. The B70 GPU fast path (packed experts, GDN / attention / MoE kernels) is the next
step and is not in this preview.

B-Line is our modified fork of Niluthon's Xenithium (Apache-2.0). This is an unofficial port of the
model, not a Mistral or NVIDIA product. The model's own licence is the
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
(see [Licence](#licence) below).

For two Intel Arc Pro cards, see the separate [GPU preview](nemo-gpu-preview.md).
It uses its own build option and prepared checkpoint. The CPU instructions below require neither.

## What you need

| | |
|---|---|
| Weights | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) @ `9cd610c3f4de49ebdaed5ca745acee74757713d6` — the original Mistral checkpoint (4 `consolidated-*.safetensors` shards + `params.json` + `tekken.json`), **~60 GB** on disk. Public, not gated. Not a GGUF. |
| RAM | **~68 GB** with the routed experts preloaded (observed peak RSS: 47.9 GB of MXFP4 expert bytes + ~20 GB dense in Q8_0 form + working set; auto-enabled when `MemAvailable ≥ 80 GB`). Without preload: ~20 GB, and each token reads ~0.9 GB of experts from disk — fine on NVMe, slow on NFS (we measured 20 s/token on an NFS mount vs 0.34 s/token preloaded). |
| CPU | Any x86-64 with a C++20 compiler (g++ 15+ or clang++). We measured on 128-core and 24-core machines: **~0.34 s/token** on 64 threads is the reference number below. No GPU, no oneAPI, no Docker. |
| Disk | 60 GB for the weights, ~1 MB for the source. |

The 40-block hybrid architecture (32 Gated-DeltaNet linear-attention blocks, 8 dense MQA full-attention
blocks, 28 MoE blocks with 512 routed experts top-10 + shared + shortcut, 4 dense FFN blocks, 3 wide-residual
streams, 95.18B parameters) is described in the M1 report (`NEMOPORT-REPORT.md` in the porting workspace);
the forward implements exactly the reference llama.cpp graph (`ggml-org/llama.cpp` PR #35028).

## Quick start

```
scripts/nemo-cpu.sh --download          # fetch the weights (~60 GB) into ~/models/nemochonk
scripts/nemo-cpu.sh                     # demo: "The capital of France is", 24 tokens
```

`--download` pins the revision above and resumes when interrupted (it needs `hf` from
`huggingface_hub`; without it, it falls back to `scripts/download-model.sh`, which needs git-lfs).
`scripts/nemo-cpu.sh` builds `build/xenithium-nemo-forward` with the system C++ compiler when the
binary is missing or older than its sources (~10 s; no oneAPI), then runs it. The default checkpoint
folder is `~/models/nemochonk`; set `NEMO_MODEL` or pass `--model DIR` to use another one.

Your own prompt:

```
scripts/nemo-cpu.sh --prompt "The capital of France is" --max-new 48
scripts/nemo-cpu.sh --prompt-file prompt.txt --max-new 48 --threads 64
```

The prompt is **raw text**: the tool prepends BOS and generates greedily; it does not apply a chat
template, so for chat-style behaviour put the model's own markers in the text
(`[INST] ... [/INST]`, `[SYSTEM_PROMPT] ... [/SYSTEM_PROMPT]`; see the model's README and
`tokenizer.chat_template` in the reference GGUF). Generation stops at EOS (`</s>`) or `--max-new`
tokens.

Expected output (p01, octo 64 threads, preloaded):

```
experts: preload on (auto: MemAvailable 343 GB; --no-preload-experts reads each token's experts from disk)
tokenizer: tekken.json (262144 tokens, BOS 1)
model: blocks=40 gdp=32 full=8 moe=28 dense=4 dim=3072 vocab=262144 streams=3 threads=64 kv=f16 dense=Q8_0 preload=1
weights: 9.97 GB dense resident + 47.92 GB MXFP4 experts (preloaded); 95.18 B params; open 275.8 s
prompt: 6 tokens in 1.95 s (0.33 s/tok)
greedy: 48 tokens in 15.42 s (0.32 s/tok)
--- prompt ---
The capital of France is
--- generated ---
 Paris. It is the largest city in France and one of the most visited cities in the world. Paris is known for its iconic landmarks such as the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral. It is also a hub for
--- end ---
```

(The output above is from the tool, not the docs: text mode prints the prompt, the generated text and
timings only; `--out FILE` additionally writes a reference-shaped JSON with the top-32 logits per step
and a raw `.logits.f32` dump.)

## Measured (18 Dec 2026)

| run | machine | open | prompt | decode |
|---|---|---:|---:|---:|
| p01-capital, 48 tokens, preloaded, 64 threads | octo (128 cores, 499 GB RAM; weights on NFS, read contested) | 317 s | 6 tokens 1.95 s | **0.32 s/tok** (48 tokens in 15.42 s) |
| p01-capital, 8 tokens, no preload, 24 threads | PC (24 cores, 156 GB RAM; weights on NFS) | 221 s | 6 tokens 121 s | 19.8 s/tok (NFS-bound on-demand reads) |

- **Preload is the difference between ~0.3 s/token and ~20 s/token**: without preload each token
  reads its 10 experts per layer (~0.9 GB) from the checkpoint files.
- **Open time** is dominated by reading the 60 GB checkpoint (dense weights + preloaded experts) and
  quantising the dense weights to Q8_0 at load; it is I/O-bound, and on octo the NFS was being read by
  two runs at once (the M1 run on the same 60 GB measured 126 s alone).
- Decode is memory-bandwidth bound on the CPU: each token touches the dense Q8_0 codes+scales
  (~5 GB), the active routed experts (~0.9 GB), the shared expert and the head. The forward is the
  reference implementation (scalar per-row loops, no SIMD/GPU), the same reference-mode arithmetic as
  the M1 host run, which measured 0.32–0.48 s/token across the 8 prompts on 64 threads of the same
  machine.

## Parity (the reason this is a preview and not a new model)

The forward matches the reference `llama.cpp` build that produced the parity dumps
(`ggml-org/llama.cpp` PR #35028 @ `56489a5`, CUDA, 3× RTX, F16 KV, `-c 2048 -b 2048`, greedy).
Weights are the same BF16/MXFP4 checkpoint; the dense matrices are quantised to the reference
GGUF's Q8_0 format in memory (`d = amax/127`, F16 scale; `--bf16-dense` runs the BF16/F32 path
instead), activations use the reference's Q8_1 integer-dot path, KV is F16, retention diagonals F16.

**8 prompts × greedy 48 tokens, full 262144-vocab logits**, run with the preview build on octo
(64 threads, preloaded; `--batch batch.tsv --max-new 48`) and compared with the reference dumps:

| prompt | prompt toks | greedy match (48) | first diff | step-0 mean/max | matched-prefix mean/max | first-diff detail |
|---|---:|---:|---:|---:|---:|---|
| p01-capital | 6 | **48/48** | – | 0.052 / 0.39 | 0.044 / 1.64 | all 48 identical |
| p02-fib | 15 | **48/48** | – | 0.126 / 0.90 | 0.083 / 2.22 | all 48 identical |
| p03-math | 11 | 8/48 | 3 | 0.107 / 0.86 | 0.074 / 0.86 | ref gap 0.094; our top-1 is the ref rank-2 |
| p04-gold | 7 | 47/48 | 30 | 0.051 / 0.51 | 0.111 / 4.78 | ref gap 0.004 |
| p05-moon | 11 | 5/48 | 4 | 0.037 / 0.22 | 0.041 / 0.34 | ref gap 0.042 |
| p06-spanish | 16 | 27/48 | 27 | 0.042 / 0.34 | 0.069 / 1.48 | ref gap 0.019 |
| p07-quicksort | 31 | **48/48** | – | 0.067 / 0.41 | 0.128 / 3.21 | all 48 identical |
| p08-long | 186 | **48/48** | – | 0.044 / 0.41 | 0.048 / 0.77 | all 48 identical |

`greedy match` counts positions where our generated token equals the reference's (after a divergence the
contexts differ, so the rest are not comparable). `matched-prefix mean/max` = mean|Δlogit| / max|Δlogit|
over the steps before the first greedy difference (all 48 for the identical prompts); step 0 is the
prompt-prefill row.

- **4/8 prompts are 48/48 greedy identical**; p04 is 47/48. The 4 divergences are reference top-2
  near-ties (gaps **0.004–0.094** logits): our top-1 is the reference's rank-2 and vice versa; no prompt
  diverges on a clear margin.
- Matched-prefix **mean |Δlogit| 0.037–0.128**; a few low-ranked tokens reach max 1.5–4.8.
- **Baseline noise:** the same GGUF on `llama.cpp` **CPU** vs **CUDA** differs by mean |Δ| 0.040, max
  0.283 on p01. Our Δ to the CUDA dump is at that same precision floor — the remaining difference is
  reduction order / MMQ-vs-MMVQ prefill, not the port.
- This table reproduces the M1 host reference-mode results exactly; the preview build's text path
  produced the reference prompt token ids for all 8 prompts.

What this preview **does not** do (all M2 work): GPU kernels and packed weights (B70 fast path),
sparse DSA attention above 2048 tokens (the reference does not implement it either; dense causal
attention is capped at `--max-context 2048`), FP8 KV, MTP layers, the vision tower, chat templating,
sampling, batching. It is a reference forward for compatibility and correctness.

## Licence

The model is **Mistral 5 Nano Preview** by Mistral AI, released under the
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
(a modified MIT licence: attribution; a separate commercial licence from Mistral is needed if you
operate the model as a service business or your aggregate revenue exceeds US$1 billion in 12 months;
sections 2 and 3 have the exact terms; the model is provided "as is"). The licence text ships in the
checkpoint folder (`LICENSE.md`); read it before deploying. **Weights are not re-hosted here** — the
download fetches the original checkpoint from Hugging Face, pinned to a revision. Checkpoint and
drafter licences are separate from the engine's: B-Line / Xenithium is Apache-2.0 (see `LICENSE`,
`NOTICE`). No model weights are shipped in this repository.

## Troubleshooting

- **"nemo-cpu: compiler 'g++' not found"** — install g++ (C++20) or set `CXX=clang++`.
- **Very slow decode (~20 s/token)** — experts are not preloaded (RAM below the 80 GB auto threshold).
  Free RAM, or pass `--preload-experts` if you have ~68 GB free; `--no-preload-experts` keeps the
  ~14 GB mode deliberately. On an NFS/network mount, copy the weights to local disk first.
- **Open takes minutes** — 60 GB read + Q8_0 quantisation of the dense weights; faster on local NVMe.
- **`--validate` is not a weight-quality check** — it checks the checkpoint's tensor names, shapes and
  dtypes; `--bf16-dense` is the quality baseline, the default is the reference format.
- `--prompt-file` strips trailing newlines (the reference batch was tokenised that way); put the
  prompt's text exactly as you want it in the file.
- The tie-break is lowest token id (as the reference). No sampling, penalties or repetition control.
