# B-Line v1.1.4 — faster prompt reading: batched card exchange, XMX attention and indexer, and the 1M read preset

B-Line is our modified fork of Niluthon's Xenithium. This release is our modified fork's work on the same
DeepSeek-V4.1-Flash-1214 quant and the same 4 x Intel Arc Pro B70 8 x 1M preset; nothing is re-hosted. The release
tag is cut on current main, so it also carries the v1.2.0-preview, v1.3.0-preview and v1.4.0-preview releases merged
since v1.1.3; the changes in this release are the DeepSeek path below.

## What changed

- **The prompt-read exchange (c842)**: the attention-side gathers for prompt chunks are batched and moved between
  the cards, and the fp8 `wo_a` gather is batched (the old exchange kept per-segment collectives). Bit-identical
  (KL-2K 100.0 % / KL 0.000, 680/680; same first token 4147) and the largest prompt-read lever this round:
  - peer layout, engine-direct: 1M read **469.3 -> 591.1 tok/s (+26.0 %)**, 32K read **482.0 -> 620.2 (+28.7 %)**;
  - host-exchange layout: 1M read 662.9 -> 675.0 tok/s (+1.8 %; the gathers were already host-staged there),
    32K read 596 -> 717 (+20.1 %).
- **XMX prompt attention core, now for the host-row pool**: the nvfp4 K-row loads in the XMX attention core are
  batched (bench on the 151/302 MB sparse host pool 1.00x -> 1.25x, relL2 2.1-2.6e-4), and window-only layers
  (compression ratio 0, no pool) take the XMX core on host-tier pools too. With those two fixes the XMX core wins
  on the nvfp4 + host-rows KV that the 8 x 1M preset uses: in-engine attention phase 1,234.7 -> 1,138.5 s
  (1.0845x), 1M host read 666.7 -> **681.4 tok/s** (engine-direct, +2.2 %), 1M random needles PASS on both
  layouts (host 677.3, peer 596.2), 8 x 64K needles 8/8, KL-2K vs the scalar core **97.65 % top-1 / KL 0.00997**
  (bar: >= 94 % / <= 0.05; no class > 2 points below its floor). `XEN_DS41_CORE_XMX=1` is now in the 8 x 1M
  preset; before the batched K-row loads it was 41.7 % slower on this pool and stayed out of v1.1.3.
- **XMX indexer with exact rescore of the borderline rows**: the XMX indexer score for prompt chunks now rescores
  the borderline top-512 rows and top-2048 blocks with the exact scalar kernel, so the selection is identical to
  the scalar path (bench: 0 differing ids / nvalid / cblk / ncblk, selected rows bit-exact; 11 gate cases; KL-2K
  **100.0 % / KL 0.000**, 680/680, max logprob diff 0.0). The indexer phase goes 588 -> 415 s on the 1M read
  (-29.5 %): peer 32K **+3.2 %**, matched clean 1M host read **+6.8 %** (625.84 -> 668.46 tok/s; +2.6-2.9 %
  attributable to this patch, the rest run variance in our favour). `XEN_DS41_IDX_XMX=1` is now in the 8 x 1M
  preset. **This also corrects the v1.1.3 attribution**: the random-1M needle misses that kept IDX_XMX out of
  v1.1.3 were not a deterministic indexer effect - 701dc296 fails identically with the XMX indexer off (scalar),
  4c7f0bfa and 417f014b pass on the old raw-XMX engine too, and ON == scalar on every prompt tested.
- **The 1M read preset (optional switches, documented in docs/deepseek.md)**: 1 slot with the nvfp4 KV in VRAM and
  the XMX attention core, host exchange, plus `XEN_DS41_TP4_SHARED_SIDEQ=1` (shared gate/up on a second in-order
  queue; same kernels and order, bit-identical overlap). A 1M prompt: **803.0 tok/s** (1,275.3 s; 64K 887.2
  tok/s). With the XMX indexer + rescore: **~825 tok/s** at 1M (indexer phase 585 -> 445 s; 64K 865.2 tok/s; a
  clean-window estimate - the measured total's last 10 minutes ran under another job's CPU load, so the total is
  not quoted). The default preset stays the 8-user 8 x 1M layout; the read preset is a one-user layout.
- **No decode changes**: the decode kernels are the v1.1.3 set. In the release gate (peer, T=0, 1 user) decode is
  chat 53.4 / code 85.7 / agent 73.6 / math 85.1 / edit 145.5 tok/s against v1.1.3's 53.1 / 76.3 / 70.2 / 85.8 /
  144.1: chat, math and edit flat, code and agent a little higher this run (the host layout was not re-measured).
- **Tools bar at temperature 0** (measurement note, not a code fix): the bars' `integer-args` tools case was sent
  at the server default **T=1.0** with a seed derived from the request id. In the read-preset bars run at
  T=1.0 / id 104 it generated 41,069 tokens of repetitive text in 27.6 min and never called the tool (`got []`),
  while T=0 passes 3/3 and the default 8-slot env passes at the same id 104. That is a sampling/quality note for
  the read preset, not a tool-parser regression. On the shipped preset the tools bar is **22/22 at the default
  T=1.0** (as v1.1.3 ran it) and **20/22 at T=0**: `integer-args` passes, and the two T=0 misses are grader-keyword
  checks on correct outputs - `out-of-order-results` (the answer pairs Tokyo 24 with Oslo 5 correctly, but the
  grader does not split on ":") and `call-inside-thinking` (the `add` call with 123 and 456 is right; at T=0 the
  reasoning is terse and does not mention add/123/456).

## Measured (candidate windows, 18-19 Dec 2026; the release-gate numbers on the shipped config are in the next section)

| | v1.1.3 | v1.1.4 |
|---|---:|---:|
| peer 1M read, engine-direct (default peer layout) | 469.3 | **591.1** (+26.0 %; B-Line 1M needles 597.1 / 596.2 / 593.2) |
| host-exchange 1M read, engine-direct | 662.9 (B-Line) | **681.4** (+2.8 %; 1M needle 677.3) |
| peer 32K read, engine-direct | 482.0 | **620.2** (+28.7 %) |
| host-exchange 32K read, engine-direct | 596 | **717** (+20.1 %) |
| 1M read preset (1 slot VRAM-KV, host exchange, sideq) | - | **803.0** (64K 887.2); ~825 with the indexer (64K 865.2) |
| 8 x 64K needles (8 users, 8 slots, CORE_XMX=1) | 8/8 | **8/8 PASS** (14 min; ttft 107.0-839.2 s) |
| 1M random-prompt needles, candidate (IDX off) | 2/2 | **PASS** host 1/1 (677.3, CORE_XMX=1); peer 596.2 (CORE_XMX=1) + 597.1 / 593.2 (CORE_XMX unset) |
| KL-2K vs v1.1.3 | 100 %/0.000 | exchange **100 %/0.000**; indexer+rescore **100 %/0.000**; attention core **97.65 %/0.00997** |
| read preset KL-2K vs the host-row config | - | 97.50 % / 0.0104; 1M needle PASS 1/1 (776.2 tok/s) |

## Release gates (19-20 Dec 2026, release tree = main cf0687c4 + this release's commits)

Build: engine **6414284af228**, B-Line server **785e20cc728f**, built from the release tree (`release/v1.1.4` = main
`cf0687c4` + the c842 set + release settings; the gate tree's preset differs only in the two staging paths). Cards
8-11, shipped 8 x 1M preset with `XEN_DS41_CORE_XMX=1` + `XEN_DS41_IDX_XMX=1`, default peer exchange, nvfp4 + host-rows
KV, 0 spilled. Host gates on the release commit: **gbuild2 105/105** (the 103 DeepSeek/Qwen host gates + `muse-host` +
`nemo-host` from main; main's nemochonk block is off, as in the preview builds), test-install 483/0, ds41-install 82/0,
ds41-release 43/0, docs 39/0, models 96/0, recommend 201/0, fetch 72/0, catalog, pcie-topo.

| bar (shipped 8 x 1M preset, peer layout, 8-11) | v1.1.3 | v1.1.4 |
|---|---:|---:|
| 1M random-prompt needle (1 user x 1M, T=1.0) | 2/2 | **PASS 1/1** (1,018,942 prompt tokens; 3/3 codes; first token 1,644.5 s) |
| 1M prompt read (same run) | 470.2 tok/s (shipped) | **621.3 tok/s** (prefill 1,639.97 s; +32 %) |
| 8 x 64K needles (8 users at once, T=1.0) | 8/8 | **8/8 PASS** (14 min; ttft 101.8-812.4 s) |
| tools (22 cases) | 22/22 at T=1.0 | **22/22 at T=1.0**; **20/22 at T=0** (integer-args PASS; 2 grader-keyword misses, see above) |
| uncensored / loops / smoke / think / identity | 6/6, 0/10, 14/14, 5/5, 3/3+5/5 | **6/6, 0/10, 14/14, 5/5, 3/3+5/5 PASS** |
| decode T=0 default, 1 user (chat / code / agent / math / edit) | 53.1 / 76.3 / 70.2 / 85.8 / 144.1 | 53.4 / 85.7 / 73.6 / 85.1 / 145.5 |
| prompt reads 2K / 8K / 32K (B-Line) | 251.6 / 391.4 / 450.3 (indexer build) | **316.9 / 505.0 / 552.6** |
| concurrent 2 / 4 users (aggregate e2e tok/s) | 57.9 (4) | 41.7 (2) / 60.3 (4) |

The 1M needle is 1 user x 1M (the bar that caught the v1.1.3 IDX_XMX regression); an 8-user x 1M needle run was not
done (8 x 64K at 8 users is the multi-user needle bar). XMX launch lines confirmed in the engine log: `XEN_DS41_CORE_XMX`
21, `XEN_DS41_IDX_XMX` 20, `IDX_XMX rescore` 10 in the needle window; 26 / 6 / 13 in the bars window.

## Known limits

- The 803.0 tok/s read-preset number is measured without the indexer; **~825 is a phase-normalised estimate**
  from the clean indexer delta (585 -> 445 stage-s), not a clean measured total: the measured 1M total of that
  run (1,510.69 s = 677.8 tok/s) was inflated by another job's Muse eval that started 16 minutes into the read.
  The 1-slot layout's rescore costs ~36 stage-s (~9 s wall, ~1 %) against ~4 stage-s in the 8-slot layout.
- The peer 1M read 591.1 and the host 681.4 were measured on candidate engines; the release-gate run on the shipped
  config (release tree) measured **621.3 tok/s** at 1M on the default peer layout (the 1M needle run above).
- The read preset's numerics carry a rare T=1.0 degenerate-output risk (see the tools note above); the default
  8-slot env did not show it at the same request id.
- Random-1M needle sample sizes are small (host 1/1, peer 3/3 on the candidate); the fixed-salt 5-prompt replay
  and the IDX ON/OFF arms were run on the indexer commit, not repeated on the final build for every prompt.
- The router XMX kernel with exact rescore is **not** in this release: bench 6.3x (score) / 7.46x with the
  rescore, KL-2K ON == OFF == reference 100 %/0.000, but its 5-salt random-1M needle A/B is still pending; it is
  planned for v1.1.5. Its plain XMX version failed the 1M needle 1/2 (near-miss, Oslo-12 `C2YVUQJM` -> `C2YVUQM`),
  the same lesson as the indexer.
- HV expert format (c840-hv-loader) is not in this release: the mixed-format kernel gives +4.5 % on the prompt
  read and the real layer is 3.97 ms/layer/card (2.3x Q8), but the pack fails quality (unc 5/6, early EOS, old
  KL) - parked.
- The decode M=2..8 multi-token kernel is not in this release (identity test not passing).
- The Engram gemv row-pass change (RP 8 -> 32) was tested this round and gave no gain (34.74 -> 34.84 ms/chunk);
  it was reverted.
- Same as v1.1.3: a second user waits for a running drafted reply; a lone request and concurrent requests can
  give slightly different greedy text; no logprobs; pack ~1.5 bits on experts; 8 x 1M needs 4 cards.
- Speeds are from our machine and harness; yours will differ.

Rollback: the release tag points at the merge for this release; the earlier v1.1.3 tag remains (and the tag also
carries the v1.2.0-preview / v1.3.0-preview / v1.4.0-preview releases merged on main since v1.1.3 - those are separate
model previews, unchanged by this release; a revert of this release's merge leaves them in place).

## Credits
B-Line is our modified fork of Niluthon's Xenithium.
- DeepSeek-AI: DeepSeek-V4.1-Flash-1214 (MIT licence), including its MTP layers, Engram tables, tokenizer
  and reference code, which we use unchanged.
- Niluthon: Xenithium, the engine B-Line is a modified fork of (Apache-2.0).
- Qwen team (Alibaba Cloud): the Qwen4-35B-A3B port whose card-exchange, numerics and drafting machinery the
  DeepSeek path was built from (design only; no Qwen weights).
- RadixArk (DFlash 2 drafter design) and Liran Ringel and Yaniv Romano (DDTree draft trees): ideas only, no
  code or weights.
- NVIDIA: the OpenCodeInstruct dataset used in calibration (CC-BY-4.0).
- ggml / llama.cpp (MIT): IQ1_XS and IQ2_XXS block formats; Unsloth: the IQ1_XS layout in its ggml fork and
  the importance-aware mixed-precision idea.
- Project Maya / Maya-XS (mw00), ISTA-DASLab GSQ-RCO and SoloSpec: ideas only, no code; b70-lab and xe-serve:
  published speed numbers used as bars.
- Calibration datasets: NVIDIA OpenCodeInstruct, Microsoft Orca-Math, Salesforce xLAM function-calling,
  NousResearch Hermes function-calling (licences: DATASETS-LICENSES.md in the quant repository).
BottleCap's ThinkingCap and the Qwen weights are not used by the DeepSeek path.

AI-assisted.
