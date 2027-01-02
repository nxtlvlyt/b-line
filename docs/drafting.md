# Drafting: DBlaze-V4 & DFlash 2 drafters for Qwen4-35B-A3B

<sub>Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).</sub>

## Default in B-Line `v1.5.11+`: `Qwen4-35B-A3B-B-Line-DBlaze-V4`

**Credit:** `Qwen4-35B-A3B-B-Line-DBlaze-V4` is B-Line's Apache-2.0 retrain of RadixArk's Apache-2.0 `Qwen4-35B-A3B-Dflash2` base drafter, trained purely on Intel Arc Pro B70 GPUs from 11,988 zero-contamination, commercially permissive public on-policy trajectories (`Apache-2.0`, `CC-BY-4.0`, `ODC-BY`, `MIT`, `CC0-1.0`). No weights live in this repository.

| | |
|---|---|
| Model | `Qwen4-35B-A3B-B-Line-DBlaze-V4` (5-layer `DFlash2`, `395.2M` params, `~218 MiB` INT4 / `~400 MiB` INT8 VRAM; `411.2 MiB` `GGUF q8_0`) |
| Link | <https://huggingface.co/nxtlvltech/Qwen4-35B-A3B-B-Line-DBlaze-V4> |
| Pinned revision (`v1.5.11`) | `99772ed0c7b45cf7c1a4cced3c1a8891c884301b` |
| Licence | **Apache-2.0** |
| Verified bracketed wins vs RadixArk | `1× B70`: **`357.3 / 320.3 tok/s`** (`+4.7%`–`+6.8%`, agent tool calls `+111%` to `6.06` tok/step); `2× B70`: **`487.6 / 445.1 tok/s`** (`+4.0%`–`+4.3%`); `24/24` byte-exact greedy parity |

```bash
hf download nxtlvltech/Qwen4-35B-A3B-B-Line-DBlaze-V4 --revision 99772ed0c7b45cf7c1a4cced3c1a8891c884301b \
  --local-dir ~/models-src/Qwen4-35B-A3B-Dflash2
sha256sum ~/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors
# 9cc406cf084482652d47f2f8a0792ca88e41f44a1c88fd7e1af98bbd2965240c
```

---

## Upstream Base: RadixArk `Qwen4-35B-A3B-Dflash2`

**Credit:** the upstream DFlash 2 base drafter for Qwen4-35B-A3B is RadixArk's model. This repository has our engine changes around
it: the loader, the feature tap and the serving settings. The drafter's weights and config are **not** included here.
Xenithium is Niluthon's engine (Apache-2.0); its DFlash 2 drafting loop and kernels are upstream's. Qwen4-35B-A3B is
Qwen's model.

| | |
|---|---|
| Model | Qwen4-35B-A3B-Dflash2: a DFlash 2 block drafter, 5 layers, about 395M parameters, BF16 |
| Authors | RadixArk |
| Link | <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2> |
| Revision we measured | `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| Files in that repository | `README.md`, `config.json`, `model.safetensors` (790,326,352 bytes) |
| Licence | **Apache-2.0**, as the model page lists it on 8 Dec 2026 (on 4 Dec 2026 it published none). Keep its licence and notices with any copy you share; the terms are RadixArk's, so read the page itself. |
| In this repository | No weights, no config, no file from that repository. `tests/data/qwen4/dflash2/config.json` is a synthetic fixture we wrote (below). |

## Get it

```bash
pipx install huggingface_hub     # the `hf` command, if you do not have it
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --local-dir ~/models-src/Qwen4-35B-A3B-Dflash2
sha256sum ~/models-src/Qwen4-35B-A3B-Dflash2/model.safetensors
# 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  (the revision above)
```

Then pass the folder to the server as `XEN_DRAFTER_MODEL` (the serve scripts take it as `DRAFTER=`; see
[b70-cookbook.md](b70-cookbook.md), step 6). A later revision may work, but we have only measured this one.

## DBlaze-FT: a drafter tuned for agent and tool work (optional)

**Credit:** DBlaze-FT-Qwen4-35B-A3B is a retrain of RadixArk's `Qwen4-35B-A3B-Dflash2` base drafter (Apache-2.0): the
architecture and the starting weights are RadixArk's. The training prompts are NVIDIA's public datasets
(Nemotron-Agentic-v1 and Nemotron-Post-Training-Dataset-v2; CC BY 4.0 on every row we trained on); every answer it
learned from was written by a Qwen4 model. The target is the Qwen team's Qwen4-35B-A3B, measured as BottleCap's
ThinkingCap checkpoint, stock Qwen4 and Swift (all 4-bit). The engine is B-Line, our modified fork of Niluthon's
Xenithium. The weights are on Hugging Face, **not in this repository**; the model page has the full method, the data
and the licence.

| | |
|---|---|
| Model | DBlaze-FT-Qwen4-35B-A3B: the same DFlash 2 block drafter (5 layers, about 395M parameters, BF16) |
| Link | <https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B> |
| Revision | `e51eddfdceab82247fa024e14487ce8f47d159cf` (12 Dec 2026; the weights are those of the first upload; later revisions changed only the model card and its checksum list) |
| Training | RadixArk's drafter retrained on Qwen4 models' answers to NVIDIA's public prompts, with `--drafter-feat-tap 1` features |
| Folder | Its `config.json` equals RadixArk's, so it is a drop-in for the drafter folder: nothing else changes |
| Default | **RadixArk's drafter stays the default** (the catalog, the installer and the serve scripts); DBlaze-FT is opt-in |

**When to use it.** Agent and tool-calling work: it gets more guesses accepted per step on agent conversations and tool
calls (about +15 % and +17 % below). Short thinking-off replies gain about 6 %. On chat, code, maths and prose with
thinking on, and on sampled benchmark text, it is as fast as RadixArk's drafter. Replies are identical to RadixArk's
drafter's in every comparison we ran (a drafter only proposes; the model decides).

**Get it and use it.**

```bash
hf download nxtlvltech/DBlaze-FT-Qwen4-35B-A3B --revision e51eddfdceab82247fa024e14487ce8f47d159cf \
  --local-dir ~/models-src/DBlaze-FT-Qwen4-35B-A3B   # about 0.8 GB, BF16
(cd ~/models-src/DBlaze-FT-Qwen4-35B-A3B && sha256sum -c SHA256SUMS)
# model.safetensors: cc242be6e4a6933f2c87b6855414304241b413d746ca3d5de9bd111ae1429d2c
CARDS=0,1 MODEL=~/models/qwen4-35b-a3b-w4 DRAFTER=~/models-src/DBlaze-FT-Qwen4-35B-A3B scripts/b70/serve-2card.sh
```

`DRAFTER=` is the same variable the serve scripts already take (it becomes `XEN_DRAFTER_MODEL`); on your own launch,
set `XEN_DRAFTER_MODEL=~/models-src/DBlaze-FT-Qwen4-35B-A3B`. **`--drafter-feat-tap 1` is required**: it was trained on
that tap, so give it the same features; with `--drafter-feat-tap 0` it reads different numbers than it was trained on
and guesses worse. `serve-1card.sh`, `serve-2card.sh` and `serve-smallcard.sh` pass it already. Go back to RadixArk's
drafter by pointing `DRAFTER=` at its folder.

**Other engines.** It loads as-is wherever RadixArk's Qwen4 DFlash 2 drafter runs (same format, same config). For the
speed-up measured here the engine must feed it the same features as B-Line's tap 1 (for each target layer, the input
the next layer's attention reads, not the plain mean of the 4 streams); without that change we have not measured what
speed-up remains. Answers stay the target model's either way.

**Measured on ThinkingCap** (2 x Arc Pro B70, tensor parallel 2, B-Line rc8 plus the Tier-2 reload fix that is in rc9,
ThinkingCap int4, 1M-token context, 16 slots, the same cards; run order RadixArk, DBlaze-FT, an earlier version of it,
RadixArk again). One user; decode tok/s and tokens per verification step; RadixArk's figure is the mean of its two runs,
which differed by up to 2 % in tok/s, so changes under about 2 % are noise. All 112 greedy and fixed-seed replies were
identical to RadixArk's, byte for byte:

| What was asked | RadixArk, tok/s | DBlaze-FT, tok/s | Change | Tokens per step |
|---|---:|---:|---:|---|
| Agent conversations with tools (48, thinking on) | 314.5 | 360.7 | **+14.7 %** | 2.64 -> 3.35 |
| - of which tool-calling conversations | 335 | 392 | **+17.0 %** | 2.79 -> 3.61 |
| - of which customer-service agent conversations | 310 | 354 | **+14.2 %** | 2.60 -> 3.29 |
| Short replies, thinking off, greedy (20) | 576.6 | 611.9 | +6.1 % | 5.07 -> 5.38 |
| Mixed prompts, thinking on, greedy (8) | 426.1 | 442.7 | +3.9 % | 3.67 -> 3.81 |
| Code and maths, thinking off, greedy (12) | 501.2 | 508.1 | +1.4 % | 4.40 -> 4.47 |
| Chat, code, maths and prose, thinking on (24) | 333.2 | 332.6 | -0.2 % (flat) | 2.81 -> 2.77 |
| - chat / code / maths / prose | 435 / 370 / 472 / 267 | 437 / 367 / 474 / 267 | +0.5 / -0.7 / +0.5 / 0.0 % (flat) | |
| `xenithium-bench`, temperature 1.0, thinking on (8 kinds + 1 / 4 / 16 users) | 180.6 | 180.3 | -0.2 % (flat) | 2.57 -> 2.54 |
| `xenithium-bench`, thinking off | 426.2 | 429.9 | +0.9 % (flat) | 3.55 -> 3.57 |

The agent conversations come from the same NVIDIA dataset as the training prompts but were held out of training; the
chat, code, maths and prose prompts are from an older public evaluation set, never trained on.

**Re-measured on rc9** (`a7e4885`, 12 Dec 2026) with the method behind our published speed charts: two B70s (tensor
parallel 2) and one B70, on a PCIe root complex with no other job, run order RadixArk, DBlaze-FT, RadixArk again. These
sets are mostly thinking-off chat, code, maths and stories, where both drafters are already strong, so the gains are
small; agent work is not part of this method. Decode tok/s:

| rc9 | 2 cards: RadixArk | 2 cards: DBlaze-FT | 1 card: RadixArk | 1 card: DBlaze-FT |
|---|---:|---:|---:|---:|
| 1 user, code + maths, median of all runs | 559 | 568 (+1.5 %) | - | - |
| 1 user, chat (T 0.6) | 345 | 351 (+1.7 %) | 245 | 253 (+3.1 %) |
| 1 user, maths, best of 3 | 575 | 583 (+1.4 %) | - | - |
| 1 user, code, best run | 559 | 570 (+1.9 %) | - | - |
| 1 user, all 18 reproduce runs, median | 394 | 390 (-0.9 %) | 302 | 312 (+3.3 %) |
| 16 users together (benchmark concurrency) | 1,076 | 1,041 (-3.3 %) | 748 | 757 (+1.2 %) |
| 16 users together, chat / code / maths (T 0.6) | 1,315 / 1,382 / 1,390 | 1,334 / 1,402 / 1,408 (+1.3 to +1.5 %) | 954 / 977 / 990 | 955 / 972 / 993 (about 0 %) |

The RadixArk re-runs moved by 0 to 1 % on most rows (up to 6 % on the 1-user concurrency row, not shown), so changes
under about 2 % are noise. **The 2-card, 16-user benchmark row (-3.3 %) was measured while another test shared the same
CPU cores.** Re-run alone on its own cores (RadixArk and DBlaze-FT alternating, 3 boots each), 16 users together read
1,075 tok/s with DBlaze-FT vs 1,078 with RadixArk's (-0.25 %) and 113.8 vs 113.4 tok/s per user while decoding (+0.3 %),
both within noise: that loss was CPU contention, not the drafter. Greedy replies were identical to RadixArk's on both layouts (16 of 16 thinking
off, 8 of 8 thinking on).

**Stock Qwen4 and Swift** (12 Dec 2026; B-Line rc8 plus the Tier-2 reload fix, 2 x B70, the published 4-bit targets, run
order RadixArk, DBlaze-FT, RadixArk again; all 28 greedy and 72 seeded replies identical to RadixArk's). Decode tok/s
for 1 user, DBlaze-FT vs the mean of the two RadixArk runs:

| Target (published 4-bit) | Agent work | Thinking on + tools | Short, thinking off | Chat / code / maths / prose |
|---|---:|---:|---:|---:|
| Stock Qwen/Qwen4-35B-A3B | 357 vs 321 (+11.3 %) | 457 vs 434 (+5.3 %) | 587 vs 572 (+2.6 %) | 347 vs 346 (+0.4 %) |
| Swift-Qwen4-35B-A3B | 350 vs 324 (+8.2 %) | 455 vs 435 (+4.4 %) | 584 vs 562 (+3.8 %) | 340 vs 342 (-0.5 %) |

The RadixArk re-runs moved by 0 to 1.4 %. On Swift, 16 users together: 1,051 vs 1,048 tok/s (+0.3 %).

The flat rows are real: where RadixArk's drafter already guesses well (chat, code, maths, prose, sampled text), the
retrain adds nothing; the gain is on agent and tool text and short thinking-off replies. One pair of cards (and one
card for the rc9 re-measure); other engines, fine-tunes and bakes are not measured.

## What we changed around it

DFlash 2 itself was already in upstream Xenithium, which runs z-lab's DFlash 2 drafters for Qwen3.8. RadixArk's Qwen4
drafter differs from those in a few ways, and Qwen4's layers differ from Qwen3.8's. These are our changes:

1. **Loader** (`DFlashConfig::load`, `src/arch/common/dflash.cpp`).
   - `"is_causal": true` now loads. In this drafter, row j of an 8-row block reads rows 0..j; z-lab's drafters read the
     whole block. Upstream refused this config before.
   - `"num_target_layers": null` now loads. The target layer ids (19, 23, 27, 31, 35) are still checked against the
     target model.
   - RadixArk's config adds some keys (`attention_sink_bias`, `use_gemma_norm`, `attention_mode`, `projector_type`,
     `attention_value_scale`, `output_multiplier`, `final_logit_softcapping`). The loader accepts them only at their
     neutral values and refuses anything else, so a future config cannot quietly change the maths.
2. **Attention at the drafter's shape.** 16 query heads over 2 key/value heads is 8 query heads per kv head, which the
   other drafters never ran. Two cards get one kv head each. Causal and non-causal blocks are both covered. The GPU
   gate `xenithium-test-dflash` compares these against a host reference.
3. **The feature tap** (`--drafter-feat-tap 0|1`, `src/arch/qwen38/model.cpp`). The drafter reads features from five
   layers of the big model. Qwen4's layers carry 4 parallel residual streams (hyper-connections), so "the output of
   layer L" can be read in more than one way:
   - `0`: the mean of the 4 streams after layer L. This is what we read from SGLang's public capture code.
   - `1`: the input the next layer's attention reads, which is the learned mix of the 4 streams going into layer L+1.

   We serve with `1` (the numbers are below). `--drafter-feat-shift` moves the tap by layers; we did not need it.
   RadixArk's model card says serving needs their own SGLang build, which captures these features. We did not run that
   build, so we can't say whether it already reads the same tensor.
4. **Serving settings** (in `scripts/b70/serve-1card.sh` and `serve-2card.sh`):
   - `XEN_DRAFTER_MODEL=<folder>` loads the drafter.
   - `XEN_DRAFTER_CUT=0` checks every draft token. This was faster here than skipping low-confidence ones (411 vs 386
     tok/s, 2 cards, 1 user).
   - `--drafter-feat-tap 1`: the tap above.
   - `--step-rows 32`: with 8-16 users, each user verifies 2-3 drafts per step instead of about 1.
   - `XEN_QWEN38_MROPE=1`: with image input, the drafter's prompt read uses the same M-RoPE positions as the model.
   - The drafter costs about 1 GiB of VRAM per card. On 2 cards that leaves room for 15 chats of 262K at once instead
     of 16.

## How it works, in one paragraph

Each step the drafter proposes 7 tokens. The big model checks the anchor and the 7 in one 8-row pass and keeps the ones
it agrees with. So the answer is what the big model would have written anyway. We checked this: with greedy decoding,
the drafted and the plain server give the same tokens, one request at a time and 8 at once. On one card, all 18
answers in the proof are character-for-character identical with the drafter on and off. That held for greedy runs and
for temperature 0.6 runs with the same seed.

## Acceptance

![How the drafter is fed: at target layers 19, 23, 27, 31 and 35, tap 0 gives it the mean of the 4 residual streams after layer L, tap 1 gives it the input the next layer's attention reads. With tap 1 the big model keeps 77 / 63 / 58 % of guesses at draft positions 1 / 2 / 3 instead of 66 / 48 / 40 %, and 1 user on 2 cards goes from 305 to 386 tok/s](images/drafter-tap.png)

How often the big model keeps the drafter's guesses (a probe run over one fixed prompt set; the last column is the
served speed on 2 cards):

| Features given to the drafter | Tokens per check | Accepted at draft position 1 / 2 / 3 | Served, 1 user |
|---|---:|---|---:|
| `--drafter-feat-tap 0`: the mean of the 4 streams after layer L | 2.30 | 66 / 48 / 40 % | 305 tok/s |
| **`--drafter-feat-tap 1`: the input the next layer's attention reads** | **2.76** | **77 / 63 / 58 %** | **386 tok/s** |

With the full settings, the server reports these tokens per model step:
- 2 cards, Xenithium's bench: 4.04 for one user and 1.86 per stream at 16 users.
- 1 card, by prompt type: 5.1 for greedy code, 5.0 for maths, 4.6 for sampled code, 2.6-2.7 for chat and 1.8 for free
  prose.

How much the drafter helps depends on what the model writes. Code and maths are easy to guess; free prose is hard.

Acceptance is reported per drafter, never combined into one number that hides a zero-contribution drafter:
`/metrics` carries the model drafter's own series (`xenithium:drafter_steps_total`,
`xenithium:drafter_draft_tokens_total`, `xenithium:drafter_accepted_tokens_total`, plus the derived
`xenithium:drafter_accepted_length`, labelled with the drafter kind from `GET /v1/models`) beside lookup's
(`xenithium:lookup_steps_total`, `xenithium:lookup_draft_tokens_total`, `xenithium:lookup_accepted_tokens_total`).
The combined `vllm:spec_decode_*` totals stay for vLLM compatibility, but they are the two drafters together:
a lookup-only run shows `spec_decode_num_accepted_tokens_total` moving while `drafter_accepted_tokens_total` stays 0.

## Numbers with the drafter on and off

**One card** ([proof/PROOF.md](../proof/PROOF.md); raw stream logs in `proof/RAW/`). One user, 512-token answers,
thinking off, 3 runs per row:

| Prompt | Sampling | Drafter on (median) | Drafter off | Speed-up |
|---|---|---:|---:|---:|
| Chat question | temp 0.6 | 249 | 141 | 1.8x |
| Chat question | greedy | 267 | 143 | 1.9x |
| Code task | temp 0.6 | 377 | 141 | 2.7x |
| Code task | greedy | 426 | 143 | 3.0x |
| Maths / reasoning | temp 0.6 | 419 | 141 | 3.0x |
| Prose story | temp 0.6 | 186 | 141 | 1.3x |
| **All 18 runs** | | **322** | **141** | **2.3x** |

![Drafter on vs off on one Intel Arc Pro B70, temp 0.6 rows, tokens per second: chat 249 vs 141, code 377 vs 141, maths 419 vs 141, story 186 vs 141; median of all 18 runs 322 vs 141, same text either way](images/drafter-on-off.png)

The drafter-off server is the same build with `XEN_DRAFTER=0`, no drafter model, no prompt lookup (`XEN_LOOKUP=0`) and
no tap. Its launcher is `proof/RAW/launch-off.sh`.

**Two cards** (Xenithium's bench, mixed prompts, 600-800-token replies, thinking off, sampled). Each row adds one
change to the row above it:

| Setup | 1 user (tok/s) | 16 users, total (tok/s) |
|---|---:|---:|
| no drafter | 186 | 879 |
| the model's own MTP layer, best depth (2), instead of DFlash 2 | 285 | - |
| DFlash 2, `--drafter-feat-tap 0` | 305 | - |
| DFlash 2, `--drafter-feat-tap 1` | 386 | 929 |
| + check every draft token (`XEN_DRAFTER_CUT=0`) | 411-414 | 931-946 |
| + 32-row steps + bf16 partial sums between the cards | 439-443 | 1,122 |

The raw logs for the two-card rows are not in this repository; the one-card rows are.

## Test

`tests/data/qwen4/dflash2/config.json` is **not** RadixArk's file. It is a synthetic fixture we wrote. It holds only
the keys the loader reads, set to this drafter's sizes, plus the drafter config's neutral extra keys. The `dflash` gate
loads it first. To check your own download as well:

```bash
XENITHIUM_QWEN4_DFLASH2_DIR=~/models-src/Qwen4-35B-A3B-Dflash2 build/xenithium-test-dflash
```

The config check runs on the CPU. The rest of that gate needs a card.

## DSpine2 status (`v1.5.13` — host support delivered, device drafting off)

`Qwen4DSpine2DraftModel` (`tencent/Qwen4-35B-A3B-DSpine2-b8`, Apache-2.0) is **host-supported and verified**; the device-side draft
orchestration is **not landed yet**, so the server serves plain decode with the drafter attached.

**Delivered and verified:**

- Strict detection: `arch::dspine2::detect_dspine2_dir()` claims a directory only when its `config.json` declares
  `Qwen4DSpine2DraftModel`; `serve.cpp` routes such a `--drafter-model` to `Qwen38DSpine2` (never through DFlashOptions), and
  `GET /v1/models` reports `"drafter":"dspine2"`.
- `DSpine2Config` contract: the draft tensors load as the checkpoint holds them — BF16/F32, with `bridge.core_ids` I64 upstream
  (converted to I32). A `use_fp8_weights` key is informational only; there is no FP8 draft binding.
- Weight loader with named rejections: target-hidden mismatch, `block_size != 8`, bad tap/GDN layer maps and out-of-range
  bindings each fail with a message naming the offending value.
- Target QSA/GDN binding: the drafter reads the target's resident QSA caches and GDN state (zero draft KV ring).
- Host chain reference parity in `tests/test_dspine2_host.cpp`, including the real-pack contract test against the converted
  pack (`XEN_DSPINE2_REAL_PACK`).
- The real pack converts and verifies: `tencent/Qwen4-35B-A3B-DSpine2-b8` at revision
  `a548885901d0483d8ccf015593de2b10b2169a0d` (model.safetensors 1,122,088,024 bytes) passes
  `scripts/qwen4/convert_dspine2_pack.py` (181 upstream tensors → 179 converted) and `--verify-pack`.
- The server attaches the drafter and the banner states the draft state honestly: with device drafting off it prints
  `drafting: OFF (<named reason>)` next to the `DSpine2 zero-KV drafter` line.

**Not delivered:** device draft orchestration. The draft chain runs on the card and matches the CPU reference
(`tests/test_dspine2_gpu.cpp`), but it is not connected to the server's state yet: it reads the target's KV as flat BF16
where the server keeps pages (int8 by default), it reads slot 0's GDN state for every slot, and it runs on one card only.
The readiness flag stays off and decode runs plain until that is done. No acceptance-rate numbers exist yet — do not
expect spec-decode counters to move.

**Get it, convert, and serve:**

```bash
pipx install huggingface_hub     # the `hf` command, if you do not have it
hf download tencent/Qwen4-35B-A3B-DSpine2-b8 --revision a548885901d0483d8ccf015593de2b10b2169a0d \
  --local-dir ~/models-src/Qwen4-35B-A3B-DSpine2-b8
sha256sum ~/models-src/Qwen4-35B-A3B-DSpine2-b8/model.safetensors
# a2fce3be9c800aac4d8e429abcf5898e362614666bbd4d1337a045e5ee6b1af2

# convert to the B-Line pack (needs torch + safetensors in the Python env; self-test first,
# --cpp-verifier cross-checks with the host binary)
python3 scripts/qwen4/convert_dspine2_pack.py --self-test --cpp-verifier build/xenithium-test-dspine2-host
python3 scripts/qwen4/convert_dspine2_pack.py \
  --src ~/models-src/Qwen4-35B-A3B-DSpine2-b8 --dst ~/models-src/Qwen4-35B-A3B-DSpine2-b8-bline

# serve with the drafter attached (drafting stays OFF until the device chain lands)
build/xenithium-server --model <target> --drafter-model ~/models-src/Qwen4-35B-A3B-DSpine2-b8-bline
# or via scripts/start-server.sh: XEN_DRAFTER_MODEL=~/models-src/Qwen4-35B-A3B-DSpine2-b8-bline
```

Flags with no DSpine2 meaning are rejected, not ignored: `--drafter-tree` (DSpine2 verifies its eight-row block as a
chain — no draft trees), `--drafter-feat-tap` / `--drafter-feat-shift` (target taps come from the checkpoint's own config),
`--q38-drafter-int4` (draft matrices load as the checkpoint holds them), `--draft-vocab` (the tail scores with the
target's lm_head).

**Unsupported boundaries:** no training, no Apple Metal/MLX execution, no port beyond `qwen38`, Muse stays contract-level,
no draft trees (chain-only), no FP8 draft binding. Use **`DBlaze-V4`** or **`DFlash2`** if you need a drafting drafter
today.

## Known limits

- One or two cards only. Four cards would need the drafter's 2 kv heads replicated (see
  [qwen4-35b-a3b.md](qwen4-35b-a3b.md), known gaps).
- Measured with the revision above only.
- Licence: Apache-2.0 per RadixArk's page since 8 Dec 2026 (see the table at the top).
