# Tencent Hy4.1-Flash on B-Line (`v1.5.8`)

Native C++20/SYCL/ESIMD inference for **Tencent Hy4.1-Flash** (`42` layers, `512` routed experts top-16 + 1 shared expert, hybrid `12× DSA MLA + 30× SWA` attention, `4`-stream IHC residual highway, real **96-tensor Xe2 XMX Compressed Sparse Indexer**, and 4-layer zero-VRAM `HY41ENG1` `FP8` / `NF4_G32` Engram) across **`1×`, `2×`, `3×`, and `4×` Intel Arc Pro B70 / B65 (32 GB) & B60 (24 GB)** GPUs — plus automatic zero-OOM fit on **`16 GB Arc Pro B50`**, **`12 GB Arc B580`**, and **`64 GB` Intel Panther Lake (`Arc B390` iGPU)**.

All verified weights, RCO mixed-precision packs, zero-VRAM Engram tables, `DBlaze-V3` (`DFly2.1`-compatible) speculative drafters, and native `SigLIP2-So400m` AnyRes vision encoders live in a single unified Hugging Face repository:
**[`nxtlvltech/Tencent-Hy4.1-Flash-B-Line`](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line)** (with `SHA256SUMS`).

---

## What's New in `v1.5.8`

- **`324.7 tok/s` `4× B70` Peak (`3,735 PP`, `1M` NIAH `2,582 PP / 70.1 TG`) & `128.6 tok/s` `1× B70` Peak:** Direct-peer `TP=2/4` sharded `DBlaze-V3` (`0.14 GiB/card` on `4×`, `0.24 GiB/card` on `2×` — up to **`4.5×` smaller**!), Stage-1 128-GRF Xe2 XMX ring attention, Wire v2 + INT8-BCS AllReduce, `hy41.xrc` LPT load balancing, `M=4/8` XMX INT4 MoE (`94.7%` B70 read ceiling), and `kHy41DefaultPrefillChunk = 2048` (`swa_ring_cap = 1568`, `-270 MiB` SWA KV @ `slots=8`, **`3.18×` faster `1× B70`** and **`8.05–8.58×` faster `12–16 GB`** zero-flag cold prefill out of the box).
- **Zero-`oneDNN` Native Xe2 XMX + FlashAttention GPU Vision (`--vision 1` + `graphs=1`):** `Hy41VisionEncoder` now runs 100% native ESIMD Xe2 XMX BF16 DPAS GEMM + FlashAttention (`0` `oneDNN` calls, `0 B` spills, `cos 0.99955–0.99993`), running **both `Vision-Hy41` (`0.39 s` OCR on `4× B70`, `0.51 s` on `2× B70`) and `Vision-SigLIP2-Q8` (`0.38 s` OCR) live under Level Zero v2 `graphs=1`** (or `0.00 GiB` VRAM via `--vision-cpu 1`).
- **3-Way Never-OOM Guard (`@x0ffsec`) + Auto-`pread` on `<= 64 GB` Hosts:** Caps `HybridRowGraphs` at `<= 8` decode-only buckets (`!is_prefill`, `rows == 1` prioritized, exception-safe direct fallback), auto-selects `pread` + `256 MiB` 2-way `EngramRowCache` on `<= 64 GB` RAM hosts, and reserves `1.20–1.45 GiB` `TP=1` L0-v2 graph/display headroom.
- **Intel NEO `TP=4` `EBADF` Loader Fix (`15/15` Boots) + Background `Engram` Pre-Warming (`+14.0%` Cold Turn 1):** Fixed `64 MiB` reusable pinned upload buffer + `fd >= 256` isolation + shared open-once `Hy41ShardFdCache`, plus `0.00 s`-boot-stall background `MADV_POPULATE_READ` Engram pre-warming (`5.06–5.79 GiB/s` on high-RAM `mmap` hosts).
- **Opt-In Residual-Safe `NVFP4-g16` Dense Trunk (`Recipe A3` / `nvfp4_clean`, `37/44` Quality):** Frees `1.5 GiB` dense-trunk VRAM inside the default `1.45 GiB` display-safe reserve to deliver **`128.6 tok/s` peak (`80.9 / 78.6` unseen, `72.3` `32K` TG) on `1× B70`** and **`41.2 / 34.5 tok/s` `ZE-8` (`T=1.0`) on `16 GB B50` / `12 GB B580`**.

---

## Unified Hub Subfolders & Hardware Matrix

Download **only** the subfolder matching your GPUs (automatically selected by `scripts/bline-ctl.sh setup` or `scripts/bline-ctl.sh models install hy41-flash --tier auto`):

| Subfolder | Size | V2 KL / Quality | Target Hardware | Memory Layout |
|---|---:|---|---|---|
| `INT4-Main/` | `80.53 GiB` | **`KL 0.00000`** (`100%` top-1) | **4× Arc Pro B70 / B65 (128 GB)** (or `1×–3×` Hybrid w/ `>= 64 GiB` RAM) | `100%` pure VRAM on `4× B70` (`20.09 GiB/card` wt + `0.14 GiB/card` sharded `DBlaze`, `4.70 GiB` @ `1M` KV) |
| `3xB70-96GB-IQ3S-Flagship/` | `71.15 GiB` | **`KL 0.01240`** (`-40.5%` RCO) | **3× Arc Pro B70 (96 GB)** or **4× Arc Pro B60 (96 GB)** | `100%` pure VRAM (`23.72 GiB/card` wt + `0.45 GiB` `DBlaze`, `0` cold RAM) |
| `2xB70-64GB-IQ2S-Mix/` | `57.56 GiB` | **`KL 0.04781`** (`-24.0%` RCO) | **2× Arc Pro B70 / B65 (64 GB)** | `100%` pure VRAM (`27.89 GiB/card` wt + `0.24 GiB/card` sharded `DBlaze`, `256/256` experts/card, `0` cold RAM) |
| `2xB60-48GB-IQ2XXS-Mix/` | `45.98 GiB` | **`38/44` (`86.4%`)** | **1× B70/B65**, **2× B60/B70**, **1× B50 (16 GB)**, **1× B580 (12 GB)**, **64 GB Panther Lake** | `100%` pure VRAM on `2× B60` (`22.10 GiB/card` @ `32K`) & `4× B70` (`11.45 GiB/card`); W-TinyLFU Hybrid on `1×` GPU; unified-memory auto-fit on `64 GB` Panther Lake |
| `Engram-FP8/` | `61.47 GiB` | Bit-exact `HY41ENG1` | **Recommended (`> 64 GB` RAM `mmap` or any host via NVMe `pread`)** | **`0.000 GiB` GPU VRAM** (`L1, L11, L21, L31` factual lookup tables) |
| `Engram-NF4-G32/` | `33.19 GiB` | `cos 0.9962` (`-46%` size) | **Compact `64 GB` RAM desktops & Panther Lake laptops** | **`0.000 GiB` GPU VRAM** (`-28.3 GiB` disk/RAM vs `Engram-FP8`) |
| `DBlaze-V3/` *(+ legacy `DFly2.1/`)* | `1.19 GiB` | Lossless speculative verify | **Recommended Drafter (`1×–4×` GPUs)** | **`0.14 GiB/card` (`TP=4`)**, **`0.24 GiB/card` (`TP=2`)**, **`0.45 GiB` (`TP=1/3`)** w/ shared `Q8` `lm_head` |
| `Vision-Hy41/` *(+ legacy `Vision-SigLIP2-Q8/`)* | `0.87 GiB` | Lossless BF16 (`cos 0.9999`) | **Recommended Multimodal AnyRes & OCR Encoder** | `0.83 GiB` (`BF16`) / `0.59 GiB` (`Q8`) GPU Xe2 XMX (`graphs=1`) or **`0.000 GiB` VRAM** via `--vision-cpu 1` |

---

## Verified `v1.5.8` Bare-Metal Performance (`FAULT_DELTA = 0`)

All numbers measured on Intel Arc Pro hardware with NEO `26.44.40734.8`, zero tuning env vars (except the opt-in `nvfp4_clean` rows), full vocabulary, `--prefix-cache 0 --lookup 0 --copy-lookup 0` on unseen/cold benchmarks, and `V3-Stage2-ConfCal-FINAL` (`DBlaze-V3` `ZE-8`, `depth=5`, `cut=0.05`):

| Hardware & Pack | Weights + `DBlaze` VRAM/Card | Plain (`T=0 / T=1.0`) | `DBlaze-V3 ZE-8` Unseen (`T=0 / T=1.0`) | Warm 5-Turn (`Session / Peak`) | Cold Prefill (`cached=0`, `100% NIAH PASS`), Long-Ctx & Concurrency |
|---|---|---|---|---|---|
| **4× Arc Pro B70 (`INT4-Main`, `KL=0`)** | `20.09G + 0.14G` (`100%` VRAM) | **`97.5` / `96.0 tok/s`** | **`190.3` / `186.0 tok/s`** (`252.3` pk) | **`227.3 / 324.7 tok/s` (`T=0`)** · **`202.8 / 318.6` (`T=1.0`)** | **`3,591–3,735`** `4K` · **`3,525`** `13K` (`134.1` TG) · **`3,350–3,365`** `128K` (`95.7–113.6` TG) · **`512K`: `2,919 PP / 84.1 TG`** · **`900K` (`1M` ctx): `2,582 PP / 70.1 TG`** · `0.38–0.39 s` Dual GPU Vision (`graphs=1`) |
| **4× Arc Pro B70 (`2xB60-48GB-IQ2XXS-Mix`)** | `11.45G + 0.14G` (`100%` VRAM) | **`103.7` / `104.0 tok/s`** (`9.61 ms`) | **`200.8` (`296.9` pk) / `187.8 tok/s`** | `196.3` / `250.3 tok/s` (`T=0`) | **`3,430`** `4K` (`138.2` TG) · **`3,237`** `32K` · **`3,141`** `128K` (`115.3` TG) · **`C=8` `367.8 tok/s`** (`56.6/user`) |
| **3× Arc Pro B70 (`3xB70-96GB-IQ3S-Flagship`)** | `23.72G + 0.45G` (`100%` VRAM) | **`78.5` / `77.3 tok/s`** | **`145.9–151.6` / `139.5–141.3 tok/s`** (`229.6` pk) | **`161.6–168.8 / 231.4 tok/s`** | **`2,388`** `4K` (`100.7` TG) · **`1,972`** `128K` · **`C=8` `258.2 tok/s`** (`38.8/user`) |
| **2× Arc Pro B70 (`2xB60-48GB-IQ2XXS-Mix`)** | `22.10G + 0.24G` (`100%` VRAM) | `70.1` / `69.5 tok/s` | **`146.6` (`201.6` pk) / `145.5 tok/s`** | **`162.8 / 234.7 tok/s` (`T=0`)** | **`2,501–2,618`** `4K` (`99.4` TG) · `0.51 s` GPU XMX Vision OCR (`graphs=1`) |
| **2× Arc Pro B70 (`2xB70-64GB-IQ2S-Mix`)** | `27.89G + 0.24G` (`256/256` VRAM) | `48.3 tok/s` | **`135.9` (`174.4` pk) / `132.4 tok/s`** (`190.2` pk) | **`157.5 / 216.9 tok/s` (`T=0`)** · **`142.2 / 182.5` (`T=1.0`)** | **`2,236`** `4K` · **`2,208`** `32K` · **`2,131`** `128K` · **`C=4` `151.0 tok/s`** (`48.4/user`, `0` OOM) |
| **2× Arc Pro B60 48 GB (`2xB60-48GB-IQ2XXS-Mix`)** | `22.10G + 0.24G` (`256/256` @ `32K`) | **`73.8` / `73.5 tok/s`** | **`150.9` (`220.3` pk) / `142.2 tok/s`** | **`156.1 / 209.9 tok/s` (`T=0`)** · `137.3` (`T=1.0`) | **`2,583`** `4K` (`94.1` TG) · **`2,470`** `32K` (`93.8` TG) · **`2,415`** `128K` (`62.5` TG) · **`C=4` `158.8` (`32K`) / `208.5 tok/s` (`16K`)** |
| **1× Arc Pro B70 / B65 (`IQ2_XXS-Mix`, Zero-Flag `q8`)** | `27.50G` (`291/512`, `1.45G` rsv) | `40.6` / `39.8 tok/s` | **`75.9` / `73.3 tok/s`** (`113.8` pk) | **`84.3 / 121.1 tok/s`** (`113.1` pk `--hot 310`) | **`1,108–1,152`** `4K–128K` zero-flag `2048`-chunk PP (**`3.18×`**, **`1,200.4`** `--hot 310`) · `67.0` `32K` TG · **`1M` NIAH `710 PP / 51.1 TG`** |
| **1× Arc Pro B70 (`IQ2_XXS-Mix`, `nvfp4_clean` `A3`)** | `27.36G` (`307/512`, `1.45G` rsv) | `41.7` / `40.5 tok/s` | **`80.9` (`114.7` pk) / `78.6 tok/s`** (`113.0` pk) | **`88.8 / 128.6 tok/s` (`T=0`)** · **`78.2` (`T=1.0`, `28.8 ms`)** | `1,018–1,076` `4K–32K` PP · **`72.3` `32K` TG / `62.9` `128K` TG** · **`37/44 (84.1%)`** (`12/12` MBPP+, `8/8` Tool, `0` OOM) |
| **16 GB B50 & 12 GB B580 (`q8` & `nvfp4_clean`)** | `10.9–11.5G` (`B50`) · `7.1–7.8G` (`B580`) | `B50`: `33.8` · `B580`: `33.0` (`4K` TG) | `nvfp4_clean` `ZE-8` `T=1.0`: **`41.2` (`B50`) / `34.5 tok/s` (`B580`)** (`39.3 / 30.2` `T=0`) | `q8` `ZE-8` `T=1.0`: `37.6` (`B50`) / `29.1` (`B580`) | Zero-flag `2048`-chunk `4K` Cold PP: **`682.5 tok/s` (`8.05×` `B50`) / `643.2 tok/s` (`8.58×` `B580`)**, `0` OOM, `100%` NIAH PASS |

---

## Install & Run

### 1. Interactive First-Launch Setup Wizard or Guided CLI Install

```bash
# Option A — Guided First-Launch Setup Wizard (Linux, Docker & Windows 11 WSL2)
scripts/bline-ctl.sh setup

# Option B — Direct one-command model download (auto-picks GPU pack + recommended add-ons)
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --dry-run
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --yes

# On 64 GB RAM desktops / 64 GB Panther Lake laptops (compact 33.2 GiB NF4 Engram):
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram-nf4,drafter,vision --yes
```

### 2. Zero-Flag `bline-server` Launch Examples

```bash
# 4x Arc Pro B70 (128 GB) — official lossless INT4-Main + 0.14 GiB/card sharded DBlaze-V3 + GPU XMX Vision (up to 1M ctx)
ZE_AFFINITY_MASK=0,1,2,3 build/bline-server \
  --model ~/models/hy41-flash/INT4-Main \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DBlaze-V3 \
  --vision-model ~/models/hy41-flash/Vision-Hy41 \
  --tp 4 --kv int4-swa8 --context 262144 --graphs 1

# 3x Arc Pro B70 (96 GB) — pure-VRAM IQ3_S+INT4 Flagship (145.9-151.6 unseen / 231.4 peak tok/s, 2,388 4K PP)
ZE_AFFINITY_MASK=0,1,2 build/bline-server \
  --model ~/models/hy41-flash/3xB70-96GB-IQ3S-Flagship \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DBlaze-V3 \
  --vision-model ~/models/hy41-flash/Vision-Hy41 \
  --tp 3 --kv int4-swa8 --context 262144 --graphs 1

# 2x Arc Pro B70 (64 GB) or 2x Arc Pro B60 (48 GB) — pure-VRAM IQ2_XXS-Mix + 0.24 GiB/card sharded DBlaze-V3
ZE_AFFINITY_MASK=0,1 build/bline-server \
  --model ~/models/hy41-flash/2xB60-48GB-IQ2XXS-Mix \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DBlaze-V3 \
  --vision-model ~/models/hy41-flash/Vision-Hy41 \
  --tp 2 --kv int4-swa8 --context 135168 --graphs 1

# 2x Arc Pro B70 (64 GB) — maximum-precision 2-card pure-VRAM IQ2_S+IQ3_S Mix (135.9 unseen / 216.9 peak tok/s)
ZE_AFFINITY_MASK=0,1 build/bline-server \
  --model ~/models/hy41-flash/2xB70-64GB-IQ2S-Mix \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DBlaze-V3 \
  --vision-model ~/models/hy41-flash/Vision-Hy41 \
  --tp 2 --kv int4-swa8 --context 135168 --graphs 1

# 1x Arc Pro B70 / B65 (32 GB) — zero-flag 2048-chunk BCS prefill (1,108-1,152 PP); auto-pread on <= 64 GB RAM!
build/bline-server \
  --model ~/models/hy41-flash/2xB60-48GB-IQ2XXS-Mix \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DBlaze-V3 \
  --vision-model ~/models/hy41-flash/Vision-Hy41 \
  --tp 1 --kv int4-swa8 --context 135168 --graphs 1

# 1x B70 (128.6 tok/s peak!) / 16 GB B50 (41.2 tok/s) / 12 GB B580 (34.5 tok/s) — opt-in NVFP4-g16 Recipe A3
XEN_HY41_DENSE_QUANT=nvfp4_clean XEN_HY41_ENGRAM_BACKEND=pread build/bline-server \
  --model ~/models/hy41-flash/2xB60-48GB-IQ2XXS-Mix \
  --engram-tables ~/models/hy41-flash/Engram-NF4-G32 \
  --drafter-model ~/models/hy41-flash/DBlaze-V3 \
  --tp 1 --kv int4-swa8 --context 32768 --graphs 1
```

---

## Engram Storage Backends (`0.000 GiB` VRAM) & Never-OOM Protection

- **Automatic Host-RAM Guard (`v1.5.8`):** Before opening Engram tables, B-Line probes total shard bytes against available host RAM.
  - On **`>= 96–128 GB` RAM hosts**, `mmap` is used automatically alongside a non-blocking post-boot `MADV_POPULATE_READ` background pre-warmer (`0.00 s` boot stall, `5.06–5.79 GiB/s`, `+14.0%` faster cold Turn 1).
  - On **`<= 64 GB` RAM hosts**, B-Line automatically switches to direct NVMe `pread` (`XEN_HY41_ENGRAM_BACKEND=pread`) backed by a **`256 MiB` 2-way SplitMix64 `EngramRowCache`** (`0 B` VRAM), preventing host page-cache + pinned cold-expert RAM collisions even across 40,000+ decode steps.
- **Explicit Override:** Force `XEN_HY41_ENGRAM_BACKEND=pread` on any machine to keep Engram host-RAM usage at `256 MiB`, or `XEN_HY41_ENGRAM_BACKEND=mmap` when pinning tables in page cache.

---

## License & Attribution

- **Model Weights:** Derived from `tencent/Hy4.1-flash-INT4` and distributed under the **Tencent Hy License, Version 1.0** (derived from Apache-2.0 with Section 10 MaaS commercial terms).
- **Inference Engine:** B-Line, built on Niluthon's Xenithium (Apache-2.0; see repository `LICENSE` and `NOTICE`).
