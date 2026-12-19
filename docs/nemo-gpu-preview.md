# NemoChonk on the Arc GPUs — GPU preview

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on a **pair of Intel Arc Pro B60 or B70** cards, served by B-Line's
engine with the XMX/DPAS kernels. This is the GPU preview that follows [nemo-cpu-preview.md](nemo-cpu-preview.md): the
same model, with the experts, the Gated Delta Net, the MQA attention and the projections running on the cards.

The GPU implementation is the community port by **TanWeiXuan** (`nemochonk-b60`, a branch of B-Line based on v1.1.3,
88 commits) with measurements on 2x B70 by **deriknel**. We merged it onto `main` (build option
`XENITHIUM_NEMOCHONK`, off by default), fixed the two merge/device issues listed below, and measured it on our own
2x B70 pair. See the [setup and test guide](../scripts/nemochonk/README.md) and
[B60 results](../scripts/nemochonk/RESULTS.md).

## Requirements

- Linux, the Intel oneAPI/SYCL toolchain (`icpx`) with OpenMP, OpenSSL development headers, and a host with room for
  the model files and the host staging buffers.
- **Two matching cards** — two Arc Pro B60 (24 GB) or two Arc Pro B70 (32 GB). The all-28-blocks layout needs B70s
  (14 expert blocks per card, ~27.3 GiB of 31.85 GiB used at 32K); the 20-block mixed layout runs on B60s or B70s
  (8 expert blocks stay on the CPU). The optional [24-block layout](../scripts/nemochonk/README.md#optional-12-expert-blocks-per-b60)
  leaves four expert blocks on the CPU. It requires an additional conversion step.
- **Driver**: compute-runtime 26.44.40734.8 (NEO 1.18, IGC 2.43.9). The system NEO 1.14.37020 reports the card by PCI
  id only and fails device allocations past ~21 GiB (`std::bad_alloc` with all 28 blocks); the newer runtime reports
  `Intel(R) Arc(TM) Pro B70 Graphics global=31.89 GiB max_alloc=31.25 GiB`. On octo the c840-kit runtime under
  `~/neo-26.44*` was used.
- About 60 GiB free for the checkpoint + the bake (+12.4 GiB for the all-28 layout), and a filesystem supporting sparse
  files.
- One text slot. The GPU server renders chat prompts and parses tool calls. The client executes any requested tools.
  The standalone [CPU preview](nemo-cpu-preview.md) takes plain text.

## 1. Get the checkpoint

The checkpoint is the community's pinned INT4-g128 conversion of Mistral's release (`nemo-nano-b60-int4-v1`):
tokenizer, metadata, all 40 signed INT4 stacks, the other text weights and the Mistral 5 licence.

```bash
export MODEL="$HOME/models/nemo-b60-v1"
python3 scripts/nemochonk/download.py "$MODEL"      # 53.13 GiB, pinned manifest; resumable
python3 scripts/nemochonk/download.py "$MODEL" --verify-only
```

The original `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint can also be used — `scripts/nemochonk/prepare.py`
converts it (see `scripts/nemochonk/README.md`).

### All 28 expert blocks on the two cards (B70)

The mixed download already puts 10 expert blocks per card; the remaining 8 are built into 16 signed INT4 stacks:

```bash
export ALL="$HOME/models/nemo-b70-int4"
OMP_NUM_THREADS=8 python3 scripts/nemochonk/bake_b70.py "$MODEL" "$ALL"   # +12.375 GiB, ~1 min
```

## 2. Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target xenithium-server xenithium-nemochonk xenithium-test-nemochonk-host -j4
```

`XENITHIUM_NEMOCHONK` is off by default; the `nemo` arch (CPU preview) and everything else are unchanged.

## 3. Run

Check the memory plan first (host-only, `--plan`): it prints `vram_used_gib`, the per-card numbers and the free
headroom. For the all-28 layout at 32K, FP16 KV: 27.291 GiB of 31.850 GiB used. Use the same `ONEAPI_DEVICE_SELECTOR`
that exposes the two cards to the process (e.g. `ONEAPI_DEVICE_SELECTOR=level_zero:0,1`).

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:0,1 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
build/xenithium-server --host 127.0.0.1 --port 19184 --served-model-name nemochonk-native \
  --model "$ALL" --slots 1 --context 32768 --kv fp16 --drafter 0 --graphs 0 \
  --prefix-cache-gib 1 --prefill-chunk 128 --warmup 1 --threads 8 --temperature 0
```

Add `--plan` to that command for the estimate. The offline runner takes the same model:
`XEN_NEMO_INT8=1 build/xenithium-nemochonk "$ALL" 32768 jobs/b70.jobs results-base` (jobs and the lookup grader are
in `scripts/nemochonk/`).

Useful flags: `--kv int8-v4` (or `XEN_NEMO_KV=int8-v4`) compresses the target and native MTP attention; `XEN_NEMO_INT8=1`
is a separate, quality-changing experiment (INT8 dense projections); `--mtp "$MTP" --mtp-depth 2 --lookup 0` enables the
native MTP with the prepared sidecar (`scripts/nemochonk/prepare_mtp.py`); `XEN_NEMO_EVENTS=1` with `--graphs 0` prints
the `NemoChonk kernel` lines used to confirm the DPAS/XMX kernels; `--context` accepts up to 262,144.

## Measured on 2x Arc Pro B70 (octo, 19 Dec 2026)

All 28 expert blocks on the cards, 14 per card; one sequence; medium host load (shared machine).

| dense | 512+64 prefill / decode | 4096+128 | 7680 | 32256+512 |
|---|---|---|---|---|
| BF16 | 904.9 / 46.2 tok/s | 774.1 / 44.4 | 752.6 / 43.7 | 714.4 / 42.2 |
| INT8 (`XEN_NEMO_INT8=1`) | **998.7 / 66.1 tok/s** | 837.8 / 62.5 | 810.9 / 62.5 | 762.0 / 58.7 |

Lookups: 3/3 keys at 7,680 and 32,256 tokens (and 65K / 130K / 250K on the community's B70 pair). The 20-block mixed
layout (8 expert blocks on the CPU) measured 42 / 18.6 tok/s on our loaded host — keep the experts on the cards.

Correctness: `nemochonk-host`, `nemochonk-gdp`, `nemochonk-kv`, `nemochonk-mtp` pass; `nemochonk-experts` on the real
all-28 weights passes (expert activation relative L2 0.0058); `nemochonk-prefix` passes with the MTP sidecar
(depth 1/2/3, 79 s); the community's BF16 path reproduced 12 saved sequences and 10 teacher-forced logit files from
the native baseline; `model` and `tokenizer` tests pass. Perplexity vs a separate MXFP4 GGUF runner (an approximate
reference): +1.50 % / +2.02 % BF16 and +2.45 % / +1.65 % INT8 on 89 code / 99 prose tokens.

## Limits and notes

- **Two cards only** in this preview (no 1-card, no 4-card/EP4 path yet); `XENITHIUM_NEMOCHONK` is off by default.
- The checkpoint is the community's INT4-g128 conversion (`nemo-nano-b60-int4-v1`), not an official Mistral pack;
  the original MXFP4 checkpoint also runs through `scripts/nemochonk/prepare.py`.
- MTP: native MTP works (sidecar from the same checkpoint; `--mtp ... --mtp-depth 2 --lookup 0`); on our pair the
  combination `XEN_NEMO_TP_HEAD=1` + `XEN_NEMO_MTP_GPU=1` was ~200x slow — leave `XEN_NEMO_TP_HEAD` off (MTP with
  `int8-v4` without TP_HEAD passed the prefix test).
- Two device/merge fixes are in this branch: the paired-card check accepts the PCI ids `0xe223` (B70) / `0xe211`
  (B60) so it works with runtimes that report the card by PCI id; and the two `tekken` tokenizer flags added by the
  CPU preview and the community branch were disambiguated (`o200k` for the GPT-4o word pattern).
- Licence: **Mistral 5 Ecosystem Open-Weight License** (weights not re-hosted here; the download keeps the licence),
  text-only forward is our own; see `NOTICE` and `scripts/nemochonk/README.md`. B-Line is our modified fork of
  Niluthon's Xenithium.

Next: Muse-Glimmer on the GPUs; the 4-card / EP4 layout and our 1.75-bit pack on the GPU; an official release once
the remaining checks land.
