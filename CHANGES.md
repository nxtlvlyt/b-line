# CHANGES

This branch is an unofficial, modified copy of [Xenithium](https://github.com/Niluthon/Xenithium) by Niluthon
(Apache-2.0), based on upstream commit `ab8e45b8573b8d1155edec48ec83b89f03974639` (3 December 2026; rebased from
`8cabdb1e` of 2 December 2026). It adds Qwen4-35B-A3B support and a set of serving changes made while running Xenithium
on Intel Arc Pro B70 cards. `git diff ab8e45b8573b8d1155edec48ec83b89f03974639` shows every change; each changed
upstream file also carries a short notice saying so (Apache-2.0, section 4(b)). Nothing here has been contributed
upstream or is endorsed by Niluthon.

New options are off by default. What applies by default: the Qwen4 behaviour (it only exists for Qwen4 folders:
renderer, span-by-span tokenization, the tokenizer-compat fallback, the markup decode rule, M-RoPE positions for image
rows), the reasoning-field rules
(`"off"`, JSON `false` and `enable_thinking=false` mean no thinking), the uncompressed peer mailboxes
(`XEN_UNCOMPRESSED=peer`), and bug fixes (the spill restore position, the reasoning block handed to the engine). Host
tests (`ctest -L host`, CPU only) cover the items below, except where noted under Tests; the GPU gates were extended
for the new shapes. The flags are listed here and in `xenithium-server --help`; `docs/server-env.md` covers the
settings `scripts/start-server.sh` reads (new: `XEN_PLE_RESIDENT`, `XEN_KV_FP4_QAT`, `XEN_UNCOMPRESSED`,
`XEN_OTHER_SERVER_OK`, `XEN_OTHER_CONTAINERS_OK`). Other new settings are passed as extra arguments or environment
variables.

## Unreleased

- The opt-in `XEN_MAX_OUTPUT_TOKENS` / `--max-output-tokens` setting caps generated tokens, including reasoning, for Chat Completions, Responses and Completions. The launcher exposes it as **Max output**. `0` disables the cap.

## rc7 (Dec 2026, Eastern, unreleased): prebuilt engine path, native downloader with import-local, community rows

Nothing below changes what the server answers. Defaults: step 3 uses the prebuilt engine when the pin matches your machine (`rc7-pin`: the engine built from the tag `bline-rc7`, asset `bline-engine-v0.7.0-rc7-linux-x86_64-bmg-neo26.44.tar.gz`, sha256 `71d8f9c7ada9be7f8659c7226a4a5933d7d3e5a6a6e1046043cff023c4c9d3f2`) and compiles otherwise; the model download is still the Hugging Face tool.

New:

- Prebuilt engine (`docs/install.md` "Prebuilt engine", `docs/releasing.md`): a reproducible packer (`scripts/b70/build-release.sh`: fixed modes and umask, `SOURCE_DATE_EPOCH`, files list equal to the manifest, a dry run that builds nothing; `dist/` is git-ignored), a pinned manifest (`scripts/data/engine-release.json`) with 64-hex sha256 validation, and `scripts/bline-engine-fetch.py` (https only, size-capped, sanitised tarball name, safe extraction, sha256 of the tarball and of every file, atomic swap). `install.sh` step 3 uses the prebuilt engine when the pin matches this machine (NEO compute runtime and oneAPI versions, CPU, kernel, glibc, GPU), else compiles; `--build-from-source` forces the compile. `bline-update.py` already knew this path and now finds a working fetcher.
- `scripts/bline-fetch.py` and `scripts/data/mirrors.json`: downloads with progress and ETA, resume, mirror fallback, sha256 per file and git-LFS pointer refusal; `import-local` reuses model files already on disk with a mandatory size pre-filter before any hashing (a sizes list ships for the 4-bit model). `install.sh --downloader native`, `--import-dir DIR`, `--mirror NAME`, also passed on by `bline-ctl.sh models install`.
- Docs: the community results of issue #9 (HP Z6 G4, 2 x B70: rc2, rc3, rc4 on int8 and rc3 on int4, quality 100 % in 10 runs, needles at 32k / 128k / 250k, PCIe Gen3 x16) in the cookbook; `docs/fast-preset.md` now says the preset was measured safe for everyday questions on Qwen4 only and costs accuracy on Qwen3.8 (248 right against 263; math -12, everyday -3).
- Tests: `tests/install/test-prebuilt.py`, `tests/install/test-fetch.py` and two new sections of `test-install.sh`, all on fake servers on 127.0.0.1.

## rc6 (Dec 2026, Eastern): opt-in fast preset, install fixes, 32 GB and chipset-slot fixes, troubleshooting page

With the preset off (the default) rc6 gives the same answers as rc5 on the cards (smoke: greedy items and the thinking-budget cases identical). Nothing below is on unless said.

New:

- Opt-in "fast" preset: `"preset": "fast"` on a chat request, or `XEN_PRESET_DEFAULT=fast` / `--preset-default fast` for the server. It halves the thinking budget in force and puts a short voice text in front. Never on a tool turn, never over a request's own system or developer message (unless the request sends `"preset_with_system": true`). Off by default. Measured numbers and the math loss are in `docs/fast-preset.md`. The voice text is the `/caveman` skill of Julius Brussee (Apache-2.0; NOTICE).
- `docs/troubleshooting.md`, linked from the README and `docs/install.md`.
- Community results for issue #6 (B60 24 GB, 2x B70) and issue #11 (2x B65, 32 GB desktop) in the cookbook, credited to the testers.

Fixes:

- `install-deps.sh` keeps a newer installed GPU runtime instead of pinning it down to the lock; fetching locked packages is bounded (`XEN_DEPS_FETCH_BUDGET`, default 120 s) and then names Intel's apt route; `--allow-downgrade` (`XEN_DEPS_DOWNGRADE=1`) replaces it on purpose (ufaf0052, #6).
- `install.sh`: the optional ASPM and clock steps say what they need when the write is refused (ufaf0052, #6). The low-RAM choice now comes before the RAM check, and a failing RAM check in `--dry-run` is a warning (dzbodula, #11).
- `check-pcie-topo.py`: a chipset-attached card gets no peer recommendation, with what to try instead (deriknel, #12). Docs explain the x1 reading in `lspci`.
- Host-staged two-card mode (`XEN_P2P_MODE=host` with `XEN_PF_SEL_OWNER_TP2=1`): the selection flag lines were built for four cards only, so the first long prompt on two cards threw. Fixed, host-tested, not yet run on two cards (deriknel, #12).
- A peer mailbox that cannot be made resident now names the two cards and their link and says what to try (deriknel, #12).
- Server start-up names a missing drafter folder, a missing `config.json`, or a config with no block drafter (deriknel, PR #13).

## rc5 (9 Dec 2026, Eastern): web chat page, model picker, safe updates, low-RAM and kernel guards

On the cards rc5 gives the same answers as rc4 (card smoke: 20 of 20 greedy answers identical, thinking-budget cases identical).

New:

- Web chat and status page at `/ui` (localhost; the router serves it with several copies, `scripts/bline-ui.py` with one; `--ui-port`, `--no-ui`): key gate, streaming chat with a collapsible thinking block, per-copy status, copyable setup snippets.
- Model picker with a fit check: `scripts/bline-ctl.sh models list|info|install` and a Models tab in the web page; 9-entry catalog checked against the README and docs (`check-catalog`). A 24 GB Arc Pro B60 is offered Qwen4 int4 (int8 still needs 32 GB per card).
- Safe updates: `scripts/bline-ctl.sh update` (stage, smoke test, swap, roll back on any failure after the swap; `--check`, `--dry-run`, `--from-tarball`), `check-settings` and `reset-settings` (backs up first).

Fixes and checks:

- Kernel guard for `XEN_UNCOMPRESSED=all` on Linux older than 7.2: the engine, `scripts/start-server.sh` and the installer warn and use `peer` (override `XEN_UNCOMPRESSED_ALL_OLD_KERNEL=1`). Finding and fix by bodogfoo (commit `ced688b`, issue #15); host test `kernel-guard-host`.
- Installer picks the low-RAM settings (`XEN_PLE_RESIDENT=0`, `XEN_PREFIX_CACHE_GIB=3`) on a host under 40 GiB of RAM, prints what it chose, `--low-ram auto|on|off`. From dzbodula (#11) and deriknel (#12).
- Docs: "Building from source" (`--build-from-source`, the container route, `install-deps.sh` warning, the `reasoning` field and `max_tokens`) for ufaf0052's B60 report (#6); the low-RAM note now says the installer does it.
- PCIe link check in `check-pcie-topo.py` (slot width of x16 cards, chipset-attached cards), run by `start-server.sh` as a warning only (`XEN_TOPO_CHECK=0` to skip). Prompted by the r/IntelArcPro 2x B70 x8/x8 report and deriknel (#12).
- Router: the copy's slot is given back before the client gets the last bytes of an answer (the "40 requests at once" test flaked because a fast client could still see the slot in use).
- rc4 host-test fixes: `launch` (XEN_W8_ONE_CARD in the launcher schema, as proposed by Archmonger in #8; the two ranking checks no longer depend on a built server) and `thinking-budget-host` (the close's room counts the block's end token; no drafts after the engine's close; two stale checks).
- Thinking budget: the close's room counts the block's end token and no drafts are built on the engine's close; output unchanged (card smoke identical to rc4).
- Launcher schema: `launch` test fixes as above; the router and install tests now use their own free ports.

## rc4 (8 Dec 2026, Eastern): picks from upstream Xenithium v0.1.0, tool-call fixes, small cards

Picked from Niluthon's Xenithium `v0.1.0` (tag `b088533`) with `git cherry-pick -x`, original author and message kept; the
upstream commit is named in each message. Not picked: the web console and Docker, upstream's own Qwen4 port, 128-row steps,
the settings catalog (every catalog hunk was dropped or redone as an environment variable or flag).

- Decode kernels sized to the card's thread slots, with the launch profile they need (`--launch-profile auto|b70|b65|b60|b50`, `XEN_LAUNCH_PROFILE`) and the Arc Pro B50 card row: `7bbed59`, `57c7a69`, `9e15572`, `59eb354`, `5dc4621`.
  Same bits on a B70 by construction (a B70's profile is pinned by a compile-time check); the gain is on cards with fewer cores' slots, not on a B70.
- Chat parser: `854dd06`, a tool call inside the thinking block ends the reasoning when the request has tools.
- Robustness: row reader without readahead, retried reads and slow-gather logs (`2499685`), `--ple-dir` (`e7e98c5`, `eb54fe3`), SSE keep-alive comments while a
  stream is silent (`ca048f1`, `--sse-keepalive-ms`, default 5000, `0` = off; comment lines only), deep-lookup crash fix (`6925105`).
- Off by default here (upstream has them on): the decode attention on the fa body for long chains and wide trees (`f5b7491`, `6a6109e`; B-Line `XEN_ATTN_DEC_FA=1`,
  re-implemented gates and test from `1587462` / `d5a3230`), deep lookup for copying requests (`4023042`; B-Line `XEN_LOOKUP_DEEP=1`).
- Qwen4 prefill attention on integer XMX (`5f0152f` ... `422129d`, 11 commits), off by default: `XEN_QSA_PF_XMX=1|2|3`. On our two-card test mode 2 read 3-5 % slower
  at 6K and 32K and its greedy text differs from the default (it is not bit-identical), so it stays off.
- Ours: `tool_choice: "none"` renders no tools on Qwen4 and Qwen3.8 and the server logs a warning when a dropped call leaves the reply empty (reported in nxtlvlyt/b-line issue #10);
  a `toolcall-set` host test; the Qwen4 and Qwen3.8 chat goldens run against upstream's checkpoint-encoder goldens (differences listed in the release notes);
  12 GB / 16 GB small-card presets with the DFlash 2 drafter, `scripts/install.sh --small-cards`, `XEN_VRAM_CAP_GIB` ([docs/SMALLCARD.md](docs/SMALLCARD.md)).

## Rebase onto upstream Xenithium `ab8e45b8` (3 Dec 2026) and Qwen4 wiring

Rebased the B-Line port onto Niluthon's Xenithium upstream `master` (`ab8e45b8`, 3 December 2026; 40 newer upstream
commits by Niluthon and upstream contributors):

- Upstream changes brought in from Niluthon's Xenithium:
  - Batched speculative-decode accept behind `XEN_ACCEPT_BATCH=1` (upstream PR #36, off by default).
  - Copy kernels for small device-to-device transfers ahead of compute kernels on Arc B60 / Level Zero v2 (upstream
    PR #33).
  - Prefix-cache policy switches `--pc-mark-last 0|1` and `--pc-slot-reserve 0|1` (now on by default),
    `XEN_PC_FORK_UNSHARED`, `XEN_PC_LCP_LOG`, resident-snapshot abort/short-prompt fixes (upstream PR #34), and
    `prefix_live` continuing short follow-up turns.
  - `qwen38` MTP prompt pass copying next tokens from pinned `next_host`.
  - Qwen3 near-miss tool-call recovery and `XEN_TOOL_PARSE_LOG` (upstream PR #40; also applies to Qwen4).
  - Quoted image placeholders read as text next to real images, over-long prompt context-length errors (upstream
    PR #31), images with trained QSA and ViT device `attn_scale` (upstream PR #22), `prefix35` repeat/layer-hash probe
    modes (upstream PR #35), and the upstream README / moved recommended-settings docs refresh.
- Our Qwen4 / `qwen38` wiring on top of the rebase:
  - `XEN_ACCEPT_BATCH=1` (off by default, same switch as upstream `qwen35`) now also batches Qwen4 / `qwen38` draft-tree
    accepts per card: new `qsa_kv_move_many` (all QSA layers and up to 16 segments per launch) and `ple_move_many` (PLE
    conv-ring moves), with byte-exact GPU tests in `tests/test_qsa.cpp` and `tests/test_ple.cpp` and updated docs /
    launcher schema (`docs/server-env.md`, `tools/launch/settings.cpp`).
  - Copy kernels for small D2D head/MTP handoffs in `src/arch/qwen38/{prefill,drafter}.cpp` and
    `DFlash::save_step_features` in `src/arch/common/dflash.cpp` (ahead of `final_mix`, `hc_mixer`, `mtp_pass`, and
    `df_rows_gather`, matching upstream PR #33 for Arc B60 / Level Zero v2).
  - `placeholder_literals` clears `ChatOptions::spans` on its equality re-render so Qwen4's caller spans are never
    mutated.
  - Updated `scripts/install.sh` pre-baked format ancestry checks (`BAKED_MIN_COMMIT` / `BAKED8_MIN_COMMIT`) to the
    rebased commits `ca440bc` and `0b52ab5` (formerly `8c9e28b` and `7cf0ed9`).

## Stability, readiness, and tester feedback fixes (6 Dec 2026)

rc2 (branch bline-rc2), on top of the above: issue #9 bind default 127.0.0.1 and refusal of a non-loopback bind without a key
(`--allow-insecure-bind`), ffmpeg input format and protocol whitelist for video; qwen38 prefix snapshot copy chain ordered with queue
waits (`XEN_SNAP_NOSYNC=1` opts out); installer: Arc Pro B60 warning and 24 GB preset seeded into copies.env (issue #6);
moe_rows near-tie tolerance in tests/test_moe.cpp (test only); DFlash2 licence wording (Apache-2.0). See RELEASE-NOTES-rc2.md.

Fixes prompted by tester reports (issues #4, #5, and community feedback; all engine defaults unchanged unless noted):

- Small-card presets now run the DFlash 2 drafter (they had it off, so 1.01 tokens per step); launcher passes `--drafter-feat-tap 1`, `NODRAFT=1` opts out.
- Small cards, experimental, off by default (branch `bline-smallcard`; the idea is Xe Serve's, Apache-2.0): `XEN_VRAM_CAP_GIB`
  (every budget sees at most that much VRAM per card: sysman size and free memory, `Device::budget_vram`, `--plan`; refused
  at start when not 4-1024), presets `qwen4-35b-a3b-small12` / `-small16` (opt-in by name), `scripts/b70/serve-smallcard.sh`,
  `install.sh --small-cards` (B580 / Pro B50 by PCI id, one card per copy), `scripts/smallcard-budget.py`,
  `docs/SMALLCARD.md` (budget, speed estimate, how to test on a capped B70). Host tests only; no GPU run yet.
- Readiness gate (issue #5): `/health` and `/ping` return HTTP `503` (`Retry-After: 1`) until prefix-cache host buffer
  pre-pinning (`snap_prepin`), `warm_up()`, and post-warm-up setup (bucket graphs / `kv_fit`) all complete, guarded by a
  single atomic `ready_bits_` bitmask in `BatchEngine` (fail-closed on warm-up error).
- Resident PLE `mlock()` (issue #5): `RowReader::make_resident()` calls `::mlock()` so heavy page-cache churn cannot
  swap out the ~20 GiB PLE table, with a non-fatal fallback and clear warning if `RLIMIT_MEMLOCK` is too low; serve
  scripts raise `ulimit -l`, `bline-ctl.sh unit` sets `LimitMEMLOCK=infinity`, and `install.sh` warns when the hard
  limit is below 24 GiB.
- Prefix-cache snapshot eviction & host/device UAF fixes (issue #5):
  - `qwen38` and `qwen35` snapshot save/restore/eviction/teardown and Tier-2 spill reload wait on per-card copy events
    before reusing or unpinning `r.host[c]`, and drain GPU queues before any lazy `alloc_host()`.
  - `qwen38::Model::prefill_abort()` drains compute and side queues (per-queue `try/catch`) before dropping `pf_run_`;
    `pf_start()` waits on its small pageable metadata copies; `qwen38` MTP passes track per-buffer copy events
    (`seg_ev`, `ids_ev`, `next_ev`); `Head::Head()` waits on its TP>1 `empty` copy; `logprob_stats`, `pf_head_rows`,
    `snap_fork`, `kv_copy_pairs`, `qwen35::pf_step`, and `VisionTower::encode` hoist `int64_t` bounds checks and add
    no-throw unwind drain guards; `embed_gather`/`embed_gather_ext` require explicit positive `vocab`/`extra_rows` and
    clamp out-of-range IDs; `BatchEngine::pc_tier2_in()` fixes a missing `++pc_count_` update.
- `kv-lend` × `expert-exchange` synchronization and startup/warm-up hardening (issue #5):
  - Cross-engine `ccs`/`bcs` fences around expert exchange Stage 1/Stage 2 and `lend_raise`/`lend_idle`, 4 KiB
    `KvLend` alignment, 256-blob `lend_copy` chunking, and skipping `xpl_->round()` during warm-up (`!learn_`).
  - Behind existing flags (behaviour unchanged when `kv-lend=off`): uncompressed KV pool BOs when `opt_.kv_lend` is on
    (`Fabric::alloc_uncompressed()`), DFlash VRAM headroom budgeting with eager fallback on graph finalize failure, and
    higher graph headroom floors only when `kv_lend_on()`.
  - Resident and warm-up PLE rows pre-publish before `run_graph`/`submit_step` (no GPU spin-wait), NVMe spin-wait
    budget tightened to `[200M, 1.0B]` cycles, device USM alloc/free hardened in `pf_dense`, `onednn_pf`, and
    `w4a16_rows`, a 32-token priming wave prepended to `serve::warm_plan()`, and large warm-up prefills split into up to
    4 layer parts. New 1-card GPU gate suite: `scripts/b70/gate-lend-uaf.sh`.
- Top-level `enable_thinking` (tester feedback): `/v1/chat/completions` and `/v1/responses` accept top-level boolean
  `"enable_thinking"` (non-bool returns HTTP `400`; explicit `chat_template_kwargs.enable_thinking` still wins).
- Arc Pro B60 (24 GB) installer support & docs (issue #4 and tester feedback): `scripts/install.sh` accepts 24 GB B60
  cards (`0xe211`) alongside B70/B65 with VRAM notes and fake-machine tests; `docker/Dockerfile` keeps a hard `ctest`
  gate on all host tests except the two known failures (`thinking-budget-host`, `launch`); docs add the Ubuntu 24.04
  Docker route, `XEN_SERVED_NAME` gateway-sharing tip, and 45 GB pre-baked download note.

## Qwen4-35B-A3B (`model_type qwen4_moe`)

Served by the existing `qwen38` arch module (the same graph as Qwen3.8 Flash-Next at smaller sizes); every size is read
from `config.json`. Details and the bring-up order: `docs/qwen4-35b-a3b.md`.

- Arch gate: `qwen4_moe` / `Qwen4Moe*` accepted (`src/arch/qwen38/arch.cpp`, `src/text/chat_registry.cpp`).
- Attention: a group-8 QSA kernel instance (16 q / 2 kv heads) for one or two cards; other head shapes are refused at
  load with a message (`qsa_heads_built`).
- Hyper-connections: the register norm for hidden 2048.
- Chat format: a built-in Qwen4 renderer (`src/text/chat/template_qwen4.cpp`) that matches the official template byte
  for byte (effort turn, compact thinking, tool turns, `preserve_thinking`), effort aliases (none/false/0/disabled = off,
  minimal = low, medium = high, max/ultra = xhigh), and `enable_thinking=false` wins over any effort.
- Tokenizer: reads `tokenizer-compat/tokenizer.json` when the root has none; keeps Qwen4's six markup tokens (`<think>`,
  `<tool_call>`, `<tool_response>` and their closers) when decoding with special tokens skipped, so reasoning and tool
  calls are parsed.
- Reference tokenization: a Qwen4 prompt is tokenized span by span like the model card's reference encoder
  (`encoding_qwen4.py`): template scaffold with control tokens, request text as plain text. Chat markup typed into a
  message (`<|im_end|>`, `<think>`, ...) stays text and can no longer become a control token. Also for Jinja templates
  that add system turns after the effort turn. `xenithium-render-tokens --flat` shows the old behaviour.
- `--effort-raise 0|1` / `XEN_EFFORT_RAISE` (default 0): `high` and an unset effort render as `xhigh`.
- Opt-in "fast" preset (`"preset": "fast"` in a chat request, or `--preset-default fast` / `XEN_PRESET_DEFAULT`, default off): half the thinking budget plus a short-voice system prefix; never on tool turns or with the request's own system prompt unless `preset_with_system`. Voice text from github.com/JuliusBrussee/caveman (Apache-2.0, NOTICE). See `docs/fast-preset.md`; gate `fast-preset-host`.
- Bake: `rtn`, `check-layout`, `synth` and `assemble --act-bits 16 --natives optional` take the expert shape and layer
  count from the source config; `assemble` copies `tokenizer-compat/`.
- PLE table: `XEN_PLE_RESIDENT=1` copies the int8-row table into host RAM at load (`RowReader::make_resident`).
- KV: `XEN_KV_FP4_QAT=1` (Qwen4 only, default off) applies the QAT NVFP4 round trip to K and V before the store, as the
  model was trained (the round trip only: the KV cache itself stays int8 / int8-v4; NVFP4 storage is a known gap). The auto KV pool counts each context at most 262,144 tokens before the experts.
- DFlash 2: a null `num_target_layers` and causal blocks (RadixArk's Qwen4 DFlash 2 drafter) load; `--drafter-feat-tap`
  and `--drafter-feat-shift` choose which layer's output feeds the drafter. `--drafter-feat-tap 1` (the input the next
  layer's attention reads) is the setting we serve with. The drafter, our changes around it, the numbers with it on and
  off, and its licence status: `docs/drafting.md`.
- Presets: `models/presets/qwen4-35b-a3b.env` and `.tp2.env`; `start-server.sh` and `make-hot-rank.sh` accept
  `qwen4_moe`.
- Reference check: `tools/qwen4_ref/qwen4_ref.py` (layer-truncated and whole-model comparisons against transformers).

## Weights and multi-card decode (qwen38)

- `--w4-tensors PAT,...` and `--w4-mse 0|1`: chosen dense matrices (the GDN projections) as int4 g128 at load.
- `--w4-rot 0|1` (default 0): those matrices in a block-Hadamard basis (H128 along k); their GEMMs rotate the input.
- `--decode-wire auto|bf16|fp32` (default auto = fp32): the decode step's two-card attention-side sums on a bf16 wire.
- `--rows32-from N` (with `--step-rows 32` or 64): the stream count from which a step takes the 32-row budget.
- `--decode-moe-wire auto|bf16|fp32` (default auto = fp32) / `XEN_MOE_WIRE_BF16=1`: the decode MoE combine's two-card
  sum on bf16 partials (a numerics change; exact host form in `kernels/moe/moe_wire_ref.hpp`).
- `XEN_HC_PAIR_NORM=1` (two cards): the decode GDN / QSA sum made inside the next mixer's norm launch (same bits, fewer
  launches).
- Fabric: the mailboxes the other cards write into are allocated uncompressed (on recent kernels the runtime compresses
  peer-accessible device memory and peer stores read back wrong); `XEN_UNCOMPRESSED` = `peer` (default) / `all` / `none`.

## Thinking budgets and reasoning fields

- `--thinking-budget N` / `XEN_THINKING_BUDGET`: a forced close of the reasoning block after N tokens (0 = off, N < 0
  exits 2), `--thinking-end-str S`.
- `--thinking-budget-table "minimal=512,...,default=8192"` / `XEN_THINKING_BUDGET_TABLE`: per-effort budgets; a request's
  own `thinking_token_budget` wins. The OpenRouter-style `{"reasoning":{"effort":X}}` alias is read when
  `reasoning_effort` is not set; `"off"` and JSON `false` mean no thinking.
- The server hands the engine the open reasoning block for thinking chat requests (the budget is armed over HTTP).
- `scripts/b70/serve-1card.sh` / `serve-2card.sh` (6 Dec): `XEN_EFFORT_RAISE=1` and `XEN_THINKING_BUDGET=8192` by
  default (0 restores the official template / no cap). Engine defaults are unchanged.
- `xenithium-render-tokens`: a chat request -> the prompt text and token ids the server builds, offline (template parity
  checks).

## KV spill tier (NVMe / RAM)

- `--kv-spill-dir`, `--kv-spill-gib`, `--kv-spill-min-tokens`, `--kv-spill-records`: parked sessions are written to disk
  and restored on resume instead of a cold prefill (default off). Counters in the engine line and `/metrics`.
- Fixes: the restored state resumes at its position, failed records are dropped, the last snapshot is written before a
  slot is freed, a KV image is only committed with its snapshot.
- Batched copies (default; `XEN_SPILL_BATCH=0` = one page at a time, `XEN_SPILL_BOUNCE_MIB`, 64): a KV image as runs of
  consecutive pages through a large bounce, a slice-by-8 CRC (same value), and an optional background writer
  (`XEN_SPILL_ASYNC=1`, `XEN_SPILL_STAGE_MIB`) with separate data and commit threads, so a save no longer holds every
  user on the engine thread. Keys never repeat after a restart, a record and its snapshot are kept or evicted together,
  drops cancel pending writes, and every way out of a save releases its buffers.

## Prefill scheduling and images (qwen38)

- `--prefill-burst-min N` / `--prefill-burst-ms MS`: burst admission (many short prompts run back to back).
- `--prefill-group-ms MS`: a stall cap for merged calls.
- `XEN_QWEN38_PF_MERGE=1` (with `--prefill-merge N`, four cards): one prefill call for several sequences;
  `XEN_QWEN38_PF_FUSED=1`, `XEN_QWEN38_PF_FUSED_LANES`, `XEN_PF_FUSED_SCALE`: fused group lanes for merged calls.
- `XEN_QWEN38_MROPE` (with `--vision 1`): image rows use M-RoPE 3-D positions; the drafter prefill takes them too. On by
  default for Qwen4 (`qwen4_moe`, which was trained that way; `XEN_QWEN38_MROPE=0` turns it off), off for Qwen3.8 (`=1`).
- `XEN_GRAPH_FLOOR_GIB`, `XEN_GRAPH_ROOM_MIB`: VRAM headroom for decode graphs.

## Two-card prompt read (qwen38)

Environment switches read at load (`include/xenithium/arch/qwen38/pf_exact.hpp`), all off by default. They act on two
cards with expert TP only (one and four cards are unchanged) and keep every output bit: they move per-row work to one
card or skip work no card reads. `scripts/b70/serve-2card.sh` turns them on; `docs/b70-cookbook.md` step 6a has the
numbers.

- `XEN_PF_OWNER_TP2=1|2`: the four-card "rows by owner, in lanes" prompt path on two cards (each row's mixers, PLE and
  shared expert on one card, the sums left with it, lanes overlap the copies with work); 1 also shares the GDN input as
  int8 rows (W8A8-row trunk), 2 as bf16 rows. `XEN_PF_OWNER_TP2_LANES=1..4` caps the lanes, `XEN_PF_OWNER_TP2_MOE=1|2`
  sets the MoE calls per lane set.
- `XEN_PF_SEL_OWNER_TP2=1` and `XEN_PF_ROUTE_OWNER_TP2=1` (with `XEN_PF_OWNER_TP2`): the QSA indexer's select, and the
  MoE router and top-k (W4A16 prompt experts), on each row's own card, the picks shared.
- `XEN_PF_SHARED_OWN=1`: a split two-card call without lanes runs the shared expert on the card's own rows only.
- `XEN_PF_DFLASH_CTX=0..3`: the DFlash 2 drafter's context pass of a prompt's last call runs after the first token is
  picked (1), and a call longer than the drafter's ring runs it on the rows the ring keeps (2); 3 = both.
- The lane cut and lane count rules moved out of `Model::pf_start` unchanged; the load log prints the switches in effect.

## Server and diagnostics

- `--api-key-file FILE`: `/v1/*` needs `Authorization: Bearer <key>` (401 otherwise); the key is read from a file,
  never from the command line. `/health`, `/ping`, `/version`, `/metrics` stay open.
- `--model-alias A,B`: extra model names a request may send.
- `XEN_WARM_SWEEP=1`: one more warm-up wave so decode graphs of every row count are recorded at boot.
- `XEN_PF_LOG`: also logs speculative steps and graph recordings. `XEN_GRAPH_LOG=1`: graph recordings only.
- `XEN_STEP_TIMERS=1`: a speculative step's host timeline, printed every 512 steps. `XEN_VERIFY_FETCH=1`: a verify's
  readbacks are queued behind its step graph (same kernels and tokens, fewer host waits). Both off by default.
- `scripts/start-server.sh` and `scripts/make-hot-rank.sh`: the "containers hold the cards" check now counts only
  containers that can reach the cards (privileged, a `/dev/dri` device, a device cgroup rule for the DRM major or every
  major, an Intel CDI device, or a bind mount of `/dev` or `/dev/dri`; Docker and Podman) instead of every container;
  `XEN_OTHER_CONTAINERS_OK=1` skips it. The launcher's own check (`tools/launch`) is unchanged.
  The check is `xen_gpu_containers` in the new `scripts/container-check.sh`. `start-server.sh` also refuses an
  `XEN_UNCOMPRESSED` other than `peer`, `all` or `none` before launch (the engine does the same, later and less friendly).
- Structured output: a JSON schema's string `pattern` is supported instead of answering 400 (`src/text/json_regex.cpp`:
  the ECMA-262 subset without lookaround, backreferences or `\b`, compiled to a byte DFA over the decoded value; ^ / $
  only at the ends of top-level alternatives). It also applies to a `tool_choice` named / required tool's parameters,
  where agents such as omp put patterns. A schema the grammar cannot express under `tool_choice` now answers 400 with
  `param` `tool_choice` instead of `response_format`. Compiling is bounded: a pattern's DFA states keep only the NFA
  states with byte edges (and the end), the unanchored ends share one loop, a state that has matched with nothing
  required after it is one state, and a schema's patterns share a work budget (~0.4 s), with at most 128 different
  patterns of up to 4096 bytes (const / enum patterns count). The server compiles a schema outside its lock and caches
  refusals as it caches grammars. With `minLength` / `maxLength`, a patterned string only takes bytes that still leave
  a match of an allowed length; `\` and `\u` are offered only where an escape can continue (not mid-UTF-8, not after
  the last character a pattern takes). A `pattern` next to `anyOf` / `oneOf` / `allOf` applies to their string
  branches; next to `$ref`, or with a different pattern in a branch, it answers 400 (it is never ignored).
- `scripts/oneapi-env.sh`: a component-layout oneAPI with neither the umbrella folder nor `setvars.sh` is found through
  `compiler/2026.2*` / `compiler/latest` (and `dnnl/...`).

## 8-bit experts option (int8 rows, W8A16)

A second routed-expert format for Qwen4-35B-A3B: int8 with one symmetric fp32 scale per output row (the trunk's own
load-time rule, `quantize_i8_rows`), bf16 activations. Off unless you bake or download it (`scripts/install.sh --bits
8`); the live int4 build is unchanged. Details, CPU and card numbers: `docs/qwen4-quant.md` ("Q8 experts option").

- Bake: `xenithium-bake rtn --bits 8` (per expert `weight` I8 + `weight_scale` F32, file metadata
  `xenithium_expert_format w8r1`), `assemble --expert-bits 8` (the `quantization_config`: `bits 8`, `group_size -1`,
  `packing_format xenithium:w8-row`, `xenithium_expert_format w8r1`), `pack-native` (`native/experts-LNN.w8r1.tp2`),
  `check-layout --bits 8`; `scripts/b70/bake.sh` `BITS=8` (and `PLE=`, `THREADS=`).
- Loader: `Config::wfmt` (`ExpertFormat`) from the config with a format version check; `validate()`, the expert
  store and `pack-native` refuse a config that does not match the expert files (tensor names, file metadata), mixed
  bakes, a newer format, and `native/` packs of the other format. Blob layout `kernels/pack.hpp` `moe_w8_layout`
  (`pack_dense_i8` tiles + fp32 row scales; 1,583,104 bytes per expert per card at TP2), `moe_tp_layout` / `moe_split_tp`
  / `moe_tp_content` take the format.
- Kernels: `MoeShape::wfmt`; decode W8 bodies for gate_up / down (every row shape 1-32, row tiers, two- / four-block
  bodies, the verify and multi-stream steps; one fp32 chain per k part, the row scale once: `dense_gemm`'s int8 sums;
  gate_up k split 8 at every row shape, as int4, so a row's bits do not depend on its step's row count);
  prefill W8 blocks (`moe_rows_gate_up_w8_blk` / `moe_rows_down_w8_blk`, 256 GRF); the test helper `moe_swiglu_rows`.
  Refused with int8 experts: W4A8, rotation, the CPU expert path, 64-row steps, segment kernels.
- Server: `--decode-moe` / `--prefill-moe` take `w8a16` (on an int8 bake `auto` and `w4a16` mean it); one card refused
  unless `XEN_W8_ONE_CARD=1`; four cards, `--moe-cpu`, the MTP drafter refused. Presets `qwen4-35b-a3b-w8.env` /
  `.tp2.env`; `serve-2card.sh` takes an int8 bake (since 6 Dec, `serve-1card.sh` takes it too: see below).
- Tests: host `moe-w8-host` (new), `qwen4-host` and `quant-host` extended; GPU `moe` W8 sections (bit-exact against
  `dense_gemm` int8 and exact sums, prefill against decode). First card run (5 Dec): 468 checks passed, 14 failed;
  fixed since: the decode gate_up k split (16 at 1-8 rows, 8 at 16-32 broke "16 rows == 8 + 8"), the
  prefill y check (it read h back after a second call, whose list order can differ; now the first call's h, and the
  rerun is compared per assignment), and the h-vs-reference bound for W8 (elements past 4 ulps are held to the fp32
  summation error bound: near-cancelling g / u, see `tests/test_moe.cpp` `h_ok`). The bit-exact sections also run gate_up
  k split 8, the default now. Second run 608 / 0; the card KL probe still had int8 rows 1 vs rows 4 DIFFERENT (int4
  bit-identical): under the kernels' default fast floating point the compiler re-associated the swiglu `g x sigmoid(g)
  x u` per instance, and the W8 one-row bodies (1-row steps, the 1-row slot tier of 8- / 16- / 32-row steps) multiplied
  (g sigmoid(g)) u where every other instance had (g u) sigmoid(g) (IGC ISA): a bf16 h flipped about once in 10^5, so a
  row's bits depended on its step's rows. Fixed with one W8 swiglu, product order pinned (`src/kernels/moe/w8_swiglu.hpp`,
  reassociation off; decode gate_up, prefill W8 block, `moe_swiglu_rows`); int4 instances unchanged. New W8 gate:
  1- / 2-row steps against the same rows in 4- / 8- / 16- / 32-row steps, 16 inputs x 32 rows, one card and TP2 on both
  wires. Third run on the cards: 628 / 628, and the KL probe's rows 1 vs rows 4 bit-identical.

## Tools

- `xenithium-probe` / `xenithium-inspect`: TP2 half-expert budgets, int8-v4 KV (`--kv-v4`), `--dec-wire`, `--w4-rot`.
- `xenithium-probe model`: `--pf-exact-gate` and `--pf-dfctx-gate` (each prompt-read switch bit for bit against all of
  them off, then timing), `--dec-moe-wire`, `--count-experts`, `--rows 5..8` with `--dflash`.

## Tests

New host gates: `qwen4-host`, `qwen4-segments-host`, `thinking-effort-host`, `thinking-budget-host`, `kv-spill-host`,
`kv-spill-async-host`, `pf-merge-host`, `qwen38-mrope-host`, `pf-exact-host`, `pf-dfctx-host`, `moe-w8-host`; extended: `chat`,
`tokenizer`, `server`, `quant-host`, `moe-cpu-host` and the GPU gates (`qsa`, `gdn`, `moe`, `ple`, `head`, `w4kn`,
`dflash`, `wire`). Known: `thinking-budget-host` has four failing checks (forced-close cases of the thinking budget),
the same before and after this branch's clean-up; not investigated, so treat the forced close as less tested than the
rest. Also not implemented: a request with a structured-output constraint that hits the budget gets the whole close
string, not the bare end token. `server` has timing checks that can fail on a busy host (passes on a rerun).

Test data under `tests/data/` includes files from the public Qwen/Qwen4-35B-A3B repository and goldens made with
reference tools (transformers, tokenizers, jinja2, the Qwen4 reference encoder); some rules and test vectors follow
vLLM and SGLang. See NOTICE. `tests/data/qwen4/dflash2/config.json` is a synthetic fixture we wrote with the drafter's
sizes, not RadixArk's file (that repository's page lists Apache-2.0). The `dflash` gate also checks your own download when
`XENITHIUM_QWEN4_DFLASH2_DIR` points at it.

## Cookbook, proof and docs (this repository only)

- `docs/b70-cookbook.md`: build, bake, serve on one or two Arc Pro B70 cards, bench, results and known limits.
- `docs/drafting.md`: the DFlash 2 drafter (RadixArk), what we changed around it, acceptance and speed with it on and off.
- `scripts/b70/`: the cookbook's scripts (runtime download, build, bake, serve, bench, checks). They are new files.
- `scripts/install.sh`, `docs/install.md`: one command from a fresh Ubuntu 26.04 box to a served Qwen4-35B-A3B (checks,
  runtime, build, download with pinned revisions and sha256, bake, serve, smoke test, uninstall). It calls the
  `scripts/b70/` scripts. With 3 to 8 cards it runs several copies (default 2 cards each) behind `scripts/bline-router.py`
  (Python 3 standard library; one port, one API key, least-busy copy, same conversation to the same copy, health checks,
  429 when full); `scripts/bline-ctl.sh` starts, stops and restarts them. `scripts/data/*.sha256` list the pinned model
  files. New files; no engine code changed. Tests: `tests/install/` (fakes, host only).
  Later: `--pci LIST` (exact cards by PCI address; Level Zero numbers checked with a masked `xenithium-probe`),
  `--share-host` (beside other GPU programs on other cards; off by default, with a warning), `--no-serve` (steps 1-5
  only), `--model-dir` more than once; a card another program has open (its render node) is refused, also by
  `bline-ctl.sh` before it starts a copy; `BLINE_STOP_KILL=0` (stop never sends SIGKILL), `BLINE_RETRY_MIN` (a
  minimum pause before a copy is started again); a check for oneDNN's headers
  before the build; `XEN_ONEAPI` may name a conda / pip oneAPI environment (`scripts/oneapi-env.sh`).
  After the first run on real cards: the router turns Nagle off towards the client (TCP_NODELAY; one streaming user
  was 11 % slower through it: 296 vs 333 tok/s), and `bline-ctl.sh` waits `BLINE_STAGGER` only between copy starts, no
  longer after the last one (with `BLINE_STAGGER=60` the router came up after the installer's 30 s wait for it).
  After a review: with `--pci` / `--share-host` the Level Zero card numbers are never guessed (no probe answer: stop),
  and a masked probe that lists more cards than the mask is not taken as a check; `--share-host` stops when a card in
  use has no render node; a download or bake never writes into a `--model-dir` folder; `--uninstall` and a rerun stop
  and remove nothing when a server does not stop; the installer prints the measured 2 x 1-card total.
  Pre-baked download (5 Dec 2026): by default step 4 downloads the 4-bit model `nxtlvltech/Qwen4-35B-A3B-B-Line-int4` (about
  45 GB, built from Qwen's originals with `scripts/b70/bake.sh`) at a pinned revision into a `.part` folder, checks it (only the
  listed plain files, our `SHA256SUMS` identical to `scripts/data/qwen4-35b-a3b-bline-int4.sha256`, the format in
  `config.json`, the commit that added the format, every file's sha256), renames it into place and skips the bake;
  `--from-source` keeps the earlier path (Qwen's BF16 originals + `bake.sh`). While `install.sh` has no pinned revision it
  says so and does `--from-source`. The disk check wants about 60 GB (+1 GB drafter) instead of about 190 GB. The drafter
  still comes from RadixArk's page. Tests: `tests/install/` (fake hf serving fake baked files).
  The format check reads `ple_embedding_dtype` from `text_config`, where the bake writes it (it looked only at the top
  level, which the real 4-bit download does not have, so the default path stopped after the download; the fake had it
  at the top level).
  `--bits 8` (6 Dec 2026): the 8-bit experts instead: the pre-baked `nxtlvltech/Qwen4-35B-A3B-B-Line-int8` (about 60 GB)
  at a pinned revision, checked the same way against `scripts/data/qwen4-35b-a3b-bline-int8.sha256` (format `rtn8` /
  `w8r1`, commit `0b52ab5` / pre-rebase `7cf0ed9`), or `--from-source` with `BITS=8 bake.sh`; 2-card copies by default; the smoke test and
  summary use its served name `qwen4-35b-a3b-w8`. Without the flag nothing changes.
  8-bit on one card (6 Dec 2026, owner decision; no engine change): `--bits 8` is allowed with 1 card and with
  `--copies-of 1` (an odd last card becomes a 1-card copy, as with 4-bit), with one warning giving the measured speeds
  (142 tok/s for 1 user, 183 tok/s together for 4 users, on one Arc Pro B70). The RAM check wants the experts that do
  not fit the card in host RAM: 59 GiB free for the first 1-card 8-bit copy (30 + 21 + 8), 51 more for each further one;
  2-card copies need what 4-bit copies need. `scripts/b70/serve-1card.sh` serves a `w8r1` model with
  `XEN_W8_ONE_CARD=1` and the `qwen4-35b-a3b-w8` preset (vision off by default, as measured) instead of refusing it,
  and prints one speed note. Before this, both refused. The 4-bit paths are unchanged (the installer's dry-run output
  for 1-8 cards is byte-identical to before).
  Web UI (7 Dec 2026): a built-in localhost chat and status page at `/ui`. New: `scripts/bline_ui_lib.py` (the shared
  Python 3 standard-library pieces: the Prometheus scrape and the 6 s decode-rate window, the status payload, the
  security headers), `scripts/bline-ui.py` (the single-copy dashboard server, loopback only), the router's `/ui` and
  `/ui/api/status` routes, and `scripts/ui/index.html` (one self-contained page: Chat, Status, Setup and Models tabs).
  The key is typed once per tab (`sessionStorage`), sent only as a Bearer header, never in a URL or a log; `/ui` itself
  needs no key and the status payload names the key file's path, never its content. `install.sh` gains `--no-ui` and
  `--ui-port N`; `bline-ctl.sh` gains `logs ui`. Tests: `tests/install/test-ui.py` (offline), and `/ui`, `--no-ui` and
  key-leak checks in `test-router.py` and `test-install.sh`.
  Safe updates (8 Dec 2026): `scripts/bline-ctl.sh update` - a transactional day-2 upgrade
  (`git pull --ff-only`, or a release tarball whose sha256 is verified before extraction): it snapshots code, layout,
  settings and engine binaries first, stages the new engine before stopping anything, swaps it in, runs the live smoke
  test (one answered question plus a refused keyless request) and on any failure rolls code, engine binaries, layout
  and the running stack back; exit codes 0/1/2/3/4 (docs/install.md, "Updating B-Line"); `--check`, `--dry-run`,
  `--no-restart`, `--keep-backups`; a second update is refused with the running PID. Backups live under
  `~/.local/share/bline/backups/`; the snapshot of the last successful update is never pruned.
  `check-settings` (run quietly by `start`/`status`, never blocking) warns when a saved setting names a key this
  version does not know or a model file's preset changed since it was saved; a commit bump alone is an info, never a
  warning; `reset-settings` backs up first (sha256 manifest, `--restore` verifies and snapshots) and resets
  `copies.env` and the preset-backed model files only - custom files, weights, the key and the layout are never
  touched. `install.sh` writes `settings.meta` (so a fresh install starts clean) and `--uninstall` removes
  `settings.meta` and `backups/`. New files: `scripts/bline_update_lib.py`, `scripts/bline_settings.py`,
  `scripts/bline-update.py`; host-only tests: `tests/install/test-update-core.py`, `test-settings.py`,
  `test-update-e2e.py` (fakes; the e2e also checks the API key never reaches an output, a log or a backup). No engine
  code changed.
- `proof/`: the one-card measurement with raw stream logs, a recompute script and the client that ran it.
- `UPDATES.md`: dated log of later results.

## rc3: one engine for Qwen4 and Qwen3.8

The Qwen3.8 engine pieces of `q38-final` (the build behind the Qwen3.8 numbers) merged onto `release-rc2`, so one release serves both
models: host-staged card-to-card transport (`XEN_P2P_MODE=host|topo`, `XEN_SPIN_BACKOFF`, `XEN_HOST_*`, docs/transport.md),
the bf16 decode wire on four cards, 128-row decode steps (`--step-rows 128`, kMaxRows 128), the one-hop MoE combine, the
repetition stop (`--repetition-detection`), the markup guard (`--markup-guard`, Qwen3.8 only), `XEN_PF_LANES_MAX`, `XEN_DEC_OWNER_MIN_ROWS`,
`XEN_PLE_MLOCK`. Every switch keeps the old default of the model it did not come from: Qwen4 prompts still use the span encoder, the
guard is off for every arch but qwen38, the new wires and transports are opt-in. The card gates (greedy output identical to the previous builds on both models) passed; the numbers are in RELEASE-NOTES-rc3.md.

### rc3: the Qwen3.8 release layer

- `scripts/install.sh --model qwen4|qwen38` (default qwen4): for qwen38 the installer checks the PCIe root complexes with
  `scripts/b70/check-pcie-topo.py` (one root complex: direct peer transport; several or unknown: host-staged transport, and
  `--p2p peer` across root complexes is refused unless `--unsafe-cross-rc`), takes 4, 2 or 1 cards per copy, checks RAM and disk,
  downloads Intel's public checkpoint and Inco AI's drafter at pinned revisions (sha256 lists `scripts/data/qwen38-*.sha256`) or
  uses folders given with `--model-dir` (including B-Line's own checkpoint, found by its content), and serves with
  `scripts/b70/serve-qwen38.sh`. `scripts/bline-ctl.sh` and the router learned the qwen38 copies (`--max-inflight` from the slots).
- `docs/qwen38.md`, the README section, `docs/install.md` rows and `NOTICE` credits for Qwen, Intel AutoRound and Inco AI; the chat template
  `models/presets/qwen38-flash-next-chat_template.jinja`.
- `tests/install/`: the fake-machine installer suite covers both models, the topology checker and `--model-dir` with both checkpoint layouts.
