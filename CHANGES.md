# CHANGES

This branch is an unofficial, modified copy of [Xenithium](https://github.com/Niluthon/Xenithium) by Niluthon
(Apache-2.0), based on upstream commit `8cabdb1e278e73b4b810a7d1b480d49462a5cb46` (2 December 2026). It adds
Qwen4-35B-A3B support and a set of serving changes made while running Xenithium on Intel Arc Pro B70 cards.
`git diff 8cabdb1e278e73b4b810a7d1b480d49462a5cb46` shows every change; each changed upstream file also carries a
short notice saying so (Apache-2.0, section 4(b)). Nothing here has been contributed upstream or is endorsed by
Niluthon.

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
  `param` `tool_choice` instead of `response_format`.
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
sizes, not RadixArk's file (that repository publishes no licence). The `dflash` gate also checks your own download when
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
  `w8r1`, commit `7cf0ed9`), or `--from-source` with `BITS=8 bake.sh`; 2-card copies by default; the smoke test and
  summary use its served name `qwen4-35b-a3b-w8`. Without the flag nothing changes.
  8-bit on one card (6 Dec 2026, owner decision; no engine change): `--bits 8` is allowed with 1 card and with
  `--copies-of 1` (an odd last card becomes a 1-card copy, as with 4-bit), with one warning giving the measured speeds
  (142 tok/s for 1 user, 183 tok/s together for 4 users, on one Arc Pro B70). The RAM check wants the experts that do
  not fit the card in host RAM: 59 GiB free for the first 1-card 8-bit copy (30 + 21 + 8), 51 more for each further one;
  2-card copies need what 4-bit copies need. `scripts/b70/serve-1card.sh` serves a `w8r1` model with
  `XEN_W8_ONE_CARD=1` and the `qwen4-35b-a3b-w8` preset (vision off by default, as measured) instead of refusing it,
  and prints one speed note. Before this, both refused. The 4-bit paths are unchanged (the installer's dry-run output
  for 1-8 cards is byte-identical to before).
- `proof/`: the one-card measurement with raw stream logs, a recompute script and the client that ran it.
- `UPDATES.md`: dated log of later results.
