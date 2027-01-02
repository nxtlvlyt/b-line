# B-Line GPU preview — Muse-Glimmer 1.5 on 1 × Arc Pro B70

B-Line is our modified fork of Niluthon's Xenithium. This is the **GPU preview for Muse-Glimmer-1.5-30B** (Meta, Apache-2.0): the dense 30B model now runs on one Intel Arc Pro B70 through the B-Line engine, with the XMX kernels. NemoChonk's GPU preview is in v1.3.0-preview; DeepSeek-V4.1-Flash-1214 is unchanged.

## What runs

- All 52 layers on the card: **projections and head on the existing XMX W4-g32 kernels** (the `muse-text-w4g32` pack, 16.11 GB), a new XMX attention path for the gated GQA with the [Local, Local, Local, Global] × 13 pattern (sliding window 2048 + full NoPE global, RoPE on the local layers only), centered norms, SwiGLU, tanh softcap, bf16 KV.
- **Measured on 1 × B70:** **1,370–1,410 tok/s prefill at 4K**, **1,302 tok/s at 32K**; **decode 23.7–25.3 tok/s** at 4K/32K (28–29 short context) — about 1.5× the 16.1 GB/token roofline floor (~27 ms/tok).
- **Parity:** greedy **24/24 tokens identical** to the CPU reference, teacher-forced top-1 **66/66**, mean |Δlogit| 0.027 (the W4A16 XMX numerics floor).
- Server: `/v1/models`, `/v1/completions`, chat via the checkpoint's `chat_template.jinja`; the 853-token raw needle passes.

## Try it

```bash
scripts/build-muse-gpu.sh                      # standalone SYCL forward; see docs/muse-gpu-preview.md for the server
build/xenithium-muse-gpu --model <muse-text-w4g32 pack> --prompt "..."
```
Full commands, flags, numbers and limits: `docs/muse-gpu-preview.md`.

## Credits and licences

- Muse-Glimmer-1.5-30B: **Meta Superintelligence Labs**, Apache-2.0; weights not re-hosted. The GPU path is our own work (engine arch, XMX attention wrapper, kernels, parity); the CPU preview it builds on is in `docs/muse-glimmer.md`.
- **B-Line is our modified fork of Niluthon's Xenithium.** See `NOTICE`, `CHANGES.md`, `docs/muse-gpu-preview.md`.
