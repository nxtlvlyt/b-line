// Xenithium · ds41 sparse attention core on XMX (c727, ported c840; XEN_DS41_CORE_XMX=1, default off, prefill only). The split-K part kernel of attn_core_fast on bf16 DPAS
// (ESIMD): scores S = Q K^T and O += P V per 32-key step, fp32 accumulate, online softmax, P rounded to bf16 once (as round_p). Same CoreArgs, same partials
// layout (part_o / part_m / part_l) and the same merge kernel as attn_core_fast. NOT bit-identical (DPAS summation order); tolerance: rel L2 <= 2e-3 vs the scalar
// core (tests/ds41_core_xmx_card_test.cpp). Our own ESIMD; the layout idea (16 q heads share one K = V tile, bf16 DPAS over key tiles, online softmax) follows the
// public description of SergiioB/xe-serve (Apache-2.0), see NOTICE.
#pragma once
#include <sycl/sycl.hpp>

#include "arch/ds41/attn_args.hpp"

namespace xenithium::kernels::ds41 {
bool core_xmx_enabled();  // XEN_DS41_CORE_XMX == "1" (parsed once)
// prefill only (linear window), bf16 or nvfp4 pool rows (XEN_DS41_KV_FP4), round_p, not part of a token split; the nvfp4 pinned-host pool is allowed
// (batched K-row loads, c842-attn-mlp) and a bf16 host pool keeps the scalar fast core; anything else keeps the scalar fast core
bool core_xmx_supported(const xenithium::ds41::attn::CoreArgs &a);
uint64_t core_xmx_launch_count();  // launches of the XMX part kernel so far in this process (dispatch proof)
// the part kernel only (partials), the caller runs the merge
sycl::event attn_core_xmx_part(sycl::queue &q, const xenithium::ds41::attn::CoreArgs &a);
}  // namespace xenithium::kernels::ds41
