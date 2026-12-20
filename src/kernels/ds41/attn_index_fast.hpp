// Xenithium · ds41 fast indexer kernels (c509 port): the EXACT (bit-identical) variant of attn_idx_score / attn_idx_select /
// attn_idx_block_select. Ported from the c509 harness file idx_fast.cpp (exact path only; the profiling ablation variants and
// the XMX/DPAS variant are NOT part of this port). Same scores, same ids, same block sets as the old kernels, bit for bit:
//  - score: q converted to fp32 once per work-group into SLM; one key row per lane read with 16 B vector loads; 32 dims at a
//    time converted in registers; sycl::fma accumulation in the SAME order as idxs_score (d ascending per head, heads
//    ascending in the epilogue, separate mul + add there). bf16 x bf16 is exact in fp32, so fma == mul then add.
//  - the score kernel also writes, when asked, the per-16-row tile maxima (tm), the pinned tile maxima (bm: 0xFFFFFFFF for
//    the tile holding the newest visible 8-row block) and the 8-row block keys (bk, 0xFFFFFFFF for the pinned block).
//  - select: a provable lower bound of the K-th key from the tile maxima (radix descent over up to 16384 group maxima,
//    3 x 8 bits), then only the tiles whose max reaches the floor are scanned; candidates stay in index order and go
//    through the UNCHANGED topk_wg, so the set, the tie rule (lowest index) and the ascending order are exactly the old ones.
//    Rows under 16384, or more than 4096 candidates (heavy ties), fall back to the old topk_long_wg path (counted when a
//    fallbacks counter is given). Block select: the same floor/candidate scheme over the precomputed block keys (K = blocks).
// Compile-only: not run on a card. Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#pragma once

#include <sycl/sycl.hpp>

#include "arch/ds41/attn_args.hpp"

namespace xenithium::kernels::ds41 {

namespace A = xenithium::ds41::attn;

// full row or candidate blocks (a.cblk); tm / bm / bk nullable (null = skip that output). tm[t * ((stride+15)/16) + row/16],
// bm same shape, bk[t * ((stride+7)/8) + row/8]; the newest visible block's tile / block gets 0xFFFFFFFF (the pin).
sycl::event attn_idx_score_fast(sycl::queue &q, const A::IdxScoreArgs &a, uint32_t *tm, uint32_t *bm, uint32_t *bk);
// full-row top-k only (throws on a.cblk, the candidate select stays the old kernel): ids / nvalid exactly attn_idx_select.
sycl::event attn_idx_select_fast(sycl::queue &q, const A::SelectArgs &a, const uint32_t *tm, int *fallbacks);
// exactly attn_idx_block_select over the bm / bk the score kernel wrote; cblk / ncblk identical to the old kernel.
sycl::event attn_idx_block_select_fast(sycl::queue &q, const A::BlockSelectArgs &a, const uint32_t *bm, const uint32_t *bk, int *fallbacks);
// c842 (XEN_DS41_IDX_XMX=1): exact rescore of the XMX score's borderline tiles, so the select / block select that follow give the SCALAR
// selection. Call it on the in-order queue after attn_idx_score_xmx wrote score + tm (+ bm / bk for the candidate-source layer): it
// rewrites score and the tile / block maxima of the 16-row tiles near the top-k / top-blocks boundary with the exact scalar arithmetic.
// tm is required (the band is built from it); stats (optional) gets [0] = tiles rescored, [1] = rows rescored, summed over all tokens.
sycl::event attn_idx_rescore_fast(sycl::queue &q, const A::IdxScoreArgs &a, uint32_t *tm, uint32_t *bm, uint32_t *bk, uint32_t *stats = nullptr);
uint64_t attn_idx_rescore_launch_count();

}  // namespace xenithium::kernels::ds41
