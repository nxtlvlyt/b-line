// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xenithium::arch::hy41 {

// P0 (v1.5.8): Fixed-bucket speculative verify row padding + boot pre-warm specs for pure-VRAM L0 graphs.
// Eliminates on-the-fly 42-layer SYCL command-graph recording stalls (300-600 ms mid-decode) when
// ZE-8 emits variable tree sizes (rows in 2..8) or transitions across pos == 2048 (skip_idx_select).

inline constexpr int kVerifyGraphBucketSmall = 4;
inline constexpr int kVerifyGraphBucketLarge = 8;
inline constexpr int kVerifyGraphMaxRows = 16;

struct FullGraphPrewarmSpec {
  int rows = 1;
  bool compute_logits_all = false;
  bool skip_idx_select = true;
  bool is_tree = false;
  bool reuse_idx = false;
};

// Choose padded verify row bucket for single-slot pure-VRAM L0 graph execution.
// Returns `real_rows` unchanged whenever padding is inapplicable or unsafe near `max_ctx`.
inline int hy41_verify_graph_bucket_rows(int real_rows, int base_pos, int max_ctx, int row_lim) noexcept {
  if (real_rows < 2 || real_rows > kVerifyGraphBucketLarge) return real_rows;
  const int bucket = (real_rows <= kVerifyGraphBucketSmall) ? kVerifyGraphBucketSmall : kVerifyGraphBucketLarge;
  if (bucket > row_lim || bucket > kVerifyGraphMaxRows) return real_rows;
  if (base_pos < 0 || base_pos + bucket > max_ctx) return real_rows;
  return bucket;
}

// Build exact padded verify tree of size `bucket_rows` from `real_rows` tokens + optional `parents`.
// - Real rows `0..real_rows-1` retain exact tokens and exact parent topology (or linear chain `r - 1` if `parents == nullptr`).
// - Padded dummy rows `real_rows..bucket_rows-1` duplicate `tokens[0]` with `parent = 0` so:
//     * No real row `j < real_rows` ever has bit `r >= real_rows` set in its causal tree mask (0 attention influence).
//     * Dummy rows have `depth = 1`, `rope_pos = base_pos + 1 <= max_real_rope_pos` (never crosses pos=2048 early).
//     * Dummy tokens are guaranteed valid vocab IDs (no OOB embedding/engram lookup).
inline void hy41_build_padded_verify_tree(int real_rows, int bucket_rows,
                                          const int32_t *tokens, const int32_t *parents,
                                          int32_t *out_tokens, int32_t *out_parents) noexcept {
  if (real_rows <= 0 || bucket_rows < real_rows || !tokens || !out_tokens || !out_parents) return;
  for (int r = 0; r < real_rows; ++r) {
    out_tokens[r] = tokens[r];
    if (r == 0) {
      out_parents[0] = -1;
    } else if (parents != nullptr) {
      const int p = parents[r];
      out_parents[r] = (p >= 0 && p < r) ? p : (r - 1);
    } else {
      out_parents[r] = r - 1;
    }
  }
  const int32_t pad_tok = tokens[0];
  for (int r = real_rows; r < bucket_rows; ++r) {
    out_tokens[r] = pad_tok;
    out_parents[r] = 0;
  }
}

// Compute the exact set of pure-VRAM L0 3-stage graphs to pre-warm at boot (ZERO dummy row padding!):
//   - Plain decode: rows=1, compute_logits_all=false, is_tree=false, skip_idx_select in {true, false} (2 graphs)
//   - Speculative verify (when drafter is active):
//       * bucket_pad=false (default, zero MoE/attn padding tax!): every exact rows=2..max_verify_rows
//         for chains (is_tree=false) and rows=3..max_verify_rows for branching trees (is_tree=true),
//         both skip_idx_select=true (<2048) and skip_idx_select=false (>=2048, reuse_idx=drafter_sparse_reuse).
//       * bucket_pad=true (opt-in XEN_HY41_VERIFY_BUCKET=1): fixed {4, 8} masked tree buckets only.
inline std::vector<FullGraphPrewarmSpec> hy41_p0_prewarm_specs(bool has_drafter, int max_verify_rows,
                                                               bool drafter_sparse_reuse,
                                                               bool bucket_pad = false) {
  std::vector<FullGraphPrewarmSpec> specs;
  const int lim = std::clamp(max_verify_rows, 1, kVerifyGraphMaxRows);
  specs.reserve(has_drafter ? (bucket_pad ? 6u : static_cast<size_t>(2 + 4 * lim)) : 2u);
  // Plain M=1 decode (<2048 and >=2048)
  specs.push_back(FullGraphPrewarmSpec{1, false, true, false, false});
  specs.push_back(FullGraphPrewarmSpec{1, false, false, false, false});
  if (has_drafter) {
    if (bucket_pad) {
      const int buckets[2] = {kVerifyGraphBucketSmall, kVerifyGraphBucketLarge};
      for (int br : buckets) {
        if (br > lim) continue;
        specs.push_back(FullGraphPrewarmSpec{br, true, true, true, false});
        specs.push_back(FullGraphPrewarmSpec{br, true, false, true, drafter_sparse_reuse});
      }
    } else {
      // Exact linear chains rows=2..lim (zero padding overhead!)
      for (int r = 2; r <= lim; ++r) {
        specs.push_back(FullGraphPrewarmSpec{r, true, true, false, false});
        specs.push_back(FullGraphPrewarmSpec{r, true, false, false, drafter_sparse_reuse});
      }
      // Exact branching ZE trees rows=3..lim (a tree needs >= 3 nodes to branch)
      for (int r = 3; r <= lim; ++r) {
        specs.push_back(FullGraphPrewarmSpec{r, true, true, true, false});
        specs.push_back(FullGraphPrewarmSpec{r, true, false, true, drafter_sparse_reuse});
      }
    }
  }
  return specs;
}

}  // namespace xenithium::arch::hy41
