// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/graph_bucket.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

using namespace xenithium::arch::hy41;

#define CHECK(cond)                                                           \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return 1;                                                               \
    }                                                                         \
  } while (0)

int main() {
  // 1) Row bucketing across all real_rows 0..16
  CHECK(hy41_verify_graph_bucket_rows(0, 0, 131072, 32) == 0);
  CHECK(hy41_verify_graph_bucket_rows(1, 0, 131072, 32) == 1);
  for (int r = 2; r <= 4; ++r) {
    CHECK(hy41_verify_graph_bucket_rows(r, 100, 131072, 32) == 4);
  }
  for (int r = 5; r <= 8; ++r) {
    CHECK(hy41_verify_graph_bucket_rows(r, 100, 131072, 32) == 8);
  }
  for (int r = 9; r <= 16; ++r) {
    CHECK(hy41_verify_graph_bucket_rows(r, 100, 131072, 32) == r);
  }

  // 2) Boundary safety near max_ctx and row_lim
  CHECK(hy41_verify_graph_bucket_rows(3, 131069, 131072, 32) == 3);  // 131069 + 4 > 131072 -> no pad
  CHECK(hy41_verify_graph_bucket_rows(3, 131068, 131072, 32) == 4);  // 131068 + 4 == 131072 -> safe
  CHECK(hy41_verify_graph_bucket_rows(5, 131065, 131072, 32) == 5);  // 131065 + 8 > 131072 -> no pad
  CHECK(hy41_verify_graph_bucket_rows(5, 131064, 131072, 32) == 8);  // 131064 + 8 == 131072 -> safe
  CHECK(hy41_verify_graph_bucket_rows(6, 100, 131072, 6) == 6);      // row_lim=6 < 8 -> no pad
  CHECK(hy41_verify_graph_bucket_rows(3, -1, 131072, 32) == 3);      // negative base_pos -> no pad

  // 3) Padded tree mask & rope_pos isolation (pure chain promoted to padded tree)
  {
    const int32_t toks[3] = {101, 202, 303};
    int32_t out_toks[4] = {};
    int32_t out_pars[4] = {};
    hy41_build_padded_verify_tree(3, 4, toks, nullptr, out_toks, out_pars);
    CHECK(out_toks[0] == 101 && out_toks[1] == 202 && out_toks[2] == 303 && out_toks[3] == 101);
    CHECK(out_pars[0] == -1 && out_pars[1] == 0 && out_pars[2] == 1 && out_pars[3] == 0);

    // Reconstruct causal tree masks and depths exactly as model.cpp::forward_batch does
    std::array<int, 4> depth{};
    std::array<uint16_t, 4> mask{};
    mask[0] = 1u;
    for (int r = 1; r < 4; ++r) {
      const int p = out_pars[r];
      depth[r] = depth[p] + 1;
      mask[r] = static_cast<uint16_t>(mask[p] | (1u << r));
    }
    // Real rows 0..2 have exact causal masks {0b0001, 0b0011, 0b0111} and ZERO bit set for dummy row 3!
    CHECK(mask[0] == 0x1u && mask[1] == 0x3u && mask[2] == 0x7u);
    CHECK((mask[0] & (1u << 3)) == 0u);
    CHECK((mask[1] & (1u << 3)) == 0u);
    CHECK((mask[2] & (1u << 3)) == 0u);
    // Dummy row 3 has depth=1 <= max_real_depth (2), so rope_pos never crosses pos=2048 ahead of real rows!
    CHECK(depth[3] == 1 && depth[3] <= depth[2]);
    CHECK(mask[3] == ((1u << 0) | (1u << 3)));
  }

  // 4) Padded branching ZE-8 tree (5 real rows -> 8 bucket rows)
  {
    const int32_t toks[5] = {10, 20, 30, 40, 50};
    const int32_t pars[5] = {-1, 0, 0, 1, 2};  // 2 branches from root 0
    int32_t out_toks[8] = {};
    int32_t out_pars[8] = {};
    hy41_build_padded_verify_tree(5, 8, toks, pars, out_toks, out_pars);
    for (int r = 0; r < 5; ++r) {
      CHECK(out_toks[r] == toks[r]);
      CHECK(out_pars[r] == pars[r]);
    }
    for (int r = 5; r < 8; ++r) {
      CHECK(out_toks[r] == toks[0]);
      CHECK(out_pars[r] == 0);
    }
    std::array<int, 8> depth{};
    std::array<uint16_t, 8> mask{};
    mask[0] = 1u;
    for (int r = 1; r < 8; ++r) {
      const int p = out_pars[r];
      depth[r] = depth[p] + 1;
      mask[r] = static_cast<uint16_t>(mask[p] | (1u << r));
    }
    const uint16_t pad_bits = static_cast<uint16_t>((1u << 5) | (1u << 6) | (1u << 7));
    for (int r = 0; r < 5; ++r) {
      CHECK((mask[r] & pad_bits) == 0u);
    }
    // Check exact branch masks: row 3 attends {0,1,3}, row 4 attends {0,2,4}
    CHECK(mask[3] == ((1u << 0) | (1u << 1) | (1u << 3)));
    CHECK(mask[4] == ((1u << 0) | (1u << 2) | (1u << 4)));
    for (int r = 5; r < 8; ++r) {
      CHECK(depth[r] == 1);
      CHECK(mask[r] == static_cast<uint16_t>((1u << 0) | (1u << r)));
    }
  }

  // 5) Boot pre-warm specs
  {
    const auto s_plain = hy41_p0_prewarm_specs(false, 8, true);
    CHECK(s_plain.size() == 2);
    CHECK(s_plain[0].rows == 1 && !s_plain[0].compute_logits_all && s_plain[0].skip_idx_select && !s_plain[0].is_tree);
    CHECK(s_plain[1].rows == 1 && !s_plain[1].compute_logits_all && !s_plain[1].skip_idx_select && !s_plain[1].is_tree);

    // Default exact 1..8 pre-warm: 2 (M=1) + 14 (chains 2..8 x 2) + 12 (trees 3..8 x 2) = 28 graphs, zero padding!
    const auto s_exact = hy41_p0_prewarm_specs(true, 8, true, false);
    CHECK(s_exact.size() == 28);
    CHECK(s_exact[2].rows == 2 && s_exact[2].compute_logits_all && s_exact[2].skip_idx_select && !s_exact[2].is_tree && !s_exact[2].reuse_idx);
    CHECK(s_exact[3].rows == 2 && s_exact[3].compute_logits_all && !s_exact[3].skip_idx_select && !s_exact[3].is_tree && s_exact[3].reuse_idx);
    CHECK(s_exact[16].rows == 3 && s_exact[16].compute_logits_all && s_exact[16].skip_idx_select && s_exact[16].is_tree && !s_exact[16].reuse_idx);
    CHECK(s_exact[27].rows == 8 && s_exact[27].compute_logits_all && !s_exact[27].skip_idx_select && s_exact[27].is_tree && s_exact[27].reuse_idx);

    // Opt-in bucket_pad=true: 6 graphs (1, 4, 8)
    const auto s_draft = hy41_p0_prewarm_specs(true, 8, true, true);
    CHECK(s_draft.size() == 6);
    CHECK(s_draft[2].rows == 4 && s_draft[2].compute_logits_all && s_draft[2].skip_idx_select && s_draft[2].is_tree && !s_draft[2].reuse_idx);
    CHECK(s_draft[3].rows == 4 && s_draft[3].compute_logits_all && !s_draft[3].skip_idx_select && s_draft[3].is_tree && s_draft[3].reuse_idx);
    CHECK(s_draft[4].rows == 8 && s_draft[4].compute_logits_all && s_draft[4].skip_idx_select && s_draft[4].is_tree && !s_draft[4].reuse_idx);
    CHECK(s_draft[5].rows == 8 && s_draft[5].compute_logits_all && !s_draft[5].skip_idx_select && s_draft[5].is_tree && s_draft[5].reuse_idx);

    const auto s_draft_noreuse = hy41_p0_prewarm_specs(true, 8, false, true);
    CHECK(s_draft_noreuse.size() == 6);
    CHECK(!s_draft_noreuse[3].reuse_idx && !s_draft_noreuse[5].reuse_idx);
  }

  // 6) P4-C single-graph policy & P4-E row-sharding partition exactness (TP=2 & TP=4, prime & power-of-2 tr!)
  {
    CHECK(hy41_use_single_full_graph(-1, 1, true, true, true, false, true));   // auto + mlocked + rows=1 -> single graph
    CHECK(!hy41_use_single_full_graph(-1, 8, true, true, true, false, true));  // auto + mlocked + rows=8 -> 3-stage async+slab
    CHECK(!hy41_use_single_full_graph(-1, 1, true, false, true, false, true)); // auto + non-mlocked mmap -> 3-stage async
    CHECK(hy41_use_single_full_graph(1, 8, true, false, true, false, true));   // force ON + mmap -> single graph
    CHECK(!hy41_use_single_full_graph(0, 1, true, true, true, false, true));   // force OFF
    CHECK(!hy41_use_single_full_graph(1, 1, false, true, true, false, true));  // pread -> 3-stage fallback
    CHECK(!hy41_use_single_full_graph(1, 1, true, true, true, true, true));    // hybrid cold experts -> hybrid graphs
    CHECK(!hy41_use_single_full_graph(1, 17, true, true, true, false, true));  // rows>16 -> never single graph

    for (int tp : {2, 4}) {
      for (int tr : {1, 2, 3, 4, 17, 33, 255, 1021, 1024, 4096}) {
        int covered = 0;
        int prev_end = 0;
        for (int r = 0; r < tp; ++r) {
          const auto sh = hy41_idx_row_shard(tr, r, tp);
          CHECK(sh.begin == prev_end);
          CHECK(sh.end >= sh.begin);
          covered += sh.count();
          prev_end = sh.end;
        }
        CHECK(covered == tr && prev_end == tr);
        if (tp == 4) {
          const auto h0 = hy41_idx_pair_half(tr, 0, 4);
          const auto h1 = hy41_idx_pair_half(tr, 1, 4);
          const auto h2 = hy41_idx_pair_half(tr, 2, 4);
          const auto h3 = hy41_idx_pair_half(tr, 3, 4);
          CHECK(h0.begin == 0 && h0.begin == h1.begin && h0.end == h1.end);
          CHECK(h2.begin == h0.end && h2.begin == h3.begin && h2.end == h3.end && h2.end == tr);
        }
      }
    }
  }

  // 7) P0 (v1.5.8) HybridRowGraphs !is_prefill guard + bucket cap <= 8 + rows==1 OOM preservation
  {
    // 7a. !is_prefill guard: prefill / prefix-cache delta tails (rows=1..16) MUST NEVER enter HybridRowGraphs
    for (int r = 1; r <= 16; ++r) {
      CHECK(!hy41_allow_hybrid_graph_step(/*ran_full_graph=*/false, /*is_prefill=*/true,
                                          /*use_graphs=*/true, /*do_prof=*/false, /*has_dump_taps=*/false, r));
      CHECK(hy41_allow_hybrid_graph_step(/*ran_full_graph=*/false, /*is_prefill=*/false,
                                         /*use_graphs=*/true, /*do_prof=*/false, /*has_dump_taps=*/false, r));
    }
    CHECK(!hy41_allow_hybrid_graph_step(false, false, true, false, false, 0));
    CHECK(!hy41_allow_hybrid_graph_step(false, false, true, false, false, 17));
    CHECK(!hy41_allow_hybrid_graph_step(true, false, true, false, false, 1));
    CHECK(!hy41_allow_hybrid_graph_step(false, false, false, false, false, 1));
    CHECK(!hy41_allow_hybrid_graph_step(false, false, true, true, false, 1));
    CHECK(!hy41_allow_hybrid_graph_step(false, false, true, false, true, 1));

    // 7b. Bucket cap <= 8: rare uncached rows > 1 shapes are rejected cleanly once size == 8
    std::map<int, int> fake_hg;
    const int k_r1_skip = hy41_hybrid_graph_key(1, true, false, false);
    const int k_r1_full = hy41_hybrid_graph_key(1, false, false, false);
    CHECK(hy41_hybrid_graph_key_is_rows1(k_r1_skip));
    CHECK(hy41_hybrid_graph_key_is_rows1(k_r1_full));
    CHECK(!hy41_hybrid_graph_key_is_rows1(hy41_hybrid_graph_key(2, true, false, false)));
    CHECK(!hy41_hybrid_graph_key_is_rows1(hy41_hybrid_graph_key(8, false, true, true)));

    // Fill 8 non-rows1 buckets first (e.g., speculative trees / copy-lookup chains)
    for (int r = 2; r <= 9; ++r) {
      const int k = hy41_hybrid_graph_key(r, true, r >= 3, false);
      CHECK(hy41_prepare_hybrid_graph_insert(fake_hg, k, r, kMaxHybridGraphBuckets));
      fake_hg.emplace(k, r);
    }
    CHECK(fake_hg.size() == kMaxHybridGraphBuckets);

    // 9th distinct rows > 1 shape MUST be rejected (returns false -> direct execution)
    const int k_r10 = hy41_hybrid_graph_key(10, true, false, false);
    CHECK(!hy41_prepare_hybrid_graph_insert(fake_hg, k_r10, 10, kMaxHybridGraphBuckets));
    CHECK(fake_hg.size() == kMaxHybridGraphBuckets);

    // Already-cached key MUST still return true
    const int k_r4 = hy41_hybrid_graph_key(4, true, true, false);
    CHECK(hy41_prepare_hybrid_graph_insert(fake_hg, k_r4, 4, kMaxHybridGraphBuckets));

    // rows == 1 MUST ALWAYS be allowed even when at cap (evicting 1 non-rows1 bucket to stay <= 8)
    CHECK(hy41_prepare_hybrid_graph_insert(fake_hg, k_r1_skip, 1, kMaxHybridGraphBuckets));
    fake_hg.emplace(k_r1_skip, 1);
    CHECK(fake_hg.size() == kMaxHybridGraphBuckets);
    CHECK(hy41_prepare_hybrid_graph_insert(fake_hg, k_r1_full, 1, kMaxHybridGraphBuckets));
    fake_hg.emplace(k_r1_full, 1);
    CHECK(fake_hg.size() == kMaxHybridGraphBuckets);

    // 7c. OOM eviction: clears all non-rows1 buckets while strictly preserving all rows==1 buckets
    const size_t evicted = hy41_evict_non_rows1_hybrid_graphs(fake_hg);
    CHECK(evicted == kMaxHybridGraphBuckets - 2u);
    CHECK(fake_hg.size() == 2u);
    CHECK(fake_hg.count(k_r1_skip) == 1u && fake_hg.count(k_r1_full) == 1u);

    // 7d. Strict cap invariant when map is full of ONLY rows==1 entries + out-of-range rows rejected
    std::map<int, int> all_r1;
    const int r1_keys[4] = {
        hy41_hybrid_graph_key(1, false, false, false),
        hy41_hybrid_graph_key(1, true, false, false),
        hy41_hybrid_graph_key(1, false, false, true),
        hy41_hybrid_graph_key(1, true, false, true),
    };
    for (int k : r1_keys) {
      CHECK(hy41_prepare_hybrid_graph_insert(all_r1, k, 1, /*max_buckets=*/4u));
      all_r1.emplace(k, 1);
    }
    CHECK(all_r1.size() == 4u);
    const int k_r1_extra = hy41_hybrid_graph_key(1, false, true, false);
    CHECK(!hy41_prepare_hybrid_graph_insert(all_r1, k_r1_extra, 1, /*max_buckets=*/4u));
    CHECK(all_r1.size() == 4u);
    CHECK(!hy41_prepare_hybrid_graph_insert(all_r1, hy41_hybrid_graph_key(17, true, false, false), 17, 8u));
    CHECK(!hy41_prepare_hybrid_graph_insert(all_r1, 0, 0, 8u));
  }

  std::printf("PASS: test_hy41_p0_graph_bucket_host (all bucketing, mask isolation, boundary & prewarm checks)\n");
  return 0;
}
