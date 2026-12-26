// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// Multi-card GPU bit-exact parity & 4K prefill microbench for P4-E row-sharded DSA indexer + compact 512-group BCS AllGather.

#include "arch/hy41/kernels.hpp"
#include "xenithium/arch/hy41/graph_bucket.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace xenithium;
using namespace xenithium::arch::hy41;

namespace {

#define CHECK(cond, msg)                                                                  \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "FAIL [%s] at %s:%d: %s\n", (msg), __FILE__, __LINE__, #cond); \
      return 1;                                                                           \
    }                                                                                     \
  } while (0)

double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

}  // namespace

int main() {
  l0::Loader loader = l0::Loader::open();
  const size_t n_devs = loader.devices().size();
  if (n_devs < 2) {
    std::fprintf(stderr, "SKIP: hy41-p4-b2-idx-gpu needs >= 2 GPUs (visible=%zu)\n", n_devs);
    return 77;
  }
  const int tp = (n_devs >= 4) ? 4 : 2;
  std::vector<size_t> ranks;
  for (int r = 0; r < tp; ++r) ranks.push_back(static_cast<size_t>(r));
  Fabric fab(loader, ranks, /*profiling=*/false);
  if (!fab.all_direct_peer()) {
    std::fprintf(stderr, "SKIP: cards are not direct P2P peers\n");
    return 77;
  }
  std::fprintf(stderr, "[INFO] hy41-p4-b2-idx-gpu: TP=%d direct-peer fabric ready\n", tp);

  constexpr int kMaxRows = 1024;
  constexpr int kMaxCtx = 4096;
  constexpr int kMaxGroups = kMaxCtx / 4;

  std::vector<sycl::queue *> qs(static_cast<size_t>(tp));
  std::vector<ze_command_list_handle_t> bcs_list(static_cast<size_t>(tp), nullptr);
  std::vector<ze_event_pool_handle_t> ev_pool(static_cast<size_t>(tp), nullptr);
  std::vector<ze_event_handle_t> ev0(static_cast<size_t>(tp), nullptr);
  std::vector<ze_event_handle_t> ev1(static_cast<size_t>(tp), nullptr);
  for (int r = 0; r < tp; ++r) {
    qs[static_cast<size_t>(r)] = &fab.compute(static_cast<size_t>(r));
    ze_command_queue_desc_t qd{};
    qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qd.ordinal = fab.copy(static_cast<size_t>(r)).ordinal();
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    CHECK(zeCommandListCreateImmediate(fab.ze_context(), fab.ze_device(static_cast<size_t>(r)),
                                       &qd, &bcs_list[static_cast<size_t>(r)]) == ZE_RESULT_SUCCESS, "bcs list");
    ze_event_pool_desc_t pd{};
    pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pd.count = 2;
    CHECK(zeEventPoolCreate(fab.ze_context(), &pd, 0, nullptr, &ev_pool[static_cast<size_t>(r)]) == ZE_RESULT_SUCCESS, "ev pool");
    ze_event_desc_t ed{};
    ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    ed.index = 0;
    CHECK(zeEventCreate(ev_pool[static_cast<size_t>(r)], &ed, &ev0[static_cast<size_t>(r)]) == ZE_RESULT_SUCCESS, "ev0");
    ed.index = 1;
    CHECK(zeEventCreate(ev_pool[static_cast<size_t>(r)], &ed, &ev1[static_cast<size_t>(r)]) == ZE_RESULT_SUCCESS, "ev1");
  }

  std::mt19937 rng(424242);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<bf16> h_q(static_cast<size_t>(kMaxRows) * 2048u);
  std::vector<float> h_hw(static_cast<size_t>(kMaxRows) * 16u);
  std::vector<bf16> h_gk(static_cast<size_t>(kMaxGroups) * 128u);
  for (auto &v : h_q) v = bf16(dist(rng));
  for (auto &v : h_hw) v = dist(rng);
  for (auto &v : h_gk) v = bf16(dist(rng));

  std::vector<bf16 *> d_q(static_cast<size_t>(tp)), d_gk(static_cast<size_t>(tp));
  std::vector<float *> d_hw(static_cast<size_t>(tp)), d_scores(static_cast<size_t>(tp));
  std::vector<int32_t *> d_slots(static_cast<size_t>(tp)), d_pos(static_cast<size_t>(tp));
  std::vector<int32_t *> d_ref(static_cast<size_t>(tp)), d_out(static_cast<size_t>(tp)), d_g512(static_cast<size_t>(tp));

  for (int r = 0; r < tp; ++r) {
    auto &q = *qs[static_cast<size_t>(r)];
    d_q[static_cast<size_t>(r)] = sycl::malloc_device<bf16>(h_q.size(), q);
    d_hw[static_cast<size_t>(r)] = sycl::malloc_device<float>(h_hw.size(), q);
    d_gk[static_cast<size_t>(r)] = sycl::malloc_device<bf16>(h_gk.size(), q);
    d_scores[static_cast<size_t>(r)] = sycl::malloc_device<float>(64u * static_cast<size_t>(kMaxGroups), q);
    d_slots[static_cast<size_t>(r)] = sycl::malloc_device<int32_t>(kMaxRows, q);
    d_pos[static_cast<size_t>(r)] = sycl::malloc_device<int32_t>(kMaxRows, q);
    d_ref[static_cast<size_t>(r)] = sycl::malloc_device<int32_t>(static_cast<size_t>(kMaxRows) * 2048u, q);
    d_out[static_cast<size_t>(r)] = sycl::malloc_device<int32_t>(static_cast<size_t>(kMaxRows) * 2048u, q);
    d_g512[static_cast<size_t>(r)] = static_cast<int32_t *>(fab.alloc_mailbox(static_cast<size_t>(r), static_cast<size_t>(kMaxRows) * 512u * sizeof(int32_t)));
    q.memcpy(d_q[static_cast<size_t>(r)], h_q.data(), h_q.size() * sizeof(bf16));
    q.memcpy(d_hw[static_cast<size_t>(r)], h_hw.data(), h_hw.size() * sizeof(float));
    q.memcpy(d_gk[static_cast<size_t>(r)], h_gk.data(), h_gk.size() * sizeof(bf16));
    q.wait();
  }

  for (int tr : {1021, 1024}) {
    std::vector<int32_t> h_slots(static_cast<size_t>(tr), 0);
    std::vector<int32_t> h_pos(static_cast<size_t>(tr));
    for (int i = 0; i < tr; ++i) h_pos[static_cast<size_t>(i)] = 2048 + i;
    for (int r = 0; r < tp; ++r) {
      qs[static_cast<size_t>(r)]->memcpy(d_slots[static_cast<size_t>(r)], h_slots.data(), static_cast<size_t>(tr) * 4u);
      qs[static_cast<size_t>(r)]->memcpy(d_pos[static_cast<size_t>(r)], h_pos.data(), static_cast<size_t>(tr) * 4u);
      qs[static_cast<size_t>(r)]->memset(d_ref[static_cast<size_t>(r)], 0, static_cast<size_t>(tr) * 2048u * 4u);
      qs[static_cast<size_t>(r)]->memset(d_out[static_cast<size_t>(r)], 0, static_cast<size_t>(tr) * 2048u * 4u);
      qs[static_cast<size_t>(r)]->wait();
    }

    k_idx_score_and_select(*qs[0], tr, kMaxCtx, kMaxGroups, d_q[0], d_hw[0], d_gk[0], d_slots[0], d_pos[0], d_scores[0], d_ref[0], 64);
    qs[0]->wait();

    auto run_sharded = [&]() {
      for (int r = 0; r < tp; ++r) {
        const auto sh = hy41_idx_row_shard(tr, r, tp);
        if (sh.count() > 0) {
          k_idx_score_and_select(*qs[static_cast<size_t>(r)], sh.count(), kMaxCtx, kMaxGroups,
                                 d_q[static_cast<size_t>(r)] + static_cast<size_t>(sh.begin) * 2048u,
                                 d_hw[static_cast<size_t>(r)] + static_cast<size_t>(sh.begin) * 16u,
                                 d_gk[static_cast<size_t>(r)],
                                 d_slots[static_cast<size_t>(r)] + sh.begin,
                                 d_pos[static_cast<size_t>(r)] + sh.begin,
                                 d_scores[static_cast<size_t>(r)], nullptr, 64,
                                 d_g512[static_cast<size_t>(r)] + static_cast<size_t>(sh.begin) * 512u);
        }
      }
      for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();

      if (tp == 2) {
        for (int r = 0; r < 2; ++r) {
          const auto sh = hy41_idx_row_shard(tr, r, 2);
          zeEventHostReset(ev0[static_cast<size_t>(r)]);
          zeCommandListAppendMemoryCopy(bcs_list[static_cast<size_t>(r)],
                                        d_g512[static_cast<size_t>(r ^ 1)] + static_cast<size_t>(sh.begin) * 512u,
                                        d_g512[static_cast<size_t>(r)] + static_cast<size_t>(sh.begin) * 512u,
                                        static_cast<size_t>(sh.count()) * 512u * 4u, ev0[static_cast<size_t>(r)], 0, nullptr);
        }
        for (int r = 0; r < 2; ++r) zeEventHostSynchronize(ev0[static_cast<size_t>(r)], UINT64_MAX);
      } else {
        for (int r = 0; r < 4; ++r) {
          const auto sh = hy41_idx_row_shard(tr, r, 4);
          zeEventHostReset(ev0[static_cast<size_t>(r)]);
          zeCommandListAppendMemoryCopy(bcs_list[static_cast<size_t>(r)],
                                        d_g512[static_cast<size_t>(r ^ 1)] + static_cast<size_t>(sh.begin) * 512u,
                                        d_g512[static_cast<size_t>(r)] + static_cast<size_t>(sh.begin) * 512u,
                                        static_cast<size_t>(sh.count()) * 512u * 4u, ev0[static_cast<size_t>(r)], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(ev0[static_cast<size_t>(r)], UINT64_MAX);
        for (int r = 0; r < 4; ++r) {
          const auto hh = hy41_idx_pair_half(tr, r, 4);
          zeEventHostReset(ev1[static_cast<size_t>(r)]);
          zeCommandListAppendMemoryCopy(bcs_list[static_cast<size_t>(r)],
                                        d_g512[static_cast<size_t>(r ^ 2)] + static_cast<size_t>(hh.begin) * 512u,
                                        d_g512[static_cast<size_t>(r)] + static_cast<size_t>(hh.begin) * 512u,
                                        static_cast<size_t>(hh.count()) * 512u * 4u, ev1[static_cast<size_t>(r)], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(ev1[static_cast<size_t>(r)], UINT64_MAX);
      }
      for (int r = 0; r < tp; ++r) {
        k_idx_expand_groups_to_2048(*qs[static_cast<size_t>(r)], tr, kMaxCtx,
                                    d_g512[static_cast<size_t>(r)], d_pos[static_cast<size_t>(r)], d_out[static_cast<size_t>(r)]);
      }
      for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
    };

    run_sharded();
    std::vector<int32_t> h_ref(static_cast<size_t>(tr) * 2048u);
    qs[0]->memcpy(h_ref.data(), d_ref[0], h_ref.size() * 4u).wait();
    for (int r = 0; r < tp; ++r) {
      std::vector<int32_t> h_got(static_cast<size_t>(tr) * 2048u);
      qs[static_cast<size_t>(r)]->memcpy(h_got.data(), d_out[static_cast<size_t>(r)], h_got.size() * 4u).wait();
      size_t diffs = 0;
      for (size_t i = 0; i < h_ref.size(); ++i) if (h_ref[i] != h_got[i]) ++diffs;
      CHECK(diffs == 0, "P4-E bit-exact parity across ranks");
    }
    std::fprintf(stderr, "[PARITY TP=%d tr=%d] 0/%zu diffs across all %d ranks (100%% BIT-EXACT!)\n", tp, tr, h_ref.size(), tp);

    if (tr == 1024) {
      const int kTiles = 24;
      const double t0 = now_ms();
      for (int i = 0; i < kTiles; ++i) {
        for (int r = 0; r < tp; ++r) {
          k_idx_score_and_select(*qs[static_cast<size_t>(r)], tr, kMaxCtx, kMaxGroups,
                                 d_q[static_cast<size_t>(r)], d_hw[static_cast<size_t>(r)], d_gk[static_cast<size_t>(r)],
                                 d_slots[static_cast<size_t>(r)], d_pos[static_cast<size_t>(r)], d_scores[static_cast<size_t>(r)],
                                 d_ref[static_cast<size_t>(r)], 64);
        }
        for (int r = 0; r < tp; ++r) qs[static_cast<size_t>(r)]->wait();
      }
      const double rep_ms = now_ms() - t0;

      const double t1 = now_ms();
      for (int i = 0; i < kTiles; ++i) run_sharded();
      const double sh_ms = now_ms() - t1;
      std::fprintf(stderr, "[BENCH  TP=%d 4K-24tiles] Replicated=%.1f ms vs Row-Sharded+BCS=%.1f ms -> %.2fx (%.1f ms saved!)\n",
                   tp, rep_ms, sh_ms, rep_ms / std::max(sh_ms, 1e-6), rep_ms - sh_ms);
    }
  }

  for (int r = 0; r < tp; ++r) {
    auto &q = *qs[static_cast<size_t>(r)];
    sycl::free(d_q[static_cast<size_t>(r)], q);
    sycl::free(d_hw[static_cast<size_t>(r)], q);
    sycl::free(d_gk[static_cast<size_t>(r)], q);
    sycl::free(d_scores[static_cast<size_t>(r)], q);
    sycl::free(d_slots[static_cast<size_t>(r)], q);
    sycl::free(d_pos[static_cast<size_t>(r)], q);
    sycl::free(d_ref[static_cast<size_t>(r)], q);
    sycl::free(d_out[static_cast<size_t>(r)], q);
    fab.release(d_g512[static_cast<size_t>(r)]);
    zeEventDestroy(ev0[static_cast<size_t>(r)]);
    zeEventDestroy(ev1[static_cast<size_t>(r)]);
    zeEventPoolDestroy(ev_pool[static_cast<size_t>(r)]);
    zeCommandListDestroy(bcs_list[static_cast<size_t>(r)]);
  }
  fab.drain();
  std::fprintf(stderr, "PASS: test_hy41_p4_b2_idx_gpu (TP=%d bit-exact parity + 4K BCS AllGather)\n", tp);
  return 0;
}
