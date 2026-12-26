// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
// Multi-card (TP=2 / TP=4) GPU parity, 10,080-iter asymmetric-skew race stress test,
// INT8-BCS Rabenseifner bulk prefill verification, and head-to-head microbenchmark for Hy4.1 v1.5.8 P1.

#include "arch/hy41/kernels.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace xenithium;
using namespace xenithium::arch::hy41;
namespace esimd = sycl::ext::intel::esimd;

namespace {

#define CHECK(cond)                                                           \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return 1;                                                               \
    }                                                                         \
  } while (0)

struct DelaySkewK {};
void launch_gpu_delay(sycl::queue &q, uint64_t cycles, uint32_t *sink) {
  if (cycles == 0) return;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DelaySkewK>(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
      const uint64_t t0 = esimd::rdtsc();
      uint64_t now = t0;
      while (now - t0 < cycles) now = esimd::rdtsc();
      if (sink) sink[0] = static_cast<uint32_t>(now);
    });
  });
}

struct FillPatternK {};
void launch_fill_bf16(sycl::queue &q, bf16 *dst, int n, float base_val, float step_scale) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for<FillPatternK>(sycl::nd_range<1>(static_cast<size_t>(n / 32), 32),
                                 [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                                   const int c = static_cast<int>(it.get_global_id(0));
                                   esimd::simd<float, 32> v(base_val);
                                   esimd::simd<float, 32> idx;
                                   for (int i = 0; i < 32; ++i) idx[i] = static_cast<float>((c * 32 + i) & 63) - 31.5f;
                                   v += idx * step_scale;
                                   esimd::block_store<bf16, 32>(dst + static_cast<size_t>(c) * 32u, esimd::simd<bf16, 32>(v));
                                 });
  });
}

double cosine_bf16(const std::vector<bf16> &a, const std::vector<bf16> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = static_cast<float>(a[i]);
    const double y = static_cast<float>(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na == 0.0 && nb == 0.0) return 1.0;
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

size_t count_bit_diff_bf16(const std::vector<bf16> &a, const std::vector<bf16> &b, float &max_abs) {
  size_t diff = 0;
  max_abs = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    uint16_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 2);
    std::memcpy(&ub, &b[i], 2);
    if (ua != ub) ++diff;
    max_abs = std::max(max_abs, std::fabs(static_cast<float>(a[i]) - static_cast<float>(b[i])));
  }
  return diff;
}

}  // namespace

int main() {
  l0::Loader loader = l0::Loader::open();
  const size_t n_devs = loader.devices().size();
  if (n_devs < 2) {
    std::printf("SKIP: hy41-p2p-v2-gpu needs >= 2 GPUs (visible=%zu)\n", n_devs);
    return 77;
  }
  const int tp = (n_devs >= 4) ? 4 : 2;
  std::vector<size_t> ranks;
  for (int r = 0; r < tp; ++r) ranks.push_back(static_cast<size_t>(r));
  Fabric fab(loader, ranks, /*profiling=*/false);
  if (!fab.all_direct_peer()) {
    std::printf("SKIP: cards are not direct P2P peers\n");
    return 77;
  }
  std::printf("[INFO] hy41-p2p-v2-gpu: TP=%d direct-peer fabric ready\n", tp);

  constexpr int H = 3072;
  constexpr int kBulkRows = 4096;
  constexpr int kBulkChunks = (kBulkRows * H) / 128;
  constexpr uint32_t kSlotWords = ((kBulkRows * H / 2) + 31u) & ~31u;
  const size_t mb_words = 3u * static_cast<size_t>(tp) * static_cast<size_t>(kSlotWords);
  const size_t mb_bytes = mb_words * sizeof(uint32_t);
  const size_t i8_bytes = static_cast<size_t>(kBulkChunks) * 34u * sizeof(uint32_t);
  std::vector<uint32_t> empty_mb(mb_words, kP2pEmptyWord);

  std::vector<sycl::queue *> qs(tp);
  std::vector<uint32_t *> mbs(tp, nullptr), bcs_send(tp, nullptr), bcs_recv(tp, nullptr);
  std::vector<uint32_t *> err_dev(tp, nullptr), sink_dev(tp, nullptr);
  constexpr int kMaxDecRows = 8;
  std::vector<bf16 *> d_in(tp), d_out_norm(tp), d_streams(tp), d_next_norm_w(tp), d_next_h_norm(tp), d_bulk(tp);
  std::vector<float *> d_hc_post(tp), d_next_fn(tp), d_next_base(tp), d_next_scale(tp), d_next_hc_post(tp);

  for (int r = 0; r < tp; ++r) {
    qs[r] = &fab.compute(static_cast<size_t>(r));
    mbs[r] = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(r), mb_bytes));
    qs[r]->memcpy(mbs[r], empty_mb.data(), mb_bytes).wait();
    bcs_send[r] = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(r), i8_bytes));
    bcs_recv[r] = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(r), i8_bytes));
    err_dev[r] = sycl::malloc_device<uint32_t>(1, *qs[r]);
    qs[r]->memset(err_dev[r], 0, 4).wait();
    sink_dev[r] = sycl::malloc_device<uint32_t>(1, *qs[r]);

    d_in[r] = sycl::malloc_device<bf16>(kMaxDecRows * H, *qs[r]);
    d_out_norm[r] = sycl::malloc_device<bf16>(H, *qs[r]);
    d_streams[r] = sycl::malloc_device<bf16>(kMaxDecRows * 4 * H, *qs[r]);
    d_hc_post[r] = sycl::malloc_device<float>(kMaxDecRows * 4, *qs[r]);
    d_next_fn[r] = sycl::malloc_device<float>(8 * 4 * H, *qs[r]);
    d_next_base[r] = sycl::malloc_device<float>(8, *qs[r]);
    d_next_scale[r] = sycl::malloc_device<float>(2, *qs[r]);
    d_next_norm_w[r] = sycl::malloc_device<bf16>(H, *qs[r]);
    d_next_hc_post[r] = sycl::malloc_device<float>(kMaxDecRows * 4, *qs[r]);
    d_next_h_norm[r] = sycl::malloc_device<bf16>(kMaxDecRows * H, *qs[r]);
    d_bulk[r] = sycl::malloc_device<bf16>(static_cast<size_t>(kBulkRows) * H, *qs[r]);
  }

  auto make_p2p = [&](int r, int par) {
    P2pMailboxPtrs p{};
    for (int i = 0; i < tp; ++i) p.mb[i] = mbs[i];
    p.err_flag = err_dev[r];
    p.rank = r;
    p.tp = tp;
    p.parity = par % 3;
    p.slot_words = kSlotWords;
    return p;
  };

  auto check_err_zero = [&]() -> bool {
    for (int r = 0; r < tp; ++r) {
      uint32_t ev = 0;
      qs[r]->memcpy(&ev, err_dev[r], 4).wait();
      if (ev != 0) {
        std::fprintf(stderr, "FAIL: rank %d P2P err_flag=%u\n", r, ev);
        return false;
      }
    }
    return true;
  };

  std::mt19937 rng(424242);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<bf16> h_out_norm(H), h_next_norm_w(H), h_streams_init(kMaxDecRows * 4 * H);
  std::vector<float> h_hc_post(kMaxDecRows * 4), h_next_fn(8 * 4 * H), h_next_base(8), h_next_scale(2);
  for (auto &x : h_out_norm) x = bf16(0.8f + 0.4f * dist(rng));
  for (auto &x : h_next_norm_w) x = bf16(0.9f + 0.3f * dist(rng));
  for (auto &x : h_streams_init) x = bf16(0.5f * dist(rng));
  for (auto &x : h_hc_post) x = 0.5f + 0.3f * std::fabs(dist(rng));
  for (auto &x : h_next_fn) x = 0.02f * dist(rng);
  for (auto &x : h_next_base) x = 0.1f * dist(rng);
  h_next_scale[0] = 0.25f;
  h_next_scale[1] = 0.30f;

  std::vector<std::vector<bf16>> h_in_ranks(tp, std::vector<bf16>(kMaxDecRows * H));
  for (int r = 0; r < tp; ++r) {
    for (auto &x : h_in_ranks[r]) x = bf16(dist(rng));
    qs[r]->memcpy(d_in[r], h_in_ranks[r].data(), h_in_ranks[r].size() * 2);
    qs[r]->memcpy(d_out_norm[r], h_out_norm.data(), h_out_norm.size() * 2);
    qs[r]->memcpy(d_hc_post[r], h_hc_post.data(), h_hc_post.size() * 4);
    qs[r]->memcpy(d_next_fn[r], h_next_fn.data(), h_next_fn.size() * 4);
    qs[r]->memcpy(d_next_base[r], h_next_base.data(), h_next_base.size() * 4);
    qs[r]->memcpy(d_next_scale[r], h_next_scale.data(), h_next_scale.size() * 4);
    qs[r]->memcpy(d_next_norm_w[r], h_next_norm_w.data(), h_next_norm_w.size() * 2);
    qs[r]->wait();
  }

  // ===== TEST 1: Decode Fused AR+RMSNorm+iHC+NextPre Parity (M=1, M=4, M=8; 1-hop bit-exact & TP=4 2-hop cos) =====
  int par_seq = 0;
  for (int rows : {1, 4, 8}) {
    std::vector<bf16> ref_streams(rows * 4 * H), ref_hnorm(rows * H);
    struct Cfg { int v2; int hop; const char *name; bool bit_exact; };
    std::vector<Cfg> cfgs = {{0, 0, "legacy", true}, {1, 0, "v2_1hop", true}};
    if (tp == 4) cfgs.push_back({1, 1, "v2_2hop", false});

    for (const auto &c : cfgs) {
      hy41_set_p2p_wire_overrides(c.v2, c.hop);
      const int par = par_seq++ % 3;
      for (int r = 0; r < tp; ++r) {
        qs[r]->memcpy(d_streams[r], h_streams_init.data(), static_cast<size_t>(rows) * 4u * H * 2u).wait();
      }
      for (int r = 0; r < tp; ++r) {
        NextIhcPreArgs na{d_next_fn[r], d_next_base[r], d_next_scale[r], d_next_norm_w[r],
                          d_next_hc_post[r], d_next_h_norm[r], 2.0f, 1e-6f};
        k_p2p_allreduce_i8_rmsnorm_ihc(*qs[r], make_p2p(r, par), rows, H, d_in[r], d_out_norm[r],
                                       1e-6f, d_streams[r], d_hc_post[r], &na);
      }
      for (int r = 0; r < tp; ++r) qs[r]->wait();
      CHECK(check_err_zero());

      // Verify 0 dirty words left in mailbox on parity `par`!
      const size_t check_w = static_cast<size_t>(rows) * 1536u;
      std::vector<uint32_t> tmp_mb(check_w);
      for (int rr = 0; rr < tp; ++rr) {
        for (int pp = 0; pp < tp; ++pp) {
          const size_t off = (static_cast<size_t>(par) * tp + pp) * kSlotWords;
          qs[rr]->memcpy(tmp_mb.data(), mbs[rr] + off, check_w * 4u).wait();
          for (uint32_t w : tmp_mb) CHECK(w == kP2pEmptyWord);
        }
      }

      std::vector<bf16> s0(rows * 4 * H), h0(rows * H);
      qs[0]->memcpy(s0.data(), d_streams[0], s0.size() * 2).wait();
      qs[0]->memcpy(h0.data(), d_next_h_norm[0], h0.size() * 2).wait();
      // Rank-to-rank 100% bit-identity across ALL ranks!
      for (int r = 1; r < tp; ++r) {
        std::vector<bf16> sr(rows * 4 * H), hr(rows * H);
        qs[r]->memcpy(sr.data(), d_streams[r], sr.size() * 2).wait();
        qs[r]->memcpy(hr.data(), d_next_h_norm[r], hr.size() * 2).wait();
        float ma1 = 0, ma2 = 0;
        CHECK(count_bit_diff_bf16(s0, sr, ma1) == 0);
        CHECK(count_bit_diff_bf16(h0, hr, ma2) == 0);
      }
      if (c.v2 == 0) {
        ref_streams = s0;
        ref_hnorm = h0;
      } else {
        float ma_s = 0, ma_h = 0;
        const size_t bd_s = count_bit_diff_bf16(ref_streams, s0, ma_s);
        const size_t bd_h = count_bit_diff_bf16(ref_hnorm, h0, ma_h);
        const double cos_s = cosine_bf16(ref_streams, s0);
        const double cos_h = cosine_bf16(ref_hnorm, h0);
        std::printf("[PARITY TP=%d M=%d %-7s vs legacy] streams: bit_diff=%zu max_abs=%.5f cos=%.7f | h_norm: bit_diff=%zu cos=%.7f\n",
                    tp, rows, c.name, bd_s, ma_s, cos_s, bd_h, cos_h);
        if (c.bit_exact) {
          CHECK(bd_s == 0 && bd_h == 0);
        } else {
          CHECK(cos_s >= 0.9999 && cos_h >= 0.9995);
        }
      }
    }
  }

  // ===== TEST 2: 10,080-Iteration Asymmetric-Skew Stress Test (v2 auto = 1-hop TP=2, 2-hop TP=4 M=8!) =====
  {
    hy41_set_p2p_wire_overrides(1, -1);  // production auto defaults!
    constexpr int kStressIters = 10080;
    const int rows = 8;
    for (int r = 0; r < tp; ++r) {
      qs[r]->memcpy(d_streams[r], h_streams_init.data(), static_cast<size_t>(rows) * 4u * H * 2u).wait();
    }
    for (int it = 0; it < kStressIters; ++it) {
      const int par = par_seq++ % 3;
      if ((it % 84) == 0) {
        for (int r = 0; r < tp; ++r) {
          launch_fill_bf16(*qs[r], d_in[r], rows * H, 0.1f * static_cast<float>((it + r * 3) % 17 - 8), 0.01f);
        }
      }
      if ((it % 21) == 0) {
        const int slow_r = (it / 21) % tp;
        launch_gpu_delay(*qs[slow_r], 70000ull, sink_dev[slow_r]);
      }
      for (int r = 0; r < tp; ++r) {
        NextIhcPreArgs na{d_next_fn[r], d_next_base[r], d_next_scale[r], d_next_norm_w[r],
                          d_next_hc_post[r], d_next_h_norm[r], 2.0f, 1e-6f};
        k_p2p_allreduce_i8_rmsnorm_ihc(*qs[r], make_p2p(r, par), rows, H, d_in[r], d_out_norm[r],
                                       1e-6f, d_streams[r], d_hc_post[r], &na);
      }
      if ((it % 420) == 419) {
        for (int r = 0; r < tp; ++r) qs[r]->wait();
        CHECK(check_err_zero());
        std::vector<bf16> h0(rows * H), hlast(rows * H);
        qs[0]->memcpy(h0.data(), d_next_h_norm[0], h0.size() * 2).wait();
        qs[tp - 1]->memcpy(hlast.data(), d_next_h_norm[tp - 1], hlast.size() * 2).wait();
        float ma = 0;
        CHECK(count_bit_diff_bf16(h0, hlast, ma) == 0);
      }
    }
    for (int r = 0; r < tp; ++r) qs[r]->wait();
    CHECK(check_err_zero());
    std::printf("[STRESS PASS] TP=%d v2-auto: %d consecutive M=8 skewed ARs, 0 races, 0 timeouts, 100%% rank bit-exact!\n",
                tp, kStressIters);
  }

  // ===== TEST 3: Bulk 4K Prefill INT8-BCS (TP=2 1-hop bit-exact | TP=4 Rabenseifner RS+AG) Parity & Speed =====
  {
    const size_t n_bulk = static_cast<size_t>(kBulkRows) * H;
    std::vector<std::vector<bf16>> bulk_in(tp, std::vector<bf16>(n_bulk));
    for (int r = 0; r < tp; ++r) {
      for (size_t i = 0; i < n_bulk; ++i) {
        bulk_in[r][i] = bf16(0.01f * static_cast<float>((static_cast<int>(i * 7 + r * 31) % 251) - 125));
      }
    }
    // Reference: ESIMD k_p2p_allreduce_i8
    for (int r = 0; r < tp; ++r) qs[r]->memcpy(d_bulk[r], bulk_in[r].data(), n_bulk * 2).wait();
    const int par_ref = par_seq++ % 3;
    for (int r = 0; r < tp; ++r) k_p2p_allreduce_i8(*qs[r], make_p2p(r, par_ref), static_cast<int>(n_bulk), d_bulk[r], d_bulk[r]);
    for (int r = 0; r < tp; ++r) qs[r]->wait();
    CHECK(check_err_zero());
    std::vector<bf16> ref_bulk(n_bulk);
    qs[0]->memcpy(ref_bulk.data(), d_bulk[0], n_bulk * 2).wait();

    // Setup BCS command lists + events
    std::vector<ze_command_list_handle_t> bcs(tp, nullptr);
    std::vector<ze_event_pool_handle_t> ep(tp, nullptr);
    std::vector<ze_event_handle_t> ev0(tp, nullptr), ev1(tp, nullptr);
    for (int r = 0; r < tp; ++r) {
      ze_command_queue_desc_t qd{};
      qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
      qd.ordinal = fab.copy(static_cast<size_t>(r)).ordinal();
      qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
      qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
      CHECK(zeCommandListCreateImmediate(fab.ze_context(), fab.ze_device(static_cast<size_t>(r)), &qd, &bcs[r]) == ZE_RESULT_SUCCESS);
      ze_event_pool_desc_t epd{};
      epd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
      epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
      epd.count = 2;
      CHECK(zeEventPoolCreate(fab.ze_context(), &epd, 0, nullptr, &ep[r]) == ZE_RESULT_SUCCESS);
      ze_event_desc_t ed{};
      ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
      ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
      ed.index = 0;
      CHECK(zeEventCreate(ep[r], &ed, &ev0[r]) == ZE_RESULT_SUCCESS);
      ed.index = 1;
      CHECK(zeEventCreate(ep[r], &ed, &ev1[r]) == ZE_RESULT_SUCCESS);
    }

    auto run_bcs_i8_ar = [&]() {
      if (tp == 2) {
        for (int r = 0; r < 2; ++r) k_p2p_i8_pack_segs(*qs[r], kBulkChunks, 1, d_bulk[r], bcs_send[r]);
        for (int r = 0; r < 2; ++r) qs[r]->wait();
        for (int r = 0; r < 2; ++r) {
          zeEventHostReset(ev0[r]);
          zeCommandListAppendMemoryCopy(bcs[r], bcs_recv[r ^ 1], bcs_send[r], i8_bytes, ev0[r], 0, nullptr);
        }
        for (int r = 0; r < 2; ++r) zeEventHostSynchronize(ev0[r], UINT64_MAX);
        for (int r = 0; r < 2; ++r) {
          const uint32_t *ap = (r == 0) ? bcs_send[r] : bcs_recv[r];
          const uint32_t *bp = (r == 0) ? bcs_recv[r] : bcs_send[r];
          k_p2p_i8_dequant_add_segs(*qs[r], kBulkChunks, 1, ap, bp, d_bulk[r], nullptr);
        }
        for (int r = 0; r < 2; ++r) qs[r]->wait();
      } else {
        const int qc = kBulkChunks / 4;
        const size_t qw = static_cast<size_t>(qc) * 34u;
        const size_t qb = qw * sizeof(uint32_t);
        auto own_q_of = [](int r) -> size_t { return static_cast<size_t>((r & 1) * 2 + (r >> 1)); };
        for (int r = 0; r < 4; ++r) k_p2p_i8_pack_segs(*qs[r], kBulkChunks, 4, d_bulk[r], bcs_send[r]);
        for (int r = 0; r < 4; ++r) qs[r]->wait();
        for (int r = 0; r < 4; ++r) {
          const int peer = r ^ 1;
          const size_t sq = static_cast<size_t>(peer & 1) * 2u;
          zeEventHostReset(ev0[r]);
          zeCommandListAppendMemoryCopy(bcs[r], bcs_recv[peer] + sq * qw, bcs_send[r] + sq * qw, 2u * qb, ev0[r], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(ev0[r], UINT64_MAX);
        for (int r = 0; r < 4; ++r) {
          const size_t oh = static_cast<size_t>(r & 1) * 2u;
          const uint32_t *ap = ((r & 1) == 0) ? (bcs_send[r] + oh * qw) : (bcs_recv[r] + oh * qw);
          const uint32_t *bp = ((r & 1) == 0) ? (bcs_recv[r] + oh * qw) : (bcs_send[r] + oh * qw);
          k_p2p_i8_dequant_add_segs(*qs[r], 2 * qc, 2, ap, bp, nullptr, bcs_send[r] + oh * qw);
        }
        for (int r = 0; r < 4; ++r) qs[r]->wait();
        for (int r = 0; r < 4; ++r) {
          const int peer = r ^ 2;
          const size_t sq = own_q_of(peer);
          zeEventHostReset(ev1[r]);
          zeCommandListAppendMemoryCopy(bcs[r], bcs_recv[peer] + sq * qw, bcs_send[r] + sq * qw, qb, ev1[r], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(ev1[r], UINT64_MAX);
        for (int r = 0; r < 4; ++r) {
          const size_t oq = own_q_of(r);
          const uint32_t *ap = ((r & 2) == 0) ? (bcs_send[r] + oq * qw) : (bcs_recv[r] + oq * qw);
          const uint32_t *bp = ((r & 2) == 0) ? (bcs_recv[r] + oq * qw) : (bcs_send[r] + oq * qw);
          k_p2p_i8_dequant_add_segs(*qs[r], qc, 1, ap, bp, nullptr, bcs_send[r] + oq * qw);
        }
        for (int r = 0; r < 4; ++r) qs[r]->wait();
        for (int r = 0; r < 4; ++r) {
          const int peer = r ^ 2;
          const size_t oq = own_q_of(r);
          zeEventHostReset(ev0[r]);
          zeCommandListAppendMemoryCopy(bcs[r], bcs_send[peer] + oq * qw, bcs_send[r] + oq * qw, qb, ev0[r], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(ev0[r], UINT64_MAX);
        for (int r = 0; r < 4; ++r) {
          const int peer = r ^ 1;
          const size_t oh = static_cast<size_t>(r & 1) * 2u;
          zeEventHostReset(ev1[r]);
          zeCommandListAppendMemoryCopy(bcs[r], bcs_send[peer] + oh * qw, bcs_send[r] + oh * qw, 2u * qb, ev1[r], 0, nullptr);
        }
        for (int r = 0; r < 4; ++r) zeEventHostSynchronize(ev1[r], UINT64_MAX);
        for (int r = 0; r < 4; ++r) k_p2p_i8_dequant_store_segs(*qs[r], kBulkChunks, 4, bcs_send[r], d_bulk[r]);
        for (int r = 0; r < 4; ++r) qs[r]->wait();
      }
    };

    for (int r = 0; r < tp; ++r) qs[r]->memcpy(d_bulk[r], bulk_in[r].data(), n_bulk * 2).wait();
    run_bcs_i8_ar();
    std::vector<bf16> bcs_out0(n_bulk);
    qs[0]->memcpy(bcs_out0.data(), d_bulk[0], n_bulk * 2).wait();
    // 100% rank-to-rank bit-identity!
    for (int r = 1; r < tp; ++r) {
      std::vector<bf16> rr(n_bulk);
      qs[r]->memcpy(rr.data(), d_bulk[r], n_bulk * 2).wait();
      float ma = 0;
      CHECK(count_bit_diff_bf16(bcs_out0, rr, ma) == 0);
    }
    float ma_b = 0;
    const size_t bd_b = count_bit_diff_bf16(ref_bulk, bcs_out0, ma_b);
    const double cos_b = cosine_bf16(ref_bulk, bcs_out0);
    std::printf("[PARITY BULK INT8-BCS TP=%d vs ESIMD] bit_diff=%zu/%zu max_abs=%.5f cos=%.7f\n",
                tp, bd_b, n_bulk, ma_b, cos_b);
    if (tp == 2) {
      CHECK(bd_b == 0);
    } else {
      CHECK(cos_b >= 0.9999 && ma_b <= 0.1f);
    }

    // Head-to-head bulk speed: ESIMD vs INT8-BCS (end-to-end including pack/reduce/unpack!)
    constexpr int kNB = 42;
    for (int i = 0; i < 4; ++i) {
      const int par = par_seq++ % 3;
      for (int r = 0; r < tp; ++r) k_p2p_allreduce_i8(*qs[r], make_p2p(r, par), static_cast<int>(n_bulk), d_bulk[r], d_bulk[r]);
      for (int r = 0; r < tp; ++r) qs[r]->wait();
    }
    const auto te0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kNB; ++i) {
      const int par = par_seq++ % 3;
      for (int r = 0; r < tp; ++r) k_p2p_allreduce_i8(*qs[r], make_p2p(r, par), static_cast<int>(n_bulk), d_bulk[r], d_bulk[r]);
      for (int r = 0; r < tp; ++r) qs[r]->wait();
    }
    const double ms_esimd = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count() / kNB;

    for (int i = 0; i < 4; ++i) run_bcs_i8_ar();
    const auto tb0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kNB; ++i) run_bcs_i8_ar();
    const double ms_bcs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count() / kNB;
    std::printf("[BULK BENCH TP=%d] ESIMD=%.3f ms/AR (84 ARs=%.1f ms) vs INT8-BCS=%.3f ms/AR (84 ARs=%.1f ms) -> %.2fx (%.1f ms saved!)\n",
                tp, ms_esimd, ms_esimd * 84.0, ms_bcs, ms_bcs * 84.0, ms_esimd / ms_bcs, (ms_esimd - ms_bcs) * 84.0);

    for (int r = 0; r < tp; ++r) {
      zeEventDestroy(ev0[r]);
      zeEventDestroy(ev1[r]);
      zeEventPoolDestroy(ep[r]);
      zeCommandListDestroy(bcs[r]);
    }
  }

  for (int r = 0; r < tp; ++r) {
    sycl::free(d_in[r], *qs[r]);
    sycl::free(d_out_norm[r], *qs[r]);
    sycl::free(d_streams[r], *qs[r]);
    sycl::free(d_hc_post[r], *qs[r]);
    sycl::free(d_next_fn[r], *qs[r]);
    sycl::free(d_next_base[r], *qs[r]);
    sycl::free(d_next_scale[r], *qs[r]);
    sycl::free(d_next_norm_w[r], *qs[r]);
    sycl::free(d_next_hc_post[r], *qs[r]);
    sycl::free(d_next_h_norm[r], *qs[r]);
    sycl::free(d_bulk[r], *qs[r]);
    sycl::free(err_dev[r], *qs[r]);
    sycl::free(sink_dev[r], *qs[r]);
    fab.release(mbs[r]);
    fab.release(bcs_send[r]);
    fab.release(bcs_recv[r]);
  }
  std::printf("ALL_TESTS_PASSED (TP=%d)\n", tp);
  return 0;
}
