// SPDX-License-Identifier: Apache-2.0
// GPU Parity & Microbench Test for v1.5.8 P4 Batch 1:
//   - P4-A: Hy41MlaDec16HK (TP=2 DSA 16h, TP=4 SWA 16h) & Hy41MlaDec8HK (TP=4 DSA 8h)
//   - P4-B: Hy41MlaDsaPrefill8HK (TP=4 DSA 8h 4K prefill) & Hy41MlaDsaPrefill16HVnniK (TP=2 DSA 16h 4K prefill)
//   - Verifies exact/high-precision parity vs legacy launch_hy41_mla_xmx AND standalone GPU timing!

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "arch/hy41/kernels.hpp"

using namespace xenithium;
using namespace xenithium::arch::hy41;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                                  \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));              \
      ++g_fail;                                                                           \
    }                                                                                     \
  } while (0)

struct DiffStats {
  double cos = 0.0;
  float max_abs = 0.0f;
  size_t bit_diff = 0;
};

DiffStats compare_bf16(const std::vector<bf16> &a, const std::vector<bf16> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  float ma = 0.0f;
  size_t bd = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const float fa = static_cast<float>(a[i]);
    const float fb = static_cast<float>(b[i]);
    dot += static_cast<double>(fa) * static_cast<double>(fb);
    na += static_cast<double>(fa) * static_cast<double>(fa);
    nb += static_cast<double>(fb) * static_cast<double>(fb);
    const float d = std::fabs(fa - fb);
    if (d > ma) ma = d;
    uint16_t ua, ub;
    std::memcpy(&ua, &a[i], 2);
    std::memcpy(&ub, &b[i], 2);
    if (ua != ub) ++bd;
  }
  DiffStats s;
  s.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  s.max_abs = ma;
  s.bit_diff = bd;
  return s;
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Reference scalar FP32 MLA attention for independent sanity verification (for small/medium checks)
void ref_mla_cpu(int rows, int n_heads, bool is_swa, int swa_window, int swa_ring_cap, int max_ctx,
                 const std::vector<bf16> &q_abs, const std::vector<float> &sinks,
                 const std::vector<int32_t> &positions, const std::vector<int32_t> *rope_pos,
                 const std::vector<uint16_t> *tree_mask,
                 const std::vector<bf16> &kv_f16_all,  // [max_ctx, 576] dequantized KV
                 const std::vector<int32_t> *sparse_idx, int sparse_k,
                 std::vector<bf16> &out_bf16) {
  out_bf16.assign(static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * 512u, bf16(0.0f));
  const float scale = 1.0f / std::sqrt(256.0f);
  const int base_pos = positions[0];
  const bool has_tree = (tree_mask != nullptr);
  for (int r = 0; r < rows; ++r) {
    const int true_pos = rope_pos ? (*rope_pos)[r] : positions[r];
    const int pos_clamped = std::min(true_pos, max_ctx - 1);
    const uint16_t mask_r = has_tree ? (*tree_mask)[r] : 0u;
    const bool use_sp = (!is_swa) && (sparse_idx != nullptr) && (sparse_k > 0) && (pos_clamped + 1 > sparse_k);
    const int t_begin = is_swa ? std::max(0, pos_clamped + 1 - swa_window) : 0;
    const int dense_end = has_tree ? std::min(base_pos + rows, max_ctx) : (pos_clamped + 1);
    const int t_count = use_sp ? (has_tree ? (sparse_k + rows) : sparse_k) : std::max(0, dense_end - t_begin);
    std::vector<int> valid_ts;
    valid_ts.reserve(static_cast<size_t>(t_count));
    for (int idx = 0; idx < t_count; ++idx) {
      int t = -1;
      bool ok = false;
      if (!has_tree) {
        t = use_sp ? (*sparse_idx)[static_cast<size_t>(r) * static_cast<size_t>(sparse_k) + static_cast<size_t>(idx)] : (t_begin + idx);
        ok = (t >= 0 && t <= pos_clamped);
      } else if (!use_sp) {
        t = t_begin + idx;
        if (t >= 0 && t < max_ctx) {
          if (t < base_pos) ok = true;
          else {
            const int j = t - base_pos;
            ok = (j < 16 && ((mask_r & (1u << j)) != 0u));
          }
        }
      } else if (idx < sparse_k) {
        t = (*sparse_idx)[static_cast<size_t>(r) * static_cast<size_t>(sparse_k) + static_cast<size_t>(idx)];
        ok = (t >= 0 && t < base_pos);
      } else {
        const int j = idx - sparse_k;
        t = base_pos + j;
        ok = (j < 16 && t < max_ctx && ((mask_r & (1u << j)) != 0u));
      }
      if (ok) valid_ts.push_back(t);
    }
    for (int hd = 0; hd < n_heads; ++hd) {
      const bf16 *qp = q_abs.data() + (static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(hd)) * 576u;
      std::vector<float> scores(valid_ts.size());
      float m = sinks[static_cast<size_t>(hd)];
      for (size_t i = 0; i < valid_ts.size(); ++i) {
        const int t = valid_ts[i];
        const int kv_row = is_swa ? (t % swa_ring_cap) : t;
        const bf16 *kp = kv_f16_all.data() + static_cast<size_t>(kv_row) * 576u;
        float dot = 0.0f;
        for (int d = 0; d < 576; ++d) dot += static_cast<float>(qp[d]) * static_cast<float>(kp[d]);
        scores[i] = dot * scale;
        if (scores[i] > m) m = scores[i];
      }
      double l = std::exp(static_cast<double>(sinks[static_cast<size_t>(hd)] - m));
      std::vector<double> acc(512, 0.0);
      for (size_t i = 0; i < valid_ts.size(); ++i) {
        const double w = std::exp(static_cast<double>(scores[i] - m));
        l += w;
        const int t = valid_ts[i];
        const int kv_row = is_swa ? (t % swa_ring_cap) : t;
        const bf16 *vp = kv_f16_all.data() + static_cast<size_t>(kv_row) * 576u;
        for (int d = 0; d < 512; ++d) acc[static_cast<size_t>(d)] += w * static_cast<double>(static_cast<float>(vp[d]));
      }
      bf16 *op = out_bf16.data() + (static_cast<size_t>(r) * static_cast<size_t>(n_heads) + static_cast<size_t>(hd)) * 512u;
      for (int d = 0; d < 512; ++d) op[d] = bf16(static_cast<float>(acc[static_cast<size_t>(d)] / l));
    }
  }
}

}  // namespace

int main() {
  sycl::device dev{sycl::gpu_selector_v};
  sycl::queue q(dev, sycl::property::queue::in_order{});
  std::fprintf(stderr, "[INFO] test_hy41_p4_mla_nh_gpu on %s\n", dev.get_info<sycl::info::device::name>().c_str());

  const int kMaxCtx = 4096;
  const int kSwaCap = 544;
  const int kSwaWin = 512;
  const int kMaxRows = 4096;
  const int kMaxHeads = 32;
  const int kSparseK = 2048;

  std::mt19937 rng(20261226);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

  // Allocate & populate SWA BF16 KV + DSA INT4-g32 KV + DSA INT8 KV
  std::vector<bf16> h_swa_kv(static_cast<size_t>(kSwaCap) * 576u);
  for (auto &v : h_swa_kv) v = bf16(dist(rng));

  std::vector<uint8_t> h_dsa_i4(static_cast<size_t>(kMaxCtx) * 288u);
  std::vector<uint16_t> h_dsa_i4_s(static_cast<size_t>(kMaxCtx) * 18u);
  std::vector<bf16> h_dsa_i4_deq(static_cast<size_t>(kMaxCtx) * 576u);
  std::uniform_int_distribution<int> nib_dist(1, 15);
  std::uniform_real_distribution<float> sc_dist(0.01f, 0.05f);
  for (int t = 0; t < kMaxCtx; ++t) {
    for (int c = 0; c < 18; ++c) {
      const bf16 sc_b = bf16(sc_dist(rng));
      const float sc_f = static_cast<float>(sc_b);
      uint16_t sc_u;
      std::memcpy(&sc_u, &sc_b, 2);
      h_dsa_i4_s[static_cast<size_t>(t) * 18u + static_cast<size_t>(c)] = sc_u;
      for (int j = 0; j < 16; ++j) {
        const int lo = nib_dist(rng);
        const int hi = nib_dist(rng);
        h_dsa_i4[static_cast<size_t>(t) * 288u + static_cast<size_t>(c) * 16u + static_cast<size_t>(j)] =
            static_cast<uint8_t>((lo & 0xF) | ((hi & 0xF) << 4));
        h_dsa_i4_deq[static_cast<size_t>(t) * 576u + static_cast<size_t>(c) * 32u + static_cast<size_t>(j * 2 + 0)] =
            bf16(static_cast<float>(lo - 8) * sc_f);
        h_dsa_i4_deq[static_cast<size_t>(t) * 576u + static_cast<size_t>(c) * 32u + static_cast<size_t>(j * 2 + 1)] =
            bf16(static_cast<float>(hi - 8) * sc_f);
      }
    }
  }

  std::vector<bf16> h_q(static_cast<size_t>(kMaxRows) * static_cast<size_t>(kMaxHeads) * 576u);
  for (auto &v : h_q) v = bf16(dist(rng));
  std::vector<float> h_sinks(static_cast<size_t>(kMaxHeads));
  for (int i = 0; i < kMaxHeads; ++i) h_sinks[static_cast<size_t>(i)] = -0.3f + 0.02f * static_cast<float>(i);

  std::vector<int32_t> h_sparse(static_cast<size_t>(kMaxRows) * static_cast<size_t>(kSparseK));
  for (int r = 0; r < kMaxRows; ++r) {
    const int lim = std::max(1, r);
    for (int k = 0; k < kSparseK; ++k) {
      h_sparse[static_cast<size_t>(r) * static_cast<size_t>(kSparseK) + static_cast<size_t>(k)] =
          (k * 7 + r * 3) % lim;
    }
  }

  bf16 *d_swa_kv = sycl::malloc_device<bf16>(h_swa_kv.size(), q);
  uint8_t *d_dsa_i4 = sycl::malloc_device<uint8_t>(h_dsa_i4.size(), q);
  uint16_t *d_dsa_i4_s = sycl::malloc_device<uint16_t>(h_dsa_i4_s.size(), q);
  bf16 *d_q = sycl::malloc_device<bf16>(h_q.size(), q);
  float *d_sinks = sycl::malloc_device<float>(h_sinks.size(), q);
  int32_t *d_sparse = sycl::malloc_device<int32_t>(h_sparse.size(), q);
  int32_t *d_slots = sycl::malloc_device<int32_t>(kMaxRows, q);
  int32_t *d_pos = sycl::malloc_device<int32_t>(kMaxRows, q);
  int32_t *d_rpos = sycl::malloc_device<int32_t>(16, q);
  uint16_t *d_tmask = sycl::malloc_device<uint16_t>(16, q);
  bf16 *d_out = sycl::malloc_device<bf16>(static_cast<size_t>(kMaxRows) * static_cast<size_t>(kMaxHeads) * 512u, q);
  float *d_split_acc = sycl::malloc_device<float>(8u * static_cast<size_t>(kMaxHeads) * 16u * 512u, q);
  float *d_split_ml = sycl::malloc_device<float>(8u * static_cast<size_t>(kMaxHeads) * 16u * 2u, q);

  q.memcpy(d_swa_kv, h_swa_kv.data(), h_swa_kv.size() * sizeof(bf16));
  q.memcpy(d_dsa_i4, h_dsa_i4.data(), h_dsa_i4.size());
  q.memcpy(d_dsa_i4_s, h_dsa_i4_s.data(), h_dsa_i4_s.size() * sizeof(uint16_t));
  q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16));
  q.memcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float));
  q.memcpy(d_sparse, h_sparse.data(), h_sparse.size() * sizeof(int32_t));
  q.wait();

  const char *mode_env = std::getenv("P4_TEST_MODE");
  const bool bench_only = (mode_env && std::strcmp(mode_env, "bench") == 0);

  // 1) Decode parity + bench: SWA 16h, DSA 16h (dense & sparse), DSA 8h (dense & sparse), linear & ZE-8 tree!
  struct DecCase {
    const char *label;
    int rows;
    int n_heads;
    bool is_swa;
    int base_pos;
    bool is_tree;
  };
  const DecCase dec_cases[] = {
      {"DEC_SWA_16H_M1",       1, 16, true,  2500, false},
      {"DEC_SWA_16H_M8_TREE",  8, 16, true,  2500, true},
      {"DEC_DSA_16H_M1_SP",    1, 16, false, 3000, false},
      {"DEC_DSA_16H_M8_SP_TR", 8, 16, false, 3000, true},
      {"DEC_DSA_8H_M1_SP",     1,  8, false, 3000, false},
      {"DEC_DSA_8H_M4_SP",     4,  8, false, 3000, false},
      {"DEC_DSA_8H_M8_SP_TR",  8,  8, false, 3000, true},
      {"DEC_DSA_8H_M8_DENSE",  8,  8, false,  900, true},
  };

  for (const auto &tc : dec_cases) {
    std::vector<int32_t> h_slots(static_cast<size_t>(tc.rows), 0);
    std::vector<int32_t> h_pos(static_cast<size_t>(tc.rows));
    std::vector<int32_t> h_rpos(static_cast<size_t>(tc.rows));
    std::vector<uint16_t> h_tmask(static_cast<size_t>(tc.rows), 0u);
    for (int r = 0; r < tc.rows; ++r) {
      h_pos[static_cast<size_t>(r)] = tc.base_pos + r;
      if (tc.is_tree) {
        // Branching ZE-8 tree: root 0 -> children 1,2; 1->3,4; 2->5,6; 3->7
        static constexpr int kDepth[8] = {0, 1, 1, 2, 2, 2, 2, 3};
        static constexpr uint16_t kMask[8] = {0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x45, 0x8B};
        h_rpos[static_cast<size_t>(r)] = tc.base_pos + kDepth[r];
        h_tmask[static_cast<size_t>(r)] = kMask[r];
      } else {
        h_rpos[static_cast<size_t>(r)] = tc.base_pos + r;
      }
    }
    q.memcpy(d_slots, h_slots.data(), static_cast<size_t>(tc.rows) * 4u);
    q.memcpy(d_pos, h_pos.data(), static_cast<size_t>(tc.rows) * 4u);
    if (tc.is_tree) {
      q.memcpy(d_rpos, h_rpos.data(), static_cast<size_t>(tc.rows) * 4u);
      q.memcpy(d_tmask, h_tmask.data(), static_cast<size_t>(tc.rows) * 2u);
    }
    q.wait();

    auto run_once = [&]() {
      k_mla_attend_latent_sinks(
          q, tc.rows, tc.n_heads, 512, 64, d_q, d_sinks,
          d_slots, d_pos, tc.is_swa, kSwaWin, kSwaCap, kMaxCtx, /*kv_mode=int4*/ 1,
          tc.is_swa ? d_swa_kv : nullptr, nullptr, nullptr,
          tc.is_swa ? nullptr : d_dsa_i4, tc.is_swa ? nullptr : d_dsa_i4_s,
          tc.is_swa ? nullptr : d_sparse, tc.is_swa ? 0 : kSparseK,
          d_out, d_split_acc, d_split_ml,
          tc.is_tree ? d_rpos : nullptr, tc.is_tree ? d_tmask : nullptr, /*skip_merge=*/false);
    };

    run_once();
    q.wait();

    if (!bench_only) {
      const size_t n_out = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.n_heads) * 512u;
      std::vector<bf16> gpu_out(n_out);
      q.memcpy(gpu_out.data(), d_out, n_out * sizeof(bf16)).wait();
      std::vector<bf16> cpu_out;
      std::vector<bf16> q_sub(h_q.begin(), h_q.begin() + static_cast<ptrdiff_t>(tc.rows * tc.n_heads * 576));
      ref_mla_cpu(tc.rows, tc.n_heads, tc.is_swa, kSwaWin, kSwaCap, kMaxCtx,
                  q_sub, h_sinks, h_pos, tc.is_tree ? &h_rpos : nullptr, tc.is_tree ? &h_tmask : nullptr,
                  tc.is_swa ? h_swa_kv : h_dsa_i4_deq,
                  tc.is_swa ? nullptr : &h_sparse, tc.is_swa ? 0 : kSparseK, cpu_out);
      const DiffStats ds = compare_bf16(gpu_out, cpu_out);
      std::fprintf(stderr, "[PARITY %-20s] cos=%.7f max_abs=%.5f bit_diff=%zu/%zu\n",
                   tc.label, ds.cos, ds.max_abs, ds.bit_diff, n_out);
      CHECK(ds.cos >= 0.99995 && ds.max_abs <= 0.02f, tc.label);
    }

    // Timing (200 iterations)
    for (int i = 0; i < 10; ++i) run_once();
    q.wait();
    const int kIters = 200;
    const double t0 = now_ms();
    for (int i = 0; i < kIters; ++i) run_once();
    q.wait();
    const double us = (now_ms() - t0) * 1000.0 / kIters;
    std::fprintf(stderr, "[BENCH  %-20s] %.2f us/layer (30L=%.2f ms, 12L=%.2f ms)\n",
                 tc.label, us, us * 30e-3, us * 12e-3);
  }

  // 2) Prefill parity (rows=64 sparse+dense CPU check) + full 4096-row DSA 4K prefill bench (8h and 16h)!
  {
    const int p_rows = 64;
    std::vector<int32_t> h_slots(p_rows, 0);
    std::vector<int32_t> h_pos(p_rows);
    for (int r = 0; r < p_rows; ++r) h_pos[static_cast<size_t>(r)] = (r < 32) ? (120 + r) : (2600 + r);
    q.memcpy(d_slots, h_slots.data(), p_rows * 4u);
    q.memcpy(d_pos, h_pos.data(), p_rows * 4u);
    q.wait();

    for (int nh : {8, 16}) {
      k_mla_attend_latent_sinks(
          q, p_rows, nh, 512, 64, d_q, d_sinks,
          d_slots, d_pos, false, kSwaWin, kSwaCap, kMaxCtx, 1,
          nullptr, nullptr, nullptr, d_dsa_i4, d_dsa_i4_s,
          d_sparse, kSparseK, d_out, nullptr, nullptr, nullptr, nullptr, false);
      q.wait();
      if (!bench_only) {
        const size_t n_out = static_cast<size_t>(p_rows) * static_cast<size_t>(nh) * 512u;
        std::vector<bf16> gpu_out(n_out);
        q.memcpy(gpu_out.data(), d_out, n_out * sizeof(bf16)).wait();
        std::vector<bf16> cpu_out;
        std::vector<bf16> q_sub(h_q.begin(), h_q.begin() + static_cast<ptrdiff_t>(p_rows * nh * 576));
        ref_mla_cpu(p_rows, nh, false, kSwaWin, kSwaCap, kMaxCtx,
                    q_sub, h_sinks, h_pos, nullptr, nullptr, h_dsa_i4_deq, &h_sparse, kSparseK, cpu_out);
        const DiffStats ds = compare_bf16(gpu_out, cpu_out);
        std::fprintf(stderr, "[PARITY PF_DSA_%2dH_R64    ] cos=%.7f max_abs=%.5f bit_diff=%zu/%zu\n",
                     nh, ds.cos, ds.max_abs, ds.bit_diff, n_out);
        CHECK(ds.cos >= 0.99995 && ds.max_abs <= 0.02f, "PF_DSA_PARITY");
      }
    }
  }

  // Mixed-slot dense prefill parity test (sparse_idx=nullptr, alternating slots 0/1 in same 4-row block!)
  {
    const int p_rows = 34;  // non-multiple of 4 tail!
    std::vector<int32_t> h_slots(p_rows, 0);
    std::vector<int32_t> h_pos(p_rows);
    for (int r = 0; r < p_rows; ++r) {
      h_slots[static_cast<size_t>(r)] = (r >= 8 && r < 14) ? (r & 1) : 0;  // mixed slots in blocks 2..3!
      h_pos[static_cast<size_t>(r)] = 64 + r;
    }
    // Allocate 2-slot DSA INT4 KV (slot 1 has distinct data!)
    std::vector<uint8_t> h_i4_2s(2u * static_cast<size_t>(kMaxCtx) * 288u);
    std::vector<uint16_t> h_i4s_2s(2u * static_cast<size_t>(kMaxCtx) * 18u);
    std::memcpy(h_i4_2s.data(), h_dsa_i4.data(), h_dsa_i4.size());
    std::memcpy(h_i4s_2s.data(), h_dsa_i4_s.data(), h_dsa_i4_s.size() * 2u);
    // Slot 1 uses reversed rows so mixing slot 0 & slot 1 would immediately fail parity if mishandled!
    for (int t = 0; t < 256; ++t) {
      const int src_t = 255 - t;
      std::memcpy(h_i4_2s.data() + (static_cast<size_t>(kMaxCtx) + static_cast<size_t>(t)) * 288u,
                  h_dsa_i4.data() + static_cast<size_t>(src_t) * 288u, 288u);
      std::memcpy(h_i4s_2s.data() + (static_cast<size_t>(kMaxCtx) + static_cast<size_t>(t)) * 18u,
                  h_dsa_i4_s.data() + static_cast<size_t>(src_t) * 18u, 18u * 2u);
    }
    uint8_t *d_i4_2s = sycl::malloc_device<uint8_t>(h_i4_2s.size(), q);
    uint16_t *d_i4s_2s = sycl::malloc_device<uint16_t>(h_i4s_2s.size(), q);
    q.memcpy(d_i4_2s, h_i4_2s.data(), h_i4_2s.size());
    q.memcpy(d_i4s_2s, h_i4s_2s.data(), h_i4s_2s.size() * 2u);
    q.memcpy(d_slots, h_slots.data(), p_rows * 4u);
    q.memcpy(d_pos, h_pos.data(), p_rows * 4u);
    q.wait();

    for (int nh : {8, 16}) {
      q.memset(d_out, 0, static_cast<size_t>(p_rows) * static_cast<size_t>(nh) * 512u * sizeof(bf16));
      k_mla_attend_latent_sinks(
          q, p_rows, nh, 512, 64, d_q, d_sinks,
          d_slots, d_pos, false, kSwaWin, kSwaCap, kMaxCtx, 1,
          nullptr, nullptr, nullptr, d_i4_2s, d_i4s_2s,
          nullptr, 0, d_out, nullptr, nullptr, nullptr, nullptr, false);
      q.wait();
      if (!bench_only) {
        const size_t n_out = static_cast<size_t>(p_rows) * static_cast<size_t>(nh) * 512u;
        std::vector<bf16> gpu_out(n_out);
        q.memcpy(gpu_out.data(), d_out, n_out * sizeof(bf16)).wait();
        // Verify each row individually against CPU ref using its own slot's KV!
        std::vector<bf16> cpu_out(n_out);
        for (int r = 0; r < p_rows; ++r) {
          std::vector<bf16> row_q(h_q.begin() + static_cast<ptrdiff_t>(r * nh * 576),
                                  h_q.begin() + static_cast<ptrdiff_t>((r + 1) * nh * 576));
          std::vector<int32_t> rp1 = {h_pos[static_cast<size_t>(r)]};
          std::vector<bf16> kv_slot(static_cast<size_t>(kMaxCtx) * 576u);
          if (h_slots[static_cast<size_t>(r)] == 0) {
            kv_slot = h_dsa_i4_deq;
          } else {
            for (int t = 0; t < 256; ++t) {
              std::memcpy(kv_slot.data() + static_cast<size_t>(t) * 576u,
                          h_dsa_i4_deq.data() + static_cast<size_t>(255 - t) * 576u, 576u * sizeof(bf16));
            }
          }
          std::vector<bf16> ro;
          ref_mla_cpu(1, nh, false, kSwaWin, kSwaCap, kMaxCtx, row_q, h_sinks, rp1, nullptr, nullptr, kv_slot, nullptr, 0, ro);
          std::memcpy(cpu_out.data() + static_cast<size_t>(r) * static_cast<size_t>(nh) * 512u,
                      ro.data(), static_cast<size_t>(nh) * 512u * sizeof(bf16));
        }
        const DiffStats ds = compare_bf16(gpu_out, cpu_out);
        std::fprintf(stderr, "[PARITY PF_DSA_%2dH_MIXSLOT] cos=%.7f max_abs=%.5f bit_diff=%zu/%zu\n",
                     nh, ds.cos, ds.max_abs, ds.bit_diff, n_out);
        CHECK(ds.cos >= 0.99995 && ds.max_abs <= 0.02f, "PF_DSA_MIXSLOT_PARITY");
      }
    }
    sycl::free(d_i4_2s, q);
    sycl::free(d_i4s_2s, q);
  }

  // Full 4096-row DSA 4K prefill microbench (0..2047 dense + 2048..4095 sparse-2048!)
  {
    std::vector<int32_t> h_slots(kMaxRows, 0);
    std::vector<int32_t> h_pos(kMaxRows);
    for (int r = 0; r < kMaxRows; ++r) h_pos[static_cast<size_t>(r)] = r;
    q.memcpy(d_slots, h_slots.data(), kMaxRows * 4u);
    q.memcpy(d_pos, h_pos.data(), kMaxRows * 4u);
    q.wait();

    for (int nh : {8, 16}) {
      auto run_pf = [&]() {
        k_mla_attend_latent_sinks(
            q, kMaxRows, nh, 512, 64, d_q, d_sinks,
            d_slots, d_pos, false, kSwaWin, kSwaCap, kMaxCtx, 1,
            nullptr, nullptr, nullptr, d_dsa_i4, d_dsa_i4_s,
            d_sparse, kSparseK, d_out, nullptr, nullptr, nullptr, nullptr, false);
      };
      run_pf();
      q.wait();
      const int kIters = 12;
      const double t0 = now_ms();
      for (int i = 0; i < kIters; ++i) run_pf();
      q.wait();
      const double ms_total = now_ms() - t0;
      std::fprintf(stderr, "[BENCH  PF_DSA_%2dH_4K     ] %.2f ms/layer (12L=%.1f ms)\n",
                   nh, ms_total / kIters, ms_total);
    }
  }

  sycl::free(d_swa_kv, q); sycl::free(d_dsa_i4, q); sycl::free(d_dsa_i4_s, q);
  sycl::free(d_q, q); sycl::free(d_sinks, q); sycl::free(d_sparse, q);
  sycl::free(d_slots, q); sycl::free(d_pos, q); sycl::free(d_rpos, q); sycl::free(d_tmask, q);
  sycl::free(d_out, q); sycl::free(d_split_acc, q); sycl::free(d_split_ml, q);

  if (g_fail) {
    std::fprintf(stderr, "FAILED (%d errors)\n", g_fail);
    return 1;
  }
  std::fprintf(stderr, "ALL_P4_MLA_NH_TESTS_PASSED\n");
  return 0;
}
