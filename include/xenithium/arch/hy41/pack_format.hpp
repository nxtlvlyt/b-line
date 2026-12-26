// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
//
// Pure-host (zero-SYCL) Hy4.1 Wave 1 (INT4-g128) & Wave 2 (IQ3_S/IQ2_S/IQ2_XXS/IQ1_M/IQ1_S)
// pack format metadata, auto-detection, exact byte math, cold-MoE fail-closed policy, and
// K=1024 fused q_a+q_b host reference math. Shared by arch.cpp (xenithium_model), hy41_iq_loader,
// weights.cpp, model.cpp, and host unit tests.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::hy41 {

enum class Hy41IqFmt : uint8_t {
  iq2xxs = 1,  // 66 B / 256 weights
  iq1s = 2,    // 50 B / 256 weights
  iq2s = 3,    // 82 B / 256 weights
  iq3s = 4,    // 110 B / 256 weights
  iq1m = 5,    // 56 B / 256 weights
};

inline constexpr size_t hy41_iq_block_bytes(Hy41IqFmt fmt) {
  switch (fmt) {
    case Hy41IqFmt::iq2xxs: return 66;
    case Hy41IqFmt::iq1s: return 50;
    case Hy41IqFmt::iq2s: return 82;
    case Hy41IqFmt::iq3s: return 110;
    case Hy41IqFmt::iq1m: return 56;
  }
  return 0;
}

enum class Hy41MatrixFmt : uint8_t {
  int4 = 0,    // Wave 1 official INT4-g128 offset-8 (132 B / 256 weights incl. BF16 scales)
  iq2xxs = 1,  // GGML IQ2_XXS (66 B / 256)
  iq1s = 2,    // GGML IQ1_S   (50 B / 256)
  iq2s = 3,    // GGML IQ2_S   (82 B / 256)
  iq3s = 4,    // GGML IQ3_S   (110 B / 256)
  iq1m = 5,    // GGML IQ1_M   (56 B / 256)
};

inline constexpr bool hy41_fmt_is_iq(Hy41MatrixFmt f) { return f != Hy41MatrixFmt::int4; }

inline constexpr Hy41IqFmt hy41_to_iq_fmt(Hy41MatrixFmt f) {
  switch (f) {
    case Hy41MatrixFmt::iq2xxs: return Hy41IqFmt::iq2xxs;
    case Hy41MatrixFmt::iq1s: return Hy41IqFmt::iq1s;
    case Hy41MatrixFmt::iq2s: return Hy41IqFmt::iq2s;
    case Hy41MatrixFmt::iq3s: return Hy41IqFmt::iq3s;
    case Hy41MatrixFmt::iq1m: return Hy41IqFmt::iq1m;
    default: return Hy41IqFmt::iq3s;
  }
}

inline constexpr const char *hy41_matrix_fmt_name(Hy41MatrixFmt f) {
  switch (f) {
    case Hy41MatrixFmt::int4: return "int4";
    case Hy41MatrixFmt::iq3s: return "iq3_s";
    case Hy41MatrixFmt::iq2s: return "iq2_s";
    case Hy41MatrixFmt::iq2xxs: return "iq2_xxs";
    case Hy41MatrixFmt::iq1s: return "iq1_s";
    case Hy41MatrixFmt::iq1m: return "iq1_m";
  }
  return "unknown";
}

struct Hy41LayerFormat {
  int layer_id = 0;  // 1..41
  Hy41MatrixFmt gu_fmt = Hy41MatrixFmt::int4;
  Hy41MatrixFmt dn_fmt = Hy41MatrixFmt::int4;
  bool is_pure_int4() const { return gu_fmt == Hy41MatrixFmt::int4 && dn_fmt == Hy41MatrixFmt::int4; }
  bool has_iq() const { return hy41_fmt_is_iq(gu_fmt) || hy41_fmt_is_iq(dn_fmt); }
  bool has_int4() const { return gu_fmt == Hy41MatrixFmt::int4 || dn_fmt == Hy41MatrixFmt::int4; }
};

struct Hy41PackSummary {
  int n_moe_layers = 0;
  bool has_any_iq = false;
  bool has_any_int4 = false;
  std::vector<Hy41LayerFormat> layers;  // [0..n_moe_layers-1] for layer_id = first_k_dense + idx
  std::array<int, 6> gu_counts{};       // indexed by static_cast<int>(Hy41MatrixFmt)
  std::array<int, 6> dn_counts{};
  size_t routed_bytes_all_experts = 0;  // exact weight bytes for all experts across all MoE layers
};

// Exact per-expert byte count for a given matrix shape (out_dim x cols) and format.
inline size_t hy41_matrix_expert_bytes(int out_dim, int cols, Hy41MatrixFmt fmt, int int4_group = 128) {
  if (out_dim <= 0 || cols <= 0) return 0;
  if (fmt == Hy41MatrixFmt::int4) {
    const int grp = (int4_group > 0) ? int4_group : 128;
    if ((cols % 8) != 0 || (cols % grp) != 0) return 0;
    return static_cast<size_t>(out_dim) *
           (static_cast<size_t>(cols / 8) * 4u + static_cast<size_t>(cols / grp) * 2u);
  }
  if ((cols % 256) != 0) return 0;
  return static_cast<size_t>(out_dim) * static_cast<size_t>(cols / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(fmt));
}

// Non-throwing matrix format probe for validator and loader.
inline bool try_detect_hy41_matrix_fmt(const model::Checkpoint &ck, const std::string &base_name,
                                       Hy41MatrixFmt &out_fmt) {
  if (ck.find(base_name + "_iq3_s")) { out_fmt = Hy41MatrixFmt::iq3s; return true; }
  if (ck.find(base_name + "_iq2_s")) { out_fmt = Hy41MatrixFmt::iq2s; return true; }
  if (ck.find(base_name + "_iq2_xxs")) { out_fmt = Hy41MatrixFmt::iq2xxs; return true; }
  if (ck.find(base_name + "_iq1_m")) { out_fmt = Hy41MatrixFmt::iq1m; return true; }
  if (ck.find(base_name + "_iq1_s")) { out_fmt = Hy41MatrixFmt::iq1s; return true; }
  if (ck.find(base_name + "_packed") && ck.find(base_name + "_scale")) { out_fmt = Hy41MatrixFmt::int4; return true; }
  return false;
}

inline Hy41LayerFormat detect_hy41_layer_formats(const model::Checkpoint &ck, int lid) {
  const std::string pfx = "model.layers." + std::to_string(lid) + ".mlp.experts.";
  Hy41LayerFormat lf;
  lf.layer_id = lid;
  if (!try_detect_hy41_matrix_fmt(ck, pfx + "gate_up_proj", lf.gu_fmt)) {
    throw std::runtime_error("hy41_iq_loader: missing expert tensor for " + pfx +
                             "gate_up_proj (expected _packed+_scale or _iq3_s/_iq2_s/_iq2_xxs/_iq1_m/_iq1_s)");
  }
  if (!try_detect_hy41_matrix_fmt(ck, pfx + "down_proj", lf.dn_fmt)) {
    throw std::runtime_error("hy41_iq_loader: missing expert tensor for " + pfx +
                             "down_proj (expected _packed+_scale or _iq3_s/_iq2_s/_iq2_xxs/_iq1_m/_iq1_s)");
  }
  return lf;
}

inline Hy41PackSummary detect_hy41_pack_summary(const model::Checkpoint &ck, int n_layers = 42, int first_k_dense = 1,
                                                int n_experts = 512, int moe_hidden = 1536, int moe_inter = 1536,
                                                int int4_group = 128) {
  Hy41PackSummary sum;
  sum.n_moe_layers = std::max(0, n_layers - first_k_dense);
  sum.layers.reserve(static_cast<size_t>(sum.n_moe_layers));
  for (int lid = first_k_dense; lid < n_layers; ++lid) {
    const Hy41LayerFormat lf = detect_hy41_layer_formats(ck, lid);
    sum.layers.push_back(lf);
    if (lf.has_iq()) sum.has_any_iq = true;
    if (lf.has_int4()) sum.has_any_int4 = true;
    sum.gu_counts[static_cast<size_t>(lf.gu_fmt)] += 1;
    sum.dn_counts[static_cast<size_t>(lf.dn_fmt)] += 1;
    sum.routed_bytes_all_experts +=
        static_cast<size_t>(n_experts) *
        (hy41_matrix_expert_bytes(2 * moe_inter, moe_hidden, lf.gu_fmt, int4_group) +
         hy41_matrix_expert_bytes(moe_hidden, moe_inter, lf.dn_fmt, int4_group));
  }
  return sum;
}

// P1-1 fail-closed cold-expert policy: cold experts on Wave-2 IQ or Hadamard-rotated checkpoints
// have no INT4-bounce fallback and MUST NOT silently drop cold expert contributions when cpu_moe is off.
inline void validate_hy41_cold_moe_policy(bool any_cold, bool use_cpu_moe, bool has_any_iq, int hadamard_block) {
  if (any_cold && !use_cpu_moe && (has_any_iq || hadamard_block > 0)) {
    throw std::runtime_error(
        "hy41: cold experts on IQ or Hadamard-rotated checkpoints require CPU MoE pool "
        "(do not set XEN_HY41_CPU_MOE=0)");
  }
}

// Pure-host mirror of Hy41QbQaKvIdxM1K's K=1024 (32 groups = 8 threads x 4 groups, 2 pairs/thread)
// 1-pass RMSNorm + Q8_G32 FMA indexing & Split-K=8 reduction (for P1-3 host parity testing).
inline void hy41_qb_qa_m1_k1024_splitk8_ref(int ntiles, const float *qa_in, const float *qa_norm_w,
                                            const int8_t *qb_w, const float *qb_sc, float rms_eps,
                                            float *qa_norm_out, float *q_full_out) {
  constexpr int K = 1024;
  constexpr int kGroupsPerTile = 32;  // K / 32
  constexpr int kGroupsPerThread = 4; // 32 / 8
  for (int wg = 0; wg < ntiles; ++wg) {
    float ss_parts[8] = {};
    for (int part = 0; part < 8; ++part) {
      const int g_begin = part * kGroupsPerThread;
      float s = 0.0f;
      for (int k = 0; k < kGroupsPerThread; ++k) {
        for (int j = 0; j < 32; ++j) {
          const float v = qa_in[(g_begin + k) * 32 + j];
          s += v * v;
        }
      }
      ss_parts[part] = s;
    }
    float tot_ss = 0.0f;
    for (int p = 0; p < 8; ++p) tot_ss += ss_parts[p];
    const float inv = 1.0f / std::sqrt(tot_ss / static_cast<float>(K) + rms_eps);

    float part_acc[8][16] = {};
    for (int part = 0; part < 8; ++part) {
      const int g_begin = part * kGroupsPerThread;
      float qb[kGroupsPerThread][32];
      for (int k = 0; k < kGroupsPerThread; ++k) {
        for (int j = 0; j < 32; ++j) {
          const int idx = (g_begin + k) * 32 + j;
          float vf = qa_in[idx] * inv;
          if (qa_norm_w) vf *= qa_norm_w[idx];
          qb[k][j] = vf;
          if (wg == 0 && qa_norm_out) qa_norm_out[idx] = vf;
        }
      }
      const size_t blk0 = static_cast<size_t>(wg) * static_cast<size_t>(kGroupsPerTile) + static_cast<size_t>(g_begin);
      const int8_t *wp = qb_w + blk0 * 512u;
      const float *scp = qb_sc + blk0 * 16u;
      for (int pr = 0; pr < 2; ++pr) {
        for (int pair_sub = 0; pair_sub < 2; ++pair_sub) {
          const int8_t *wb = wp + static_cast<size_t>(pair_sub) * 512u;
          const float *sb = scp + static_cast<size_t>(pair_sub) * 16u;
          const float *xf = qb[pr * 2 + pair_sub];
          // Block layout [16 rows, 32 cols] matches q8_m1_fma_from_regs (row-major 16x32 in each 512B block)
          for (int r = 0; r < 16; ++r) {
            float dot = 0.0f;
            for (int c = 0; c < 32; ++c) {
              dot += static_cast<float>(wb[r * 32 + c]) * xf[c];
            }
            part_acc[part][r] += dot * sb[r];
          }
        }
        wp += 1024u;
        scp += 32u;
      }
    }
    for (int r = 0; r < 16; ++r) {
      float sum = 0.0f;
      for (int p = 0; p < 8; ++p) sum += part_acc[p][r];
      q_full_out[wg * 16 + r] = sum;
    }
  }
}

}  // namespace xenithium::arch::hy41
