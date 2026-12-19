#pragma once
#include "gdp.hpp"
#include "batch_overlap.hpp"
#include "checkpoint.hpp"
#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace xenithium::nemochonk {

// The MTP cache stores pairs (h[i], token[i + 1]). A prefix of N target
// tokens has N - 1 complete pairs and one unpaired hidden row.
inline constexpr size_t kMtpScratchBytes = 10 * (4096 + 768) * sizeof(float);
inline constexpr int kHiddenDim = 3072;
inline constexpr size_t kGdpFloats = 32 * Gdp::snapshot_floats;
inline constexpr size_t snapshot_floats(bool mtp) {
  return kGdpFloats + (mtp ? kHiddenDim : 0);
}

// Model-local names have already had the blk.N. prefix removed.
inline bool int8_projection(std::string_view key, bool bf16, int n, bool int8) {
  return int8 && bf16 && n % 16 == 0 && !key.starts_with("indexer.") && key.find("_shexp") == key.npos;
}

inline size_t dense_bytes(std::string_view key, bool bf16, int n, int experts, size_t bytes, bool int8) {
  if (experts > 1 || key == "token_embd.weight")
    return 0; // expert placement is accounted separately, embedding stays on the host
  return int8_projection(key, bf16, n, int8) ? bytes / 2 + n * sizeof(float) : bytes;
}

// Split large output planes by rows. Keep indexer, small latent and
// recurrent control projections with the layer's state owner.
inline bool trunk_plane(std::string_view key, bool bf16, int n, int k, int experts, bool tp) {
  return tp && bf16 && experts == 1 && n >= 1536 && n % 32 == 0 && k >= 1536 && k % 128 == 0 &&
         (key.starts_with("attn_") || key.starts_with("ffn_"));
}

struct Placement {
  int gpu_blocks = 0;
  bool split_prefill = false;
  bool tp = false, tp_experts = false, tp_gdp = false, whole_experts = false;
  std::array<size_t, 2> hot{}, hot_scratch{};
  std::array<size_t, 2> dense{};
};

// Validate the same host boundaries in --plan and before allocating device weights.
using OverlapPlan = std::array<BatchOverlap, 2>;
OverlapPlan plan_overlap(const Index &index, const HotMap &hot, int batch, int window, bool graphs);

// Read and authenticate the same small indices as the loader, without mapping
// any weights or creating a device queue.
Placement plan_placement(const std::string &dir, const std::string &mtp, int window, bool graphs);

} // namespace xenithium::nemochonk
