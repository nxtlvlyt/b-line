// NemoChonk Nano Preview text checkpoint prepared by scripts/nemochonk/prepare.py.
#pragma once

#include "xenithium/model/arch.hpp"
#include <string_view>

namespace xenithium::arch::nemochonk {

// This module uses a pinned GGUF tensor index and INT4 expert overlays, not
// SafeTensors. Pass an empty model::Checkpoint to Arch::validate and budget.
model::ArchEntry entry();

inline bool supported_pair(std::string_view a, std::string_view b, int blocks) {
  auto both = [&](std::string_view sku) { return a.find(sku) != a.npos && b.find(sku) != b.npos; };
  // Some UMD versions report the card only by its PCI id, "Intel(R) Graphics [0xe223]" / "[0xe211]",
  // instead of a name containing the SKU: Battlemage G31 (Arc Pro B70) is 8086:e223, G21 (B60) 8086:e211.
  // Accept the id as well so the dual-B70 layout can be selected on those hosts.
  const bool b60 = both("B60") || both("0xe211");
  const bool b70 = both("B70") || both("0xe223");
  return ((blocks == 10 || blocks == 12) && (b60 || b70)) || (blocks == 14 && b70);
}

// One logical context ceiling for the planner, the server options and the runtime.
// The optional GPU KV working set controls residency independently of this limit.
inline constexpr int64_t kMaxContext = 262144;
inline constexpr bool context_supported(int64_t context, int64_t least = 1) {
  return context >= least && context <= kMaxContext;
}

// One MQA row per attention block, including the separate FP16 sparse index.
// Packed keys use one FP32 scale, values use eight BF16 scales.
inline constexpr int64_t cache_bytes(bool v4) {
  return 128 * 2 + (v4 ? 256 + 4 + 128 + 8 * 2 : 2 * 256 * 2);
}

// USM workspaces, excluding model weights, GDP state and the KV/index cache.
// Each query has its own rank buffer and segmented attention partials.
inline constexpr int kPrefillRows = 32;
inline constexpr int64_t device_scratch(int card, int64_t context, int attention, int gpu_moe, int host_moe,
                                        int dense_ff, int64_t rows = kPrefillRows) {
  const bool shared = rows > kPrefillRows;
  const int64_t gdp = rows * (16896 + 24 + 72 + 2 * 1536) * 4;
  const int64_t att = rows * (2 * 4096 + 2 * 256 + 128 + 3072 + 512 + 4 + 2049) * 4;
  const int64_t sparse = (rows < 128 ? rows : 128) * (16 * 16 * 258 + context) * 4;
  const int64_t experts = rows * 10 * (4096 * 6 + 768 * 4) + (1 + rows * 10 * 4) * 4;
  const int64_t moe = rows * (2 * 3072 + 2 * 768 + 4096 + 512 + 2 * 10) * 4;
  const int64_t projection = rows * 12288 * 2;
  constexpr int64_t head = 4 * 12288 * 2 + (3072 + 4 * 262144 + 1025) * 4;
  return (shared ? 1 : 20 - attention) * gdp + (shared ? 1 : attention) * att + (shared ? 1 : attention) * sparse +
         (shared ? 1 : gpu_moe) * experts + (shared ? 1 : 20) * projection +
         (shared ? 1 : host_moe + gpu_moe) * moe + (shared ? 1 : dense_ff) * rows * 12288 * 4 +
         (shared ? 1 : 20) * rows * 2 * 3072 * 4 +
         rows * 3 * 3072 * 4 + (card == 0 ? rows * 3072 * 2 : head);
}

} // namespace xenithium::arch::nemochonk
