// Host-only reader shared by the registry, placement planner and device loader.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xenithium::nemochonk {

inline constexpr size_t kBaseBytes = 58024733888ull;

struct Mapping {
  const uint8_t *data;
  explicit Mapping(const std::string &path);
  ~Mapping();
  Mapping(const Mapping &) = delete;
  Mapping &operator=(const Mapping &) = delete;
};

struct Spec {
  std::string key, type, sha;
  int k, n, e;
  size_t offset, bytes;
};
using Index = std::array<std::vector<Spec>, 41>;
using HotMap = std::array<std::vector<int>, 40>;

// Both views validate the pinned index before any name, offset or size is
// used. The registry needs full names. The loader uses block-local keys.
std::vector<Spec> read_base_specs(const std::string &dir, int &gpu_blocks);
Index read_index(const std::string &dir, int &gpu_blocks);
std::vector<Spec> read_mtp_index(const std::string &dir);
std::vector<uint8_t> read_mtp_weights(const std::string &dir);
std::vector<int> draft_ids();
HotMap hot_map(const Index &index);

} // namespace xenithium::nemochonk
