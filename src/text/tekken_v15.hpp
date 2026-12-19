// Strict serving vocabulary for the prepared NemoChonk model. The CPU
// reference also accepts tiny fixtures with partial vocabularies.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/arch/nemo/tekken.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::text {

struct TekkenV15 {
  static constexpr int size = arch::nemo::Tekken::kVocabSize;
  std::array<int32_t, 256> byte_id{};
  std::unordered_map<std::string, int32_t> by_bytes;
  std::vector<std::pair<int32_t, std::string>> entries;
  json::Value header = json::Value::object();

  bool read(const std::string &text, const std::string &path, std::string &err);
};

}  // namespace xenithium::text
