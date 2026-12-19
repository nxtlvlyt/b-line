#include "checkpoint.hpp"

#include "xenithium/arch/nemo/tekken.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>
#include <iterator>
#include <stdexcept>
#include <utility>

#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xenithium::nemochonk {
namespace {
constexpr size_t kMtpBytes = 1872648192;
constexpr int vocab_size = arch::nemo::Tekken::kVocabSize;

void ensure(bool ok, const std::string &s) {
  if (!ok)
    throw std::runtime_error("NemoChonk: " + s);
}

std::string digest(const void *data, size_t bytes) {
  unsigned char hash[32];
  unsigned len = 0;
  ensure(EVP_Digest(data, bytes, hash, &len, EVP_sha256(), nullptr) == 1 && len == 32, "hash failed");
  constexpr char hex[] = "0123456789abcdef";
  std::string sha;
  for (auto b : hash) {
    sha += hex[b >> 4];
    sha += hex[b & 15];
  }
  return sha;
}

std::string index_text(const std::string &path) {
  ensure(std::filesystem::file_size(path) < 1024 * 1024, "oversized index: " + path);
  std::ifstream f(path, std::ios::binary);
  ensure(bool(f), "cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

std::vector<Spec> parse_specs(const std::string &text, size_t count, size_t limit) {
  std::istringstream input(text);
  std::vector<Spec> specs;
  specs.reserve(count);
  while (input >> std::ws && !input.eof()) {
    auto &s = specs.emplace_back();
    ensure(bool(input >> s.key >> s.type >> s.k >> s.n >> s.e >> s.offset >> s.bytes >> s.sha),
           "malformed tensor index");
    ensure(s.offset <= limit && s.bytes <= limit - s.offset, "out-of-range tensor: " + s.key);
  }
  ensure(specs.size() == count, "unexpected tensor count");
  return specs;
}

constexpr auto kIndex = "5f84c829db94fa7f4cdf5acfd676e3fbbaffc64f641e28b152df76d65de4479a";
int gpu_blocks_per_card(std::string_view text) {
  // This pins every name, shape, dtype, byte extent, placement and overlay
  // digest. prepare.py hashes the GGUF; the GPU loader hashes the INT4 files.
  const auto sha = digest(text.data(), text.size());
  if (sha == kIndex)
    return 10;
  if (sha == "2c375d7fc23b9a9775be19d36cf3c35d31fff3bcdef9dcb3fd8889d619839ea5")
    return 12;
  ensure(sha == "a2bf8012c7b1ea7ec50f5747e5b4d272aff9589ab795b97003eb54ba2687378b",
          "unexpected tensors.tsv, expected a pinned 20-, 24- or 28-block INT4 layout");
  return 14;
}

} // namespace

Mapping::Mapping(const std::string &path) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  ensure(fd >= 0, "open " + path);
  struct stat info{};
  if (fstat(fd, &info) || info.st_size != static_cast<off_t>(kBaseBytes)) {
    close(fd);
    throw std::runtime_error("NemoChonk: unexpected GGUF length");
  }
  void *p = mmap(nullptr, kBaseBytes, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  ensure(p != MAP_FAILED, "mmap failed");
  if (std::memcmp(p, "GGUF", 4)) {
    munmap(p, kBaseBytes);
    throw std::runtime_error("NemoChonk: invalid GGUF");
  }
  data = static_cast<const uint8_t *>(p);
}

Mapping::~Mapping() { munmap(const_cast<uint8_t *>(data), kBaseBytes); }

std::vector<Spec> read_base_specs(const std::string &dir, int &gpu_blocks) {
  const auto text = index_text(dir + "/tensors.tsv");
  gpu_blocks = gpu_blocks_per_card(text);
  return parse_specs(text, 1048, kBaseBytes);
}

Index read_index(const std::string &dir, int &gpu_blocks) {
  Index idx;
  for (auto &s : read_base_specs(dir, gpu_blocks)) {
    int layer = 40;
    if (s.key.starts_with("blk.")) {
      const auto end = s.key.find('.', 4);
      layer = std::stoi(s.key.substr(4, end - 4));
      s.key.erase(0, end + 1);
    }
    idx.at(layer).push_back(std::move(s));
  }
  return idx;
}

std::vector<Spec> read_mtp_index(const std::string &dir) {
  const auto text = index_text(dir + "/mtp.tsv");
  ensure(digest(text.data(), text.size()) == "00b5f01de6e69769ec9372bf00ffacc7a45f29a8e2749c56f397d1b91ed94e87",
         "unsupported MTP index");
  return parse_specs(text, 27, kMtpBytes);
}

std::vector<uint8_t> read_mtp_weights(const std::string &dir) {
  std::ifstream bin(dir + "/mtp.bin", std::ios::binary | std::ios::ate);
  ensure(bin.tellg() == std::streampos(kMtpBytes), "MTP length");
  std::vector<uint8_t> data(kMtpBytes);
  bin.seekg(0);
  ensure(bin.read(reinterpret_cast<char *>(data.data()), kMtpBytes) &&
             digest(data.data(), kMtpBytes) == "840aa5636fa7473d6f2a945106bdfbe4a054fea6bb145adfd9636dfdc8284f7b",
         "MTP digest");
  return data;
}

// The shortlist is used for recursive draft proposals only. Sorting keeps
// the usual smallest-token-ID tie rule after gathering the original rows.
std::vector<int> draft_ids() {
  const char *path = std::getenv("XEN_NEMO_DRAFT_IDS");
  if (!path || !*path)
    return {};
  std::ifstream in(path);
  ensure(bool(in), "cannot open draft token IDs");
  std::vector<int> ids;
  while (in >> std::ws && !in.eof()) {
    int id;
    ensure(bool(in >> id) && unsigned(id) < vocab_size && ids.size() < vocab_size, "invalid draft token ID");
    ids.push_back(id);
  }
  std::sort(ids.begin(), ids.end());
  ensure(!in.bad() && ids.size() >= 256 && ids.size() < vocab_size && ids.size() % 256 == 0 &&
             std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
         "draft IDs require distinct tokens in multiples of 256");
  return ids;
}

HotMap hot_map(const Index &index) {
  HotMap map;
  const char *path = std::getenv("XEN_NEMO_HOT_MAP");
  if (!path || !*path)
    return map;
  std::ifstream in(path);
  ensure(bool(in), "cannot open hot expert map");
  while (in >> std::ws && !in.eof()) {
    int layer, expert;
    ensure(bool(in >> layer >> expert) && unsigned(layer) < map.size() && unsigned(expert) < 512, "invalid hot expert");
    auto &list = map[layer];
    if (list.empty())
      ensure(std::any_of(index[layer].begin(), index[layer].end(), [](const Spec &s) {
        return s.key == "ffn_up_exps.weight" && s.sha == "-" && s.type == "MXFP4";
      }), "hot map references a non-host layer");
    ensure(std::find(list.begin(), list.end(), expert) == list.end(), "duplicate hot expert");
    list.push_back(expert);
  }
  ensure(!in.bad(), "hot map read error");
  return map;
}

} // namespace xenithium::nemochonk
