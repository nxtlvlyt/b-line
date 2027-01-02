// Muse DSpine v1 contract gate: the supplied Muse-Glimmer-1.5-30B-DSpine checkpoint
// contract (zouyee/Muse-Glimmer-1.5-30B-DSpine, revision 47c4823fb234b4c12276cff39680d37cee49861d) against this
// repository's DSpine v1 loader:
//   1. the fixture config (tests/data/muse/dspine/config.json) through DFlashConfig::load: five causal GQA layers,
//      target layers [1,13,25,37,49], code bridge code_size 1024 / rank 512, head top-k 16, block size 8, and the
//      accepted selected-prefix fields (serial decode, terminal false, feature writes true) with the serial_table
//      second pass;
//   2. the code-bridge tensor contract (dspine_head.cpp's dspine_bridge_contract, the same checks DFlash::load_dspine
//      runs) on a synthetic sparse-header checkpoint -- no device, no Muse target server;
//   3. the named rejections: a wrong / missing code-bridge field, an unsupported second-pass mode, a malformed
//      config, and a DSpine2 dir that DFlashConfig::load refuses by name.
// BOUNDARY: this repository has no Muse target server / drafter runtime. The gate validates the checkpoint
// contract only and never pretends an end-to-end Muse success; a Muse DSpineDraftModel dir is never routed through
// Qwen38DSpine2.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/dspine2/engine.hpp"
#include "xenithium/kernels/drafter/dspine.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/dtype.hpp"

namespace arch = xenithium::arch;
namespace ds2 = xenithium::arch::dspine2;
namespace mdl = xenithium::model;
namespace fs = std::filesystem;

// Defined in src/arch/common/dspine_head.cpp (a host source of xenithium_arch); the header that would normally
// declare it is outside this task's file set. Same signature as the definition -- one contract, one source.
namespace xenithium::arch::dflash {
void dspine_bridge_contract(const mdl::Checkpoint &ck, int hidden, int layers, int64_t vocab);
}

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::string read_whole_file(const std::string &path) {
  std::ifstream f(path);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::string fixture_dir() { return std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/muse/dspine"; }

std::string qwen4_dspine2_dir() { return std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2"; }

// A fresh temp dir per case, removed before the write: stale state from an interrupted run never seeds a test.
std::vector<fs::path> g_dirs;
fs::path fresh_dir(const std::string &name) {
  const fs::path d = fs::temp_directory_path() / ("bline_test_dspine_v1_" + name);
  fs::remove_all(d);
  fs::create_directories(d);
  g_dirs.push_back(d);
  return d;
}

// The fixture text with one exact substring replaced. The target must occur exactly once: a fixture that drifted
// would silently turn a rejection case into a no-op (a misleading success).
std::string mutate(const std::string &base, const std::string &from, const std::string &to) {
  const size_t p = base.find(from);
  if (p == std::string::npos || base.find(from, p + 1) != std::string::npos)
    throw std::runtime_error("mutation target not found exactly once: " + from);
  return base.substr(0, p) + to + base.substr(p + from.size());
}

std::string load_msg(const std::string &dir) {
  try {
    arch::DFlashConfig::load(dir);
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

std::string contract_msg(const mdl::Checkpoint &ck, int hidden, int layers, int64_t vocab) {
  try {
    xenithium::arch::dflash::dspine_bridge_contract(ck, hidden, layers, vocab);
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

// ---- the synthetic code-bridge checkpoint ---------------------------------------------------------------
struct ST {
  std::string name, dtype;
  std::vector<int64_t> shape;
};

// A safetensors file whose data is never written: the header, then the file sized past the last tensor (a sparse
// file: the checkpoint reader only reads headers and checks the offsets against the size; the holes read as zeros,
// which is exactly what the zero-terminal-projection check sees). (test_qwen4_host's sparse_shard pattern.)
void sparse_shard(const fs::path &p, const std::vector<ST> &ts) {
  std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
  uint64_t off = 0;
  for (const ST &t : ts) {
    uint64_t n = mdl::dtype_size(mdl::dtype_from_string(t.dtype));
    std::string sh;
    for (size_t i = 0; i < t.shape.size(); ++i) {
      n *= static_cast<uint64_t>(t.shape[i]);
      sh += (i ? "," : "") + std::to_string(t.shape[i]);
    }
    h += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" +
         std::to_string(off) + "," + std::to_string(off + n) + "]}";
    off += n;
  }
  h += "}";
  while ((h.size() + 8) % 8) h += ' ';
  {
    std::ofstream o(p, std::ios::binary);
    const uint64_t hn = h.size();
    for (int i = 0; i < 8; ++i) o.put(static_cast<char>((hn >> (8 * i)) & 0xff));
    o << h;
  }
  fs::resize_file(p, 8 + h.size() + off);
}

// A shard with real data: one tensor filled with `fill` (little-endian uint16).
void dense_st(const fs::path &p, const ST &t, uint16_t fill) {
  uint64_t n = mdl::dtype_size(mdl::dtype_from_string(t.dtype));
  std::string sh;
  for (size_t i = 0; i < t.shape.size(); ++i) {
    n *= static_cast<uint64_t>(t.shape[i]);
    sh += (i ? "," : "") + std::to_string(t.shape[i]);
  }
  std::string h = "{\"__metadata__\":{\"format\":\"pt\"},\"" + t.name + "\":{\"dtype\":\"" + t.dtype +
                  "\",\"shape\":[" + sh + "],\"data_offsets\":[0," + std::to_string(n) + "]}}";
  while ((h.size() + 8) % 8) h += ' ';
  std::ofstream o(p, std::ios::binary);
  const uint64_t hn = h.size();
  for (int i = 0; i < 8; ++i) o.put(static_cast<char>((hn >> (8 * i)) & 0xff));
  o << h;
  o.seekp(8 + hn);
  for (uint64_t i = 0; i < n / 2; ++i) {
    o.put(static_cast<char>(fill & 0xff));
    o.put(static_cast<char>((fill >> 8) & 0xff));
  }
}

// The nine bridge tensors DFlash::load_dspine demands, at the supplied Muse checkpoint's sizes
// (hidden 6656, five layers, vocab 202048). The kernel constants pin code 1024 / rank 512.
std::vector<ST> bridge_tensors(int hidden, int layers, int64_t vocab) {
  constexpr int64_t Cd = xenithium::kernels::kDsCode, Rk = xenithium::kernels::kDsRank;
  static_assert(Cd == 1024 && Rk == 512, "the DSpine kernel constants are code 1024 / rank 512");
  return {
      {"selected_prefix_bridge.read_weight", "BF16", {Cd, hidden}},
      {"selected_prefix_bridge.early_read_weights", "BF16", {layers - 1, Cd, hidden}},
      {"selected_prefix_bridge.feature_write_weights", "BF16", {layers, hidden, Rk}},
      {"selected_prefix_bridge.gate.weight", "BF16", {Rk, Cd}},
      {"selected_prefix_bridge.predecessor_gate.weight", "BF16", {Rk, Cd}},
      {"selected_prefix_bridge.prev.weight", "BF16", {Rk, Cd}},
      {"selected_prefix_bridge.gate.bias", "BF16", {Rk}},
      {"selected_prefix_bridge.codebook", "BF16", {vocab, Cd}},
      {"selected_prefix_bridge.out.weight", "BF16", {Cd, Rk}},
  };
}

// ---- 1. the supplied config through the real loader -------------------------------------------------------
void test_muse_config_happy() {
  const std::string dir = fixture_dir();
  arch::DFlashConfig dc;
  try {
    dc = arch::DFlashConfig::load(dir);
  } catch (const std::exception &e) {
    // a drifted or corrupted fixture must FAIL cleanly here, never abort the gate
    expect(false, std::string("the supplied Muse config must parse as DSpine v1: ") + e.what());
    return;
  }
  expect(dc.kind == arch::DFlashConfig::Kind::dspine, "the supplied Muse config parses as DSpine v1 (Kind::dspine), never DFlash 2 or DSpine2");
  expect(dc.hidden == 6656 && dc.inter == 19968 && dc.layers == 5 && dc.q_heads == 32 && dc.kv_heads == 8 && dc.head_dim == 128 &&
             dc.vocab == 202048,
         "five causal GQA layers at the supplied sizes: hidden 6656, intermediate 19968, 32 q / 8 kv heads, head dim 128, vocab 202048");
  expect(dc.causal && dc.trained_block == 8 && dc.block == 8, "block size 8, causal inside the block");
  expect(dc.target_layers == std::vector<int>{1, 13, 25, 37, 49} && dc.target_layers_total == 52,
         "target layers [1,13,25,37,49] of the 52-layer Muse target");
  expect(dc.bridge_eps == 1e-6 && dc.sel_topk == 16,
         "code-bridge eps 1e-6, head top-k 16 (code_size 1024 / rank 512 enforced as kernel constants)");
  expect(dc.mask_id == 201818 && dc.window == 2048 && dc.theta == 500000.0 && dc.max_positions == 1048576,
         "mask token 201818, sliding window 2048, rope theta 500000, max positions 1048576");
  // the accepted selected-prefix fields, pinned on the raw config (the loader accepts serial / terminal false /
  // feature writes true and rejects anything else by name)
  const auto mc = mdl::ModelConfig::load(dir);
  const xenithium::json::Value &t = mc.root();
  const auto &d = mdl::ModelConfig::need(t, "dflash_config");
  expect(mdl::ModelConfig::str_or(d, "selected_prefix_decode_mode", "") == "serial", "selected_prefix_decode_mode serial accepted");
  expect(!mdl::ModelConfig::need_bool(d, "selected_prefix_terminal"), "selected_prefix_terminal false accepted");
  expect(mdl::ModelConfig::need_bool(d, "selected_prefix_feature_writes"), "selected_prefix_feature_writes true accepted");
  expect(mdl::ModelConfig::str_or(d, "selected_prefix_feature_write_mode", "") == "independent",
         "selected_prefix_feature_write_mode independent accepted");
  expect(mdl::ModelConfig::need_ints(d, "selected_prefix_feature_layers") == std::vector<int64_t>{1, 2, 3, 4, 5},
         "selected_prefix_feature_layers = every layer (1..5)");
  const auto &cb = mdl::ModelConfig::need(d, "selected_prefix_code_bridge");
  expect(mdl::ModelConfig::need_int(cb, "code_size") == 1024 && mdl::ModelConfig::need_int(cb, "rank") == 512,
         "code bridge code_size 1024, rank 512");
  const auto &sp = mdl::ModelConfig::need(t, "code_bridge_second_pass");
  expect(mdl::ModelConfig::str_or(sp, "mode", "") == "serial_table" && mdl::ModelConfig::need_int(sp, "first_exact") == 4 &&
             mdl::ModelConfig::need_int(sp, "head_topk") == 16,
         "second pass serial_table, first_exact 4 (= layers - 1), head_topk 16");
  std::printf("[PASS] test_muse_config_happy (tests/data/muse/dspine/config.json == zouyee/Muse-Glimmer-1.5-30B-DSpine contract)\n");
}

// ---- 2. the routing boundary: never through Qwen38DSpine2 ---------------------------------------------------
void test_muse_routing_boundary() {
  expect(arch::is_dspine_arch("DSpineDraftModel") && !arch::is_dspine2_arch("DSpineDraftModel"),
         "DSpineDraftModel is DSpine v1, not DSpine2");
  const auto det = ds2::detect_dspine2_dir(fixture_dir());
  expect(!det.is_dspine2, "detect_dspine2_dir does not claim the Muse dir (never routed through Qwen38DSpine2)");
  const auto mc = mdl::ModelConfig::load(fixture_dir());
  expect(mc.root().get("dspine2_config") == nullptr, "the Muse config carries no dspine2_config");
  // the other direction: a DSpine2 dir is refused by name, never taken for a DFlash / DSpine v1 config
  const std::string q4 = qwen4_dspine2_dir();
  expect(ds2::detect_dspine2_dir(q4).is_dspine2, "the Qwen4 DSpine2 fixture is detected as DSpine2");
  const std::string msg = load_msg(q4);
  expect(!msg.empty() && msg.find("DSpine2") != std::string::npos,
         "DFlashConfig::load names DSpine2 instead of loading it (got: " + msg + ")");
  std::printf("[PASS] test_muse_routing_boundary (Muse stays v1; DSpine2 dirs are named, never silently loaded)\n");
}

// ---- 3. the code-bridge tensor contract on a synthetic checkpoint -------------------------------------------
void test_code_bridge_contract() {
  constexpr int H = 6656, L = 5;
  constexpr int64_t V = 202048;
  {  // happy: the exact contract, sparse headers only (no data, no device, no Muse target)
    const fs::path dir = fresh_dir("bridge_ok");
    sparse_shard(dir / "model.safetensors", bridge_tensors(H, L, V));
    const auto ck = mdl::Checkpoint::open(dir.string());
    expect(ck.size() == 9u, "the synthetic checkpoint exposes the nine bridge tensors");
    expect(contract_msg(ck, H, L, V).empty(), "dspine_bridge_contract accepts the Muse-shaped synthetic checkpoint");
  }
  {  // a wrong shape: named, with the expected and got shapes
    const fs::path dir = fresh_dir("bridge_shape");
    auto ts = bridge_tensors(H, L, V);
    for (auto &t : ts)
      if (t.name == "selected_prefix_bridge.read_weight") t.shape = {512, H};
    sparse_shard(dir / "model.safetensors", ts);
    const auto ck = mdl::Checkpoint::open(dir.string());
    const std::string msg = contract_msg(ck, H, L, V);
    expect(!msg.empty() && msg.find("read_weight") != std::string::npos && msg.find("unexpected shape") != std::string::npos &&
               msg.find("expected [1024, 6656]") != std::string::npos,
           "a wrong bridge shape fails by name with both shapes (got: " + msg + ")");
  }
  {  // a missing tensor: named
    const fs::path dir = fresh_dir("bridge_missing");
    auto ts = bridge_tensors(H, L, V);
    ts.erase(std::remove_if(ts.begin(), ts.end(), [](const ST &t) { return t.name == "selected_prefix_bridge.gate.bias"; }), ts.end());
    sparse_shard(dir / "model.safetensors", ts);
    const auto ck = mdl::Checkpoint::open(dir.string());
    const std::string msg = contract_msg(ck, H, L, V);
    expect(!msg.empty() && msg.find("missing selected_prefix_bridge.gate.bias") != std::string::npos,
           "a missing bridge tensor fails by name (got: " + msg + ")");
  }
  {  // a wrong dtype: named
    const fs::path dir = fresh_dir("bridge_dtype");
    auto ts = bridge_tensors(H, L, V);
    for (auto &t : ts)
      if (t.name == "selected_prefix_bridge.codebook") t.dtype = "F32";
    sparse_shard(dir / "model.safetensors", ts);
    const auto ck = mdl::Checkpoint::open(dir.string());
    const std::string msg = contract_msg(ck, H, L, V);
    expect(!msg.empty() && msg.find("codebook") != std::string::npos && msg.find("bf16") != std::string::npos,
           "a non-bf16 bridge tensor fails by name (got: " + msg + ")");
  }
  {  // a nonzero terminal projection: refused (the checkpoints this serves disable it)
    const fs::path dir = fresh_dir("bridge_terminal");
    auto ts = bridge_tensors(H, L, V);
    ts.erase(std::remove_if(ts.begin(), ts.end(), [](const ST &t) { return t.name == "selected_prefix_bridge.out.weight"; }), ts.end());
    sparse_shard(dir / "model.safetensors", ts);
    dense_st(dir / "b.safetensors", {"selected_prefix_bridge.out.weight", "BF16", {1024, 512}}, 0x3f80u);  // bf16 1.0
    const auto ck = mdl::Checkpoint::open(dir.string());
    const std::string msg = contract_msg(ck, H, L, V);
    expect(!msg.empty() && msg.find("nonzero terminal projection") != std::string::npos,
           "a nonzero out.weight is refused as an unimplemented terminal projection (got: " + msg + ")");
  }
  {  // misleading-success guard: a checkpoint that is not a DSpine bridge at all must fail, not pass
    const fs::path dir = fresh_dir("bridge_not_dspine");
    sparse_shard(dir / "model.safetensors", {{"fc.weight", "BF16", {H, 5 * H}}});
    const auto ck = mdl::Checkpoint::open(dir.string());
    const std::string msg = contract_msg(ck, H, L, V);
    expect(!msg.empty() && msg.find("missing selected_prefix_bridge.read_weight") != std::string::npos,
           "a non-bridge checkpoint fails on the first bridge tensor, never passes (got: " + msg + ")");
  }
  std::printf("[PASS] test_code_bridge_contract (names / shapes / dtypes / zero terminal projection, sparse headers, no device)\n");
}

// ---- 4. the named config rejections --------------------------------------------------------------------------
void test_config_rejections() {
  const std::string base = read_whole_file(fixture_dir() + "/config.json");
  struct Case {
    const char *name;
    std::string from, to, needle;
  };
  const std::vector<Case> cases = {
      {"code_size wrong", "\"code_size\": 1024", "\"code_size\": 512", "code_size"},
      {"rank missing", "\"rank\": 512,", "", "rank"},
      {"second-pass mode unsupported", "\"mode\": \"serial_table\"", "\"mode\": \"parallel\"", "code_bridge_second_pass"},
      {"decode mode unsupported", "\"selected_prefix_decode_mode\": \"serial\"", "\"selected_prefix_decode_mode\": \"parallel\"",
       "selected_prefix_decode_mode"},
      {"terminal true", "\"selected_prefix_terminal\": false", "\"selected_prefix_terminal\": true", "selected_prefix_terminal"},
      {"draft_block_causal false", "\"draft_block_causal\": true", "\"draft_block_causal\": false", "draft_block_causal"},
      {"feature write mode unsupported", "\"selected_prefix_feature_write_mode\": \"independent\"",
       "\"selected_prefix_feature_write_mode\": \"shared\"", "selected_prefix_feature_write_mode"},
      {"foreign architecture", "\"DSpineDraftModel\"", "\"SomeOtherModel\"", "architectures"},
  };
  for (const Case &c : cases) {
    const fs::path dir = fresh_dir("cfg_" + std::string(c.name));
    std::string text;
    try {
      text = mutate(base, c.from, c.to);
    } catch (const std::exception &e) {
      // the fixture drifted (the target no longer occurs exactly once): FAIL cleanly, never abort
      expect(false, std::string("fixture drift in case '") + c.name + "': " + e.what());
      continue;
    }
    {
      std::ofstream f(dir / "config.json");
      f << text;
    }
    const std::string msg = load_msg(dir.string());
    expect(!msg.empty() && msg.find(c.needle) != std::string::npos,
           std::string("rejected: ") + c.name + " (got: " + msg + ")");
  }
  {  // malformed input: a truncated config.json fails by name, never parses
    const fs::path dir = fresh_dir("cfg_truncated");
    {
      std::ofstream f(dir / "config.json");
      f << base.substr(0, base.size() / 2);
    }
    expect(!load_msg(dir.string()).empty(), "rejected: malformed (truncated) config.json");
  }
  std::printf("[PASS] test_config_rejections (every unsupported field / mode fails by name; malformed input rejected)\n");
}

}  // namespace

int main() {
  std::printf("dspine (Muse DSpine v1 contract gate)\n");
  std::printf("BOUNDARY: this repository has no Muse target server / drafter runtime; the Muse DSpine v1 checkpoint\n"
              "          (zouyee/Muse-Glimmer-1.5-30B-DSpine) is validated at the contract level only: its config\n"
              "          parses through DFlashConfig::load and its code-bridge tensor names / shapes / dtypes match\n"
              "          the DSpine v1 loader. A Muse DSpineDraftModel dir is never routed through Qwen38DSpine2.\n");
  test_muse_config_happy();
  test_muse_routing_boundary();
  test_code_bridge_contract();
  test_config_rejections();
  for (const fs::path &d : g_dirs) fs::remove_all(d);
  if (g_failures) {
    std::printf("dspine_v1: %d CHECK(S) FAILED\n", g_failures);
    return 1;
  }
  std::printf("dspine_v1: ALL CHECKS PASS\n");
  return 0;
}
