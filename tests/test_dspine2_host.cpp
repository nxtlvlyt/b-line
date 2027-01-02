// B-Line v1.5.7 · Qwen4 DSpine2 comprehensive host test suite (CPU-only, ZE_AFFINITY_MASK=99).
// Verifies:
//   1. Config JSON parsing, Qwen4DSpine2DraftModel & BLineDBlazeV4DraftModel auto-detect,
//      legacy DFlash2 fallback, and the ~319 MiB zero-KV VRAM saving @ 16 slots vs the DFlash2 ring.
//   2. CLSM QSA shared-KV indexing (dense <= 2048, sparse 4-tok blocks + W_LOC=512 tail,
//      TP4 QsaKvSplit::tokens disjoint ownership, Gemma 1+w norm, NeoX RoPE, p_sink/lse_all).
//   3. CLSM GDN: 4-tap masked conv, exact 7x7 nilpotent WY inverse (I+L)(I-L)(I+L^2)(I+L^4)==I,
//      in-block WY7 == sequential DeltaNet parity (< 1e-5) with read-only S_0,
//      3-tap shift ring (commit_len=1,2,3,5), RadixCache is_cont=false isolation,
//      58 KiB snapshot round-trip, and eager-2L commit + accept=0 == lazy replay parity.
//   4. SDCB 4-hop QSP-Bridge: SwiGLU translator, hybrid core + top-2 clusters, novelty mask -1e9,
//      joint softmax, expected embedding, 8-head causal ALiBi spine causality, recurrent gate,
//      RMS writeback, acceptance/rollback & prefix-fork isolation.
//   5. Causal Tail Corrector with use_innov=true + strict causality + coupled Gumbel-Max.
//   6. Full-block acceptance (wave5 draft-loop follow-up): the engine's per-slot lifecycle -- one-row anchor,
//      then an eight-row block -- through commit replay, snapshot, continue and reset, with the drift /
//      stale-state / reorder detections that make a skipped or reordered orchestration fail, not pass.
//   7. The draft chain the card runs (run_draft_chain), at the shipped shapes over bounds-checked memory: every kernel
//      stays inside the buffers it is handed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/dflash_plan.hpp"
#include "xenithium/arch/common/dspine2/clsm_reader.hpp"
#include "xenithium/arch/common/dspine2/config.hpp"
#include "xenithium/arch/common/dspine2/engine.hpp"
#include "xenithium/arch/common/dspine2/sdcb_bridge.hpp"
#include "dspine2_chain_fixture.hpp"
#include "xenithium/arch/common/dspine2/chain_ref.hpp"
#include "xenithium/arch/common/dspine2/target_adapter.hpp"
#include "xenithium/arch/qwen38/dspine2.hpp"
#include "xenithium/arch/qwen38/dspine2_chain.hpp"
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/gumbel.hpp"
#include "xenithium/util/json.hpp"

namespace ds2 = xenithium::arch::dspine2;
namespace arch = xenithium::arch;
namespace dsl = xenithium::arch::qwen38::dspine2_loader;
namespace mdl = xenithium::model;

namespace {

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void check_msg(bool cond, const std::string &msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

std::string read_whole_file(const std::string &path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void check_near(float a, float b, float tol, const char *msg) {
  if (std::isnan(a) || std::isnan(b) || std::fabs(a - b) > tol) {
    std::fprintf(stderr, "FAIL: %s (got %.6e vs expected %.6e, tol %.2e)\n", msg, a, b, tol);
    std::exit(1);
  }
}

// Deterministic gaussian noise: fixed seed, fixed sd.
std::vector<float> rnd_f32(size_t n, unsigned seed, float sd) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<float> v(n);
  for (auto &x : v) x = nd(rng);
  return v;
}

void test_config_autodetect_and_vram() {
  namespace fs = std::filesystem;
  const fs::path dir_ds2 = fs::temp_directory_path() / "bline_test_dspine2_cfg";
  const fs::path dir_df2 = fs::temp_directory_path() / "bline_test_dflash2_cfg";
  fs::create_directories(dir_ds2);
  fs::create_directories(dir_df2);

  {
    std::ofstream f(dir_ds2 / "config.json");
    f << R"({
      "architectures": ["Qwen4DSpine2DraftModel"],
      "dspine2_config": {"version": 2},
      "num_hidden_layers": 5,
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "vocab_size": 248320,
      "block_size": 8,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "zero_draft_kv": true,
      "enable_sdcb": true,
      "enable_causal_tail": true,
      "qsa_target_layers": [23, 27, 31, 35, 39],
      "gdn_layer_map": [-1, 34, -1, 38, -1],
      "gdn_modes": ["none", "readonly", "none", "inblock_wy", "none"],
      "tail_use_innov": true
    })";
  }
  {
    std::ofstream f(dir_df2 / "config.json");
    f << R"({"architectures": ["DFlashDraftModel"], "num_hidden_layers": 5, "hidden_size": 2048})";
  }

  const auto info_ds2 = ds2::detect_dspine2_dir(dir_ds2.string());
  check(info_ds2.is_dspine2, "Qwen4DSpine2DraftModel must be auto-detected");
  check(info_ds2.cfg.zero_draft_kv, "zero_draft_kv must be true");
  check(info_ds2.cfg.qsa_target_layers.size() == 5u && info_ds2.cfg.qsa_target_layers[0] == 23 && info_ds2.cfg.qsa_target_layers[4] == 39,
        "qsa_target_layers parsed");
  check(info_ds2.cfg.gdn_layer_map.size() == 5u && info_ds2.cfg.gdn_layer_map[1] == 34 && info_ds2.cfg.gdn_layer_map[3] == 38,
        "gdn_layer_map parsed");
  check(info_ds2.cfg.gdn_modes[1] == ds2::GdnReaderMode::readonly && info_ds2.cfg.gdn_modes[3] == ds2::GdnReaderMode::inblock_wy,
        "gdn_modes parsed");
  check(info_ds2.cfg.tail.use_innov, "tail.use_innov parsed");

  const auto info_df2 = ds2::detect_dspine2_dir(dir_df2.string());
  check(!info_df2.is_dspine2, "legacy DFlashDraftModel must stay on DFlash2 path");
  check(arch::is_block_drafter_arch("Qwen4DSpine2DraftModel"), "arch registry includes Qwen4DSpine2DraftModel");
  check(arch::is_block_drafter_arch("BLineDBlazeV4DraftModel"), "arch registry includes BLineDBlazeV4DraftModel");

  const auto vram = ds2::compute_vram_accounting(info_ds2.cfg, 16);
  const double slot_kib = static_cast<double>(vram.per_slot_state_bytes) / 1024.0;
  const double delta_mib = static_cast<double>(vram.net_delta_bytes) / (1024.0 * 1024.0);
  check(slot_kib > 25.0 && slot_kib < 70.0, "per-slot state stays within ~58 KiB budget");
  check(delta_mib < -300.0, "16-slot zero-KV saves > 300 MiB vs DFlash2 (~-319 MiB computed)");

  fs::remove_all(dir_ds2);
  fs::remove_all(dir_df2);
  std::printf("[PASS] test_config_autodetect_and_vram (slot=%.1f KiB, 16-slot delta=%.1f MiB)\n", slot_kib, delta_mib);
}

void test_clsm_qsa_plan_tp4_and_math() {
  // Dense mode L_c <= 2048
  const auto p_dense = ds2::build_clsm_qsa_plan(1024, {0, 10, 50}, 0, 1, false);
  check(p_dense.dense_mode && p_dense.positions.size() == 1024u, "dense mode reads all [0..L_c)");

  // Sparse mode L_c = 8192: selected 4-tok blocks (including overlapping & out-of-range) union W_LOC=512 tail
  const std::vector<int32_t> sel = {10, 5, 10, 2000, 9999, -1};  // block 2000 = [8000..8003] overlaps tail [7680..8191]
  const auto p_sparse = ds2::build_clsm_qsa_plan(8192, sel, 0, 1, false);
  check(!p_sparse.dense_mode, "L_c=8192 enters sparse mode");
  // Expected unique positions: block 5 (4) + block 10 (4) + tail [7680..8191] (512) = 520
  check(p_sparse.positions.size() == 520u, "sparse deduped count == 520");
  check(std::is_sorted(p_sparse.positions.begin(), p_sparse.positions.end()), "positions sorted");

  // TP4 QsaKvSplit::tokens partitioning: 4 cards must be pairwise disjoint and union == full set
  std::unordered_set<int32_t> union_pos;
  size_t sum_cards = 0;
  for (int c = 0; c < 4; ++c) {
    const auto pc = ds2::build_clsm_qsa_plan(8192, sel, c, 4, true);
    sum_cards += pc.positions.size();
    for (int32_t pos : pc.positions) {
      check((pos % 4) == c, "TP4 token ownership pos % 4 == card");
      check(union_pos.insert(pos).second, "TP4 token shards are pairwise disjoint");
    }
  }
  check(sum_cards == p_sparse.positions.size() && union_pos.size() == p_sparse.positions.size(),
        "TP4 union equals full sparse plan");

  // Exact numerical QSA attention check (Gemma 1+w norm, NeoX RoPE, p_sink + lse_all, causality)
  const int M = 4, NH = 4, NKV = 2, HD = 16, Lc = 12;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  auto randv = [&](size_t n) {
    std::vector<float> v(n);
    for (float &x : v) x = nd(rng);
    return v;
  };
  auto q_in = randv(M * NH * HD);
  auto k_blk = randv(M * NKV * HD);
  auto v_blk = randv(M * NKV * HD);
  auto k_tgt = randv(Lc * NKV * HD);
  auto v_tgt = randv(Lc * NKV * HD);
  auto qw = randv(HD);
  auto kw = randv(HD);
  std::vector<float> sinks = {0.5f, -0.5f, 1.2f, 0.0f};
  const auto plan = ds2::build_clsm_qsa_plan(Lc, {}, 0, 1, false);
  const auto r1 = ds2::clsm_qsa_attend_ref(M, NH, NKV, HD, Lc, 1000000.0f, 1e-6f, plan,
                                           q_in.data(), k_blk.data(), v_blk.data(),
                                           k_tgt.data(), v_tgt.data(), qw.data(), kw.data(), sinks.data());
  for (float p : r1.p_sink) check(p > 0.0f && p < 1.0f, "p_sink strictly in (0,1)");
  for (float l : r1.lse_all) check(std::isfinite(l), "lse_all finite");

  // Mutating future block row 3 must have ZERO effect on output of row 1 (strict intra-block causality)
  auto k_blk2 = k_blk;
  auto v_blk2 = v_blk;
  for (int i = 0; i < NKV * HD; ++i) {
    k_blk2[3 * NKV * HD + i] += 5.0f;
    v_blk2[3 * NKV * HD + i] -= 3.0f;
  }
  const auto r2 = ds2::clsm_qsa_attend_ref(M, NH, NKV, HD, Lc, 1000000.0f, 1e-6f, plan,
                                           q_in.data(), k_blk2.data(), v_blk2.data(),
                                           k_tgt.data(), v_tgt.data(), qw.data(), kw.data(), sinks.data());
  for (int i = 0; i < 2 * NH * HD; ++i) check_near(r1.out[i], r2.out[i], 0.0f, "QSA intra-block causality");

  std::printf("[PASS] test_clsm_qsa_plan_tp4_and_math (TP4 disjoint union=%zu, causality exact)\n", union_pos.size());
}

void test_clsm_gdn_wy7_ring_snapshot_and_eager() {
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.0f, 0.35f);

  // 1. Exact 7x7 nilpotent WY inverse identity: (I + L) * (I - L)(I + L^2)(I + L^4) == I
  float L[7][7] = {};
  for (int i = 1; i < 7; ++i) {
    for (int j = 0; j < i; ++j) L[i][j] = nd(rng);
  }
  float inv[7][7] = {};
  ds2::wy7_lower_unit_inverse(L, inv, 7);
  float max_id_err = 0.0f;
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) {
      float prod = 0.0f;
      for (int p = 0; p < 7; ++p) {
        const float Aip = (i == p) ? 1.0f : ((p < i) ? L[i][p] : 0.0f);
        prod += Aip * inv[p][j];
      }
      const float exp_v = (i == j) ? 1.0f : 0.0f;
      max_id_err = std::max(max_id_err, std::fabs(prod - exp_v));
    }
  }
  check(max_id_err < 1e-5f, "WY7 (I+L)*inv == I");

  // 2. Chunked in-block WY7 == sequential DeltaNet step-by-step parity (< 1e-5) with READ-ONLY S_0
  const int M = 7, K = 32, V = 32;
  std::vector<float> S0(V * K), q(M * K), k(M * K), v(M * V), g(M), beta(M);
  for (float &x : S0) x = nd(rng);
  for (float &x : q) x = nd(rng) * 0.25f;
  for (float &x : k) x = nd(rng) * 0.25f;
  for (float &x : v) x = nd(rng);
  for (int i = 0; i < M; ++i) {
    g[i] = -0.05f - 0.1f * std::fabs(nd(rng));
    beta[i] = 1.0f / (1.0f + std::exp(-nd(rng)));
  }
  const std::vector<float> S0_orig = S0;
  std::vector<float> out_wy(M * V, 0.0f);
  ds2::clsm_gdn_inblock_wy_ref(M, K, V, S0.data(), q.data(), k.data(), v.data(), g.data(), beta.data(), out_wy.data());
  check(S0 == S0_orig, "clsm_gdn_inblock_wy_ref keeps target S_0 strictly read-only");

  std::vector<float> S_seq = S0;
  std::vector<float> out_seq(M * V, 0.0f);
  ds2::gdn_sequential_step_ref(M, K, V, S_seq.data(), q.data(), k.data(), v.data(), g.data(), beta.data(), out_seq.data());
  float max_wy_err = 0.0f;
  for (size_t i = 0; i < out_wy.size(); ++i) max_wy_err = std::max(max_wy_err, std::fabs(out_wy[i] - out_seq[i]));
  check(max_wy_err < 1e-5f, "WY7 chunked output matches sequential DeltaNet (< 1e-5)");

  // 2b. The layer-wide reference (4 value heads on 2 key heads) == the recurrence run on each head's own slices
  {
    const int nk = 2, nv = 4, hd = 16;
    std::vector<float> Sl(nv * hd * hd), ql(M * nk * hd), kl(M * nk * hd), vl(M * nv * hd), gl(M * nv), bl(M * nv);
    for (float &x : Sl) x = nd(rng);
    for (float &x : ql) x = nd(rng) * 0.25f;
    for (float &x : kl) x = nd(rng) * 0.25f;
    for (float &x : vl) x = nd(rng);
    for (float &x : gl) x = -0.05f - 0.1f * std::fabs(nd(rng));
    for (float &x : bl) x = 1.0f / (1.0f + std::exp(-nd(rng)));
    std::vector<float> got(M * nv * hd);
    ds2::clsm_gdn_inblock_wy_heads_ref(M, nk, nv, hd, Sl.data(), ql.data(), kl.data(), vl.data(), gl.data(), bl.data(), got.data());
    float err = 0.0f;
    for (int j = 0; j < nv; ++j) {
      std::vector<float> S1(Sl.begin() + j * hd * hd, Sl.begin() + (j + 1) * hd * hd), q1, k1, v1, g1, b1, o1(M * hd);
      for (int i = 0; i < M; ++i) {
        const int key = (i * nk + j / 2) * hd, val = (i * nv + j) * hd;
        q1.insert(q1.end(), ql.begin() + key, ql.begin() + key + hd);
        k1.insert(k1.end(), kl.begin() + key, kl.begin() + key + hd);
        v1.insert(v1.end(), vl.begin() + val, vl.begin() + val + hd);
        g1.push_back(gl[i * nv + j]);
        b1.push_back(bl[i * nv + j]);
      }
      ds2::gdn_sequential_step_ref(M, hd, hd, S1.data(), q1.data(), k1.data(), v1.data(), g1.data(), b1.data(), o1.data());
      for (int i = 0; i < M; ++i)
        for (int d = 0; d < hd; ++d) err = std::max(err, std::fabs(got[(i * nv + j) * hd + d] - o1[i * hd + d]));
    }
    check(err < 1e-5f, "layer-wide in-block WY7 matches sequential DeltaNet head by head (< 1e-5)");
  }

  // 3. Eager 2-layer commit (accept=3 then accept=0 + 4 new rows) == lazy replay of all 7 rows
  std::vector<float> S_eager = S0;
  std::vector<float> out_eager_next(4 * V, 0.0f);
  ds2::gdn_sequential_step_ref(3, K, V, S_eager.data(), nullptr, k.data(), v.data(), g.data(), beta.data(), nullptr);
  ds2::gdn_sequential_step_ref(4, K, V, S_eager.data(), q.data() + 3 * K, k.data() + 3 * K, v.data() + 3 * V,
                               g.data() + 3, beta.data() + 3, out_eager_next.data());
  float max_eager_err = 0.0f;
  for (int i = 0; i < 4 * V; ++i) max_eager_err = std::max(max_eager_err, std::fabs(out_eager_next[i] - out_seq[3 * V + i]));
  for (size_t i = 0; i < S_eager.size(); ++i) max_eager_err = std::max(max_eager_err, std::fabs(S_eager[i] - S_seq[i]));
  check(max_eager_err < 1e-6f, "eager 2-layer commit + accept=0 equals lazy replay (< 1e-6)");

  // 4. 3-tap shift ring (commit_len=1, 2, 3, 5) + RadixCache is_cont=false isolation + conv4 mask
  ds2::DSpine2GdnBndRing ring;
  ring.init(8);
  std::vector<float> rows(5 * 8);
  for (int r = 0; r < 5; ++r)
    for (int d = 0; d < 8; ++d) rows[r * 8 + d] = static_cast<float>(r + 1);

  ring.push_commit(rows.data(), 1, true);  // [_, _, 1], valid=1
  check(ring.valid == 1 && !ring.tap_is_valid(0) && !ring.tap_is_valid(1) && ring.tap_is_valid(2), "commit_len=1 valid mask");
  check_near(ring.tap_value(2, 0), 1.0f, 1e-2f, "commit_len=1 tap[2]=1");

  ring.push_commit(rows.data() + 8, 2, true);  // [1, 2, 3], valid=3
  check(ring.valid == 3, "commit_len=2 shifts to valid=3");
  check_near(ring.tap_value(0, 0), 1.0f, 1e-2f, "tap[0]=1");
  check_near(ring.tap_value(1, 0), 2.0f, 1e-2f, "tap[1]=2");
  check_near(ring.tap_value(2, 0), 3.0f, 1e-2f, "tap[2]=3");

  ring.push_commit(rows.data(), 5, true);  // [3, 4, 5], valid=3
  check_near(ring.tap_value(0, 0), 3.0f, 1e-2f, "commit_len=5 tap[0]=3");
  check_near(ring.tap_value(2, 0), 5.0f, 1e-2f, "commit_len=5 tap[2]=5");

  // RadixCache non-contiguous restore: is_cont=false must wipe prior taps [3,4,5] before pushing [1]
  ring.push_commit(rows.data(), 1, false);
  check(ring.valid == 1 && !ring.tap_is_valid(0) && !ring.tap_is_valid(1), "RadixCache is_cont=false clears stale taps");
  check_near(ring.tap_value(0, 0), 0.0f, 0.0f, "masked tap[0]==0");
  check_near(ring.tap_value(2, 0), 1.0f, 1e-2f, "fresh tap[2]==1");

  // Masked conv4 tap-major [4, C] sanity check with distinct per-tap/per-channel weights
  std::vector<float> bnd_f(3 * 8, 99.0f), xblk(2 * 8, 1.0f), cw(4 * 8, 0.0f), cy(2 * 8, 0.0f);
  for (int tap = 0; tap < 4; ++tap) {
    for (int c = 0; c < 8; ++c) cw[tap * 8 + c] = 0.1f * static_cast<float>(tap + 1) + 0.01f * static_cast<float>(c);
  }
  ds2::gdn_conv4_masked_ref(2, 8, bnd_f.data(), 0, xblk.data(), cw.data(), cy.data());
  // With bnd_valid=0, row 0 sees only tap 3 (cw[3*8 + c] * 1.0), ignoring 99.0 in bnd_f!
  check_near(cy[0], ds2::silu_f32(0.40f), 1e-6f, "conv4 tap-major masks invalid taps (ch 0)");
  check_near(cy[5], ds2::silu_f32(0.45f), 1e-6f, "conv4 tap-major masks invalid taps (ch 5)");
  // Row 1 sees tap 2 (row 0 = 1.0) + tap 3 (row 1 = 1.0) -> 0.30 + 0.40 = 0.70 for ch 0
  check_near(cy[8 + 0], ds2::silu_f32(0.70f), 1e-6f, "conv4 tap-major row 1 causal sum");

  // 5. 58 KiB snapshot serialize/deserialize bit-exact round-trip
  ds2::DSpine2Config qcfg;
  ds2::DSpine2SlotSnapshot snap;
  snap.init(qcfg);
  snap.sdcb_valid = 1;
  snap.committed_pos = 12345;
  snap.h_prev_bf16[17] = ds2::f32_to_bf16_bits(2.5f);
  snap.aux_prev_bf16[9] = ds2::f32_to_bf16_bits(-1.25f);
  snap.gdn_bnd[1].valid = 2;
  snap.gdn_bnd[1].taps_bf16[2 * 2048 + 5] = ds2::f32_to_bf16_bits(3.0f);
  snap.qsa_sel_lens[3] = 4;
  snap.qsa_sel_blocks[3 * 64 + 2] = 777;
  const auto bytes = snap.serialize();
  check(bytes.size() == snap.byte_size() && bytes.size() < 65536u, "snapshot fits within ~58 KiB");
  ds2::DSpine2SlotSnapshot snap2;
  snap2.deserialize(bytes.data(), bytes.size());
  check(snap2.committed_pos == 12345 && snap2.sdcb_valid == 1, "snapshot header round-trip");
  check(snap2.h_prev_bf16[17] == snap.h_prev_bf16[17] && snap2.aux_prev_bf16[9] == snap.aux_prev_bf16[9], "snapshot vectors round-trip");
  check(snap2.gdn_bnd[1].valid == 2 && snap2.gdn_bnd[1].taps_bf16[2 * 2048 + 5] == snap.gdn_bnd[1].taps_bf16[2 * 2048 + 5],
        "snapshot gdn_bnd round-trip");
  check(snap2.qsa_sel_lens[3] == 4 && snap2.qsa_sel_blocks[3 * 64 + 2] == 777, "snapshot qsa_sel round-trip");

  std::printf("[PASS] test_clsm_gdn_wy7_ring_snapshot_and_eager (id_err=%.2e, wy_err=%.2e, eager_err=%.2e, snap=%zu B)\n",
              max_id_err, max_wy_err, max_eager_err, bytes.size());
}

void test_sdcb_bridge_and_rollback() {
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.2f);
  auto rv = [&](size_t n) {
    std::vector<float> v(n);
    for (float &x : v) x = nd(rng);
    return v;
  };

  ds2::SdcbConfig cfg;
  cfg.hidden = 32;
  cfg.trans_rank = 16;
  cfg.d_sp = 32;
  cfg.sp_heads = 4;
  cfg.sp_head_dim = 8;
  cfg.num_hops = 4;
  cfg.k_core = 16;
  cfg.num_clusters = 8;
  cfg.cluster_size = 8;
  cfg.top_clusters = 2;
  cfg.temperature = 0.8f;

  ds2::SdcbHopWeightsHost hw;
  hw.norm_w.assign(cfg.hidden, 1.0f);
  hw.trans_gate = rv(cfg.trans_rank * cfg.hidden);
  hw.trans_up = rv(cfg.trans_rank * cfg.hidden);
  hw.trans_down = rv(cfg.hidden * cfg.trans_rank);
  hw.sp_in = rv(cfg.d_sp * cfg.hidden);
  hw.sp_q = rv(cfg.d_sp * cfg.d_sp);
  hw.sp_k = rv(cfg.d_sp * cfg.d_sp);
  hw.sp_v = rv(cfg.d_sp * cfg.d_sp);
  hw.sp_o = rv(cfg.d_sp * cfg.d_sp);
  hw.alibi_slopes = {0.5f, 0.25f, 0.125f, 0.0625f};
  hw.rec_gate = rv(cfg.d_sp * 2 * cfg.d_sp);
  hw.wb_proj = rv(cfg.hidden * cfg.d_sp);
  hw.wb_norm.assign(cfg.hidden, 1.0f);
  hw.steer_proj = rv(cfg.hidden * cfg.d_sp);

  ds2::SdcbSharedVocabHost voc;
  voc.vocab_size = 96;
  voc.lm_weight = rv(voc.vocab_size * cfg.hidden);
  voc.embed_weight = rv(voc.vocab_size * cfg.hidden);
  voc.core_ids.resize(cfg.k_core);
  for (int i = 0; i < cfg.k_core; ++i) voc.core_ids[i] = i;
  voc.cluster_centers = rv(cfg.num_clusters * cfg.hidden);
  voc.cluster_ids.resize(cfg.num_clusters * cfg.cluster_size);
  // Intentionally include duplicates of core_ids (0, 1) inside EVERY cluster to verify novelty mask -1e9!
  for (int c = 0; c < cfg.num_clusters; ++c) {
    voc.cluster_ids[c * cfg.cluster_size + 0] = 0;
    voc.cluster_ids[c * cfg.cluster_size + 1] = 1;
    for (int j = 2; j < cfg.cluster_size; ++j) {
      voc.cluster_ids[c * cfg.cluster_size + j] = cfg.k_core + (c * cfg.cluster_size + j) % (voc.vocab_size - cfg.k_core);
    }
  }

  ds2::SdcbSlotState st;
  st.init(cfg.hidden, cfg.d_sp);
  const int M = 7;
  auto h_in = rv(M * cfg.hidden);

  // Run 4 hops sequentially
  std::vector<float> cur = h_in;
  ds2::SdcbHopResult last;
  for (int hop = 0; hop < cfg.num_hops; ++hop) {
    last = ds2::sdcb_hop_ref(cfg, hw, voc, st, cur.data(), M);
    cur = last.h_out;
  }

  const int Ktot = cfg.k_core + cfg.top_clusters * cfg.cluster_size;
  for (int m = 0; m < M; ++m) {
    check(last.dyn_masked_count[m] >= 4, "novelty mask caught >=4 duplicate core tokens across top-2 clusters");
    float sum_p = 0.0f;
    for (int i = 0; i < Ktot; ++i) sum_p += last.last_probs[m * Ktot + i];
    check_near(sum_p, 1.0f, 1e-5f, "joint core+dyn softmax sums to 1");
    // Dynamic slots 0 and 1 of first top cluster are core dupes (0, 1) -> must have exact 0 probability!
    check_near(last.last_probs[m * Ktot + cfg.k_core + 0], 0.0f, 0.0f, "novelty-masked dup prob == 0");
    check_near(last.last_probs[m * Ktot + cfg.k_core + 1], 0.0f, 0.0f, "novelty-masked dup prob == 0");
  }

  // Causal ALiBi spine check: mutating future row 6 must NOT affect output of row 2
  auto h_in2 = h_in;
  for (int d = 0; d < cfg.hidden; ++d) h_in2[6 * cfg.hidden + d] += 10.0f;
  const auto r_a = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in.data(), M);
  const auto r_b = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in2.data(), M);
  for (int m = 0; m <= 2; ++m) {
    for (int d = 0; d < cfg.hidden; ++d) {
      check_near(r_a.h_out[m * cfg.hidden + d], r_b.h_out[m * cfg.hidden + d], 0.0f, "SDCB ALiBi spine causality");
    }
  }

  // Acceptance / rollback & fork isolation
  const ds2::SdcbSlotState saved_before = st;
  st.commit(r_a.h_out.data() + 2 * cfg.hidden, r_a.aux_out.data() + 2 * cfg.d_sp);
  check(st.valid, "commit marks state valid");
  const auto r_after_commit = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in.data(), M);
  float diff_commit = 0.0f;
  for (size_t i = 0; i < r_a.aux_out.size(); ++i) diff_commit = std::max(diff_commit, std::fabs(r_a.aux_out[i] - r_after_commit.aux_out[i]));
  check(diff_commit > 1e-4f, "committed aux_prev influences next step via recurrent gate");

  st = saved_before;  // rollback
  const auto r_rolled = ds2::sdcb_hop_ref(cfg, hw, voc, st, h_in.data(), M);
  for (size_t i = 0; i < r_a.h_out.size(); ++i) check_near(r_a.h_out[i], r_rolled.h_out[i], 0.0f, "rollback restores bit-exact state");

  std::printf("[PASS] test_sdcb_bridge_and_rollback (4-hop, novelty_masked=%d/row, causal & rollback exact)\n",
              last.dyn_masked_count[0]);
}

void test_coupled_gumbel_and_tail_innov() {
  const uint64_t key = 0xCAFEBABE12345678ULL;
  const float g1 = xenithium::util::gumbel(key, 42, 1001);
  const float g2 = xenithium::util::gumbel(key, 42, 1001);
  const float g3 = xenithium::util::gumbel(key, 43, 1001);
  check(g1 == g2 && g1 != g3 && std::isfinite(g1), "coupled Gumbel-Max deterministic & pos-sensitive");

  // Verify CausalTailConfig Qwen4 DSpine2 budget & use_innov defaults
  const auto tc = ds2::CausalTailConfig::qwen4_dspine2();
  check(tc.use_innov && tc.hidden_size == 2048 && tc.tail_intermediate_size == 2048, "Qwen4 tail config use_innov=true");
  check(tc.int4_g128_bytes() > 20u * 1024u * 1024u && tc.int4_g128_bytes() < 26u * 1024u * 1024u, "Qwen4 tail INT4 budget ~23.9 MiB");

  std::printf("[PASS] test_coupled_gumbel_and_tail_innov\n");
}

}  // namespace

void test_upstream_nested_config_schema() {
  const std::string upstream_json = R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "vocab_size": 248320,
    "num_hidden_layers": 5,
    "intermediate_size": 6144,
    "rms_norm_eps": 1e-06,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rope_theta": 10000000,
    "block_size": 8,
    "dflash_config": {
      "target_layer_ids": [19, 23, 27, 31, 35],
      "mask_token_id": 248077,
      "zero_draft_kv": true
    },
    "dspine2_config": {
      "version": 2,
      "qsa_target_layers": [23, 27, 31, 35, 39],
      "qsa_head_dim": 256,
      "qsa_rotary_dim": 64,
      "qsa_num_heads": 16,
      "qsa_num_kv_heads": 2,
      "qsa_use_qo_adapter": true,
      "use_sublayer_conv": true,
      "aux_fusion_rank": 512,
      "ctx_slot_rank": 512,
      "gdn_layer_map": [null, null, 34, 34, 38],
      "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
      "enable_qsp_bridge": true,
      "qsp_core_k": 8192,
      "qsp_hop_layers": [3, 4],
      "qsp_translator_rank": 384,
      "qsp_spine_dim": 512,
      "qsp_num_heads": 8,
      "tail_mode": "causal_dual",
      "tail_intermediate_size": 4096,
      "tail_num_heads": 16,
      "tail_use_self_attn": false,
      "tail_use_lm_head_emb": false,
      "k_sel": 2048,
      "w_loc": 512,
      "pass1_topk_cand": 1024
    }
  })";
  xenithium::json::Value root;
  check(xenithium::json::parse(upstream_json, root), "upstream nested config JSON parses");
  const auto c = ds2::parse_dspine2_config(root);
  check(c.architecture == "Qwen4DSpine2DraftModel" && c.zero_draft_kv, "nested arch + zero_draft_kv");
  check(c.qsa_rotary_dim == 64 && c.qsa_k_sel == 2048 && c.qsa_local_window == 512 && c.mask_token_id == 248077,
        "nested qsa_rotary_dim / k_sel / w_loc / mask_token_id");
  check(c.gdn_layer_map.size() == 5u && c.gdn_layer_map[0] == -1 && c.gdn_layer_map[1] == -1 &&
            c.gdn_layer_map[2] == 34 && c.gdn_layer_map[3] == 34 && c.gdn_layer_map[4] == 38,
        "nested null -> -1 gdn_layer_map");
  check(c.gdn_modes[2] == ds2::GdnReaderMode::readonly && c.gdn_modes[3] == ds2::GdnReaderMode::inblock_wy &&
            c.gdn_modes[4] == ds2::GdnReaderMode::inblock_wy,
        "nested gdn_modes");
  check(c.qsp_hop_layers.size() == 2u && c.qsp_hop_layers[0] == 3 && c.qsp_hop_layers[1] == 4 && c.sdcb_n_hops == 2,
        "nested qsp_hop_layers=[3,4]");
  check(c.tail.tail_intermediate_size == 4096 && c.tail.k_cand == 1024 && !c.tail.use_self_attn && !c.tail.use_lm_head_emb,
        "nested tail_corrector shape & flags");
  check(c.sdcb_k_core == 8192 && c.sdcb_read_rank == 384 && c.sdcb_spine_dim == 512 && c.sdcb_spine_heads == 8,
        "nested qsp core 8192 / translator 384 / spine 512 / 8 heads");
  check(c.tail_mode == "causal_dual" && c.enable_sdcb && c.enable_causal_tail && c.hidden_size == 2048 && c.num_target_layers == 0,
        "nested tail_mode causal_dual accepted; unstated num_target_layers stays 0");
  std::printf("[PASS] test_upstream_nested_config_schema (exact Qwen4-35B-A3B-DSpine2-b8 config.json)\n");
}

// The supplied Qwen4 DSpine2 checkpoint contract: tests/data/qwen4/dspine2 mirrors
// tencent/Qwen4-35B-A3B-DSpine2-b8 (Apache-2.0, rev a548885901d0483d8ccf015593de2b10b2169a0d). Every field the
// loader / engine depends on parses from the raw nested schema (dspine2_config / dflash_config); num_target_layers
// comes from the raw dflash_config (40), and use_fp8_weights=true stays informational (the draft tensors are
// BF16/F32/I64 at that revision) — the production config must parse, not be rejected.
void test_qwen4_dspine2_supplied_contract() {
  namespace fs = std::filesystem;
  const std::string dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2";
  // The fixture must keep the supplied checkpoint's raw num_proposals (the pack converter derives slot_init shapes
  // from it) and its raw num_target_layers inside dflash_config.
  xenithium::json::Value raw;
  check(xenithium::json::parse(read_whole_file(dir + "/config.json"), raw), "supplied Qwen4 DSpine2 fixture JSON parses");
  const xenithium::json::Value *np = raw.get("num_proposals");
  check(np && np->is_number() && np->num == 7.0, "fixture keeps the supplied num_proposals 7");
  const xenithium::json::Value *rdf = raw.get("dflash_config");
  check(rdf && rdf->is_object() && rdf->get("num_target_layers") && rdf->get("num_target_layers")->is_number() &&
            rdf->get("num_target_layers")->num == 40.0,
        "fixture keeps dflash_config.num_target_layers 40");

  const auto info = ds2::detect_dspine2_dir(dir);
  check(info.is_dspine2 && info.architecture == "Qwen4DSpine2DraftModel", "supplied Qwen4 DSpine2 fixture detects as DSpine2");
  const ds2::DSpine2Config &c = info.cfg;
  check(c.hidden_size == 2048 && c.num_layers == 5 && c.intermediate_size == 6144 && c.vocab_size == 248320,
        "supplied sizes: hidden 2048, 5 layers, intermediate 6144, vocab 248320");
  check(c.block_size == 8 && c.block_proposals() == 7, "block_size 8 with 7 proposals");
  check(c.num_target_layers == 40, "num_target_layers 40 from the raw dflash_config.num_target_layers");
  check(c.aux_target_layers == std::vector<int>{19, 23, 27, 31, 35}, "target layer taps [19,23,27,31,35]");
  check(c.qsa_target_layers == std::vector<int>{23, 27, 31, 35, 39}, "QSA taps [23,27,31,35,39]");
  check(c.gdn_layer_map == std::vector<int>{-1, -1, 34, 34, 38}, "GDN map [null,null,34,34,38]");
  check(c.gdn_modes == std::vector<ds2::GdnReaderMode>{ds2::GdnReaderMode::none, ds2::GdnReaderMode::none,
            ds2::GdnReaderMode::readonly, ds2::GdnReaderMode::inblock_wy, ds2::GdnReaderMode::inblock_wy},
        "GDN modes [none,none,readonly,inblock_wy,inblock_wy]");
  check(c.sdcb_k_core == 8192 && c.sdcb_top_m == 16 && c.sdcb_spine_dim == 512 && c.sdcb_read_rank == 384 &&
            c.sdcb_spine_heads == 8,
        "QSP core 8192, top-m 16, spine dim 512, translator rank 384, 8 heads");
  check(c.qsp_hop_layers == std::vector<int>{3, 4} && c.sdcb_n_hops == 2, "QSP hops [3,4]");
  check(c.tail_mode == "causal_dual" && c.enable_sdcb && c.enable_causal_tail && c.zero_draft_kv,
        "tail_mode causal_dual, SDCB + causal tail + zero-KV on");
  check(c.tail.tail_intermediate_size == 4096 && c.tail.k_cand == 1024 && c.tail.tail_num_heads == 16 &&
            !c.tail.use_self_attn && !c.tail.use_lm_head_emb,
        "tail intermediate 4096, pass-1 candidates 1024, no self-attn / lm-head emb");
  check(c.head_dim == 256 && c.qsa_rotary_dim == 64 && c.qsa_k_sel == 2048 && c.qsa_local_window == 512 &&
            c.mask_token_id == 248077 && c.num_q_heads == 16 && c.num_kv_heads == 2,
        "QSA head dim 256, rotary 64, k_sel 2048, w_loc 512, mask 248077");
  check(c.use_fp8_weights, "use_fp8_weights=true parses (informational; the draft tensors are BF16/F32/I64)");
  std::printf("[PASS] test_qwen4_dspine2_supplied_contract (supplied Qwen4-35B-A3B-DSpine2-b8 config.json)\n");
}

// Named rejections: every unsupported combination throws a message naming the offending field (so a server can show
// it) and never falls back silently; a dir declaring only DSpineDraftModel stays off the DSpine2 path.
void test_dspine2_contract_rejections() {
  auto rejects = [&](const std::string &json_text, const std::string &needle, const char *what) {
    xenithium::json::Value root;
    check(xenithium::json::parse(json_text, root), "rejection fixture JSON parses");
    std::string msg;
    bool threw = false;
    try {
      ds2::parse_dspine2_config(root);
    } catch (const std::exception &e) {
      threw = true;
      msg = e.what();
    }
    check_msg(threw, std::string(what) + ": must be rejected");
    check_msg(msg.find(needle) != std::string::npos, std::string(what) + ": the error must name '" + needle + "' (got: " + msg + ")");
  };
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "dspine2_config": {"version": 2, "tail_mode": "causal_single"}
  })",
          "tail_mode", "unsupported tail_mode");
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 3072,
    "num_hidden_layers": 5,
    "dspine2_config": {"version": 2}
  })",
          "hidden_size", "Qwen4 hidden size other than 2048");
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "dflash_config": {"num_target_layers": 40},
    "dspine2_config": {"version": 2, "tail_mode": "causal_dual", "qsa_target_layers": [40]}
  })",
          "num_target_layers", "a QSA tap past the target's num_target_layers");
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "dspine2_config": {"version": 2, "tail_mode": "causal_dual", "qsa_target_layers": [23, 27], "gdn_layer_map": [23, -1, -1, -1, -1]}
  })",
          "qsa_target_layers", "a GDN target layer that is also a QSA tap");
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "dspine2_config": {"version": 3}
  })",
          "version", "a dspine2_config.version other than 2");
  // QA failure case: a DSpine2 config with missing dspine2_config.version is rejected (the arch name alone does
  // not carry a version-less config onto the DSpine2 path).
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "num_hidden_layers": 5
  })",
          "version", "a DSpine2 config with missing dspine2_config.version");
  // Malformed input: a string version is a named error, not a crash and not a silent accept.
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "dspine2_config": {"version": "2"}
  })",
          "version", "a malformed (string) dspine2_config.version");
  // Stale/misleading-success guard: a config.json declaring neither an architecture nor a version never inherits
  // the parser's default name into DSpine2 detection (a random model dir is not a drafter).
  rejects(R"({
    "hidden_size": 2048,
    "num_hidden_layers": 5
  })",
          "not a DSpine2", "a config with neither architectures nor dspine2_config.version");
  // The plan's "or" branch: an explicit version == 2 without an architectures array is still DSpine2.
  {
    xenithium::json::Value root;
    check(xenithium::json::parse(R"({
      "hidden_size": 2048,
      "dspine2_config": {"version": 2, "tail_mode": "causal_dual"}
    })", root),
          "version-only fixture JSON parses");
    const auto c = ds2::parse_dspine2_config(root);
    check(c.version == 2 && c.architecture == "Qwen4DSpine2DraftModel", "an explicit version == 2 alone is accepted as DSpine2");
  }
  rejects(R"({
    "architectures": ["Qwen4DSpine2DraftModel"],
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "dspine2_config": {"version": 2, "tail_mode": "causal_dual", "gdn_modes": ["inblock_wy", "none", "none", "none", "none"], "gdn_layer_map": [null, null, null, null, null]}
  })",
          "gdn_layer_map", "an active GDN mode with a null map entry");
  // A dir declaring only DSpineDraftModel (plus a version-less dspine2_config) is rejected from the DSpine2 path.
  {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "bline_test_dspine2_reject_v1";
    fs::remove_all(dir);  // stale state from an interrupted run never seeds this test
    fs::create_directories(dir);
    { std::ofstream f(dir / "config.json"); f << R"({"architectures": ["DSpineDraftModel"], "dspine2_config": {}})"; }
    check(!ds2::detect_dspine2_dir(dir.string()).is_dspine2, "a DSpineDraftModel-only dir is rejected from the DSpine2 path");
    fs::remove_all(dir);
  }
  // The production flag alone never rejects: use_fp8_weights=true parses and stays readable.
  {
    xenithium::json::Value root;
    check(xenithium::json::parse(R"({
      "architectures": ["Qwen4DSpine2DraftModel"],
      "hidden_size": 2048,
      "num_hidden_layers": 5,
      "dspine2_config": {"version": 2, "use_fp8_weights": true}
    })", root),
          "fp8-flag fixture JSON parses");
    const auto c = ds2::parse_dspine2_config(root);
    check(c.use_fp8_weights, "use_fp8_weights=true parses without rejection (BF16/F32/I64 draft tensors)");
  }
  // Demanded-but-absent tensor names raise the named error (the loader's FP8 contract primitive; the weight
  // loader calls dspine2_check_demanded_tensors for its plan). The flag itself is never the error.
  {
    ds2::DSpine2Config c;
    c.use_fp8_weights = true;
    bool threw = false;
    std::string msg;
    try {
      ds2::dspine2_check_demanded_tensors(c, {"layers.0.qsa_reader.q_proj.fp8_weight"}, {"layers.0.gdn_reader.conv_q"});
    } catch (const std::exception &e) {
      threw = true;
      msg = e.what();
    }
    check_msg(threw, "a demanded-but-absent FP8 tensor name must be rejected");
    check_msg(msg.find("layers.0.qsa_reader.q_proj.fp8_weight") != std::string::npos && msg.find("BF16") != std::string::npos,
              "the missing-tensor error names the tensor and the BF16/F32/I64 draft contract (got: " + msg + ")");
    // A demanded name that IS present passes, and demanding nothing FP8-related with the flag on is never an error.
    ds2::dspine2_check_demanded_tensors(c, {"layers.0.gdn_reader.conv_q"}, {"layers.0.gdn_reader.conv_q"});
  }
  std::printf("[PASS] test_dspine2_contract_rejections (tail_mode, hidden, taps, overlap, version, gdn map, v1-only dir, fp8 flag + demanded tensors)\n");
}

// The supplied Muse DSpine v1 checkpoint contract (zouyee/Muse-Glimmer-1.5-30B-DSpine, rev
// 47c4823fb234b4c12276cff39680d37cee49861d): DSpineDraftModel stays v1 — never routed through DSpine2 — and the
// config carries every field DFlashConfig::load's DSpine branch demands. The full DFlashConfig::load run lives in
// tests/test_dspine.cpp (it needs xenithium_arch); this pins the contract values and the detection
// boundary on the host.
void test_muse_dspine_v1_contract() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "bline_test_muse_dspine_v1";
  fs::remove_all(dir);  // stale state from an interrupted run never seeds this test
  fs::create_directories(dir);
  {
    std::ofstream f(dir / "config.json");
    f << R"({
  "architectures": ["DSpineDraftModel"],
  "model_type": "qwen3",
  "dtype": "bfloat16",
  "torch_dtype": "bfloat16",
  "hidden_size": 6656,
  "intermediate_size": 19968,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "vocab_size": 202048,
  "num_target_layers": 52,
  "block_size": 8,
  "hidden_act": "silu",
  "attention_bias": false,
  "attention_dropout": 0.0,
  "tie_word_embeddings": false,
  "is_causal": true,
  "rms_norm_eps": 1e-05,
  "rope_theta": 500000.0,
  "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
  "max_position_embeddings": 1048576,
  "use_sliding_window": true,
  "sliding_window": 2048,
  "max_window_layers": 5,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
  "dflash_config": {
    "block_size": 8,
    "mask_token_id": 201818,
    "target_layer_ids": [1, 13, 25, 37, 49],
    "draft_block_causal": true,
    "selected_prefix_terminal": false,
    "selected_prefix_decode_mode": "serial",
    "selected_prefix_feature_writes": true,
    "selected_prefix_feature_write_mode": "independent",
    "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
    "selected_prefix_last_write_refine": {"kind": "exact_sender", "version": 1, "head_topk": 16, "weight": 1.0},
    "selected_prefix_code_bridge": {"code_size": 1024, "rank": 512, "eps": 1e-06}
  },
  "code_bridge_second_pass": {"mode": "serial_table", "first_exact": 4, "head_topk": 16},
  "target_model_id": "meta-models/Muse-Glimmer-1.5-30B"
})";
  }
  using xenithium::model::ModelConfig;
  const auto mc = ModelConfig::load(dir.string());
  const auto archs = mc.architectures();
  check(archs.size() == 1u && archs[0] == "DSpineDraftModel", "the Muse drafter declares DSpineDraftModel");
  check(arch::is_dspine_arch("DSpineDraftModel") && !arch::is_dspine2_arch("DSpineDraftModel"),
        "DSpineDraftModel is DSpine v1, not DSpine2");
  const xenithium::json::Value &t = mc.root();
  check(ModelConfig::need_int(t, "hidden_size") == 6656 && ModelConfig::need_int(t, "intermediate_size") == 19968 &&
            ModelConfig::need_int(t, "num_hidden_layers") == 5 && ModelConfig::need_int(t, "num_attention_heads") == 32 &&
            ModelConfig::need_int(t, "num_key_value_heads") == 8 && ModelConfig::need_int(t, "head_dim") == 128 &&
            ModelConfig::need_int(t, "vocab_size") == 202048,
        "Muse sizes: hidden 6656, intermediate 19968, 5 layers, 32 q / 8 kv heads, head dim 128, vocab 202048");
  check(ModelConfig::need_int(t, "num_target_layers") == 52, "the Muse target has 52 layers");
  check(ModelConfig::need_int(t, "block_size") == 8 && ModelConfig::need_bool(t, "is_causal"), "Muse block 8, causal");
  const auto &d = ModelConfig::need(t, "dflash_config");
  check(ModelConfig::need_ints(d, "target_layer_ids") == std::vector<int64_t>{1, 13, 25, 37, 49}, "Muse target layers [1,13,25,37,49]");
  check(ModelConfig::need_bool(d, "draft_block_causal"), "Muse draft_block_causal true");
  check(!ModelConfig::need_bool(d, "selected_prefix_terminal"), "Muse selected_prefix_terminal false");
  check(ModelConfig::str_or(d, "selected_prefix_decode_mode", "") == "serial" &&
            ModelConfig::str_or(d, "selected_prefix_feature_write_mode", "") == "independent",
        "Muse serial decode, independent feature writes");
  check(ModelConfig::need_ints(d, "selected_prefix_feature_layers") == std::vector<int64_t>{1, 2, 3, 4, 5},
        "Muse selected_prefix_feature_layers = every layer");
  const auto &cb = ModelConfig::need(d, "selected_prefix_code_bridge");
  check(ModelConfig::need_int(cb, "code_size") == 1024 && ModelConfig::need_int(cb, "rank") == 512,
        "Muse code bridge code_size 1024, rank 512");
  const auto &sp = ModelConfig::need(t, "code_bridge_second_pass");
  check(ModelConfig::str_or(sp, "mode", "") == "serial_table" && ModelConfig::need_int(sp, "first_exact") == 4 &&
            ModelConfig::need_int(sp, "head_topk") == 16,
        "Muse second pass: serial_table, first_exact 4, head_topk 16");
  // Detection boundary: the Muse dir stays v1 — detect_dspine2_dir must not claim it.
  check(!ds2::detect_dspine2_dir(dir.string()).is_dspine2, "the Muse DSpineDraftModel dir is not detected as DSpine2");
  // Happy path: the supplied Muse config parses through DFlashConfig::load as DSpine v1 with exact
  // code-bridge fields (the full loader validation lives in tests/test_dspine.cpp; this pins Kind + contract).
  const auto dc = arch::DFlashConfig::load(dir.string());
  check(dc.kind == arch::DFlashConfig::Kind::dspine, "the Muse dir parses as DSpine v1 (Kind::dspine), never DSpine2");
  check(dc.hidden == 6656 && dc.inter == 19968 && dc.layers == 5 && dc.q_heads == 32 && dc.kv_heads == 8 && dc.head_dim == 128 && dc.vocab == 202048,
        "Muse DFlashConfig: hidden 6656, intermediate 19968, 5 layers, 32 q / 8 kv heads, head dim 128, vocab 202048");
  check(dc.target_layers == std::vector<int>{1, 13, 25, 37, 49} && dc.target_layers_total == 52,
        "Muse DFlashConfig: target layers [1,13,25,37,49], 52 target layers");
  check(dc.block == 8 && dc.trained_block == 8 && dc.causal, "Muse DFlashConfig: block 8, causal");
  check(dc.bridge_eps == 1e-6 && dc.sel_topk == 16,
        "Muse DFlashConfig: code-bridge eps 1e-6, head top-k 16 (code_size 1024 / rank 512 enforced as kernel constants)");
  fs::remove_all(dir);
  std::printf("[PASS] test_muse_dspine_v1_contract (supplied Muse-Glimmer-1.5-30B-DSpine config.json stays DSpine v1)\n");
}

// --------------------------------------------------------------------------------------------------------------------
// The DSpine2 weight loader (src/arch/qwen38/dspine2_loader.cpp) -- the BF16 public-checkpoint contract:
// placement by role, named rejections, and the FP8 policy.
// --------------------------------------------------------------------------------------------------------------------
namespace {

// A small DSpine2 geometry so synthetic packs stay tiny. BLineDBlazeV4DraftModel is exempt from the
// Qwen4DSpine2DraftModel hidden==2048 rule; num_target_layers stays unstated (0 = the tap-range checks stand
// down); the default gdn_modes put readonly at layer 2 (in range at L=3). use_fp8_weights=true is deliberate:
// the flag describes the FP8 target model and must never reject the BF16 draft pack.
const char *kSmallDspine2Config = R"({
  "architectures": ["BLineDBlazeV4DraftModel"],
  "hidden_size": 256,
  "intermediate_size": 128,
  "num_hidden_layers": 3,
  "vocab_size": 1024,
  "block_size": 4,
  "dspine2_config": {
    "version": 2,
    "qsa_num_heads": 4,
    "qsa_num_kv_heads": 1,
    "qsa_head_dim": 64,
    "aux_fusion_rank": 32,
    "qsp_core_k": 64,
    "qsp_hop_layers": [2],
    "qsp_translator_rank": 16,
    "qsp_spine_dim": 32,
    "tail_intermediate_size": 64,
    "use_fp8_weights": true
  }
})";

struct STTensor {
  std::string name;
  mdl::DType dtype = mdl::DType::bf16;
  std::vector<int64_t> shape;
};

const char *st_tag(mdl::DType d) {
  switch (d) {
    case mdl::DType::bf16: return "BF16";
    case mdl::DType::f32: return "F32";
    case mdl::DType::f8_e4m3: return "F8_E4M3";
    case mdl::DType::i64: return "I64";
    case mdl::DType::i32: return "I32";
    default: return "BF16";  // synthetic packs hold only the contract dtypes
  }
}

// A dtype-aware safetensors writer (the repo precedent at test_q38_wins_host writes BF16 only; the DSpine2 pack
// mixes BF16 / F32 / I64 / I32). The loader reads headers only, so zero-filled data suffices.
void write_st_pack(const std::filesystem::path &dir, const std::string &filename, const std::vector<STTensor> &tensors) {
  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i) hdr += ",";
    uint64_t elems = 1;
    for (int64_t d : tensors[i].shape) elems *= static_cast<uint64_t>(d);
    const uint64_t bytes = elems * mdl::dtype_size(tensors[i].dtype);
    hdr += "\"" + tensors[i].name + "\":{\"dtype\":\"";
    hdr += st_tag(tensors[i].dtype);
    hdr += "\",\"shape\":[";
    for (size_t j = 0; j < tensors[i].shape.size(); ++j) {
      if (j) hdr += ",";
      hdr += std::to_string(tensors[i].shape[j]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    off += bytes;
  }
  hdr += "}";
  std::ofstream o(dir / filename, std::ios::binary);
  const uint64_t n = hdr.size();
  for (int i = 0; i < 8; ++i) o.put(static_cast<char>((n >> (8 * i)) & 0xff));
  o << hdr;
  const std::string zeros(static_cast<size_t>(off), '\0');
  o.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
}

struct SmallPack {
  std::filesystem::path dir;
  ds2::DSpine2Config cfg;
  std::vector<STTensor> tensors;  // what was written (after mutation)
};

// Builds a synthetic DSpine2 pack: config.json (+ manifest when converted), one shard holding exactly the
// contract tensors for the geometry. `mutate` drops / reshapes / retypes / adds tensors for the failure cases.
SmallPack make_small_pack(const std::filesystem::path &dir, bool converted,
                          const std::function<void(std::vector<STTensor> &)> &mutate = {}) {
  namespace fsv = std::filesystem;
  fsv::remove_all(dir);
  fsv::create_directories(dir);
  {
    std::ofstream o(dir / "config.json");
    o << kSmallDspine2Config;
  }
  if (converted) {
    std::ofstream m(dir / "dspine2_bline_manifest.json");
    m << R"({"converted_tensor_count":0})";
  }
  const auto info = ds2::detect_dspine2_dir(dir.string());
  check(info.is_dspine2, "the synthetic DSpine2 dir detects");
  ds2::DSpine2Config cfg = info.cfg;
  auto contract = dsl::tensor_contract(cfg, converted ? dsl::PackLayout::bline_converted : dsl::PackLayout::upstream);
  std::vector<STTensor> ts;
  ts.reserve(contract.size());
  for (const auto &t : contract) ts.push_back(STTensor{t.name, t.dtype, t.shape});
  if (mutate) mutate(ts);
  write_st_pack(dir, "model-00001-of-00001.safetensors", ts);
  return SmallPack{dir, std::move(cfg), std::move(ts)};
}

void test_dspine2_loader_happy() {
  namespace fsv = std::filesystem;
  const fsv::path dir = fsv::temp_directory_path() / "bline_test_dspine2_loader_happy";
  const fsv::path dir_up = fsv::temp_directory_path() / "bline_test_dspine2_loader_upstream";

  // converted layout: the manifest marks the pack; every contract tensor loads, grouped by role.
  auto pack = make_small_pack(dir, true);
  const auto ck = mdl::Checkpoint::open(dir.string(), false);
  const auto plan = dsl::load_plan(ck, pack.cfg);
  check(plan.layout == dsl::PackLayout::bline_converted, "happy: the manifest-marked dir plans as bline-converted");
  check(plan.tensors.size() == pack.tensors.size(), "happy: the plan holds every contract tensor");
  check(plan.covered == plan.dense.size() && plan.dense.size() == pack.tensors.size(),
        "happy: the placement covers every tensor exactly once");
  size_t grouped = 0;
  for (const auto &[role, names] : plan.by_role) grouped += names.size();
  check(grouped == pack.tensors.size(), "happy: role grouping covers every tensor exactly once");
  check(plan.by_role.count(dsl::Role::clsm_qsa) && !plan.by_role.at(dsl::Role::clsm_qsa).empty() &&
            plan.by_role.count(dsl::Role::gdn) && !plan.by_role.at(dsl::Role::gdn).empty() &&
            plan.by_role.count(dsl::Role::sdcb_bridge) && !plan.by_role.at(dsl::Role::sdcb_bridge).empty() &&
            plan.by_role.count(dsl::Role::causal_tail) && !plan.by_role.at(dsl::Role::causal_tail).empty() &&
            plan.by_role.count(dsl::Role::fused_readout) && !plan.by_role.at(dsl::Role::fused_readout).empty() &&
            plan.by_role.count(dsl::Role::aux_fusion) && !plan.by_role.at(dsl::Role::aux_fusion).empty() &&
            plan.by_role.count(dsl::Role::final_mix) && !plan.by_role.at(dsl::Role::final_mix).empty(),
        "happy: all seven roles hold tensors (CLSM/QSA, GDN, QSP/SDB, tail, fused readout, aux fusion, final mix)");
  // the FP8 flag in config.json describes the target model: the BF16 draft pack loads despite it.
  check(pack.cfg.use_fp8_weights, "happy: the synthetic config carries use_fp8_weights=true (informational)");
  // placement conventions: q/k/v/gate/up-like split rows, o/down-like split cols, byte-exact tensors stay raw.
  auto find_spec = [&plan](const std::string &name) -> const mdl::DenseSpec * {
    for (const auto &sp : plan.dense)
      if (sp.name == name) return &sp;
    return nullptr;
  };
  auto find_t = [&plan](const std::string &name) -> const dsl::TensorSpec * {
    for (const auto &t : plan.tensors)
      if (t.name == name) return &t;
    return nullptr;
  };
  const auto *q = find_spec("layers.0.qsa_reader.q_proj.weight");
  const auto *o = find_spec("layers.0.qsa_reader.o_proj.weight");
  const auto *down = find_spec("layers.0.mlp.down_proj.weight");
  const auto *qn = find_spec("layers.0.qsa_reader.q_norm.weight");
  const auto *conv = find_spec("layers.2.gdn_reader.conv_q_tapmajor");
  check(q && q->split == mdl::DenseSpec::Split::rows && q->store == mdl::DenseSpec::Store::bf16,
        "happy: q_proj splits rows and stores bf16");
  check(o && o->split == mdl::DenseSpec::Split::cols && o->store == mdl::DenseSpec::Store::bf16,
        "happy: o_proj splits cols and stores bf16");
  check(down && down->split == mdl::DenseSpec::Split::cols, "happy: mlp.down_proj splits cols");
  check(qn && qn->store == mdl::DenseSpec::Store::raw, "happy: norms stay byte-exact (raw)");
  check(conv && conv->store == mdl::DenseSpec::Store::raw, "happy: conv kernels stay byte-exact (raw)");
  // the converter's geometry: the QSA norms are [qsa_head_dim], the GDN norm the literal 128.
  const auto *qn_t = find_t("layers.0.qsa_reader.q_norm.weight");
  check(qn_t && qn_t->shape == std::vector<int64_t>{64}, "happy: q_norm is [qsa_head_dim]=64, not [hidden]");
  const auto *gn_t = find_t("layers.2.gdn_reader.norm.weight");
  check(gn_t && gn_t->shape == std::vector<int64_t>{128}, "happy: the GDN norm keeps the converter's literal 128");
  const auto *cid_c = ck.find("bridge.core_ids");
  check(cid_c && cid_c->dtype == mdl::DType::i32, "happy: converted core ids are I32");

  // upstream layout: per-tensor conv kernels + I64 core ids, no manifest.
  auto up = make_small_pack(dir_up, false);
  const auto ck_up = mdl::Checkpoint::open(dir_up.string(), false);
  const auto plan_up = dsl::load_plan(ck_up, up.cfg);
  check(plan_up.layout == dsl::PackLayout::upstream, "happy: the unmarked dir plans as upstream");
  check(ck_up.find("layers.2.gdn_reader.conv_q_weight") != nullptr,
        "happy: upstream keeps the per-tensor conv_q_weight kernel");
  const auto *cid = ck_up.find("bridge.core_ids");
  check(cid && cid->dtype == mdl::DType::i64, "happy: upstream core ids are I64");
  fsv::remove_all(dir);
  fsv::remove_all(dir_up);
  std::printf("[PASS] test_dspine2_loader_happy (%zu contract tensors, converted + upstream, role-grouped)\n",
              pack.tensors.size());
}

void test_dspine2_loader_failures() {
  namespace fsv = std::filesystem;
  const fsv::path base = fsv::temp_directory_path() / "bline_test_dspine2_loader_fail";

  auto expect_err = [](const std::function<void()> &fn, const std::vector<std::string> &needles,
                       const std::string &what) {
    try {
      fn();
    } catch (const std::exception &e) {
      const std::string msg = e.what();
      for (const auto &nd : needles)
        check_msg(msg.find(nd) != std::string::npos, what + ": expected '" + nd + "' in: " + msg);
      return;
    }
    check_msg(false, what + ": expected a named rejection, but the call succeeded");
  };

  // (1) missing required tensor: named, with the loader prefix and the supported checkpoint.
  {
    auto pack = make_small_pack(base / "missing", true, [](std::vector<STTensor> &ts) {
      ts.erase(std::remove_if(ts.begin(), ts.end(),
                              [](const STTensor &t) { return t.name == "tail_corrector.up_proj.weight"; }),
               ts.end());
    });
    const auto ck = mdl::Checkpoint::open((base / "missing").string(), false);
    expect_err(
        [&] { dsl::load_plan(ck, pack.cfg); },
        {"dspine2 loader", "missing required tensor tail_corrector.up_proj.weight", "tencent/Qwen4-35B-A3B-DSpine2-b8"},
        "a missing tensor fails by name");
  }
  // (2) shape mismatch for the QSP translator: fails before any device allocation, naming tensor + shapes.
  {
    auto pack = make_small_pack(base / "shape_qsp", true, [](std::vector<STTensor> &ts) {
      for (auto &t : ts)
        if (t.name == "bridge.read_up.0.weight") t.shape = {16, 256};  // [r_tr, H] instead of [H, r_tr]
    });
    const auto ck = mdl::Checkpoint::open((base / "shape_qsp").string(), false);
    expect_err([&] { dsl::load_plan(ck, pack.cfg); },
               {"dspine2 loader", "bridge.read_up.0.weight", "[16,256]", "[256,16]"},
               "a QSP translator shape mismatch fails by name before allocation");
  }
  // (3) shape mismatch for the causal tail.
  {
    auto pack = make_small_pack(base / "shape_tail", true, [](std::vector<STTensor> &ts) {
      for (auto &t : ts)
        if (t.name == "tail_corrector.gate_proj.weight") t.shape = {512, 64};  // [2H, tail_i] instead of [tail_i, 2H]
    });
    const auto ck = mdl::Checkpoint::open((base / "shape_tail").string(), false);
    expect_err([&] { dsl::load_plan(ck, pack.cfg); },
               {"dspine2 loader", "tail_corrector.gate_proj.weight", "[512,64]", "[64,512]"},
               "a causal tail shape mismatch fails by name before allocation");
  }
  // (4) an FP8 tensor where the contract expects BF16: the message names the tensor and the target-model flag.
  {
    auto pack = make_small_pack(base / "fp8tensor", true, [](std::vector<STTensor> &ts) {
      for (auto &t : ts)
        if (t.name == "aux_fusion.up.weight") t.dtype = mdl::DType::f8_e4m3;
    });
    const auto ck = mdl::Checkpoint::open((base / "fp8tensor").string(), false);
    expect_err(
        [&] { dsl::load_plan(ck, pack.cfg); },
        {"dspine2 loader", "aux_fusion.up.weight", "is FP8", "use_fp8_weights describes the FP8 target model"},
        "an FP8 tensor fails clearly (no FP8 binding path)");
  }
  // (5) an FP8 weight selection: fails clearly when no FP8 binding path exists.
  {
    auto pack = make_small_pack(base / "fp8sel", true);
    const auto ck = mdl::Checkpoint::open((base / "fp8sel").string(), false);
    dsl::LoadOptions opt;
    opt.fp8 = true;
    expect_err(
        [&] { dsl::load_plan(ck, pack.cfg, opt); },
        {"FP8 weight selection has no binding path", "tencent/Qwen4-35B-A3B-DSpine2-b8",
         "use_fp8_weights=true describes the FP8 target model"},
        "an FP8 selection fails clearly");
  }
  // (6) a demanded FP8 tensor name that is absent: the shared contract primitive names it + the supported checkpoint.
  {
    auto pack = make_small_pack(base / "fp8absent", true);
    const auto ck = mdl::Checkpoint::open((base / "fp8absent").string(), false);
    dsl::LoadOptions opt;
    opt.fp8_demanded = {"draft.fp8_weight"};
    expect_err(
        [&] { dsl::load_plan(ck, pack.cfg, opt); },
        {"demanded tensor 'draft.fp8_weight' is absent", "BF16/F32/I64"},
        "a demanded-but-absent FP8 tensor fails by name");
  }
  // (7) a demanded FP8 tensor present as BF16: still no FP8 binding path.
  {
    auto pack = make_small_pack(base / "fp8notfp8", true);
    const auto ck = mdl::Checkpoint::open((base / "fp8notfp8").string(), false);
    dsl::LoadOptions opt;
    opt.fp8_demanded = {"aux_fusion.up.weight"};
    expect_err([&] { dsl::load_plan(ck, pack.cfg, opt); },
               {"demanded FP8 tensor aux_fusion.up.weight", "not FP8"},
               "a demanded FP8 tensor present as BF16 fails by name");
  }
  // (8) a stale DFlash tensor name: rejected by name (never silently ignored).
  {
    auto pack = make_small_pack(base / "stale", true, [](std::vector<STTensor> &ts) {
      ts.push_back(STTensor{"blocks.0.self_attn.q_proj.weight", mdl::DType::bf16, {512, 256}});
    });
    const auto ck = mdl::Checkpoint::open((base / "stale").string(), false);
    expect_err([&] { dsl::load_plan(ck, pack.cfg); },
               {"dspine2 loader", "unexpected tensor blocks.0.self_attn.q_proj.weight",
                "stale or foreign names are rejected"},
               "a stale DFlash tensor is rejected by name");
  }
  // (9) an embed / lm_head table in the draft directory: rejected, pointing at the target's head tables.
  {
    auto pack = make_small_pack(base / "head", true, [](std::vector<STTensor> &ts) {
      ts.push_back(STTensor{"model.embed_tokens.weight", mdl::DType::bf16, {1024, 256}});
    });
    const auto ck = mdl::Checkpoint::open((base / "head").string(), false);
    expect_err(
        [&] { dsl::load_plan(ck, pack.cfg); },
        {"dspine2 loader", "unexpected tensor model.embed_tokens.weight",
         "shares the target's Qwen4 embedding / lm_head tables"},
        "a draft embed/lm_head table is rejected, pointing at the target's head tables");
  }
  // (10) misleading success guard: tap-major content without the manifest self-describes as upstream (the small
  // config declares no gdn_conv_layout); the loader's presence pass demands the upstream conv_q_weight kernel, which
  // a tap-major pack does not hold, and fails by name -- the pack is never silently loaded wrong.
  {
    auto pack = make_small_pack(base / "layout", true);
    fsv::remove(base / "layout" / "dspine2_bline_manifest.json");
    const auto ck = mdl::Checkpoint::open((base / "layout").string(), false);
    expect_err([&] { dsl::load_plan(ck, pack.cfg); },
               {"missing required tensor layers.2.gdn_reader.conv_q_weight", "upstream"},
               "a tap-major pack without its manifest fails by name, never silently loads");
  }
  // (11) malformed input: a dir with no shard, and a truncated shard header, both fail at open by name.
  {
    fsv::create_directories(base / "nostage");
    {
      std::ofstream o(base / "nostage" / "config.json");
      o << kSmallDspine2Config;
    }
    expect_err([&] { mdl::Checkpoint::open((base / "nostage").string(), false); },
               {"no .safetensors files"}, "a dir with no shard fails by name");
  }
  {
    fsv::create_directories(base / "truncated");
    {
      std::ofstream o(base / "truncated" / "config.json");
      o << kSmallDspine2Config;
    }
    {
      std::ofstream o(base / "truncated" / "model.safetensors", std::ios::binary);
      o << "short";  // shorter than the 8-byte header length
    }
    expect_err([&] { mdl::Checkpoint::open((base / "truncated").string(), false); },
               {"too short"}, "a truncated shard header fails by name");
  }
  // (12) the DFlash plan routing guard: a DSpine2 pack through dflash_dense_plan names the DSpine2 loader
  // instead of the misleading "dflash plan: missing fc.weight".
  {
    auto pack = make_small_pack(base / "dflashguard", true);
    const auto ck = mdl::Checkpoint::open((base / "dflashguard").string(), false);
    expect_err([&] { arch::dflash_dense_plan(ck, 3, 2); },
               {"dflash plan", "DSpine2", "dspine2_loader::load_plan"},
               "dflash_dense_plan routes a DSpine2 pack to the DSpine2 loader by name");
  }
  fsv::remove_all(base);
  std::printf("[PASS] test_dspine2_loader_failures (12 named-rejection scenarios)\n");
}

}  // namespace

// --------------------------------------------------------------------------------------------------------------------
// DSpine2 weight loader: the BF16 public-checkpoint contract and placement plan.
//
// The tensor tables below are an independent mirror of scripts/qwen4/convert_dspine2_pack.py's expected tensor
// contract -- generated from the converter's own expected_upstream_schema (AST-extracted, torch-free) plus its
// conversion derivation -- so a drift between the loader and the converter fails here, not at serve time. The packs
// are sparse safetensors (headers only): the loader reads names, dtypes and shapes, never data.
// --------------------------------------------------------------------------------------------------------------------

namespace ldr = xenithium::arch::qwen38::dspine2_loader;

struct LTensor {
  const char *name;
  const char *dtype;
  const char *shape;  // comma-separated dims
};

// GENERATED contract tables -- do not hand-edit.
// Independent mirror of the converter's expected tensor contract, for tests/test_dspine2_host.cpp.

// Upstream: 181 tensors, extracted from convert_dspine2_pack.py (no torch).
static const LTensor kUpstream[] = {
  {"aux_fusion.down.weight", "BF16", "512,10240"},
  {"aux_fusion.norms.0.weight", "BF16", "2048"},
  {"aux_fusion.norms.1.weight", "BF16", "2048"},
  {"aux_fusion.norms.2.weight", "BF16", "2048"},
  {"aux_fusion.norms.3.weight", "BF16", "2048"},
  {"aux_fusion.norms.4.weight", "BF16", "2048"},
  {"aux_fusion.up.weight", "BF16", "2048,512"},
  {"bridge.core_ids", "I64", "8192"},
  {"bridge.emb_norms.0.weight", "BF16", "2048"},
  {"bridge.emb_norms.1.weight", "BF16", "2048"},
  {"bridge.pfx_k.weight", "BF16", "512,2048"},
  {"bridge.pfx_q.weight", "BF16", "512,2048"},
  {"bridge.pfx_v.weight", "BF16", "512,2048"},
  {"bridge.raw_inv_temp", "F32", "2"},
  {"bridge.read_down.0.weight", "BF16", "384,2048"},
  {"bridge.read_down.1.weight", "BF16", "384,2048"},
  {"bridge.read_gate.0.weight", "BF16", "384,2048"},
  {"bridge.read_gate.1.weight", "BF16", "384,2048"},
  {"bridge.read_norms.0.weight", "BF16", "2048"},
  {"bridge.read_norms.1.weight", "BF16", "2048"},
  {"bridge.read_res_scales", "F32", "2"},
  {"bridge.read_up.0.weight", "BF16", "2048,384"},
  {"bridge.read_up.1.weight", "BF16", "2048,384"},
  {"bridge.state_norms.0.weight", "BF16", "2048"},
  {"bridge.state_norms.1.weight", "BF16", "2048"},
  {"bridge.write_projs.0.weight", "BF16", "2048,512"},
  {"bridge.write_projs.1.weight", "BF16", "2048,512"},
  {"bridge.write_scales", "F32", "2"},
  {"context_norm.weight", "BF16", "2048"},
  {"context_proj.weight", "BF16", "2048,12288"},
  {"layer_fusion_weights", "F32", "5,6"},
  {"layers.0.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.0.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.0.ctx_inject_gate", "BF16", "2048"},
  {"layers.0.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.0.input_layernorm.weight", "BF16", "2048"},
  {"layers.0.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.0.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.0.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.0.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.0.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.0.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.0.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.0.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.0.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.0.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.0.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.0.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.0.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.0.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.0.qsa_reader.sink_logits", "F32", "16"},
  {"layers.0.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.1.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.1.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.1.ctx_inject_gate", "BF16", "2048"},
  {"layers.1.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.1.input_layernorm.weight", "BF16", "2048"},
  {"layers.1.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.1.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.1.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.1.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.1.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.1.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.1.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.1.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.1.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.1.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.1.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.1.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.1.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.1.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.1.qsa_reader.sink_logits", "F32", "16"},
  {"layers.1.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.2.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.2.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.2.clsm_gate.base_scale", "F32", "2048"},
  {"layers.2.ctx_inject_gate", "BF16", "2048"},
  {"layers.2.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.2.gdn_reader.conv_q_weight", "BF16", "2048,4"},
  {"layers.2.gdn_reader.in_proj_z.weight", "BF16", "4096,2048"},
  {"layers.2.gdn_reader.norm.weight", "BF16", "128"},
  {"layers.2.gdn_reader.out_proj.weight", "BF16", "2048,4096"},
  {"layers.2.gdn_reader.q_proj.weight", "BF16", "2048,2048"},
  {"layers.2.input_layernorm.weight", "BF16", "2048"},
  {"layers.2.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.2.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.2.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.2.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.2.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.2.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.2.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.2.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.2.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.2.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.2.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.2.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.2.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.2.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.2.qsa_reader.sink_logits", "F32", "16"},
  {"layers.2.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.3.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.3.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.3.clsm_gate.base_scale", "F32", "2048"},
  {"layers.3.ctx_inject_gate", "BF16", "2048"},
  {"layers.3.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.3.gdn_reader.A_log", "F32", "32"},
  {"layers.3.gdn_reader.conv_kv_weight", "BF16", "6144,4"},
  {"layers.3.gdn_reader.conv_q_weight", "BF16", "2048,4"},
  {"layers.3.gdn_reader.dt_bias", "F32", "32"},
  {"layers.3.gdn_reader.in_proj_a.weight", "BF16", "32,2048"},
  {"layers.3.gdn_reader.in_proj_b.weight", "BF16", "32,2048"},
  {"layers.3.gdn_reader.in_proj_z.weight", "BF16", "4096,2048"},
  {"layers.3.gdn_reader.kv_proj.weight", "BF16", "6144,2048"},
  {"layers.3.gdn_reader.norm.weight", "BF16", "128"},
  {"layers.3.gdn_reader.out_proj.weight", "BF16", "2048,4096"},
  {"layers.3.gdn_reader.q_proj.weight", "BF16", "2048,2048"},
  {"layers.3.input_layernorm.weight", "BF16", "2048"},
  {"layers.3.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.3.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.3.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.3.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.3.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.3.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.3.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.3.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.3.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.3.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.3.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.3.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.3.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.3.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.3.qsa_reader.sink_logits", "F32", "16"},
  {"layers.3.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.4.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.4.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.4.clsm_gate.base_scale", "F32", "2048"},
  {"layers.4.ctx_inject_gate", "BF16", "2048"},
  {"layers.4.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.4.gdn_reader.A_log", "F32", "32"},
  {"layers.4.gdn_reader.conv_kv_weight", "BF16", "6144,4"},
  {"layers.4.gdn_reader.conv_q_weight", "BF16", "2048,4"},
  {"layers.4.gdn_reader.dt_bias", "F32", "32"},
  {"layers.4.gdn_reader.in_proj_a.weight", "BF16", "32,2048"},
  {"layers.4.gdn_reader.in_proj_b.weight", "BF16", "32,2048"},
  {"layers.4.gdn_reader.in_proj_z.weight", "BF16", "4096,2048"},
  {"layers.4.gdn_reader.kv_proj.weight", "BF16", "6144,2048"},
  {"layers.4.gdn_reader.norm.weight", "BF16", "128"},
  {"layers.4.gdn_reader.out_proj.weight", "BF16", "2048,4096"},
  {"layers.4.gdn_reader.q_proj.weight", "BF16", "2048,2048"},
  {"layers.4.input_layernorm.weight", "BF16", "2048"},
  {"layers.4.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.4.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.4.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.4.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.4.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.4.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.4.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.4.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.4.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.4.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.4.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.4.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.4.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.4.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.4.qsa_reader.sink_logits", "F32", "16"},
  {"layers.4.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"mtp_slot0.eh_proj.weight", "BF16", "2048,4096"},
  {"mtp_slot0.enorm.weight", "BF16", "2048"},
  {"mtp_slot0.gate", "BF16", "2048"},
  {"mtp_slot0.hnorm.weight", "BF16", "2048"},
  {"norm.weight", "BF16", "2048"},
  {"slot_init.down.weight", "BF16", "3072,4096"},
  {"slot_init.enorm.weight", "BF16", "2048"},
  {"slot_init.hnorm.weight", "BF16", "2048"},
  {"slot_init.slot_embed", "BF16", "6,2048"},
  {"slot_init.up", "BF16", "6,512,2048"},
  {"tail_corrector.down_proj.weight", "BF16", "2048,4096"},
  {"tail_corrector.embed_norm.weight", "BF16", "2048"},
  {"tail_corrector.gate_proj.weight", "BF16", "4096,4096"},
  {"tail_corrector.h_norm.weight", "BF16", "2048"},
  {"tail_corrector.up_proj.weight", "BF16", "4096,4096"},
};

// Converted: 179 tensors, extracted from convert_dspine2_pack.py (no torch).
static const LTensor kConverted[] = {
  {"aux_fusion.down.weight", "BF16", "512,10240"},
  {"aux_fusion.norms.0.weight", "BF16", "2048"},
  {"aux_fusion.norms.1.weight", "BF16", "2048"},
  {"aux_fusion.norms.2.weight", "BF16", "2048"},
  {"aux_fusion.norms.3.weight", "BF16", "2048"},
  {"aux_fusion.norms.4.weight", "BF16", "2048"},
  {"aux_fusion.up.weight", "BF16", "2048,512"},
  {"bridge.core_ids", "I32", "8192"},
  {"bridge.emb_norms.0.weight", "BF16", "2048"},
  {"bridge.emb_norms.1.weight", "BF16", "2048"},
  {"bridge.pfx_k.weight", "BF16", "512,2048"},
  {"bridge.pfx_q.weight", "BF16", "512,2048"},
  {"bridge.pfx_v.weight", "BF16", "512,2048"},
  {"bridge.raw_inv_temp", "F32", "2"},
  {"bridge.read_down.0.weight", "BF16", "384,2048"},
  {"bridge.read_down.1.weight", "BF16", "384,2048"},
  {"bridge.read_gate.0.weight", "BF16", "384,2048"},
  {"bridge.read_gate.1.weight", "BF16", "384,2048"},
  {"bridge.read_norms.0.weight", "BF16", "2048"},
  {"bridge.read_norms.1.weight", "BF16", "2048"},
  {"bridge.read_res_scales", "F32", "2"},
  {"bridge.read_up.0.weight", "BF16", "2048,384"},
  {"bridge.read_up.1.weight", "BF16", "2048,384"},
  {"bridge.state_norms.0.weight", "BF16", "2048"},
  {"bridge.state_norms.1.weight", "BF16", "2048"},
  {"bridge.write_projs.0.weight", "BF16", "2048,512"},
  {"bridge.write_projs.1.weight", "BF16", "2048,512"},
  {"bridge.write_scales", "F32", "2"},
  {"context_norm.weight", "BF16", "2048"},
  {"context_proj.weight", "BF16", "2048,12288"},
  {"layer_fusion_weights", "F32", "5,6"},
  {"layers.0.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.0.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.0.ctx_inject_gate", "BF16", "2048"},
  {"layers.0.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.0.input_layernorm.weight", "BF16", "2048"},
  {"layers.0.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.0.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.0.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.0.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.0.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.0.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.0.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.0.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.0.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.0.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.0.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.0.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.0.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.0.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.0.qsa_reader.sink_logits", "F32", "16"},
  {"layers.0.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.1.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.1.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.1.ctx_inject_gate", "BF16", "2048"},
  {"layers.1.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.1.input_layernorm.weight", "BF16", "2048"},
  {"layers.1.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.1.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.1.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.1.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.1.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.1.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.1.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.1.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.1.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.1.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.1.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.1.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.1.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.1.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.1.qsa_reader.sink_logits", "F32", "16"},
  {"layers.1.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.2.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.2.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.2.clsm_gate.base_scale", "F32", "2048"},
  {"layers.2.ctx_inject_gate", "BF16", "2048"},
  {"layers.2.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.2.gdn_reader.conv_q_tapmajor", "BF16", "4,2048"},
  {"layers.2.gdn_reader.in_proj_z.weight", "BF16", "4096,2048"},
  {"layers.2.gdn_reader.norm.weight", "BF16", "128"},
  {"layers.2.gdn_reader.out_proj.weight", "BF16", "2048,4096"},
  {"layers.2.gdn_reader.q_proj.weight", "BF16", "2048,2048"},
  {"layers.2.input_layernorm.weight", "BF16", "2048"},
  {"layers.2.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.2.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.2.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.2.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.2.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.2.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.2.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.2.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.2.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.2.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.2.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.2.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.2.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.2.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.2.qsa_reader.sink_logits", "F32", "16"},
  {"layers.2.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.3.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.3.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.3.clsm_gate.base_scale", "F32", "2048"},
  {"layers.3.ctx_inject_gate", "BF16", "2048"},
  {"layers.3.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.3.gdn_reader.A_log", "F32", "32"},
  {"layers.3.gdn_reader.conv_qkv_tapmajor", "BF16", "4,8192"},
  {"layers.3.gdn_reader.dt_bias", "F32", "32"},
  {"layers.3.gdn_reader.in_proj_a.weight", "BF16", "32,2048"},
  {"layers.3.gdn_reader.in_proj_b.weight", "BF16", "32,2048"},
  {"layers.3.gdn_reader.in_proj_z.weight", "BF16", "4096,2048"},
  {"layers.3.gdn_reader.kv_proj.weight", "BF16", "6144,2048"},
  {"layers.3.gdn_reader.norm.weight", "BF16", "128"},
  {"layers.3.gdn_reader.out_proj.weight", "BF16", "2048,4096"},
  {"layers.3.gdn_reader.q_proj.weight", "BF16", "2048,2048"},
  {"layers.3.input_layernorm.weight", "BF16", "2048"},
  {"layers.3.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.3.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.3.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.3.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.3.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.3.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.3.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.3.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.3.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.3.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.3.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.3.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.3.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.3.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.3.qsa_reader.sink_logits", "F32", "16"},
  {"layers.3.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"layers.4.attn_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.4.attn_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.4.clsm_gate.base_scale", "F32", "2048"},
  {"layers.4.ctx_inject_gate", "BF16", "2048"},
  {"layers.4.ctx_inject_proj.weight", "BF16", "2048,2048"},
  {"layers.4.gdn_reader.A_log", "F32", "32"},
  {"layers.4.gdn_reader.conv_qkv_tapmajor", "BF16", "4,8192"},
  {"layers.4.gdn_reader.dt_bias", "F32", "32"},
  {"layers.4.gdn_reader.in_proj_a.weight", "BF16", "32,2048"},
  {"layers.4.gdn_reader.in_proj_b.weight", "BF16", "32,2048"},
  {"layers.4.gdn_reader.in_proj_z.weight", "BF16", "4096,2048"},
  {"layers.4.gdn_reader.kv_proj.weight", "BF16", "6144,2048"},
  {"layers.4.gdn_reader.norm.weight", "BF16", "128"},
  {"layers.4.gdn_reader.out_proj.weight", "BF16", "2048,4096"},
  {"layers.4.gdn_reader.q_proj.weight", "BF16", "2048,2048"},
  {"layers.4.input_layernorm.weight", "BF16", "2048"},
  {"layers.4.mlp.down_proj.weight", "BF16", "2048,6144"},
  {"layers.4.mlp.gate_proj.weight", "BF16", "6144,2048"},
  {"layers.4.mlp.up_proj.weight", "BF16", "6144,2048"},
  {"layers.4.mlp_conv.base_kernel", "BF16", "2,2,2048"},
  {"layers.4.mlp_conv.kernel_projection.weight", "BF16", "512,2048"},
  {"layers.4.post_attention_layernorm.weight", "BF16", "2048"},
  {"layers.4.qsa_reader.k_norm.weight", "BF16", "256"},
  {"layers.4.qsa_reader.k_proj.weight", "BF16", "512,2048"},
  {"layers.4.qsa_reader.o_adapt_down.weight", "BF16", "256,2048"},
  {"layers.4.qsa_reader.o_adapt_up.weight", "BF16", "2048,256"},
  {"layers.4.qsa_reader.o_proj.weight", "BF16", "2048,4096"},
  {"layers.4.qsa_reader.q_norm.weight", "BF16", "256"},
  {"layers.4.qsa_reader.q_proj.weight", "BF16", "8192,2048"},
  {"layers.4.qsa_reader.q_scale", "BF16", "16,256"},
  {"layers.4.qsa_reader.sink_logits", "F32", "16"},
  {"layers.4.qsa_reader.v_proj.weight", "BF16", "512,2048"},
  {"mtp_slot0.eh_proj.weight", "BF16", "2048,4096"},
  {"mtp_slot0.enorm.weight", "BF16", "2048"},
  {"mtp_slot0.gate", "BF16", "2048"},
  {"mtp_slot0.hnorm.weight", "BF16", "2048"},
  {"norm.weight", "BF16", "2048"},
  {"slot_init.down.weight", "BF16", "3072,4096"},
  {"slot_init.enorm.weight", "BF16", "2048"},
  {"slot_init.hnorm.weight", "BF16", "2048"},
  {"slot_init.slot_embed", "BF16", "6,2048"},
  {"slot_init.up", "BF16", "6,512,2048"},
  {"tail_corrector.down_proj.weight", "BF16", "2048,4096"},
  {"tail_corrector.embed_norm.weight", "BF16", "2048"},
  {"tail_corrector.gate_proj.weight", "BF16", "4096,4096"},
  {"tail_corrector.h_norm.weight", "BF16", "2048"},
  {"tail_corrector.up_proj.weight", "BF16", "4096,4096"},
};


std::vector<int64_t> parse_lshape(const char *s) {
  std::vector<int64_t> out;
  std::string cur;
  for (const char *p = s;; ++p) {
    if (*p == ',' || *p == '\0') {
      if (!cur.empty()) out.push_back(std::stoll(cur));
      cur.clear();
      if (*p == '\0') break;
    } else {
      cur += *p;
    }
  }
  return out;
}

size_t ldtype_bytes(const std::string &d) {
  if (d == "BF16" || d == "F16") return 2;
  if (d == "I64") return 8;
  if (d == "I32" || d == "F32") return 4;
  return 1;  // U8, I8, F8_E4M3, F8_E5M2
}

std::vector<LTensor> lvec(const LTensor *t, size_t n) { return std::vector<LTensor>(t, t + n); }

// A pack dir: the supplied fixture config (+ the converter's pack markers when `converted`), a sparse
// model.safetensors holding exactly `ts`, and optionally the converter's manifest.
void write_loader_pack(const std::filesystem::path &dir, const std::vector<LTensor> &ts, bool converted,
                       bool manifest) {
  namespace fs = std::filesystem;
  fs::create_directories(dir);
  std::string cfg_text = read_whole_file(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2/config.json");
  if (converted) {
    const size_t close = cfg_text.find_last_not_of(" \n\t\r");
    cfg_text = cfg_text.substr(0, close) +
               ",\n  \"bline_dspine2_pack_version\": 1,\n  \"gdn_conv_layout\": \"tap_major\"\n" + cfg_text.substr(close);
  }
  {
    std::ofstream f(dir / "config.json");
    f << cfg_text;
  }
  if (manifest) {
    std::ofstream f(dir / "dspine2_bline_manifest.json");
    f << R"({"pack_format": "bline_qwen4_dspine2_v1", "converted_tensor_count": )" << ts.size() << "})";
  }
  // The outer object stays open here (the test_qwen4_host sparse_shard pattern): tensor entries are appended
  // inside it, and the final "}" closes the outer object. Closing __metadata__ fully first would leave the
  // entries as trailing characters after a complete JSON object.
  std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
  uint64_t off = 0;
  for (const LTensor &t : ts) {
    uint64_t n = ldtype_bytes(t.dtype);
    const std::vector<int64_t> shape = parse_lshape(t.shape);
    std::string sh;
    for (size_t i = 0; i < shape.size(); ++i) {
      n *= static_cast<uint64_t>(shape[i]);
      sh += (i ? "," : "") + std::to_string(shape[i]);
    }
    h += ",\"" + std::string(t.name) + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" +
         std::to_string(off) + "," + std::to_string(off + n) + "]}";
    off += n;
  }
  h += "}";
  while ((h.size() + 8) % 8) h += ' ';
  {
    std::ofstream o(dir / "model.safetensors", std::ios::binary);
    const uint64_t hn = h.size();
    for (int i = 0; i < 8; ++i) o.put(static_cast<char>((hn >> (8 * i)) & 0xff));
    o << h;
  }
  fs::resize_file(dir / "model.safetensors", 8 + h.size() + off);
}

// load_plan must throw with `needle` in the message; returns the message for further checks.
std::string expect_loader_throw(const xenithium::model::Checkpoint &ck, const ds2::DSpine2Config &cfg,
                                const ldr::LoadOptions &opt, const std::string &needle, const char *what) {
  try {
    ldr::load_plan(ck, cfg, opt);
  } catch (const std::exception &e) {
    const std::string m = e.what();
    if (m.find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL: %s\n  got:      %s\n  must contain: %s\n", what, m.c_str(), needle.c_str());
      std::exit(1);
    }
    return m;
  }
  std::fprintf(stderr, "FAIL: %s (load_plan did not throw; must contain: %s)\n", what, needle.c_str());
  std::exit(1);
}

const xenithium::model::DenseSpec &loader_spec(const ldr::LoadPlan &plan, const std::string &name) {
  for (const auto &s : plan.dense)
    if (s.name == name) return s;
  std::fprintf(stderr, "FAIL: no DenseSpec for %s\n", name.c_str());
  std::exit(1);
}

const ldr::TensorSpec &loader_tensor(const std::vector<ldr::TensorSpec> &ts, const std::string &name) {
  for (const auto &t : ts)
    if (t.name == name) return t;
  std::fprintf(stderr, "FAIL: no contract TensorSpec for %s\n", name.c_str());
  std::exit(1);
}

// The upstream layout: the fixture config (no pack markers) + the 181-tensor mirror load in full, with the
// dflash_dense_plan placement convention (rows / cols / replicate, raw for byte-exact tensors) and the role grouping.
void test_dspine2_loader_upstream_plan() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "bline_test_ds2_loader_upstream";
  fs::remove_all(dir);
  const std::vector<LTensor> ts = lvec(kUpstream, sizeof(kUpstream) / sizeof(kUpstream[0]));
  check(ts.size() == 181, "the upstream mirror holds the converter's 181 tensors");
  write_loader_pack(dir, ts, false, false);

  const auto info = ds2::detect_dspine2_dir(dir.string());
  check(info.is_dspine2 && info.architecture == "Qwen4DSpine2DraftModel",
        "loader fixture dir detects as Qwen4DSpine2DraftModel");
  const auto ck = xenithium::model::Checkpoint::open(dir.string(), false);
  check(ck.size() == 181, "the sparse shard exposes 181 tensors");

  const auto plan = ldr::load_plan(ck, info.cfg);
  check(plan.layout == ldr::PackLayout::upstream, "a config without pack markers is the upstream layout");
  check(plan.covered == 181 && plan.tensors.size() == 181 && plan.dense.size() == 181,
        "every contract tensor is placed exactly once (181 specs, nothing skipped)");
  check(plan.by_role.at(ldr::Role::clsm_qsa).size() == 105 && plan.by_role.at(ldr::Role::gdn).size() == 30 &&
            plan.by_role.at(ldr::Role::sdcb_bridge).size() == 21 && plan.by_role.at(ldr::Role::aux_fusion).size() == 9 &&
            plan.by_role.at(ldr::Role::fused_readout).size() == 9 && plan.by_role.at(ldr::Role::causal_tail).size() == 5 &&
            plan.by_role.at(ldr::Role::final_mix).size() == 2,
        "role grouping: clsm_qsa 105, gdn 30, sdcb_bridge 21, aux_fusion 9, fused_readout 9, causal_tail 5, final_mix 2");

  // The name set equals the mirror's both ways; no draft embedding / lm_head is in the contract (the draft shares the
  // target's Qwen4 head tables).
  std::unordered_set<std::string> names;
  for (const auto &t : plan.tensors) names.insert(t.name);
  for (const auto &t : ts)
    check_msg(names.count(t.name) != 0, std::string("mirror tensor ") + t.name + " is in the loader contract");
  for (const auto &t : plan.tensors)
    check_msg(std::string(t.name).find("embed_tokens") == std::string::npos &&
                  std::string(t.name).find("lm_head") == std::string::npos,
              std::string("no draft embedding / lm_head in the contract: ") + t.name);

  // Placement spot checks: rows for q / k / v / gate / up-like, cols for o / down-like, replicate for the small
  // adapters, raw for the byte-exact tensors.
  using Sp = xenithium::model::DenseSpec;
  check(loader_spec(plan, "layers.0.qsa_reader.q_proj.weight").split == Sp::Split::rows, "qsa q_proj splits rows");
  check(loader_spec(plan, "layers.0.qsa_reader.k_proj.weight").split == Sp::Split::rows, "qsa k_proj splits rows");
  check(loader_spec(plan, "layers.0.qsa_reader.v_proj.weight").split == Sp::Split::rows, "qsa v_proj splits rows");
  check(loader_spec(plan, "layers.0.qsa_reader.o_proj.weight").split == Sp::Split::cols, "qsa o_proj splits cols");
  check(loader_spec(plan, "layers.0.mlp.gate_proj.weight").split == Sp::Split::rows, "mlp gate splits rows");
  check(loader_spec(plan, "layers.0.mlp.down_proj.weight").split == Sp::Split::cols, "mlp down splits cols");
  check(loader_spec(plan, "layers.0.ctx_inject_proj.weight").split == Sp::Split::replicate, "ctx_inject stays replicated");
  check(loader_spec(plan, "bridge.pfx_k.weight").split == Sp::Split::rows, "bridge pfx_k splits rows");
  check(loader_spec(plan, "bridge.read_up.0.weight").split == Sp::Split::cols, "bridge read_up splits cols");
  check(loader_spec(plan, "aux_fusion.down.weight").split == Sp::Split::cols, "aux_fusion.down splits cols");
  check(loader_spec(plan, "aux_fusion.up.weight").split == Sp::Split::rows, "aux_fusion.up splits rows");
  check(loader_spec(plan, "norm.weight").store == Sp::Store::raw &&
            loader_spec(plan, "norm.weight").comp == xenithium::model::Component::norm,
        "the final norm is raw with the norm component");
  check(loader_spec(plan, "bridge.core_ids").store == Sp::Store::raw, "core ids stay raw (I64 upstream)");
  check(loader_spec(plan, "slot_init.up").store == Sp::Store::raw, "the 3-D slot_init.up stack stays raw");
  check(loader_spec(plan, "layers.3.mlp.gate_proj.weight").layer == 3, "a per-layer spec carries its layer index");
  check(loader_spec(plan, "norm.weight").layer == -1, "the final norm is not per layer");

  // Contract dtype / shape spot checks (geometry from the supplied config: H 2048, I 6144, tail 4096, ...).
  const auto contract = ldr::tensor_contract(info.cfg, ldr::PackLayout::upstream);
  const auto &qp = loader_tensor(contract, "layers.0.qsa_reader.q_proj.weight");
  check(qp.dtype == xenithium::model::DType::bf16 && qp.shape == std::vector<int64_t>{8192, 2048},
        "qsa q_proj is BF16 [2*q_heads*head_dim, H] = [8192, 2048]");
  const auto &kvp = loader_tensor(contract, "layers.4.gdn_reader.kv_proj.weight");
  check(kvp.dtype == xenithium::model::DType::bf16 && kvp.shape == std::vector<int64_t>{6144, 2048},
        "gdn kv_proj is BF16 [3*H, H] = [6144, 2048]");
  const auto &cid = loader_tensor(contract, "bridge.core_ids");
  check(cid.dtype == xenithium::model::DType::i64 && cid.shape == std::vector<int64_t>{8192},
        "upstream core_ids are I64 [8192]");
  const auto &gn = loader_tensor(contract, "layers.2.gdn_reader.norm.weight");
  check(gn.dtype == xenithium::model::DType::bf16 && gn.shape == std::vector<int64_t>{128},
        "the gdn reader norm is BF16 [128] (the converter's literal key width)");
  const auto &tg = loader_tensor(contract, "tail_corrector.gate_proj.weight");
  check(tg.shape == std::vector<int64_t>{4096, 4096}, "tail gate_proj is [tail_i, 2*H] = [4096, 4096]");
  const auto &cp = loader_tensor(contract, "context_proj.weight");
  check(cp.shape == std::vector<int64_t>{2048, 12288}, "context_proj is [H, (n_aux+1)*H] = [2048, 12288]");
  const auto &lfw = loader_tensor(contract, "layer_fusion_weights");
  check(lfw.dtype == xenithium::model::DType::f32 && lfw.shape == std::vector<int64_t>{5, 6},
        "layer_fusion_weights is F32 [L, L+1] = [5, 6]");
  const auto &sid = loader_tensor(contract, "slot_init.down.weight");
  check(sid.shape == std::vector<int64_t>{3072, 4096}, "slot_init.down is [(n_prop-1)*aux_r, 2*H] = [3072, 4096]");
  const auto &siup = loader_tensor(contract, "slot_init.up");
  check(siup.shape == std::vector<int64_t>{6, 512, 2048}, "slot_init.up is [n_prop-1, aux_r, H] = [6, 512, 2048]");
  const auto &qs = loader_tensor(contract, "layers.0.qsa_reader.q_scale");
  check(qs.shape == std::vector<int64_t>{16, 256}, "qsa q_scale is [q_heads, head_dim] = [16, 256]");
  const auto &sl = loader_tensor(contract, "layers.0.qsa_reader.sink_logits");
  check(sl.dtype == xenithium::model::DType::f32 && sl.shape == std::vector<int64_t>{16},
        "sink_logits is F32 [q_heads] = [16]");
  const auto &rit = loader_tensor(contract, "bridge.raw_inv_temp");
  check(rit.dtype == xenithium::model::DType::f32 && rit.shape == std::vector<int64_t>{2},
        "bridge.raw_inv_temp is F32 [n_hops] = [2]");

  fs::remove_all(dir);
  std::printf("[PASS] test_dspine2_loader_upstream_plan (181-tensor upstream contract: placement + roles)\n");
}

// The converted B-Line pack: the tap-major fused conv kernels, I32 core ids, and stale-name rejection in both
// directions (an upstream conv kernel inside a tap-major pack, a tap-major name inside an upstream dir).
void test_dspine2_loader_converted_pack() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "bline_test_ds2_loader_converted";
  fs::remove_all(dir);
  const std::vector<LTensor> ts = lvec(kConverted, sizeof(kConverted) / sizeof(kConverted[0]));
  check(ts.size() == 179, "the converted mirror holds the converter's 179 tensors");
  write_loader_pack(dir, ts, true, true);

  const auto info = ds2::detect_dspine2_dir(dir.string());
  check(info.is_dspine2, "the converted pack dir detects as DSpine2");
  check(ldr::detect_pack_layout(dir.string()) == ldr::PackLayout::bline_converted,
        "the config markers + manifest mark the bline-converted layout");
  const auto ck = xenithium::model::Checkpoint::open(dir.string(), false);
  const auto plan = ldr::load_plan(ck, info.cfg);
  check(plan.layout == ldr::PackLayout::bline_converted, "load_plan sees the bline-converted layout");
  check(plan.covered == 179 && plan.dense.size() == 179, "every converted tensor is placed exactly once (179)");
  check(plan.by_role.at(ldr::Role::clsm_qsa).size() == 105 && plan.by_role.at(ldr::Role::gdn).size() == 28 &&
            plan.by_role.at(ldr::Role::sdcb_bridge).size() == 21,
        "converted role grouping: clsm_qsa 105, gdn 28 (fused conv kernels), sdcb_bridge 21");

  const auto contract = ldr::tensor_contract(info.cfg, ldr::PackLayout::bline_converted);
  check(contract.size() == 179, "the converted contract holds 179 tensors");
  const auto &cq = loader_tensor(contract, "layers.2.gdn_reader.conv_q_tapmajor");
  check(cq.dtype == xenithium::model::DType::bf16 && cq.shape == std::vector<int64_t>{4, 2048} &&
            cq.store == xenithium::model::DenseSpec::Store::raw,
        "the readonly layer's conv_q_tapmajor is raw BF16 [4, H]");
  const auto &ckv = loader_tensor(contract, "layers.3.gdn_reader.conv_qkv_tapmajor");
  check(ckv.shape == std::vector<int64_t>{4, 8192}, "the inblock layer's conv_qkv_tapmajor is [4, 4*H] = [4, 8192]");
  const auto &cid = loader_tensor(contract, "bridge.core_ids");
  check(cid.dtype == xenithium::model::DType::i32 && cid.shape == std::vector<int64_t>{8192},
        "converted core_ids are I32 [8192]");
  for (const auto &t : contract)
    check_msg(std::string(t.name).find("conv_q_weight") == std::string::npos &&
                  std::string(t.name).find("conv_kv_weight") == std::string::npos,
              std::string("no upstream conv kernel in the converted contract: ") + t.name);

  // Stale state: an upstream conv kernel name inside a tap-major pack is rejected by name ...
  {
    std::vector<LTensor> stale = ts;
    stale.push_back(LTensor{"layers.2.gdn_reader.conv_q_weight", "BF16", "2048,4"});
    const fs::path sdir = fs::temp_directory_path() / "bline_test_ds2_loader_stale";
    fs::remove_all(sdir);
    write_loader_pack(sdir, stale, true, false);
    const auto sinfo = ds2::detect_dspine2_dir(sdir.string());
    const auto sck = xenithium::model::Checkpoint::open(sdir.string(), false);
    expect_loader_throw(sck, sinfo.cfg, {}, "unexpected tensor layers.2.gdn_reader.conv_q_weight",
                        "an upstream conv kernel inside a tap-major pack is rejected by name");
    fs::remove_all(sdir);
  }
  // ... and a tap-major name inside an upstream dir is rejected by name.
  {
    std::vector<LTensor> stale = lvec(kUpstream, sizeof(kUpstream) / sizeof(kUpstream[0]));
    stale.push_back(LTensor{"layers.2.gdn_reader.conv_q_tapmajor", "BF16", "4,2048"});
    const fs::path sdir = fs::temp_directory_path() / "bline_test_ds2_loader_stale2";
    fs::remove_all(sdir);
    write_loader_pack(sdir, stale, false, false);
    const auto sinfo = ds2::detect_dspine2_dir(sdir.string());
    const auto sck = xenithium::model::Checkpoint::open(sdir.string(), false);
    expect_loader_throw(sck, sinfo.cfg, {}, "unexpected tensor layers.2.gdn_reader.conv_q_tapmajor",
                        "a tap-major name inside an upstream dir is rejected by name");
    fs::remove_all(sdir);
  }

  fs::remove_all(dir);
  std::printf("[PASS] test_dspine2_loader_converted_pack (179-tensor tap-major contract + stale-name rejection)\n");
}

// Malformed inputs: a missing required tensor, shape and dtype mismatches, a stale DFlash blocks.* name,
// and the head tables in the draft directory -- each fails by name, never silently skipped.
void test_dspine2_loader_rejections() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "bline_test_ds2_loader_reject";
  fs::remove_all(dir);
  const std::vector<LTensor> base = lvec(kUpstream, sizeof(kUpstream) / sizeof(kUpstream[0]));

  auto write_case = [&](const char *tag, const std::vector<LTensor> &ts) {
    const fs::path d = dir / tag;
    fs::remove_all(d);
    write_loader_pack(d, ts, false, false);
    return d;
  };

  // 1. A required tensor is absent: the failure carries the loader prefix and names the tensor.
  {
    std::vector<LTensor> ts;
    for (const auto &t : base)
      if (std::string(t.name) != "layers.3.gdn_reader.kv_proj.weight") ts.push_back(t);
    const fs::path d = write_case("missing", ts);
    const auto info = ds2::detect_dspine2_dir(d.string());
    const auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    expect_loader_throw(ck, info.cfg, {},
                        "dspine2 loader: missing required tensor layers.3.gdn_reader.kv_proj.weight",
                        "a missing required tensor fails with the loader prefix and its name");
  }
  // 2. Shape mismatch: the QSP translator's read_up and the causal tail's gate_proj.
  {
    std::vector<LTensor> ts;
    for (const auto &t : base) {
      if (std::string(t.name) == "bridge.read_up.0.weight")
        ts.push_back(LTensor{"bridge.read_up.0.weight", "BF16", "2048,383"});
      else
        ts.push_back(t);
    }
    const fs::path d = write_case("shape1", ts);
    const auto info = ds2::detect_dspine2_dir(d.string());
    const auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    expect_loader_throw(ck, info.cfg, {}, "tensor bridge.read_up.0.weight has shape [2048,383]",
                        "a shape mismatch names the tensor and its shape");
    expect_loader_throw(ck, info.cfg, {}, "contract expects [2048,384]",
                        "a shape mismatch states the expected shape");
  }
  {
    std::vector<LTensor> ts;
    for (const auto &t : base) {
      if (std::string(t.name) == "tail_corrector.gate_proj.weight")
        ts.push_back(LTensor{"tail_corrector.gate_proj.weight", "BF16", "4096,4095"});
      else
        ts.push_back(t);
    }
    const fs::path d = write_case("shape2", ts);
    const auto info = ds2::detect_dspine2_dir(d.string());
    const auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    expect_loader_throw(ck, info.cfg, {}, "tensor tail_corrector.gate_proj.weight has shape [4096,4095]",
                        "the causal tail's shape mismatch is named too");
  }
  // 3. dtype mismatch: the final norm as F32 where the contract expects BF16.
  {
    std::vector<LTensor> ts;
    for (const auto &t : base) {
      if (std::string(t.name) == "norm.weight")
        ts.push_back(LTensor{"norm.weight", "F32", "2048"});
      else
        ts.push_back(t);
    }
    const fs::path d = write_case("dtype", ts);
    const auto info = ds2::detect_dspine2_dir(d.string());
    const auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    expect_loader_throw(ck, info.cfg, {}, "tensor norm.weight has dtype F32",
                        "a dtype mismatch names the tensor and its dtype");
    expect_loader_throw(ck, info.cfg, {}, "contract expects BF16", "a dtype mismatch states the expected dtype");
  }
  // 4. A stale DFlash blocks.* name is rejected (DSpine2-specific tensors never reuse DFlash placement).
  {
    std::vector<LTensor> ts = base;
    ts.push_back(LTensor{"blocks.0.mlp.gate_proj.weight", "BF16", "6144,2048"});
    const fs::path d = write_case("stale", ts);
    const auto info = ds2::detect_dspine2_dir(d.string());
    const auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    expect_loader_throw(ck, info.cfg, {}, "unexpected tensor blocks.0.mlp.gate_proj.weight",
                        "a stale DFlash blocks.* name is rejected by name");
    expect_loader_throw(ck, info.cfg, {}, "not in the DSpine2 upstream contract",
                        "the stale-name rejection points at the contract");
  }
  // 5. The head tables: lm_head.weight / embed_tokens.weight in the draft dir are rejected with the head-table hint.
  {
    std::vector<LTensor> ts = base;
    ts.push_back(LTensor{"lm_head.weight", "BF16", "248320,2048"});
    const fs::path d = write_case("lmhead", ts);
    const auto info = ds2::detect_dspine2_dir(d.string());
    const auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    expect_loader_throw(ck, info.cfg, {}, "unexpected tensor lm_head.weight",
                        "an lm_head table in the draft dir is rejected by name");
    expect_loader_throw(ck, info.cfg, {}, "shares the target's Qwen4 embedding / lm_head tables",
                        "the head-table rejection explains the target's head tables");
  }
  {
    std::vector<LTensor> ts = base;
    ts.push_back(LTensor{"embed_tokens.weight", "BF16", "248320,2048"});
    const fs::path d = write_case("embed", ts);
    const auto info = ds2::detect_dspine2_dir(d.string());
    const auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    expect_loader_throw(ck, info.cfg, {}, "unexpected tensor embed_tokens.weight",
                        "an embed_tokens table in the draft dir is rejected by name");
  }

  fs::remove_all(dir);
  std::printf("[PASS] test_dspine2_loader_rejections (missing / shape / dtype / stale / head-table)\n");
}

// The FP8 policy: use_fp8_weights=true alone never rejects the BF16 draft tensors; an FP8 selection fails by name
// with the supported checkpoint; a demanded-but-absent FP8 name fails with the shared contract primitive's message;
// a demanded name resolving to BF16 or FP8 fails too (no binding path exists either way).
void test_dspine2_loader_fp8_policy() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "bline_test_ds2_loader_fp8";
  fs::remove_all(dir);
  const std::vector<LTensor> base = lvec(kUpstream, sizeof(kUpstream) / sizeof(kUpstream[0]));
  write_loader_pack(dir, base, false, false);
  const auto info = ds2::detect_dspine2_dir(dir.string());
  check(info.cfg.use_fp8_weights, "the supplied config carries use_fp8_weights=true");
  const auto ck = xenithium::model::Checkpoint::open(dir.string(), false);

  // The flag alone never rejects: the BF16 draft tensors load in full.
  const auto plan = ldr::load_plan(ck, info.cfg);
  check(plan.covered == 181, "use_fp8_weights=true alone does not reject the BF16 draft tensors");

  // An FP8 weight selection fails by name with the supported checkpoint.
  ldr::LoadOptions fp8;
  fp8.fp8 = true;
  expect_loader_throw(ck, info.cfg, fp8, "FP8 weight selection has no binding path",
                      "an FP8 selection fails clearly (no binding path)");
  expect_loader_throw(ck, info.cfg, fp8, "tencent/Qwen4-35B-A3B-DSpine2-b8",
                      "the FP8 selection failure names the supported checkpoint");

  // A demanded-but-absent FP8 tensor name fails with the shared contract primitive's message.
  ldr::LoadOptions dem;
  dem.fp8_demanded = {"layers.0.qsa_reader.q_proj.fp8_weight"};
  const std::string m1 = expect_loader_throw(
      ck, info.cfg, dem, "dspine2: demanded tensor 'layers.0.qsa_reader.q_proj.fp8_weight' is absent from the checkpoint",
      "a demanded-but-absent FP8 name fails with the contract message");
  // The contract note names the supplied checkpoint without the org prefix ("the supplied Qwen4-..."),
  // unlike the loader's own FP8 errors which cite the full tencent/... id.
  check_msg(m1.find("BF16/F32/I64") != std::string::npos &&
                m1.find("supplied Qwen4-35B-A3B-DSpine2-b8") != std::string::npos,
            "the absent-FP8 failure notes the BF16 draft tensors and the supported checkpoint");

  // A demanded name that resolves to a BF16 tensor fails: the selection expects FP8, the checkpoint is not.
  ldr::LoadOptions dem2;
  dem2.fp8_demanded = {"norm.weight"};
  expect_loader_throw(ck, info.cfg, dem2, "demanded FP8 tensor norm.weight is present as BF16, not FP8",
                      "a demanded FP8 name resolving to BF16 fails by name");

  // A demanded name that resolves to an FP8 tensor also fails: no FP8 binding path exists.
  {
    std::vector<LTensor> ts = base;
    ts.push_back(LTensor{"layers.9.qsa_reader.q_proj.fp8_weight", "F8_E4M3", "8192,2048"});
    const fs::path d = dir / "fp8present";
    write_loader_pack(d, ts, false, false);
    const auto i2 = ds2::detect_dspine2_dir(d.string());
    const auto ck2 = xenithium::model::Checkpoint::open(d.string(), false);
    ldr::LoadOptions dem3;
    dem3.fp8_demanded = {"layers.9.qsa_reader.q_proj.fp8_weight"};
    expect_loader_throw(ck2, i2.cfg, dem3,
                        "demanded FP8 tensor layers.9.qsa_reader.q_proj.fp8_weight has no FP8 binding path",
                        "a demanded FP8 tensor present as FP8 fails: no binding path");
  }

  fs::remove_all(dir);
  std::printf("[PASS] test_dspine2_loader_fp8_policy (flag-only accepted; selections / demands fail by name)\n");
}
int verify_converted_pack_dir(const std::string &dir) {
  const auto info = ds2::detect_dspine2_dir(dir);
  check(info.is_dspine2 && info.architecture == "Qwen4DSpine2DraftModel", "pack dir detects Qwen4DSpine2DraftModel");
  const auto ck = xenithium::model::Checkpoint::open(dir, false);
  const auto *cid = ck.find("bridge.core_ids");
  check(cid != nullptr && cid->dtype == xenithium::model::DType::i32 && cid->shape.size() == 1u &&
            cid->shape[0] == info.cfg.sdcb_k_core,
        "bridge.core_ids converted to I32 [k_core]");
  const auto *cq2 = ck.find("layers.2.gdn_reader.conv_q_tapmajor");
  check(cq2 != nullptr && cq2->shape.size() == 2u && cq2->shape[0] == 4 && cq2->shape[1] == info.cfg.hidden_size,
        "layers.2.gdn_reader.conv_q_tapmajor [4, H] present");
  for (int l : {3, 4}) {
    const std::string k = "layers." + std::to_string(l) + ".gdn_reader.conv_qkv_tapmajor";
    const auto *ckv = ck.find(k);
    check(ckv != nullptr && ckv->shape.size() == 2u && ckv->shape[0] == 4 && ckv->shape[1] == 4 * info.cfg.hidden_size,
          "layers.{3,4}.gdn_reader.conv_qkv_tapmajor [4, 4*H] present");
  }
  check(ck.find("tail_corrector.gate_proj.weight") != nullptr &&
            ck.find("tail_corrector.down_proj.weight") != nullptr &&
            ck.find("layers.0.qsa_reader.sink_logits") != nullptr &&
            ck.find("aux_fusion.down.weight") != nullptr,
        "core DSpine2 tensors present in converted pack");
  // The loader's plan must cover exactly the converted pack (the converter's --cpp-verifier path).
  const auto plan = xenithium::arch::qwen38::dspine2_loader::load_plan(ck, info.cfg);
  check(plan.layout == xenithium::arch::qwen38::dspine2_loader::PackLayout::bline_converted,
        "pack dir -> bline-converted layout");
  check(plan.covered == ck.size(), "the loader plan covers every tensor of the converted pack");
  std::unordered_set<std::string> plan_names;
  for (const auto &t : plan.tensors) plan_names.insert(t.name);
  for (const auto &ti : ck.tensors())
    check_msg(plan_names.count(ti.name) != 0, "pack tensor " + ti.name + " is in the loader contract");
  std::printf("verify_converted_pack_dir: PASS (%zu tensors verified in %s)\n", ck.size(), dir.c_str());
  return 0;
}

// ---- device/serving integration parity additions (host side) ----
// A scaled fp32-vs-fp64 / dev-vs-ref comparator in the check_msg idiom: worst scaled error <= tol and <= off_pct %
// of elements outside tol*max(|ref|, row rms).
void check_scaled(const std::vector<float> &got, const std::vector<double> &ref, size_t row_len, double tol,
                  double off_pct, const char *what) {
  size_t off = 0;
  double worst = 0;
  for (size_t r0 = 0; r0 < ref.size(); r0 += row_len) {
    double ss = 0;
    for (size_t i = r0; i < std::min(ref.size(), r0 + row_len); ++i) ss += ref[i] * ref[i];
    const double rms = std::sqrt(ss / static_cast<double>(row_len));
    for (size_t i = r0; i < std::min(ref.size(), r0 + row_len); ++i) {
      const double y = ref[i];
      const double d = std::fabs(static_cast<double>(got[i]) - y);
      const double sc = d / std::max({std::fabs(y), rms, 1e-30});
      off += sc > tol;
      worst = std::max(worst, sc);
    }
  }
  const double offpct = 100.0 * static_cast<double>(off) / std::max<size_t>(1, ref.size());
  check_msg(worst <= tol && offpct <= off_pct,
            std::string(what) + ": worst scaled " + std::to_string(worst) + " (tol " + std::to_string(tol) + "), " +
                std::to_string(offpct) + "% off-bound (cap " + std::to_string(off_pct) + "%)");
}

// Independent double-precision recomputation of one SDCB hop (the sdcb_hop_ref algorithm, in fp64), tied to the
// fp32 reference within a scaled 1e-4 / 0.1% bound. Determinism: the reference runs twice, bit-identical.
void test_sdcb_qsp_parity_fp64_recompute() {
  const int H = 64, R = 16, D = 32, NH = 2, HD = 16, Kc = 8, ncl = 4, csz = 8, topC = 2, M = 4, vocab = 128;
  const float temp = 0.7f, eps = 1e-6f;
  const float inv_temp = 1.f / std::max(temp, 1e-4f);
  ds2::SdcbConfig cfg;
  cfg.hidden = H; cfg.trans_rank = R; cfg.d_sp = D; cfg.sp_heads = NH; cfg.sp_head_dim = HD;
  cfg.num_hops = 2; cfg.k_core = Kc; cfg.num_clusters = ncl; cfg.cluster_size = csz; cfg.top_clusters = topC;
  cfg.temperature = temp; cfg.rms_eps = eps;
  ds2::SdcbHopWeightsHost hw;
  hw.norm_w = rnd_f32(H, 701u, 0.1f);
  hw.trans_gate = rnd_f32(R * H, 702u, 0.3f);
  hw.trans_up = rnd_f32(R * H, 703u, 0.3f);
  hw.trans_down = rnd_f32(H * R, 704u, 0.3f);
  hw.sp_in = rnd_f32(D * H, 705u, 0.3f);
  hw.sp_q = rnd_f32(D * D, 706u, 0.3f);
  hw.sp_k = rnd_f32(D * D, 707u, 0.3f);
  hw.sp_v = rnd_f32(D * D, 708u, 0.3f);
  hw.sp_o = rnd_f32(D * D, 709u, 0.3f);
  hw.alibi_slopes = {0.25f, 0.5f};
  hw.rec_gate = rnd_f32(D * 2 * D, 710u, 0.3f);
  hw.wb_proj = rnd_f32(H * D, 711u, 0.3f);
  hw.wb_norm = rnd_f32(H, 712u, 0.1f);
  hw.steer_proj = rnd_f32(H * D, 713u, 0.3f);
  hw.wb_scale = 0.25f;
  ds2::SdcbSharedVocabHost voc;
  voc.vocab_size = vocab;
  voc.lm_weight = rnd_f32(vocab * H, 714u, 0.3f);
  voc.embed_weight = rnd_f32(vocab * H, 715u, 0.3f);
  voc.core_ids.assign(Kc, 0);
  { std::unordered_set<int32_t> seen; std::mt19937 rng(716u);
    for (int i = 0; i < Kc;) { int32_t id = rng() % vocab; if (seen.insert(id).second) voc.core_ids[i++] = id; } }
  voc.cluster_centers = rnd_f32(ncl * H, 717u, 0.5f);
  voc.cluster_ids.assign(ncl * csz, 0);
  { std::unordered_set<int32_t> used(voc.core_ids.begin(), voc.core_ids.end()); std::mt19937 rng(718u);
    for (auto &cid : voc.cluster_ids) { int32_t id; do { id = rng() % vocab; } while (used.count(id) && (rng() % 4u)); cid = id; } }
  std::vector<float> h_in = rnd_f32(M * H, 719u, 1.f);
  std::vector<float> aux_prev = rnd_f32(D, 720u, 0.6f);

  const int Ktot = Kc + topC * csz;
  // fp64 helpers (the reference algorithm, double precision, written independently of sdcb_bridge).
  using f64 = double;
  auto dot64 = [](const f64 *a, const f64 *b, int n) { f64 s = 0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s; };
  auto mv64 = [&](const std::vector<f64> &W, const std::vector<f64> &x, int rows, int cols) {
    std::vector<f64> y(rows, 0);
    for (int r = 0; r < rows; ++r) y[r] = dot64(W.data() + r * cols, x.data(), cols);
    return y;
  };
  auto rms64 = [&](const std::vector<f64> &x, const std::vector<f64> &w, int n) {
    f64 ss = 0; for (auto v : x) ss += v * v;
    const f64 inv = 1.0 / std::sqrt(ss / n + eps);
    std::vector<f64> y(n); for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i]; return y;
  };
  auto to64 = [](const std::vector<float> &v) { std::vector<f64> r(v.size()); for (size_t i = 0; i < v.size(); ++i) r[i] = v[i]; return r; };
  auto to32 = [](const std::vector<f64> &v) { std::vector<float> r(v.size()); for (size_t i = 0; i < v.size(); ++i) r[i] = static_cast<float>(v[i]); return r; };
  const std::vector<f64> cc64 = to64(voc.cluster_centers);  // [ncl*H]
  const std::vector<f64> lm64 = to64(voc.lm_weight);        // [vocab*H]
  const std::vector<f64> emb64 = to64(voc.embed_weight);    // [vocab*H]
  const std::vector<f64> norm_w64 = to64(hw.norm_w);
  const std::vector<f64> gate64 = to64(hw.trans_gate), up64 = to64(hw.trans_up), down64 = to64(hw.trans_down);
  const std::vector<f64> spin64 = to64(hw.sp_in), spq64 = to64(hw.sp_q), spk64 = to64(hw.sp_k), spv64 = to64(hw.sp_v), spo64 = to64(hw.sp_o);
  const std::vector<f64> recg64 = to64(hw.rec_gate), wbproj64 = to64(hw.wb_proj), wbnorm64 = to64(hw.wb_norm), steerp64 = to64(hw.steer_proj);

  for (int slot_valid : {0, 1}) {
    ds2::SdcbSlotState slot;
    slot.init(H, D);
    slot.valid = slot_valid != 0;
    if (slot.valid) slot.commit(h_in.data(), aux_prev.data());
    const auto ref = ds2::sdcb_hop_ref(cfg, hw, voc, slot, h_in.data(), M);
    // Determinism: a second reference run is bit-identical.
    const auto ref2 = ds2::sdcb_hop_ref(cfg, hw, voc, slot, h_in.data(), M);
    check(ref2.h_out == ref.h_out && ref2.aux_out == ref.aux_out && ref2.last_probs == ref.last_probs,
          "sdcb_hop_ref is deterministic (bit-identical across runs)");

    // fp64 recomputation of the same hop -- two passes like the reference: per-row translator + routing + novelty
    // + softmax + expected embedding + spine projections first (pass 1), then the causal ALiBi spine attention over
    // rows 0..m + recurrent gate + RMS writeback + steer (pass 2). The attention needs sp_k_all / sp_v_all for EVERY
    // row j <= m, so the projections must be materialised across rows before the attention reads them.
    std::vector<f64> h_out64(M * H, 0), aux64(M * D, 0), steer64(M * H, 0), e_in64(M * H, 0), probs64(M * Ktot, 0);
    std::vector<f64> sp_x64(M * D, 0), sq_all(M * D, 0), sk_all(M * D, 0), sv_all(M * D, 0);
    const f64 scale = 1.0 / std::sqrt(static_cast<f64>(HD));
    std::unordered_set<int32_t> core_set(voc.core_ids.begin(), voc.core_ids.end());
    // Pass 1 (reference step 1-3): translator -> routing -> novelty -> joint softmax -> expected embedding -> spine projections.
    for (int m = 0; m < M; ++m) {
      std::vector<f64> hm64(H); for (int d = 0; d < H; ++d) hm64[d] = h_in[m * H + d];
      std::vector<f64> hn64 = rms64(hm64, norm_w64, H);
      std::vector<f64> g64 = mv64(gate64, hn64, R, H), u64 = mv64(up64, hn64, R, H);
      std::vector<f64> mid64(R);
      for (int r = 0; r < R; ++r) { const f64 sg = g64[r] / (1.0 + std::exp(-g64[r])); mid64[r] = sg * u64[r]; }
      std::vector<f64> q_tr64 = mv64(down64, mid64, H, R);
      for (int d = 0; d < H; ++d) q_tr64[d] += hn64[d];
      // routing: top-2 clusters by dot against centers (desc score, ties -> lower id), exactly like the reference
      std::vector<std::pair<f64, int>> cs(ncl);
      for (int c = 0; c < ncl; ++c) cs[c] = {dot64(q_tr64.data(), cc64.data() + c * H, H), c};
      std::partial_sort(cs.begin(), cs.begin() + topC, cs.end(), [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first > b.first; return a.second < b.second; });
      std::unordered_set<int32_t> seen_dyn;
      std::vector<int32_t> cids(Ktot); std::vector<uint8_t> dm(Ktot, 0);
      for (int i = 0; i < Kc; ++i) cids[i] = voc.core_ids[i];
      for (int tc = 0; tc < topC; ++tc)
        for (int j = 0; j < csz; ++j) {
          const int idx = Kc + tc * csz + j, tid = voc.cluster_ids[cs[tc].second * csz + j];
          cids[idx] = tid;
          if (core_set.count(tid) || seen_dyn.count(tid)) dm[idx] = 1; else seen_dyn.insert(tid);
        }
      // joint temperature softmax + expected embedding
      f64 max_l = -1e30;
      std::vector<f64> lg(Ktot, 0);
      for (int i = 0; i < Ktot; ++i) {
        lg[i] = dm[i] ? -1e9 : dot64(q_tr64.data(), lm64.data() + cids[i] * H, H) * inv_temp;
        if (!dm[i] && lg[i] > max_l) max_l = lg[i];
      }
      f64 den = 0;
      for (int i = 0; i < Ktot; ++i) { probs64[m * Ktot + i] = (dm[i] || lg[i] <= -1e8) ? 0.0 : std::exp(lg[i] - max_l); den += probs64[m * Ktot + i]; }
      const f64 invd = 1.0 / std::max(den, 1e-30);
      for (int i = 0; i < Ktot; ++i) probs64[m * Ktot + i] *= invd;
      for (int d = 0; d < H; ++d) { f64 s = 0; for (int i = 0; i < Ktot; ++i) if (probs64[m * Ktot + i] > 0) s += probs64[m * Ktot + i] * emb64[cids[i] * H + d]; e_in64[m * H + d] = s; }
      // spine projections for this row: sp_x = sp_in @ e_in; sp_q/k/v = sp_{q,k,v} @ sp_x (materialised across rows)
      std::vector<f64> ein_m(H); for (int d = 0; d < H; ++d) ein_m[d] = e_in64[m * H + d];
      std::vector<f64> sx = mv64(spin64, ein_m, D, H);
      std::vector<f64> sq = mv64(spq64, sx, D, D), sk = mv64(spk64, sx, D, D), sv = mv64(spv64, sx, D, D);
      for (int d = 0; d < D; ++d) { sp_x64[m * D + d] = sx[d]; sq_all[m * D + d] = sq[d]; sk_all[m * D + d] = sk[d]; sv_all[m * D + d] = sv[d]; }
    }
    // Pass 2 (reference step 4): causal ALiBi spine attention over rows 0..m + recurrent gate + RMS writeback + steer.
    for (int m = 0; m < M; ++m) {
      std::vector<f64> att(D, 0);
      for (int h = 0; h < NH; ++h) {
        const f64 slope = hw.alibi_slopes[h];
        std::vector<f64> sc(std::max(1, m + 1));
        f64 mx = -1e30;
        for (int j = 0; j <= m; ++j) {
          f64 s = dot64(sq_all.data() + m * D + h * HD, sk_all.data() + j * D + h * HD, HD) * scale - slope * (m - j);
          sc[j] = s; if (s > mx) mx = s;
        }
        f64 d2 = 0; for (int j = 0; j <= m; ++j) { sc[j] = std::exp(sc[j] - mx); d2 += sc[j]; }
        const f64 id2 = 1.0 / std::max(d2, 1e-30);
        for (int d = 0; d < HD; ++d) { f64 a = 0; for (int j = 0; j <= m; ++j) a += sc[j] * id2 * sv_all[j * D + h * HD + d]; att[h * HD + d] = a; }
      }
      std::vector<f64> sob = mv64(spo64, att, D, D);
      for (int d = 0; d < D; ++d) sob[d] += sp_x64[m * D + d];
      std::vector<f64> gin(2 * D);
      for (int d = 0; d < D; ++d) { gin[d] = sob[d]; gin[D + d] = slot.valid ? aux_prev[d] : 0.0; }
      std::vector<f64> gv = mv64(recg64, gin, D, 2 * D);
      std::vector<f64> auxm(D);
      for (int d = 0; d < D; ++d) { const f64 g = 1.0 / (1.0 + std::exp(-gv[d])); const f64 pv = slot.valid ? aux_prev[d] : 0.0; auxm[d] = g * sob[d] + (1.0 - g) * pv; aux64[m * D + d] = auxm[d]; }
      std::vector<f64> hm64(H); for (int d = 0; d < H; ++d) hm64[d] = h_in[m * H + d];
      std::vector<f64> wbr = mv64(wbproj64, auxm, H, D);
      std::vector<f64> wbn = rms64(wbr, wbnorm64, H);
      for (int d = 0; d < H; ++d) h_out64[m * H + d] = hm64[d] + hw.wb_scale * wbn[d];
      std::vector<f64> stm = mv64(steerp64, auxm, H, D);
      for (int d = 0; d < H; ++d) steer64[m * H + d] = stm[d];
    }
    check_scaled(to32(h_out64), to64(ref.h_out), H, 1e-4, 0.1, "sdcb fp64 h_out parity");
    check_scaled(to32(aux64), to64(ref.aux_out), D, 1e-4, 0.1, "sdcb fp64 aux_out parity");
    check_scaled(to32(probs64), to64(ref.last_probs), Ktot, 1e-4, 0.1, "sdcb fp64 probs parity");
    check_scaled(to32(e_in64), to64(ref.e_in), H, 1e-4, 0.1, "sdcb fp64 e_in parity");
    check_scaled(to32(steer64), to64(ref.q_steer), H, 1e-4, 0.1, "sdcb fp64 q_steer parity");
  }
  std::printf("[PASS] test_sdcb_qsp_parity_fp64_recompute\n");
}

// Host mirror of the tail_cand_coupled_sample kernel (insertion top-4, ties -> lower id, position-keyed gumbel,
// greedy uses RAW logits), validated against an independent brute-force sort. Adversarial classes: determinism,
// position sensitivity, misleading-success guard (greedy ignores inv_temp), tie -> lower id, k_cand<4 padding.
void tail_cand_host_mirror(const std::vector<float> &logits, const std::vector<int> &cand_ids, int rows, int k_cand,
                           uint64_t key, uint64_t base_pos, float inv_temp, bool greedy,
                           std::vector<int> &out_ids, std::vector<float> &out_scores) {
  out_ids.assign(static_cast<size_t>(rows) * 4, -1);
  out_scores.assign(static_cast<size_t>(rows) * 4, 0.f);
  for (int r = 0; r < rows; ++r) {
    int best_id[4] = {-1, -1, -1, -1};
    float best_sc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    const uint64_t pos = base_pos + static_cast<uint64_t>(r);
    for (int i = 0; i < k_cand; ++i) {
      const int tid = cand_ids[static_cast<size_t>(i)];
      float sc = logits[static_cast<size_t>(r) * k_cand + i];
      if (!greedy) sc = sc * inv_temp + xenithium::util::gumbel(key, pos, tid);
      for (int t = 0; t < 4; ++t) {
        if (sc > best_sc[t] || (sc == best_sc[t] && (best_id[t] < 0 || tid < best_id[t]))) {
          for (int m = 3; m > t; --m) { best_sc[m] = best_sc[m - 1]; best_id[m] = best_id[m - 1]; }
          best_sc[t] = sc; best_id[t] = tid;
          break;
        }
      }
    }
    for (int t = 0; t < 4; ++t) {
      out_ids[static_cast<size_t>(r) * 4 + t] = best_id[t];
      out_scores[static_cast<size_t>(r) * 4 + t] = best_sc[t];
    }
  }
}

void test_causal_tail_host_reference() {
  auto brute = [](const std::vector<float> &logits, const std::vector<int> &cand_ids, int rows, int k_cand,
                  uint64_t key, uint64_t base_pos, float inv_temp, bool greedy,
                  std::vector<int> &ids, std::vector<float> &scores) {
    ids.assign(static_cast<size_t>(rows) * 4, -1);
    scores.assign(static_cast<size_t>(rows) * 4, 0.f);
    for (int r = 0; r < rows; ++r) {
      std::vector<std::pair<float, int>> all;
      const uint64_t pos = base_pos + static_cast<uint64_t>(r);
      for (int i = 0; i < k_cand; ++i) {
        const int tid = cand_ids[static_cast<size_t>(i)];
        float sc = logits[static_cast<size_t>(r) * k_cand + i];
        if (!greedy) sc = sc * inv_temp + xenithium::util::gumbel(key, pos, tid);
        all.push_back({sc, tid});
      }
      std::sort(all.begin(), all.end(), [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      for (int t = 0; t < std::min(4, k_cand); ++t) {
        ids[static_cast<size_t>(r) * 4 + t] = all[static_cast<size_t>(t)].second;
        scores[static_cast<size_t>(r) * 4 + t] = all[static_cast<size_t>(t)].first;
      }
    }
  };
  const int rows = 8, k_cand = 6;
  std::vector<float> logits = rnd_f32(static_cast<size_t>(rows) * k_cand, 950u, 1.f);
  std::vector<int> cand_ids = {10, 3, 40, 7, 22, 5};  // non-ascending: exercises tie -> lower id
  for (bool greedy : {true, false}) {
    std::vector<int> mid, bid; std::vector<float> msc, bsc;
    tail_cand_host_mirror(logits, cand_ids, rows, k_cand, 0xC0FFEEu, 4000u, 0.7f, greedy, mid, msc);
    brute(logits, cand_ids, rows, k_cand, 0xC0FFEEu, 4000u, 0.7f, greedy, bid, bsc);
    check_msg(mid == bid, std::string("tail mirror top-4 ids == brute force (greedy=") + (greedy ? "1" : "0") + ")");
    bool sc_exact = true;
    for (size_t i = 0; i < msc.size(); ++i) sc_exact &= (msc[i] == bsc[i]);
    check(sc_exact, "tail mirror scores bit-identical to brute force");
  }
  // Determinism: two mirror runs bit-identical.
  {
    std::vector<int> a, b; std::vector<float> as, bs;
    tail_cand_host_mirror(logits, cand_ids, rows, k_cand, 0xC0FFEEu, 4000u, 0.7f, false, a, as);
    tail_cand_host_mirror(logits, cand_ids, rows, k_cand, 0xC0FFEEu, 4000u, 0.7f, false, b, bs);
    check(a == b && as == bs, "tail mirror is deterministic (bit-identical across runs)");
  }
  // Position sensitivity: sampled top-4 changes with base_pos (gumbel is position-keyed).
  {
    std::vector<int> p0, p1; std::vector<float> s0, s1;
    tail_cand_host_mirror(logits, cand_ids, rows, k_cand, 0xC0FFEEu, 4000u, 0.7f, false, p0, s0);
    tail_cand_host_mirror(logits, cand_ids, rows, k_cand, 0xC0FFEEu, 4007u, 0.7f, false, p1, s1);
    bool diff = false;
    for (size_t i = 0; i < p0.size(); ++i) diff |= (p0[i] != p1[i]);
    check(diff, "sampled tail is position-sensitive (base_pos+7 changes the top-4)");
  }
  // Tie -> lower id: all logits equal + greedy -> the 4 lowest candidate ids win, regardless of encounter order.
  {
    std::vector<float> flat(static_cast<size_t>(rows) * k_cand, 0.f);
    std::vector<int> ids; std::vector<float> sc;
    tail_cand_host_mirror(flat, cand_ids, rows, k_cand, 0u, 0u, 1.f, true, ids, sc);
    const std::vector<int> expect_sorted = {3, 5, 7, 10};  // the 4 lowest of {10,3,40,7,22,5}, ascending
    bool ok = true;
    for (int r = 0; r < rows; ++r)
      for (int t = 0; t < 4; ++t) ok &= (ids[static_cast<size_t>(r) * 4 + t] == expect_sorted[static_cast<size_t>(t)]);
    check(ok, "tie + greedy -> 4 lowest candidate ids win (ascending), not encounter order");
  }
  // k_cand < 4: pad with -1, mirror == brute force.
  {
    std::vector<int> mid, bid; std::vector<float> msc, bsc;
    const std::vector<int> small = {9, 2, 7};
    std::vector<float> sl = rnd_f32(static_cast<size_t>(rows) * 3, 951u, 1.f);
    tail_cand_host_mirror(sl, small, rows, 3, 0xC0FFEEu, 4000u, 0.7f, false, mid, msc);
    brute(sl, small, rows, 3, 0xC0FFEEu, 4000u, 0.7f, false, bid, bsc);
    check(mid == bid, "k_cand<4: mirror == brute force (padded -1)");
    bool padded = true;
    for (int r = 0; r < rows; ++r) padded &= (mid[static_cast<size_t>(r) * 4 + 3] == -1);
    check(padded, "k_cand<4: 4th slot padded with -1");
  }
  std::printf("[PASS] test_causal_tail_host_reference\n");
}

// GDN boundary-commit parity + snapshot serialization stability. Batch-vs-sequential ring taps,
// commit_len=2 shift, is_cont=false isolation, bit-exact taps through bf16, serialize->deserialize->serialize
// byte identity, and named rejection of corrupt-magic / truncated-header / truncated-payload snapshots.
void test_gdn_boundary_commit_parity() {
  const int hidden = 64;
  std::vector<float> rows = rnd_f32(static_cast<size_t>(6) * hidden, 960u, 1.f);
  auto bf16_round = [](float x) { return ds2::bf16_bits_to_f32(ds2::f32_to_bf16_bits(x)); };
  // Batch commit (last 3 rows at once) == three sequential single-row commits: taps bit-identical, valid==3.
  {
    ds2::DSpine2GdnBndRing batch; batch.init(hidden);
    ds2::DSpine2GdnBndRing seq; seq.init(hidden);
    batch.push_commit(rows.data(), 3, true);            // rows[0,1,2] at once
    seq.push_commit(rows.data(), 1, true);              // rows[0]
    seq.push_commit(rows.data() + hidden, 1, true);     // rows[1]
    seq.push_commit(rows.data() + 2 * hidden, 1, true); // rows[2]
    check(batch.valid == 3 && seq.valid == 3, "batch(3) and sequential(3x1) both reach valid==3");
    bool taps_eq = true;
    for (int t = 0; t < 3; ++t)
      for (int d = 0; d < hidden; ++d)
        taps_eq &= (batch.taps_bf16[static_cast<size_t>(t) * hidden + d] == seq.taps_bf16[static_cast<size_t>(t) * hidden + d]);
    check(taps_eq, "batch(3-row) commit taps bit-identical to sequential(3x1) commits");
    bool exact = true;
    for (int t = 0; t < 3; ++t)
      for (int d = 0; d < hidden; ++d)
        exact &= (batch.tap_value(t, d) == bf16_round(rows[static_cast<size_t>(t) * hidden + d]));
    check(exact, "boundary taps bit-exact through bf16 (tap_value == bf16_round(row))");
  }
  // commit_len=2 shift: after a single push, a 2-row commit lands [old2, new0, new1].
  {
    ds2::DSpine2GdnBndRing ring; ring.init(hidden);
    ring.push_commit(rows.data(), 1, true);          // taps=[_,_,r0], valid=1
    ring.push_commit(rows.data() + hidden, 2, true); // rows[1],rows[2] -> taps=[r0,r1,r2], valid=3
    check(ring.valid == 3, "commit_len=2 after a single push reaches valid==3");
    const int exp_tap[3] = {0, 1, 2};  // tap0=r0(old2), tap1=r1, tap2=r2
    bool exact = true;
    for (int t = 0; t < 3; ++t)
      for (int d = 0; d < hidden; ++d)
        exact &= (ring.tap_value(t, d) == bf16_round(rows[static_cast<size_t>(exp_tap[t]) * hidden + d]));
    check(exact, "commit_len=2 shift lands [old2, new0, new1] bit-exactly");
  }
  // is_cont=false isolation: a stale boundary is wiped before the fresh push.
  {
    ds2::DSpine2GdnBndRing ring; ring.init(hidden);
    ring.push_commit(rows.data(), 3, true);                // taps=[r0,r1,r2], valid=3
    ring.push_commit(rows.data() + 3 * hidden, 1, false);  // reset, then push rows[3]
    check(ring.valid == 1 && !ring.tap_is_valid(0) && !ring.tap_is_valid(1), "is_cont=false wipes the stale boundary");
    check(ring.tap_value(2, 0) == bf16_round(rows[static_cast<size_t>(3) * hidden]), "is_cont=false fresh tap[2] == rows[3]");
  }
  // Snapshot serialize -> deserialize -> serialize is byte-identical (stale-state / round-trip stability).
  {
    ds2::DSpine2Config cfg;  // defaults: hidden 2048, d_sp 512, b_sel 64, num_qsa 5, num_gdn 2
    ds2::DSpine2SlotSnapshot snap; snap.init(cfg);
    snap.sdcb_valid = 1;
    snap.committed_pos = 98765;
    snap.h_prev_bf16[17] = ds2::f32_to_bf16_bits(2.5f);
    snap.aux_prev_bf16[9] = ds2::f32_to_bf16_bits(-1.25f);
    snap.gdn_bnd[1].valid = 2;
    snap.gdn_bnd[1].taps_bf16[2 * 2048 + 5] = ds2::f32_to_bf16_bits(3.0f);
    snap.qsa_sel_lens[3] = 4;
    snap.qsa_sel_blocks[3 * 64 + 2] = 777;
    const auto bytes = snap.serialize();
    ds2::DSpine2SlotSnapshot snap2; snap2.deserialize(bytes.data(), bytes.size());
    const auto bytes2 = snap2.serialize();
    check(bytes == bytes2, "snapshot serialize->deserialize->serialize is byte-identical (round-trip stable)");
    check(snap2.committed_pos == 98765 && snap2.sdcb_valid == 1, "snapshot round-trip preserves committed_pos + sdcb_valid");
  }
  // Rejections: corrupt magic, truncated header, truncated payload -- each a named error, never a silent pass.
  {
    ds2::DSpine2Config cfg;
    ds2::DSpine2SlotSnapshot snap; snap.init(cfg);
    const auto bytes = snap.serialize();
    auto throws_named = [&](const std::vector<uint8_t> &buf, size_t n, const char *needle, const char *what) {
      try {
        ds2::DSpine2SlotSnapshot s; s.deserialize(buf.data(), n);
        check_msg(false, std::string(what) + ": expected a named throw, got none");
      } catch (const std::exception &e) {
        check_msg(std::string(e.what()).find(needle) != std::string::npos,
                  std::string(what) + ": error '" + e.what() + "' lacks '" + needle + "'");
      }
    };
    std::vector<uint8_t> bad_magic = bytes; bad_magic[0] ^= 0xFFu;
    throws_named(bad_magic, bad_magic.size(), "invalid magic/version", "corrupt-magic snapshot rejected by name");
    throws_named(bytes, 4, "truncated header", "truncated-header snapshot rejected by name");
    throws_named(bytes, bytes.size() - 1, "truncated payload", "truncated-payload snapshot rejected by name");
  }
  std::printf("[PASS] test_gdn_boundary_commit_parity\n");
}

// Full-block acceptance (wave5 draft-loop follow-up): the engine's per-slot lifecycle over the product's own
// reference primitives, in the engine's order -- reset -> committed rows -> commit replay -> snapshot ->
// continue -> reset -- for a one-row anchor and an eight-row block (B=8: 1 anchor + 7 proposals, per
// CausalTailConfig::block_proposals). The draft/verify half of the cycle is the wave5 draft-runtime surface
// (engine draft routing, not landed yet); the eight-row draft-side parity is carried by
// test_causal_tail_host_reference (rows=8, mirror == brute force) and test_sdcb_qsp_parity_fp64_recompute.
// This gate pins the commit-half contract the draft-runtime must satisfy -- batch replay == sequential replay,
// snapshot restore == live continuation, reset == pristine -- plus the detections that make a skipped reset or
// a reordered orchestration diverge from the reference and FAIL here instead of passing silently.
void test_full_block_acceptance() {
  const int H = 2048;  // the contract's hidden size (DSpine2Config default)
  ds2::DSpine2Config cfg;  // defaults: hidden 2048, d_sp 512, b_sel 64, QSA {23,27,31,35,39}, GDN {-1,-1,34,34,38}
  auto bf16_round = [](float x) { return ds2::bf16_bits_to_f32(ds2::f32_to_bf16_bits(x)); };

  // The committed hidden rows the engine replays per eager GDN layer ({34,38} -> rings 0/1; ring 2 is allocated
  // but unused by the adapter -- it stays pristine, an isolation witness). Deterministic seeds.
  const int n_committed = 2;
  std::vector<std::vector<float>> anchors(n_committed), blocks(n_committed);
  for (int g = 0; g < n_committed; ++g) {
    anchors[g] = rnd_f32(static_cast<size_t>(H), 4201u + 10u * static_cast<unsigned>(g), 1.f);
    blocks[g] = rnd_f32(static_cast<size_t>(8) * H, 4202u + 10u * static_cast<unsigned>(g), 1.f);
  }

  // The engine's order for one slot cycle: reset (unless the orchestration skipped it), one-row anchor commit,
  // eight-row block commit -- committed_pos advances with each commit, exactly as Qwen38DSpine2::on_target_commit.
  auto run_cycle = [&](ds2::DSpine2SlotSnapshot &st, bool with_reset) {
    if (with_reset) st.reset();
    for (int g = 0; g < n_committed; ++g) st.gdn_bnd[g].push_commit(anchors[g].data(), 1, true);
    st.committed_pos += 1;
    for (int g = 0; g < n_committed; ++g) st.gdn_bnd[g].push_commit(blocks[g].data(), 8, true);
    st.committed_pos += 8;
  };
  auto taps_of = [&](const ds2::DSpine2SlotSnapshot &st) {
    std::vector<uint16_t> t;
    for (int g = 0; g < n_committed; ++g)
      t.insert(t.end(), st.gdn_bnd[g].taps_bf16.begin(), st.gdn_bnd[g].taps_bf16.end());
    return t;
  };

  // -- 1. the reference cycle: one-row anchor, then an eight-row block.
  ds2::DSpine2SlotSnapshot ref;
  ref.init(cfg);
  check(ref.gdn_bnd.size() == 3u, "full block: the contract config sizes 3 boundary rings");
  run_cycle(ref, true);
  check(ref.committed_pos == 9, "full block: anchor(1) + block(8) reaches committed_pos 9");
  // commit_len >= 3 overwrites all 3 taps with the block's final 3 rows -- bit-exact through bf16.
  bool taps_ok = true;
  for (int g = 0; g < n_committed && taps_ok; ++g)
    for (int t = 0; t < 3 && taps_ok; ++t)
      for (int d = 0; d < H && taps_ok; ++d)
        taps_ok &= ref.gdn_bnd[g].valid == 3 &&
                   ref.gdn_bnd[g].tap_value(t, d) ==
                       bf16_round(blocks[g][static_cast<size_t>(5 + t) * H + static_cast<size_t>(d)]);
  check(taps_ok, "full block: eight-row block commit leaves the block's last 3 rows in the taps, bit-exact");
  // The unused ring stays pristine (the adapter commits only the eager layers' rings).
  bool ring2_pristine = ref.gdn_bnd[2].valid == 0;
  for (int d = 0; d < H && ring2_pristine; ++d) ring2_pristine &= ref.gdn_bnd[2].tap_value(0, d) == 0.f;
  check(ring2_pristine, "full block: the unused ring (2) stays pristine through the cycle");
  // The anchor phase is observable mid-cycle: after the anchor alone, valid==1 and taps 0/1 are masked.
  {
    ds2::DSpine2SlotSnapshot anch;
    anch.init(cfg);
    for (int g = 0; g < n_committed; ++g) anch.gdn_bnd[g].push_commit(anchors[g].data(), 1, true);
    bool anchor_ok = anch.committed_pos == 0;  // pos advances only via the engine's commit path
    for (int g = 0; g < n_committed && anchor_ok; ++g)
      for (int d = 0; d < H && anchor_ok; ++d)
        anchor_ok &= anch.gdn_bnd[g].valid == 1 && !anch.gdn_bnd[g].tap_is_valid(0) &&
                     !anch.gdn_bnd[g].tap_is_valid(1) && anch.gdn_bnd[g].tap_is_valid(2) &&
                     anch.gdn_bnd[g].tap_value(2, d) == bf16_round(anchors[g][static_cast<size_t>(d)]);
    check(anchor_ok, "full block: one-row anchor -- valid==1, taps 0/1 masked, tap[2] == anchor bit-exact");
  }

  // -- 2. parity: the engine's batch replay (8 rows at once) == eight sequential single-row commits.
  {
    ds2::DSpine2SlotSnapshot seq;
    seq.init(cfg);
    for (int g = 0; g < n_committed; ++g) seq.gdn_bnd[g].push_commit(anchors[g].data(), 1, true);
    seq.committed_pos += 1;
    for (int i = 0; i < 8; ++i) {
      for (int g = 0; g < n_committed; ++g)
        seq.gdn_bnd[g].push_commit(blocks[g].data() + static_cast<size_t>(i) * H, 1, true);
      seq.committed_pos += 1;
    }
    check(seq.committed_pos == ref.committed_pos && taps_of(seq) == taps_of(ref),
          "full block: batch(8-row) commit == sequential(8x1) commits (bit-identical taps + committed_pos)");
  }

  // -- 3. mid-cycle snapshot: restore + continue == live continuation (byte-identical; no serialization drift).
  {
    const std::vector<uint8_t> snap = ref.serialize();
    const std::vector<float> next0 = rnd_f32(static_cast<size_t>(3) * H, 4203u, 1.f);
    const std::vector<float> next1 = rnd_f32(static_cast<size_t>(3) * H, 4213u, 1.f);
    ds2::DSpine2SlotSnapshot live = ref;
    ds2::DSpine2SlotSnapshot restored;
    restored.deserialize(snap.data(), snap.size());
    for (ds2::DSpine2SlotSnapshot *s : {&live, &restored}) {
      s->gdn_bnd[0].push_commit(next0.data(), 3, true);
      s->gdn_bnd[1].push_commit(next1.data(), 3, true);
      s->committed_pos += 3;
    }
    check(live.serialize() == restored.serialize(),
          "full block: snapshot restore + continue == live continuation (byte-identical snapshot)");
    check(restored.committed_pos == 12, "full block: the restored slot continues at committed_pos 12");
  }

  // -- 4. reset to pristine: the reset slot is byte-identical to a fresh init, and re-running the identical
  //    cycle reproduces identical taps + committed_pos (determinism across reset).
  {
    ds2::DSpine2SlotSnapshot rerun;
    rerun.init(cfg);
    run_cycle(rerun, true);
    check(taps_of(rerun) == taps_of(ref) && rerun.committed_pos == ref.committed_pos,
          "full block: re-running the identical cycle after reset reproduces identical state");
    ds2::DSpine2SlotSnapshot dirty_then_reset = ref;
    dirty_then_reset.reset();
    ds2::DSpine2SlotSnapshot fresh;
    fresh.init(cfg);
    check(dirty_then_reset.serialize() == fresh.serialize(),
          "full block: reset returns the slot to the pristine state (byte-identical to a fresh init)");
  }

  // -- 5. skipped-reset detection: a slot carrying a previous session's history that the orchestration forgot
  //    to reset diverges from the reference cycle -- at the taps (the anchor's 1-row shift carries the stale
  //    tap into tap[1], where the reference cycle has it masked) and at committed_pos. A ring/snapshot that
  //    silently forgave history would make this check fail.
  {
    ds2::DSpine2SlotSnapshot stale;
    stale.init(cfg);
    stale.committed_pos = 100;  // a previous session's position
    const std::vector<float> old0 = rnd_f32(static_cast<size_t>(H), 4299u, 1.f);
    const std::vector<float> old1 = rnd_f32(static_cast<size_t>(H), 4309u, 1.f);
    stale.gdn_bnd[0].push_commit(old0.data(), 1, true);  // stale history: valid=1, taps=[_,_,old0]
    stale.gdn_bnd[1].push_commit(old1.data(), 1, true);
    // The anchor commit's 1-row shift carries the stale tap[2] into tap[1] (the reference cycle masks it).
    stale.gdn_bnd[0].push_commit(anchors[0].data(), 1, true);
    stale.gdn_bnd[1].push_commit(anchors[1].data(), 1, true);
    stale.committed_pos += 1;
    bool carried = stale.gdn_bnd[0].valid == 2 && stale.gdn_bnd[0].tap_value(1, 0) == bf16_round(old0[0]) &&
                   !stale.gdn_bnd[0].tap_is_valid(0);
    check(carried, "full block: a skipped reset carries the stale taps (the drift is observable, not silent)");
    for (int g = 0; g < n_committed; ++g) stale.gdn_bnd[g].push_commit(blocks[g].data(), 8, true);
    stale.committed_pos += 8;
    check(stale.committed_pos == 109 && stale.serialize() != ref.serialize(),
          "full block: a skipped reset diverges from the reference cycle (committed_pos 109 vs 9)");
  }

  // -- 6. reorder detection: committing the block BEFORE the anchor produces a different state than the
  //    reference order (same committed_pos, different taps) -- a reordered orchestration is observable.
  {
    ds2::DSpine2SlotSnapshot reordered;
    reordered.init(cfg);
    for (int g = 0; g < n_committed; ++g) reordered.gdn_bnd[g].push_commit(blocks[g].data(), 8, true);
    reordered.committed_pos += 8;
    for (int g = 0; g < n_committed; ++g) reordered.gdn_bnd[g].push_commit(anchors[g].data(), 1, true);
    reordered.committed_pos += 1;
    check(reordered.committed_pos == ref.committed_pos && taps_of(reordered) != taps_of(ref),
          "full block: block-before-anchor reordering diverges from the reference order (taps differ)");
  }

  // -- 7. stale-restore adoption: restoring an EARLIER snapshot (anchor-time) over a later live state adopts
  //    the earlier committed_pos -- the engine's slot_restored contract: a stale restore is observable.
  {
    ds2::DSpine2SlotSnapshot anchor_snap;
    anchor_snap.init(cfg);
    for (int g = 0; g < n_committed; ++g) anchor_snap.gdn_bnd[g].push_commit(anchors[g].data(), 1, true);
    anchor_snap.committed_pos = 1;
    const std::vector<uint8_t> early = anchor_snap.serialize();
    ds2::DSpine2SlotSnapshot later = ref;  // pos 9, full-block taps
    ds2::DSpine2SlotSnapshot adopted;
    adopted.deserialize(early.data(), early.size());
    check(adopted.committed_pos == 1 && adopted.gdn_bnd[0].valid == 1,
          "full block: a stale restore adopts the earlier snapshot (pos 1, not the live 9)");
    check(adopted.serialize() != later.serialize(), "full block: the stale restore differs from the live state");
  }

  // -- 8. malformed commit inputs: a null rows pointer and commit_len 0 are the documented no-ops -- the state
  //    is untouched and never a crash (the engine guarantees rows >= accept_rows; over-read is a caller bug).
  {
    ds2::DSpine2SlotSnapshot st;
    st.init(cfg);
    run_cycle(st, true);
    const std::vector<uint8_t> before = st.serialize();
    for (int g = 0; g < n_committed; ++g) {
      st.gdn_bnd[g].push_commit(nullptr, 3, true);
      st.gdn_bnd[g].push_commit(blocks[g].data(), 0, true);
    }
    check(st.serialize() == before, "full block: null-rows and zero-length commits are no-ops (state untouched)");
  }

  std::printf("[PASS] test_full_block_acceptance\n");
}

// Optional real DSpine2 pack: env-gated. Absent -> explicit SKIP (never masks the host checks above). Present but
// invalid -> a named FAIL (user error, not a skip). Deep weight contract is the converter's job (--verify-pack).
void test_optional_real_pack() {
  const char *e = std::getenv("XEN_DSPINE2_REAL_PACK");
  if (!e || !*e) {
    std::printf("[SKIP] optional real DSpine2 pack: XEN_DSPINE2_REAL_PACK not set -- explicit skip; the host checks above are never masked by this\n");
    return;
  }
  const std::string dir = e;
  if (!std::filesystem::exists(dir)) {
    check_msg(false, "XEN_DSPINE2_REAL_PACK points at a missing directory: " + dir);
    return;
  }
  const auto info = ds2::detect_dspine2_dir(dir);
  check_msg(info.is_dspine2, "real pack " + dir + " is not detected as DSpine2 (architecture: " + info.architecture + ")");
  const auto &cfg = info.cfg;
  check_msg(cfg.num_layers > 0 && cfg.hidden_size > 0, "real pack config: num_layers/hidden_size positive");
  check_msg(!cfg.qsa_target_layers.empty(), "real pack config: QSA target layers declared");
  check_msg(cfg.gdn_layer_map.size() == static_cast<size_t>(cfg.num_layers), "real pack config: GDN map covers num_layers");
  std::printf("[PASS] optional real DSpine2 pack contract: %s (num_layers %d, hidden %d)\n",
              dir.c_str(), cfg.num_layers, cfg.hidden_size);
}

namespace cr = ds2::chain_ref;

// ---- T2 chain parity (host) ---------------------------------------------------------------------
// The host chain mirror (chain_ref.chain_run) must reproduce the reference chain's proposal tokens
// over deterministic capture inputs. The expected proposals come from an INDEPENDENT double-precision
// recomputation of the reference semantics (the sdcb qsp parity convention): every documented bf16
// rounding point is mirrored (gemm rounds its x input; the GDN boundary lin is bf16-rounded before
// conv4; swiglu and the writeback ratio round), while accumulation stays double. Divergence is
// accumulation order only; with well-separated deterministic inputs no top-k boundary flips, so the
// tokens must match exactly. The QSA / GDN unit refs (clsm_qsa_attend_ref, gdn_conv4_masked_ref,
// clsm_gdn_inblock_wy_ref) are shared with the mirror: they are parity-tested separately
// (test_clsm_qsa_plan_tp4_and_math, test_clsm_gdn_wy7_ring_snapshot_and_eager), so this pass feeds
// them the recomputed fp32 projections instead of rederiving kernel internals.
static cr::ChainOut chain_fp64_recompute(const ds2::DSpine2Config &cfg, const cr::ChainWeights &W,
                                         const cr::ChainInputs &in, int depth) {
  using f64 = double;
  const int H = cfg.hidden_size, L = cfg.num_layers;
  const int n_prop = cfg.block_proposals(), rows = n_prop;
  const int n_aux = static_cast<int>(cfg.aux_target_layers.size());
  const int n_hops = static_cast<int>(cfg.qsp_hop_layers.size());
  const int qh = cfg.num_q_heads, kvh = cfg.num_kv_heads, hd = cfg.head_dim;
  const int d_sp = cfg.sdcb_spine_dim, sp_nh = cfg.sdcb_spine_heads, sp_hd = d_sp / sp_nh;
  const int k_core = cfg.sdcb_k_core, top_m = cfg.sdcb_top_m, read_rank = cfg.sdcb_read_rank;
  const int I = cfg.intermediate_size;
  const int kh_g = cfg.gdn_num_k_heads, vh_g = cfg.gdn_num_v_heads, hd_g = cfg.gdn_head_dim;
  const int kdim = kh_g * hd_g, vdim = vh_g * hd_g;
  const int tail_i = cfg.tail.tail_intermediate_size;
  const float eps = cfg.rms_norm_eps, theta = cfg.rope_theta;
  const int k_cand = std::min(cfg.tail.k_cand, k_core);
  const float scale_g = std::pow(static_cast<double>(hd_g), -0.5);

  auto to64 = [](const std::vector<float> &v) {
    std::vector<f64> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = v[i];
    return r;
  };
  auto to32 = [](const std::vector<f64> &v) {
    std::vector<float> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = static_cast<float>(v[i]);
    return r;
  };
  auto dot64 = [](const f64 *a, const f64 *b, int n) {
    f64 s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
  };
  // gemm mirror: x bf16-rounded, w raw, double accumulation (chain_ref rounds x inside the gemm).
  auto gemm64 = [&](int rows_, int n, int k, const f64 *x, const f64 *w, f64 *y) {
    for (int r = 0; r < rows_; ++r)
      for (int c = 0; c < n; ++c) {
        f64 acc = 0.0;
        const f64 *xr = x + static_cast<size_t>(r) * k;
        for (int i = 0; i < k; ++i) acc += cr::bf16r(static_cast<float>(xr[i])) * w[static_cast<size_t>(c) * k + i];
        y[static_cast<size_t>(r) * n + c] = acc;
      }
  };
  auto rms64 = [&](int n, const f64 *x, const f64 *w, f64 *out, bool round) {
    f64 ss = 0.0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const f64 inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps));
    for (int i = 0; i < n; ++i) {
      const f64 v = x[i] * inv * (w ? w[i] : 1.0);
      out[i] = round ? cr::bf16r(static_cast<float>(v)) : v;
    }
  };
  auto silu64 = [](f64 x) { return x / (1.0 + std::exp(-x)); };
  auto sig64 = [](f64 x) { return 1.0 / (1.0 + std::exp(-x)); };
  auto softmax64 = [](f64 *x, int n) {
    f64 m = -std::numeric_limits<f64>::infinity();
    for (int i = 0; i < n; ++i) m = std::max(m, x[i]);
    f64 s = 0.0;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - m); s += x[i]; }
    for (int i = 0; i < n; ++i) x[i] /= s;
  };
  // top-k: desc score, ties to the LOWER index (same contract as chain_ref's topk_idx).
  auto topk64 = [&](const f64 *sc, int n, int k) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
    order.resize(static_cast<size_t>(std::min(k, n)));
    return order;
  };
  auto gather64 = [&](const f64 *q, const f64 *table, const std::vector<int32_t> &ids, int rows_, int K) {
    std::vector<f64> out(static_cast<size_t>(rows_) * K);
    for (int r = 0; r < rows_; ++r)
      for (int c = 0; c < K; ++c)
        out[static_cast<size_t>(r) * K + c] =
            dot64(q + static_cast<size_t>(r) * H, table + static_cast<size_t>(ids[static_cast<size_t>(c)]) * H, H);
    return out;
  };
  // 2-tap conv mirror (G = hidden/128, steer via the ak buffer; double accumulation).
  auto conv64 = [&](int rows_, int hidden, const f64 *x, const f64 *w_prev, const f64 *w_cur, const f64 *ak,
                    int ak_off) {
    const int G = hidden / 128;
    std::vector<f64> y(static_cast<size_t>(rows_) * hidden);
    for (int r = 0; r < rows_; ++r)
      for (int c = 0; c < hidden; ++c) {
        const int g = c / G;
        const f64 cur = x[static_cast<size_t>(r) * hidden + c];
        const f64 prev = r > 0 ? x[static_cast<size_t>(r - 1) * hidden + c] : 0.0;
        const f64 a0 = ak ? ak[static_cast<size_t>(r) * 512 + ak_off + g] : 0.0;
        const f64 a1 = ak ? ak[static_cast<size_t>(r) * 512 + ak_off + 128 + g] : 0.0;
        y[static_cast<size_t>(r) * hidden + c] = prev * w_prev[c] + cur * w_cur[c] + a0 * cur + a1 * prev;
      }
    return y;
  };
  // per-(row, k-head) l2n: copy + double sum of squares + 1/sqrt(ss + 1e-6), no weight.
  auto l2n64 = [&](const f64 *src, int src_ld, int off, int out_heads) {
    std::vector<f64> dst(static_cast<size_t>(rows) * out_heads * hd_g);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < out_heads; ++j) {
        const f64 *x = src + static_cast<size_t>(r) * src_ld + off + static_cast<size_t>(j) * hd_g;
        f64 *o = dst.data() + (static_cast<size_t>(r) * out_heads + j) * hd_g;
        f64 ss = 0.0;
        for (int d = 0; d < hd_g; ++d) { o[d] = x[d]; ss += x[d] * x[d]; }
        const f64 inv = 1.0 / std::sqrt(ss + 1e-6);
        for (int d = 0; d < hd_g; ++d) o[d] *= inv;
      }
    return dst;
  };

  // ---- entry ---------------------------------------------------------------------------------------
  const bool valid = in.aux_valid;
  const std::vector<f64> emb64 = to64(*in.embed_full);
  // D1/D9: the chain scores the target lm_head (a table distinct from the embedding), not emb_core/emb64.
  const std::vector<f64> lm_full64 = to64(*in.lm_full);
  std::vector<f64> raw_e(H);
  for (int d = 0; d < H; ++d) raw_e[d] = emb64[static_cast<size_t>(in.anchor_tok) * H + d];
  std::vector<f64> h_prev(H, 0.0);
  for (int d = 0; d < H && d < static_cast<int>(in.h_prev.size()); ++d)
    h_prev[d] = cr::bf16r(in.h_prev[static_cast<size_t>(d)]);
  std::vector<f64> aux_cat(static_cast<size_t>(n_aux) * H, 0.0);
  if (valid)
    for (int i = 0; i < n_aux; ++i) {
      std::vector<f64> src(in.aux.begin() + static_cast<size_t>(i) * H,
                           in.aux.begin() + static_cast<size_t>(i + 1) * H);
      std::vector<f64> tmp(H);
      rms64(H, src.data(), to64(W.aux_norms[static_cast<size_t>(i)]).data(), tmp.data(), true);
      for (int d = 0; d < H; ++d) aux_cat[static_cast<size_t>(i) * H + d] = tmp[d];
    }
  std::vector<f64> aux_lat(cfg.aux_fusion_rank), up_out(H);
  gemm64(1, cfg.aux_fusion_rank, n_aux * H, aux_cat.data(), to64(W.aux_down).data(), aux_lat.data());
  for (auto &v : aux_lat) v = cr::bf16r(static_cast<float>(silu64(v)));
  gemm64(1, H, cfg.aux_fusion_rank, aux_lat.data(), to64(W.aux_up).data(), up_out.data());
  std::vector<f64> h_fused(H);
  for (int d = 0; d < H; ++d) h_fused[d] = cr::bf16r(static_cast<float>(h_prev[d] + up_out[d]));
  std::vector<f64> e_nmtp(H), e_nsi(H), h_nmtp(H, 0.0), h_nsi(H, 0.0);
  rms64(H, raw_e.data(), to64(W.mtp_ew).data(), e_nmtp.data(), true);
  rms64(H, raw_e.data(), to64(W.si_ew).data(), e_nsi.data(), true);
  if (valid) {
    rms64(H, h_fused.data(), to64(W.mtp_hw).data(), h_nmtp.data(), true);
    rms64(H, h_fused.data(), to64(W.si_hw).data(), h_nsi.data(), true);
  }
  std::vector<f64> cat2(2 * H);
  for (int d = 0; d < H; ++d) { cat2[d] = e_nmtp[d]; cat2[H + d] = h_nmtp[d]; }
  std::vector<f64> mtp_delta(H);
  gemm64(1, H, 2 * H, cat2.data(), to64(W.mtp_eh).data(), mtp_delta.data());
  std::vector<f64> h0(H);
  for (int d = 0; d < H; ++d) h0[d] = valid ? raw_e[d] + mtp_delta[d] : raw_e[d];
  for (int d = 0; d < H; ++d) { cat2[d] = e_nsi[d]; cat2[H + d] = h_nsi[d]; }
  std::vector<f64> si_lat(static_cast<size_t>(n_prop - 1) * cfg.aux_fusion_rank);
  gemm64(1, (n_prop - 1) * cfg.aux_fusion_rank, 2 * H, cat2.data(), to64(W.si_down).data(), si_lat.data());
  for (auto &v : si_lat) v = cr::bf16r(static_cast<float>(silu64(v)));
  f64 e_sq = 0.0;
  for (int d = 0; d < H; ++d) e_sq += raw_e[d] * raw_e[d];
  const f64 anc_rms = std::sqrt(std::max(e_sq / static_cast<double>(H), 1e-6));
  const std::vector<f64> slot_embed64 = to64(W.slot_embed), slot_up64 = to64(W.slot_up);
  std::vector<f64> hs(static_cast<size_t>(n_prop - 1) * H);
  for (int j = 0; j < n_prop - 1; ++j)
    for (int d = 0; d < H; ++d) {
      f64 acc = 0.0;
      for (int r = 0; r < cfg.aux_fusion_rank; ++r)
        acc += si_lat[static_cast<size_t>(j) * cfg.aux_fusion_rank + r] *
               slot_up64[static_cast<size_t>(j) * cfg.aux_fusion_rank * H + static_cast<size_t>(r) * H + d];
      hs[static_cast<size_t>(j) * H + d] = anc_rms * (slot_embed64[static_cast<size_t>(j) * H + d] + acc);
    }
  const f64 vp = valid ? 1.0 : 0.0;
  std::vector<f64> taps6(static_cast<size_t>(n_aux + 1) * H, 0.0);
  if (valid) {
    for (int i = 0; i < n_aux; ++i)
      for (int d = 0; d < H; ++d) taps6[static_cast<size_t>(i) * H + d] = in.aux[static_cast<size_t>(i) * H + d] * vp;
    for (int d = 0; d < H; ++d) taps6[static_cast<size_t>(n_aux) * H + d] = h_prev[d] * vp;
  }
  std::vector<f64> base_ctx(H), ctx_delta(static_cast<size_t>(L) * H, 0.0);
  gemm64(1, H, (n_aux + 1) * H, taps6.data(), to64(W.ctx_proj).data(), base_ctx.data());
  for (int l = 0; l < L; ++l) {
    // D6: upstream softmaxes the fusion weights over the tap axis (drafter.py probs_5x6).
    std::vector<f64> fusion_probs(static_cast<size_t>(n_aux + 1));
    {
      const std::vector<f64> lf = to64(W.layer_fusion);
      for (int j = 0; j <= n_aux; ++j) fusion_probs[static_cast<size_t>(j)] = lf[static_cast<size_t>(l) * (n_aux + 1) + j];
      softmax64(fusion_probs.data(), n_aux + 1);  // normalizes in place
    }
    std::vector<f64> res_ctx(H);
    for (int d = 0; d < H; ++d) {
      f64 acc = 0.0;
      for (int j = 0; j <= n_aux; ++j) acc += fusion_probs[static_cast<size_t>(j)] * taps6[static_cast<size_t>(j) * H + d];
      res_ctx[d] = cr::bf16r(static_cast<float>(acc));
    }
    std::vector<f64> raw_ctx(H), ctx5(H);
    for (int d = 0; d < H; ++d) raw_ctx[d] = base_ctx[d] + res_ctx[d];
    rms64(H, raw_ctx.data(), to64(W.ctx_norm).data(), ctx5.data(), false);
    gemm64(1, H, H, ctx5.data(), to64(W.ctx_inject[static_cast<size_t>(l)][0]).data(),
           ctx_delta.data() + static_cast<size_t>(l) * H);
  }
  std::vector<f64> h(static_cast<size_t>(rows) * H, 0.0), hn(static_cast<size_t>(rows) * H);
  for (int d = 0; d < H; ++d) h[d] = h0[d];
  for (size_t i = 0; i < hs.size(); ++i) h[H + i] = hs[i];
  if (valid)
    for (int r = 0; r < rows; ++r)
      for (int d = 0; d < H; ++d) h[static_cast<size_t>(r) * H + d] += ctx_delta[d];
  for (int r = 0; r < rows; ++r)
    rms64(H, h.data() + static_cast<size_t>(r) * H, to64(W.in_norm[0]).data(),
          hn.data() + static_cast<size_t>(r) * H, false);

  // ---- the SDCB bridge hop ----------------------------------------------------------------------
  auto hop64 = [&](std::vector<f64> &hh, int hi) {
    std::vector<f64> hq(static_cast<size_t>(rows - 1) * H);
    for (int r = 0; r < rows - 1; ++r)
      rms64(H, hh.data() + static_cast<size_t>(r) * H, to64(W.read_norm[static_cast<size_t>(hi)]).data(),
            hq.data() + static_cast<size_t>(r) * H, false);
    std::vector<f64> gd_gate(static_cast<size_t>(rows - 1) * read_rank), gd_down(gd_gate.size());
    gemm64(rows - 1, read_rank, H, hq.data(), to64(W.read_gate[static_cast<size_t>(hi)]).data(), gd_gate.data());
    gemm64(rows - 1, read_rank, H, hq.data(), to64(W.read_down[static_cast<size_t>(hi)]).data(), gd_down.data());
    std::vector<f64> swg(gd_gate.size());
    for (size_t i = 0; i < swg.size(); ++i) swg[i] = cr::bf16r(static_cast<float>(silu64(gd_gate[i]) * gd_down[i]));
    std::vector<f64> h_q(static_cast<size_t>(rows - 1) * H);
    gemm64(rows - 1, H, read_rank, swg.data(), to64(W.read_up[static_cast<size_t>(hi)]).data(), h_q.data());
    // D5: upstream scales the read_up projection by bridge.read_res_scales[hop] (drafter.py).
    const f64 read_res = static_cast<f64>(W.read_res_scales[static_cast<size_t>(hi)]);
    for (auto &v : h_q) v *= read_res;
    for (int r = 0; r < rows - 1; ++r)
      for (int d = 0; d < H; ++d) h_q[static_cast<size_t>(r) * H + d] += hq[static_cast<size_t>(r) * H + d];
    // D1: the hop shortlist scores the LM head rows for the core ids (drafter.py :798); emb_core stays the e_pred gather.
    const std::vector<f64> emb_core64 = to64(W.emb_core);
    std::vector<f64> logits_h = gather64(h_q.data(), lm_full64.data(), W.core_ids, rows - 1, k_core);
    const f64 beta_hop = 0.5 + 11.5 * sig64(W.raw_inv_temp[static_cast<size_t>(hi)]);
    std::vector<f64> sel(static_cast<size_t>(rows - 1) * top_m);
    std::vector<int32_t> sel_rel(sel.size());
    for (int r = 0; r < rows - 1; ++r) {
      std::vector<f64> row_logits(k_core);
      for (int c = 0; c < k_core; ++c)
        row_logits[c] = cr::bf16r(static_cast<float>(logits_h[static_cast<size_t>(r) * k_core + c]));
      const std::vector<int> top = topk64(row_logits.data(), k_core, top_m);
      for (int m = 0; m < top_m; ++m) {
        sel_rel[static_cast<size_t>(r) * top_m + m] = static_cast<int32_t>(top[static_cast<size_t>(m)]);
        sel[static_cast<size_t>(r) * top_m + m] =
            cr::bf16r(static_cast<float>(row_logits[static_cast<size_t>(top[static_cast<size_t>(m)])])) * beta_hop;
      }
      softmax64(sel.data() + static_cast<size_t>(r) * top_m, top_m);  // normalizes in place
    }
    std::vector<f64> e_in(static_cast<size_t>(rows) * H);
    for (int d = 0; d < H; ++d) e_in[d] = raw_e[d];
    for (int r = 0; r < rows - 1; ++r)
      for (int d = 0; d < H; ++d) {
        f64 acc = 0.0;
        for (int m = 0; m < top_m; ++m)
          acc += sel[static_cast<size_t>(r) * top_m + m] *
                 emb_core64[static_cast<size_t>(sel_rel[static_cast<size_t>(r) * top_m + m]) * H + d];
        e_in[static_cast<size_t>(r + 1) * H + d] = acc;
      }
    std::vector<f64> h_rms(static_cast<size_t>(rows) * H), e_rms(static_cast<size_t>(rows) * H);
    for (int r = 0; r < rows; ++r) {
      rms64(H, hh.data() + static_cast<size_t>(r) * H, to64(W.state_norm[static_cast<size_t>(hi)]).data(),
            h_rms.data() + static_cast<size_t>(r) * H, false);
      rms64(H, e_in.data() + static_cast<size_t>(r) * H, to64(W.emb_norm[static_cast<size_t>(hi)]).data(),
            e_rms.data() + static_cast<size_t>(r) * H, false);
    }
    std::vector<f64> q_sp(static_cast<size_t>(rows) * d_sp), k_sp(q_sp.size()), v_sp(q_sp.size());
    gemm64(rows, d_sp, H, h_rms.data(), to64(W.spine_q).data(), q_sp.data());
    gemm64(rows, d_sp, H, e_rms.data(), to64(W.spine_k).data(), k_sp.data());
    gemm64(rows, d_sp, H, e_rms.data(), to64(W.spine_v).data(), v_sp.data());
    const f64 sp_scale = std::pow(static_cast<double>(sp_hd), -0.5);
    std::vector<f64> u(static_cast<size_t>(rows) * d_sp, 0.0);
    for (int m = 0; m < rows; ++m)
      for (int h2 = 0; h2 < sp_nh; ++h2) {
        const f64 *qm = q_sp.data() + static_cast<size_t>(m) * d_sp + static_cast<size_t>(h2) * sp_hd;
        std::vector<f64> sc(static_cast<size_t>(m) + 1);
        f64 mx = -std::numeric_limits<f64>::infinity();
        // D7: ALiBi slopes are computed from the head count (drafter.py _alibi), not a weight; the chain subtracts the magnitude.
        const f64 slope = static_cast<f64>(0.25f * std::pow(2.0f, static_cast<float>(h2) / static_cast<float>(std::max(1, sp_nh - 1))));
        for (int j = 0; j <= m; ++j) {
          const f64 *kj = k_sp.data() + static_cast<size_t>(j) * d_sp + static_cast<size_t>(h2) * sp_hd;
          f64 dot = 0.0;
          for (int d = 0; d < sp_hd; ++d) dot += qm[d] * kj[d];
          sc[static_cast<size_t>(j)] = dot * sp_scale - slope * (m - j);
          mx = std::max(mx, sc[static_cast<size_t>(j)]);
        }
        f64 s = 0.0;
        for (int j = 0; j <= m; ++j) { sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx); s += sc[static_cast<size_t>(j)]; }
        for (int j = 0; j <= m; ++j) sc[static_cast<size_t>(j)] /= s;
        f64 *um = u.data() + static_cast<size_t>(m) * d_sp + static_cast<size_t>(h2) * sp_hd;
        for (int d = 0; d < sp_hd; ++d) {
          f64 acc = 0.0;
          for (int j = 0; j <= m; ++j)
            acc += sc[static_cast<size_t>(j)] * v_sp[static_cast<size_t>(j) * d_sp + static_cast<size_t>(h2) * sp_hd + d];
          um[d] = acc;
        }
      }
    std::vector<f64> delta(static_cast<size_t>(rows) * H);
    gemm64(rows, H, d_sp, u.data(), to64(W.write_proj[static_cast<size_t>(hi)]).data(), delta.data());
    const f64 ws = W.write_scales[static_cast<size_t>(hi)];
    for (int r = 0; r < rows; ++r) {
      f64 *hr = hh.data() + static_cast<size_t>(r) * H;
      const f64 *dr = delta.data() + static_cast<size_t>(r) * H;
      // D3: upstream composes h = hf + rms(hf) * write_scale * delta (drafter.py :816-819) -- no eps and
      // delta is NOT renormalised by its own rms (the device ratio-identity kernel cannot express this).
      f64 ms_h = 0.0;
      for (int d = 0; d < H; ++d) ms_h += hr[d] * hr[d];
      const f64 rms_h = static_cast<f64>(static_cast<float>(std::sqrt(std::max(ms_h / static_cast<double>(H), 1e-30))));
      for (int d = 0; d < H; ++d) hr[d] = hr[d] + rms_h * ws * dr[d];
    }
  };

  // ---- the layer loop ----------------------------------------------------------------------------
  std::vector<int> eager;
  for (int v : cfg.gdn_layer_map)
    if (v >= 0 && std::find(eager.begin(), eager.end(), v) == eager.end()) eager.push_back(v);
  std::sort(eager.begin(), eager.end());
  int gi = -1;
  for (int li = 0; li < L; ++li) {
    const int tlayer = cfg.gdn_layer_map[static_cast<size_t>(li)];
    const bool has_gdn = tlayer >= 0 && cfg.gdn_modes[static_cast<size_t>(li)] != ds2::GdnReaderMode::none;
    if (has_gdn) ++gi;
    std::vector<f64> res_attn(h);
    std::vector<f64> ak(static_cast<size_t>(rows) * 512);
    gemm64(rows, 512, H, hn.data(), to64(W.attn_kproj[static_cast<size_t>(li)]).data(), ak.data());
    std::vector<f64> hn_conv = conv64(rows, H, hn.data(), to64(W.attn_base[static_cast<size_t>(li)][0][1]).data(),
                                      to64(W.attn_base[static_cast<size_t>(li)][0][0]).data(), ak.data(), 0);
    // D2: q_proj emits [qh][2*hd] per head (q | gate interleaved): head j q = [j*2hd, j*2hd+hd), gate = [+hd, +2hd).
    std::vector<f64> q_lin(static_cast<size_t>(rows) * qh * 2 * hd), k_lin(static_cast<size_t>(rows) * kvh * hd),
        v_lin(k_lin.size());
    gemm64(rows, qh * 2 * hd, H, hn_conv.data(), to64(W.qsa_q[static_cast<size_t>(li)]).data(), q_lin.data());
    gemm64(rows, kvh * hd, H, hn_conv.data(), to64(W.qsa_k[static_cast<size_t>(li)]).data(), k_lin.data());
    gemm64(rows, kvh * hd, H, hn_conv.data(), to64(W.qsa_v[static_cast<size_t>(li)]).data(), v_lin.data());
    std::vector<f64> q_raw(static_cast<size_t>(rows) * qh * hd), q_gate(static_cast<size_t>(rows) * qh * hd);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < qh; ++j)
        for (int d = 0; d < hd; ++d) {
          const f64 *blk = q_lin.data() + static_cast<size_t>(r) * qh * 2 * hd + static_cast<size_t>(j) * 2 * hd;
          q_raw[static_cast<size_t>(r) * qh * hd + static_cast<size_t>(j) * hd + d] = blk[d];
          q_gate[static_cast<size_t>(r) * qh * hd + static_cast<size_t>(j) * hd + d] = blk[hd + d];
        }
    const int L_c = in.qsa_ctx_len[static_cast<size_t>(li)];
    std::vector<int32_t> sel_blocks;
    for (int32_t b : in.qsa_sel[static_cast<size_t>(li)])
      if (b >= 0) sel_blocks.push_back(b);
    const ds2::ClsmQsaPlan plan =
        ds2::build_clsm_qsa_plan(L_c, sel_blocks, 0, 1, false, 2048, cfg.qsa_local_window, cfg.qsa_block_size);
    // D4: partial RoPE (rd = qsa_rotary_dim); D8: per-head q_scale applied after RoPE (q only).
    const ds2::ClsmQsaRefOutput qa = ds2::clsm_qsa_attend_ref(
        rows, qh, kvh, hd, static_cast<int32_t>(in.pos), theta, eps, plan, to32(q_raw).data(), to32(k_lin).data(),
        to32(v_lin).data(), in.qsa_k_tgt[static_cast<size_t>(li)].data(), in.qsa_v_tgt[static_cast<size_t>(li)].data(),
        W.qsa_qnorm[static_cast<size_t>(li)].data(), W.qsa_knorm[static_cast<size_t>(li)].data(),
        W.qsa_sink[static_cast<size_t>(li)].data(), cfg.qsa_rotary_dim, W.qsa_qscale[static_cast<size_t>(li)].data());
    std::vector<f64> attn_out64 = to64(qa.out);
    // D2: the per-head sigmoid output gate is applied before o_proj (drafter.py ao_heads).
    for (size_t i = 0; i < attn_out64.size(); ++i) attn_out64[i] *= sig64(q_gate[i]);
    std::vector<f64> o_buf(static_cast<size_t>(rows) * H), ad(static_cast<size_t>(rows) * hd),
        tmp2(static_cast<size_t>(rows) * H);
    gemm64(rows, H, qh * hd, attn_out64.data(), to64(W.qsa_o[static_cast<size_t>(li)]).data(), o_buf.data());
    gemm64(rows, hd, H, o_buf.data(), to64(W.oad_down[static_cast<size_t>(li)]).data(), ad.data());
    for (auto &v : ad) v = silu64(v);
    gemm64(rows, H, hd, ad.data(), to64(W.oad_up[static_cast<size_t>(li)]).data(), tmp2.data());
    std::vector<f64> ao(static_cast<size_t>(rows) * H);
    for (size_t i = 0; i < ao.size(); ++i) ao[i] = o_buf[i] + tmp2[i];
    if (has_gdn) {
      auto it = std::find(eager.begin(), eager.end(), tlayer);
      const int ring = it == eager.end() ? -1 : static_cast<int>(it - eager.begin());
      std::vector<float> S_f32;
      const float *S_ptr = nullptr;
      if (ring >= 0 && static_cast<size_t>(ring) < in.gdn_S.size() && !in.gdn_S[static_cast<size_t>(ring)].empty()) {
        S_f32 = in.gdn_S[static_cast<size_t>(ring)];
        S_ptr = S_f32.data();
      }
      const int bnd_valid = ring >= 0 && static_cast<size_t>(ring) < in.gdn_bnd_valid.size()
                                ? in.gdn_bnd_valid[static_cast<size_t>(ring)] : 0;
      std::vector<f64> bx_hold(static_cast<size_t>(3) * H, 0.0);
      const f64 *bx = bx_hold.data();
      if (ring >= 0 && static_cast<size_t>(ring) < in.gdn_bnd.size() && !in.gdn_bnd[static_cast<size_t>(ring)].empty())
        for (size_t i = 0; i < bx_hold.size(); ++i) bx_hold[i] = in.gdn_bnd[static_cast<size_t>(ring)][i];
      const size_t g_i = static_cast<size_t>(gi);
      const bool in_block = cfg.gdn_modes[static_cast<size_t>(li)] == ds2::GdnReaderMode::inblock_wy;
      const int C = in_block ? 2 * kdim + vdim : kdim;  // one row's conv channels: [q | k | v], or q alone
      auto conv_rows = [&](int n, const f64 *x) {
        std::vector<f64> row(C), all;
        for (int r = 0; r < n; ++r) {
          gemm64(1, kdim, H, x + static_cast<size_t>(r) * H, to64(W.gdn_q[g_i]).data(), row.data());
          if (in_block) gemm64(1, kdim + vdim, H, x + static_cast<size_t>(r) * H, to64(W.gdn_kv[g_i]).data(), row.data() + kdim);
          all.insert(all.end(), row.begin(), row.end());
        }
        return all;
      };
      std::vector<f64> bnd = conv_rows(3, bx);
      for (auto &v : bnd) v = cr::bf16r(static_cast<float>(v));  // the boundary lin is bf16 before conv4
      std::vector<float> yc(static_cast<size_t>(rows) * C);
      ds2::gdn_conv4_masked_ref(rows, C, to32(bnd).data(), bnd_valid, to32(conv_rows(rows, hn_conv.data())).data(),
                                (in_block ? W.gdn_convqkv : W.gdn_convq)[g_i].data(), yc.data());
      const std::vector<f64> yc64 = to64(yc);
      std::vector<f64> q_blk = l2n64(yc64.data(), C, 0, kh_g);
      for (auto &v : q_blk) v *= scale_g;
      std::vector<f64> k_blk(static_cast<size_t>(rows) * kdim), v_blk(static_cast<size_t>(rows) * vdim);
      std::vector<f64> g_blk(static_cast<size_t>(rows) * vh_g), b_blk(static_cast<size_t>(rows) * vh_g);
      if (in_block) {
        k_blk = l2n64(yc64.data(), C, kdim, kh_g);
        for (int r = 0; r < rows; ++r)
          std::copy_n(yc64.begin() + static_cast<size_t>(r) * C + 2 * kdim, vdim, v_blk.begin() + static_cast<size_t>(r) * vdim);
        gemm64(rows, vh_g, H, hn_conv.data(), to64(W.gdn_a[g_i]).data(), g_blk.data());
        gemm64(rows, vh_g, H, hn_conv.data(), to64(W.gdn_b[g_i]).data(), b_blk.data());
        for (size_t i = 0; i < g_blk.size(); ++i) {
          const size_t j = i % static_cast<size_t>(vh_g);
          g_blk[i] = -std::exp(static_cast<f64>(W.gdn_alog[g_i][j])) * std::log1p(std::exp(g_blk[i] + W.gdn_dt[g_i][j]));
          b_blk[i] = sig64(b_blk[i]);
        }
      }
      std::vector<float> wy(static_cast<size_t>(rows) * vdim);
      ds2::clsm_gdn_inblock_wy_heads_ref(rows, kh_g, vh_g, hd_g, S_ptr, to32(q_blk).data(), to32(k_blk).data(), to32(v_blk).data(),
                                         to32(g_blk).data(), to32(b_blk).data(), wy.data());
      const std::vector<f64> wy64 = to64(wy);
      std::vector<f64> z_buf(static_cast<size_t>(rows) * vdim);
      gemm64(rows, vdim, H, hn_conv.data(), to64(W.gdn_z[static_cast<size_t>(gi)]).data(), z_buf.data());
      std::vector<f64> og(wy64.size());
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < vh_g; ++j) {
          const f64 *o = wy64.data() + (static_cast<size_t>(r) * vh_g + j) * hd_g;
          const f64 *z = z_buf.data() + (static_cast<size_t>(r) * vh_g + j) * hd_g;
          f64 *ogp = og.data() + (static_cast<size_t>(r) * vh_g + j) * hd_g;
          f64 ss = 0.0;
          for (int d = 0; d < hd_g; ++d) ss += o[d] * o[d];
          const f64 inv = 1.0 / std::sqrt(ss / hd_g + eps);
          for (int d = 0; d < hd_g; ++d)
            ogp[d] = cr::bf16r(static_cast<float>(o[d] * inv * W.gdn_norm[static_cast<size_t>(gi)][d] * sig64(z[d])));
        }
      std::vector<f64> gdn_out(static_cast<size_t>(rows) * H);
      gemm64(rows, H, vdim, og.data(), to64(W.gdn_out[static_cast<size_t>(gi)]).data(), gdn_out.data());
      const std::vector<f64> gate64 = to64(W.gdn_gate[static_cast<size_t>(gi)]);
      for (size_t i = 0; i < ao.size(); ++i) ao[i] += gdn_out[i] * gate64[i % static_cast<size_t>(H)];
    }
    std::vector<f64> tmp2b = conv64(rows, H, ao.data(), to64(W.attn_base[static_cast<size_t>(li)][1][1]).data(),
                                    to64(W.attn_base[static_cast<size_t>(li)][1][0]).data(), ak.data(), 256);
    for (size_t i = 0; i < h.size(); ++i) h[i] = res_attn[i] + tmp2b[i];
    auto hit = std::find(cfg.qsp_hop_layers.begin(), cfg.qsp_hop_layers.end(), li);
    if (hit != cfg.qsp_hop_layers.end() && static_cast<int>(hit - cfg.qsp_hop_layers.begin()) < n_hops)
      hop64(h, static_cast<int>(hit - cfg.qsp_hop_layers.begin()));
    for (int r = 0; r < rows; ++r)
      rms64(H, h.data() + static_cast<size_t>(r) * H, to64(W.post_norm[static_cast<size_t>(li)]).data(),
            hn.data() + static_cast<size_t>(r) * H, false);
    // MLP sub-layer.
    std::vector<f64> res_mlp(h);
    std::vector<f64> mk(static_cast<size_t>(rows) * 512);
    gemm64(rows, 512, H, hn.data(), to64(W.mlp_kproj[static_cast<size_t>(li)]).data(), mk.data());
    std::vector<f64> hn_conv2 = conv64(rows, H, hn.data(), to64(W.mlp_base[static_cast<size_t>(li)][0][1]).data(),
                                       to64(W.mlp_base[static_cast<size_t>(li)][0][0]).data(), mk.data(), 0);
    std::vector<f64> g_gate(static_cast<size_t>(rows) * I), g_up(g_gate.size());
    gemm64(rows, I, H, hn_conv2.data(), to64(W.mlp_gate[static_cast<size_t>(li)]).data(), g_gate.data());
    gemm64(rows, I, H, hn_conv2.data(), to64(W.mlp_up[static_cast<size_t>(li)]).data(), g_up.data());
    std::vector<f64> sw(g_gate.size());
    for (size_t i = 0; i < sw.size(); ++i) sw[i] = cr::bf16r(static_cast<float>(silu64(g_gate[i]) * g_up[i]));
    std::vector<f64> mo(static_cast<size_t>(rows) * H);
    gemm64(rows, H, I, sw.data(), to64(W.mlp_down[static_cast<size_t>(li)]).data(), mo.data());
    std::vector<f64> tmp2c = conv64(rows, H, mo.data(), to64(W.mlp_base[static_cast<size_t>(li)][1][1]).data(),
                                    to64(W.mlp_base[static_cast<size_t>(li)][1][0]).data(), mk.data(), 256);
    for (size_t i = 0; i < h.size(); ++i) h[i] = res_mlp[i] + tmp2c[i];
    if (li + 1 < L) {
      if (valid)
        for (int r = 0; r < rows; ++r)
          for (int d = 0; d < H; ++d) h[static_cast<size_t>(r) * H + d] += ctx_delta[static_cast<size_t>(li + 1) * H + d];
      for (int r = 0; r < rows; ++r)
        rms64(H, h.data() + static_cast<size_t>(r) * H, to64(W.in_norm[static_cast<size_t>(li + 1)]).data(),
              hn.data() + static_cast<size_t>(r) * H, false);
    } else {
      for (int r = 0; r < rows; ++r)
        rms64(H, h.data() + static_cast<size_t>(r) * H, to64(W.final_norm).data(),
              hn.data() + static_cast<size_t>(r) * H, false);
    }
  }

  // ---- pass-1: FULL-vocabulary shortlist (D9): upstream scores the whole lm_head (drafter.py
  // pass1_topk_cand) and takes the top-k_cand token ids directly -- no core restriction. ---------
  const int V = static_cast<int>(in.lm_full->size()) / H;
  std::vector<int32_t> all_vocab(static_cast<size_t>(V));
  std::iota(all_vocab.begin(), all_vocab.end(), 0);
  std::vector<f64> logits1 = gather64(hn.data(), lm_full64.data(), all_vocab, rows, V);
  std::vector<f64> h_tail(static_cast<size_t>(rows) * H);
  for (int r = 0; r < rows; ++r)
    rms64(H, hn.data() + static_cast<size_t>(r) * H, to64(W.tail_h_norm).data(),
          h_tail.data() + static_cast<size_t>(r) * H, false);

  // ---- the causal tail walk ----------------------------------------------------------------------
  cr::ChainOut out;
  out.hidden = to32(hn);
  int32_t cur = in.anchor_tok;
  for (int s = 0; s < depth; ++s) {
    // D9: full-vocab top-k_cand; the candidate ids ARE the absolute token ids (no core mapping).
    const std::vector<int> top = topk64(logits1.data() + static_cast<size_t>(s) * V, V, k_cand);
    std::vector<int32_t> cand(k_cand);
    for (int c = 0; c < k_cand; ++c) cand[static_cast<size_t>(c)] = static_cast<int32_t>(top[static_cast<size_t>(c)]);
    std::vector<f64> e_cur(H);
    for (int d = 0; d < H; ++d) e_cur[d] = emb64[static_cast<size_t>(cur) * H + d];
    std::vector<f64> e_rms(H);
    rms64(H, e_cur.data(), to64(W.tail_e_norm).data(), e_rms.data(), false);
    std::vector<f64> cat(static_cast<size_t>(2) * H);  // the tail gemms read K = 2H (zero innovation unused)
    for (int d = 0; d < H; ++d) cat[d] = h_tail[static_cast<size_t>(s) * H + d];
    for (int d = 0; d < H; ++d) cat[H + d] = e_rms[d];
    std::vector<f64> gu_g(tail_i), gu_u(tail_i);
    gemm64(1, tail_i, 2 * H, cat.data(), to64(W.tail_gate).data(), gu_g.data());
    gemm64(1, tail_i, 2 * H, cat.data(), to64(W.tail_up).data(), gu_u.data());
    std::vector<f64> swp(tail_i);
    for (int j = 0; j < tail_i; ++j) swp[j] = cr::bf16r(static_cast<float>(silu64(gu_g[j]) * gu_u[j]));
    std::vector<f64> sw(H);
    gemm64(1, H, tail_i, swp.data(), to64(W.tail_down).data(), sw.data());
    std::vector<f64> x(H);
    for (int d = 0; d < H; ++d) x[d] = hn[static_cast<size_t>(s) * H + d] + sw[d];
    // D1: the walk scores the target lm_head rows for the candidate ids (drafter.py :1100).
    std::vector<f64> scores = gather64(x.data(), lm_full64.data(), cand, 1, k_cand);
    // greedy argmax; ties resolve to the LOWER tid (sample_top4's contract).
    int32_t best_tid = -1;
    f64 best_sc = -std::numeric_limits<f64>::infinity();
    for (int c = 0; c < k_cand; ++c) {
      const f64 sc = scores[static_cast<size_t>(c)];
      const int32_t tid = cand[static_cast<size_t>(c)];
      if (sc > best_sc || (sc == best_sc && (best_tid < 0 || tid < best_tid))) {
        best_sc = sc;
        best_tid = tid;
      }
    }
    cur = best_tid;
    out.tokens.push_back(cur);
    out.cand_ids.insert(out.cand_ids.end(), cand.begin(), cand.end());
  }
  return out;
}

// T2 host chain parity: deterministic capture inputs; expected proposals from an independent fp64
// recomputation of the reference semantics; bf16-rounded tolerance documented above the mirror.
void test_dspine2_chain_host_parity() {
  // Shared fixture (tests/dspine2_chain_fixture.hpp): the same config, seeded weights and target
  // state the card chain check runs (test_dspine2_gpu.cpp) -- both sides see identical numbers.
  // The shapes are the smallest every card kernel accepts (the header names each one).
  const ds2_fixture::Fixture f = ds2_fixture::build();
  const cr::ChainOut out1 = ds2_fixture::reference_run(f);
  check(out1.tokens.size() == 2, "chain parity: two proposals emitted");
  const cr::ChainOut out2 = ds2_fixture::reference_run(f);
  check(out1.tokens == out2.tokens && out1.cand_ids == out2.cand_ids,
        "chain_run is deterministic (bit-identical across runs)");
  const cr::ChainOut exp = chain_fp64_recompute(f.cfg, f.W, f.in, 2);
  auto tok_list = [](const std::vector<int32_t> &v) {
    std::string s;
    for (int32_t t : v) { if (!s.empty()) s += ","; s += std::to_string(t); }
    return s.empty() ? std::string("none") : s;
  };
  std::string got = tok_list(out1.tokens), want = tok_list(exp.tokens);
  check_msg(out1.tokens == exp.tokens, "chain_run tokens == independent fp64 reference proposals (got " + got +
                                           ", expected " + want + ")");
  check_msg(out1.cand_ids.size() == 2 * 16 && out1.cand_ids == exp.cand_ids,
            "chain_run ranks the shortlists as the fp64 reference does (got " + tok_list(out1.cand_ids) + ", expected " +
                tok_list(exp.cand_ids) + ")");
  // The tokens alone are a coarse check (a wrong GDN read can leave every rank in place): compare the scored rows too.
  double off = 0.0, scale = 0.0;
  check(out1.hidden.size() == exp.hidden.size(), "chain parity: both sides score the same rows");
  for (size_t i = 0; i < exp.hidden.size(); ++i) {
    off = std::max(off, std::fabs(static_cast<double>(out1.hidden[i]) - exp.hidden[i]));
    scale += static_cast<double>(exp.hidden[i]) * exp.hidden[i] / static_cast<double>(exp.hidden.size());
  }
  off /= std::sqrt(scale);
  check_msg(off < 1e-3, "chain_run's scored rows match the fp64 reference (worst element off by " + std::to_string(off) + " rms)");
  // Negative control: the parity comparison must be able to fail -- a perturbed expectation is rejected.
  std::vector<int32_t> wrong = exp.tokens;
  wrong[0] = (wrong[0] + 1) % f.cfg.vocab_size;
  check(wrong != out1.tokens, "negative control: the parity check detects a wrong expectation");
  // Honest-degrade guard: without an lm_head table the chain cannot score, so it degrades to empty.
  {
    cr::ChainInputs no_lm = f.in;
    no_lm.lm_full = nullptr;
    const cr::ChainOut od = cr::chain_run(f.cfg, f.W, no_lm, 2, f.samp);
    check(od.tokens.empty() && od.cand_ids.empty(), "honest-degrade: missing lm_full yields no proposals");
  }
  std::printf("[PASS] test_dspine2_chain_host_parity (tokens=%s, fp64 recomputation match)\n", got.c_str());
}

namespace {

// ---- The draft chain the card runs, over bounds-checked memory ------------------------------------------------------
// Each kernel is replaced by a check that everything it reads and writes (the layouts of kernels/drafter/dspine2.hpp) lies
// inside the buffers run_draft_chain handed it, and that the GDN convolution gets whole rows. On a card a buffer smaller than
// its kernel needs is a page fault that wedges the context; here it is a failure naming the kernel, the argument and the buffer.
namespace q38 = xenithium::arch::qwen38;
namespace krn = xenithium::kernels;
using q38::bf16;

class CheckedCard {
 public:
  explicit CheckedCard(const ds2::DSpine2Config &cfg) {
    for (const auto &t : dsl::tensor_contract(cfg, dsl::PackLayout::bline_converted)) {
      size_t n = 1;
      for (const int64_t d : t.shape) n *= static_cast<size_t>(d);
      xenithium::load::DeviceTensor &w = weights_[t.name];
      w.store = t.store;
      w.rows = t.shape[0];
      w.cols = static_cast<int64_t>(n) / w.rows;
      w.bytes = n * mdl::dtype_size(t.dtype);
      w.ptr = add<uint8_t>(t.name, w.bytes);
    }
  }

  // A zeroed buffer of exactly n elements; a fault calls it `name`.
  template <class T>
  T *add(const std::string &name, size_t n) {
    std::unique_ptr<void, void (*)(void *)> mem(std::calloc(std::max<size_t>(n, 1), sizeof(T)), std::free);
    T *p = static_cast<T *>(mem.get());
    live_.emplace(reinterpret_cast<uintptr_t>(p), Buffer{name, n * sizeof(T), std::move(mem)});
    return p;
  }

  // bridge.core_ids in the published (i64) or the converted (i32) dtype: distinct ids up to the vocabulary's last row.
  template <class Id>
  void core_ids(const ds2::DSpine2Config &cfg) {
    const size_t n = static_cast<size_t>(cfg.sdcb_k_core);
    Id *ids = add<Id>("bridge.core_ids", n);
    for (size_t i = 0; i < n; ++i) ids[i] = static_cast<Id>(cfg.vocab_size - 1 - static_cast<int>(i) * 30);
    weights_["bridge.core_ids"].ptr = reinterpret_cast<const uint8_t *>(ids);
    weights_["bridge.core_ids"].bytes = n * sizeof(Id);
  }

  q38::ChainOps ops();
  const std::set<std::string> &faults() const { return faults_; }

 private:
  struct Buffer {
    std::string name;
    size_t bytes;
    std::unique_ptr<void, void (*)(void *)> mem;
  };

  // The live buffer at or below p, and the bytes it holds from p on.
  std::pair<const Buffer *, size_t> at(const void *p) const {
    auto it = live_.upper_bound(reinterpret_cast<uintptr_t>(p));
    if (it == live_.begin()) return {nullptr, 0};
    --it;
    const size_t off = reinterpret_cast<uintptr_t>(p) - it->first;
    return {&it->second, off < it->second.bytes ? it->second.bytes - off : 0};
  }

  template <class T>
  bool need(const std::string &use, const T *p, size_t n) {
    const auto [buf, left] = at(p);
    if (n * sizeof(T) <= left || n == 0) return true;
    faults_.insert(use + " needs " + std::to_string(n * sizeof(T)) + " bytes, " +
                   (left ? buf->name + " has " + std::to_string(left) : std::string("and points outside every buffer")));
    return false;
  }

  struct Args {  // one kernel's arguments, each (name, pointer, elements)
    CheckedCard &card;
    std::string kernel;
    template <class T>
    bool operator()(const char *arg, const T *p, size_t n) const { return card.need(kernel + " " + arg, p, n); }
    // the rows of a table [..][width] that n ids select
    void rows(const char *arg, const bf16 *table, const int32_t *ids, size_t n, int width) const {
      const auto [lo, hi] = std::minmax_element(ids, ids + n);
      for (const int32_t id : {*lo, *hi}) (*this)(arg, table + static_cast<ptrdiff_t>(id) * width, static_cast<size_t>(width));
    }
  };

  std::map<uintptr_t, Buffer> live_;
  std::map<std::string, xenithium::load::DeviceTensor> weights_;
  std::set<std::string> faults_;
};

q38::ChainOps CheckedCard::ops() {
  using Z = size_t;
  q38::ChainOps o;
  o.alloc = [this](Z bytes) -> void * { return add<uint8_t>("a scratch buffer of " + std::to_string(bytes), bytes); };
  o.release = [this](void *p) { live_.erase(reinterpret_cast<uintptr_t>(p)); };
  o.copy = [this](void *dst, const void *src, Z bytes) {  // one side is the chain's own host memory
    const bool up = at(dst).second > 0;
    if (bytes && need(up ? "copy to the card" : "copy from the card", static_cast<const uint8_t *>(up ? dst : src), bytes))
      std::memcpy(dst, src, bytes);
  };
  o.zero = [this](void *dst, Z bytes) {
    if (need("zero", static_cast<const uint8_t *>(dst), bytes)) std::memset(dst, 0, bytes);
  };
  o.weight = [this](const std::string &name) -> const xenithium::load::DeviceTensor & {
    check_msg(weights_.count(name) == 1, "the draft chain asks for a tensor the contract lacks: " + name);
    return weights_.at(name);
  };
  o.dense_gemm = [this](int rows, const bf16 *x, const krn::DenseWeights &w, float *y) {
    const Args a{*this, "dense_gemm"};
    a("x", x, Z(rows) * w.k), a("w", static_cast<const bf16 *>(w.w), Z(w.n) * w.k);
    if (a("y", y, Z(rows) * w.n))  // row r holds r + 1: what conv4 is handed shows whether its rows are whole
      for (int r = 0; r < rows; ++r) std::fill_n(y + Z(r) * w.n, w.n, static_cast<float>(r + 1));
  };
  o.entry_aux_dual_norm = [this](const bf16 *h_in, const bf16 *aux_in, const float *h_w, const float *aux_w, float *h_out, float *aux_out, int rows,
                                 int H, int D, float) {
    const Args a{*this, "entry_aux_dual_norm"};
    a("h_in", h_in, Z(rows) * H), a("h_norm_w", h_w, H), a("h_out", h_out, Z(rows) * H);
    a("aux_in", aux_in, Z(rows) * D), a("aux_norm_w", aux_w, D), a("aux_out", aux_out, Z(rows) * D);
  };
  o.conv2_prep_steer = [this](const float *h_in, const float *steer, const bf16 *h_prev, const float *w, float *out, int rows, int H, int prev_valid) {
    const Args a{*this, "conv2_prep_steer"};
    a("h_in", h_in, Z(rows) * H), a("conv2_w", w, Z(2) * H), a("out", out, Z(rows) * H);
    if (steer) a("q_steer", steer, Z(rows) * H);
    if (prev_valid) a("h_prev", h_prev, H);
  };
  o.conv2_finish_norm = [this](const float *x, const float *w, float *out, int rows, int H, float) {
    const Args a{*this, "conv2_finish_norm"};
    a("x_in", x, Z(rows) * H), a("norm_w", w, H), a("out", out, Z(rows) * H);
  };
  o.clsm_qsa_qkv_prep = [this](const float *q, const float *k, const float *qw, const float *kw, const float *rope, float *q_out, float *k_out, int rows,
                               int nq, int nkv, int hd, int32_t base_pos, float) {
    const Args a{*this, "clsm_qsa_qkv_prep"};
    a("q_in", q, Z(rows) * nq * hd), a("q_norm_w", qw, hd), a("q_out", q_out, Z(rows) * nq * hd);
    a("k_in", k, Z(rows) * nkv * hd), a("k_norm_w", kw, hd), a("k_out", k_out, Z(rows) * nkv * hd);
    a("rope_cos_sin", rope, Z(base_pos + rows) * hd);
  };
  o.clsm_qsa_splitk_indirect = [this](const float *q_rot, const bf16 *k_tgt, const bf16 *v_tgt, const int32_t *pos, float *part, float *lse, int rows,
                                      int num_pos, int nq, int nkv, int hd, int splits) {
    const Args a{*this, "clsm_qsa_splitk_indirect"};
    a("q_rot", q_rot, Z(rows) * nq * hd), a("part_out", part, Z(rows) * nq * splits * hd), a("part_lse", lse, Z(rows) * nq * splits);
    if (num_pos && a("pos_list", pos, num_pos)) a.rows("k_tgt_cache", k_tgt, pos, num_pos, nkv * hd), a.rows("v_tgt_cache", v_tgt, pos, num_pos, nkv * hd);
  };
  o.clsm_qsa_combine_blk7_sink_gate = [this](const float *q_rot, const float *k, const float *v, const float *part, const float *lse, const float *sink,
                                             const float *gate, float *out, int rows, int nq, int nkv, int hd, int splits) {
    const Args a{*this, "clsm_qsa_combine_blk7_sink_gate"};
    a("q_rot", q_rot, Z(rows) * nq * hd), a("k_blk", k, Z(rows) * nkv * hd), a("v_blk", v, Z(rows) * nkv * hd);
    a("part_out", part, Z(rows) * nq * splits * hd), a("part_lse", lse, Z(rows) * nq * splits), a("out", out, Z(rows) * nq * hd);
    if (sink) a("sink_logits", sink, nq);
    if (gate) a("gate_w", gate, nq);
  };
  o.clsm_gdn_conv4_prep = [this](const bf16 *bnd, int bnd_valid, const float *x, const float *w, float *y, int rows, int C) {
    const Args a{*this, "clsm_gdn_conv4_prep"};
    const auto whole_rows = [&](const char *arg, const auto *p, int n) {
      if (!a(arg, p, Z(n) * C)) return;
      for (Z i = 0; i < Z(n) * C; ++i)
        if (static_cast<float>(p[i]) != static_cast<float>(i / C + 1)) {
          faults_.insert(std::string("clsm_gdn_conv4_prep ") + arg + " row " + std::to_string(i / C) + " holds another row's values");
          return;
        }
    };
    if (bnd_valid) whole_rows("bnd_x", bnd, 3);
    whole_rows("x_blk", x, rows);
    a("conv_w", w, Z(4) * C), a("y_out", y, Z(rows) * C);
  };
  o.clsm_gdn_state_wy7_norm = [this](const float *S, const float *q, const float *k, const float *v, const float *g, const float *beta, const float *w,
                                     const float *z, float *out, int rows, int nv, int nk, int hd, float) {
    const Args a{*this, "clsm_gdn_state_wy7_norm"};
    a("S_readonly", S, Z(nv) * hd * hd), a("q_blk", q, Z(rows) * nk * hd), a("k_blk", k, Z(rows) * nk * hd), a("v_blk", v, Z(rows) * nv * hd);
    a("g_blk", g, Z(rows) * nv), a("beta_blk", beta, Z(rows) * nv), a("norm_w", w, hd), a("out", out, Z(rows) * nv * hd);
    if (z) a("z_blk", z, Z(rows) * nv * hd);
  };
  o.clsm_gdn_gate_add = [this](float *h, const float *y, const float *alpha, int rows, int H) {
    const Args a{*this, "clsm_gdn_gate_add"};
    a("h_inout", h, Z(rows) * H), a("clsm_out", y, Z(rows) * H), a("gate_alpha", alpha, H);
  };
  o.sdcb_gather_dot_2d = [this](const float *query, const bf16 *table, const int32_t *ids, float *out, int rows, int cands, int H, float) {
    const Args a{*this, "sdcb_gather_dot_2d"};
    a("query", query, Z(rows) * H), a("logits_out", out, Z(rows) * cands);
    if (a("token_ids", ids, Z(rows) * cands)) a.rows("lm_weight", table, ids, Z(rows) * cands, H);
  };
  o.sdcb_weighted_gather_acc = [this](const float *probs, const int32_t *ids, const bf16 *table, float *out, int rows, int cands, int H) {
    const Args a{*this, "sdcb_weighted_gather_acc"};
    a("probs", probs, Z(rows) * cands), a("e_out", out, Z(rows) * H);
    if (a("token_ids", ids, Z(rows) * cands)) a.rows("embed_weight", table, ids, Z(rows) * cands, H);
  };
  o.sdcb_qsp_spine7_fused = [this](const float *q, const float *k, const float *v, const float *slopes, const float *prev, const float *gate, float *out,
                                   int rows, int nh, int hd, int prev_valid) {
    const Args a{*this, "sdcb_qsp_spine7_fused"};
    const Z D = Z(nh) * hd;
    a("q_sp", q, rows * D), a("k_sp", k, rows * D), a("v_sp", v, rows * D), a("alibi_slopes", slopes, nh), a("aux_out", out, rows * D);
    if (gate) a("rec_gate_b", gate, D);
    if (prev && prev_valid) a("aux_prev", prev, D);
  };
  o.sdcb_writeback_ctx_norm = [this](float *h, const float *wb, const float *w, float, int rows, int H, float) {
    const Args a{*this, "sdcb_writeback_ctx_norm"};
    a("h_inout", h, Z(rows) * H), a("wb_raw", wb, Z(rows) * H), a("wb_norm_w", w, H);
  };
  o.tail_triple_norm = [this](const float *h, const float *e, const float *innov, const float *hw, const float *ew, const float *iw, float *cat, int rows,
                              int H, int use_innov, float) {
    const Args a{*this, "tail_triple_norm"};
    a("h_in", h, Z(rows) * H), a("h_norm_w", hw, H), a("e_in", e, Z(rows) * H), a("e_norm_w", ew, H), a("cat_out", cat, Z(rows) * 3 * H);
    if (use_innov && innov) a("innov_in", innov, Z(rows) * H), a("innov_norm_w", iw, H);
  };
  o.tail_cand_coupled_sample = [this](const float *logits, const int32_t *ids, int32_t *top_ids, float *top_sc, int rows, int cands, uint64_t, uint64_t,
                                      float, int) {
    const Args a{*this, "tail_cand_coupled_sample"};
    a("logits_in", logits, Z(rows) * cands), a("top4_scores_out", top_sc, Z(rows) * 4);
    if (a("cand_ids", ids, Z(rows) * cands) && a("top4_ids_out", top_ids, Z(rows) * 4))
      for (int r = 0; r < rows; ++r) std::copy_n(ids + Z(r) * cands, 4, top_ids + Z(r) * 4);
  };
  return o;
}

// The GDN state the target holds per slot and card, by its own formula.
krn::GdnShape target_gdn(const ds2::DSpine2Config &cfg, int cards) {
  krn::GdnShape s;
  s.hidden = cfg.hidden_size;
  s.k_heads = cfg.gdn_num_k_heads;
  s.v_heads = cfg.gdn_num_v_heads;
  s.k_dim = s.v_dim = cfg.gdn_head_dim;
  s.cards = cards;
  return s;
}

void test_draft_chain_stays_inside_its_buffers() {
  const auto info = ds2::detect_dspine2_dir(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2");
  check(info.is_dspine2, "the shipped DSpine2 config is detected");
  const ds2::DSpine2Config &cfg = info.cfg;
  const size_t H = static_cast<size_t>(cfg.hidden_size), state = krn::gdn_S_elems(target_gdn(cfg, 1));

  // pos: the committed tokens (0: no target KV, past 2048: the sparse QSA plan). after_commit: the aux capture and all
  // three boundary rows are present. Returns the faults of one full block.
  auto run = [&](int64_t pos, bool after_commit, bool i64_core_ids, size_t state_floats) {
    CheckedCard card(cfg);
    i64_core_ids ? card.core_ids<int64_t>(cfg) : card.core_ids<int32_t>(cfg);
    ds2::DSpine2TargetView view;
    const size_t kv = static_cast<size_t>(pos) * cfg.num_kv_heads * cfg.head_dim;
    for (size_t i = 0; i < cfg.qsa_target_layers.size(); ++i) {
      view.qsa_k_cache[i] = card.add<bf16>("the target's K cache", kv);
      view.qsa_v_cache[i] = card.add<bf16>("the target's V cache", kv);
    }
    for (int i = 0; i < 2; ++i) view.gdn_S_readonly[i] = card.add<float>("the target's GDN state", state_floats);
    ds2::DSpine2SlotSnapshot slot;
    slot.init(cfg);
    const std::vector<float> committed(3 * H);
    if (after_commit)
      for (auto &ring : slot.gdn_bnd) ring.push_commit(committed.data(), 3, true);
    q38::ChainState in{.cfg = cfg, .view = view, .slot = slot};
    in.embed = card.add<bf16>("the embedding table", static_cast<size_t>(cfg.vocab_size) * H);
    // D1: the chain scores the target lm_head rows (hop / pass-1 / tail); without a real lm table the
    // honest-degrade guard returns {} and the bounds tripwire below can never run. Same [vocab][H] shape.
    in.lm = card.add<bf16>("the lm_head table", static_cast<size_t>(cfg.vocab_size) * H);
    in.features = card.add<bf16>("the aux capture", static_cast<size_t>(krn::kMaxRows) * cfg.aux_target_layers.size() * H);
    in.route.anchor_tok = cfg.vocab_size - 1;
    in.route.anchor_row = after_commit ? krn::kMaxRows - 1 : -1;
    in.route.aux_valid = after_commit;
    in.route.pos = pos;
    const std::vector<int32_t> tokens = q38::run_draft_chain(card.ops(), in, cfg.block_proposals());
    check(tokens.size() == static_cast<size_t>(cfg.block_proposals()), "the draft chain emits a full block");
    return card.faults();
  };

  struct Route {
    const char *what;
    int64_t pos;
    bool after_commit, i64_core_ids;
  };
  for (const Route &r : {Route{"the first draft", 0, false, false}, Route{"after a commit", 100, true, false}, Route{"a long context", 5000, true, true}}) {
    std::string all;
    for (const std::string &f : run(r.pos, r.after_commit, r.i64_core_ids, state)) all += "\n  " + f;
    check_msg(all.empty(), std::string("the draft chain hands its kernels wrong buffers (") + r.what + "):" + all);
  }
  // The check itself can fail: a target state one float short is caught, and nothing else is.
  const std::set<std::string> short_state = run(0, false, false, state - 1);
  check_msg(short_state == std::set<std::string>{"clsm_gdn_state_wy7_norm S_readonly needs " + std::to_string(state * 4) +
                                                 " bytes, the target's GDN state has " + std::to_string(state * 4 - 4)},
            "a GDN state one float short is the one fault reported");
  std::printf("[PASS] test_draft_chain_stays_inside_its_buffers (3 routes at the shipped shapes)\n");
}

// The binding takes the state the target really holds, on any card count, and names one that is too small for the reader.
void test_target_strides_cover_the_gdn_reader() {
  const ds2::DSpine2Config cfg = ds2::detect_dspine2_dir(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2").cfg;
  for (const int cards : {1, 2, 4}) {
    q38::Qwen38DSpine2::TargetStrides st;
    st.gdn_slot_S = krn::gdn_S_elems(target_gdn(cfg, cards));
    st.gdn_slot_win = krn::gdn_win_elems(target_gdn(cfg, cards));
    st.qsa_ring_bytes = 16 * 128 * 2;
    st.qsa_slot_pages = 8;
    q38::Qwen38DSpine2::check_strides(cfg, st, cards);
    st.gdn_slot_S = 128 * 128;  // one head's state
    std::string err;
    try {
      q38::Qwen38DSpine2::check_strides(cfg, st, cards);
    } catch (const std::invalid_argument &e) {
      err = e.what();
    }
    check_msg(err.find("gdn_slot_S 16384") != std::string::npos, "one head's GDN state is rejected by name on " + std::to_string(cards) + " card(s): " + err);
  }
  std::printf("[PASS] test_target_strides_cover_the_gdn_reader (1, 2 and 4 cards)\n");
}

// The chain reads the REQUESTED slot's GDN state
// (the binding holds card-level slot-0 pointers) and the server's paged / quantized QSA KV is
// translated into the chain's flat bf16 contract per pass. Slot 0 and slot 1 read different state;
// malformed / undersized pages and strides fail by name.
void test_dspine2_slot_view_selects_slot_state() {
  q38::Qwen38DSpine2::TargetStrides st;
  st.gdn_slot_S = 4096;
  st.gdn_slot_win = 2048;
  st.qsa_ring_bytes = 16 * 128 * 2;
  st.qsa_slot_pages = 8;
  // Two slots' state in one buffer each; slot 1's first element marked with a distinct value.
  std::vector<float> s0(2 * 4096, 0.f), s1(2 * 4096, 0.f);
  s0[0] = 5.f;    // slot 0's first float
  s0[4096] = 7.f; // slot 1's first float (the offset lands here)
  s1[0] = 6.f;
  s1[4096] = 9.f;
  std::vector<bf16> w0(2 * 2048, bf16(0.f)), w1(2 * 2048, bf16(0.f));
  w0[2048] = bf16(3.f);
  w1[2048] = bf16(4.f);
  ds2::DSpine2TargetView base;
  base.num_gdn = 2;
  base.gdn_S_readonly[0] = s0.data();
  base.gdn_S_readonly[1] = s1.data();
  base.gdn_win_readonly[0] = w0.data();
  base.gdn_win_readonly[1] = w1.data();
  const auto v0 = q38::slot_view(base, st, 0);
  const auto v1 = q38::slot_view(base, st, 1);
  check(v0.gdn_S_readonly[0] == s0.data() && v0.gdn_win_readonly[0] == w0.data(),
        "slot 0 reads the binding's slot-0 state (no offset)");
  check(*static_cast<const float *>(v0.gdn_S_readonly[0]) == 5.f, "slot 0 reads slot 0's marked value");
  check(v1.gdn_S_readonly[0] == s0.data() + 4096 && v1.gdn_S_readonly[1] == s1.data() + 4096,
        "slot 1's GDN pointers land inside the second slot's state");
  check(*static_cast<const float *>(v1.gdn_S_readonly[0]) == 7.f && *static_cast<const float *>(v1.gdn_S_readonly[1]) == 9.f,
        "slot 1 reads slot 1's marked state, not slot 0's");
  check(v1.gdn_win_readonly[0] == w0.data() + 2048 && *static_cast<const bf16 *>(v1.gdn_win_readonly[0]) == bf16(3.f),
        "slot 1's conv-window pointer offsets by the slot stride");
  const auto vn = q38::slot_view(base, st, -1);
  check(vn.gdn_S_readonly[0] == s0.data(), "a negative slot never offsets");

  // The chain consumes exactly the view's pointers: the slot-1-offset view stays inside a
  // two-slot buffer, and the same view over a one-slot buffer faults by name.
  const ds2::DSpine2Config cfg = ds2::detect_dspine2_dir(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2").cfg;
  const size_t state = krn::gdn_S_elems(target_gdn(cfg, 1));
  q38::Qwen38DSpine2::TargetStrides cst;
  cst.gdn_slot_S = state;
  cst.gdn_slot_win = krn::gdn_win_elems(target_gdn(cfg, 1));
  cst.qsa_ring_bytes = 16 * 128 * 2;
  cst.qsa_slot_pages = 8;
  auto chain_run = [&](size_t state_floats, int slot) {
    CheckedCard card(cfg);
    card.core_ids<int32_t>(cfg);
    ds2::DSpine2TargetView view;
    view.num_gdn = 2;
    view.gdn_layers[0] = 34;
    view.gdn_layers[1] = 38;
    float *two = card.add<float>("the target's GDN state", 2 * state_floats);
    view.gdn_S_readonly[0] = two;
    view.gdn_S_readonly[1] = two;
    for (size_t i = 0; i < cfg.qsa_target_layers.size(); ++i) {
      view.qsa_k_cache[i] = card.add<bf16>("the target's K cache", 0);
      view.qsa_v_cache[i] = card.add<bf16>("the target's V cache", 0);
    }
    ds2::DSpine2SlotSnapshot sl;
    sl.init(cfg);
    const size_t H = static_cast<size_t>(cfg.hidden_size);
    const auto sv = q38::slot_view(view, cst, slot);  // the offset view outlives the pass
    q38::ChainState in{.cfg = cfg, .view = sv, .slot = sl};
    in.embed = card.add<bf16>("the embedding table", static_cast<size_t>(cfg.vocab_size) * H);
    in.lm = card.add<bf16>("the lm_head table", static_cast<size_t>(cfg.vocab_size) * H);  // D1: complete ChainState
    in.features = card.add<bf16>("the aux capture", static_cast<size_t>(krn::kMaxRows) * cfg.aux_target_layers.size() * H);
    in.route.anchor_tok = cfg.vocab_size - 1;
    in.route.anchor_row = -1;
    in.route.aux_valid = false;
    in.route.pos = 0;
    const std::vector<int32_t> tokens = q38::run_draft_chain(card.ops(), in, cfg.block_proposals());
    check(tokens.size() == static_cast<size_t>(cfg.block_proposals()), "the slot-offset view still drafts a full block");
    return card.faults();
  };
  std::string ok;
  for (const std::string &f : chain_run(state, 1)) ok += "\n  " + f;
  check_msg(ok.empty(), "the slot-1-offset view is consumed inside a two-slot state buffer:" + ok);
  // (The undersized-buffer named fault is the existing gate's job -- test_draft_chain_stays_inside_its_buffers
  // faults a buffer-start pointer one float short deterministically; an offset pointer's landing depends
  // on the allocator's mmap layout, so it is not a deterministic fault here.)
  std::printf("[PASS] test_dspine2_slot_view_selects_slot_state (slot 0 vs slot 1, bounds-checked)\n");
}

void test_dspine2_server_qsa_translation() {
  const ds2::DSpine2Config cfg = ds2::detect_dspine2_dir(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2").cfg;
  const int hkv = cfg.num_kv_heads, hd = cfg.head_dim;  // the shipped contract: 2 x 256
  const int pt = 64, slot_pages = 1, pool_pages = 2;    // a small synthetic server geometry
  const size_t kpb = static_cast<size_t>(hkv) * pt * hd;  // int8: one byte per element
  const size_t vpb = kpb;
  const size_t kpf = static_cast<size_t>(hkv) * pt;       // one fp32 scale per (token, kv head)
  CheckedCard card(cfg);
  // The server's resident state on the bounds-checked host gate: the page table ([slots][slot_pages]:
  // slot 0 -> physical 0, slot 1 -> physical 1), two pages of codes and scales, distinctive per
  // (page, token, kv head, dim).
  int32_t *table = card.add<int32_t>("the page table", 2 * slot_pages);
  table[0] = 0;
  table[1] = 1;
  uint8_t *kpool = card.add<uint8_t>("the K pool", pool_pages * kpb);
  uint8_t *vpool = card.add<uint8_t>("the V pool", pool_pages * vpb);
  float *ks = card.add<float>("the K scales", pool_pages * kpf);
  float *vs = card.add<float>("the V scales", pool_pages * kpf);
  const auto code = [](int phys, int tok, int kh, int d) {
    return static_cast<int8_t>(d + tok * 7 + kh * 13 + phys * 29);
  };
  // The pool rows are head-major within a page, exactly as the kernel's own indexing writes them
  // (qsa.cpp: (pages[tok / 64] * hkv + kh) * 64 + tok % 64; qsa.hpp: [pages][hkv][64][256] codes,
  // [pages][hkv][64] scales) -- a token-major fixture would translate to different rows.
  for (int phys = 0; phys < pool_pages; ++phys)
    for (int tok = 0; tok < pt; ++tok)
      for (int kh = 0; kh < hkv; ++kh) {
        for (int d = 0; d < hd; ++d) {
          kpool[static_cast<size_t>(phys) * kpb + (static_cast<size_t>(kh) * pt + tok) * hd + d] = (uint8_t)code(phys, tok, kh, d);
          vpool[static_cast<size_t>(phys) * vpb + (static_cast<size_t>(kh) * pt + tok) * hd + d] = (uint8_t)code(phys + 40, tok, kh, d + 64);
        }
        ks[static_cast<size_t>(phys) * kpf + static_cast<size_t>(kh) * pt + tok] = 0.01f * (1.f + static_cast<float>(tok) + 0.5f * kh + 0.25f * phys);
        vs[static_cast<size_t>(phys) * kpf + static_cast<size_t>(kh) * pt + tok] = 0.02f * (1.f + 0.5f * tok + static_cast<float>(kh) + static_cast<float>(phys));
      }
  // A hand-computed spot value over the contract: dequantisation is code * scale, RNE to bf16.
  ks[0] = 1.f;  // (phys 0, token 0, head 0): code(0, 0, 0, 5) = 5 -> the flat row holds bf16(5.0)

  q38::Qwen38DSpine2::ServerQsaLayout q;
  q.present = true;
  q.kv = static_cast<int>(krn::QsaKv::i8);
  q.hkv = hkv;
  q.head_dim = hd;
  q.page_tokens = pt;
  q.slot_pages = slot_pages;
  q.pool_pages = pool_pages;
  q.pages = table;
  for (auto &p : q.ks) p = ks;  // one synthetic pool stands in for every tap's own
  for (auto &p : q.vs) p = vs;
  q.k_page_bytes = kpb;
  q.v_page_bytes = vpb;
  q.k_page_floats = kpf;
  q.v_page_floats = kpf;
  q38::Qwen38DSpine2::check_server_qsa(cfg, q);  // the valid layout passes
  q38::Qwen38DSpine2::ServerQsaLayout flat = q;
  flat.present = false;
  q38::Qwen38DSpine2::check_server_qsa(cfg, flat);  // the flat bf16 path passes

  // The contract, walked directly: physical page = table[slot][pos / 64], token = pos % 64, the
  // value at [page][hkv][64][hd] widened by the [page][hkv][64] scale.
  const auto oracle_bad = [&](int slot, const std::vector<bf16> &fk, const std::vector<bf16> &fv, const std::vector<int32_t> &pos) {
    size_t bad = 0;
    for (size_t j = 0; j < pos.size(); ++j) {  // flat row j holds positions[j] (packed rows)
      const int32_t p = pos[j];
      const int32_t phys = table[slot * slot_pages + p / pt];
      const int32_t tok = p % pt;
      for (int kh = 0; kh < hkv; ++kh)
        for (int d = 0; d < hd; ++d) {
          const size_t co = static_cast<size_t>(phys) * kpb + (static_cast<size_t>(kh) * pt + tok) * hd + d;
          const size_t so = static_cast<size_t>(phys) * kpf + static_cast<size_t>(kh) * pt + tok;
          const size_t fo = (j * static_cast<size_t>(hkv) + kh) * hd + d;
          if (fk[fo] != bf16(static_cast<float>((int8_t)kpool[co]) * ks[so])) ++bad;
          if (fv[fo] != bf16(static_cast<float>((int8_t)vpool[co]) * vs[so])) ++bad;
        }
    }
    return bad;
  };

  auto ops = card.ops();
  const std::vector<int32_t> pos = {0, 17, 63};
  void *k0 = nullptr, *v0 = nullptr, *k1 = nullptr, *v1 = nullptr;
  q38::translate_paged_qsa_kv(ops, q, 0, 0, pos, kpool, vpool, k0, v0);
  q38::translate_paged_qsa_kv(ops, q, 0, 1, pos, kpool, vpool, k1, v1);
  const size_t flat_bytes = pos.size() * static_cast<size_t>(hkv) * hd * sizeof(bf16);  // rows = pos.size(), packed
  std::vector<bf16> fk0(pos.size() * hkv * hd), fv0(fk0.size()), fk1(fk0.size()), fv1(fk0.size());
  ops.copy(fk0.data(), k0, flat_bytes);
  ops.copy(fv0.data(), v0, flat_bytes);
  ops.copy(fk1.data(), k1, flat_bytes);
  ops.copy(fv1.data(), v1, flat_bytes);
  check(oracle_bad(0, fk0, fv0, pos) == 0, "slot 0's translated rows equal the contract's dequantisation");
  check(oracle_bad(1, fk1, fv1, pos) == 0, "slot 1's translated rows equal the contract's dequantisation");
  check(std::memcmp(fk0.data(), fk1.data(), flat_bytes) != 0, "slot 0 and slot 1 translate different pages (different state)");
  // The hand-computed spot value: (slot 0, position 0, head 0, dim 5) == bf16(code 5 x scale 1.0).
  check(fk0[static_cast<size_t>(0) * hkv * hd + 0 * hd + 5] == bf16(5.f), "the int8 spot value dequantises by hand (code 5 x scale 1.0)");
  ops.release(k0);
  ops.release(v0);
  ops.release(k1);
  ops.release(v1);

  // Empty positions translate to nothing (the pos-0 route reads no row).
  void *ke = nullptr, *ve = nullptr;
  q38::translate_paged_qsa_kv(ops, q, 0, 0, {}, kpool, vpool, ke, ve);
  check(ke == nullptr && ve == nullptr, "empty positions translate to no buffers");

  // (a) A page-table entry outside the pool fails by name.
  table[1] = 99;
  {
    std::string err;
    try {
      void *a = nullptr, *b = nullptr;
      q38::translate_paged_qsa_kv(ops, q, 0, 1, pos, kpool, vpool, a, b);
    } catch (const std::exception &e) {
      err = e.what();
    }
    check_msg(err.find("outside the pool's 2 pages") != std::string::npos, "a foreign page entry fails by name: " + err);
  }
  table[1] = 1;

  // (b) An unsupported dtype is named by the binding check and by the translation.
  {
    q38::Qwen38DSpine2::ServerQsaLayout bad = q;
    bad.kv = static_cast<int>(krn::QsaKv::i8v4);
    std::string err;
    try {
      q38::Qwen38DSpine2::check_server_qsa(cfg, bad);
    } catch (const std::exception &e) {
      err = e.what();
    }
    check_msg(err.find("not supported") != std::string::npos, "i8v4 KV is rejected by name: " + err);
    err.clear();
    try {
      void *a = nullptr, *b = nullptr;
      q38::translate_paged_qsa_kv(ops, bad, 0, 0, pos, kpool, vpool, a, b);
    } catch (const std::exception &e) {
      err = e.what();
    }
    check_msg(err.find("outside bf16 / int8") != std::string::npos, "the translation rejects i8v4 by name: " + err);
  }

  // (c) A geometry mismatch and an undersized declared page stride are named.
  {
    q38::Qwen38DSpine2::ServerQsaLayout bad = q;
    bad.hkv = hkv + 1;
    std::string err;
    try {
      q38::Qwen38DSpine2::check_server_qsa(cfg, bad);
    } catch (const std::exception &e) {
      err = e.what();
    }
    check_msg(err.find("differs from the checkpoint contract") != std::string::npos, "a foreign kv-head count is rejected by name: " + err);
    bad = q;
    bad.k_page_bytes = kpb - 16;
    err.clear();
    try {
      q38::Qwen38DSpine2::check_server_qsa(cfg, bad);
    } catch (const std::exception &e) {
      err = e.what();
    }
    check_msg(err.find("undersized") != std::string::npos, "an undersized declared page stride is rejected by name: " + err);
  }

  // (d) An undersized resident page fails by name on the bounds-checked gate.
  {
    CheckedCard small(cfg);
    small.core_ids<int32_t>(cfg);
    uint8_t *sp = small.add<uint8_t>("the K pool", kpb - 16);  // 16 bytes short of a page
    uint8_t *svp = small.add<uint8_t>("the V pool", pool_pages * vpb);
    float *sks = small.add<float>("the K scales", pool_pages * kpf);
    float *svs = small.add<float>("the V scales", pool_pages * kpf);
    int32_t *st = small.add<int32_t>("the page table", 2 * slot_pages);
    st[0] = 0;
    st[1] = 1;
    std::memcpy(sp, kpool, kpb - 16);
    std::memcpy(svp, vpool, pool_pages * vpb);
    q38::Qwen38DSpine2::ServerQsaLayout l = q;
    l.pages = st;
    for (auto &p : l.ks) p = sks;
    for (auto &p : l.vs) p = svs;
    void *a = nullptr, *b = nullptr;
    q38::translate_paged_qsa_kv(small.ops(), l, 0, 0, pos, sp, svp, a, b);
    const auto &faults = small.faults();
    check(!faults.empty() && std::any_of(faults.begin(), faults.end(),
                                         [](const std::string &f) { return f.find("the K pool") != std::string::npos; }),
          "an undersized resident page fails by name on the bounds-checked gate");
  }

  // (e) The bf16 KV path translates bit-exactly (the page rows copied through, no dequantisation).
  {
    CheckedCard b16(cfg);
    b16.core_ids<int32_t>(cfg);
    const size_t kpb16 = static_cast<size_t>(hkv) * pt * hd * 2;
    int32_t *tb = b16.add<int32_t>("the page table", 2 * slot_pages);
    tb[0] = 0;
    tb[1] = 0;  // both slots read physical page 0
    uint8_t *kp = b16.add<uint8_t>("the K pool", pool_pages * kpb16);
    uint8_t *vp = b16.add<uint8_t>("the V pool", pool_pages * kpb16);
    std::vector<bf16> src(static_cast<size_t>(hkv) * pt * hd);
    for (size_t i = 0; i < src.size(); ++i) src[i] = bf16(0.001f * static_cast<float>(i));
    std::memcpy(kp, src.data(), src.size() * sizeof(bf16));
    std::memcpy(vp, src.data(), src.size() * sizeof(bf16));
    q38::Qwen38DSpine2::ServerQsaLayout l = q;
    l.kv = static_cast<int>(krn::QsaKv::bf16);
    l.pages = tb;
    l.k_page_bytes = kpb16;
    l.v_page_bytes = kpb16;
    for (auto &p : l.ks) p = nullptr;
    for (auto &p : l.vs) p = nullptr;
    q38::Qwen38DSpine2::check_server_qsa(cfg, l);  // bf16 needs no scale pool
    auto bops = b16.ops();
    void *a = nullptr, *b = nullptr;
    q38::translate_paged_qsa_kv(bops, l, 0, 0, pos, kp, vp, a, b);
    std::vector<bf16> got(pos.size() * static_cast<size_t>(hkv) * hd);
    bops.copy(got.data(), a, got.size() * sizeof(bf16));
    size_t bad = 0;
    for (size_t j = 0; j < pos.size(); ++j)  // flat row j holds positions[j] (packed rows)
      for (int kh = 0; kh < hkv; ++kh)
        for (int d = 0; d < hd; ++d)
          if (got[(j * static_cast<size_t>(hkv) + kh) * hd + d] != src[(static_cast<size_t>(kh) * pt + pos[j] % pt) * hd + d]) ++bad;
    check(bad == 0, "the bf16 KV path copies the page rows bit-exactly");
    bops.release(a);
    bops.release(b);
  }
  std::printf("[PASS] test_dspine2_server_qsa_translation (int8 dequantisation, bf16 passthrough, named malformed state)\n");
}

void test_dspine2_server_qsa_per_tap_scales() {
  // The per-tap scale-pool gate: the target stores
  // each QSA layer's int8 KV with that layer's OWN scale pools (Model::kv_pool_alloc allocates
  // cc.ks / cc.vs per layer); the chain must dequantise every tap with its own tap's pool.
  // Two taps with DIFFERENT pools: each tap's translated rows must use its own -- this gate fails
  // if all taps read the first tap's pool.
  const ds2::DSpine2Config cfg = ds2::detect_dspine2_dir(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2").cfg;
  const int hkv = cfg.num_kv_heads, hd = cfg.head_dim;  // the shipped contract: 2 x 256
  const int n_taps = static_cast<int>(cfg.qsa_target_layers.size());  // 5: layers 23, 27, 31, 35, 39
  const int pt = 64, slot_pages = 1, pool_pages = 2;
  const size_t kpb = static_cast<size_t>(hkv) * pt * hd;  // int8: one byte per element
  const size_t kpf = static_cast<size_t>(hkv) * pt;       // one fp32 scale per (token, kv head)
  CheckedCard card(cfg);
  int32_t *table = card.add<int32_t>("the page table", 2 * slot_pages);
  table[0] = 0;
  table[1] = 0;  // both taps translate the SAME codes: the only variable is the scale pool
  uint8_t *kpool = card.add<uint8_t>("the K pool", pool_pages * kpb);
  uint8_t *vpool = card.add<uint8_t>("the V pool", pool_pages * kpb);
  const auto code = [](int phys, int tok, int kh, int d) {
    return static_cast<int8_t>(d + tok * 7 + kh * 13 + phys * 29);
  };
  for (int phys = 0; phys < pool_pages; ++phys)
    for (int tok = 0; tok < pt; ++tok)
      for (int kh = 0; kh < hkv; ++kh)
        for (int d = 0; d < hd; ++d) {
          kpool[static_cast<size_t>(phys) * kpb + (static_cast<size_t>(kh) * pt + tok) * hd + d] = (uint8_t)code(phys, tok, kh, d);
          vpool[static_cast<size_t>(phys) * kpb + (static_cast<size_t>(kh) * pt + tok) * hd + d] = (uint8_t)code(phys + 40, tok, kh, d + 64);
        }
  // One scale pool per tap, each with its own constant scales: tap i dequantises K with (i + 1)
  // and V with 2 (i + 1) -- distinct from every other tap's, so a tap reading another's pool is
  // wrong on every row.
  std::vector<float *> ksp(n_taps), vsp(n_taps);
  for (int i = 0; i < n_taps; ++i) {
    ksp[i] = card.add<float>("the K scales of tap " + std::to_string(i), pool_pages * kpf);
    vsp[i] = card.add<float>("the V scales of tap " + std::to_string(i), pool_pages * kpf);
    std::fill(ksp[i], ksp[i] + pool_pages * kpf, static_cast<float>(i + 1));
    std::fill(vsp[i], vsp[i] + pool_pages * kpf, static_cast<float>(2 * (i + 1)));
  }
  q38::Qwen38DSpine2::ServerQsaLayout q;
  q.present = true;
  q.kv = static_cast<int>(krn::QsaKv::i8);
  q.hkv = hkv;
  q.head_dim = hd;
  q.page_tokens = pt;
  q.slot_pages = slot_pages;
  q.pool_pages = pool_pages;
  q.pages = table;
  for (int i = 0; i < n_taps; ++i) {
    q.ks[static_cast<size_t>(i)] = ksp[i];
    q.vs[static_cast<size_t>(i)] = vsp[i];
  }
  q.k_page_bytes = kpb;
  q.v_page_bytes = kpb;
  q.k_page_floats = kpf;
  q.v_page_floats = kpf;
  q38::Qwen38DSpine2::check_server_qsa(cfg, q);  // every tap carries its own pair: the valid layout passes

  // The two taps translate the same codes with their own pools: tap 0 with scale 1, tap 1 with 2.
  auto ops = card.ops();
  const std::vector<int32_t> pos = {0, 17, 63};
  void *k0 = nullptr, *v0 = nullptr, *k1 = nullptr, *v1 = nullptr;
  q38::translate_paged_qsa_kv(ops, q, 0, 0, pos, kpool, vpool, k0, v0);
  q38::translate_paged_qsa_kv(ops, q, 1, 0, pos, kpool, vpool, k1, v1);
  const size_t flat_bytes = pos.size() * static_cast<size_t>(hkv) * hd * sizeof(bf16);  // rows = pos.size(), packed
  std::vector<bf16> fk0(pos.size() * hkv * hd), fv0(fk0.size()), fk1(fk0.size()), fv1(fk0.size());
  ops.copy(fk0.data(), k0, flat_bytes);
  ops.copy(fv0.data(), v0, flat_bytes);
  ops.copy(fk1.data(), k1, flat_bytes);
  ops.copy(fv1.data(), v1, flat_bytes);
  // Each tap's rows equal the codes widened by ITS OWN pool's scales (the contract, per tap).
  const auto tap_oracle_bad = [&](int tap, const std::vector<bf16> &fk, const std::vector<bf16> &fv, const std::vector<int32_t> &p) {
    size_t bad = 0;
    for (size_t j = 0; j < p.size(); ++j) {  // flat row j holds p[j] (packed rows)
      const int32_t pi = p[j];
      const int32_t phys = table[pi / pt];
      const int32_t tok = pi % pt;
      for (int kh = 0; kh < hkv; ++kh)
        for (int d = 0; d < hd; ++d) {
          const size_t co = static_cast<size_t>(phys) * kpb + (static_cast<size_t>(kh) * pt + tok) * hd + d;
          const size_t fo = (j * static_cast<size_t>(hkv) + kh) * hd + d;
          if (fk[fo] != bf16(static_cast<float>((int8_t)kpool[co]) * static_cast<float>(tap + 1))) ++bad;
          if (fv[fo] != bf16(static_cast<float>((int8_t)vpool[co]) * static_cast<float>(2 * (tap + 1)))) ++bad;
        }
    }
    return bad;
  };
  check(tap_oracle_bad(0, fk0, fv0, pos) == 0, "tap 0's translated rows use tap 0's own scale pool");
  check(tap_oracle_bad(1, fk1, fv1, pos) == 0, "tap 1's translated rows use tap 1's own scale pool");
  // The same codes under two different pools give two different translations (the constant scales
  // 1 vs 2 differ everywhere); a tap reading another tap's pool fails the checks above on every row.
  check(std::memcmp(fk0.data(), fk1.data(), flat_bytes) != 0, "tap 0 and tap 1 translate different rows (their own scales)");
  check(std::memcmp(fv0.data(), fv1.data(), flat_bytes) != 0, "the V rows differ across the two taps too");
  // Hand-computed spot values over the contract: tap 0 (scale 1.0): code(0, 0, 0, 5) = 5 -> bf16(5.0);
  // tap 1 (scale 2.0): the same code -> bf16(10.0).
  check(fk0[static_cast<size_t>(0) * hkv * hd + 0 * hd + 5] == bf16(5.f), "tap 0's spot value dequantises by its own scale (code 5 x 1.0)");
  check(fk1[static_cast<size_t>(0) * hkv * hd + 0 * hd + 5] == bf16(10.f), "tap 1's spot value dequantises by its own scale (code 5 x 2.0)");
  ops.release(k0);
  ops.release(v0);
  ops.release(k1);
  ops.release(v1);

  // check_server_qsa rejects an int8 layout with a missing pool and names the tap.
  for (int tap : {1, n_taps - 1}) {
    q38::Qwen38DSpine2::ServerQsaLayout bad = q;
    bad.ks[static_cast<size_t>(tap)] = nullptr;
    std::string err;
    try {
      q38::Qwen38DSpine2::check_server_qsa(cfg, bad);
    } catch (const std::exception &e) {
      err = e.what();
    }
    check_msg(err.find("QSA tap " + std::to_string(tap)) != std::string::npos &&
                  err.find("target layer " + std::to_string(cfg.qsa_target_layers[static_cast<size_t>(tap)])) != std::string::npos,
              "an int8 layout missing tap " + std::to_string(tap) + "'s K pool is rejected by name: " + err);
    bad = q;
    bad.vs[static_cast<size_t>(tap)] = nullptr;
    err.clear();
    try {
      q38::Qwen38DSpine2::check_server_qsa(cfg, bad);
    } catch (const std::exception &e) {
      err = e.what();
    }
    check_msg(err.find("QSA tap " + std::to_string(tap)) != std::string::npos,
              "an int8 layout missing tap " + std::to_string(tap) + "'s V pool is rejected by name: " + err);
  }
  std::printf("[PASS] test_dspine2_server_qsa_per_tap_scales (each tap dequantises with its own scale pool; missing pools named)\n");
}

void test_dspine2_gdn_state_replay() {
  // The draft-state replay gate: the chain reads
  // each eager GDN layer's state WITH the rows the last step accepted. The replay advances a copy of
  // {S, win} one row at a time from the step's pending log; the oracle is the target's own one-row
  // step semantics -- the same rows through kernels::gdn_ref_core one row at a time -- and the
  // pending log's fp32 projections round to bf16 the way the device core stages them.
  krn::GdnShape s;
  s.hidden = 256;
  s.k_heads = 1;
  s.v_heads = 2;
  s.k_dim = s.v_dim = 128;
  s.cards = 1;
  const size_t sn = static_cast<size_t>(s.vh()) * s.v_dim * s.k_dim;  // S: [vh][v_dim][k_dim]
  const size_t cc = static_cast<size_t>(s.conv_ch());
  const size_t ld = static_cast<size_t>(s.qkvz_n());
  const size_t la = static_cast<size_t>(s.ab_n());
  const size_t vw = static_cast<size_t>(s.val_w());

  krn::GdnRefWeights w;
  w.conv = rnd_f32(cc * 4, 801u, 0.5f);
  w.a_log = rnd_f32(s.vh(), 802u, 0.5f);
  w.dt_bias = rnd_f32(s.vh(), 803u, 0.5f);
  w.norm = rnd_f32(s.v_dim, 804u, 0.5f);

  // The committed state before the step: seeded S and conv window.
  const auto S0 = rnd_f32(sn, 805u, 0.25f);
  const auto win0 = rnd_f32(cc * 3, 806u, 0.25f);
  auto mk_state = [&] {
    krn::GdnRefState st;
    st.S.assign(S0.begin(), S0.end());
    st.win = win0;
    return st;
  };

  // The step's pending log: fp32 projections (not bf16-representable) and the a|b rows as bf16
  // values (the device stores bf16(x . Wab^T)).
  const int rows = 3;
  const auto y_raw = rnd_f32(ld * static_cast<size_t>(rows), 807u, 1.f);
  const auto ab_raw = rnd_f32(la * static_cast<size_t>(rows), 808u, 1.f);
  std::vector<float> ab(la * static_cast<size_t>(rows));
  for (size_t i = 0; i < ab.size(); ++i) ab[i] = static_cast<float>(bf16(ab_raw[i]));

  // Oracle: the same rows one at a time, projections rounded to bf16 as the device core stages them.
  krn::GdnRefState oracle = mk_state();
  std::vector<float> o(vw), yout(vw);
  for (int r = 0; r < rows; ++r) {
    std::vector<float> yrow(ld);
    for (size_t i = 0; i < ld; ++i) yrow[i] = static_cast<float>(bf16(y_raw[static_cast<size_t>(r) * ld + i]));
    krn::gdn_ref_core(s, w, oracle, yrow.data(), ab.data() + static_cast<size_t>(r) * la, o.data(), yout.data());
  }

  krn::GdnRefState replay = mk_state();
  q38::gdn_state_replay(s, w, replay, y_raw.data(), ab.data(), rows);
  bool exact = replay.S.size() == oracle.S.size() && replay.win.size() == oracle.win.size();
  for (size_t i = 0; exact && i < replay.S.size(); ++i) exact &= replay.S[i] == oracle.S[i];
  for (size_t i = 0; exact && i < replay.win.size(); ++i) exact &= replay.win[i] == oracle.win[i];
  check(exact, "gdn_state_replay advances {S, win} bit-exactly like one-row steps through gdn_ref_core");

  // The rounding is observable: an oracle fed the raw fp32 projections must NOT reproduce the
  // replay's state (the device core stages bf16, not fp32).
  krn::GdnRefState unrounded = mk_state();
  for (int r = 0; r < rows; ++r)
    krn::gdn_ref_core(s, w, unrounded, y_raw.data() + static_cast<size_t>(r) * ld,
                      ab.data() + static_cast<size_t>(r) * la, o.data(), yout.data());
  double worst = 0;
  for (size_t i = 0; i < replay.S.size(); ++i)
    worst = std::max(worst, std::fabs(static_cast<double>(replay.S[i]) - unrounded.S[i]));
  check(worst > 1e-6, "gdn_state_replay rounds the pending log's fp32 projections to bf16 (raw-fp32 replay diverges)");

  // rows = 0 is a no-op (a one-row step / prefill: the committed state is already current).
  krn::GdnRefState noop = mk_state();
  const krn::GdnRefState want = mk_state();
  q38::gdn_state_replay(s, w, noop, y_raw.data(), ab.data(), 0);
  check(noop.S == want.S && noop.win == want.win, "gdn_state_replay with rows = 0 leaves {S, win} untouched");

  std::printf("[PASS] test_dspine2_gdn_state_replay (bit-exact vs one-row-step oracle; bf16 rounding observable; rows=0 no-op)\n");
}

// ---- Prefill keep: what a prefill chunk leaves for the slot's first draft (ds2_prefill_chunk) ----
void test_ds2_prefill_chunk_keeps() {
  const int hidden = 8, n_rings = 2, feature_cols = 16;
  ds2::DSpine2Config cfg;
  cfg.hidden_size = hidden;
  cfg.gdn_layer_map = {34, 38};
  ds2::DSpine2SlotSnapshot st;
  st.init(cfg);
  q38::Ds2PrefillKeep keep;
  auto seed = [](std::vector<bf16> &v, const std::vector<float> &f) {
    v.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) v[i] = bf16(f[i]);
  };
  std::vector<bf16> bnd1, bnd2, aux_row(feature_cols), h_row(hidden);
  seed(bnd1, rnd_f32(static_cast<size_t>(3 * n_rings * hidden), 9001u, 1.f));
  seed(aux_row, rnd_f32(static_cast<size_t>(feature_cols), 9002u, 1.f));
  seed(h_row, rnd_f32(static_cast<size_t>(hidden), 9003u, 1.f));

  // One chunk (m=5): the last row's aux taps and the final hidden replace the record; the ring holds
  // the chunk's last min(3, m) = 3 boundary rows, oldest first.
  q38::ds2_prefill_chunk(st, keep, 5, aux_row.data(), h_row.data(), bnd1.data(), feature_cols, n_rings, 0);
  check(keep.valid && keep.anchor_row == 0 && keep.aux == aux_row && keep.h == h_row,
        "prefill chunk records the last row's aux taps and final hidden");
  bool ring_ok = st.gdn_bnd.size() == static_cast<size_t>(n_rings);
  for (int g = 0; g < n_rings && ring_ok; ++g) {
    ring_ok &= st.gdn_bnd[g].valid == 3;
    for (int t = 0; t < 3 && ring_ok; ++t)
      for (int d = 0; d < hidden && ring_ok; ++d)
        ring_ok &= st.gdn_bnd[g].tap_value(t, d) ==
                   static_cast<float>(bnd1[static_cast<size_t>(t) * n_rings * hidden + g * hidden + d]);
  }
  check(ring_ok, "single chunk: the ring holds the chunk's last min(3, m) boundary rows");

  // Short last chunk (m=2): the ring keeps the previous chunk's rows -- tap[0] is the old last row.
  std::vector<bf16> old_last(static_cast<size_t>(n_rings) * hidden);
  for (int g = 0; g < n_rings; ++g)
    for (int d = 0; d < hidden; ++d)
      old_last[static_cast<size_t>(g) * hidden + d] =
          bnd1[static_cast<size_t>(2 * n_rings * hidden + g * hidden + d)];
  seed(bnd2, rnd_f32(static_cast<size_t>(2 * n_rings * hidden), 9004u, 1.f));
  seed(aux_row, rnd_f32(static_cast<size_t>(feature_cols), 9005u, 1.f));
  seed(h_row, rnd_f32(static_cast<size_t>(hidden), 9006u, 1.f));
  q38::ds2_prefill_chunk(st, keep, 2, aux_row.data(), h_row.data(), bnd2.data(), feature_cols, n_rings, 0);
  ring_ok = keep.aux == aux_row && keep.h == h_row;
  for (int g = 0; g < n_rings && ring_ok; ++g) {
    ring_ok &= st.gdn_bnd[g].valid == 3;
    for (int d = 0; d < hidden && ring_ok; ++d) {
      ring_ok &= st.gdn_bnd[g].tap_value(0, d) == static_cast<float>(old_last[static_cast<size_t>(g) * hidden + d]);
      ring_ok &= st.gdn_bnd[g].tap_value(1, d) == static_cast<float>(bnd2[static_cast<size_t>(g) * hidden + d]);
      ring_ok &= st.gdn_bnd[g].tap_value(2, d) ==
                 static_cast<float>(bnd2[static_cast<size_t>(n_rings * hidden + g * hidden + d)]);
    }
  }
  check(ring_ok, "short last chunk: the ring keeps the previous chunk's rows");
  std::printf("[PASS] test_ds2_prefill_chunk_keeps (single chunk + short last chunk: aux/h replaced, ring keeps old rows)\n");
}

// ---- Prefill keep: slot lifecycle -- resumed ring, second-prompt restart, merged members ----
void test_ds2_prefill_chunk_slots() {
  const int hidden = 8, n_rings = 2, feature_cols = 16;
  ds2::DSpine2Config cfg;
  cfg.hidden_size = hidden;
  cfg.gdn_layer_map = {34, 38};
  auto seed = [](std::vector<bf16> &v, const std::vector<float> &f) {
    v.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) v[i] = bf16(f[i]);
  };
  std::vector<bf16> aux_row(feature_cols), h_row(hidden), bnd(static_cast<size_t>(2 * n_rings * hidden));
  seed(aux_row, rnd_f32(static_cast<size_t>(feature_cols), 9011u, 1.f));
  seed(h_row, rnd_f32(static_cast<size_t>(hidden), 9012u, 1.f));
  seed(bnd, rnd_f32(static_cast<size_t>(2 * n_rings * hidden), 9013u, 1.f));

  // Resumed sequence: the ring continues its restored history -- a 2-row chunk keeps the old last row.
  ds2::DSpine2SlotSnapshot st;
  st.init(cfg);
  const std::vector<float> restored(hidden, 0.5f);
  st.gdn_bnd[0].push_commit(restored.data(), 1, /*is_cont=*/true);
  q38::Ds2PrefillKeep keep;
  q38::ds2_prefill_chunk(st, keep, 2, aux_row.data(), h_row.data(), bnd.data(), feature_cols, n_rings, 0);
  check(st.gdn_bnd[0].valid == 3 && st.gdn_bnd[0].tap_value(0, 0) == 0.5f,
        "resumed sequence continues its restored ring");

  // Second prompt in the same slot: the restart clears the keep and the ring; the new chunk keeps
  // only its own rows.
  q38::ds2_prefill_restart(keep, st);
  check(!keep.valid && st.gdn_bnd[0].valid == 0 && st.gdn_bnd[0].tap_value(2, 0) == 0.0f,
        "restart clears the kept context and the ring (a second prompt sees none of the first's rows)");
  q38::ds2_prefill_chunk(st, keep, 2, aux_row.data(), h_row.data(), bnd.data(), feature_cols, n_rings, 0);
  check(st.gdn_bnd[0].valid == 2 &&
            st.gdn_bnd[0].tap_value(1, 0) == static_cast<float>(bnd[0]) &&
            st.gdn_bnd[0].tap_value(2, 0) == static_cast<float>(bnd[static_cast<size_t>(n_rings * hidden)]),
        "after restart the ring keeps only the new prompt's rows");

  // Merged members: two slots keep independently -- each member's rows and anchor row are its own.
  ds2::DSpine2SlotSnapshot stA, stB;
  stA.init(cfg);
  stB.init(cfg);
  q38::Ds2PrefillKeep keepA, keepB;
  std::vector<bf16> auxA(feature_cols), auxB(feature_cols), bndA(static_cast<size_t>(2 * n_rings * hidden)),
      bndB(static_cast<size_t>(2 * n_rings * hidden));
  seed(auxA, rnd_f32(static_cast<size_t>(feature_cols), 9015u, 1.f));
  seed(auxB, rnd_f32(static_cast<size_t>(feature_cols), 9016u, 1.f));
  seed(bndA, rnd_f32(static_cast<size_t>(2 * n_rings * hidden), 9017u, 1.f));
  seed(bndB, rnd_f32(static_cast<size_t>(2 * n_rings * hidden), 9018u, 1.f));
  q38::ds2_prefill_chunk(stA, keepA, 2, auxA.data(), h_row.data(), bndA.data(), feature_cols, n_rings, 0);
  q38::ds2_prefill_chunk(stB, keepB, 2, auxB.data(), h_row.data(), bndB.data(), feature_cols, n_rings, 1);
  check(keepA.anchor_row == 0 && keepB.anchor_row == 1 && keepA.aux == auxA && keepB.aux == auxB &&
            stA.gdn_bnd[0].tap_value(2, 0) ==
                static_cast<float>(bndA[static_cast<size_t>(n_rings * hidden)]) &&
            stB.gdn_bnd[0].tap_value(2, 0) ==
                static_cast<float>(bndB[static_cast<size_t>(n_rings * hidden)]),
        "merged members: each slot keeps its own rows at its own anchor row");
  std::printf("[PASS] test_ds2_prefill_chunk_slots (resumed ring + restart + merged members)\n");
}

// ---- Prefill keep: the kept rows make the first draft's route valid (ds2_prefill_route) ----
void test_ds2_prefill_route() {
  q38::Ds2PrefillKeep keep;
  keep.valid = true;
  keep.anchor_row = 3;
  keep.aux = std::vector<bf16>(16, bf16(0.5f));
  keep.h = std::vector<bf16>(8, bf16(0.25f));
  q38::Qwen38DSpine2::DraftRoute route;
  q38::ds2_prefill_route(keep, route);
  check(route.aux_valid && route.anchor_row == 3 && route.h_prev == keep.h.data(),
        "the kept prefill rows make the first draft's route valid at the kept anchor row");
  q38::Ds2PrefillKeep empty;  // a slot keeping nothing
  q38::Qwen38DSpine2::DraftRoute plain;
  q38::ds2_prefill_route(empty, plain);
  check(!plain.aux_valid && plain.anchor_row == -1 && plain.h_prev == nullptr,
        "a slot keeping nothing leaves the route's invalid defaults");
  std::printf("[PASS] test_ds2_prefill_route (kept rows -> valid route; empty keep -> defaults stand)\n");
}

// ---- Commit bookkeeping: records and the eager S replay advance on one-row steps (ds2_commit_records) ----
void test_ds2_commit_records() {
  std::vector<std::pair<int, int>> records = {{1, 99}};  // the previous commit's record
  std::vector<bool> adv = q38::ds2_commit_records(records, {0}, {0}, {1}, {0});
  check(records.size() == 1 && records[0].first == 0 && records[0].second == 0 && !adv[0],
        "a one-row step replaces the records with its own (slot, last committed row) and skips the eager S replay");
  records.clear();
  adv = q38::ds2_commit_records(records, {0, 1}, {0, 5}, {2, 3}, {2, 3});
  check(records.size() == 2 && records[0].first == 0 && records[0].second == 1 && records[1].first == 1 &&
            records[1].second == 7 && adv[0] && adv[1],
        "a multi-row commit records one entry per segment at row_off + n - 1 and runs the eager S replay");
  std::printf("[PASS] test_ds2_commit_records (records replaced each commit; one-row step skips the S replay)\n");
}

// ---- GDN route: the advanced state replaces the bound committed state per layer (ds2_gdn_route_state) ----
void test_ds2_gdn_route_state() {
  float bound0[1] = {0.f}, bound1[1] = {1.f}, advanced[1] = {2.f};
  ds2::DSpine2TargetView view;
  view.num_gdn = 2;
  view.gdn_S_readonly[0] = bound0;
  view.gdn_S_readonly[1] = bound1;
  q38::Qwen38DSpine2::DraftRoute route;
  route.gdn_S[0] = advanced;  // layer 0 advanced; layer 1 null (keeps the bound state)
  q38::ds2_gdn_route_state(view, route);
  check(view.gdn_S_readonly[0] == advanced && view.gdn_S_readonly[1] == bound1,
        "the route's advanced GDN state replaces the bound committed state per layer");
  std::printf("[PASS] test_ds2_gdn_route_state (advanced state per layer; null keeps bound)\n");
}

}  // namespace

// Lane 4: above 2,048 tokens each tapped QSA layer of the
// draft chain reads the blocks the target's own indexer selected for the last committed row plus
// the last local-window tokens; one draft's memory is bounded by that selection, never by the
// context length. At or below 2,048 tokens nothing changes (dense plans).

void test_ds2_sel_blocks_for_row() {
  const int taps = 3, rows_cap = 4;
  std::vector<int32_t> sel(static_cast<size_t>(taps) * rows_cap * krn::kQsaTopBlocks, -1);
  std::vector<int32_t> sel_n(static_cast<size_t>(taps) * rows_cap, 0);
  const std::vector<int32_t> b0 = {5, 9, 13}, b2 = {777};
  std::copy(b0.begin(), b0.end(), sel.data() + static_cast<size_t>(2) * krn::kQsaTopBlocks);  // tap 0, row 2
  std::copy(b2.begin(), b2.end(), sel.data() + static_cast<size_t>(2 * rows_cap + 2) * krn::kQsaTopBlocks);  // tap 2, row 2
  sel_n[2] = 3;
  sel_n[2 * rows_cap + 2] = 1;
  const auto lists = q38::ds2_sel_blocks_for_row(sel.data(), sel_n.data(), taps, rows_cap, 2);
  check(lists.size() == static_cast<size_t>(taps) && lists[0] == b0 && lists[1].empty() && lists[2] == b2,
        "the anchor row's selected blocks per tap (ascending, the kernel's own count; no count, no list)");
  const auto uncovered = q38::ds2_sel_blocks_for_row(sel.data(), sel_n.data(), taps, rows_cap, rows_cap);
  bool all_empty = true;
  for (const auto &v : uncovered) all_empty = all_empty && v.empty();
  check(all_empty, "a row the capture does not cover gives every tap no list (never an earlier step's selection)");
  const auto neg = q38::ds2_sel_blocks_for_row(sel.data(), sel_n.data(), taps, rows_cap, -1);
  all_empty = true;
  for (const auto &v : neg) all_empty = all_empty && v.empty();
  check(all_empty, "a negative row gives every tap no list");
  // A count no step wrote (staging at or below 2,048 tokens): no list, never a stale or huge read.
  sel_n[2] = -1;  // tap 0's count: one no step wrote
  const auto bad_neg = q38::ds2_sel_blocks_for_row(sel.data(), sel_n.data(), taps, rows_cap, 2);
  check(bad_neg[0].empty() && bad_neg[2] == b2,
        "a count of -1 gives that tap no list; the others still read their counts");
  sel_n[2] = 3;
  sel_n[2 * rows_cap + 2] = 100000;  // past kQsaTopBlocks: never read past the row's selection
  const auto bad_big = q38::ds2_sel_blocks_for_row(sel.data(), sel_n.data(), taps, rows_cap, 2);
  check(bad_big[0] == b0 && bad_big[1].empty() && bad_big[2].empty(),
        "a count of 100000 (> kQsaTopBlocks) gives that tap no list; the others still read their counts");
  std::printf("[PASS] test_ds2_sel_blocks_for_row (anchor row's per-tap lists; uncovered row / unwritten count: no list)\n");
}

void test_ds2_tap_plans_per_layer() {
  const ds2::DSpine2Config cfg = ds2::detect_dspine2_dir(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2").cfg;
  const int w_loc = cfg.qsa_local_window, bt = cfg.qsa_block_size;
  q38::Qwen38DSpine2::DraftRoute route;
  route.pos = 3000;  // above the dense threshold: sparse plans
  route.qsa_blocks = {{10, 20}, {100, 200}};
  const auto plans = q38::ds2_tap_plans(cfg, route, nullptr, 2);
  check(plans.size() == 2 && !plans[0].dense_mode && !plans[1].dense_mode,
        "above 2,048 tokens each tap gets a sparse plan");
  const auto has = [](const ds2::ClsmQsaPlan &p, int32_t t) {
    for (int32_t x : p.positions)
      if (x == t) return true;
    return false;
  };
  // Block b covers tokens 4b .. 4b+3; the tail is the last w_loc tokens (2488 .. 2999).
  check(has(plans[0], 10 * bt) && has(plans[0], 10 * bt + bt - 1) && has(plans[0], 20 * bt) &&
            has(plans[0], 3000 - w_loc) && has(plans[0], 2999),
        "tap 0's plan holds its selected blocks and the last local-window tokens");
  check(has(plans[1], 100 * bt) && has(plans[1], 200 * bt + bt - 1) && has(plans[1], 2999) && !has(plans[1], 10 * bt),
        "tap 1's plan holds ITS selected blocks -- not tap 0's -- and the tail");
  check(plans[0].positions != plans[1].positions, "taps with different selections get different plans");
  // The caller's built plans ride into the pass unchanged (one build per tap, never two).
  const auto pre = q38::ds2_tap_plans(cfg, route, nullptr, 2);
  const auto built = q38::ds2_tap_plans(cfg, route, &pre, 2);
  check(built[0].positions == pre[0].positions && built[1].positions == pre[1].positions,
        "the built plans ride into the pass unchanged");
  // At or below 2,048 tokens: dense, the block lists ignored (nothing changes there).
  q38::Qwen38DSpine2::DraftRoute dense;
  dense.pos = 1000;
  dense.qsa_blocks = {{10, 20}, {100, 200}};
  const auto dp = q38::ds2_tap_plans(cfg, dense, nullptr, 2);
  check(dp[0].dense_mode && dp[0].positions.front() == 0 && dp[0].positions.back() == 999 &&
            dp[0].positions == dp[1].positions,
        "at or below 2,048 tokens the plan is dense (0 .. pos - 1) and ignores the lists");
  // 2,049 .. 2,051: still only 512 complete blocks (all selected), so the plan stays dense rather
  // than falling back to the last local-window tokens.
  q38::Qwen38DSpine2::DraftRoute edge;
  edge.pos = 2050;
  const auto ep = q38::ds2_tap_plans(cfg, edge, nullptr, 2);
  check(ep[0].dense_mode && ep[0].positions.size() == 2050 && ep[0].positions.front() == 0 &&
            ep[0].positions.back() == 2049 && ep[0].positions == ep[1].positions,
        "at 2,050 tokens with no lists the plan is dense over every position");
  // 2,052: 513 complete blocks -- the selection bites; sparse plan = selected blocks + last 512.
  q38::Qwen38DSpine2::DraftRoute over;
  over.pos = 2052;
  over.qsa_blocks = {{10, 20}};
  const auto op = q38::ds2_tap_plans(cfg, over, nullptr, 1);
  check(!op[0].dense_mode && has(op[0], 10 * bt) && has(op[0], 20 * bt + bt - 1) && has(op[0], 2052 - w_loc) &&
            has(op[0], 2051) && op[0].positions.front() == 10 * bt,
        "at 2,052 tokens with lists the plan holds the selected blocks plus the last 512 tokens");
  std::printf("[PASS] test_ds2_tap_plans_per_layer (per-tap selections differ; dense at or below 2,051; sparse from 2,052)\n");
}

void test_ds2_translate_packs_selection() {
  // A 100,000-token context: the translation's scratch stays within the SELECTION's size (the
  // plan's positions: the selected blocks plus the last local-window tokens) and flat row j
  // holds positions[j] -- one draft's memory is bounded by the selection, never the context.
  const ds2::DSpine2Config cfg = ds2::detect_dspine2_dir(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2").cfg;
  const int hkv = cfg.num_kv_heads, hd = cfg.head_dim;  // the shipped contract: 2 x 256
  const int pt = 64;
  const size_t kpb = static_cast<size_t>(hkv) * pt * hd;  // int8: one byte per element
  const size_t kpf = static_cast<size_t>(hkv) * pt;       // one fp32 scale per (token, kv head)
  const int32_t ctx = 100000;
  const int slot_pages = (ctx + pt - 1) / pt;  // 1563 logical pages
  std::vector<int32_t> blocks;
  for (int b = 100; b < 200; ++b) blocks.push_back(b);  // tokens 400 .. 799
  const ds2::ClsmQsaPlan plan =
      ds2::build_clsm_qsa_plan(ctx, blocks, 0, 1, false, 2048, cfg.qsa_local_window, cfg.qsa_block_size);
  const size_t rows = plan.positions.size();  // 100 blocks x 4 tokens + the last 512 = 912
  check(rows == static_cast<size_t>(100 * cfg.qsa_block_size + cfg.qsa_local_window) && rows <= 2560,
        "the selection's plan holds the selected blocks plus the last local-window tokens");
  CheckedCard card(cfg);
  int32_t *table = card.add<int32_t>("the page table", static_cast<size_t>(slot_pages));
  for (int i = 0; i < slot_pages; ++i) table[i] = 0;  // every logical page reads physical page 0
  uint8_t *kpool = card.add<uint8_t>("the K pool", kpb);
  uint8_t *vpool = card.add<uint8_t>("the V pool", kpb);
  float *ks = card.add<float>("the K scales", kpf);
  float *vs = card.add<float>("the V scales", kpf);
  for (size_t i = 0; i < kpf; ++i) {
    ks[i] = 1.5f;
    vs[i] = 2.5f;
  }
  for (size_t i = 0; i < kpb; ++i) kpool[i] = static_cast<uint8_t>(static_cast<int8_t>(i * 7 + 3));
  for (size_t i = 0; i < kpb; ++i) vpool[i] = static_cast<uint8_t>(static_cast<int8_t>(i * 5 + 11));
  q38::Qwen38DSpine2::ServerQsaLayout q;
  q.present = true;
  q.kv = static_cast<int>(krn::QsaKv::i8);
  q.hkv = hkv;
  q.head_dim = hd;
  q.page_tokens = pt;
  q.slot_pages = slot_pages;
  q.pool_pages = 1;
  q.pages = table;
  for (auto &p : q.ks) p = ks;
  for (auto &p : q.vs) p = vs;
  q.k_page_bytes = kpb;
  q.v_page_bytes = kpb;
  q.k_page_floats = kpf;
  q.v_page_floats = kpf;
  // A counting allocator: the old contract allocated (max position + 1) rows per buffer (~100 MB
  // at this context); the packed contract allocates exactly the selection's rows per buffer.
  std::vector<uint8_t> arena(256 * 1024 * 1024);
  size_t off = 0, alloc_total = 0;
  q38::ChainOps ops;
  ops.alloc = [&](size_t n) -> void * {
    alloc_total += n;
    void *p = arena.data() + off;
    off += (n + 63) & ~static_cast<size_t>(63);
    return p;
  };
  ops.release = [](void *) {};
  // The translation copies the page table, each named page, and the flat rows back through ops.copy;
  // every buffer here is host memory (the arena, the pools, the page table), so a plain memcpy moves them.
  ops.copy = [](void *dst, const void *src, size_t bytes) { std::memcpy(dst, src, bytes); };
  void *a = nullptr, *b = nullptr;
  q38::translate_paged_qsa_kv(ops, q, 0, 0, plan.positions, kpool, vpool, a, b);
  const size_t row_bytes = static_cast<size_t>(hkv) * hd * sizeof(bf16);
  check(alloc_total == 2 * rows * row_bytes,
        "the translation's scratch is the selection's rows, not the context's (100,000-token context)");
  std::vector<bf16> fk(rows * hkv * hd), fv(rows * hkv * hd);
  ops.copy(fk.data(), a, fk.size() * sizeof(bf16));
  ops.copy(fv.data(), b, fv.size() * sizeof(bf16));
  size_t bad = 0;
  for (size_t j = 0; j < plan.positions.size(); ++j) {
    const int32_t p = plan.positions[j];
    const int32_t tok = p % pt;
    for (int kh = 0; kh < hkv; ++kh)
      for (int d = 0; d < hd; ++d) {
        const size_t co = static_cast<size_t>(kh) * pt * hd + static_cast<size_t>(tok) * hd + d;  // phys 0
        const size_t so = static_cast<size_t>(kh) * pt + tok;
        const size_t fo = (j * static_cast<size_t>(hkv) + kh) * hd + d;
        if (fk[fo] != bf16(static_cast<float>((int8_t)kpool[co]) * ks[so])) ++bad;
        if (fv[fo] != bf16(static_cast<float>((int8_t)vpool[co]) * vs[so])) ++bad;
      }
  }
  check(bad == 0, "flat row j holds positions[j]'s dequantised rows (packed, 100,000-token context)");
  std::printf("[PASS] test_ds2_translate_packs_selection (selection-bounded scratch at a 100,000-token context)\n");
}

int main(int argc, char **argv) {
  if (argc >= 3 && std::string(argv[1]) == "--verify-pack") {
    return verify_converted_pack_dir(argv[2]);
  }
  test_config_autodetect_and_vram();
  test_upstream_nested_config_schema();
  test_qwen4_dspine2_supplied_contract();
  test_dspine2_contract_rejections();
  test_dspine2_loader_upstream_plan();
  test_dspine2_loader_converted_pack();
  test_dspine2_loader_rejections();
  test_dspine2_loader_fp8_policy();
  test_muse_dspine_v1_contract();
  test_clsm_qsa_plan_tp4_and_math();
  test_clsm_gdn_wy7_ring_snapshot_and_eager();
  test_sdcb_bridge_and_rollback();
  test_coupled_gumbel_and_tail_innov();
  test_dspine2_loader_happy();
  test_dspine2_loader_failures();
  test_sdcb_qsp_parity_fp64_recompute();
  test_dspine2_chain_host_parity();
  test_draft_chain_stays_inside_its_buffers();
  test_target_strides_cover_the_gdn_reader();
  test_dspine2_slot_view_selects_slot_state();
  test_dspine2_server_qsa_translation();
  test_dspine2_server_qsa_per_tap_scales();
  test_dspine2_gdn_state_replay();
  test_ds2_prefill_chunk_keeps();
  test_ds2_prefill_chunk_slots();
  test_ds2_prefill_route();
  test_ds2_commit_records();
  test_ds2_gdn_route_state();
  test_ds2_sel_blocks_for_row();
  test_ds2_tap_plans_per_layer();
  test_ds2_translate_packs_selection();
  test_causal_tail_host_reference();
  test_gdn_boundary_commit_parity();
  test_full_block_acceptance();
  test_optional_real_pack();
  std::printf("dspine2_host: ALL CHECKS PASS\n");
  return 0;
}
