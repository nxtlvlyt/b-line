// B-Line v1.5.7 · Qwen4 DSpine2 device gate: the ESIMD kernel family against the host references
// (clsm_reader.hpp / sdcb_bridge.hpp / target_adapter.hpp) and the Qwen38DSpine2 adapter lifecycle on a real card.
//
// Conventions (mirroring tests/test_dflash.cpp):
//   * SKIP convention: no visible card -> print an explicit SKIP line and return 77 (ctest SKIP_RETURN_CODE 77).
//     The CPU-only dspine2-host gate ALWAYS carries the reference parity; this gate never masks it.
//   * Deterministic inputs: std::mt19937 with fixed seeds, fixed base positions / gumbel keys.
//   * Explicit tolerances (per gate):
//       - fp32 output paths (QSA out, GDN conv/wy7/replay state, SDCB probs/e_in/aux/writeback, tail norms/attn):
//         scaled = max |dev - ref| / max(|ref|, row rms) <= 1e-4, and <= 0.1 % of elements outside that bound.
//         Rationale: esimd::exp/rsqrt are a few ulps; reduction orders differ from the scalar reference; bf16 SHARED
//         weights/caches are bit-identical on both sides (the host reference consumes the bf16-rounded values as fp32).
//       - sampling (tail_cand_coupled_sample): top-4 ids exact; scores |dev - ref| <= 1e-5 absolute (gumbel log ulp).
//       - determinism: every stochastic gate runs twice; outputs must be bit-identical.
//   * Spine/writeback parity: sdcb_hop_ref derives its spine inputs from sp_x = sp_in @ e_in and adds an sp_x residual
//     (sp_o @ att + sp_x) that the fused spine kernel does NOT carry (aux = g*acc + (1-g)*prev). With sp_in = 0 the
//     reference's spine inputs collapse to zero, so the scoring half (gather/softmax/expected-embedding) is checked
//     against sdcb_hop_ref directly, while the spine + writeback kernels are checked against a host mirror of their
//     own contract (the mirror reproduces the reference attention/gating formulas; the host fp64-recompute test in
//     test_dspine2_host.cpp ties the reference to an independent double-precision recomputation).
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <map>
#include <unordered_set>
#include <vector>

#include "xenithium/arch/common/dspine2/clsm_reader.hpp"
#include "xenithium/arch/common/dspine2/engine.hpp"
#include "xenithium/arch/common/dspine2/sdcb_bridge.hpp"
#include "xenithium/arch/common/dspine2/target_adapter.hpp"
#include "xenithium/arch/qwen38/dspine2.hpp"
#include "xenithium/arch/qwen38/dspine2_chain.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/drafter/dspine2.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/gumbel.hpp"
#include "dspine2_chain_fixture.hpp"

namespace {

namespace ds2 = xenithium::arch::dspine2;
namespace kq = xenithium::kernels::dspine2;
namespace qa = xenithium::arch::qwen38;
namespace cr = xenithium::arch::dspine2::chain_ref;
namespace dsl = xenithium::arch::qwen38::dspine2_loader;

using bf16 = sycl::ext::oneapi::bfloat16;
using MK = xenithium::l0::MemKind;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// ---- comparison convention (fp32): scaled bound + off-count, per tests/test_dflash.cpp ----
struct Cmp {
  size_t n = 0, off = 0;
  double scaled = 0;
};
Cmp compare_f32(const float *a, const std::vector<float> &b, size_t row_len) {
  Cmp c;
  c.n = b.size();
  for (size_t r0 = 0; r0 < b.size(); r0 += row_len) {
    double ss = 0;
    for (size_t i = r0; i < std::min(b.size(), r0 + row_len); ++i) ss += std::pow(b[i], 2);
    const double rms = std::sqrt(ss / static_cast<double>(row_len));
    for (size_t i = r0; i < std::min(b.size(), r0 + row_len); ++i) {
      const double y = b[i];
      const double d = std::fabs(static_cast<double>(a[i]) - y);
      c.off += d > 1e-4 * std::max({std::fabs(y), rms, 1e-30});
      c.scaled = std::max(c.scaled, d / std::max({std::fabs(y), rms, 1e-30}));
    }
  }
  return c;
}
std::string text(const Cmp &c) {
  char b[192];
  std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms), %zu / %zu off-bound (%.3f %%)", c.scaled, c.off, c.n,
                100.0 * static_cast<double>(c.off) / std::max<size_t>(1, c.n));
  return b;
}
bool ok_bound(const Cmp &c) { return c.scaled <= 1e-4 && c.off * 100 <= c.n; }

std::vector<float> rnd_f32(size_t n, unsigned seed, float sd) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<float> v(n);
  for (auto &x : v) x = nd(rng);
  return v;
}
// The bf16-rounded value of an fp32 tensor, as fp32: what the DEVICE sees through a bf16 shared weight/cache.
std::vector<float> bf16_round(const std::vector<float> &v) {
  std::vector<float> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = ds2::bf16_bits_to_f32(ds2::f32_to_bf16_bits(v[i]));
  return r;
}
std::vector<uint16_t> f32_to_bf16_bits_vec(const std::vector<float> &v) {
  std::vector<uint16_t> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = ds2::f32_to_bf16_bits(v[i]);
  return r;
}

template <typename T>
T *up(xenithium::Device &dev, const std::vector<T> &h) {
  T *d = dev.alloc<T>(std::max<size_t>(h.size(), 1024), MK::Device);
  dev.compute().memcpy(d, h.data(), h.size() * sizeof(T)).wait();
  return d;
}
template <typename T>
std::vector<T> down(xenithium::Device &dev, const T *d, size_t n) {
  std::vector<T> h(n);
  dev.compute().memcpy(h.data(), d, n * sizeof(T)).wait();
  return h;
}
// bf16 buffers: allocate uint16_t (identical 2-byte layout) and hand the kernel a bf16* view.
kq::bf16 *up_bf16(xenithium::Device &dev, const std::vector<uint16_t> &bits) {
  uint16_t *d = dev.alloc<uint16_t>(std::max<size_t>(bits.size(), 1024), MK::Device);
  dev.compute().memcpy(d, bits.data(), bits.size() * sizeof(uint16_t)).wait();
  return reinterpret_cast<kq::bf16 *>(d);
}

bool throws_with(const std::function<void()> &fn, const std::string &needle, const std::string &what) {
  try {
    fn();
  } catch (const std::exception &e) {
    const std::string w = e.what();
    expect(w.find(needle) != std::string::npos, what + ": threw \"" + w + "\" (want \"" + needle + "\")");
    return true;
  }
  expect(false, what + ": did NOT throw (wanted \"" + needle + "\")");
  return false;
}

// ---- 1. CLSM QSA q/k prep: Gemma(1+w) RMSNorm + NeoX RoPE table ----
// Bound: scaled <= 1e-4, <= 0.1 % off. fp32 path (norm + rope are pure fp32 on both sides).
void test_qkv_prep(xenithium::Device &dev) {
  const int M = 8, qh = 16, kvh = 2, hd = 256;
  const int32_t base_pos = 4000;
  const float theta = 1e7f, eps = 1e-6f;
  auto q_in = rnd_f32(static_cast<size_t>(M) * qh * hd, 101u, 1.f);
  auto k_in = rnd_f32(static_cast<size_t>(M) * kvh * hd, 102u, 1.f);
  auto qw = rnd_f32(hd, 103u, 0.5f);
  auto kw = rnd_f32(hd, 104u, 0.5f);
  // RoPE table: the kernel indexes rope_cos_sin by ABSOLUTE position -- the entry for pos p lives at p*head_dim
  // (cos in [0, hd/2), sin in [hd/2, hd); inv_freq = theta^(-2i/hd) in double). Size to (base_pos+M)*hd and fill the
  // rows the kernel reads (base_pos..base_pos+M-1); earlier rows are never touched. Bitwise-matches the
  // apply_neox_rope_f32 host reference (same double cos/sin -> float).
  const int half = hd / 2;
  std::vector<float> table(static_cast<size_t>(base_pos + M) * hd, 0.f);
  for (int r = 0; r < M; ++r) {
    const double pos = static_cast<double>(base_pos + r);
    for (int i = 0; i < half; ++i) {
      const double inv = std::pow(static_cast<double>(theta), -2.0 * i / static_cast<double>(hd));
      const double ang = pos * inv;
      table[static_cast<size_t>(base_pos + r) * hd + i] = static_cast<float>(std::cos(ang));
      table[static_cast<size_t>(base_pos + r) * hd + half + i] = static_cast<float>(std::sin(ang));
    }
  }
  auto *d_q = up(dev, q_in), *d_k = up(dev, k_in), *d_qw = up(dev, qw), *d_kw = up(dev, kw), *d_tab = up(dev, table);
  auto *d_qo = dev.alloc<float>(static_cast<size_t>(M) * qh * hd, MK::Device);
  auto *d_ko = dev.alloc<float>(static_cast<size_t>(M) * kvh * hd, MK::Device);
  kq::clsm_qsa_qkv_prep(dev.compute(), d_q, d_k, d_qw, d_kw, d_tab, d_qo, d_ko, M, qh, kvh, hd, base_pos, eps).wait();
  const auto gq = down(dev, d_qo, q_in.size());
  const auto gk = down(dev, d_ko, k_in.size());

  // Host reference: Gemma(1+w) RMSNorm then NeoX rope, per (row, head).
  std::vector<float> rq(q_in.size()), rk(k_in.size()), tmp(hd);
  for (int r = 0; r < M; ++r) {
    for (int h = 0; h < qh; ++h) {
      const float *src = q_in.data() + static_cast<size_t>(r) * qh * hd + static_cast<size_t>(h) * hd;
      ds2::gemma_rmsnorm_1pw(src, qw.data(), hd, eps, tmp.data());
      ds2::apply_neox_rope_f32(tmp.data(), hd, base_pos + r, theta);
      std::copy(tmp.begin(), tmp.end(), rq.begin() + static_cast<size_t>(r) * qh * hd + static_cast<size_t>(h) * hd);
    }
    for (int h = 0; h < kvh; ++h) {
      const float *src = k_in.data() + static_cast<size_t>(r) * kvh * hd + static_cast<size_t>(h) * hd;
      ds2::gemma_rmsnorm_1pw(src, kw.data(), hd, eps, tmp.data());
      ds2::apply_neox_rope_f32(tmp.data(), hd, base_pos + r, theta);
      std::copy(tmp.begin(), tmp.end(), rk.begin() + static_cast<size_t>(r) * kvh * hd + static_cast<size_t>(h) * hd);
    }
  }
  const Cmp cq = compare_f32(gq.data(), rq, hd), ck = compare_f32(gk.data(), rk, hd);
  expect(ok_bound(cq), "clsm_qsa_qkv_prep q_out parity vs Gemma(1+w)+NeoX reference: " + text(cq));
  expect(ok_bound(ck), "clsm_qsa_qkv_prep k_out parity vs Gemma(1+w)+NeoX reference: " + text(ck));
  // Malformed shape: head_dim not a multiple of 32 -> named rejection, no launch.
  throws_with([&] {
    std::vector<float> bad(16, 0.f);
    kq::clsm_qsa_qkv_prep(dev.compute(), d_q, d_k, d_qw, d_kw, d_tab, d_qo, d_ko, 1, 1, 1, 47, 0, eps).wait();
  }, "dspine2", "clsm_qsa_qkv_prep rejects head_dim 47 (!= % 32)");
  dev.release(d_q); dev.release(d_k); dev.release(d_qw); dev.release(d_kw); dev.release(d_tab);
  dev.release(d_qo); dev.release(d_ko);
}

// ---- 2. CLSM QSA sparse selection: split-K indirect gather + blk7 combine/sink/gate vs clsm_qsa_attend_ref ----
// Bound: scaled <= 1e-4, <= 0.1 % off. bf16 SHARED target caches: the reference consumes the bf16-rounded values.
void run_qsa_variant(xenithium::Device &dev, int card, int cards, bool split_by_tokens, int num_splits,
                     const std::string &label) {
  const int M = 8, qh = 16, kvh = 2, hd = 256;
  const int32_t base_pos = 100;
  const float theta = 1e7f, eps = 1e-6f;
  const int context_len = 3000;  // sparse (> dense_threshold 2048)
  // 48 deterministic selected blocks (block_toks=4 -> valid block indices 0..749).
  std::vector<int32_t> sel_blocks;
  {
    std::mt19937 rng(201u);
    std::unordered_set<int> seen;
    while (static_cast<int>(sel_blocks.size()) < 48) {
      const int b = static_cast<int>(rng() % 740u);
      if (seen.insert(b).second) sel_blocks.push_back(b);
    }
    std::sort(sel_blocks.begin(), sel_blocks.end());
  }
  const auto plan = ds2::build_clsm_qsa_plan(context_len, sel_blocks, card, cards, split_by_tokens);
  // Card-filtering invariant: every position the plan keeps belongs to this card.
  bool card_ok = true;
  for (int p : plan.positions)
    if (p % cards != card) card_ok = false;
  expect(card_ok, "build_clsm_qsa_plan card filter [" + label + "]: all " + std::to_string(plan.positions.size()) +
                      " positions owned by card " + std::to_string(card));

  auto q_in = rnd_f32(static_cast<size_t>(M) * qh * hd, 211u, 1.f);
  auto k_blk_in = rnd_f32(static_cast<size_t>(M) * kvh * hd, 212u, 1.f);
  auto v_blk = rnd_f32(static_cast<size_t>(M) * kvh * hd, 213u, 1.f);
  auto qw = rnd_f32(hd, 214u, 0.5f);
  auto kw = rnd_f32(hd, 215u, 0.5f);
  auto sink = rnd_f32(qh, 216u, 1.f);
  // Target shared KV caches: bf16 shared. The reference sees the bf16-rounded values as fp32 (already RoPE'd/normed
  // in the target QsaCache contract, so splitk reads them raw).
  const size_t cache_n = static_cast<size_t>(context_len) * kvh * hd;
  auto k_tgt32 = rnd_f32(cache_n, 217u, 1.f);
  auto v_tgt32 = rnd_f32(cache_n, 218u, 1.f);
  auto k_tgt_bits = f32_to_bf16_bits_vec(k_tgt32);
  auto v_tgt_bits = f32_to_bf16_bits_vec(v_tgt32);
  const auto k_tgt_ref = bf16_round(k_tgt32);
  const auto v_tgt_ref = bf16_round(v_tgt32);

  // RoPE table for q_in / block K at base_pos: the kernel indexes rope_cos_sin by ABSOLUTE position (the entry for
  // pos p at p*head_dim); size to (base_pos+M)*hd and fill the rows the kernel reads. The reference ropes internally.
  const int half = hd / 2;
  std::vector<float> table(static_cast<size_t>(base_pos + M) * hd, 0.f);
  for (int r = 0; r < M; ++r) {
    const double pos = static_cast<double>(base_pos + r);
    for (int i = 0; i < half; ++i) {
      const double inv = std::pow(static_cast<double>(theta), -2.0 * i / static_cast<double>(hd));
      const double ang = pos * inv;
      table[static_cast<size_t>(base_pos + r) * hd + i] = static_cast<float>(std::cos(ang));
      table[static_cast<size_t>(base_pos + r) * hd + half + i] = static_cast<float>(std::sin(ang));
    }
  }
  auto *d_q = up(dev, q_in), *d_kb = up(dev, k_blk_in), *d_qw = up(dev, qw), *d_kw = up(dev, kw);
  auto *d_tab = up(dev, table);
  auto *d_kt = up_bf16(dev, k_tgt_bits), *d_vt = up_bf16(dev, v_tgt_bits);
  auto *d_pos = up(dev, plan.positions);
  auto *d_vb = up(dev, v_blk), *d_sink = up(dev, sink);
  auto *d_qrot = dev.alloc<float>(static_cast<size_t>(M) * qh * hd, MK::Device);
  auto *d_krot = dev.alloc<float>(static_cast<size_t>(M) * kvh * hd, MK::Device);
  kq::clsm_qsa_qkv_prep(dev.compute(), d_q, d_kb, d_qw, d_kw, d_tab, d_qrot, d_krot, M, qh, kvh, hd, base_pos, eps)
      .wait();

  const int num_pos = static_cast<int>(plan.positions.size());
  auto *d_part = dev.alloc<float>(static_cast<size_t>(M) * qh * num_splits * hd, MK::Device);
  auto *d_lse = dev.alloc<float>(static_cast<size_t>(M) * qh * num_splits, MK::Device);
  kq::clsm_qsa_splitk_indirect(dev.compute(), d_qrot, d_kt, d_vt, d_pos, d_part, d_lse, M, num_pos, qh, kvh, hd,
                               num_splits)
      .wait();
  auto *d_out = dev.alloc<float>(static_cast<size_t>(M) * qh * hd, MK::Device);
  kq::clsm_qsa_combine_blk7_sink_gate(dev.compute(), d_qrot, d_krot, d_vb, d_part, d_lse, d_sink, nullptr, d_out, M,
                                      qh, kvh, hd, num_splits)
      .wait();
  const auto gout = down(dev, d_out, q_in.size());

  // Host reference: clsm_qsa_attend_ref (norms + ropes block K internally, scores plan positions + causal block + sink).
  const auto ref = ds2::clsm_qsa_attend_ref(M, qh, kvh, hd, base_pos, theta, eps, plan, q_in.data(), k_blk_in.data(),
                                            v_blk.data(), k_tgt_ref.data(), v_tgt_ref.data(), qw.data(), kw.data(),
                                            sink.data());
  const Cmp c = compare_f32(gout.data(), ref.out, hd);
  expect(ok_bound(c), "clsm_qsa splitk+combine parity vs clsm_qsa_attend_ref [" + label + ", splits=" +
                          std::to_string(num_splits) + "]: " + text(c));

  dev.release(d_q); dev.release(d_kb); dev.release(d_qw); dev.release(d_kw); dev.release(d_tab); dev.release(d_kt);
  dev.release(d_vt); dev.release(d_pos); dev.release(d_vb); dev.release(d_sink); dev.release(d_qrot);
  dev.release(d_krot); dev.release(d_part); dev.release(d_lse); dev.release(d_out);
}

void test_qsa_select(xenithium::Device &dev) {
  run_qsa_variant(dev, 0, 1, false, 1, "TP1 card0");
  run_qsa_variant(dev, 0, 1, false, 2, "TP1 card0");
  run_qsa_variant(dev, 1, 4, true, 1, "TP4 card1 tokens-split");
  // Malformed rows: the combine kernel is capped at one 8-row block.
  throws_with([&] {
    std::vector<float> z(64, 0.f);
    kq::clsm_qsa_combine_blk7_sink_gate(dev.compute(), z.data(), z.data(), z.data(), z.data(), z.data(), nullptr,
                                        nullptr, z.data(), 9, 1, 1, 16, 1)
        .wait();
  }, "rows must be 1..8", "clsm_qsa_combine rejects rows=9");
}

// ---- ds2_copy_selection: the captures move one selection table's rows with df_copy_cols; the row
// offsets must ride the int32 pointers -- a cast-first offset halves them and reads the wrong rows
// (the empty first draft's list). Always runs: no pack, no weights. ----
void test_ds2_copy_selection(xenithium::Device &dev) {
  const int TB = 512;  // kernels::kQsaTopBlocks: the ids' per-row width
  const int T = 600;   // rows, each encoding its row number in its ids and its count
  std::vector<int32_t> sel(static_cast<size_t>(T) * TB), seln(T);
  for (int r = 0; r < T; ++r) {
    for (int c = 0; c < TB; ++c) sel[static_cast<size_t>(r) * TB + c] = r * 1000 + c;
    seln[static_cast<size_t>(r)] = r;
  }
  auto *d_sel = up(dev, sel), *d_seln = up(dev, seln);
  auto *d_id1 = dev.alloc<int32_t>(TB, MK::Device), *d_n1 = dev.alloc<int32_t>(1, MK::Device);
  auto *d_id8 = dev.alloc<int32_t>(8 * TB, MK::Device), *d_n8 = dev.alloc<int32_t>(8, MK::Device);
  // One even and one odd row above 300: dst row 0 must hold exactly that source row.
  for (int row0 : {302, 303}) {
    qa::ds2_copy_selection(dev.compute(), d_sel, d_seln, row0, 1, d_id1, d_n1);
    const auto got = down(dev, d_id1, TB), gotn = down(dev, d_n1, 1);
    bool ok = gotn[0] == row0;
    for (int c = 0; c < TB && ok; ++c) ok = got[static_cast<size_t>(c)] == row0 * 1000 + c;
    expect(ok, "ds2_copy_selection copies row " + std::to_string(row0) + " whole (ids and count encode the row)");
  }
  // A block of 8 rows: dst row r must hold source row 500 + r, ids and counts.
  qa::ds2_copy_selection(dev.compute(), d_sel, d_seln, 500, 8, d_id8, d_n8);
  const auto got8 = down(dev, d_id8, 8 * TB), gotn8 = down(dev, d_n8, 8);
  bool ok8 = true;
  for (int r = 0; r < 8 && ok8; ++r) {
    ok8 = gotn8[static_cast<size_t>(r)] == 500 + r;
    for (int c = 0; c < TB && ok8; ++c) ok8 = got8[static_cast<size_t>(r) * TB + c] == (500 + r) * 1000 + c;
  }
  expect(ok8, "ds2_copy_selection copies a block of 8 rows (from row 500) whole, ids and counts");
  dev.release(d_sel); dev.release(d_seln); dev.release(d_id1); dev.release(d_n1); dev.release(d_id8); dev.release(d_n8);
}

// ---- 3. CLSM GDN: 4-tap masked conv, in-block WY7 + gated RMS norm, accepted-row replay commit ----
// Bounds: conv/wy7 scaled <= 1e-4, <= 0.1 % off; replay state scaled <= 1e-4 (accumulate over <= 3 steps),
// accept_rows == 0 bit-identical; S_readonly never mutated (bit-identical).
void test_gdn_kernels(xenithium::Device &dev) {
  // -- conv4: rows=8, C=128, boundary taps bf16-shared --
  {
    const int M = 8, C = 128;
    auto bnd32 = rnd_f32(3 * C, 301u, 1.f);
    auto x_blk = rnd_f32(M * C, 302u, 1.f);
    auto conv_w = rnd_f32(4 * C, 303u, 0.5f);  // tap-major, oldest-first
    const auto bnd_ref = bf16_round(bnd32);
    auto bnd_bits = f32_to_bf16_bits_vec(bnd32);
    for (int bnd_valid : {0, 2, 3}) {
      auto *d_bnd = up_bf16(dev, bnd_bits);
      auto *d_x = up(dev, x_blk), *d_w = up(dev, conv_w);
      auto *d_y = dev.alloc<float>(M * C, MK::Device);
      kq::clsm_gdn_conv4_prep(dev.compute(), d_bnd, bnd_valid, d_x, d_w, d_y, M, C).wait();
      const auto g = down(dev, d_y, M * C);
      std::vector<float> ref(M * C);
      ds2::gdn_conv4_masked_ref(M, C, bnd_ref.data(), bnd_valid, x_blk.data(), conv_w.data(), ref.data());
      const Cmp c = compare_f32(g.data(), ref, C);
      expect(ok_bound(c), "clsm_gdn_conv4_prep parity vs masked reference (bnd_valid=" + std::to_string(bnd_valid) +
                              "): " + text(c));
      dev.release(d_bnd); dev.release(d_x); dev.release(d_w); dev.release(d_y);
    }
    throws_with([&] {
      std::vector<float> z(16, 0.f);
      kq::clsm_gdn_conv4_prep(dev.compute(), nullptr, 0, z.data(), z.data(), z.data(), 1, 47).wait();
    }, "dspine2", "clsm_gdn_conv4_prep rejects channels=47 (!= % 16)");
  }
  // -- wy7 + gated RMS norm: rows=4, vh=2, kh=1, hd=128 --
  {
    const int M = 4, vh = 2, kh = 1, hd = 128;
    const float eps = 1e-6f;
    auto S32 = rnd_f32(static_cast<size_t>(vh) * hd * hd, 311u, 0.5f);
    auto q_blk = rnd_f32(M * kh * hd, 312u, 1.f);
    auto k_blk = rnd_f32(M * kh * hd, 313u, 1.f);
    auto v_blk = rnd_f32(M * vh * hd, 314u, 1.f);
    auto z_blk = rnd_f32(M * vh * hd, 315u, 1.f);
    auto g_blk = rnd_f32(M * vh, 316u, 0.3f);
    auto beta_blk = rnd_f32(M * vh, 317u, 0.3f);
    auto norm_w = rnd_f32(hd, 318u, 0.5f);
    auto *d_S = up(dev, S32), *d_q = up(dev, q_blk), *d_k = up(dev, k_blk), *d_v = up(dev, v_blk),
         *d_z = up(dev, z_blk), *d_g = up(dev, g_blk), *d_beta = up(dev, beta_blk), *d_w = up(dev, norm_w);
    auto *d_out = dev.alloc<float>(M * vh * hd, MK::Device);
    // The wave5 gdn-kernel-fix caps the work-group at kMaxWg (each lane strides over the head_dim rows it
    // owns), so this parity check RUNS on this device. A work-group failure here is a regression of that fix
    // and fails the gate -- the prominent SKIP written for the unfixed defect is gone: a fixed kernel must not
    // skip silently. The reject checks below throw on validation BEFORE the launch, so they still run.
    kq::clsm_gdn_state_wy7_norm(dev.compute(), d_S, d_q, d_k, d_v, d_g, d_beta, d_w, d_z, d_out, M, vh, kh, hd, eps)
        .wait();
    {
    const auto g = down(dev, d_out, M * vh * hd);
    const auto gS = down(dev, d_S, S32.size());

    // Host reference per v-head: exact chunked WY7 in-block, then per-row RMS norm + sigmoid gate.
    std::vector<float> ref(M * vh * hd, 0.f), o_h(M * hd), q_h(M * hd), k_h(M * hd), v_h(M * hd), gh(M), bh(M);
    for (int h = 0; h < vh; ++h) {
      for (int r = 0; r < M; ++r) {
        std::copy(q_blk.begin() + static_cast<size_t>(r) * kh * hd,
                  q_blk.begin() + static_cast<size_t>(r) * kh * hd + hd, q_h.begin() + static_cast<size_t>(r) * hd);
        std::copy(k_blk.begin() + static_cast<size_t>(r) * kh * hd,
                  k_blk.begin() + static_cast<size_t>(r) * kh * hd + hd, k_h.begin() + static_cast<size_t>(r) * hd);
        std::copy(v_blk.begin() + static_cast<size_t>(r) * vh * hd + static_cast<size_t>(h) * hd,
                  v_blk.begin() + static_cast<size_t>(r) * vh * hd + static_cast<size_t>(h) * hd + hd,
                  v_h.begin() + static_cast<size_t>(r) * hd);
        gh[r] = g_blk[static_cast<size_t>(r) * vh + h];
        bh[r] = beta_blk[static_cast<size_t>(r) * vh + h];
      }
      ds2::clsm_gdn_inblock_wy_ref(M, hd, hd, S32.data() + static_cast<size_t>(h) * hd * hd, q_h.data(), k_h.data(),
                                   v_h.data(), gh.data(), bh.data(), o_h.data());
      for (int r = 0; r < M; ++r) {
        float ss = 0.f;
        for (int d = 0; d < hd; ++d) ss += o_h[static_cast<size_t>(r) * hd + d] * o_h[static_cast<size_t>(r) * hd + d];
        const float inv = 1.f / std::sqrt(ss / static_cast<float>(hd) + eps);
        for (int d = 0; d < hd; ++d) {
          const float gate =
              1.f / (1.f + std::exp(-z_blk[static_cast<size_t>(r) * vh * hd + static_cast<size_t>(h) * hd + d]));
          ref[static_cast<size_t>(r) * vh * hd + static_cast<size_t>(h) * hd + d] =
              o_h[static_cast<size_t>(r) * hd + d] * inv * norm_w[d] * gate;
        }
      }
    }
    const Cmp c = compare_f32(g.data(), ref, hd);
    expect(ok_bound(c), "clsm_gdn_state_wy7_norm parity vs in-block WY7 + gated RMS reference: " + text(c));
    // S_readonly NEVER mutated: bit-identical.
    expect(gS == S32, "clsm_gdn_state_wy7_norm leaves S_readonly bit-identical");
    }
    throws_with([&] {
      std::vector<float> z(128 * 128, 0.f), zz(64, 0.f);
      kq::clsm_gdn_state_wy7_norm(dev.compute(), z.data(), zz.data(), zz.data(), zz.data(), zz.data(), zz.data(),
                                  zz.data(), zz.data(), zz.data(), 8, 1, 1, 128, eps)
          .wait();
    }, "rows in 1..7", "clsm_gdn_state_wy7_norm rejects rows=8");
    throws_with([&] {
      std::vector<float> z(64, 0.f);
      kq::clsm_gdn_state_wy7_norm(dev.compute(), z.data(), z.data(), z.data(), z.data(), z.data(), z.data(),
                                  z.data(), z.data(), z.data(), 1, 1, 1, 64, eps)
          .wait();
    }, "head_dim == 128", "clsm_gdn_state_wy7_norm rejects head_dim=64");
    dev.release(d_S); dev.release(d_q); dev.release(d_k); dev.release(d_v); dev.release(d_z); dev.release(d_g);
    dev.release(d_beta); dev.release(d_w); dev.release(d_out);
  }
  // -- accepted-row replay commit: S_inout advanced by gdn_sequential_step_ref per head --
  {
    const int steps = 3, vh = 2, kh = 1, hd = 128;
    auto S32 = rnd_f32(vh * hd * hd, 321u, 0.5f);
    auto k_log = rnd_f32(steps * kh * hd, 322u, 1.f);
    auto v_log = rnd_f32(steps * vh * hd, 323u, 1.f);
    auto g_log = rnd_f32(steps * vh, 324u, 0.3f);
    auto beta_log = rnd_f32(steps * vh, 325u, 0.3f);
    // The wave5 gdn-kernel-fix caps this kernel's work-group at kMaxWg as well, so the parity loop RUNS; a
    // work-group failure is a regression of that fix and fails the gate (the old prominent SKIP for the
    // unfixed defect is gone). The accept_rows=17 reject below throws on validation before the launch.
    for (int accept : {0, 1, 2, 3}) {
      auto *d_S = up(dev, S32), *d_k = up(dev, k_log), *d_v = up(dev, v_log), *d_g = up(dev, g_log),
           *d_beta = up(dev, beta_log);
      kq::gdn_replay_commit_only(dev.compute(), d_S, d_k, d_v, d_g, d_beta, accept, vh, kh, hd).wait();
      const auto g = down(dev, d_S, S32.size());
      // Host reference per v-head: sequential DeltaNet over the accepted rows.
      std::vector<float> ref = S32, kh_buf(steps * hd), vh_buf(steps * hd), gh(steps), bh(steps);
      for (int h = 0; h < vh; ++h) {
        for (int t = 0; t < accept; ++t) {
          std::copy(k_log.begin() + static_cast<size_t>(t) * kh * hd,
                    k_log.begin() + static_cast<size_t>(t) * kh * hd + hd,
                    kh_buf.begin() + static_cast<size_t>(t) * hd);
          std::copy(v_log.begin() + static_cast<size_t>(t) * vh * hd + static_cast<size_t>(h) * hd,
                    v_log.begin() + static_cast<size_t>(t) * vh * hd + static_cast<size_t>(h) * hd + hd,
                    vh_buf.begin() + static_cast<size_t>(t) * hd);
          gh[t] = g_log[static_cast<size_t>(t) * vh + h];
          bh[t] = beta_log[static_cast<size_t>(t) * vh + h];
        }
        ds2::gdn_sequential_step_ref(accept, hd, hd, ref.data() + static_cast<size_t>(h) * hd * hd, nullptr,
                                     kh_buf.data(), vh_buf.data(), gh.data(), bh.data(), nullptr);
      }
      if (accept == 0) {
        expect(g == S32, "gdn_replay_commit_only accept_rows=0 leaves S bit-identical");
      } else {
        const Cmp c = compare_f32(g.data(), ref, hd);
        expect(ok_bound(c), "gdn_replay_commit_only parity vs sequential DeltaNet (accept_rows=" +
                                std::to_string(accept) + "): " + text(c));
      }
      dev.release(d_S); dev.release(d_k); dev.release(d_v); dev.release(d_g); dev.release(d_beta);
    }
    throws_with([&] {
      std::vector<float> z(128 * 128, 0.f);
      kq::gdn_replay_commit_only(dev.compute(), z.data(), z.data(), z.data(), z.data(), z.data(), 17, 1, 1, 128)
          .wait();
    }, "dspine2", "gdn_replay_commit_only rejects accept_rows=17");
  }
}

// ---- 4. SDCB QSP-Bridge device chain ----
// Scoring half vs sdcb_hop_ref (sp_in=0, sp_o=identity, rec_gate=0, slot invalid): probs / e_in / dyn_masked_count.
// Spine + writeback vs a host mirror of the kernels' own contract (shared rec_gate bias, prev mix); see header note.
// Bounds: scaled <= 1e-4, <= 0.1 % off; determinism bit-identical.
struct SdcbFix {
  int H = 256, R = 64, D = 128, NH = 2, HD = 64, Kc = 32, ncl = 8, csz = 16, topC = 2, M = 8, vocab = 512;
  float temp = 0.7f;
  ds2::SdcbConfig cfg;
  ds2::SdcbHopWeightsHost hw;
  ds2::SdcbSharedVocabHost voc;
  std::vector<float> h_in;
  std::vector<float> lm_ref, embed_ref;  // bf16-rounded fp32 (what the device sees)
  std::vector<uint16_t> lm_bits, embed_bits;
};

SdcbFix make_sdcb_fix() {
  SdcbFix f;
  f.cfg.hidden = f.H;
  f.cfg.trans_rank = f.R;
  f.cfg.d_sp = f.D;
  f.cfg.sp_heads = f.NH;
  f.cfg.sp_head_dim = f.HD;
  f.cfg.num_hops = 2;
  f.cfg.k_core = f.Kc;
  f.cfg.num_clusters = f.ncl;
  f.cfg.cluster_size = f.csz;
  f.cfg.top_clusters = f.topC;
  f.cfg.temperature = f.temp;
  f.cfg.rms_eps = 1e-6f;
  auto &hw = f.hw;
  hw.norm_w = rnd_f32(f.H, 401u, 0.1f);
  hw.trans_gate = rnd_f32(static_cast<size_t>(f.R) * f.H, 402u, 0.3f);
  hw.trans_up = rnd_f32(static_cast<size_t>(f.R) * f.H, 403u, 0.3f);
  hw.trans_down = rnd_f32(static_cast<size_t>(f.H) * f.R, 404u, 0.3f);
  hw.sp_in.assign(static_cast<size_t>(f.D) * f.H, 0.f);  // zero: spine inputs collapse for ref parity
  hw.sp_q = rnd_f32(static_cast<size_t>(f.D) * f.D, 405u, 0.3f);
  hw.sp_k = rnd_f32(static_cast<size_t>(f.D) * f.D, 406u, 0.3f);
  hw.sp_v = rnd_f32(static_cast<size_t>(f.D) * f.D, 407u, 0.3f);
  hw.sp_o.assign(static_cast<size_t>(f.D) * f.D, 0.f);
  for (int i = 0; i < f.D; ++i) hw.sp_o[static_cast<size_t>(i) * f.D + i] = 1.f;  // identity
  hw.alibi_slopes = {0.25f, 0.5f};
  hw.rec_gate.assign(static_cast<size_t>(f.D) * 2 * f.D, 0.f);  // zero gate -> g = 0.5 (aligns ref with kernel)
  hw.wb_proj = rnd_f32(static_cast<size_t>(f.H) * f.D, 408u, 0.3f);
  hw.wb_norm = rnd_f32(f.H, 409u, 0.1f);
  hw.steer_proj = rnd_f32(static_cast<size_t>(f.H) * f.D, 410u, 0.3f);
  hw.wb_scale = 0.25f;
  auto &voc = f.voc;
  voc.vocab_size = f.vocab;
  auto lm32 = rnd_f32(static_cast<size_t>(f.vocab) * f.H, 411u, 0.3f);
  auto emb32 = rnd_f32(static_cast<size_t>(f.vocab) * f.H, 412u, 0.3f);
  f.lm_ref = bf16_round(lm32);
  f.embed_ref = bf16_round(emb32);
  f.lm_bits = f32_to_bf16_bits_vec(lm32);
  f.embed_bits = f32_to_bf16_bits_vec(emb32);
  voc.lm_weight = f.lm_ref;  // reference consumes the bf16-rounded values (same as the device)
  voc.embed_weight = f.embed_ref;
  voc.core_ids.assign(f.Kc, 0);
  {
    std::unordered_set<int32_t> seen;
    std::mt19937 rng(413u);
    for (int i = 0; i < f.Kc;) {
      const int32_t id = static_cast<int32_t>(rng() % static_cast<unsigned>(f.vocab));
      if (seen.insert(id).second) voc.core_ids[i++] = id;
    }
  }
  voc.cluster_centers = rnd_f32(static_cast<size_t>(f.ncl) * f.H, 414u, 0.5f);
  voc.cluster_ids.assign(static_cast<size_t>(f.ncl) * f.csz, 0);
  {
    // Cluster tokens overlap the core set on purpose: the novelty mask must fire.
    std::unordered_set<int32_t> used(f.voc.core_ids.begin(), f.voc.core_ids.end());
    std::mt19937 rng(415u);
    for (auto &cid : voc.cluster_ids) {
      int32_t id;
      do {
        id = static_cast<int32_t>(rng() % static_cast<unsigned>(f.vocab));
      } while (used.count(id) && (rng() % 4u) != 0u);  // allow a few core overlaps through
      cid = id;
    }
  }
  f.h_in = rnd_f32(static_cast<size_t>(f.M) * f.H, 416u, 1.f);
  return f;
}

// Mirror of sdcb_hop_ref steps 1-2 (translator + routing + novelty) -- identical fp32 ops, so q_tr / cand_ids /
// dup_mask are bit-identical to the reference's internal values.
void sdcb_score_mirror(const SdcbFix &f, std::vector<float> &q_tr, std::vector<int32_t> &cand_ids,
                       std::vector<uint8_t> &dup_mask) {
  const int Ktot = f.Kc + f.topC * f.csz;
  std::unordered_set<int32_t> core_set(f.voc.core_ids.begin(), f.voc.core_ids.end());
  q_tr.assign(static_cast<size_t>(f.M) * f.H, 0.f);
  cand_ids.assign(static_cast<size_t>(f.M) * Ktot, 0);
  dup_mask.assign(static_cast<size_t>(f.M) * Ktot, 0);
  std::vector<float> hn(f.H), gbuf(f.R), ubuf(f.R), mid(f.R);
  for (int m = 0; m < f.M; ++m) {
    const float *hm = f.h_in.data() + static_cast<size_t>(m) * f.H;
    ds2::sdcb_rmsnorm(hm, f.hw.norm_w.data(), f.H, f.cfg.rms_eps, hn.data());
    ds2::sdcb_matvec(f.hw.trans_gate.data(), hn.data(), f.R, f.H, gbuf.data());
    ds2::sdcb_matvec(f.hw.trans_up.data(), hn.data(), f.R, f.H, ubuf.data());
    for (int r = 0; r < f.R; ++r) {
      const float sg = gbuf[r] / (1.f + std::exp(-gbuf[r]));
      mid[r] = sg * ubuf[r];
    }
    ds2::sdcb_matvec(f.hw.trans_down.data(), mid.data(), f.H, f.R, q_tr.data() + static_cast<size_t>(m) * f.H);
    for (int d = 0; d < f.H; ++d) q_tr[static_cast<size_t>(m) * f.H + d] += hn[d];

    std::vector<std::pair<float, int>> cscores;
    for (int c = 0; c < f.ncl; ++c) {
      const float *cc = f.voc.cluster_centers.data() + static_cast<size_t>(c) * f.H;
      float dot = 0.f;
      for (int d = 0; d < f.H; ++d) dot += q_tr[static_cast<size_t>(m) * f.H + d] * cc[d];
      cscores.push_back({dot, c});
    }
    std::partial_sort(cscores.begin(), cscores.begin() + f.topC, cscores.end(),
                      [](const auto &a, const auto &b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });
    std::unordered_set<int32_t> seen_dyn;
    int32_t *cids = cand_ids.data() + static_cast<size_t>(m) * Ktot;
    uint8_t *dmask = dup_mask.data() + static_cast<size_t>(m) * Ktot;
    for (int i = 0; i < f.Kc; ++i) cids[i] = f.voc.core_ids[i];
    for (int tc = 0; tc < f.topC; ++tc) {
      const int cid = cscores[tc].second;
      for (int j = 0; j < f.csz; ++j) {
        const int idx = f.Kc + tc * f.csz + j;
        const int32_t tid = f.voc.cluster_ids[static_cast<size_t>(cid) * f.csz + j];
        cids[idx] = tid;
        if (core_set.count(tid) || seen_dyn.count(tid)) {
          dmask[idx] = 1;
        } else {
          seen_dyn.insert(tid);
        }
      }
    }
  }
}

void test_sdcb_chain(xenithium::Device &dev) {
  SdcbFix f = make_sdcb_fix();
  const int Ktot = f.Kc + f.topC * f.csz;
  const float inv_temp = 1.f / std::max(f.temp, 1e-4f);
  ds2::SdcbSlotState slot;
  slot.init(f.H, f.D);  // valid = false

  const auto ref = ds2::sdcb_hop_ref(f.cfg, f.hw, f.voc, slot, f.h_in.data(), f.M);

  std::vector<float> q_tr;
  std::vector<int32_t> cand_ids;
  std::vector<uint8_t> dup_mask;
  sdcb_score_mirror(f, q_tr, cand_ids, dup_mask);

  auto *d_qtr = up(dev, q_tr);
  auto *d_lm = up_bf16(dev, f.lm_bits);
  auto *d_cids = up(dev, cand_ids);
  auto *d_dmask = up(dev, dup_mask);
  auto *d_logits = dev.alloc<float>(f.M * Ktot, MK::Device);
  auto *d_probs = dev.alloc<float>(f.M * Ktot, MK::Device);
  auto *d_e = dev.alloc<float>(f.M * f.H, MK::Device);
  auto *d_emb = up_bf16(dev, f.embed_bits);
  auto run_chain = [&] {
    kq::sdcb_gather_dot_2d(dev.compute(), d_qtr, d_lm, d_cids, d_logits, f.M, Ktot, f.H, inv_temp).wait();
    kq::sdcb_core_dyn_softmax(dev.compute(), d_logits, d_dmask, d_probs, f.M, Ktot).wait();
    kq::sdcb_weighted_gather_acc(dev.compute(), d_probs, d_cids, d_emb, d_e, f.M, Ktot, f.H).wait();
  };
  run_chain();
  const auto gprobs = down(dev, d_probs, f.M * Ktot);
  const auto ge = down(dev, d_e, f.M * f.H);
  const Cmp cp = compare_f32(gprobs.data(), ref.last_probs, Ktot);
  expect(ok_bound(cp), "sdcb core+dyn softmax parity vs sdcb_hop_ref: " + text(cp));
  const Cmp ce = compare_f32(ge.data(), ref.e_in, f.H);
  expect(ok_bound(ce), "sdcb weighted-gather expected-embedding parity vs sdcb_hop_ref: " + text(ce));
  // Determinism: the chain runs twice, bit-identical.
  const auto probs1 = gprobs, e1 = ge;
  run_chain();
  expect(down(dev, d_probs, f.M * Ktot) == probs1 && down(dev, d_e, f.M * f.H) == e1,
         "sdcb gather/softmax/gather chain is deterministic (bit-identical across runs)");
  // All-dup row: every candidate masked -> probs all zero, no NaN.
  {
    std::vector<uint8_t> all1(f.M * Ktot, 1);
    auto *d_all1 = up(dev, all1);
    auto *d_l2 = dev.alloc<float>(f.M * Ktot, MK::Device);
    auto *d_p2 = dev.alloc<float>(f.M * Ktot, MK::Device);
    kq::sdcb_gather_dot_2d(dev.compute(), d_qtr, d_lm, d_cids, d_l2, f.M, Ktot, f.H, inv_temp).wait();
    kq::sdcb_core_dyn_softmax(dev.compute(), d_l2, d_all1, d_p2, f.M, Ktot).wait();
    const auto g2 = down(dev, d_p2, f.M * Ktot);
    bool zeros = true;
    for (float x : g2) zeros &= (x == 0.f) && !std::isnan(x);
    expect(zeros, "sdcb softmax with an all-duplicate row yields all-zero probs, no NaN");
    dev.release(d_all1); dev.release(d_l2); dev.release(d_p2);
  }
  // Spine kernel vs host mirror of its own contract: non-zero spine vectors, shared rec_gate bias, prev mix.
  {
    const int D = f.D, NH = f.NH, HD = f.HD;
    auto sp_q = rnd_f32(f.M * D, 421u, 1.f);
    auto sp_k = rnd_f32(f.M * D, 422u, 1.f);
    auto sp_v = rnd_f32(f.M * D, 423u, 1.f);
    auto slopes = rnd_f32(NH, 424u, 0.4f);
    auto bias = rnd_f32(D, 425u, 0.8f);
    auto prev = rnd_f32(D, 426u, 0.6f);
    auto *d_q = up(dev, sp_q), *d_k = up(dev, sp_k), *d_v = up(dev, sp_v), *d_sl = up(dev, slopes),
         *d_bias = up(dev, bias), *d_prev = up(dev, prev);
    auto *d_aux = dev.alloc<float>(f.M * D, MK::Device);
    for (int prev_valid : {0, 1}) {
      kq::sdcb_qsp_spine7_fused(dev.compute(), d_q, d_k, d_v, d_sl, prev_valid ? d_prev : nullptr, d_bias, d_aux, f.M,
                                NH, HD, prev_valid)
          .wait();
      const auto g = down(dev, d_aux, f.M * D);
      // Host mirror: per-row causal ALiBi attention + sigmoid(shared bias) gate + prev mix.
      std::vector<float> refa(f.M * D, 0.f);
      const float scale = 1.f / std::sqrt(static_cast<float>(HD));
      std::vector<float> sc(8);
      for (int m = 0; m < f.M; ++m) {
        for (int h = 0; h < NH; ++h) {
          const float slope = slopes[h];
          float max_s = -1e30f;
          for (int j = 0; j <= m; ++j) {
            const float *qm = sp_q.data() + static_cast<size_t>(m) * D + h * HD;
            const float *kj = sp_k.data() + static_cast<size_t>(j) * D + h * HD;
            float dot = 0.f;
            for (int d = 0; d < HD; ++d) dot += qm[d] * kj[d];
            sc[j] = dot * scale - slope * static_cast<float>(m - j);
            if (sc[j] > max_s) max_s = sc[j];
          }
          float den = 0.f;
          for (int j = 0; j <= m; ++j) {
            sc[j] = std::exp(sc[j] - max_s);
            den += sc[j];
          }
          const float inv_d = 1.f / std::max(den, 1e-30f);
          for (int d = 0; d < HD; ++d) {
            float acc = 0.f;
            for (int j = 0; j <= m; ++j) acc += sc[j] * inv_d * sp_v[static_cast<size_t>(j) * D + h * HD + d];
            const float g = 1.f / (1.f + std::exp(-bias[h * HD + d]));
            const float pv = prev_valid ? prev[h * HD + d] : 0.f;
            refa[static_cast<size_t>(m) * D + h * HD + d] = g * acc + (1.f - g) * pv;
          }
        }
      }
      const Cmp c = compare_f32(g.data(), refa, HD);
      expect(ok_bound(c), std::string("sdcb_qsp_spine7_fused parity vs causal-ALiBi+gate mirror (prev_valid=") +
                              std::to_string(prev_valid) + "): " + text(c));
    }
    throws_with([&] {
      std::vector<float> z(64, 0.f);
      kq::sdcb_qsp_spine7_fused(dev.compute(), z.data(), z.data(), z.data(), z.data(), nullptr, nullptr, z.data(), 9,
                                1, 16, 0)
          .wait();
    }, "rows in 1..8", "sdcb_qsp_spine7_fused rejects rows=9");
    dev.release(d_q); dev.release(d_k); dev.release(d_v); dev.release(d_sl); dev.release(d_bias); dev.release(d_prev);
    dev.release(d_aux);
  }
  // Writeback kernel vs reference writeback formula (isolated: wb_raw from the reference aux_out).
  {
    const int H = f.H, D = f.D;
    std::vector<float> wb_raw(f.M * H);
    for (int m = 0; m < f.M; ++m)
      ds2::sdcb_matvec(f.hw.wb_proj.data(), ref.aux_out.data() + static_cast<size_t>(m) * D, H, D,
                       wb_raw.data() + static_cast<size_t>(m) * H);
    auto h_io = f.h_in;  // in/out
    auto *d_h = up(dev, h_io), *d_wb = up(dev, wb_raw), *d_wn = up(dev, f.hw.wb_norm);
    kq::sdcb_writeback_ctx_norm(dev.compute(), d_h, d_wb, d_wn, f.hw.wb_scale, f.M, H, f.cfg.rms_eps).wait();
    const auto g = down(dev, d_h, f.M * H);
    const Cmp c = compare_f32(g.data(), ref.h_out, H);
    expect(ok_bound(c), "sdcb_writeback_ctx_norm parity vs RMS-scaled writeback reference: " + text(c));
    dev.release(d_h); dev.release(d_wb); dev.release(d_wn);
  }
  // Malformed shape: gather_dot rejects a hidden dim that is not a multiple of 16, by name.
  throws_with([&] {
    std::vector<float> z(16, 0.f);
    std::vector<int32_t> ids(1, 0);
    std::vector<uint16_t> bits(16, 0);
    auto *d_z = up(dev, z);
    auto *d_ids = up(dev, ids);
    auto *d_b = up_bf16(dev, bits);
    auto *d_o = dev.alloc<float>(16, MK::Device);
    kq::sdcb_gather_dot_2d(dev.compute(), d_z, reinterpret_cast<const bf16 *>(d_b), d_ids, d_o, 1, 1, 47, 1.f).wait();
    dev.release(d_z); dev.release(d_ids); dev.release(d_o);
  }, "dspine2", "sdcb_gather_dot_2d rejects hidden=47 (!= % 16)");
  dev.release(d_qtr); dev.release(d_lm); dev.release(d_cids); dev.release(d_dmask); dev.release(d_logits);
  dev.release(d_probs); dev.release(d_e); dev.release(d_emb);
}

// ---- 5. Shared causal tail: triple norm, prefix attention, coupled Gumbel-max candidate sampling ----
// Bounds: norms/attn scaled <= 1e-4, <= 0.1 % off; sampling ids exact, scores <= 1e-5 absolute; determinism bitwise.
void test_tail_kernels(xenithium::Device &dev) {
  // -- triple norm --
  {
    const int M = 8, H = 128;
    const float eps = 1e-6f;
    auto h = rnd_f32(M * H, 501u, 1.f), e = rnd_f32(M * H, 502u, 1.f), inv = rnd_f32(M * H, 503u, 1.f);
    auto hw = rnd_f32(H, 504u, 0.5f), ew = rnd_f32(H, 505u, 0.5f), iw = rnd_f32(H, 506u, 0.5f);
    for (int use_innov : {0, 1}) {
      auto *d_h = up(dev, h), *d_e = up(dev, e), *d_i = up(dev, inv), *d_hw = up(dev, hw), *d_ew = up(dev, ew),
           *d_iw = up(dev, iw);
      auto *d_cat = dev.alloc<float>(M * 3 * H, MK::Device);
      kq::tail_triple_norm(dev.compute(), d_h, d_e, d_i, d_hw, d_ew, d_iw, d_cat, M, H, use_innov, eps).wait();
      const auto g = down(dev, d_cat, M * 3 * H);
      std::vector<float> ref(M * 3 * H, 0.f);
      // The kernel writes cat_out ROW-INTERLEAVED (tail_esimd.cpp: dst_off = row*(3H) + part*H), so the reference
      // mirrors that layout: part p of row r lives at ref[r*(3H) + p*H + d], not in a contiguous per-part M*H block.
      auto rms_part = [&](const std::vector<float> &src, const float *w, int part) {
        for (int r = 0; r < M; ++r) {
          float ss = 0.f;
          for (int d = 0; d < H; ++d) ss += src[static_cast<size_t>(r) * H + d] * src[static_cast<size_t>(r) * H + d];
          const float invn = 1.f / std::sqrt(ss / static_cast<float>(H) + eps);
          for (int d = 0; d < H; ++d)
            ref[static_cast<size_t>(r) * 3 * H + static_cast<size_t>(part) * H + d] =
                src[static_cast<size_t>(r) * H + d] * invn * (w ? w[d] : 1.f);
        }
      };
      rms_part(h, hw.data(), 0);
      rms_part(e, ew.data(), 1);
      if (use_innov) rms_part(inv, iw.data(), 2);
      const Cmp c = compare_f32(g.data(), ref, H);
      expect(ok_bound(c), std::string("tail_triple_norm parity vs per-part RMS reference (use_innov=") +
                              std::to_string(use_innov) + "): " + text(c));
      dev.release(d_h); dev.release(d_e); dev.release(d_i); dev.release(d_hw); dev.release(d_ew); dev.release(d_iw);
      dev.release(d_cat);
    }
    // Null weights -> w = 1; null innov input with use_innov=1 -> innov part zeroed.
    {
      auto *d_h = up(dev, h), *d_e = up(dev, e);
      auto *d_cat = dev.alloc<float>(M * 3 * H, MK::Device);
      kq::tail_triple_norm(dev.compute(), d_h, d_e, nullptr, nullptr, nullptr, nullptr, d_cat, M, H, 1, eps).wait();
      const auto g = down(dev, d_cat, M * 3 * H);
      std::vector<float> ref(M * 3 * H, 0.f);
      // Row-interleaved like the kernel (null weights => w = 1); part 2 (innov) stays zero from ref's init.
      for (int r = 0; r < M; ++r)
        for (int part = 0; part < 2; ++part) {
          const std::vector<float> &src = part == 0 ? h : e;
          float ss = 0.f;
          for (int d = 0; d < H; ++d) ss += src[static_cast<size_t>(r) * H + d] * src[static_cast<size_t>(r) * H + d];
          const float invn = 1.f / std::sqrt(ss / static_cast<float>(H) + eps);
          for (int d = 0; d < H; ++d)
            ref[static_cast<size_t>(r) * 3 * H + static_cast<size_t>(part) * H + d] =
                src[static_cast<size_t>(r) * H + d] * invn;
        }
      const Cmp c = compare_f32(g.data(), ref, H);
      // innov part (part==2) is row-interleaved at r*(3H)+2H+d -- not a contiguous tail block.
      bool innov_zeroed = true;
      for (int r = 0; r < M && innov_zeroed; ++r)
        for (int d = 0; d < H; ++d)
          if (g[static_cast<size_t>(r) * 3 * H + 2 * H + d] != 0.f) innov_zeroed = false;
      expect(ok_bound(c) && innov_zeroed,
             "tail_triple_norm null weights / null innov input: w=1 norm + zeroed innov part: " + text(c));
      dev.release(d_h); dev.release(d_e); dev.release(d_cat);
    }
    throws_with([&] {
      std::vector<float> z(16, 0.f);
      kq::tail_triple_norm(dev.compute(), z.data(), z.data(), z.data(), nullptr, nullptr, nullptr, z.data(), 1, 47, 1,
                           eps)
          .wait();
    }, "dspine2", "tail_triple_norm rejects hidden=47 (!= % 16)");
  }
  // -- prefix attention --
  {
    const int NH = 2, HD = 64;
    auto q = rnd_f32(8 * NH * HD, 511u, 1.f), k = rnd_f32(8 * NH * HD, 512u, 1.f), v = rnd_f32(8 * NH * HD, 513u, 1.f);
    auto *d_q = up(dev, q), *d_k = up(dev, k), *d_v = up(dev, v);
    for (int rows : {1, 4, 8}) {
      auto *d_o = dev.alloc<float>(rows * NH * HD, MK::Device);
      kq::tail_pfx_attn(dev.compute(), d_q, d_k, d_v, d_o, rows, NH, HD).wait();
      const auto g = down(dev, d_o, rows * NH * HD);
      std::vector<float> ref(rows * NH * HD, 0.f);
      const float scale = 1.f / std::sqrt(static_cast<float>(HD));
      std::vector<float> sc(8);
      for (int r = 0; r < rows; ++r)
        for (int h = 0; h < NH; ++h) {
          float max_s = -1e30f;
          for (int j = 0; j <= r; ++j) {
            const float *qm = q.data() + static_cast<size_t>(r) * NH * HD + h * HD;
            const float *kj = k.data() + static_cast<size_t>(j) * NH * HD + h * HD;
            float dot = 0.f;
            for (int d = 0; d < HD; ++d) dot += qm[d] * kj[d];
            sc[j] = dot * scale;
            if (sc[j] > max_s) max_s = sc[j];
          }
          float den = 0.f;
          for (int j = 0; j <= r; ++j) {
            sc[j] = std::exp(sc[j] - max_s);
            den += sc[j];
          }
          const float inv_d = 1.f / std::max(den, 1e-30f);
          for (int d = 0; d < HD; ++d) {
            float acc = 0.f;
            for (int j = 0; j <= r; ++j) acc += sc[j] * inv_d * v[static_cast<size_t>(j) * NH * HD + h * HD + d];
            ref[static_cast<size_t>(r) * NH * HD + h * HD + d] = acc;
          }
        }
      const Cmp c = compare_f32(g.data(), ref, HD);
      expect(ok_bound(c), "tail_pfx_attn parity vs causal attention reference (rows=" + std::to_string(rows) +
                              "): " + text(c));
      dev.release(d_o);
    }
    throws_with([&] {
      std::vector<float> z(64, 0.f);
      kq::tail_pfx_attn(dev.compute(), z.data(), z.data(), z.data(), z.data(), 9, 1, 16).wait();
    }, "rows in 1..8", "tail_pfx_attn rejects rows=9");
    dev.release(d_q); dev.release(d_k); dev.release(d_v);
  }
}

// Host mirror of tail_cand_coupled_sample's top-4 insertion (identical fp32 ops + util::gumbel), for parity.
void sample_mirror(const float *logits, const int32_t *ids, int rows, int K, uint64_t key, uint64_t base_pos,
                   float inv_temp, int greedy, std::vector<int32_t> &out_ids, std::vector<float> &out_scores) {
  out_ids.assign(static_cast<size_t>(rows) * 4, -1);
  out_scores.assign(static_cast<size_t>(rows) * 4, -1e30f);
  for (int r = 0; r < rows; ++r) {
    int32_t best_id[4] = {-1, -1, -1, -1};
    float best_sc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    const uint64_t pos = base_pos + static_cast<uint64_t>(r);
    for (int i = 0; i < K; ++i) {
      const int32_t tid = ids[static_cast<size_t>(r) * K + i];
      float sc = logits[static_cast<size_t>(r) * K + i];
      if (!greedy) sc = sc * inv_temp + xenithium::util::gumbel(key, pos, tid);
      for (int t = 0; t < 4; ++t) {
        if (sc > best_sc[t] || (sc == best_sc[t] && (best_id[t] < 0 || tid < best_id[t]))) {
          for (int m = 3; m > t; --m) {
            best_sc[m] = best_sc[m - 1];
            best_id[m] = best_id[m - 1];
          }
          best_sc[t] = sc;
          best_id[t] = tid;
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

void test_tail_sampling(xenithium::Device &dev) {
  const int M = 8, K = 16;
  const uint64_t key = 0x9E3779B97F4A7C15ull;
  const float inv_temp = 0.7f;
  // Deterministic, well-separated logits: top-4 selection unambiguous even under a 1-ulp gumbel-log difference.
  std::vector<float> logits(M * K);
  std::vector<int32_t> ids(M * K);
  for (int r = 0; r < M; ++r)
    for (int i = 0; i < K; ++i) {
      logits[static_cast<size_t>(r) * K + i] = static_cast<float>(i - 8) * 0.25f + static_cast<float>(r) * 0.05f;
      ids[static_cast<size_t>(r) * K + i] = 1000 + i * 7;  // distinct per row
    }
  auto *d_l = up(dev, logits);
  auto *d_ids = up(dev, ids);
  auto *d_o4i = dev.alloc<int32_t>(M * 4, MK::Device);
  auto *d_o4s = dev.alloc<float>(M * 4, MK::Device);

  // Greedy: top-4 by raw logit, ties to the lower id. ids exact, scores exact.
  {
    kq::tail_cand_coupled_sample(dev.compute(), d_l, d_ids, d_o4i, d_o4s, M, K, key, 500, inv_temp, 1).wait();
    const auto gi = down(dev, d_o4i, M * 4);
    const auto gs = down(dev, d_o4s, M * 4);
    std::vector<int32_t> mi; std::vector<float> ms;
    sample_mirror(logits.data(), ids.data(), M, K, key, 500, inv_temp, 1, mi, ms);
    expect(gi == mi, "tail_cand_coupled_sample greedy top-4 ids exact vs insertion mirror");
    bool scores_ok = true;
    for (int i = 0; i < M * 4; ++i) scores_ok &= std::fabs(gs[i] - ms[i]) <= 1e-5f;
    expect(scores_ok, "tail_cand_coupled_sample greedy scores <= 1e-5 vs mirror");
  }
  // Sampled: sc = logit*inv_temp + gumbel(key, base_pos+row, tid). ids exact, scores <= 1e-5.
  kq::tail_cand_coupled_sample(dev.compute(), d_l, d_ids, d_o4i, d_o4s, M, K, key, 500, inv_temp, 0).wait();
  const auto si = down(dev, d_o4i, M * 4);
  const auto ss = down(dev, d_o4s, M * 4);
  std::vector<int32_t> mi; std::vector<float> ms;
  sample_mirror(logits.data(), ids.data(), M, K, key, 500, inv_temp, 0, mi, ms);
  expect(si == mi, "tail_cand_coupled_sample sampled top-4 ids exact vs gumbel mirror");
  bool scores_ok = true;
  for (int i = 0; i < M * 4; ++i) scores_ok &= std::fabs(ss[i] - ms[i]) <= 1e-5f;
  expect(scores_ok, "tail_cand_coupled_sample sampled scores <= 1e-5 vs mirror");
  // Determinism: runs twice, bit-identical.
  kq::tail_cand_coupled_sample(dev.compute(), d_l, d_ids, d_o4i, d_o4s, M, K, key, 500, inv_temp, 0).wait();
  expect(down(dev, d_o4i, M * 4) == si && down(dev, d_o4s, M * 4) == ss,
         "tail_cand_coupled_sample is deterministic (bit-identical across runs)");
  // Position sensitivity: a different base_pos changes the gumbel draw -> at least one row's top-4 differs.
  kq::tail_cand_coupled_sample(dev.compute(), d_l, d_ids, d_o4i, d_o4s, M, K, key, 501, inv_temp, 0).wait();
  const auto si2 = down(dev, d_o4i, M * 4);
  bool any_diff = false;
  for (int r = 0; r < M; ++r)
    for (int t = 0; t < 4; ++t)
      if (si2[static_cast<size_t>(r) * 4 + t] != si[static_cast<size_t>(r) * 4 + t]) any_diff = true;
  expect(any_diff, "tail_cand_coupled_sample is position-sensitive (base_pos+1 changes the gumbel draw)");
  // Tie-break: all-equal logits (greedy) -> top-4 are the first four candidates in encounter order (lower id wins).
  {
    std::vector<float> flat(M * K, 0.f);
    auto *d_fl = up(dev, flat);
    kq::tail_cand_coupled_sample(dev.compute(), d_fl, d_ids, d_o4i, d_o4s, M, K, key, 500, inv_temp, 1).wait();
    const auto gi = down(dev, d_o4i, M * 4);
    bool first4 = true;
    for (int r = 0; r < M; ++r)
      for (int t = 0; t < 4; ++t)
        if (gi[static_cast<size_t>(r) * 4 + t] != 1000 + t * 7) first4 = false;
    expect(first4, "tail_cand_coupled_sample tie-break: equal scores keep the lower-id / encounter-order candidates");
    dev.release(d_fl);
  }
  // rows=1 boundary.
  kq::tail_cand_coupled_sample(dev.compute(), d_l, d_ids, d_o4i, d_o4s, 1, K, key, 500, inv_temp, 0).wait();
  expect(true, "tail_cand_coupled_sample accepts rows=1 (no throw)");
  dev.release(d_l); dev.release(d_ids); dev.release(d_o4i); dev.release(d_o4s);
}

// ---- 6. Qwen38DSpine2 adapter lifecycle on a real card ----
// Constructor taps, reset_slot, bad/good binding, accepted-row commit replay + slab sync, no-op / null guards,
// slot_restored adoption, corrupt / foreign snapshot rejection (mirror untouched).
struct FakeTarget {
  void *qsa_k[5] = {}, *qsa_v[5] = {}, *gdn_S[2] = {}, *win0[2] = {}, *win1[2] = {};
};
constexpr size_t kGdnSlotS = 32 * 128 * 128;  // floats of one slot's GDN state, [v_heads][head_dim][head_dim]

qa::Qwen38DSpine2::TargetBinding good_binding(xenithium::Fabric &fab, FakeTarget &ft, int target_layers) {
  qa::Qwen38DSpine2::TargetBinding tb;
  tb.target_layers = target_layers;
  ds2::DSpine2TargetView v;
  v.cards = 1;
  v.card = 0;
  v.num_qsa = 5;
  const int qsa_layers[5] = {23, 27, 31, 35, 39};
  for (int i = 0; i < 5; ++i) {
    v.qsa_layers[i] = qsa_layers[i];
    v.qsa_k_cache[i] = ft.qsa_k[i];
    v.qsa_v_cache[i] = ft.qsa_v[i];
  }
  v.num_gdn = 2;
  const int gdn_layers[2] = {34, 38};
  for (int i = 0; i < 2; ++i) {
    v.gdn_layers[i] = gdn_layers[i];
    v.gdn_S_readonly[i] = static_cast<const float *>(ft.gdn_S[i]);
    v.gdn_win_readonly[i] = ft.win0[i];
  }
  tb.views.push_back(v);
  std::vector<std::pair<const void *, const void *>> wpair;
  for (int i = 0; i < 2; ++i) wpair.push_back({ft.win0[i], ft.win1[i]});
  tb.gdn_win_pair.push_back(wpair);
  tb.strides.gdn_slot_S = kGdnSlotS;
  tb.strides.gdn_slot_win = 2048 * 3;
  tb.strides.qsa_ring_bytes = 16 * 128 * 2;
  tb.strides.qsa_slot_pages = 8;
  return tb;
}

void test_adapter_lifecycle(xenithium::Fabric &fab) {
  const std::string dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2";
  const std::string dflash2_dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dflash2";
  const int hidden = 2048, accept = 3, slots = 2;

  // Constructor: a non-DSpine2 directory is rejected by name.
  throws_with([&] { qa::Qwen38DSpine2 ad(fab, dflash2_dir, slots, 40); }, "does not declare a DSpine2",
              "adapter ctor rejects a DFlash2 directory");
  // Constructor: a tap past the target's layer count fails during construction, naming the tap kind.
  throws_with([&] { qa::Qwen38DSpine2 ad(fab, dir, slots, 39); }, "qsa",
              "adapter ctor rejects QSA tap 39 >= num_target_layers 39");

  FakeTarget ft;
  for (int i = 0; i < 5; ++i) { ft.qsa_k[i] = fab.alloc(0, 4096); ft.qsa_v[i] = fab.alloc(0, 4096); }
  for (int i = 0; i < 2; ++i) { ft.gdn_S[i] = fab.alloc(0, 4096); ft.win0[i] = fab.alloc(0, 4096); ft.win1[i] = fab.alloc(0, 4096); }

  qa::Qwen38DSpine2 ad(fab, dir, slots, 40);
  expect(ad.config().hidden_size == hidden && ad.eager_gdn_layers() == std::vector<int>{34, 38},
         "adapter config: hidden 2048, eager GDN layers {34, 38}");
  expect(!ad.target_bound(), "adapter starts unbound");

  // reset_slot zeroes the mirror and the per-card slab.
  ad.reset_slot(0);
  {
    const auto pieces = ad.snap_pieces(0, 0);
    expect(pieces.size() == 1, "snap_pieces exposes exactly one piece per slot");
    std::vector<uint8_t> slab(pieces[0].second);
    fab.compute(0).memcpy(slab.data(), pieces[0].first, pieces[0].second).wait();
    // reset_slot memsets the slab to zero (dspine2.cpp) -- it does NOT re-serialize the reset mirror, so the slab
    // is all-zero here. A fresh serialize() carries a non-zero header (magic/version/hidden/...) and would never
    // match a zeroed slab; the observable effect of reset_slot is the zeroed slab.
    expect(std::all_of(slab.begin(), slab.end(), [](uint8_t x) { return x == 0; }),
           "reset_slot: zeroes the per-card slab");
  }

  // Bad bindings: each violation throws a named error and leaves the adapter unbound.
  {
    auto tb = good_binding(fab, ft, 40);
    tb.views[0].qsa_k_cache[0] = nullptr;
    throws_with([&] { qa::Qwen38DSpine2 a(fab, dir, slots, 40); a.bind_target(tb); }, "no resident K / V cache",
                "binding rejects a null QSA K cache");
    auto tb2 = good_binding(fab, ft, 40);
    tb2.strides.gdn_slot_S = 0;
    throws_with([&] { qa::Qwen38DSpine2 a(fab, dir, slots, 40); a.bind_target(tb2); }, "no per-slot GDN state",
                "binding rejects zero gdn_slot_S stride");
    auto tb3 = good_binding(fab, ft, 40);
    tb3.gdn_win_pair[0][0].second = nullptr;
    throws_with([&] { qa::Qwen38DSpine2 a(fab, dir, slots, 40); a.bind_target(tb3); }, "no committed conv window",
                "binding rejects a null conv-window parity");
    auto tb4 = good_binding(fab, ft, 40);
    tb4.views[0].qsa_layers[0] = 24;
    throws_with([&] { qa::Qwen38DSpine2 a(fab, dir, slots, 40); a.bind_target(tb4); }, "the contract names",
                "binding rejects a QSA tap that differs from the contract");
    auto tb5 = good_binding(fab, ft, 40);
    tb5.target_layers = 30;
    throws_with([&] { qa::Qwen38DSpine2 a(fab, dir, slots, 40); a.bind_target(tb5); }, "differs from the adapter's",
                "binding rejects a target layer count differing from the adapter's");
  }

  // Good binding: binds once; a second bind is a logic error.
  auto tb = good_binding(fab, ft, 40);
  ad.bind_target(tb);
  expect(ad.target_bound(), "good binding leaves the adapter bound");
  throws_with([&] { ad.bind_target(tb); }, "twice", "a second bind_target is a logic error");

  // Accepted-row commit replay: advances the boundary rings + committed_pos and syncs the slab.
  std::vector<std::vector<float>> rows(2, std::vector<float>(accept * hidden));
  for (int g = 0; g < 2; ++g)
    for (int i = 0; i < accept * hidden; ++i) rows[g][i] = rnd_f32(1, 600u + g * 10u + i, 1.f)[0];
  std::vector<const float *> rows_ptr = {rows[0].data(), rows[1].data()};
  std::vector<int> marked;
  ad.set_eager_gdn_commit_fn([&](int, int layer, int, int) -> bool { marked.push_back(layer); return true; });
  ad.on_target_commit(0, accept, 0, [&](int l) { marked.push_back(1000 + l); }, rows_ptr.data());
  {
    auto &st = ad.slot_state(0);
    expect(st.committed_pos == accept, "on_target_commit advances committed_pos by accept_rows");
    // gdn_bnd is sized by num_gdn = the count of non-null gdn_layer_map entries ([null,null,34,34,38] -> 3; the
    // duplicate 34 is counted twice), while on_target_commit pushes only the first eager_gdn_layers_.size()==2
    // (deduped {34,38}) rings. Rings 0/1 are the committed ones and are verified below; ring 2 is allocated but
    // unused (an adapter over-allocation noted for the adapter owner -- target_adapter.hpp is out of scope here).
    bool taps_ok = st.gdn_bnd.size() >= 2;
    for (int g = 0; g < 2 && taps_ok; ++g) {
      taps_ok &= st.gdn_bnd[g].valid == 3;
      for (int t = 0; t < 3 && taps_ok; ++t)
        for (int d = 0; d < hidden; ++d)
          if (std::fabs(st.gdn_bnd[g].tap_value(t, d) -
                        ds2::bf16_bits_to_f32(ds2::f32_to_bf16_bits(rows[g][static_cast<size_t>(t) * hidden + d]))) >
              0.f) {
            taps_ok = false;
            break;
          }
    }
    expect(taps_ok, "on_target_commit(accept=3): rings hold the last 3 committed rows, bit-exact through bf16");
    const auto pieces = ad.snap_pieces(0, 0);
    std::vector<uint8_t> slab(pieces[0].second);
    fab.compute(0).memcpy(slab.data(), pieces[0].first, pieces[0].second).wait();
    const auto ser = st.serialize();
    // The slab piece is slot_state_bytes_ (256-aligned, >= serialize()); on_target_commit copies exactly
    // serialize().size() bytes, so compare the slab PREFIX against serialize() (the tail is alignment padding).
    expect(slab.size() >= ser.size() &&
               std::equal(slab.begin(), slab.begin() + static_cast<std::ptrdiff_t>(ser.size()), ser.begin()),
           "on_target_commit syncs the replayed state into the per-card slab (slab prefix == serialize())");
  }
  // No-op commit (accept_rows=0): committed_pos unchanged.
  {
    const auto before = ad.slot_state(0).committed_pos;
    ad.on_target_commit(0, 0, 0, nullptr, nullptr);
    expect(ad.slot_state(0).committed_pos == before, "on_target_commit(accept_rows=0) is a no-op");
  }
  // Null committed_rows for one layer: named rejection, state untouched (validated before the first push).
  {
    const auto before = ad.slot_state(0).committed_pos;
    std::vector<const float *> partial = {rows[0].data(), nullptr};
    throws_with(
        [&] { ad.on_target_commit(0, accept, 0, nullptr, partial.data()); }, "committed_rows is null",
        "on_target_commit rejects a null per-layer committed_rows");
    expect(ad.slot_state(0).committed_pos == before, "a rejected replay leaves committed_pos untouched");
  }
  // slot_restored adopts the synced slab into the mirror (no throw).
  {
    const auto before = ad.slot_state(0).committed_pos;
    bool ok = true;
    try {
      ad.slot_restored(0);
    } catch (const std::exception &e) {
      ok = false;
      expect(false, std::string("slot_restored after commit threw: ") + e.what());
    }
    if (ok) expect(ad.slot_state(0).committed_pos == before, "slot_restored adopts the slab without losing committed_pos");
  }
  // Corrupt slab magic: slot_restored throws the named snapshot error; the mirror is untouched.
  {
    const auto before = ad.slot_state(0).committed_pos;
    const auto pieces = ad.snap_pieces(0, 0);
    std::vector<uint8_t> junk(pieces[0].second, 0xAB);
    fab.compute(0).memcpy(pieces[0].first, junk.data(), junk.size()).wait();
    throws_with([&] { ad.slot_restored(0); }, "dspine2 snapshot:", "slot_restored rejects a corrupt slab magic");
    expect(ad.slot_state(0).committed_pos == before, "a corrupt-slab restore leaves the mirror untouched");
  }
  // Foreign geometry: a valid-magic snapshot with a different hidden is rejected by name.
  {
    const auto before = ad.slot_state(0).committed_pos;
    const auto pieces = ad.snap_pieces(0, 0);
    // A self-consistent FOREIGN snapshot: deserialize() sizes its payloads from the header's own hidden/d_sp, so
    // patching hidden in place over a 2048-sized payload trips "truncated payload" before slot_restored's geometry
    // check. Build a valid hidden=1024 snapshot (payload consistent with its header, fits the slab) so deserialize
    // succeeds and the geometry check (hidden != cfg.hidden_size) is what rejects it, by name.
    ds2::DSpine2SlotSnapshot foreign;
    foreign.hidden = 1024;
    foreign.d_sp = 512;
    foreign.b_sel = 64;
    foreign.num_qsa = 5;
    foreign.num_gdn = 3;
    foreign.sdcb_valid = 0;
    foreign.committed_pos = 0;
    foreign.h_prev_bf16.assign(1024, 0);
    foreign.aux_prev_bf16.assign(512, 0);
    foreign.gdn_bnd.resize(3);
    for (auto &fr : foreign.gdn_bnd) fr.init(1024);
    foreign.qsa_sel_blocks.assign(5 * 64, -1);
    foreign.qsa_sel_lens.assign(5, 0);
    const std::vector<uint8_t> fser = foreign.serialize();
    fab.compute(0).memcpy(pieces[0].first, fser.data(), fser.size()).wait();
    throws_with([&] { ad.slot_restored(0); }, "geometry mismatch", "slot_restored rejects a foreign-geometry snapshot");
    expect(ad.slot_state(0).committed_pos == before, "a foreign-geometry restore leaves the mirror untouched");
  }
  for (int i = 0; i < 5; ++i) { fab.release(ft.qsa_k[i]); fab.release(ft.qsa_v[i]); }
  for (int i = 0; i < 2; ++i) { fab.release(ft.gdn_S[i]); fab.release(ft.win0[i]); fab.release(ft.win1[i]); }
}

// ---- 7. Full-block acceptance on a real card (wave5 draft-loop follow-up) ----
// The engine's per-slot lifecycle through the ADAPTER -- the surface Model::commit_batch routes to -- in the
// engine's order: reset -> one-row anchor -> eight-row block -> snapshot/restore -> reset-to-pristine, with
// slab determinism across reset and across instances, slot isolation, the eager-GDN executor contract, and
// the out-of-range no-op guards. The draft/verify half of the cycle is the wave5 draft-runtime surface (not
// landed yet); this gate pins the commit/reset contract the draft-runtime must satisfy.
void test_full_block_gpu(xenithium::Fabric &fab) {
  const std::string dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2";
  const int hidden = 2048, slots = 2;
  auto bf16r = [](float x) { return ds2::bf16_bits_to_f32(ds2::f32_to_bf16_bits(x)); };

  // The committed hidden rows per eager GDN layer ({34,38} -> rings 0/1), deterministic seeds.
  const int n_committed = 2;
  std::vector<std::vector<float>> anchors(n_committed), blocks(n_committed);
  for (int g = 0; g < n_committed; ++g) {
    anchors[g] = rnd_f32(static_cast<size_t>(hidden), 4201u + 10u * static_cast<unsigned>(g), 1.f);
    blocks[g] = rnd_f32(static_cast<size_t>(8) * hidden, 4202u + 10u * static_cast<unsigned>(g), 1.f);
  }
  std::vector<const float*> rows1 = {anchors[0].data(), anchors[1].data()};
  std::vector<const float*> rows8 = {blocks[0].data(), blocks[1].data()};

  auto read_slab = [&](qa::Qwen38DSpine2 &ad, int slot) {
    const auto pieces = ad.snap_pieces(0, slot);  // (card, slot)
    std::vector<uint8_t> slab(pieces[0].second);
    fab.compute(0).memcpy(slab.data(), pieces[0].first, pieces[0].second).wait();
    return slab;
  };
  auto slab_prefix_matches = [&](qa::Qwen38DSpine2 &ad, int slot) {
    const std::vector<uint8_t> slab = read_slab(ad, slot);
    const std::vector<uint8_t> ser = ad.slot_state(slot).serialize();
    return slab.size() >= ser.size() &&
           std::equal(slab.begin(), slab.begin() + static_cast<std::ptrdiff_t>(ser.size()), ser.begin());
  };
  std::vector<int> marked_layers;  // declared before run_cycle: its commit callbacks capture it by reference
  // The full cycle, exactly as the engine drives it: the one-row anchor commit (its core already
  // committed S, so no eager S replay), then the eight-row block commit.
  auto run_cycle = [&](qa::Qwen38DSpine2 &ad) {
    ad.on_target_commit(0, 1, 0, [&](int l) { marked_layers.push_back(l); }, rows1.data(), false);
    ad.on_target_commit(0, 8, 0, [&](int l) { marked_layers.push_back(l); }, rows8.data());
  };

  FakeTarget ft;
  for (int i = 0; i < 5; ++i) { ft.qsa_k[i] = fab.alloc(0, 4096); ft.qsa_v[i] = fab.alloc(0, 4096); }
  for (int i = 0; i < 2; ++i) { ft.gdn_S[i] = fab.alloc(0, 4096); ft.win0[i] = fab.alloc(0, 4096); ft.win1[i] = fab.alloc(0, 4096); }

  qa::Qwen38DSpine2 ad(fab, dir, slots, 40);
  ad.reset_slot(0);  // pristine
  ad.bind_target(good_binding(fab, ft, 40));
  std::vector<std::pair<int, int>> executor_calls;  // (layer, accept_rows) as forwarded to the executor
  ad.set_eager_gdn_commit_fn([&](int, int layer, int accept, int) -> bool {
    executor_calls.push_back({layer, accept});
    return true;
  });

  // -- one-row anchor commit: the rings and committed_pos advance with its row; the eager S replay
  // does not run (a one-row step's core committed S after the row).
  ad.on_target_commit(0, 1, 0, [&](int l) { marked_layers.push_back(l); }, rows1.data(), false);
  {
    auto &st = ad.slot_state(0);
    expect(st.committed_pos == 1, "full-block GPU: the one-row anchor commit advances committed_pos");
    bool rings_ok = st.gdn_bnd.size() >= 2;
    for (int g = 0; g < 2 && rings_ok; ++g)
      rings_ok &= st.gdn_bnd[g].valid == 1 && st.gdn_bnd[g].tap_value(2, 0) == bf16r(anchors[g][0]);
    expect(rings_ok, "full-block GPU: the one-row anchor commit leaves its row in rings 0/1 (newest tap)");
  }
  expect(executor_calls.empty() && marked_layers.empty(),
         "full-block GPU: the one-row anchor commit does not run the eager GDN executor (S is already advanced)");
  // -- the eight-row block commit runs the executor and overwrites the taps.
  ad.on_target_commit(0, 8, 0, [&](int l) { marked_layers.push_back(l); }, rows8.data());
  expect(executor_calls.size() == 2 && executor_calls[0] == std::make_pair(34, 8) &&
             executor_calls[1] == std::make_pair(38, 8),
         "full-block GPU: the eight-row block commit forwards accept_rows 8 to the eager GDN executor for {34,38}");
  {
    auto &st = ad.slot_state(0);
    expect(st.committed_pos == 9, "full-block GPU: anchor(1) + block(8) reaches committed_pos 9");
    bool rings_ok = st.gdn_bnd.size() >= 2;
    for (int g = 0; g < 2 && rings_ok; ++g) {
      // commit_len >= 3 overwrites all 3 taps with the block's final 3 rows, bit-exact through bf16.
      rings_ok &= st.gdn_bnd[g].valid == 3;
      for (int t = 0; t < 3 && rings_ok; ++t)
        for (int d = 0; d < hidden && rings_ok; ++d)
          rings_ok &= st.gdn_bnd[g].tap_value(t, d) ==
                      bf16r(blocks[g][static_cast<size_t>(5 + t) * hidden + static_cast<size_t>(d)]);
    }
    expect(rings_ok, "full-block GPU: the eight-row block leaves the last 3 rows in rings 0/1, bit-exact");
    expect(st.gdn_bnd.size() >= 3 && st.gdn_bnd[2].valid == 0,
           "full-block GPU: the unused ring (2) stays pristine through the cycle");
    expect(slab_prefix_matches(ad, 0), "full-block GPU: the synced slab prefix == serialize() after both commits");
  }
  expect(marked_layers.size() == 2,
         "full-block GPU: mark_precommitted fires for both layers on the eight-row block commit only");
  const std::vector<uint8_t> slab_run1 = read_slab(ad, 0);

  // -- snapshot/restore: slot_restored adopts the synced slab without losing state.
  {
    const auto before = ad.slot_state(0).committed_pos;
    bool ok = true;
    try {
      ad.slot_restored(0);
    } catch (const std::exception &e) {
      ok = false;
      expect(false, std::string("full-block GPU: slot_restored after the cycle threw: ") + e.what());
    }
    if (ok) expect(ad.slot_state(0).committed_pos == before, "full-block GPU: slot_restored adopts the cycle state");
  }

  // -- reset to pristine: mirror reset + slab zeroed.
  ad.reset_slot(0);
  {
    auto &st = ad.slot_state(0);
    expect(st.committed_pos == 0 && st.gdn_bnd[0].valid == 0 && st.gdn_bnd[1].valid == 0,
           "full-block GPU: reset_slot returns the mirror to the pristine state");
    const std::vector<uint8_t> slab = read_slab(ad, 0);
    expect(std::all_of(slab.begin(), slab.end(), [](uint8_t x) { return x == 0; }),
           "full-block GPU: reset_slot zeroes the per-card slab");
  }

  // -- slot isolation: slot 1 was never touched by slot 0's cycle.
  expect(ad.slot_state(1).committed_pos == 0, "full-block GPU: slot 1 stays pristine while slot 0 runs its cycle");

  // -- out-of-range slots: the documented no-op guards (never a crash, never a state change).
  {
    std::vector<int> guard_calls;
    ad.set_eager_gdn_commit_fn([&](int slot, int, int, int) -> bool { guard_calls.push_back(slot); return true; });
    ad.on_target_commit(-1, 3, 0, nullptr, rows1.data());
    ad.on_target_commit(slots, 3, 0, nullptr, rows1.data());
    ad.on_target_commit(0, 0, 0, nullptr, nullptr);
    ad.reset_slot(-1);
    ad.reset_slot(slots);
    expect(guard_calls.empty() && ad.slot_state(1).committed_pos == 0 && ad.slot_state(0).committed_pos == 0,
           "full-block GPU: out-of-range slots and accept_rows=0 are no-ops");
  }

  // -- determinism across reset: re-running the identical cycle reproduces the identical slab bytes.
  {
    ad.set_eager_gdn_commit_fn([&](int, int, int, int) -> bool { return true; });
    run_cycle(ad);
    const std::vector<uint8_t> slab2 = read_slab(ad, 0);
    expect(slab2 == slab_run1, "full-block GPU: the cycle after reset reproduces bit-identical slab bytes");
  }

  // -- instance determinism: a second adapter running the same cycle produces the same slab bytes.
  {
    qa::Qwen38DSpine2 ad2(fab, dir, slots, 40);
    ad2.reset_slot(0);
    ad2.bind_target(good_binding(fab, ft, 40));
    run_cycle(ad2);
    expect(read_slab(ad2, 0) == slab_run1, "full-block GPU: a second adapter instance reproduces the slab bytes");
  }

  for (int i = 0; i < 5; ++i) { fab.release(ft.qsa_k[i]); fab.release(ft.qsa_v[i]); }
  for (int i = 0; i < 2; ++i) { fab.release(ft.gdn_S[i]); fab.release(ft.win0[i]); fab.release(ft.win1[i]); }
}

}  // namespace

// ---- 8. Draft half: the chain-only runtime surface ----
// Part 1 (always): the depth gates and slot isolation on the config-only fixture -- the adapter is
// not draft-ready (no weights, no head), so draft_chain degrades to plain decode (empty, no throw).
// Part 2 (the real pack when present): the chain runs on the card and drafts the CPU reference's tokens, while
// draft_ready() honestly stays false and draft_blocked_reason() says why (the chain does not read the
// server's own KV layout yet). The CPU-only host gate carries the chain-reference parity (chain_run vs the
// fp64 recomputation) and checks every buffer this chain hands its kernels.
void test_draft_chain_gpu(xenithium::Fabric &fab) {
  const std::string dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4/dspine2";
  const int slots = 2;

  // ---- Part 1: the gates degrade to plain decode without throwing. ----
  {
    qa::Qwen38DSpine2 ad(fab, dir, slots, 40);
    expect(!ad.draft_ready(), "draft-half: a config-only adapter is not draft-ready (no weights/head)");
    qa::Qwen38DSpine2::DraftRoute route;
    route.anchor_tok = 5;
    route.pos = 0;
    expect(ad.draft_chain(0, route, 2).empty(), "draft-half: draft_chain degrades to empty when not ready (no throw)");
    expect(ad.draft_chain(-1, route, 2).empty(), "draft-half: a negative slot degrades to empty");
    expect(ad.draft_chain(slots, route, 2).empty(), "draft-half: a slot past the end degrades to empty");
    expect(ad.draft_chain(0, route, 0).empty(), "draft-half: depth 0 degrades to empty");
    // Slot isolation: touching slot 0 leaves slot 1's record pristine.
    FakeTarget ft;
    for (int i = 0; i < 5; ++i) { ft.qsa_k[i] = fab.alloc(0, 1 << 20); ft.qsa_v[i] = fab.alloc(0, 1 << 20); }
    for (int i = 0; i < 2; ++i) { ft.gdn_S[i] = fab.alloc(0, kGdnSlotS * sizeof(float)); ft.win0[i] = fab.alloc(0, 1 << 20); ft.win1[i] = fab.alloc(0, 1 << 20); }
    ad.bind_target(good_binding(fab, ft, 40));
    ad.reset_slot(0);
    expect(ad.slot_state(0).committed_pos == 0 && ad.slot_state(1).committed_pos == 0,
           "draft-half: slot records are independent (isolation)");
    for (int i = 0; i < 5; ++i) { fab.release(ft.qsa_k[i]); fab.release(ft.qsa_v[i]); }
    for (int i = 0; i < 2; ++i) { fab.release(ft.gdn_S[i]); fab.release(ft.win0[i]); fab.release(ft.win1[i]); }
  }

  // ---- Part 2: the real pack (when present) -- the shipped honest readiness state. ----
  const char *pack_env = std::getenv("XENITHIUM_DSPINE2_PACK");
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "/root";
  const std::string pack = pack_env ? pack_env : home + "/models-src/Qwen4-35B-A3B-DSpine2-b8-bline";
  std::ifstream pf(pack + "/config.json");
  if (!pf.good()) {
    std::printf("[SKIP] draft-half: no DSpine2 pack at %s (set XENITHIUM_DSPINE2_PACK) -- "
                "the host gate carries the chain-reference parity\n",
                pack.c_str());
    return;
  }
  {
    qa::Qwen38DSpine2 ad(fab, pack, slots, 40);
    ad.load_weights();
    const int V = ad.config().vocab_size, H = ad.config().hidden_size;
    // Deterministic synthetic head: the embed table [vocab][H] bf16 in PINNED host memory
    // (fab.alloc_host = zeMemAllocHost, the same mechanism the adapter's own read-back buffers
    // use); lm is a non-null placeholder -- bind_head checks the pointer only. Values in a
    // controlled range (no NaN/Inf bit patterns).
    const size_t embed_elems = static_cast<size_t>(V) * H;
    uint16_t *embed_pinned = static_cast<uint16_t *>(fab.alloc_host(embed_elems * sizeof(uint16_t)));
    for (size_t i = 0; i < embed_elems; ++i) {
      uint64_t x = (i + 1u) * 0x9E3779B97F4A7C15ull;
      x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
      const uint32_t mant = static_cast<uint32_t>(x & 0x7Fu);  // 7-bit mantissa
      const uint32_t sign = static_cast<uint32_t>((x >> 63) & 1u);
      embed_pinned[i] = static_cast<uint16_t>((sign << 15) | (127u << 7) | mant);  // exponent 127: |v| in [1, 2)
    }
    // D1: a REAL lm_head table -- the chain scores it (D1 lm scoring + D9 full-vocab pass-1), so a
    // null placeholder would degrade the chain to empty. Deterministic synthetic values distinct from
    // embed (different hash stride), exponent 127 so |v| in [1, 2) (no NaN/Inf bit patterns). Packed
    // with pack_dense_bf16 -- the tile layout the device's lm_tiles_unpack inverts exactly. The packed
    // buffer is fabric-managed (freed with the Fabric); lm_rm is freed once packed.
    const size_t lm_elems = static_cast<size_t>(V) * H;
    uint16_t *lm_packed = static_cast<uint16_t *>(fab.alloc_host(lm_elems * sizeof(uint16_t)));
    {
      std::vector<uint16_t> lm_rm(lm_elems);  // row-major [vocab][H] bf16
      for (size_t i = 0; i < lm_elems; ++i) {
        uint64_t x = (i + 1u) * 0xD1B54A32D192ED03ull;  // lm stride: distinct from embed's golden ratio
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
        const uint32_t mant = static_cast<uint32_t>(x & 0x7Fu);  // 7-bit mantissa
        const uint32_t sign = static_cast<uint32_t>((x >> 63) & 1u);
        lm_rm[i] = static_cast<uint16_t>((sign << 15) | (127u << 7) | mant);  // exponent 127: |v| in [1, 2)
      }
      xenithium::kernels::pack_dense_bf16(lm_rm.data(), V, H, lm_packed);
    }
    xenithium::kernels::DenseWeights real_lm;  // packed bf16 [vocab][H]
    real_lm.w = lm_packed;
    real_lm.kind = xenithium::kernels::DenseKind::bf16;
    real_lm.n = V;
    real_lm.k = H;
    qa::Qwen38DSpine2::HeadTables ht;
    ht.hidden = H;
    ht.vocab = V;
    ht.embed.push_back(reinterpret_cast<const bf16 *>(embed_pinned));
    ht.lm.push_back(&real_lm);
    ad.bind_head(ht);
    // The SHIPPED honest state: weights + head are bound, yet the orchestration is not landed.
    expect(!ad.draft_ready(), "draft-half: shipped honest state -- weights + head bound, still NOT draft-ready (orchestration not landed)");
    const char *why = ad.draft_blocked_reason();
    expect(why != nullptr && std::string(why).find("orchestration") != std::string::npos,
           "draft-half: the named blocked reason is the real one (device orchestration not landed)");

    // One full block on each route over seeded target state. The expected tokens are chain_ref::chain_run's over the same
    // pack and inputs -- regenerated post-D1 (D1 lm scoring + D9 full-vocab pass-1 replaced the stale embed-scored
    // values); the card's draft reproduces them deterministically (each route is drafted twice, bit-identical).
    const auto seeded = [](uint64_t i, uint64_t seed) {
      uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull + seed * 0xD1B54A32D192ED03ull;
      x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
      return static_cast<float>(static_cast<int64_t>(x % 2001) - 1000) * 1e-3f;
    };
    auto &q = fab.compute(0);
    const auto put_bf16 = [&](void *dst, size_t n, uint64_t seed) {
      std::vector<bf16> v(n);
      for (size_t i = 0; i < n; ++i) v[i] = bf16(seeded(i, seed));
      q.memcpy(dst, v.data(), n * sizeof(bf16)).wait_and_throw();
    };
    const size_t kv = static_cast<size_t>(64) * ad.config().num_kv_heads * ad.config().head_dim;  // 64 committed tokens
    FakeTarget ft;
    for (int i = 0; i < 5; ++i) {
      ft.qsa_k[i] = fab.alloc(0, kv * sizeof(bf16));
      ft.qsa_v[i] = fab.alloc(0, kv * sizeof(bf16));
      put_bf16(ft.qsa_k[i], kv, 200 + i);
      put_bf16(ft.qsa_v[i], kv, 300 + i);
    }
    std::vector<std::vector<float>> boundary(2, std::vector<float>(static_cast<size_t>(3) * H));
    for (int i = 0; i < 2; ++i) {
      std::vector<float> s(kGdnSlotS);
      for (size_t j = 0; j < s.size(); ++j) s[j] = 0.1f * seeded(j, 100 + i);
      ft.gdn_S[i] = fab.alloc(0, s.size() * sizeof(float));
      q.memcpy(ft.gdn_S[i], s.data(), s.size() * sizeof(float)).wait_and_throw();
      ft.win0[i] = fab.alloc(0, 4096);
      ft.win1[i] = fab.alloc(0, 4096);
      for (size_t j = 0; j < boundary[i].size(); ++j) boundary[i][j] = seeded(j, 500 + i);
    }
    put_bf16(ad.step_features(0), static_cast<size_t>(ad.feature_cols()), 400);
    ad.bind_target(good_binding(fab, ft, 40));

    struct Route {
      const char *what;
      int pos;
      bool after_commit;  // the aux capture and three boundary rows are present
      std::vector<int32_t> tokens;
    };
    const Route routes[] = {{"the first draft", 0, false, {20133, 33093, 187106, 225694, 18383, 142968, 90231}},
                            {"64 committed tokens", 64, false, {203842, 44974, 63407, 116215, 110849, 147478, 35860}},
                            {"after a commit", 64, true, {203842, 128096, 103222, 115481, 182317, 51910, 53547}}};
    for (const Route &r : routes) {
      const float *rows[2] = {boundary[0].data(), boundary[1].data()};
      if (r.after_commit) ad.on_target_commit(0, 3, 0, [](int) {}, rows);
      qa::Qwen38DSpine2::DraftRoute route;
      route.anchor_tok = 5;
      route.anchor_row = r.after_commit ? 0 : -1;
      route.aux_valid = r.after_commit;
      route.pos = r.pos;
      for (int call = 1; call <= 2; ++call) {
        const std::vector<int32_t> got = ad.draft_chain(0, route, static_cast<int>(r.tokens.size()));
        std::string list;
        for (const int32_t tok : got) list += " " + std::to_string(tok);
        expect(got == r.tokens, std::string("draft-half: the chain on the card drafts the CPU reference's tokens (") + r.what + ", call " +
                                    std::to_string(call) + "; got" + list + ")");
      }
    }
    // The route's advanced GDN state replaces the bound committed state per eager layer: a perturbed
    // S must change the drafts (the chain reads the route's state, not the bound one).
    {
      qa::Qwen38DSpine2::DraftRoute route;
      route.anchor_tok = 5;
      route.pos = 64;
      const std::vector<int32_t> bound = ad.draft_chain(0, route, 7);
      std::vector<void *> perturbed(2);
      for (int i = 0; i < 2; ++i) {
        std::vector<float> s(kGdnSlotS);
        q.memcpy(s.data(), ft.gdn_S[i], s.size() * sizeof(float)).wait_and_throw();
        for (auto &v : s) v += 0.5f;
        perturbed[i] = fab.alloc(0, s.size() * sizeof(float));
        q.memcpy(perturbed[i], s.data(), s.size() * sizeof(float)).wait_and_throw();
        route.gdn_S[i] = static_cast<const float *>(perturbed[i]);
      }
      const std::vector<int32_t> with_state = ad.draft_chain(0, route, 7);
      expect(with_state != bound,
             "draft-half: the chain reads the route's advanced GDN state (a perturbed S changes the drafts)");
      for (int i = 0; i < 2; ++i) fab.release(perturbed[i]);
    }
    // ---- Gates: device orchestration + the zero-KV contract ---------------------------------------
    {
      // (a) Device-orchestration assertion: the load-time derived cache makes per-pass weight
      // re-derivation ZERO, and the per-pass host<->device traffic is the fixed named-readback set
      // (identical across passes -- no per-step growth, no re-derivation drift).
      ad.reset_draft_counters();
      qa::Qwen38DSpine2::DraftRoute route;
      route.anchor_tok = 5;
      route.pos = 64;
      const std::vector<int32_t> p1 = ad.draft_chain(0, route, 7);
      const int64_t rt1 = ad.draft_round_trips();
      const std::vector<int32_t> p2 = ad.draft_chain(0, route, 7);
      const int64_t rt2 = ad.draft_round_trips() - rt1;
      expect(ad.draft_derived_fallbacks() == 0,
             "the card path never re-derives weights per pass (the derived cache always hits)");
      expect(rt1 == rt2 && rt1 > 0,
             "per-pass host<->device traffic is the fixed named-readback set (identical across passes)");
      expect(!p1.empty() && p1 == p2,
             "determinism -- two passes over the same state draft bit-identical tokens");

      // (b) Zero-KV: the chain reads the target's GDN S READ-ONLY -- S is unchanged across a pass.
      std::vector<float> s_before(kGdnSlotS), s_after(kGdnSlotS);
      q.memcpy(s_before.data(), ft.gdn_S[0], s_before.size() * sizeof(float)).wait_and_throw();
      ad.draft_chain(0, route, 7);
      q.memcpy(s_after.data(), ft.gdn_S[0], s_after.size() * sizeof(float)).wait_and_throw();
      expect(s_before == s_after,
             "zero-KV: the chain reads the target GDN S read-only (S unchanged by a draft pass)");

      // (c) bf16 boundary taps live in the per-slot slab: the commit wrote them there and the chain
      // reads the slab in place (no draft KV pool, no per-layer upload).
      const auto &snap = ad.slot_state(0);
      const size_t taps_off = 8u * sizeof(uint32_t) + sizeof(int64_t) +
                              static_cast<size_t>(snap.hidden) * sizeof(uint16_t) +
                              static_cast<size_t>(snap.d_sp) * sizeof(uint16_t);
      const auto pieces = ad.snap_pieces(0, 0);
      bool slab_ok = pieces.size() == 1;
      if (slab_ok) {
        const uint8_t *slab = static_cast<const uint8_t *>(pieces[0].first);
        const size_t stride = sizeof(int32_t) + 3u * static_cast<size_t>(snap.hidden) * sizeof(uint16_t);
        for (int g = 0; g < snap.num_gdn && slab_ok; ++g) {
          // The ring stores a valid int32 before its taps; probe both candidate offsets and report which
          // (if any) matches the host mirror, so the layout is proven rather than assumed.
          const uint8_t *ring_base = slab + taps_off + static_cast<size_t>(g) * stride;
          std::vector<uint16_t> at_valid(3 * snap.hidden), at_taps(3 * snap.hidden);
          q.memcpy(at_valid.data(), ring_base, at_valid.size() * sizeof(uint16_t)).wait_and_throw();
          q.memcpy(at_taps.data(), ring_base + sizeof(int32_t), at_taps.size() * sizeof(uint16_t)).wait_and_throw();
          const bool match_taps = at_taps == snap.gdn_bnd[static_cast<size_t>(g)].taps_bf16;
          const bool match_valid = at_valid == snap.gdn_bnd[static_cast<size_t>(g)].taps_bf16;
          std::printf("[slab] ring %d: valid=%d match@taps(+4)=%d match@valid(+0)=%d host[0..2]=%u,%u,%u dev_taps[0..2]=%u,%u,%u\n",
                      g, snap.gdn_bnd[static_cast<size_t>(g)].valid, static_cast<int>(match_taps),
                      static_cast<int>(match_valid), static_cast<unsigned>(snap.gdn_bnd[static_cast<size_t>(g)].taps_bf16[0]),
                      static_cast<unsigned>(snap.gdn_bnd[static_cast<size_t>(g)].taps_bf16[1]),
                      static_cast<unsigned>(snap.gdn_bnd[static_cast<size_t>(g)].taps_bf16[2]),
                      static_cast<unsigned>(at_taps[0]), static_cast<unsigned>(at_taps[1]), static_cast<unsigned>(at_taps[2]));
          slab_ok = match_taps;
        }
      }
      expect(slab_ok, "zero-KV: bf16 boundary taps live in the per-slot slab (device bits == host mirror)");
    }
    for (int i = 0; i < 5; ++i) { fab.release(ft.qsa_k[i]); fab.release(ft.qsa_v[i]); }
    for (int i = 0; i < 2; ++i) { fab.release(ft.gdn_S[i]); fab.release(ft.win0[i]); fab.release(ft.win1[i]); }
    fab.release(embed_pinned);
  }

  // ---- Part 3: the server's paged state on the card. ----
  // A paged int8 binding lands the orchestration (draft-ready), the chain reads the REQUESTED slot's
  // GDN state and the slot's translated pages -- slot 0 and slot 1 draft different tokens, and each
  // of KV / GDN selection is isolated -- while malformed state fails by name.
  {
    qa::Qwen38DSpine2 ad(fab, pack, slots, 40);
    ad.load_weights();
    const int V = ad.config().vocab_size, H = ad.config().hidden_size;
    const int hkv = ad.config().num_kv_heads, hd = ad.config().head_dim;  // the pack's contract: 2 x 256
    const int pt = 64;                                                     // one page covers the route's 64 tokens
    // The synthetic head, exactly as Part 2's (pinned embed, placeholder lm).
    const size_t embed_elems = static_cast<size_t>(V) * H;
    uint16_t *embed_pinned = static_cast<uint16_t *>(fab.alloc_host(embed_elems * sizeof(uint16_t)));
    for (size_t i = 0; i < embed_elems; ++i) {
      uint64_t x = (i + 1u) * 0x9E3779B97F4A7C15ull;
      x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
      const uint32_t mant = static_cast<uint32_t>(x & 0x7Fu);
      const uint32_t sign = static_cast<uint32_t>((x >> 63) & 1u);
      embed_pinned[i] = static_cast<uint16_t>((sign << 15) | (127u << 7) | mant);
    }
    // D1: a REAL lm_head table (as Part 2's) -- the chain scores it, so a null placeholder would
    // degrade the chain to empty. Deterministic synthetic values, packed for the device's lm_tiles_unpack.
    const size_t lm_elems = static_cast<size_t>(V) * H;
    uint16_t *lm_packed = static_cast<uint16_t *>(fab.alloc_host(lm_elems * sizeof(uint16_t)));
    {
      std::vector<uint16_t> lm_rm(lm_elems);  // row-major [vocab][H] bf16
      for (size_t i = 0; i < lm_elems; ++i) {
        uint64_t x = (i + 1u) * 0xD1B54A32D192ED03ull;  // lm stride: distinct from embed's golden ratio
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
        const uint32_t mant = static_cast<uint32_t>(x & 0x7Fu);  // 7-bit mantissa
        const uint32_t sign = static_cast<uint32_t>((x >> 63) & 1u);
        lm_rm[i] = static_cast<uint16_t>((sign << 15) | (127u << 7) | mant);  // exponent 127: |v| in [1, 2)
      }
      xenithium::kernels::pack_dense_bf16(lm_rm.data(), V, H, lm_packed);
    }
    xenithium::kernels::DenseWeights real_lm;  // packed bf16 [vocab][H]
    real_lm.w = lm_packed;
    real_lm.kind = xenithium::kernels::DenseKind::bf16;
    real_lm.n = V;
    real_lm.k = H;
    qa::Qwen38DSpine2::HeadTables ht;
    ht.hidden = H;
    ht.vocab = V;
    ht.embed.push_back(reinterpret_cast<const bf16 *>(embed_pinned));
    ht.lm.push_back(&real_lm);
    ad.bind_head(ht);

    auto &q = fab.compute(0);
    const auto seeded = [](uint64_t i, uint64_t seed) {
      uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull + seed * 0xD1B54A32D192ED03ull;
      x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
      return static_cast<float>(static_cast<int64_t>(x % 2001) - 1000) * 1e-3f;
    };
    // The server's resident paged int8 KV: two physical pages, one logical page per slot, distinct codes
    // and positive per-(token, kv head) scales -- the server's int8 contract (s = amax / 127).
    const size_t kpb = static_cast<size_t>(hkv) * pt * hd;  // one byte per element
    const size_t kpf = static_cast<size_t>(hkv) * pt;       // one fp32 scale per (token, kv head)
    int32_t *table = static_cast<int32_t *>(fab.alloc(0, 2 * sizeof(int32_t)));
    void *kpool = fab.alloc(0, 2 * kpb), *vpool = fab.alloc(0, 2 * kpb);
    void *ksc = fab.alloc(0, 2 * kpf * sizeof(float)), *vsc = fab.alloc(0, 2 * kpf * sizeof(float));
    const auto put_kv = [&](uint64_t code_seed, uint64_t scale_seed) {
      std::vector<uint8_t> codes(2 * kpb), vcodes(2 * kpb);
      std::vector<float> scales(2 * kpf), vscales(2 * kpf);
      // Head-major rows within a page, as the kernel indexes them (qsa.hpp: [pages][hkv][64][256]
      // codes, [pages][hkv][64] scales; qsa.cpp: (pages[tok / 64] * hkv + kh) * 64 + tok % 64).
      for (size_t phys = 0; phys < 2; ++phys)
        for (size_t tok = 0; tok < static_cast<size_t>(pt); ++tok)
          for (int kh = 0; kh < hkv; ++kh) {
            const size_t base = phys * kpb + (static_cast<size_t>(kh) * pt + tok) * static_cast<size_t>(hd);
            for (int d = 0; d < hd; ++d) {
              codes[base + d] = static_cast<uint8_t>(static_cast<int>(seeded(base + d, code_seed) * 127.f));
              vcodes[base + d] = static_cast<uint8_t>(static_cast<int>(seeded(base + d, code_seed + 11) * 127.f));
            }
            const size_t so = phys * kpf + static_cast<size_t>(kh) * pt + tok;
            scales[so] = 0.01f + 0.005f * std::fabs(seeded(so, scale_seed));
            vscales[so] = 0.02f + 0.005f * std::fabs(seeded(so, scale_seed + 5));
          }
      q.memcpy(kpool, codes.data(), codes.size()).wait_and_throw();
      q.memcpy(vpool, vcodes.data(), vcodes.size()).wait_and_throw();
      q.memcpy(ksc, scales.data(), scales.size() * sizeof(float)).wait_and_throw();
      q.memcpy(vsc, vscales.data(), vscales.size() * sizeof(float)).wait_and_throw();
    };
    put_kv(200, 300);
    {
      const int32_t t[2] = {0, 1};  // slot 0 -> physical 0, slot 1 -> physical 1
      q.memcpy(table, t, 2 * sizeof(int32_t)).wait_and_throw();
    }
    // Two slots' GDN state in one buffer per ring: slot 1 is slot 0's state SIGN-FLIPPED at full
    // scale -- the maximal structural difference the WY state kernel can show (the gated base_scale
    // attenuates it, so a weak random difference would not flip the tail's token selection).
    const size_t state = kGdnSlotS;
    FakeTarget ft;
    std::vector<std::vector<float>> gdn_host(2, std::vector<float>(2 * state));
    for (int i = 0; i < 2; ++i) {
      for (size_t j = 0; j < state; ++j) gdn_host[i][j] = seeded(j, 100 + i);
      for (size_t j = 0; j < state; ++j) gdn_host[i][state + j] = -seeded(j, 100 + i);
      ft.gdn_S[i] = fab.alloc(0, gdn_host[i].size() * sizeof(float));
      q.memcpy(ft.gdn_S[i], gdn_host[i].data(), gdn_host[i].size() * sizeof(float)).wait_and_throw();
      ft.win0[i] = fab.alloc(0, 2 * (2048 * 3) * sizeof(bf16));
      ft.win1[i] = fab.alloc(0, 2 * (2048 * 3) * sizeof(bf16));
    }
    for (int i = 0; i < 5; ++i) { ft.qsa_k[i] = kpool; ft.qsa_v[i] = vpool; }  // the flat pointers the paged path replaces
    auto tb = good_binding(fab, ft, 40);
    tb.qsa.present = true;
    tb.qsa.kv = 1;  // int8 codes
    tb.qsa.hkv = hkv;
    tb.qsa.head_dim = hd;
    tb.qsa.page_tokens = pt;
    tb.qsa.slot_pages = 1;
    tb.qsa.pool_pages = 2;
    tb.qsa.pages = table;
    for (int i = 0; i < 5; ++i) {  // every QSA tap: the shared synthetic pool stands in for each layer's own
      tb.qsa.ks[static_cast<size_t>(i)] = static_cast<const float *>(ksc);
      tb.qsa.vs[static_cast<size_t>(i)] = static_cast<const float *>(vsc);
    }
    tb.qsa.k_page_bytes = kpb;
    tb.qsa.v_page_bytes = kpb;
    tb.qsa.k_page_floats = kpf;
    tb.qsa.v_page_floats = kpf;
    ad.bind_target(tb);
    expect(ad.draft_ready(), "paged-server: a paged binding lands the orchestration (draft-ready)");
    expect(ad.draft_blocked_reason() == nullptr, "paged-server: no blocked reason once the paged state is bound");
    const auto put_bf16 = [&](void *dst, size_t n, uint64_t seed) {
      std::vector<bf16> v(n);
      for (size_t i = 0; i < n; ++i) v[i] = bf16(seeded(i, seed));
      q.memcpy(dst, v.data(), n * sizeof(bf16)).wait_and_throw();
    };
    put_bf16(ad.step_features(0), static_cast<size_t>(ad.feature_cols()), 400);

    qa::Qwen38DSpine2::DraftRoute route;
    route.anchor_tok = 5;
    route.anchor_row = -1;
    route.aux_valid = false;
    route.pos = 64;  // the 64 committed tokens = exactly one logical page
    const int depth = static_cast<int>(ad.config().block_proposals());
    const std::vector<int32_t> t0 = ad.draft_chain(0, route, depth);
    const std::vector<int32_t> t1 = ad.draft_chain(1, route, depth);
    expect(t0.size() == static_cast<size_t>(depth) && t1.size() == static_cast<size_t>(depth),
           "paged-server: both slots draft a full block");
    expect(t0 != t1, "paged-server: slot 0 and slot 1 read different state (different drafts)");
    // Isolate the GDN selection: the SAME physical page for both slots, distinct GDN states -> still different.
    {
      const int32_t t[2] = {0, 0};
      q.memcpy(table, t, 2 * sizeof(int32_t)).wait_and_throw();
    }
    expect(ad.draft_chain(0, route, depth) != ad.draft_chain(1, route, depth),
           "paged-server: with identical KV pages, distinct per-slot GDN state still drafts different tokens");
    // Isolate the KV selection: distinct pages, the SAME GDN state in both slots -> different.
    put_kv(200, 300);
    {
      const int32_t t[2] = {0, 1};
      q.memcpy(table, t, 2 * sizeof(int32_t)).wait_and_throw();
      for (int i = 0; i < 2; ++i) {  // slot 1's GDN state = slot 0's
        for (size_t j = 0; j < state; ++j) gdn_host[i][state + j] = gdn_host[i][j];
        q.memcpy(ft.gdn_S[i], gdn_host[i].data(), gdn_host[i].size() * sizeof(float)).wait_and_throw();
      }
    }
    expect(ad.draft_chain(0, route, depth) != ad.draft_chain(1, route, depth),
           "paged-server: with identical GDN state, the slot's own pages still draft different tokens");

    // Malformed state fails by name (host-side validation; the card is not involved).
    auto bad = tb;
    bad.qsa.kv = 2;  // i8v4: not supported by the chain input contract
    throws_with([&] { qa::Qwen38DSpine2::check_server_qsa(ad.config(), bad.qsa); }, "not supported", "paged-server: i8v4 KV");
    qa::ChainOps ops;
    ops.alloc = [&](size_t n) { return fab.alloc(0, n); };
    ops.release = [&](void *p) { fab.release(p); };
    ops.copy = [&](void *d, const void *s, size_t n) { q.memcpy(d, s, n).wait_and_throw(); };
    ops.zero = [&](void *d, size_t n) { q.memset(d, 0, n).wait_and_throw(); };
    {
      const int32_t t[2] = {0, 99};  // a foreign page entry
      q.memcpy(table, t, 2 * sizeof(int32_t)).wait_and_throw();
    }
    throws_with(
        [&] {
          void *a = nullptr, *b = nullptr;
          qa::translate_paged_qsa_kv(ops, tb.qsa, 0, 1, {0, 17}, kpool, vpool, a, b);
        },
        "outside the pool's 2 pages", "paged-server: a foreign page entry");

    fab.release(table);
    fab.release(kpool);
    fab.release(vpool);
    fab.release(ksc);
    fab.release(vsc);
    for (int i = 0; i < 2; ++i) { fab.release(ft.gdn_S[i]); fab.release(ft.win0[i]); fab.release(ft.win1[i]); }
    fab.release(embed_pinned);
  }

  // ---- Part 4 (F-1): the target deployment's int8-stored lm_head is accepted and scored. ----
  // The server's default DeployParams (dense_bytes = 1) store the target's lm_head on-card as int8
  // codes with one fp32 scale per row (arch.cpp's rows-split lm_head, quantised at load); D1's
  // validation used to reject that storage and the chain degraded on every call -- the class that
  // crashed the post-repair server at startup. The same logical table is fed both ways:
  // packed bf16 tiles (the proven path) and packed int8 codes whose dequantised rows are
  // BIT-IDENTICAL (code * 2^-2 is exact in bf16), so the card's drafts must be identical across the
  // two storages. A malformed int8 pack (no scales) fails DenseWeights::valid() and falls into the
  // same named degrade path as Part 1's gates -- empty, never a throw.
  {
    qa::Qwen38DSpine2 adb(fab, pack, slots, 40);  // bf16-stored reference head
    qa::Qwen38DSpine2 adi(fab, pack, slots, 40);  // int8-stored head (the deployment default)
    adb.load_weights();
    adi.load_weights();
    const int V = adi.config().vocab_size, H = adi.config().hidden_size;
    const auto seeded = [](uint64_t i, uint64_t seed) {
      uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull + seed * 0xD1B54A32D192ED03ull;
      x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
      return static_cast<float>(static_cast<int64_t>(x % 2001) - 1000) * 1e-3f;
    };
    auto &q = fab.compute(0);
    const auto put_bf16 = [&](void *dst, size_t n, uint64_t seed) {
      std::vector<bf16> v(n);
      for (size_t i = 0; i < n; ++i) v[i] = bf16(seeded(i, seed));
      q.memcpy(dst, v.data(), n * sizeof(bf16)).wait_and_throw();
    };
    // The embed table: as Part 2's (pinned host, one for both adapters).
    const size_t embed_elems = static_cast<size_t>(V) * H;
    uint16_t *embed_pinned = static_cast<uint16_t *>(fab.alloc_host(embed_elems * sizeof(uint16_t)));
    for (size_t i = 0; i < embed_elems; ++i) {
      uint64_t x = (i + 1u) * 0x9E3779B97F4A7C15ull;
      x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
      const uint32_t mant = static_cast<uint32_t>(x & 0x7Fu);
      const uint32_t sign = static_cast<uint32_t>((x >> 63) & 1u);
      embed_pinned[i] = static_cast<uint16_t>((sign << 15) | (127u << 7) | mant);
    }
    // The logical lm table: every element = code * 2^-2 with code in [-127, 127] -- exact in bf16,
    // so the dequantised int8 rows are bit-identical to the bf16 tiles' rows (no rounding anywhere).
    const size_t lm_elems = static_cast<size_t>(V) * H;
    std::vector<int8_t> codes(lm_elems);
    std::vector<uint16_t> lm_rm(lm_elems);
    for (size_t i = 0; i < lm_elems; ++i) {
      uint64_t x = (i + 1u) * 0xD1B54A32D192ED03ull;  // lm stride: distinct from embed's
      x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
      const int c = static_cast<int>(x % 255u) - 127;
      codes[i] = static_cast<int8_t>(c);
      lm_rm[i] = ds2::f32_to_bf16_bits(static_cast<float>(c) * 0.25f);
    }
    uint16_t *lm_bf16_packed = static_cast<uint16_t *>(fab.alloc_host(lm_elems * sizeof(uint16_t)));
    xenithium::kernels::pack_dense_bf16(lm_rm.data(), V, H, lm_bf16_packed);
    int8_t *lm_i8_packed = static_cast<int8_t *>(fab.alloc_host(lm_elems));
    xenithium::kernels::pack_dense_i8(codes.data(), V, H, lm_i8_packed);
    float *lm_scales = static_cast<float *>(fab.alloc_host(static_cast<size_t>(V) * sizeof(float)));
    for (int r = 0; r < V; ++r) lm_scales[r] = 0.25f;  // a power of two: the dequantisation is exact
    xenithium::kernels::DenseWeights lm_bf16w;  // packed bf16 [vocab][H]
    lm_bf16w.w = lm_bf16_packed;
    lm_bf16w.kind = xenithium::kernels::DenseKind::bf16;
    lm_bf16w.n = V;
    lm_bf16w.k = H;
    xenithium::kernels::DenseWeights lm_i8w;  // packed int8 codes + one fp32 scale per row
    lm_i8w.w = lm_i8_packed;
    lm_i8w.kind = xenithium::kernels::DenseKind::i8;
    lm_i8w.n = V;
    lm_i8w.k = H;
    lm_i8w.scale = lm_scales;
    const auto bind_head = [&](qa::Qwen38DSpine2 &ad, const xenithium::kernels::DenseWeights &w) {
      qa::Qwen38DSpine2::HeadTables ht;
      ht.hidden = H;
      ht.vocab = V;
      ht.embed.push_back(reinterpret_cast<const bf16 *>(embed_pinned));
      ht.lm.push_back(&w);
      ad.bind_head(ht);
    };
    bind_head(adb, lm_bf16w);
    bind_head(adi, lm_i8w);
    // The seeded target state, shared by both adapters (flat binding, as Part 2): identical KV /
    // GDN / features, so the ONLY difference between the two chain runs is the lm_head storage.
    const size_t kv = static_cast<size_t>(64) * adi.config().num_kv_heads * adi.config().head_dim;
    FakeTarget ft;
    for (int i = 0; i < 5; ++i) {
      ft.qsa_k[i] = fab.alloc(0, kv * sizeof(bf16));
      ft.qsa_v[i] = fab.alloc(0, kv * sizeof(bf16));
      put_bf16(ft.qsa_k[i], kv, 200 + i);
      put_bf16(ft.qsa_v[i], kv, 300 + i);
    }
    for (int i = 0; i < 2; ++i) {
      std::vector<float> s(kGdnSlotS);
      for (size_t j = 0; j < s.size(); ++j) s[j] = 0.1f * seeded(j, 100 + i);
      ft.gdn_S[i] = fab.alloc(0, s.size() * sizeof(float));
      q.memcpy(ft.gdn_S[i], s.data(), s.size() * sizeof(float)).wait_and_throw();
      ft.win0[i] = fab.alloc(0, 4096);
      ft.win1[i] = fab.alloc(0, 4096);
    }
    put_bf16(adb.step_features(0), static_cast<size_t>(adb.feature_cols()), 400);
    put_bf16(adi.step_features(0), static_cast<size_t>(adi.feature_cols()), 400);
    adb.bind_target(good_binding(fab, ft, 40));
    adi.bind_target(good_binding(fab, ft, 40));
    qa::Qwen38DSpine2::DraftRoute route;
    route.anchor_tok = 5;
    route.anchor_row = -1;
    route.aux_valid = false;
    route.pos = 0;
    const int depth = static_cast<int>(adi.config().block_proposals());
    const std::vector<int32_t> t_bf16 = adb.draft_chain(0, route, depth);
    const std::vector<int32_t> t_i8 = adi.draft_chain(0, route, depth);
    const std::vector<int32_t> t_i8b = adi.draft_chain(0, route, depth);
    expect(!t_bf16.empty() && t_bf16.size() == static_cast<size_t>(depth),
           "int8-lm: the bf16 reference storage drafts a full block");
    expect(!t_i8.empty() && t_i8.size() == static_cast<size_t>(depth),
           "int8-lm: the deployment-default int8 storage drafts a full block (no degrade)");
    expect(t_i8 == t_i8b, "int8-lm: the card's draft is deterministic across calls (int8 storage)");
    expect(t_i8 == t_bf16, "int8-lm: int8 storage drafts the IDENTICAL tokens to bf16 storage (exact dequantisation)");
    for (int i = 0; i < 5; ++i) { fab.release(ft.qsa_k[i]); fab.release(ft.qsa_v[i]); }
    for (int i = 0; i < 2; ++i) { fab.release(ft.gdn_S[i]); fab.release(ft.win0[i]); fab.release(ft.win1[i]); }
    fab.release(embed_pinned);
  }
}


// ---- 8b. Synthetic draft chain on the card (always, no pack) ---------------------------------------
// Runs the PRODUCT chain -- run_draft_chain over card_chain_ops, the very construction draft_chain binds
// -- on small synthetic weights and checks its tokens equal chain_ref::chain_run's. The shared fixture
// (tests/dspine2_chain_fixture.hpp, the host gate's too) materialises the weights as named device
// tensors -- one per entry of tensor_contract(cfg, bline_converted), packed exactly as the loader
// stores them -- and the target state once for the reference and once in card memory. This is the
// card-side parity the real-pack gate cannot carry in CI (no pack, no $HOME).
void test_synthetic_chain_gpu(xenithium::Fabric &fab) {
  const ds2_fixture::Fixture f = ds2_fixture::build();
  const cr::ChainOut ref = ds2_fixture::reference_run(f);
  const ds2::DSpine2Config &cfg = f.cfg;
  const int H = cfg.hidden_size;
  const int vocab = cfg.vocab_size;
  auto &q = fab.compute(0);

  auto tok_list = [](const std::vector<int32_t> &v) {
    std::string s;
    for (const int32_t t : v) s += " " + std::to_string(t);
    return s;
  };
  // host floats (the fixture's fill is bf16-rounded) -> device bf16; fp32 state -> device fp32 as-is
  auto up_bf16 = [&](const std::vector<float> &src) {
    std::vector<uint16_t> bits(src.size());
    for (size_t i = 0; i < src.size(); ++i) bits[i] = ds2::f32_to_bf16_bits(src[i]);
    void *d = fab.alloc(0, bits.size() * sizeof(uint16_t));
    q.memcpy(d, bits.data(), bits.size() * sizeof(uint16_t)).wait_and_throw();
    return d;
  };
  auto up_f32 = [&](const std::vector<float> &src) {
    void *d = fab.alloc(0, src.size() * sizeof(float));
    q.memcpy(d, src.data(), src.size() * sizeof(float)).wait_and_throw();
    return d;
  };

  std::vector<void *> keep;  // every device/pinned allocation, freed at the end

  // 1. the weights: one device tensor per contract entry, the blob's bytes uploaded as the loader stores them.
  const auto specs = dsl::tensor_contract(cfg, dsl::PackLayout::bline_converted);
  const auto blobs = ds2_fixture::contract_blobs(f);
  std::map<std::string, xenithium::load::DeviceTensor> weights;
  for (size_t i = 0; i < blobs.size(); ++i) {
    const dsl::TensorSpec &t = specs[i];
    const ds2_fixture::Blob &b = blobs[i];
    void *d = fab.alloc(0, b.bytes.size());
    q.memcpy(d, b.bytes.data(), b.bytes.size()).wait_and_throw();
    keep.push_back(d);
    xenithium::load::DeviceTensor &w = weights[t.name];
    w.store = t.store;
    int64_t numel = 1;
    for (const int64_t dim : t.shape) numel *= dim;
    w.rows = t.shape[0];
    w.cols = numel / t.shape[0];
    w.bytes = b.bytes.size();
    w.ptr = static_cast<const uint8_t *>(d);
  }
  const auto lookup = [&weights](const std::string &name) -> const xenithium::load::DeviceTensor & {
    return weights.at(name);
  };
  const qa::ChainOps ops = qa::card_chain_ops(fab, 0, lookup);

  // 2. the target state, once in card memory (the reference above already consumed f.in on the host).
  ds2::DSpine2TargetView view;
  view.num_qsa = static_cast<int>(cfg.qsa_target_layers.size());
  for (int i = 0; i < view.num_qsa; ++i) view.qsa_layers[i] = cfg.qsa_target_layers[i];
  for (int li = 0; li < view.num_qsa; ++li) {
    void *k = up_bf16(f.in.qsa_k_tgt[li]);
    void *v = up_bf16(f.in.qsa_v_tgt[li]);
    view.qsa_k_cache[li] = k;
    view.qsa_v_cache[li] = v;
    keep.push_back(k);
    keep.push_back(v);
  }
  view.num_gdn = 2;  // eager GDN layers {1, 2} -> rings {0, 1} (cfg.gdn_layer_map = {-1, 1, 2})
  view.gdn_layers[0] = 1;
  view.gdn_layers[1] = 2;
  for (int ring = 0; ring < 2; ++ring) {
    void *s = up_f32(f.in.gdn_S[ring]);
    view.gdn_S_readonly[ring] = static_cast<const float *>(s);
    keep.push_back(s);
  }
  ds2::DSpine2SlotSnapshot slot;
  slot.init(cfg);  // gdn_bnd resized to num_gdn = 2
  for (int ring = 0; ring < 2; ++ring) {
    slot.gdn_bnd[ring].hidden = H;
    slot.gdn_bnd[ring].valid = f.in.gdn_bnd_valid[ring];
    slot.gdn_bnd[ring].taps_bf16.resize(static_cast<size_t>(3) * H);
    for (int i = 0; i < 3 * H; ++i)
      slot.gdn_bnd[ring].taps_bf16[i] = ds2::f32_to_bf16_bits(f.in.gdn_bnd[ring][i]);
  }
  // embed / lm: pinned-host row-major bf16 [vocab][H] (the chain reads them on the host / over PCIe).
  uint16_t *embed_pinned =
      static_cast<uint16_t *>(fab.alloc_host(static_cast<size_t>(vocab) * H * sizeof(uint16_t)));
  for (int i = 0; i < vocab * H; ++i) embed_pinned[i] = ds2::f32_to_bf16_bits(f.embed_full[i]);
  uint16_t *lm_pinned = static_cast<uint16_t *>(fab.alloc_host(static_cast<size_t>(vocab) * H * sizeof(uint16_t)));
  for (int i = 0; i < vocab * H; ++i) lm_pinned[i] = ds2::f32_to_bf16_bits(f.lm_full[i]);
  keep.push_back(embed_pinned);
  keep.push_back(lm_pinned);
  // features: the step's aux capture, device bf16; the route anchors at row 0.
  void *feat_dev = up_bf16(f.in.aux);
  keep.push_back(feat_dev);
  // h_prev: the route's target-final hidden at the anchor, host bf16 [H].
  std::vector<uint16_t> h_prev_bits(H);
  for (int d = 0; d < H; ++d) h_prev_bits[d] = ds2::f32_to_bf16_bits(f.in.h_prev[d]);

  // 3. the pass: the product's card ops over the card-memory state, depth = the block's proposals.
  qa::ChainState st{.cfg = cfg, .view = view, .slot = slot};
  st.embed = reinterpret_cast<const bf16 *>(embed_pinned);
  st.lm = reinterpret_cast<const bf16 *>(lm_pinned);
  st.features = reinterpret_cast<const bf16 *>(feat_dev);
  st.route.anchor_tok = f.in.anchor_tok;
  st.route.anchor_row = 0;
  st.route.aux_valid = f.in.aux_valid;
  st.route.h_prev = reinterpret_cast<const bf16 *>(h_prev_bits.data());
  st.route.pos = f.in.pos;
  // noise stays default: greedy, matching the fixture's ChainSampling.
  const std::vector<int32_t> tokens = qa::run_draft_chain(ops, st, cfg.block_proposals());
  const bool chain_ok = (tokens == ref.tokens);
  expect(chain_ok,
         "synthetic chain: the card chain drafts chain_ref's tokens (got" + tok_list(tokens) + ", want" +
             tok_list(ref.tokens) + ")");

  for (void *p : keep) fab.release(p);
  std::printf("[%s] test_synthetic_chain_gpu (the card chain == chain_ref on synthetic weights)\n",
              chain_ok ? "PASS" : "FAIL");
}

int main() {
  // GPU gate: SKIP (77) when no card is visible -- the CPU-only dspine2-host gate ALWAYS carries the reference
  // parity, so this gate never masks it (ctest SKIP_RETURN_CODE 77).
  try {
    const auto loader = xenithium::l0::Loader::open();
    if (loader.devices().empty()) {
      std::printf("SKIP: dspine2-gpu: no visible Intel GPU card -- the CPU-only dspine2-host gate carries the parity\n");
      return 77;
    }
    auto dev = xenithium::Device::open(loader, 0);
    test_qkv_prep(dev);
    test_qsa_select(dev);
    test_ds2_copy_selection(dev);
    test_gdn_kernels(dev);
    test_sdcb_chain(dev);
    test_tail_kernels(dev);
    test_tail_sampling(dev);
    std::vector<size_t> ranks{0};
    xenithium::Fabric fab(loader, ranks);
    test_adapter_lifecycle(fab);
    test_full_block_gpu(fab);
    test_draft_chain_gpu(fab);
    test_synthetic_chain_gpu(fab);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    std::printf("FAILED: 1 failure(s)\n");
    return 1;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}