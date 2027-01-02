// SPDX-License-Identifier: Apache-2.0
// Shared DSpine2 chain fixture: ONE config, ONE seeded weight set, ONE target state -- the
// host parity gate (test_dspine2_host.cpp) and the card chain check (test_dspine2_gpu.cpp) both
// consume it, so "the chain drafts the reference's tokens" means the same numbers on both sides.
//
// The shapes are the smallest every card kernel accepts; each enlargement below names the kernel /
// contract entry that forces it (the host fixture's hidden-128 shapes pass chain_ref but are rejected
// by the card kernels, so the shared fixture carries the enlarged ones):
//   hidden 2048      GDN contract literals: q_proj [H][H] with kdim = kh*hd_g, in_proj_z [2H][H]
//                    with vdim = vh*hd_g, A_log/dt_bias [32] with vh = 32, and the wy7 kernel's
//                    head_dim == 128 => kh = 16, hd_g = 128 => H = 2048 (also validate's Qwen4 rule).
//   aux_r 512        the chain's steer output is rows x 512 (hardcoded) and kernel_projection is
//                    [aux_r][H] => aux_r = 512.
//   read_rank 16     read_up [H][read_rank] / write_projs [H][d_sp]: DenseWeights::valid needs
//                    k % 16 == 0 (the pack drops k < 16 tails).
//   d_sp 32, sp_nh 2 sdcb_qsp_spine7_fused: head_dim (= d_sp / sp_nh) % 16 == 0 => sp_hd = 16.
//   I 16, tail_i 16  mlp down_proj [H][I] / tail_corrector.down_proj [H][tail_i]: k % 16.
//   head_dim 32      clsm_qsa_qkv_prep rejects head_dim % (2 * 16) != 0.
//   aux layers {0,1,2}  layer_fusion_weights is [L][L+1] but the device copies t.bytes into
//                    [L][n_aux + 1] -- n_aux must equal L or the copy overflows.
//   rows 2           block_size 3 -> block_proposals 2: wy7 rows 1..7, spine7/combine/pfx rows 1..8.
//
// The weight fill is a fast deterministic xorshift uniform (~120M floats at H = 2048; a normal-
// distribution fill would blow the host 2 s gate). Values are seeded and deterministic; every
// parity is self-referential (card vs chain_ref on the same fixture).
//
// Device materialisation: contract_blobs() walks tensor_contract(cfg, PackLayout::bline_converted)
// and produces, per contract tensor, the exact bytes the loader stores -- Store::bf16 packed with
// pack_dense_bf16 over the bf16-rounded rows, raw bf16 as f32_to_bf16_bits, raw f32 / i32 as-is.
// The two deviations from the raw fill and why:
//   - mtp_slot0.gate / ctx_inject_gate: the device applies the gate post-gemm (the store's tensors
//     are pre-packed tiles), chain_ref has no gate tensor -- the fixture folds the gate into
//     mtp_eh / ctx_inject (drafter.py :418/:430 semantics) and materialises ones, the same values.
//   - emb_core: the device gathers the expected embedding from the EMBED table at the absolute core
//     ids (sdcb_weighted_gather_acc), chain_ref gathers emb_core[sel] -- the fixture derives
//     emb_core from embed_full at core_ids, the same rows.

#pragma once

#include "xenithium/arch/common/dspine2/chain_ref.hpp"
#include "xenithium/arch/qwen38/dspine2.hpp"
#include "xenithium/arch/qwen38/dspine2_chain.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/load/dense_store.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ds2_fixture {

namespace ds2 = xenithium::arch::dspine2;
namespace cr = ds2::chain_ref;
namespace dsl = xenithium::arch::qwen38::dspine2_loader;
using xenithium::kernels::pack_dense_bf16;
using ds2::f32_to_bf16_bits;

// ---- the config: the smallest shapes every kernel accepts (see the header comment) ----------------

inline ds2::DSpine2Config config() {
  ds2::DSpine2Config c;  // the shipped defaults (block_size, rope, eps, ...)
  c.num_layers = 3;
  c.hidden_size = 2048;
  c.intermediate_size = 16;
  c.vocab_size = 32;
  c.block_size = 3;  // -> block_proposals() = 2 rows
  c.num_q_heads = 2;
  c.num_kv_heads = 1;
  c.head_dim = 32;
  c.qsa_rotary_dim = 16;  // rd < hd: the partial-RoPE path, same property as the host fixture
  c.aux_fusion_rank = 512;
  c.ctx_slot_rank = 8;  // unused by the chain; kept for the config's own consistency
  c.qsa_local_window = 8;
  c.qsa_block_size = 4;
  c.aux_target_layers = {0, 1, 2};  // n_aux = L = 3 (layer_fusion [L][L+1])
  c.qsa_target_layers = {0, 1, 2};
  c.gdn_layer_map = {-1, 1, 2};
  c.gdn_modes = {ds2::GdnReaderMode::none, ds2::GdnReaderMode::readonly, ds2::GdnReaderMode::inblock_wy};
  c.gdn_num_k_heads = 16;
  c.gdn_num_v_heads = 32;
  c.gdn_head_dim = 128;
  c.qsp_hop_layers = {1};
  c.sdcb_k_core = 16;
  c.sdcb_top_m = 2;
  c.sdcb_read_rank = 16;
  c.sdcb_spine_dim = 32;
  c.sdcb_spine_heads = 2;  // sp_hd = 16
  c.tail.tail_intermediate_size = 16;
  c.tail.k_cand = 16;
  return c;
}

// ---- the fill: fast deterministic xorshift uniform ------------------------------------------------

inline uint32_t xs_next(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

// Uniform [-scale, scale], bf16-rounded (the weight/table form every bf16 consumer sees).
inline std::vector<float> fill_bf16(size_t n, float scale, uint32_t &seed) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = xs_next(seed);
    const float u = static_cast<float>(r & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu) * 2.0f - 1.0f;
    v[i] = cr::bf16r(u * scale);
  }
  return v;
}

// Uniform [-scale, scale], NOT bf16-rounded (the fp32 GDN state form).
inline std::vector<float> fill_f32(size_t n, float scale, uint32_t &seed) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = xs_next(seed);
    const float u = static_cast<float>(r & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu) * 2.0f - 1.0f;
    v[i] = u * scale;
  }
  return v;
}

// ---- the fixture ------------------------------------------------------------------------------------

struct Fixture {
  ds2::DSpine2Config cfg;
  cr::ChainWeights W;
  cr::ChainInputs in;
  std::vector<float> embed_full;  // [vocab][H]
  std::vector<float> lm_full;     // [vocab][H]
  // the conv base kernels flattened [phase][tap][H] (the contract's [2][2][H] form)
  std::vector<std::vector<float>> attn_base_flat, mlp_base_flat;
  cr::ChainSampling samp;
  int rows = 0, n_aux = 0, n_hops = 0, H = 0, L = 0;
};

// The default seed is 4200 -- the base parity test's seed. The uniform fill is well-separated for
// it: no top-k boundary nor shortlist-rank flip between the bf16 mirror (chain_run) and the fp64
// recomputation, so the host parity gate's exact cand_ids check holds. (A prior date-seed hit a
// near-tie at tokens 21/31 in the hop-1 shortlist -- an accumulation-order-only divergence the
// check's well-separated-input contract excludes; 4200 and nine other seeds were verified clean.)
inline Fixture build(uint32_t seed = 4200u) {
  Fixture f;
  f.cfg = config();
  const ds2::DSpine2Config &cfg = f.cfg;
  const int H = cfg.hidden_size;
  const int L = cfg.num_layers;
  const int rows = cfg.block_proposals();
  const int n_aux = static_cast<int>(cfg.aux_target_layers.size());
  const int n_hops = static_cast<int>(cfg.qsp_hop_layers.size());
  const int n_prop = rows;
  const int I = cfg.intermediate_size;
  const int aux_r = cfg.aux_fusion_rank;
  const int read_rank = cfg.sdcb_read_rank;
  const int d_sp = cfg.sdcb_spine_dim;
  const int sp_nh = cfg.sdcb_spine_heads;
  const int k_core = cfg.sdcb_k_core;
  const int tail_i = cfg.tail.tail_intermediate_size;
  const int qh = cfg.num_q_heads, kvh = cfg.num_kv_heads, hd = cfg.head_dim;
  const int kh_g = cfg.gdn_num_k_heads, vh_g = cfg.gdn_num_v_heads, hd_g = cfg.gdn_head_dim;
  f.rows = rows;
  f.n_aux = n_aux;
  f.n_hops = n_hops;
  f.H = H;
  f.L = L;

  uint32_t s = seed;
  auto F = [&](size_t n, float scale = 1.0f) { return fill_bf16(n, scale, s); };

  cr::ChainWeights &W = f.W;
  // entry / slot init
  W.slot_embed = F(static_cast<size_t>(n_prop - 1) * H);
  W.slot_up = F(static_cast<size_t>(n_prop - 1) * aux_r * H);
  W.aux_down = F(static_cast<size_t>(aux_r) * n_aux * H);
  W.aux_up = F(static_cast<size_t>(H) * aux_r);
  W.aux_norms.assign(n_aux, std::vector<float>());
  for (int i = 0; i < n_aux; ++i) W.aux_norms[i] = F(H, 0.1f);
  W.mtp_ew = F(H, 0.1f);
  W.mtp_hw = F(H, 0.1f);
  W.si_ew = F(H, 0.1f);
  W.si_hw = F(H, 0.1f);
  W.mtp_eh = F(static_cast<size_t>(H) * 2 * H);
  W.si_down = F(static_cast<size_t>(n_prop - 1) * aux_r * 2 * H);
  W.ctx_proj = F(static_cast<size_t>(H) * (n_aux + 1) * H);
  W.ctx_norm = F(H, 0.1f);
  W.ctx_inject.assign(L, std::vector<std::vector<float>>());
  for (int l = 0; l < L; ++l) W.ctx_inject[l].push_back(F(static_cast<size_t>(H) * H));
  W.layer_fusion = F(static_cast<size_t>(L) * (n_aux + 1), 0.5f);
  W.final_norm = F(H, 0.1f);

  // per layer
  W.in_norm.assign(L, std::vector<float>());
  W.post_norm.assign(L, std::vector<float>());
  W.attn_kproj.assign(L, std::vector<float>());
  W.mlp_kproj.assign(L, std::vector<float>());
  W.attn_base.assign(L, std::vector<std::vector<std::vector<float>>>());
  W.mlp_base.assign(L, std::vector<std::vector<std::vector<float>>>());
  W.mlp_gate.assign(L, std::vector<float>());
  W.mlp_up.assign(L, std::vector<float>());
  W.mlp_down.assign(L, std::vector<float>());
  f.attn_base_flat.assign(L, std::vector<float>());
  f.mlp_base_flat.assign(L, std::vector<float>());
  for (int l = 0; l < L; ++l) {
    W.in_norm[l] = F(H, 0.1f);
    W.post_norm[l] = F(H, 0.1f);
    W.attn_kproj[l] = F(static_cast<size_t>(aux_r) * H);
    W.mlp_kproj[l] = F(static_cast<size_t>(aux_r) * H);
    W.attn_base[l].assign(2, std::vector<std::vector<float>>());
    for (int p = 0; p < 2; ++p)
      for (int t = 0; t < 2; ++t) W.attn_base[l][p].push_back(F(H, 0.25f));
    W.mlp_base[l].assign(2, std::vector<std::vector<float>>());
    for (int p = 0; p < 2; ++p)
      for (int t = 0; t < 2; ++t) W.mlp_base[l][p].push_back(F(H, 0.25f));
    // the contract's [2][2][H] base kernel, phase-major: base[p][t][c] at (p * 2 + t) * H + c
    f.attn_base_flat[l].resize(4 * H);
    f.mlp_base_flat[l].resize(4 * H);
    for (int p = 0; p < 2; ++p)
      for (int t = 0; t < 2; ++t) {
        std::copy_n(W.attn_base[l][p][t].data(), H, f.attn_base_flat[l].data() + (p * 2 + t) * H);
        std::copy_n(W.mlp_base[l][p][t].data(), H, f.mlp_base_flat[l].data() + (p * 2 + t) * H);
      }
    W.mlp_gate[l] = F(static_cast<size_t>(I) * H);
    W.mlp_up[l] = F(static_cast<size_t>(I) * H);
    W.mlp_down[l] = F(static_cast<size_t>(H) * I);
  }

  // QSA reader
  W.qsa_q.assign(L, std::vector<float>());
  W.qsa_k.assign(L, std::vector<float>());
  W.qsa_v.assign(L, std::vector<float>());
  W.qsa_o.assign(L, std::vector<float>());
  W.qsa_qnorm.assign(L, std::vector<float>());
  W.qsa_knorm.assign(L, std::vector<float>());
  W.qsa_qscale.assign(L, std::vector<float>());
  W.qsa_sink.assign(L, std::vector<float>());
  W.oad_down.assign(L, std::vector<float>());
  W.oad_up.assign(L, std::vector<float>());
  for (int l = 0; l < L; ++l) {
    W.qsa_q[l] = F(static_cast<size_t>(2 * qh * hd) * H);
    W.qsa_k[l] = F(static_cast<size_t>(kvh * hd) * H);
    W.qsa_v[l] = F(static_cast<size_t>(kvh * hd) * H);
    W.qsa_o[l] = F(static_cast<size_t>(H) * qh * hd);
    W.qsa_qnorm[l] = F(hd, 0.1f);
    W.qsa_knorm[l] = F(hd, 0.1f);
    W.qsa_qscale[l] = F(static_cast<size_t>(qh) * hd, 0.25f);
    W.qsa_sink[l] = F(qh, 0.5f);
    W.oad_down[l] = F(static_cast<size_t>(hd) * H);
    W.oad_up[l] = F(static_cast<size_t>(H) * hd);
  }

  // GDN reader: per gdn layer (gi = the index among the non-none modes)
  int num_gdn = 0;
  for (ds2::GdnReaderMode m : cfg.gdn_modes)
    if (m != ds2::GdnReaderMode::none) ++num_gdn;
  const int kdim = kh_g * hd_g, vdim = vh_g * hd_g;
  W.gdn_q.assign(num_gdn, std::vector<float>());
  W.gdn_kv.assign(num_gdn, std::vector<float>());
  W.gdn_z.assign(num_gdn, std::vector<float>());
  W.gdn_a.assign(num_gdn, std::vector<float>());
  W.gdn_b.assign(num_gdn, std::vector<float>());
  W.gdn_convq.assign(num_gdn, std::vector<float>());
  W.gdn_convqkv.assign(num_gdn, std::vector<float>());
  W.gdn_norm.assign(num_gdn, std::vector<float>());
  W.gdn_out.assign(num_gdn, std::vector<float>());
  W.gdn_gate.assign(num_gdn, std::vector<float>());
  W.gdn_alog.assign(num_gdn, std::vector<float>());
  W.gdn_dt.assign(num_gdn, std::vector<float>());
  for (int g = 0; g < num_gdn; ++g) {
    W.gdn_q[g] = F(static_cast<size_t>(kdim) * H);
    W.gdn_kv[g] = F(static_cast<size_t>(kdim + vdim) * H);
    W.gdn_z[g] = F(static_cast<size_t>(vdim) * H);
    W.gdn_a[g] = F(static_cast<size_t>(vh_g) * H);
    W.gdn_b[g] = F(static_cast<size_t>(vh_g) * H);
    W.gdn_convq[g] = F(4 * kdim);
    W.gdn_convqkv[g] = F(4 * (2 * kdim + vdim));
    W.gdn_norm[g] = F(hd_g, 0.1f);
    W.gdn_out[g] = F(static_cast<size_t>(H) * vdim);
    W.gdn_gate[g] = F(H, 0.5f);
    W.gdn_alog[g] = F(vh_g, 0.25f);
    W.gdn_dt[g] = F(vh_g, 0.25f);
  }

  // bridge hop
  W.read_norm.assign(n_hops, std::vector<float>());
  W.state_norm.assign(n_hops, std::vector<float>());
  W.emb_norm.assign(n_hops, std::vector<float>());
  W.read_gate.assign(n_hops, std::vector<float>());
  W.read_down.assign(n_hops, std::vector<float>());
  W.read_up.assign(n_hops, std::vector<float>());
  for (int h = 0; h < n_hops; ++h) {
    W.read_norm[h] = F(H, 0.1f);
    W.state_norm[h] = F(H, 0.1f);
    W.emb_norm[h] = F(H, 0.1f);
    W.read_gate[h] = F(static_cast<size_t>(read_rank) * H);
    W.read_down[h] = F(static_cast<size_t>(read_rank) * H);
    W.read_up[h] = F(static_cast<size_t>(H) * read_rank);
  }
  W.spine_q = F(static_cast<size_t>(d_sp) * H);
  W.spine_k = F(static_cast<size_t>(d_sp) * H);
  W.spine_v = F(static_cast<size_t>(d_sp) * H);
  W.sp_slopes = {std::vector<float>(sp_nh, 0.0f)};  // zeros = plain causal (chain_ref computes slopes)
  W.write_proj.assign(n_hops, std::vector<float>());
  W.write_proj[0] = F(static_cast<size_t>(H) * d_sp);
  W.write_scales = {0.25f};
  W.raw_inv_temp = {0.7f};
  W.read_res_scales = {0.3483f};  // D5: a non-1.0 value makes the read_up scaling visible

  // core ids + expected-embedding rows (derived from the embed table -- the device gathers there)
  for (int32_t id = 1; id < cfg.vocab_size; id += 2) W.core_ids.push_back(id);
  f.embed_full = F(static_cast<size_t>(cfg.vocab_size) * H);
  W.emb_core.resize(static_cast<size_t>(k_core) * H);
  for (int m = 0; m < k_core; ++m)
    for (int d = 0; d < H; ++d)
      W.emb_core[static_cast<size_t>(m) * H + d] =
          f.embed_full[static_cast<size_t>(W.core_ids[m]) * H + d];

  // tail
  W.tail_h_norm = F(H, 0.1f);
  W.tail_e_norm = F(H, 0.1f);
  W.tail_gate = F(static_cast<size_t>(tail_i) * 2 * H);
  W.tail_up = F(static_cast<size_t>(tail_i) * 2 * H);
  W.tail_down = F(static_cast<size_t>(H) * tail_i);

  // the gates the device applies post-gemm: fold them into the projections (drafter.py :418/:430),
  // the device tensors are ones -- the same values on both sides.
  {
    std::vector<float> g_mtp = F(H, 0.5f);
    for (int d = 0; d < H; ++d)
      for (int j = 0; j < 2 * H; ++j)
        W.mtp_eh[static_cast<size_t>(d) * 2 * H + j] *= g_mtp[d];
    for (int l = 0; l < L; ++l) {
      std::vector<float> g_ctx = F(H, 0.5f);
      for (int d = 0; d < H; ++d)
        for (int j = 0; j < H; ++j)
          W.ctx_inject[l][0][static_cast<size_t>(d) * H + j] *= g_ctx[d];
    }
  }

  // the deterministic capture inputs (the target state, once for the reference and once for the card)
  cr::ChainInputs &in = f.in;
  in.anchor_tok = 5;
  in.pos = 4;
  in.aux_valid = true;
  in.h_prev = F(H);
  in.aux = F(static_cast<size_t>(n_aux) * H);
  for (int ring = 0; ring < 2; ++ring) {
    in.gdn_S.push_back(fill_f32(static_cast<size_t>(vh_g) * hd_g * hd_g, 0.5f, s));  // fp32: not bf16-rounded
    in.gdn_bnd.push_back(F(3 * H));
  }
  in.gdn_bnd_valid = {2, 3};
  in.qsa_k_tgt.assign(L, std::vector<float>());
  in.qsa_v_tgt.assign(L, std::vector<float>());
  in.qsa_ctx_len.assign(L, 4);
  in.qsa_sel.assign(L, std::vector<int32_t>(2, -1));  // dense: no selected blocks
  for (int l = 0; l < L; ++l) {
    in.qsa_k_tgt[l] = F(4 * kvh * hd);
    in.qsa_v_tgt[l] = F(4 * kvh * hd);
  }
  in.embed_full = &f.embed_full;
  f.lm_full = F(static_cast<size_t>(cfg.vocab_size) * H, 0.25f);  // a DISTINCT table (D1/D9)
  in.lm_full = &f.lm_full;

  f.samp.greedy = true;
  f.samp.key = 0x9E3779B97F4A7C15ull;
  f.samp.inv_temp = 0.0f;
  return f;
}

// The reference pass: chain_ref on the fixture, depth = block_proposals.
inline cr::ChainOut reference_run(const Fixture &f) {
  return cr::chain_run(f.cfg, f.W, f.in, f.cfg.block_proposals(), f.samp);
}

// ---- device materialisation ------------------------------------------------------------------------

struct Blob {
  std::string name;
  std::vector<uint8_t> bytes;
};

// One blob per tensor_contract(cfg, bline_converted) entry, in contract order: the exact bytes the
// loader stores (Store::bf16 packed via pack_dense_bf16 over the bf16-rounded rows; raw bf16 as
// f32_to_bf16_bits; raw f32 / i32 as-is). The folded gates are ones on the device.
inline std::vector<Blob> contract_blobs(const Fixture &f) {
  const ds2::DSpine2Config &cfg = f.cfg;
  const cr::ChainWeights &W = f.W;
  const int L = cfg.num_layers;

  // gi per layer: the index among the non-none reader modes (the contract stores GDN weights keyed
  // by layer; chain_ref indexes them by gi).
  std::vector<int> gi_of(L, -1);
  int gi = -1;
  for (int l = 0; l < L; ++l)
    if (cfg.gdn_modes[l] != ds2::GdnReaderMode::none) gi_of[l] = ++gi;

  // the index after a dotted prefix: "bridge.read_gate.{h}.weight" -> h
  auto num_after = [](const std::string &name, const std::string &prefix) {
    const size_t p = prefix.size();
    const size_t e = name.find('.', p);
    return std::stoi(name.substr(p, e - p));
  };

  // name -> the source floats (bf16-rounded weight form)
  auto src = [&](const std::string &name) -> const std::vector<float> * {
    if (name == "aux_fusion.down.weight") return &W.aux_down;
    if (name == "aux_fusion.up.weight") return &W.aux_up;
    if (name == "bridge.pfx_k.weight") return &W.spine_k;
    if (name == "bridge.pfx_q.weight") return &W.spine_q;
    if (name == "bridge.pfx_v.weight") return &W.spine_v;
    if (name == "bridge.write_scales") return &W.write_scales;
    if (name == "bridge.raw_inv_temp") return &W.raw_inv_temp;
    if (name == "bridge.read_res_scales") return &W.read_res_scales;
    if (name == "context_norm.weight") return &W.ctx_norm;
    if (name == "context_proj.weight") return &W.ctx_proj;
    if (name == "layer_fusion_weights") return &W.layer_fusion;
    if (name == "mtp_slot0.eh_proj.weight") return &W.mtp_eh;
    if (name == "mtp_slot0.enorm.weight") return &W.mtp_ew;
    if (name == "mtp_slot0.hnorm.weight") return &W.mtp_hw;
    if (name == "norm.weight") return &W.final_norm;
    if (name == "slot_init.down.weight") return &W.si_down;
    if (name == "slot_init.enorm.weight") return &W.si_ew;
    if (name == "slot_init.hnorm.weight") return &W.si_hw;
    if (name == "slot_init.slot_embed") return &W.slot_embed;
    if (name == "slot_init.up") return &W.slot_up;
    if (name == "tail_corrector.down_proj.weight") return &W.tail_down;
    if (name == "tail_corrector.embed_norm.weight") return &W.tail_e_norm;
    if (name == "tail_corrector.gate_proj.weight") return &W.tail_gate;
    if (name == "tail_corrector.h_norm.weight") return &W.tail_h_norm;
    if (name == "tail_corrector.up_proj.weight") return &W.tail_up;
    if (name.rfind("aux_fusion.norms.", 0) == 0) return &W.aux_norms[num_after(name, "aux_fusion.norms.")];
    if (name.rfind("bridge.emb_norms.", 0) == 0) return &W.emb_norm[num_after(name, "bridge.emb_norms.")];
    if (name.rfind("bridge.read_norms.", 0) == 0) return &W.read_norm[num_after(name, "bridge.read_norms.")];
    if (name.rfind("bridge.state_norms.", 0) == 0) return &W.state_norm[num_after(name, "bridge.state_norms.")];
    if (name.rfind("bridge.read_gate.", 0) == 0) return &W.read_gate[num_after(name, "bridge.read_gate.")];
    if (name.rfind("bridge.read_down.", 0) == 0) return &W.read_down[num_after(name, "bridge.read_down.")];
    if (name.rfind("bridge.read_up.", 0) == 0) return &W.read_up[num_after(name, "bridge.read_up.")];
    if (name.rfind("bridge.write_projs.", 0) == 0) return &W.write_proj[num_after(name, "bridge.write_projs.")];
    if (name.rfind("layers.", 0) == 0) {
      const int l = num_after(name, "layers.");
      const std::string rest = name.substr(7 + std::to_string(l).size() + 1);
      if (rest == "input_layernorm.weight") return &W.in_norm[l];
      if (rest == "post_attention_layernorm.weight") return &W.post_norm[l];
      if (rest == "attn_conv.kernel_projection.weight") return &W.attn_kproj[l];
      if (rest == "mlp_conv.kernel_projection.weight") return &W.mlp_kproj[l];
      if (rest == "attn_conv.base_kernel") return &f.attn_base_flat[l];
      if (rest == "mlp_conv.base_kernel") return &f.mlp_base_flat[l];
      if (rest == "mlp.gate_proj.weight") return &W.mlp_gate[l];
      if (rest == "mlp.up_proj.weight") return &W.mlp_up[l];
      if (rest == "mlp.down_proj.weight") return &W.mlp_down[l];
      if (rest == "ctx_inject_proj.weight") return &W.ctx_inject[l][0];
      if (rest == "qsa_reader.q_proj.weight") return &W.qsa_q[l];
      if (rest == "qsa_reader.k_proj.weight") return &W.qsa_k[l];
      if (rest == "qsa_reader.v_proj.weight") return &W.qsa_v[l];
      if (rest == "qsa_reader.o_proj.weight") return &W.qsa_o[l];
      if (rest == "qsa_reader.q_norm.weight") return &W.qsa_qnorm[l];
      if (rest == "qsa_reader.k_norm.weight") return &W.qsa_knorm[l];
      if (rest == "qsa_reader.q_scale") return &W.qsa_qscale[l];  // the contract's name has no .weight
      if (rest == "qsa_reader.sink_logits") return &W.qsa_sink[l];
      if (rest == "qsa_reader.o_adapt_up.weight") return &W.oad_up[l];
      if (rest == "qsa_reader.o_adapt_down.weight") return &W.oad_down[l];
      const int g = gi_of[l];
      if (g >= 0) {
        if (rest == "gdn_reader.q_proj.weight") return &W.gdn_q[g];
        if (rest == "gdn_reader.kv_proj.weight") return &W.gdn_kv[g];
        if (rest == "gdn_reader.in_proj_z.weight") return &W.gdn_z[g];
        if (rest == "gdn_reader.in_proj_a.weight") return &W.gdn_a[g];
        if (rest == "gdn_reader.in_proj_b.weight") return &W.gdn_b[g];
        if (rest == "gdn_reader.conv_q_tapmajor") return &W.gdn_convq[g];
        if (rest == "gdn_reader.conv_qkv_tapmajor") return &W.gdn_convqkv[g];
        if (rest == "gdn_reader.norm.weight") return &W.gdn_norm[g];
        if (rest == "gdn_reader.out_proj.weight") return &W.gdn_out[g];
        if (rest == "clsm_gate.base_scale") return &W.gdn_gate[g];
        if (rest == "gdn_reader.A_log") return &W.gdn_alog[g];
        if (rest == "gdn_reader.dt_bias") return &W.gdn_dt[g];
      }
    }
    return nullptr;
  };

  const auto is_gate = [](const std::string &name) {
    return name == "mtp_slot0.gate" ||
           (name.size() >= 16 && name.compare(name.size() - 16, 16, ".ctx_inject_gate") == 0);
  };

  std::vector<Blob> out;
  for (const dsl::TensorSpec &t : dsl::tensor_contract(cfg, dsl::PackLayout::bline_converted)) {
    const size_t numel = std::accumulate(t.shape.begin(), t.shape.end(), int64_t(1),
                                         [](int64_t a, int64_t b) { return a * b; });
    Blob b;
    b.name = t.name;
    if (t.name == "bridge.core_ids") {
      b.bytes.resize(numel * sizeof(int32_t));
      int32_t *p = reinterpret_cast<int32_t *>(b.bytes.data());
      for (size_t i = 0; i < numel; ++i) p[i] = W.core_ids[i];
    } else if (is_gate(t.name)) {
      // the folded gate: ones on the device (the projection carries the gate on the reference side)
      b.bytes.resize(numel * sizeof(uint16_t));
      uint16_t *p = reinterpret_cast<uint16_t *>(b.bytes.data());
      for (size_t i = 0; i < numel; ++i) p[i] = f32_to_bf16_bits(1.0f);
    } else {
      const std::vector<float> *v = src(t.name);
      if (!v) throw std::runtime_error("fixture: no source for contract tensor: " + t.name);
      if (v->size() < numel) throw std::runtime_error("fixture: source smaller than the contract: " + t.name);
      if (t.dtype == xenithium::model::DType::f32) {
        b.bytes.resize(numel * sizeof(float));
        std::memcpy(b.bytes.data(), v->data(), numel * sizeof(float));
      } else if (t.store == xenithium::model::DenseSpec::Store::bf16) {
        // packed tiles over the bf16-rounded rows, exactly what the loader stores
        const int rows = static_cast<int>(t.shape[0]);
        const int cols = static_cast<int>(t.shape[1]);
        std::vector<uint16_t> bits(numel);
        for (size_t i = 0; i < numel; ++i) bits[i] = f32_to_bf16_bits((*v)[i]);
        b.bytes.resize(numel * sizeof(uint16_t));
        pack_dense_bf16(bits.data(), rows, cols, reinterpret_cast<uint16_t *>(b.bytes.data()));
      } else {
        b.bytes.resize(numel * sizeof(uint16_t));
        uint16_t *p = reinterpret_cast<uint16_t *>(b.bytes.data());
        for (size_t i = 0; i < numel; ++i) p[i] = f32_to_bf16_bits((*v)[i]);
      }
    }
    out.push_back(std::move(b));
  }
  return out;
}

}  // namespace ds2_fixture
