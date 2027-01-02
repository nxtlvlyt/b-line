// B-Line v1.5.7 · DSpine2 chain-only draft orchestration -- the HOST reference mirror.
//
// Mirrors step for step the device chain the Qwen38DSpine2 adapter sequences over the dspine2 kernel
// family (entry dual-norm -> 5 layers' conv/QSA/GDN reads -> SDCB bridge hops -> pass-1 shortlist ->
// causal tail walk). It is the parity reference the GPU draft-half test compares the device chain
// against, and the composition the host fp64 recompute in tests/test_dspine2_host.cpp verifies.
//
// Contract notes (this mirror is faithful TO the device kernel family, not the python graph):
//  - Every linear is dense_gemm semantics: input rounded to bf16, fp32 accumulation, fp32 output.
//  - QSA attention is ds2::clsm_qsa_attend_ref (the reference the qkv_prep/splitk/combine kernels are
//    parity-checked against): draft q/k pre-norm/pre-RoPE, block K/V pre-norm/pre-RoPE, the target
//    cache already RoPE'd/normed, the sink logit.
//  - GDN reads are the conv4 / state_wy7 references; readonly mode = wy7 with zeroed k/v/g/beta
//    (g=0 -> ecg=1, beta=0 -> rhs=0 -> o = q@S^T*scale).
//  - The hop scores against the CORE embedding rows (bridge.core_ids), selects the top sdcb_top_m with
//    ties to the lower id, softmaxes the selected logits scaled by beta, gathers the expected
//    embedding from the same core rows. The writeback applies the device convention
//    h += write_scale * rms(wb_raw) with wb_raw = delta * rms(h)/rms(delta) (exact at eps level).
//  - The tail cat is the triple_norm layout [rms(h_raw,h_norm) | rms(e_cur,e_norm) | 0] (no innovation
//    source exists inside the chain; the tail gemms read K=2H anyway).
//  - Divergences from the python reference graph are documented in the unit's PARITY.md.
#pragma once

#include <xenithium/arch/common/dspine2/clsm_reader.hpp>
#include <xenithium/arch/common/dspine2/target_adapter.hpp>
#include <xenithium/util/gumbel.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace xenithium::arch::dspine2::chain_ref {

namespace ds2 = xenithium::arch::dspine2;  // the kernel-family host refs + bf16 helpers live one level up

using ds2::bf16_bits_to_f32;
using ds2::f32_to_bf16_bits;

inline float bf16r(float x) { return bf16_bits_to_f32(f32_to_bf16_bits(x)); }

// dense_gemm mirror: y[r][n] = sum_k bf16(x[r][k]) * w[n][k]. The mirror accumulates in double so the
// tests can bound the device's fp32 DPAS-order difference; the device semantics is the fp32 sum.
inline void gemm(int rows, int n, int k, const float *x, const float *w, float *y) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      const float *xr = x + static_cast<size_t>(r) * k;
      for (int i = 0; i < k; ++i)
        acc += static_cast<double>(bf16r(xr[i])) * static_cast<double>(w[static_cast<size_t>(c) * k + i]);
      y[static_cast<size_t>(r) * n + c] = static_cast<float>(acc);
    }
}

inline void rms_norm(int n, const float *x, const float *w, float eps, float *out, bool round_bf16 = false) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
  for (int i = 0; i < n; ++i) {
    const float v = x[i] * inv * (w ? w[i] : 1.0f);
    out[i] = round_bf16 ? bf16r(v) : v;
  }
}

inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// The 2-tap sublayer conv (device conv2_prep_steer + the host-computed steer buffer):
//   y[r][c] = prev*w_prev[c] + cur*w_cur[c] + a0[r][g]*cur + a1[r][g]*prev,  G = hidden/128,
//   prev = (r>0 ? x[r-1][c] : (prev_valid && h_prev ? h_prev[c] : 0)), fp32 out (the device kernel
//   does not round; the a0/a1 gating arrives through the steer buffer the orchestrator fills).
inline void conv2_mirror(int rows, int hidden, const float *x, const float *h_prev_row, bool prev_valid,
                         const float *w_prev, const float *w_cur, const float *ak, int ak_off,
                         float *out) {
  const int G = hidden / 128;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < hidden; ++c) {
      const int g = c / G;
      const float cur = x[static_cast<size_t>(r) * hidden + c];
      const float prev = r > 0 ? x[static_cast<size_t>(r - 1) * hidden + c]
                               : (prev_valid && h_prev_row ? h_prev_row[c] : 0.0f);
      const float a0 = ak ? ak[static_cast<size_t>(r) * 512 + ak_off + g] : 0.0f;
      const float a1 = ak ? ak[static_cast<size_t>(r) * 512 + ak_off + 128 + g] : 0.0f;
      out[static_cast<size_t>(r) * hidden + c] = prev * w_prev[c] + cur * w_cur[c] + a0 * cur + a1 * prev;
    }
}

// All weights the chain consumes, flat host vectors; every mat weight is [out][in] row-major, every
// norm [width]. The tests fill these with seeded deterministic data (bf16-rounded where the device
// consumes bf16).
struct ChainWeights {
  std::vector<float> slot_embed;               // [n_prop-1][H]
  std::vector<float> slot_up;                  // [n_prop-1][aux_r][H]
  std::vector<float> aux_down;                 // [aux_r][n_aux*H]
  std::vector<float> aux_up;                   // [H][aux_r]
  std::vector<std::vector<float>> aux_norms;   // [n_aux][H]
  std::vector<float> mtp_ew, mtp_hw;           // [H] each
  std::vector<float> si_ew, si_hw;             // [H] each
  std::vector<float> mtp_eh;                   // [H][2H]
  std::vector<float> si_down;                  // [(n_prop-1)*aux_r][2H]
  std::vector<float> ctx_proj;                 // [H][(n_aux+1)*H]
  std::vector<float> ctx_norm;                 // [H]
  std::vector<std::vector<std::vector<float>>> ctx_inject;  // [L][H][H]
  std::vector<float> layer_fusion;             // [L][L+1]
  std::vector<float> final_norm;               // [H]
  std::vector<std::vector<float>> in_norm;     // [L][H]
  std::vector<std::vector<float>> post_norm;   // [L][H]
  std::vector<std::vector<float>> attn_kproj;  // [L][512][H]
  std::vector<std::vector<std::vector<std::vector<float>>>> attn_base;   // [L][2 phase][2 tap][H]
  std::vector<std::vector<float>> mlp_kproj;   // [L][512][H]
  std::vector<std::vector<std::vector<std::vector<float>>>> mlp_base;    // [L][2 phase][2 tap][H]
  std::vector<std::vector<float>> mlp_gate, mlp_up;  // [L][I][H]
  std::vector<std::vector<float>> mlp_down;           // [L][H][I]
  std::vector<std::vector<float>> qsa_q;       // [L][2*qh*hd][H] (the first qh*hd rows are the q)
  std::vector<std::vector<float>> qsa_k;       // [L][kvh*hd][H]
  std::vector<std::vector<float>> qsa_v;       // [L][kvh*hd][H]
  std::vector<std::vector<float>> qsa_o;       // [L][H][qh*hd]
  std::vector<std::vector<float>> qsa_qnorm, qsa_knorm;  // [L][hd]
  std::vector<std::vector<float>> qsa_qscale;  // [L][qh][hd]
  std::vector<std::vector<float>> qsa_sink;    // [L][qh]
  std::vector<std::vector<float>> oad_down;    // [L][hd][H]
  std::vector<std::vector<float>> oad_up;      // [L][H][hd]
  std::vector<std::vector<float>> gdn_q;       // per gdn layer [kdim][H]
  std::vector<std::vector<float>> gdn_kv;      // per gdn layer [kdim+vdim][H]
  std::vector<std::vector<float>> gdn_z;       // per gdn layer [vdim][H]
  std::vector<std::vector<float>> gdn_a, gdn_b;  // per gdn layer [vh][H]
  std::vector<std::vector<float>> gdn_convq;   // per gdn layer [4*kdim] tap-major oldest-first
  std::vector<std::vector<float>> gdn_convqkv;  // per gdn layer [4*(2*kdim+vdim)] tap-major
  std::vector<std::vector<float>> gdn_norm;    // per gdn layer [hd_g]
  std::vector<std::vector<float>> gdn_out;     // per gdn layer [H][vdim]
  std::vector<std::vector<float>> gdn_gate;    // per gdn layer [H] -- clsm_gate.base_scale (the device gate_add applies it post-gemm)
  std::vector<std::vector<float>> gdn_alog, gdn_dt;  // per gdn layer [vh]
  std::vector<std::vector<float>> read_norm, state_norm, emb_norm;  // [n_hops][H]
  std::vector<std::vector<float>> read_gate, read_down;             // [n_hops][read_rank][H]
  std::vector<std::vector<float>> read_up;                          // [n_hops][H][read_rank]
  std::vector<float> spine_q, spine_k, spine_v;                     // [d_sp][H] each
  std::vector<std::vector<float>> sp_slopes;                        // [n_hops][sp_heads] alibi slopes (zeros = plain causal)
  std::vector<std::vector<float>> write_proj;                       // [n_hops][H][d_sp]
  std::vector<float> write_scales, raw_inv_temp, read_res_scales;   // [n_hops] each (read_res_scales scales the read_up projection, D5)
  std::vector<int32_t> core_ids;                                    // [k_core]
  std::vector<float> emb_core;                                      // [k_core][H]
  std::vector<float> tail_h_norm, tail_e_norm;  // [H] each
  std::vector<float> tail_gate, tail_up;        // [tail_i][2H] each
  std::vector<float> tail_down;                 // [H][tail_i]
};

struct ChainInputs {
  int32_t anchor_tok = -1;
  int64_t pos = 0;                // the committed length a; row r sits at position pos + r
  bool aux_valid = false;         // the aux/h_prev captures exist (else the entry's invalid path)
  std::vector<float> h_prev;      // [H] (zeros when absent)
  std::vector<float> aux;         // [n_aux][H] captured aux rows (bf16-rounded)
  std::vector<std::vector<float>> gdn_S;   // per eager gdn layer (ring) [vh*hd*hd] fp32; empty = s_valid false
  std::vector<std::vector<float>> gdn_bnd;  // per eager gdn layer (ring): [3][H] committed hidden rows, oldest-first
  std::vector<int> gdn_bnd_valid;            // per eager gdn layer (ring): valid count (0..3)
  std::vector<std::vector<float>> qsa_k_tgt;  // per tap [L_c][kvh*hd] (RoPE'd/normed, bf16-rounded)
  std::vector<std::vector<float>> qsa_v_tgt;  // per tap [L_c][kvh*hd]
  std::vector<int32_t> qsa_ctx_len;           // per tap: the cache's context length
  std::vector<std::vector<int32_t>> qsa_sel;  // per tap: selected blocks (-1 = unfilled)
  const std::vector<float> *embed_full = nullptr;  // [vocab][H] (bf16-rounded values)
  // The scoring table: the target lm_head rows [vocab][H] (bf16-rounded values). The hop / pass-1 /
  // tail shortlists score the LM head (drafter.py :798 / :1074 / :1100), never the embedding -- the
  // embedding rows are only ever the expected-embedding gather (e_pred / e_cur), drafter.py :803.
  const std::vector<float> *lm_full = nullptr;
};

struct ChainOut {
  std::vector<int32_t> tokens;    // the emitted draft tokens (depth of them)
  std::vector<int32_t> cand_ids;  // [depth][k_cand] ABSOLUTE candidate ids of the walk
  std::vector<float> hidden;      // [rows][H] the final-norm rows the shortlists and the walk score
};

struct ChainSampling {
  bool greedy = true;
  uint64_t key = 0;
  float inv_temp = 0.f;
};

// ---- helpers -------------------------------------------------------------------------------

inline float softplus_f(float x) { return x > 20.f ? x : std::log1p(std::exp(std::min(x, 20.f))); }

// The python _swiglu, bf16-rounded: out[j] = bf16(silu(x[j]) * x[j + half]).
inline void swiglu_r(const float *x, int half, float *out) {
  for (int j = 0; j < half; ++j) out[j] = bf16r(silu_f(x[j]) * x[j + half]);
}

// Top-k indices over scores; ties resolve to the LOWER index (deterministic selection).
inline std::vector<int32_t> topk_idx(const float *sc, int n, int k) {
  std::vector<int32_t> order(static_cast<size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return sc[static_cast<size_t>(a)] != sc[static_cast<size_t>(b)]
               ? sc[static_cast<size_t>(a)] > sc[static_cast<size_t>(b)]
               : a < b;
  });
  order.resize(static_cast<size_t>(std::min(k, n)));
  return order;
}

inline void softmax_ref(const float *x, int n, float *out) {
  float m = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i) m = std::max(m, x[i]);
  double s = 0.0;
  std::vector<double> e(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) { e[static_cast<size_t>(i)] = std::exp(static_cast<double>(x[i]) - m); s += e[static_cast<size_t>(i)]; }
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(e[static_cast<size_t>(i)] / s);
}

// sdcb_gather_dot_2d mirror: logits[r][c] = dot(q[r], table[ids[c]]) * inv_temp. The query stays fp32
// (the device kernel's contract); the table rows are the bf16-rounded values the caller filled.
inline void gather_dot_ref(const float *q, const float *table, const int32_t *ids, int rows, int K, int H,
                           float inv_temp, float *out) {
  for (int r = 0; r < rows; ++r) {
    const float *qr = q + static_cast<size_t>(r) * H;
    for (int c = 0; c < K; ++c) {
      const float *tr = table + static_cast<size_t>(ids[c]) * H;
      double acc = 0.0;
      for (int d = 0; d < H; ++d) acc += static_cast<double>(qr[d]) * tr[d];
      out[static_cast<size_t>(r) * K + c] = static_cast<float>(acc * static_cast<double>(inv_temp));
    }
  }
}

// tail_cand_coupled_sample's top-4 insertion (identical fp32 ops + util::gumbel as the GPU test mirror).
inline void sample_top4(const float *logits, const int32_t *ids, int rows, int K, uint64_t key, uint64_t base_pos,
                        float inv_temp, bool greedy, std::vector<int32_t> &out_ids,
                        std::vector<float> &out_scores) {
  out_ids.assign(static_cast<size_t>(rows) * 4, -1);
  out_scores.assign(static_cast<size_t>(rows) * 4, -1e30f);
  for (int r = 0; r < rows; ++r) {
    int32_t best_id[4] = {-1, -1, -1, -1};
    float best_sc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    const uint64_t pos = base_pos + static_cast<uint64_t>(r);
    for (int i = 0; i < K; ++i) {
      const int32_t tid = ids[static_cast<size_t>(r) * K + i];
      float sc = logits[static_cast<size_t>(r) * K + i];
      if (!greedy) sc = sc * inv_temp + xenithium::util::gumbel(key, pos, static_cast<uint64_t>(tid));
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

// One chain pass: `depth` tail-walk steps (1..block_proposals). Pure host, deterministic.
inline ChainOut chain_run(const DSpine2Config &cfg, const ChainWeights &W, const ChainInputs &in, int depth,
                          const ChainSampling &samp) {
  const int H = cfg.hidden_size;
  const int L = cfg.num_layers;
  const int n_prop = cfg.block_proposals();  // 7 drafted rows: the anchor row + (n_prop-1) slot rows
  const int rows = n_prop;
  const int n_aux = static_cast<int>(cfg.aux_target_layers.size());
  const int n_hops = static_cast<int>(cfg.qsp_hop_layers.size());
  const int qh = cfg.num_q_heads, kvh = cfg.num_kv_heads, hd = cfg.head_dim;
  const int d_sp = cfg.sdcb_spine_dim, sp_nh = cfg.sdcb_spine_heads;
  const int sp_hd = d_sp / sp_nh;
  const int k_core = cfg.sdcb_k_core, top_m = cfg.sdcb_top_m;
  const int I = cfg.intermediate_size;
  const int kh_g = cfg.gdn_num_k_heads, vh_g = cfg.gdn_num_v_heads, hd_g = cfg.gdn_head_dim;
  const int kdim = kh_g * hd_g, vdim = vh_g * hd_g;
  const int read_rank = cfg.sdcb_read_rank;
  const int tail_i = cfg.tail.tail_intermediate_size;
  const float eps = cfg.rms_norm_eps;
  const float theta = cfg.rope_theta;
  const int k_cand = std::min(cfg.tail.k_cand, k_core);

  ChainOut out;
  if (depth <= 0) return out;
  // D1: the chain scores the target lm_head (hop / pass-1 / tail) and gathers the expected embedding
  // (e_pred / e_cur / raw_e). Without either table it cannot score, so it degrades honestly (empty).
  if (!in.embed_full || !in.lm_full) return out;
  depth = std::min(depth, n_prop);

  // ---- entry: fused readout + slot init + context projection --------------------------------
  std::vector<float> raw_e(static_cast<size_t>(H), 0.f);
  if (in.embed_full)
    for (int d = 0; d < H; ++d)
      raw_e[static_cast<size_t>(d)] = (*in.embed_full)[static_cast<size_t>(in.anchor_tok) * H + static_cast<size_t>(d)];
  std::vector<float> h_prev(static_cast<size_t>(H), 0.f);
  for (int d = 0; d < H && d < static_cast<int>(in.h_prev.size()); ++d)
    h_prev[static_cast<size_t>(d)] = bf16r(in.h_prev[static_cast<size_t>(d)]);
  const bool valid = in.aux_valid;

  // aux_cat: each captured row plain-RMS'd with its own norm weight, bf16-rounded (the gemm input form).
  std::vector<float> aux_cat(static_cast<size_t>(n_aux) * H, 0.f);
  if (valid) {
    std::vector<float> tmp(static_cast<size_t>(H));
    for (int i = 0; i < n_aux; ++i) {
      const float *src = in.aux.data() + static_cast<size_t>(i) * H;
      rms_norm(H, src, W.aux_norms[static_cast<size_t>(i)].data(), eps, tmp.data(), true);
      for (int d = 0; d < H; ++d) aux_cat[static_cast<size_t>(i) * H + d] = tmp[static_cast<size_t>(d)];
    }
  }
  std::vector<float> aux_lat(static_cast<size_t>(cfg.aux_fusion_rank)), up_out(static_cast<size_t>(H));
  gemm(1, cfg.aux_fusion_rank, n_aux * H, aux_cat.data(), W.aux_down.data(), aux_lat.data());
  for (auto &v : aux_lat) v = bf16r(silu_f(v));
  gemm(1, H, cfg.aux_fusion_rank, aux_lat.data(), W.aux_up.data(), up_out.data());
  std::vector<float> h_fused(static_cast<size_t>(H));
  for (int d = 0; d < H; ++d) h_fused[static_cast<size_t>(d)] = bf16r(h_prev[static_cast<size_t>(d)] + up_out[static_cast<size_t>(d)]);

  // entry dual-norm: e_n_mtp/e_n_si from raw_e (always), h_n_mtp/h_n_si from h_fused (valid only).
  std::vector<float> e_nmtp(static_cast<size_t>(H)), e_nsi(static_cast<size_t>(H));
  std::vector<float> h_nmtp(static_cast<size_t>(H), 0.f), h_nsi(static_cast<size_t>(H), 0.f);
  rms_norm(H, raw_e.data(), W.mtp_ew.data(), eps, e_nmtp.data(), true);
  rms_norm(H, raw_e.data(), W.si_ew.data(), eps, e_nsi.data(), true);
  if (valid) {
    rms_norm(H, h_fused.data(), W.mtp_hw.data(), eps, h_nmtp.data(), true);
    rms_norm(H, h_fused.data(), W.si_hw.data(), eps, h_nsi.data(), true);
  }
  std::vector<float> cat2(static_cast<size_t>(2) * H), mtp_delta(static_cast<size_t>(H));
  for (int d = 0; d < H; ++d) { cat2[static_cast<size_t>(d)] = e_nmtp[static_cast<size_t>(d)]; cat2[H + d] = h_nmtp[static_cast<size_t>(d)]; }
  gemm(1, H, 2 * H, cat2.data(), W.mtp_eh.data(), mtp_delta.data());
  std::vector<float> h0(static_cast<size_t>(H));
  for (int d = 0; d < H; ++d) h0[static_cast<size_t>(d)] = valid ? raw_e[static_cast<size_t>(d)] + mtp_delta[static_cast<size_t>(d)] : raw_e[static_cast<size_t>(d)];

  // slot init: si_lat = silu(lin(cat2, si_down)) [n_prop-1][aux_r]; tail_delta = si_lat . si_up;
  // hs[j] = bf16(anc_rms * (slot_embed[j] + tail_delta[j])).
  for (int d = 0; d < H; ++d) { cat2[static_cast<size_t>(d)] = e_nsi[static_cast<size_t>(d)]; cat2[H + d] = h_nsi[static_cast<size_t>(d)]; }
  std::vector<float> si_lat(static_cast<size_t>(n_prop - 1) * cfg.aux_fusion_rank);
  gemm(1, (n_prop - 1) * cfg.aux_fusion_rank, 2 * H, cat2.data(), W.si_down.data(), si_lat.data());
  for (auto &v : si_lat) v = bf16r(silu_f(v));
  double e_sq = 0.0;
  for (int d = 0; d < H; ++d) e_sq += static_cast<double>(raw_e[d]) * raw_e[d];
  const float anc_rms = static_cast<float>(std::sqrt(std::max(e_sq / static_cast<double>(H), 1e-6)));
  std::vector<float> hs(static_cast<size_t>(n_prop - 1) * H);
  for (int j = 0; j < n_prop - 1; ++j)
    for (int d = 0; d < H; ++d) {
      double acc = 0.0;
      for (int r = 0; r < cfg.aux_fusion_rank; ++r)
        acc += static_cast<double>(si_lat[static_cast<size_t>(j) * cfg.aux_fusion_rank + r]) *
               static_cast<double>(W.slot_up[static_cast<size_t>(j) * cfg.aux_fusion_rank * H + static_cast<size_t>(r) * H + d]);
      hs[static_cast<size_t>(j) * H + d] =
          anc_rms * (W.slot_embed[static_cast<size_t>(j) * H + d] + static_cast<float>(acc));
    }

  // context projection: taps6 = [aux*vp; h_prev*vp]; base_ctx + the per-layer fusion residual.
  const float vp = valid ? 1.0f : 0.0f;
  std::vector<float> taps6(static_cast<size_t>(n_aux + 1) * H, 0.f);
  if (valid) {
    for (int i = 0; i < n_aux; ++i)
      for (int d = 0; d < H; ++d)
        taps6[static_cast<size_t>(i) * H + d] = in.aux[static_cast<size_t>(i) * H + d] * vp;
    for (int d = 0; d < H; ++d) taps6[static_cast<size_t>(n_aux) * H + d] = h_prev[static_cast<size_t>(d)] * vp;
  }
  std::vector<float> base_ctx(static_cast<size_t>(H)), ctx_delta(static_cast<size_t>(L) * H, 0.f);
  gemm(1, H, (n_aux + 1) * H, taps6.data(), W.ctx_proj.data(), base_ctx.data());
  for (int l = 0; l < L; ++l) {
    // D6: upstream softmaxes the fusion weights over the tap axis (drafter.py: probs_5x6 =
    // softmax(layer_fusion_weights, axis=-1)); the raw weights were a documented divergence.
    std::vector<float> fusion_probs(static_cast<size_t>(n_aux + 1));
    softmax_ref(W.layer_fusion.data() + static_cast<size_t>(l) * (n_aux + 1), n_aux + 1, fusion_probs.data());
    std::vector<float> res_ctx(static_cast<size_t>(H));
    for (int d = 0; d < H; ++d) {
      double acc = 0.0;
      for (int j = 0; j <= n_aux; ++j)
        acc += static_cast<double>(fusion_probs[static_cast<size_t>(j)]) *
               static_cast<double>(taps6[static_cast<size_t>(j) * H + d]);
      res_ctx[static_cast<size_t>(d)] = bf16r(static_cast<float>(acc));
    }
    std::vector<float> raw_ctx(static_cast<size_t>(H));
    for (int d = 0; d < H; ++d) raw_ctx[static_cast<size_t>(d)] = base_ctx[static_cast<size_t>(d)] + res_ctx[static_cast<size_t>(d)];
    std::vector<float> ctx5(static_cast<size_t>(H));
    rms_norm(H, raw_ctx.data(), W.ctx_norm.data(), eps, ctx5.data());
    gemm(1, H, H, ctx5.data(), W.ctx_inject[static_cast<size_t>(l)][0].data(),
          ctx_delta.data() + static_cast<size_t>(l) * H);
  }

  // h = [h0; hs]; row 0 += ctx_delta[0] when valid; hn = rms(h, in_norm[0]).
  std::vector<float> h(static_cast<size_t>(rows) * H, 0.f);
  std::vector<float> hn(static_cast<size_t>(rows) * H);
  for (int d = 0; d < H; ++d) h[static_cast<size_t>(d)] = h0[static_cast<size_t>(d)];
  for (size_t i = 0; i < hs.size(); ++i) h[static_cast<size_t>(H) + i] = hs[i];
  if (valid)
    for (int r = 0; r < rows; ++r)
      for (int d = 0; d < H; ++d)
        // python broadcasts ctx_delta[0] over EVERY row (drafter.py :1004), not just row 0.
        h[static_cast<size_t>(r) * H + d] = h[static_cast<size_t>(r) * H + d] + ctx_delta[static_cast<size_t>(d)];
  for (int r = 0; r < rows; ++r)
    rms_norm(H, h.data() + static_cast<size_t>(r) * H, W.in_norm[0].data(), eps,
             hn.data() + static_cast<size_t>(r) * H);
  // q/k prep for the GDN readers: per (row, k-head) l2n(silu(x)) with a channel offset, contiguous out.
  // The conv4 kernel/reference fuses SiLU into the conv output (python: q = l2n(silu(qc)), qc = raw
  // conv -- the device fuses, so the head norm here runs WITHOUT re-applying the silu).
  auto l2n_heads = [&](const float *src, int src_ld, int off, float *dst) {
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < kh_g; ++j) {
        const float *x = src + static_cast<size_t>(r) * src_ld + static_cast<size_t>(off) + static_cast<size_t>(j) * hd_g;
        float *o = dst + (static_cast<size_t>(r) * kh_g + static_cast<size_t>(j)) * hd_g;
        double ss = 0.0;
        for (int d = 0; d < hd_g; ++d) { const float v = x[d]; o[d] = v; ss += static_cast<double>(v) * v; }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1e-6));  // the python _l2n's fixed eps
        for (int d = 0; d < hd_g; ++d) o[d] *= inv;
      }
  };

  // The SDCB bridge hop (python _bridge_hop, device kernel composition): read shortlist -> expected
  // embedding -> spine attention over [raw_e; e_pred] -> ratio-identity writeback.
  auto hop_run = [&](std::vector<float> &hh, int hi) {
    std::vector<float> hq(static_cast<size_t>(rows - 1) * H);
    for (int r = 0; r < rows - 1; ++r)
      rms_norm(H, hh.data() + static_cast<size_t>(r) * H, W.read_norm[static_cast<size_t>(hi)].data(), eps,
               hq.data() + static_cast<size_t>(r) * H);
    std::vector<float> gd_gate(static_cast<size_t>(rows - 1) * read_rank);
    std::vector<float> gd_down(static_cast<size_t>(rows - 1) * read_rank);
    gemm(rows - 1, read_rank, H, hq.data(), W.read_gate[static_cast<size_t>(hi)].data(), gd_gate.data());
    gemm(rows - 1, read_rank, H, hq.data(), W.read_down[static_cast<size_t>(hi)].data(), gd_down.data());
    // The concat[gate, down] lin mirrors as two gemms; swiglu splits at read_rank.
    std::vector<float> h_q(static_cast<size_t>(rows - 1) * H), swg(static_cast<size_t>(rows - 1) * read_rank);
    for (int r = 0; r < rows - 1; ++r)
      for (int j = 0; j < read_rank; ++j)
        swg[static_cast<size_t>(r) * read_rank + j] = bf16r(
            silu_f(gd_gate[static_cast<size_t>(r) * read_rank + j]) *
            gd_down[static_cast<size_t>(r) * read_rank + j]);
    gemm(rows - 1, H, read_rank, swg.data(), W.read_up[static_cast<size_t>(hi)].data(), h_q.data());
    // D5: upstream scales the read_up projection by bridge.read_res_scales[hop] (drafter.py:
    // read_up = W(read_up.weight) * read_res_scales[hop]); the gemm output carries that scalar.
    const float read_res = W.read_res_scales[static_cast<size_t>(hi)];
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] *= read_res;
    for (int r = 0; r < rows - 1; ++r)
      for (int d = 0; d < H; ++d)
        h_q[static_cast<size_t>(r) * H + d] = hq[static_cast<size_t>(r) * H + d] + h_q[static_cast<size_t>(r) * H + d];
    // shortlist: bf16-rounded core logits -> top_m (ties to the lower id) -> scaled selection softmax.
    std::vector<float> logits_h(static_cast<size_t>(rows - 1) * k_core);
    // D1: the hop shortlist scores the LM head rows for the core ids (drafter.py :798), never the
    // embedding table -- emb_core is only the e_pred gather below.
    gather_dot_ref(h_q.data(), in.lm_full->data(), W.core_ids.data(), rows - 1, k_core, H, 1.0f, logits_h.data());
    const float beta_hop = 0.5f + 11.5f * sigmoid_f(W.raw_inv_temp[static_cast<size_t>(hi)]);
    std::vector<float> sel(static_cast<size_t>(rows - 1) * top_m), probs(static_cast<size_t>(rows - 1) * top_m);
    std::vector<int32_t> sel_rel(static_cast<size_t>(rows - 1) * top_m);
    for (int r = 0; r < rows - 1; ++r) {
      std::vector<float> row_logits(k_core);
      for (int c = 0; c < k_core; ++c) row_logits[static_cast<size_t>(c)] = bf16r(logits_h[static_cast<size_t>(r) * k_core + c]);
      const std::vector<int32_t> top = topk_idx(row_logits.data(), k_core, top_m);
      for (int m = 0; m < top_m; ++m) {
        sel_rel[static_cast<size_t>(r) * top_m + m] = top[static_cast<size_t>(m)];
        sel[static_cast<size_t>(r) * top_m + m] = bf16r(row_logits[static_cast<size_t>(top[static_cast<size_t>(m)])]) * beta_hop;
      }
      softmax_ref(sel.data() + static_cast<size_t>(r) * top_m, top_m,
                  probs.data() + static_cast<size_t>(r) * top_m);
    }
    // e_pred = probs . emb_core[sel]; e_in = [raw_e; e_pred].
    std::vector<float> e_in(static_cast<size_t>(rows) * H);
    for (int d = 0; d < H; ++d) e_in[static_cast<size_t>(d)] = raw_e[static_cast<size_t>(d)];
    for (int r = 0; r < rows - 1; ++r)
      for (int d = 0; d < H; ++d) {
        double acc = 0.0;
        for (int m = 0; m < top_m; ++m)
          acc += static_cast<double>(probs[static_cast<size_t>(r) * top_m + m]) *
                 static_cast<double>(W.emb_core[static_cast<size_t>(sel_rel[static_cast<size_t>(r) * top_m + m]) * H + d]);
        e_in[static_cast<size_t>(r + 1) * H + d] = static_cast<float>(acc);
      }
    // spine attention: q from rms(h, state_norm), k/v from rms(e_in, emb_norm); causal + alibi.
    std::vector<float> h_rms(static_cast<size_t>(rows) * H), e_rms(static_cast<size_t>(rows) * H);
    for (int r = 0; r < rows; ++r) {
      rms_norm(H, hh.data() + static_cast<size_t>(r) * H, W.state_norm[static_cast<size_t>(hi)].data(), eps,
               h_rms.data() + static_cast<size_t>(r) * H);
      rms_norm(H, e_in.data() + static_cast<size_t>(r) * H, W.emb_norm[static_cast<size_t>(hi)].data(), eps,
               e_rms.data() + static_cast<size_t>(r) * H);
    }
    std::vector<float> q_sp(static_cast<size_t>(rows) * d_sp), k_sp(static_cast<size_t>(rows) * d_sp);
    std::vector<float> v_sp(static_cast<size_t>(rows) * d_sp);
    gemm(rows, d_sp, H, h_rms.data(), W.spine_q.data(), q_sp.data());
    gemm(rows, d_sp, H, e_rms.data(), W.spine_k.data(), k_sp.data());
    gemm(rows, d_sp, H, e_rms.data(), W.spine_v.data(), v_sp.data());
    const float sp_scale = std::pow(static_cast<double>(sp_hd), -0.5);
    std::vector<float> u(static_cast<size_t>(rows) * d_sp, 0.f);
    for (int m = 0; m < rows; ++m)
      for (int hh2 = 0; hh2 < sp_nh; ++hh2) {
        const float *qm = q_sp.data() + static_cast<size_t>(m) * d_sp + static_cast<size_t>(hh2) * sp_hd;
        float sc[8];
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j <= m; ++j) {
          const float *kj = k_sp.data() + static_cast<size_t>(j) * d_sp + static_cast<size_t>(hh2) * sp_hd;
          double dot = 0.0;
          for (int d = 0; d < sp_hd; ++d) dot += static_cast<double>(qm[d]) * kj[d];
          // D7: ALiBi slopes are computed from the head count, not a weight (drafter.py _alibi:
          // slopes[i] = -0.25 * 2^(i/max(1,nh-1))). The chain subtracts the magnitude, so the
          // per-head slope is +0.25 * 2^(hh2/max(1,sp_nh-1)).
          const float alibi_slope =
              0.25f * std::pow(2.0f, static_cast<float>(hh2) / static_cast<float>(std::max(1, sp_nh - 1)));
          sc[j] = static_cast<float>(dot * sp_scale) - alibi_slope * static_cast<float>(m - j);
          mx = std::max(mx, sc[j]);
        }
        double s = 0.0;
        for (int j = 0; j <= m; ++j) { sc[j] = std::exp(sc[j] - mx); s += sc[j]; }
        for (int j = 0; j <= m; ++j) sc[j] = static_cast<float>(sc[j] / s);
        float *um = u.data() + static_cast<size_t>(m) * d_sp + static_cast<size_t>(hh2) * sp_hd;
        for (int d = 0; d < sp_hd; ++d) {
          double acc = 0.0;
          for (int j = 0; j <= m; ++j)
            acc += static_cast<double>(sc[j]) *
                   static_cast<double>(v_sp[static_cast<size_t>(j) * d_sp + static_cast<size_t>(hh2) * sp_hd + d]);
          um[d] = static_cast<float>(acc);
        }
      }
    // writeback (D3): upstream composes h = hf + rms(hf) * write_scale * delta with
    // rms = sqrt(max(mean(hf^2), 1e-30)) -- NO eps, and delta is NOT renormalised by its own rms
    // (drafter.py :816-819). The device ratio-identity kernel renormalises wb_raw by rms(wb_raw),
    // which cannot express this, so both paths host-compose the upstream formula here.
    std::vector<float> delta(static_cast<size_t>(rows) * H);
    gemm(rows, H, d_sp, u.data(), W.write_proj[static_cast<size_t>(hi)].data(), delta.data());
    const float ws = W.write_scales[static_cast<size_t>(hi)];
    for (int r = 0; r < rows; ++r) {
      float *hr = hh.data() + static_cast<size_t>(r) * H;
      const float *dr = delta.data() + static_cast<size_t>(r) * H;
      double ms_h = 0.0;
      for (int d = 0; d < H; ++d) ms_h += static_cast<double>(hr[d]) * hr[d];
      const float rms_h = static_cast<float>(std::sqrt(std::max(ms_h / static_cast<double>(H), 1e-30)));
      for (int d = 0; d < H; ++d) hr[d] = hr[d] + rms_h * ws * dr[d];
    }
  };

  // ---- the layer loop ---------------------------------------------------------------------------
  std::vector<int> eager;
  for (int v : cfg.gdn_layer_map)
    if (v >= 0 && std::find(eager.begin(), eager.end(), v) == eager.end()) eager.push_back(v);
  std::sort(eager.begin(), eager.end());
  auto ring_of = [&](int tlayer) {
    auto it = std::find(eager.begin(), eager.end(), tlayer);
    return it == eager.end() ? -1 : static_cast<int>(it - eager.begin());
  };
  const float scale_g = std::pow(static_cast<double>(hd_g), -0.5);
  std::vector<float> ak(static_cast<size_t>(rows) * 512), hn_conv(static_cast<size_t>(rows) * H);
  // D2: q_proj emits [qh][2*hd] per head (q | gate interleaved), so q_lin is rows * qh * 2 * hd.
  std::vector<float> q_lin(static_cast<size_t>(rows) * qh * 2 * hd), k_lin(static_cast<size_t>(rows) * kvh * hd);
  std::vector<float> v_lin(static_cast<size_t>(rows) * kvh * hd), attn_out(static_cast<size_t>(rows) * qh * hd);
  std::vector<float> o_buf(static_cast<size_t>(rows) * H), ad(static_cast<size_t>(rows) * hd);
  std::vector<float> ao(static_cast<size_t>(rows) * H), tmp2(static_cast<size_t>(rows) * H);
  std::vector<float> gdn_out(static_cast<size_t>(rows) * H);
  std::vector<float> mk(static_cast<size_t>(rows) * 512), hn_conv2(static_cast<size_t>(rows) * H);
  std::vector<float> g_gate(static_cast<size_t>(rows) * I), g_up(static_cast<size_t>(rows) * I);
  std::vector<float> sw(static_cast<size_t>(rows) * I), mo(static_cast<size_t>(rows) * H);
  std::vector<float> res_attn(static_cast<size_t>(rows) * H), res_mlp(static_cast<size_t>(rows) * H);
  int gi = -1;
  for (int li = 0; li < L; ++li) {
    const int tlayer = cfg.gdn_layer_map[static_cast<size_t>(li)];
    const bool has_gdn = tlayer >= 0 && cfg.gdn_modes[static_cast<size_t>(li)] != GdnReaderMode::none;
    if (has_gdn) ++gi;
    for (size_t i = 0; i < res_attn.size(); ++i) res_attn[i] = h[i];
    gemm(rows, 512, H, hn.data(), W.attn_kproj[static_cast<size_t>(li)].data(), ak.data());
    conv2_mirror(rows, H, hn.data(), nullptr, false, W.attn_base[static_cast<size_t>(li)][0][1].data(),
                 W.attn_base[static_cast<size_t>(li)][0][0].data(), ak.data(), 0, hn_conv.data());
    // D2: q_proj emits [qh][2*hd] per head -- head j: q = [j*2*hd, j*2*hd+hd), gate = [+hd, +2*hd).
    gemm(rows, qh * 2 * hd, H, hn_conv.data(), W.qsa_q[static_cast<size_t>(li)].data(), q_lin.data());
    gemm(rows, kvh * hd, H, hn_conv.data(), W.qsa_k[static_cast<size_t>(li)].data(), k_lin.data());
    gemm(rows, kvh * hd, H, hn_conv.data(), W.qsa_v[static_cast<size_t>(li)].data(), v_lin.data());
    std::vector<float> q_raw(static_cast<size_t>(rows) * qh * hd), q_gate(static_cast<size_t>(rows) * qh * hd);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < qh; ++j)
        for (int d = 0; d < hd; ++d) {
          const float *blk = q_lin.data() + static_cast<size_t>(r) * qh * 2 * hd + static_cast<size_t>(j) * 2 * hd;
          q_raw[static_cast<size_t>(r) * qh * hd + static_cast<size_t>(j) * hd + d] = blk[d];
          q_gate[static_cast<size_t>(r) * qh * hd + static_cast<size_t>(j) * hd + d] = blk[hd + d];
        }
    const int L_c = in.qsa_ctx_len[static_cast<size_t>(li)];
    std::vector<int32_t> sel_blocks;
    for (int32_t b : in.qsa_sel[static_cast<size_t>(li)])
      if (b >= 0) sel_blocks.push_back(b);
    const ds2::ClsmQsaPlan plan =
        ds2::build_clsm_qsa_plan(L_c, sel_blocks, 0, 1, false, 2048, cfg.qsa_local_window, cfg.qsa_block_size);
    // D4: partial RoPE (rd = qsa_rotary_dim = 64); D8: per-head q_scale applied after RoPE (q only).
    const ds2::ClsmQsaRefOutput qa = ds2::clsm_qsa_attend_ref(
        rows, qh, kvh, hd, static_cast<int32_t>(in.pos), theta, eps, plan, q_raw.data(), k_lin.data(),
        v_lin.data(), in.qsa_k_tgt[static_cast<size_t>(li)].data(), in.qsa_v_tgt[static_cast<size_t>(li)].data(),
        W.qsa_qnorm[static_cast<size_t>(li)].data(), W.qsa_knorm[static_cast<size_t>(li)].data(),
        W.qsa_sink[static_cast<size_t>(li)].data(), cfg.qsa_rotary_dim,
        W.qsa_qscale[static_cast<size_t>(li)].data());
    attn_out = qa.out;
    // D2: the per-head sigmoid output gate is applied to the attention output before o_proj
    // (drafter.py ao_heads = (o * sigmoid(gate)).reshape(B, nq*hd)); gemm rounds its input to bf16,
    // so gating here reproduces the upstream bf16(o * sigmoid(gate)) exactly.
    for (size_t i = 0; i < attn_out.size(); ++i) attn_out[i] = attn_out[i] * sigmoid_f(q_gate[i]);
    gemm(rows, H, qh * hd, attn_out.data(), W.qsa_o[static_cast<size_t>(li)].data(), o_buf.data());
    gemm(rows, hd, H, o_buf.data(), W.oad_down[static_cast<size_t>(li)].data(), ad.data());
    for (auto &v : ad) v = silu_f(v);
    gemm(rows, H, hd, ad.data(), W.oad_up[static_cast<size_t>(li)].data(), tmp2.data());
    for (size_t i = 0; i < ao.size(); ++i) ao[i] = o_buf[i] + tmp2[i];
    if (has_gdn) {
      const int ring = ring_of(tlayer);
      const float *S = nullptr;
      std::vector<float> S_zero;
      if (ring >= 0 && static_cast<size_t>(ring) < in.gdn_S.size() && !in.gdn_S[static_cast<size_t>(ring)].empty())
        S = in.gdn_S[static_cast<size_t>(ring)].data();
      else { S_zero.assign(static_cast<size_t>(vh_g) * hd_g * hd_g, 0.f); S = S_zero.data(); }
      const int bnd_valid = ring >= 0 && static_cast<size_t>(ring) < in.gdn_bnd_valid.size()
                                ? in.gdn_bnd_valid[static_cast<size_t>(ring)]
                                : 0;
      const float *bx = nullptr;
      std::vector<float> bx_zero(static_cast<size_t>(3) * H, 0.f);
      if (ring >= 0 && static_cast<size_t>(ring) < in.gdn_bnd.size() && !in.gdn_bnd[static_cast<size_t>(ring)].empty())
        bx = in.gdn_bnd[static_cast<size_t>(ring)].data();
      else
        bx = bx_zero.data();
      const bool readonly = cfg.gdn_modes[static_cast<size_t>(li)] == GdnReaderMode::readonly;
      std::vector<float> z_buf(static_cast<size_t>(rows) * vdim);
      std::vector<float> qd(static_cast<size_t>(rows) * kdim);
      std::vector<float> wy_out(static_cast<size_t>(rows) * vdim);
      std::vector<float> q_blk(static_cast<size_t>(rows) * kdim), k_blk(static_cast<size_t>(rows) * kdim);
      gemm(rows, kdim, H, hn_conv.data(), W.gdn_q[static_cast<size_t>(gi)].data(), qd.data());
      if (readonly) {
        std::vector<float> q_bnd(static_cast<size_t>(3) * kdim);
        gemm(3, kdim, H, bx, W.gdn_q[static_cast<size_t>(gi)].data(), q_bnd.data());
        for (auto &v : q_bnd) v = bf16r(v);  // the device conv4 consumes the boundary as bf16
        std::vector<float> qc(static_cast<size_t>(rows) * kdim);
        ds2::gdn_conv4_masked_ref(rows, kdim, q_bnd.data(), bnd_valid, qd.data(),
                                  W.gdn_convq[static_cast<size_t>(gi)].data(), qc.data());
        l2n_heads(qc.data(), kdim, 0, q_blk.data());
        std::vector<float> k_zero(static_cast<size_t>(rows) * kdim, 0.f);
        std::vector<float> v_zero(static_cast<size_t>(rows) * vdim, 0.f);
        std::vector<float> g_zero(static_cast<size_t>(rows) * vh_g, 0.f);
        std::vector<float> b_zero(static_cast<size_t>(rows) * vh_g, 0.f);
        for (auto &v : q_blk) v *= scale_g;  // the WY ref carries no scale; the device kernel applies hd^-0.5
        ds2::clsm_gdn_inblock_wy_heads_ref(rows, kh_g, vh_g, hd_g, S, q_blk.data(), k_zero.data(), v_zero.data(),
                                           g_zero.data(), b_zero.data(), wy_out.data());
      } else {
        const int C = kdim + kdim + vdim;
        std::vector<float> kvzab(static_cast<size_t>(rows) * (kdim + vdim));
        std::vector<float> a_buf(static_cast<size_t>(rows) * vh_g), b_buf(static_cast<size_t>(rows) * vh_g);
        gemm(rows, kdim + vdim, H, hn_conv.data(), W.gdn_kv[static_cast<size_t>(gi)].data(), kvzab.data());
        gemm(rows, vh_g, H, hn_conv.data(), W.gdn_a[static_cast<size_t>(gi)].data(), a_buf.data());
        gemm(rows, vh_g, H, hn_conv.data(), W.gdn_b[static_cast<size_t>(gi)].data(), b_buf.data());
        // conv4 reads whole rows of [q | k | v]; the projections come out as one block of q rows and one of k | v rows.
        auto qkv_rows = [&](int n, const std::vector<float> &qp, const std::vector<float> &kvp) {
          std::vector<float> rows_out(static_cast<size_t>(n) * C);
          for (int r = 0; r < n; ++r) {
            float *row = rows_out.data() + static_cast<size_t>(r) * C;
            std::copy_n(qp.data() + static_cast<size_t>(r) * kdim, kdim, row);
            std::copy_n(kvp.data() + static_cast<size_t>(r) * (kdim + vdim), kdim + vdim, row + kdim);
          }
          return rows_out;
        };
        std::vector<float> bnd_q(static_cast<size_t>(3) * kdim), bnd_kv(static_cast<size_t>(3) * (kdim + vdim));
        gemm(3, kdim, H, bx, W.gdn_q[static_cast<size_t>(gi)].data(), bnd_q.data());
        gemm(3, kdim + vdim, H, bx, W.gdn_kv[static_cast<size_t>(gi)].data(), bnd_kv.data());
        std::vector<float> bnd_qkv = qkv_rows(3, bnd_q, bnd_kv);
        for (auto &v : bnd_qkv) v = bf16r(v);  // the device conv4 consumes the boundary as bf16
        const std::vector<float> cur = qkv_rows(rows, qd, kvzab);
        std::vector<float> yc(static_cast<size_t>(rows) * C);
        ds2::gdn_conv4_masked_ref(rows, C, bnd_qkv.data(), bnd_valid, cur.data(),
                                  W.gdn_convqkv[static_cast<size_t>(gi)].data(), yc.data());
        l2n_heads(yc.data(), C, 0, q_blk.data());
        l2n_heads(yc.data(), C, kdim, k_blk.data());
        std::vector<float> v_blk(static_cast<size_t>(rows) * vdim);
        for (int r = 0; r < rows; ++r)
          for (int d = 0; d < vdim; ++d)
            // the fused-silu conv output IS python's silu(vc) -- no second silu here.
            v_blk[static_cast<size_t>(r) * vdim + d] = yc[static_cast<size_t>(r) * C + kdim + kdim + d];
        std::vector<float> g_buf(static_cast<size_t>(rows) * vh_g), beta_buf(static_cast<size_t>(rows) * vh_g);
        for (int r = 0; r < rows; ++r)
          for (int j = 0; j < vh_g; ++j) {
            const float x_sp = a_buf[static_cast<size_t>(r) * vh_g + j] + W.gdn_dt[static_cast<size_t>(gi)][j];
            g_buf[static_cast<size_t>(r) * vh_g + j] =
                -std::exp(W.gdn_alog[static_cast<size_t>(gi)][j]) * softplus_f(x_sp);
            beta_buf[static_cast<size_t>(r) * vh_g + j] = sigmoid_f(b_buf[static_cast<size_t>(r) * vh_g + j]);
          }
        for (auto &v : q_blk) v *= scale_g;
        ds2::clsm_gdn_inblock_wy_heads_ref(rows, kh_g, vh_g, hd_g, S, q_blk.data(), k_blk.data(), v_blk.data(),
                                           g_buf.data(), beta_buf.data(), wy_out.data());
      }
      // common tail: per (row, v-head) gated norm, then the out_proj lin.
      gemm(rows, vdim, H, hn_conv.data(), W.gdn_z[static_cast<size_t>(gi)].data(), z_buf.data());
      std::vector<float> og(static_cast<size_t>(rows) * vdim);
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < vh_g; ++j) {
          const float *o = wy_out.data() + (static_cast<size_t>(r) * vh_g + static_cast<size_t>(j)) * hd_g;
          const float *z = z_buf.data() + (static_cast<size_t>(r) * vh_g + static_cast<size_t>(j)) * hd_g;
          float *ogp = og.data() + (static_cast<size_t>(r) * vh_g + static_cast<size_t>(j)) * hd_g;
          double ss = 0.0;
          for (int d = 0; d < hd_g; ++d) ss += static_cast<double>(o[d]) * o[d];
          const float inv = static_cast<float>(1.0 / std::sqrt(ss / hd_g + eps));
          for (int d = 0; d < hd_g; ++d)
            ogp[d] = bf16r(o[d] * inv * W.gdn_norm[static_cast<size_t>(gi)][d] * sigmoid_f(z[d]));
        }
      gemm(rows, H, vdim, og.data(), W.gdn_out[static_cast<size_t>(gi)].data(), gdn_out.data());
      // the device composes this as clsm_gdn_gate_add: h += gdn_out * base_scale[c] (python folds the scale
      // into the out_proj weight; the device scales post-gemm in fp32 -- the rounding divergence is documented).
      for (size_t i = 0; i < ao.size(); ++i)
        ao[i] = ao[i] + gdn_out[i] * W.gdn_gate[static_cast<size_t>(gi)][i % static_cast<size_t>(H)];
    }
    conv2_mirror(rows, H, ao.data(), nullptr, false, W.attn_base[static_cast<size_t>(li)][1][1].data(),
                 W.attn_base[static_cast<size_t>(li)][1][0].data(), ak.data(), 256, tmp2.data());
    for (size_t i = 0; i < h.size(); ++i) h[i] = res_attn[i] + tmp2[i];
    auto hit = std::find(cfg.qsp_hop_layers.begin(), cfg.qsp_hop_layers.end(), li);
    if (hit != cfg.qsp_hop_layers.end() && static_cast<int>(hit - cfg.qsp_hop_layers.begin()) < n_hops)
      hop_run(h, static_cast<int>(hit - cfg.qsp_hop_layers.begin()));
    for (int r = 0; r < rows; ++r)
      rms_norm(H, h.data() + static_cast<size_t>(r) * H, W.post_norm[static_cast<size_t>(li)].data(), eps,
               hn.data() + static_cast<size_t>(r) * H);
    // MLP sub-layer.
    for (size_t i = 0; i < res_mlp.size(); ++i) res_mlp[i] = h[i];
    gemm(rows, 512, H, hn.data(), W.mlp_kproj[static_cast<size_t>(li)].data(), mk.data());
    conv2_mirror(rows, H, hn.data(), nullptr, false, W.mlp_base[static_cast<size_t>(li)][0][1].data(),
                 W.mlp_base[static_cast<size_t>(li)][0][0].data(), mk.data(), 0, hn_conv2.data());
    gemm(rows, I, H, hn_conv2.data(), W.mlp_gate[static_cast<size_t>(li)].data(), g_gate.data());
    gemm(rows, I, H, hn_conv2.data(), W.mlp_up[static_cast<size_t>(li)].data(), g_up.data());
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < I; ++j)
        sw[static_cast<size_t>(r) * I + j] =
            bf16r(silu_f(g_gate[static_cast<size_t>(r) * I + j]) * g_up[static_cast<size_t>(r) * I + j]);
    gemm(rows, H, I, sw.data(), W.mlp_down[static_cast<size_t>(li)].data(), mo.data());
    conv2_mirror(rows, H, mo.data(), nullptr, false, W.mlp_base[static_cast<size_t>(li)][1][1].data(),
                 W.mlp_base[static_cast<size_t>(li)][1][0].data(), mk.data(), 256, tmp2.data());
    for (size_t i = 0; i < h.size(); ++i) h[i] = res_mlp[i] + tmp2[i];
    if (li + 1 < L) {
      if (valid)
        for (int r = 0; r < rows; ++r)
          for (int d = 0; d < H; ++d)
            // python broadcasts ctx_delta[li+1] over every row (drafter.py :1066).
            h[static_cast<size_t>(r) * H + d] =
                h[static_cast<size_t>(r) * H + d] + ctx_delta[static_cast<size_t>(li + 1) * H + d];
      for (int r = 0; r < rows; ++r)
        rms_norm(H, h.data() + static_cast<size_t>(r) * H, W.in_norm[static_cast<size_t>(li + 1)].data(), eps,
                 hn.data() + static_cast<size_t>(r) * H);
    } else {
      for (int r = 0; r < rows; ++r)
        rms_norm(H, h.data() + static_cast<size_t>(r) * H, W.final_norm.data(), eps,
                 hn.data() + static_cast<size_t>(r) * H);
    }
  }
  out.hidden = hn;
  // ---- pass-1: FULL-vocabulary shortlist (D9). Upstream scores the whole lm_head (drafter.py
  // pass1_topk_cand) and takes the top-k_cand token ids directly -- no core restriction. -------
  const int V = static_cast<int>(in.lm_full->size()) / H;
  std::vector<int32_t> all_vocab(static_cast<size_t>(V));
  std::iota(all_vocab.begin(), all_vocab.end(), 0);
  std::vector<float> logits1(static_cast<size_t>(rows) * V);
  gather_dot_ref(hn.data(), in.lm_full->data(), all_vocab.data(), rows, V, H, 1.0f, logits1.data());
  std::vector<int32_t> cand_abs(static_cast<size_t>(rows) * k_cand);
  for (int r = 0; r < rows; ++r) {
    const std::vector<int32_t> top = topk_idx(logits1.data() + static_cast<size_t>(r) * V, V, k_cand);
    for (int c = 0; c < k_cand; ++c) cand_abs[static_cast<size_t>(r) * k_cand + c] = top[static_cast<size_t>(c)];
  }

  // ---- the causal tail walk: `depth` steps over the shortlists --------------------------------
  std::vector<float> h_tail(static_cast<size_t>(rows) * H);
  for (int r = 0; r < rows; ++r)
    rms_norm(H, hn.data() + static_cast<size_t>(r) * H, W.tail_h_norm.data(), eps,
             h_tail.data() + static_cast<size_t>(r) * H);
  int32_t cur = in.anchor_tok;
  out.tokens.reserve(static_cast<size_t>(depth));
  for (int s = 0; s < depth; ++s) {
    std::vector<float> e_cur(static_cast<size_t>(H), 0.f);
    if (in.embed_full)
      for (int d = 0; d < H; ++d)
        e_cur[static_cast<size_t>(d)] = (*in.embed_full)[static_cast<size_t>(cur) * H + static_cast<size_t>(d)];
    // cat = [rms(h_raw[s], tail_hn) | rms(e_cur, tail_en) | 0] (the triple_norm layout; the tail gemms
    // read K=2H, so the zero innovation part is never consumed).
    std::vector<float> cat(static_cast<size_t>(3) * H, 0.f);
    for (int d = 0; d < H; ++d) cat[static_cast<size_t>(d)] = h_tail[static_cast<size_t>(s) * H + d];
    rms_norm(H, e_cur.data(), W.tail_e_norm.data(), eps, cat.data() + H);
    std::vector<float> gu_g(static_cast<size_t>(tail_i)), gu_u(static_cast<size_t>(tail_i));
    gemm(1, tail_i, 2 * H, cat.data(), W.tail_gate.data(), gu_g.data());
    gemm(1, tail_i, 2 * H, cat.data(), W.tail_up.data(), gu_u.data());
    std::vector<float> swp(static_cast<size_t>(tail_i));
    for (int j = 0; j < tail_i; ++j)
      swp[static_cast<size_t>(j)] = bf16r(silu_f(gu_g[static_cast<size_t>(j)]) * gu_u[static_cast<size_t>(j)]);
    std::vector<float> sw(static_cast<size_t>(H));
    gemm(1, H, tail_i, swp.data(), W.tail_down.data(), sw.data());
    std::vector<float> x(static_cast<size_t>(H));
    for (int d = 0; d < H; ++d)
      x[static_cast<size_t>(d)] = hn[static_cast<size_t>(s) * H + d] + sw[static_cast<size_t>(d)];
    std::vector<float> scores(static_cast<size_t>(k_cand));
    // D1: the walk scores the target lm_head rows for the candidate ids (drafter.py :1100), and the
    // candidate set is the full-vocab pass-1 top-k_cand (D9) -- not a core-restricted embedding set.
    gather_dot_ref(x.data(), in.lm_full->data(), cand_abs.data() + static_cast<size_t>(s) * k_cand, 1,
                   k_cand, H, 1.0f, scores.data());
    std::vector<int32_t> top4_ids;
    std::vector<float> top4_sc;
    sample_top4(scores.data(), cand_abs.data() + static_cast<size_t>(s) * k_cand, 1, k_cand, samp.key,
                static_cast<uint64_t>(in.pos) + static_cast<uint64_t>(s), samp.inv_temp, samp.greedy, top4_ids,
                top4_sc);
    const int32_t tok = top4_ids[0];
    out.tokens.push_back(tok);
    out.cand_ids.insert(out.cand_ids.end(), cand_abs.begin() + static_cast<size_t>(s) * k_cand,
                        cand_abs.begin() + static_cast<size_t>(s + 1) * k_cand);
    cur = tok;
  }
  return out;
}

}  // namespace xenithium::arch::dspine2::chain_ref