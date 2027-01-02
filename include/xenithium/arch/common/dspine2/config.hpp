// SPDX-License-Identifier: Apache-2.0
// B-Line v1.5.7 shared configuration contract for DSpine2 (Qwen4 CLSM + SDCB + CausalTail)
// and Gen-2 DBlaze V4 (Hy4.1 L2-resident Causal Tail Corrector & future zero-KV drafters).
#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::dspine2 {

enum class GdnReaderMode : uint8_t {
  none = 0,
  readonly = 1,
  inblock_wy = 2,
};

struct CausalTailConfig {
  int hidden_size = 2048;             // Qwen4: 2048 | Hy4.1: 3072 | Muse: 6656
  int tail_intermediate_size = 2048;  // Qwen4: 2048 | Hy4.1: 1024 (L2-resident!)
  int tail_pfx_dim = 2048;            // Qwen4: 2048 (16x128) | Hy4.1: 1024 (8x128)
  int tail_num_heads = 16;            // Qwen4: 16   | Hy4.1: 8
  int tail_head_dim = 128;            // 128 for both Qwen4 & Hy4.1
  int block_proposals = 7;            // 7 drafted slots (B=8: 1 anchor + 7 proposals)
  int k_cand = 256;                   // Pass-1 candidate shortlist (256..1024)
  float rms_norm_eps = 1e-6f;
  bool use_innov = true;              // true w/ SDCB (Qwen4), false standalone (Hy4.1 V4 Stage-1)
  bool use_self_attn = true;          // false in upstream Qwen4-DSpine2-b8 (tail_use_self_attn=false)
  bool use_lm_head_emb = true;        // false in upstream Qwen4-DSpine2-b8 (tail_use_lm_head_emb=false)
  int spine_dim = 512;                // SDCB spine dim when use_innov == true
  int int4_group_size = 128;          // INT4-g128 packing group size

  static CausalTailConfig hy41_v4() {
    CausalTailConfig c;
    c.hidden_size = 3072;
    c.tail_intermediate_size = 1024;
    c.tail_pfx_dim = 1024;
    c.tail_num_heads = 8;
    c.tail_head_dim = 128;
    c.block_proposals = 7;
    c.k_cand = 256;
    c.rms_norm_eps = 1e-5f;
    c.use_innov = false;
    c.spine_dim = 0;
    c.int4_group_size = 128;
    return c;
  }

  static CausalTailConfig qwen4_dspine2() {
    CausalTailConfig c;
    c.hidden_size = 2048;
    c.tail_intermediate_size = 2048;
    c.tail_pfx_dim = 2048;
    c.tail_num_heads = 16;
    c.tail_head_dim = 128;
    c.block_proposals = 7;
    c.k_cand = 256;
    c.rms_norm_eps = 1e-6f;
    c.use_innov = true;
    c.spine_dim = 512;
    c.int4_group_size = 128;
    return c;
  }

  // Exact DSpine2 ALiBi head slope: -0.25 * 2^(h / max(1, NH - 1)).
  float alibi_slope(int head) const {
    const double denom = static_cast<double>(tail_num_heads > 1 ? (tail_num_heads - 1) : 1);
    return static_cast<float>(-0.25 * std::pow(2.0, static_cast<double>(head) / denom));
  }

  size_t param_count() const {
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t It = static_cast<size_t>(tail_intermediate_size);
    const size_t Dp = static_cast<size_t>(tail_pfx_dim);
    size_t p = 4u * H;
    p += 2u * It * (3u * H);
    p += H * It;
    p += 3u * Dp * H + H * Dp;
    if (use_innov && spine_dim > 0) {
      const size_t Ds = static_cast<size_t>(spine_dim);
      p += H + Ds;
      p += Ds * (H + Ds) + H * Ds;
    }
    return p;
  }

  size_t int4_g128_bytes() const {
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t It = static_cast<size_t>(tail_intermediate_size);
    const size_t Dp = static_cast<size_t>(tail_pfx_dim);
    const size_t gs = static_cast<size_t>(int4_group_size > 0 ? int4_group_size : 128);
    auto mat_bytes = [&](size_t out_n, size_t in_k) -> size_t {
      const size_t pk = out_n * ((in_k + 1u) / 2u);
      const size_t sc = out_n * ((in_k + gs - 1u) / gs) * 2u;
      return pk + sc;
    };
    size_t b = 4u * H * 2u;
    b += 2u * mat_bytes(It, 3u * H);
    b += mat_bytes(H, It);
    b += 3u * mat_bytes(Dp, H);
    b += mat_bytes(H, Dp);
    if (use_innov && spine_dim > 0) {
      const size_t Ds = static_cast<size_t>(spine_dim);
      b += (H + Ds) * 2u;
      b += mat_bytes(Ds, H + Ds);
      b += mat_bytes(H, Ds);
    }
    return b;
  }

  size_t bf16_bytes() const { return param_count() * 2u; }
};

struct DSpine2Config {
  std::string architecture = "Qwen4DSpine2DraftModel";
  int version = 0;  // dspine2_config.version; strict detection requires an explicit 2 (always 2 after a successful parse)
  int num_layers = 5;
  int hidden_size = 2048;
  int intermediate_size = 6144;
  int vocab_size = 248320;
  int block_size = 8;
  int num_q_heads = 16;
  int num_kv_heads = 2;
  int head_dim = 256;
  int rotary_dim = 64;
  float rope_theta = 10000000.0f;
  float rms_norm_eps = 1e-6f;

  // Mechanism 1: CLSM (zero_draft_kv: true)
  bool zero_draft_kv = true;
  bool use_sublayer_conv = true;
  int sublayer_conv_k = 2;
  int sublayer_conv_groups = 16;
  bool qsa_use_qo_adapter = true;
  int qsa_adapter_rank = 256;
  int qsa_sparse_budget = 1536;
  int qsa_rotary_dim = 64;             // partial_rotary_factor=0.25 * 256 = 64
  int qsa_k_sel = 2048;                // sparse selection budget (k_sel)
  int qsa_local_window = 512;
  int qsa_block_size = 4;
  int num_target_layers = 0;           // raw dflash_config.num_target_layers (Qwen4-35B-A3B-DSpine2-b8: 40); 0 = not stated
  int mask_token_id = 248077;          // dflash_config.mask_token_id
  int aux_fusion_rank = 512;           // dspine2_config.aux_fusion_rank
  int ctx_slot_rank = 512;             // dspine2_config.ctx_slot_rank
  std::vector<int> qsp_hop_layers = {3, 4};
  std::vector<int> aux_target_layers = {19, 23, 27, 31, 35};
  std::vector<int> qsa_target_layers = {23, 27, 31, 35, 39};
  std::vector<int> gdn_layer_map = {-1, -1, 34, 34, 38};
  std::vector<GdnReaderMode> gdn_modes = {
      GdnReaderMode::none,
      GdnReaderMode::none,
      GdnReaderMode::readonly,
      GdnReaderMode::inblock_wy,
      GdnReaderMode::inblock_wy,
  };
  int gdn_num_k_heads = 16;
  int gdn_num_v_heads = 32;
  int gdn_head_dim = 128;
  int gdn_conv_kernel = 4;
  int clsm_gate_rank = 128;

  // Mechanism 2: SDCB (QSP-Bridge)
  bool enable_sdcb = true;
  int sdcb_n_hops = 2;
  int sdcb_k_core = 8192;
  int sdcb_n_clusters = 1024;
  int sdcb_cluster_cap = 256;
  int sdcb_top_clusters = 2;
  int sdcb_top_m = 16;                 // dspine2_config.qsp_top_m (pass-1 top-m)
  int sdcb_read_rank = 384;
  int sdcb_spine_dim = 512;
  int sdcb_spine_heads = 8;

  // Mechanism 3: Causal Tail Corrector
  bool enable_causal_tail = true;
  std::string tail_mode = "causal_dual";
  CausalTailConfig tail = CausalTailConfig::qwen4_dspine2();

  // Informational at the cited Qwen4 revision: describes the FP8 *target* model (Qwen4-35B-A3B-FP8), not the draft
  // tensors, which are BF16/F32/I64. Parsing stays lenient; the loader rejects only demanded-but-absent FP8 names.
  bool use_fp8_weights = false;

  int block_proposals() const { return block_size > 1 ? (block_size - 1) : 1; }
  int sdcb_k_dyn() const { return sdcb_top_clusters * sdcb_cluster_cap; }

  size_t persistent_slot_bytes() const {
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t n_aux = aux_target_layers.size();
    const size_t n_qsa = qsa_target_layers.size();
    const size_t h_prev_b = H * 2u;
    const size_t aux_prev_b = n_aux * H * 2u;
    const size_t gdn_bnd_b = 2u * 3u * H * 2u + 3u;
    const size_t qsa_sel_b = n_qsa * (512u * 4u + 4u);
    return h_prev_b + aux_prev_b + gdn_bnd_b + qsa_sel_b;
  }

  int64_t draft_kv_delta_vs_dflash2_bytes(int max_slots) const {
    const int64_t dflash2_ring =
        static_cast<int64_t>(num_layers) * max_slots * 2048LL * 2LL * num_kv_heads * head_dim * 2LL;
    const int64_t dspine2_state = static_cast<int64_t>(persistent_slot_bytes()) * max_slots;
    return dspine2_state - dflash2_ring;
  }
};

// The strict DSpine2 contract: throws a named std::runtime_error on an unsupported combination. parse_dspine2_config
// runs it, and detect_dspine2_dir() treats a throwing parse as "not DSpine2", so a malformed DSpine2 directory is
// never silently mistaken for DSpine2 (and DFlashConfig::load names DSpine2 instead of taking it for DFlash).
inline void validate_dspine2_contract(const DSpine2Config &c) {
  if (c.enable_causal_tail && c.tail_mode != "causal_dual")
    throw std::runtime_error("dspine2_config.tail_mode '" + c.tail_mode + "' is not implemented (only causal_dual)");
  if (c.architecture == "Qwen4DSpine2DraftModel" && c.hidden_size != 2048)
    throw std::runtime_error("Qwen4 DSpine2 hidden_size must be 2048 (got " + std::to_string(c.hidden_size) + ")");
  const auto in_target = [&](int layer, const char *what) {
    if (c.num_target_layers > 0 && layer >= c.num_target_layers)
      throw std::runtime_error(std::string(what) + " layer " + std::to_string(layer) +
                               " is past the target's num_target_layers " + std::to_string(c.num_target_layers));
  };
  for (int l : c.aux_target_layers) in_target(l, "aux target");
  for (int l : c.qsa_target_layers) in_target(l, "qsa target");
  for (size_t i = 0; i < c.gdn_layer_map.size(); ++i) {
    const int l = c.gdn_layer_map[i];
    if (l < -1) throw std::runtime_error("gdn_layer_map[" + std::to_string(i) + "] must be null or a target layer id");
    const bool mode_on = i < c.gdn_modes.size() && c.gdn_modes[i] != GdnReaderMode::none;
    if (mode_on && l < 0)
      throw std::runtime_error("gdn_modes[" + std::to_string(i) + "] is active but gdn_layer_map[" + std::to_string(i) + "] is null");
    if (l < 0) continue;
    in_target(l, "gdn target");
    for (int q : c.qsa_target_layers)
      if (q == l)
        throw std::runtime_error("gdn target layer " + std::to_string(l) +
                                 " is also a qsa_target_layers tap (inconsistent QSA/GDN taps)");
  }
}

inline DSpine2Config parse_dspine2_config(const json::Value &root) {
  DSpine2Config c;
  // Support BOTH upstream nested config.json (dspine2_config / dflash_config) AND flat keys.
  const json::Value *ds2 = root.get("dspine2_config");
  if (ds2 && !ds2->is_object()) ds2 = nullptr;
  const json::Value *df = root.get("dflash_config");
  if (df && !df->is_object()) df = nullptr;

  auto find_val = [&](const char *k) -> const json::Value * {
    if (ds2) {
      if (const json::Value *v = ds2->get(k)) return v;
    }
    if (df) {
      if (const json::Value *v = df->get(k)) return v;
    }
    return root.get(k);
  };
  auto gi = [&](const char *k, int def) {
    const json::Value *v = find_val(k);
    if (!v || !v->is_number() || !std::isfinite(v->num)) return def;
    if (v->num < static_cast<double>(INT_MIN) || v->num > static_cast<double>(INT_MAX)) return def;
    return static_cast<int>(v->num);
  };
  auto gi_root = [&](const char *k, int def) {
    const json::Value *v = root.get(k);
    if (!v || !v->is_number() || !std::isfinite(v->num)) return def;
    if (v->num < static_cast<double>(INT_MIN) || v->num > static_cast<double>(INT_MAX)) return def;
    return static_cast<int>(v->num);
  };
  auto gf = [&](const char *k, float def) {
    const json::Value *v = find_val(k);
    return (v && v->is_number()) ? static_cast<float>(v->num) : def;
  };
  auto gb = [&](const char *k, bool def) {
    const json::Value *v = find_val(k);
    return (v && v->is_bool()) ? v->b : def;
  };

  // Whether `architectures` explicitly names an architecture: the default above is not a declaration, and a
  // config.json without one must never inherit the default name into DSpine2 detection (a random model dir with
  // no architectures key would otherwise be mistaken for a Qwen4 drafter).
  bool arch_declared = false;
  if (const json::Value *archs = root.get("architectures"); archs && archs->is_array() && !archs->arr.empty()) {
    if (const json::Value &a0 = archs->arr[0]; a0.is_string()) {
      arch_declared = true;
      c.architecture = a0.str;
    }
  }
  c.num_layers = gi("num_hidden_layers", c.num_layers);
  c.hidden_size = gi("hidden_size", c.hidden_size);
  c.intermediate_size = gi("intermediate_size", c.intermediate_size);
  c.vocab_size = gi("vocab_size", c.vocab_size);
  c.block_size = gi("block_size", c.block_size);
  c.num_q_heads = gi("qsa_num_heads", gi_root("num_attention_heads", c.num_q_heads));
  c.num_kv_heads = gi("qsa_num_kv_heads", gi_root("num_key_value_heads", c.num_kv_heads));
  c.head_dim = gi("qsa_head_dim", gi_root("head_dim", c.head_dim));
  c.qsa_rotary_dim = gi("qsa_rotary_dim", c.qsa_rotary_dim);
  c.qsa_k_sel = gi("k_sel", c.qsa_k_sel);
  c.qsa_local_window = gi("w_loc", c.qsa_local_window);
  c.mask_token_id = gi("mask_token_id", c.mask_token_id);
  c.aux_fusion_rank = gi("aux_fusion_rank", c.aux_fusion_rank);
  c.ctx_slot_rank = gi("ctx_slot_rank", c.ctx_slot_rank);
  c.rms_norm_eps = gf("rms_norm_eps", c.rms_norm_eps);
  c.rope_theta = gf("rope_theta", c.rope_theta);
  c.zero_draft_kv = gb("zero_draft_kv", c.zero_draft_kv);
  c.use_sublayer_conv = gb("use_sublayer_conv", c.use_sublayer_conv);
  c.qsa_use_qo_adapter = gb("qsa_use_qo_adapter", c.qsa_use_qo_adapter);
  c.enable_sdcb = gb("enable_qsp_bridge", gb("enable_sdcb", c.enable_sdcb));
  c.enable_causal_tail = gb("enable_causal_tail", c.enable_causal_tail);
  if (const json::Value *tm = find_val("tail_mode"); tm && tm->is_string()) c.tail_mode = tm->str;

  c.sdcb_k_core = gi("qsp_core_k", gi("sdcb_k_core", c.sdcb_k_core));
  c.sdcb_read_rank = gi("qsp_translator_rank", gi("sdcb_read_rank", c.sdcb_read_rank));
  c.sdcb_spine_dim = gi("qsp_spine_dim", gi("sdcb_spine_dim", c.sdcb_spine_dim));
  c.sdcb_spine_heads = gi("qsp_num_heads", gi("sdcb_spine_heads", c.sdcb_spine_heads));
  c.sdcb_top_m = gi("qsp_top_m", c.sdcb_top_m);
  // The target's layer count: the raw dflash_config.num_target_layers (Qwen4-35B-A3B-DSpine2-b8: 40), else the root;
  // null / absent = not stated (0), and the tap-range checks in validate_dspine2_contract then stand alone.
  if (const json::Value *nt = df ? df->get("num_target_layers") : nullptr; nt && nt->is_number())
    c.num_target_layers = static_cast<int>(nt->num);
  else if (const json::Value *nt = root.get("num_target_layers"); nt && nt->is_number())
    c.num_target_layers = static_cast<int>(nt->num);
  // Strict detection: a DSpine2 claim needs an explicit architectures name OR an explicit
  // dspine2_config.version == 2, and the version itself must always be present and 2 - a config that only names
  // the architecture is rejected (QA: a DSpine2 config with missing dspine2_config.version is rejected), never
  // silently accepted on the name alone.
  const json::Value *ver = ds2 ? ds2->get("version") : nullptr;
  if (!arch_declared && !ver)
    throw std::runtime_error(
        "dspine2 config: not a DSpine2 checkpoint (need architectures containing Qwen4DSpine2DraftModel or "
        "BLineDBlazeV4DraftModel, or an explicit dspine2_config.version == 2)");
  if (!ver)
    throw std::runtime_error("dspine2 config: dspine2_config.version is missing (strict detection requires an explicit 2)");
  if (!ver->is_number() || ver->num != 2.0)
    throw std::runtime_error(std::string("dspine2_config.version must be 2 (DSpine2); got ") +
                             (ver->is_number() ? std::to_string(ver->num) : (ver->is_string() ? ver->str : std::string("a non-number"))));
  c.version = static_cast<int>(ver->num);
  c.use_fp8_weights = gb("use_fp8_weights", false);

  if (const json::Value *tl = find_val("target_layer_ids"); tl && tl->is_array() && !tl->arr.empty()) {
    c.aux_target_layers.clear();
    for (const auto &el : tl->arr) c.aux_target_layers.push_back(el.is_number() ? static_cast<int>(el.num) : -1);
  }
  if (const json::Value *hl = find_val("qsp_hop_layers"); hl && hl->is_array() && !hl->arr.empty()) {
    c.qsp_hop_layers.clear();
    for (const auto &el : hl->arr) {
      if (el.is_number() && std::isfinite(el.num) && el.num >= 0.0 && el.num <= static_cast<double>(INT_MAX))
        c.qsp_hop_layers.push_back(static_cast<int>(el.num));
    }
  }
  c.sdcb_n_hops = static_cast<int>(c.qsp_hop_layers.size());
  if (const json::Value *ql = find_val("qsa_target_layers"); ql && ql->is_array() && !ql->arr.empty()) {
    c.qsa_target_layers.clear();
    for (size_t i = 0; i < ql->arr.size(); ++i) {
      const json::Value &el = ql->arr[i];
      if (el.is_number() && std::isfinite(el.num) && el.num >= 0.0 && el.num <= static_cast<double>(INT_MAX))
        c.qsa_target_layers.push_back(static_cast<int>(el.num));
    }
  }
  if (const json::Value *gl = find_val("gdn_layer_map"); gl && gl->is_array() && !gl->arr.empty()) {
    c.gdn_layer_map.clear();
    for (size_t i = 0; i < gl->arr.size(); ++i) {
      const json::Value &el = gl->arr[i];
      c.gdn_layer_map.push_back(el.is_number() ? static_cast<int>(el.num) : -1);
    }
  }
  if (const json::Value *gm = find_val("gdn_modes"); gm && gm->is_array() && !gm->arr.empty()) {
    c.gdn_modes.clear();
    for (size_t i = 0; i < gm->arr.size(); ++i) {
      const std::string ms = gm->arr[i].is_string() ? gm->arr[i].str : "none";
      if (ms == "readonly") c.gdn_modes.push_back(GdnReaderMode::readonly);
      else if (ms == "inblock_wy") c.gdn_modes.push_back(GdnReaderMode::inblock_wy);
      else c.gdn_modes.push_back(GdnReaderMode::none);
    }
  }

  c.tail.hidden_size = c.hidden_size;
  c.tail.block_proposals = c.block_proposals();
  c.tail.rms_norm_eps = c.rms_norm_eps;
  c.tail.tail_intermediate_size = gi("tail_intermediate_size", c.hidden_size == 3072 ? 1024 : c.tail.tail_intermediate_size);
  c.tail.tail_pfx_dim = gi("tail_pfx_dim", c.hidden_size == 3072 ? 1024 : c.tail.tail_pfx_dim);
  c.tail.tail_num_heads = gi("tail_num_heads", c.tail.tail_pfx_dim / std::max(1, c.tail.tail_head_dim));
  c.tail.k_cand = gi("pass1_topk_cand", gi("tail_k_cand", c.tail.k_cand));
  c.tail.use_innov = gb("tail_use_innov", c.enable_sdcb);
  c.tail.use_self_attn = gb("tail_use_self_attn", c.tail.use_self_attn);
  c.tail.use_lm_head_emb = gb("tail_use_lm_head_emb", c.tail.use_lm_head_emb);
  validate_dspine2_contract(c);
  return c;
}

// DSpine2 draft-checkpoint tensor contract: every draft tensor of the supplied Qwen4-35B-A3B-DSpine2-b8 checkpoint
// is BF16/F32/I64. The use_fp8_weights in its config describes the FP8 *target* model, so the flag itself never
// rejects a config; the loader rejects only a demanded-but-absent tensor name (a detection constraint; the
// weight loader calls this for its plan).
inline std::string dspine2_missing_tensor_error(const std::string &tensor_name, bool fp8_context) {
  std::string msg = "dspine2: demanded tensor '" + tensor_name + "' is absent from the checkpoint";
  if (fp8_context)
    msg += " (the supplied Qwen4-35B-A3B-DSpine2-b8 draft tensors are BF16/F32/I64; use_fp8_weights describes the FP8 target model, not the draft)";
  return msg;
}

// Contract check for loader plans and the contract tests: every demanded tensor name must be present; a missing
// demanded name raises the named error above. Demanding nothing FP8-related with use_fp8_weights=true is never an
// error by itself.
inline void dspine2_check_demanded_tensors(const DSpine2Config &c,
                                           const std::vector<std::string> &demanded,
                                           const std::vector<std::string> &present) {
  for (const auto &name : demanded)
    if (std::find(present.begin(), present.end(), name) == present.end())
      throw std::invalid_argument(dspine2_missing_tensor_error(name, c.use_fp8_weights));
}

}  // namespace xenithium::arch::dspine2
