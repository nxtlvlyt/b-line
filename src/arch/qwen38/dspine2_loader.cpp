// B-Line · DSpine2 checkpoint weight loading: the tensor contract and the placement plan (host side).
//
// The contract mirrors scripts/qwen4/convert_dspine2_pack.py -- the source of truth for the names -- in both layouts a
// DSpine2 directory can hold: the upstream HF safetensors (per-tensor conv kernels, I64 core ids) and the converted
// B-Line pack (tap-major fused conv kernels, I32 core ids; config.json declares bline_dspine2_pack_version /
// gdn_conv_layout, or the manifest is beside the shards). Every contract tensor is validated against the checkpoint
// (presence, dtype, shape) and placed exactly once, so a required tensor can never be silently skipped; stale or
// foreign names (DFlash `blocks.*`, an upstream conv name inside a tap-major pack, an embed / lm_head table) are
// rejected by name. The split follows the dflash_dense_plan convention by tensor kind -- q / k / v / gate / up-like
// matrices split their rows, o / down-like matrices their columns, the small adapter projections stay replicated --
// with DSpine2-specific tensors; unlike DFlash nothing is appended to another matrix (the in-tree DSpine2 kernels take
// separate weight pointers).
//
// DSpine2 carries no draft embedding and no lm_head of its own (has_embed_tokens = false, tail_use_lm_head_emb =
// false): the block rows gather from the target's Qwen4 embedding table and the drafts score with the target's lm_head
// rows (Head::embed_table / Head::lm_weights, handed over as DFlashTarget does for DFlash), so this loader never
// allocates one and rejects those names in the draft directory.
//
// FP8: use_fp8_weights describes the FP8 target model, never the draft, so the flag itself never rejects (it is
// informational here). The loader binds the BF16 / F32 / I64 draft tensors only: a demanded-but-absent FP8 tensor name
// fails through the shared contract primitive (arch::dspine2::dspine2_check_demanded_tensors, which names the missing
// tensor and the supported checkpoint), an FP8 selection or an FP8 tensor found where the contract expects BF16 fails
// by name -- there is no FP8 binding path.
//
// This file is host-side placement data: it reads checkpoint headers and builds DenseSpecs, never touching a card.
// It compiles with the arch library (DEVICE list, like dflash.cpp): the DSpine2 headers it includes pull in the
// runtime's SYCL / level-zero includes, which a HOST-only compile does not have. The device-side upload happens
// where the adapter is built (load::DenseStore over this plan), and the loader stays independent of the target
// forward pass.

#include "xenithium/arch/qwen38/dspine2.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::qwen38::dspine2_loader {
// A namespace-name is not a type-name, so the common primitives are reached through a namespace-alias (the same form
// tests/test_dspine2_host.cpp uses).
namespace ds2 = arch::dspine2;
namespace {

using S = model::DenseSpec;

// The public checkpoint this loader binds, and the prefix every rejection carries (the offending tensor's name is in
// the message).
constexpr const char *kSupported = "tencent/Qwen4-35B-A3B-DSpine2-b8";
constexpr const char *kPrefix = "dspine2 loader";

std::string shape_str(const std::vector<int64_t> &shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? "," : "") + std::to_string(shape[i]);
  return s + "]";
}

std::string dtype_str(model::DType d) { return std::string(model::dtype_name(d)); }

bool is_fp8(model::DType d) {
  return d == model::DType::f8_e4m3 || d == model::DType::f8_e5m2 || d == model::DType::f8_e8m0;
}

bool has_head_name(std::string_view name) {
  return name.find("embed_tokens") != std::string_view::npos || name.find("lm_head") != std::string_view::npos;
}

}  // namespace

std::string_view role_name(Role r) {
  switch (r) {
    case Role::clsm_qsa: return "clsm_qsa";
    case Role::gdn: return "gdn";
    case Role::sdcb_bridge: return "sdcb_bridge";
    case Role::causal_tail: return "causal_tail";
    case Role::fused_readout: return "fused_readout";
    case Role::aux_fusion: return "aux_fusion";
    case Role::final_mix: return "final_mix";
  }
  return "?";
}

std::string_view pack_layout_name(PackLayout l) {
  return l == PackLayout::bline_converted ? "bline-converted" : "upstream";
}

PackLayout detect_pack_layout(const std::string &dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  // The converter leaves its manifest beside the shards: the definitive marker.
  if (fs::is_regular_file(fs::path(dir) / "dspine2_bline_manifest.json", ec)) return PackLayout::bline_converted;
  std::ifstream in(fs::path(dir) / "config.json");
  if (!in) return PackLayout::upstream;
  std::ostringstream ss;
  ss << in.rdbuf();
  json::Value root;
  std::string err;
  if (!json::parse(ss.str(), root, &err)) return PackLayout::upstream;
  if (const auto *v = root.get("bline_dspine2_pack_version"); v && v->is_number() && v->num >= 1.0)
    return PackLayout::bline_converted;
  if (const auto *s = root.get_string("gdn_conv_layout"); s && *s == "tap_major") return PackLayout::bline_converted;
  return PackLayout::upstream;
}

std::vector<TensorSpec> tensor_contract(const arch::dspine2::DSpine2Config &cfg, PackLayout layout) {
  // The geometry mirrors scripts/qwen4/convert_dspine2_pack.py's expected_upstream_schema: the same config keys feed
  // the same shapes. The converter's literals (the GDN norm width 128, the in-block WY widths 32, the 4-tap conv
  // kernel) are mirrored as literals -- the checkpoint holds what the converter validates, not what a config claims.
  const int64_t H = cfg.hidden_size, I = cfg.intermediate_size;
  const int L = cfg.num_layers, qh = cfg.num_q_heads, kvh = cfg.num_kv_heads;
  const int64_t hd = cfg.head_dim, aux_r = cfg.aux_fusion_rank;
  const int n_aux = static_cast<int>(cfg.aux_target_layers.size());
  const int n_hops = static_cast<int>(cfg.qsp_hop_layers.size());
  const int n_prop = cfg.block_proposals();
  const int64_t k_core = cfg.sdcb_k_core, r_tr = cfg.sdcb_read_rank, d_sp = cfg.sdcb_spine_dim;
  const int64_t tail_i = cfg.tail.tail_intermediate_size;  // the supplied config declares 4096 (the converter's value)
  const int64_t q_rows = 2 * static_cast<int64_t>(qh) * hd, kv_rows = static_cast<int64_t>(kvh) * hd;
  const int64_t q_cols = static_cast<int64_t>(qh) * hd;
  const bool converted = layout == PackLayout::bline_converted;

  std::vector<TensorSpec> out;
  // One contract tensor: name, the dtype / shape the checkpoint must hold, and its placement (role, layer, component,
  // split, store). Rows for the output-dim-leading (q / k / v / gate / up-like) matrices, cols for the input-dim-
  // leading (o / down-like) ones, replicate for the small adapter projections; Store::raw keeps the byte-exact
  // tensors (norms, scales, id tables, conv kernels, the 3-D stacks) as stored, Store::bf16 the GEMM matrices.
  auto add = [&out](std::string name, model::DType dt, std::vector<int64_t> shape, Role role, int layer,
                    model::Component comp, S::Split split, S::Store store) {
    out.push_back(TensorSpec{std::move(name), dt, std::move(shape), role, layer, comp, split, store});
  };
  auto norm = [&add, &H](std::string name, Role role, int layer, model::Component comp = model::Component::norm) {
    add(std::move(name), model::DType::bf16, {H}, role, layer, comp, S::Split::replicate, S::Store::raw);
  };
  auto mat = [&add](std::string name, std::vector<int64_t> shape, Role role, int layer, model::Component comp,
                    S::Split split) {
    add(std::move(name), model::DType::bf16, std::move(shape), role, layer, comp, split, S::Store::bf16);
  };

  // ---- the shared (non per-layer) tensors -----------------------------------------------------------------------
  // target-feature fusion: the aux down / up projections and their per-source norms, and the context projection that
  // folds the fused stream (plus the CLSM residual) into the draft's context.
  mat("aux_fusion.down.weight", {aux_r, static_cast<int64_t>(n_aux) * H}, Role::aux_fusion, -1,
      model::Component::dense_mlp, S::Split::cols);
  mat("aux_fusion.up.weight", {H, aux_r}, Role::aux_fusion, -1, model::Component::dense_mlp, S::Split::rows);
  for (int i = 0; i < n_aux; ++i)
    norm("aux_fusion.norms." + std::to_string(i) + ".weight", Role::aux_fusion, -1);
  // the QSP / SDB translator: spine-attention state (core ids, the spine projections, the per-hop translations).
  add("bridge.core_ids", converted ? model::DType::i32 : model::DType::i64, {k_core}, Role::sdcb_bridge, -1,
      model::Component::other, S::Split::replicate, S::Store::raw);
  mat("bridge.pfx_k.weight", {d_sp, H}, Role::sdcb_bridge, -1, model::Component::dense_mlp, S::Split::rows);
  mat("bridge.pfx_q.weight", {d_sp, H}, Role::sdcb_bridge, -1, model::Component::dense_mlp, S::Split::rows);
  mat("bridge.pfx_v.weight", {d_sp, H}, Role::sdcb_bridge, -1, model::Component::dense_mlp, S::Split::rows);
  add("bridge.raw_inv_temp", model::DType::f32, {n_hops}, Role::sdcb_bridge, -1, model::Component::other,
      S::Split::replicate, S::Store::raw);
  add("bridge.read_res_scales", model::DType::f32, {n_hops}, Role::sdcb_bridge, -1, model::Component::other,
      S::Split::replicate, S::Store::raw);
  add("bridge.write_scales", model::DType::f32, {n_hops}, Role::sdcb_bridge, -1, model::Component::other,
      S::Split::replicate, S::Store::raw);
  for (int h = 0; h < n_hops; ++h) {
    const std::string hstr = std::to_string(h);
    // read_down / read_gate are per-hop translations [r_tr][H]; read_up / write_projs project back out
    // [H][r_tr] / [H][d_sp]; the hop norms stay byte-exact.
    norm("bridge.emb_norms." + hstr + ".weight", Role::sdcb_bridge, -1);
    mat("bridge.read_down." + hstr + ".weight", {r_tr, H}, Role::sdcb_bridge, -1, model::Component::dense_mlp,
        S::Split::rows);
    mat("bridge.read_gate." + hstr + ".weight", {r_tr, H}, Role::sdcb_bridge, -1, model::Component::dense_mlp,
        S::Split::rows);
    norm("bridge.read_norms." + hstr + ".weight", Role::sdcb_bridge, -1);
    mat("bridge.read_up." + hstr + ".weight", {H, r_tr}, Role::sdcb_bridge, -1, model::Component::dense_mlp,
        S::Split::cols);
    norm("bridge.state_norms." + hstr + ".weight", Role::sdcb_bridge, -1);
    mat("bridge.write_projs." + hstr + ".weight", {H, d_sp}, Role::sdcb_bridge, -1, model::Component::dense_mlp,
        S::Split::cols);
  }
  norm("context_norm.weight", Role::aux_fusion, -1);
  mat("context_proj.weight", {H, static_cast<int64_t>(n_aux + 1) * H}, Role::aux_fusion, -1,
      model::Component::dense_mlp, S::Split::cols);
  add("layer_fusion_weights", model::DType::f32, {L, L + 1}, Role::final_mix, -1, model::Component::other,
      S::Split::replicate, S::Store::raw);
  // the slot-0 fused readout and the slot initialisation (the optional fused readout group).
  mat("mtp_slot0.eh_proj.weight", {H, 2 * H}, Role::fused_readout, -1, model::Component::dense_mlp, S::Split::rows);
  norm("mtp_slot0.enorm.weight", Role::fused_readout, -1);
  norm("mtp_slot0.gate", Role::fused_readout, -1);
  norm("mtp_slot0.hnorm.weight", Role::fused_readout, -1);
  norm("norm.weight", Role::final_mix, -1);
  mat("slot_init.down.weight", {static_cast<int64_t>(n_prop - 1) * aux_r, 2 * H}, Role::fused_readout, -1,
      model::Component::dense_mlp, S::Split::rows);
  norm("slot_init.enorm.weight", Role::fused_readout, -1);
  norm("slot_init.hnorm.weight", Role::fused_readout, -1);
  add("slot_init.slot_embed", model::DType::bf16, {n_prop - 1, H}, Role::fused_readout, -1, model::Component::other,
      S::Split::replicate, S::Store::raw);
  add("slot_init.up", model::DType::bf16, {n_prop - 1, aux_r, H}, Role::fused_readout, -1, model::Component::other,
      S::Split::replicate, S::Store::raw);
  // the causal tail corrector.
  mat("tail_corrector.down_proj.weight", {H, tail_i}, Role::causal_tail, -1, model::Component::dense_mlp,
      S::Split::cols);
  norm("tail_corrector.embed_norm.weight", Role::causal_tail, -1);
  mat("tail_corrector.gate_proj.weight", {tail_i, 2 * H}, Role::causal_tail, -1, model::Component::dense_mlp,
      S::Split::rows);
  norm("tail_corrector.h_norm.weight", Role::causal_tail, -1);
  mat("tail_corrector.up_proj.weight", {tail_i, 2 * H}, Role::causal_tail, -1, model::Component::dense_mlp,
      S::Split::rows);

  // ---- the per-layer tensors --------------------------------------------------------------------------------------
  for (int l = 0; l < L; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    norm(p + "input_layernorm.weight", Role::clsm_qsa, l);
    mat(p + "mlp.gate_proj.weight", {I, H}, Role::clsm_qsa, l, model::Component::dense_mlp, S::Split::rows);
    mat(p + "mlp.up_proj.weight", {I, H}, Role::clsm_qsa, l, model::Component::dense_mlp, S::Split::rows);
    mat(p + "mlp.down_proj.weight", {H, I}, Role::clsm_qsa, l, model::Component::dense_mlp, S::Split::cols);
    add(p + "attn_conv.base_kernel", model::DType::bf16, {2, 2, H}, Role::clsm_qsa, l, model::Component::other,
        S::Split::replicate, S::Store::raw);
    mat(p + "attn_conv.kernel_projection.weight", {aux_r, H}, Role::clsm_qsa, l, model::Component::dense_mlp,
        S::Split::replicate);
    norm(p + "ctx_inject_gate", Role::clsm_qsa, l);
    mat(p + "ctx_inject_proj.weight", {H, H}, Role::clsm_qsa, l, model::Component::dense_mlp, S::Split::replicate);
    add(p + "mlp_conv.base_kernel", model::DType::bf16, {2, 2, H}, Role::clsm_qsa, l, model::Component::other,
        S::Split::replicate, S::Store::raw);
    mat(p + "mlp_conv.kernel_projection.weight", {aux_r, H}, Role::clsm_qsa, l, model::Component::dense_mlp,
        S::Split::replicate);
    norm(p + "post_attention_layernorm.weight", Role::clsm_qsa, l);
    // the CLSM's QSA reader: q / k / v split their head rows, o their input columns; the norms, the q scale and the
    // sink logits stay byte-exact; the output adapters are small replicated projections.
    mat(p + "qsa_reader.q_proj.weight", {q_rows, H}, Role::clsm_qsa, l, model::Component::attention, S::Split::rows);
    mat(p + "qsa_reader.k_proj.weight", {kv_rows, H}, Role::clsm_qsa, l, model::Component::attention, S::Split::rows);
    mat(p + "qsa_reader.v_proj.weight", {kv_rows, H}, Role::clsm_qsa, l, model::Component::attention, S::Split::rows);
    mat(p + "qsa_reader.o_proj.weight", {H, q_cols}, Role::clsm_qsa, l, model::Component::attention, S::Split::cols);
    add(p + "qsa_reader.q_norm.weight", model::DType::bf16, {hd}, Role::clsm_qsa, l, model::Component::norm,
        S::Split::replicate, S::Store::raw);  // the converter's QSA norms are [qsa_head_dim], not [hidden]
    add(p + "qsa_reader.k_norm.weight", model::DType::bf16, {hd}, Role::clsm_qsa, l, model::Component::norm,
        S::Split::replicate, S::Store::raw);
    add(p + "qsa_reader.q_scale", model::DType::bf16, {qh, hd}, Role::clsm_qsa, l, model::Component::attention,
        S::Split::replicate, S::Store::raw);
    add(p + "qsa_reader.sink_logits", model::DType::f32, {qh}, Role::clsm_qsa, l, model::Component::attention,
        S::Split::replicate, S::Store::raw);
    mat(p + "qsa_reader.o_adapt_up.weight", {H, hd}, Role::clsm_qsa, l, model::Component::attention, S::Split::replicate);
    mat(p + "qsa_reader.o_adapt_down.weight", {hd, H}, Role::clsm_qsa, l, model::Component::attention,
        S::Split::replicate);
    // the GDN reader, present where the target layer feeds the draft's GDN state.
    // the converter treats GDN modes past the end of the list as "none"; guard the index the same way.
    const ds2::GdnReaderMode mode = static_cast<size_t>(l) < cfg.gdn_modes.size()
                                        ? cfg.gdn_modes[static_cast<size_t>(l)]
                                        : ds2::GdnReaderMode::none;
    if (mode != ds2::GdnReaderMode::none) {
      const std::string g = p + "gdn_reader.";
      add(p + "clsm_gate.base_scale", model::DType::f32, {H}, Role::gdn, l, model::Component::linear_attention,
          S::Split::replicate, S::Store::raw);
      if (converted) {
        // the converter fuses the conv kernels tap-major, keyed by the layer's GDN mode (not its index): a readonly
        // layer keeps its own q kernel [4][H]; an inblock layer fuses q + kv into one [4][4H] kernel.
        if (mode == ds2::GdnReaderMode::readonly)
          add(g + "conv_q_tapmajor", model::DType::bf16, {4, H}, Role::gdn, l, model::Component::linear_attention,
              S::Split::replicate, S::Store::raw);
        else
          add(g + "conv_qkv_tapmajor", model::DType::bf16, {4, 4 * H}, Role::gdn, l, model::Component::linear_attention,
              S::Split::replicate, S::Store::raw);
      } else {
        add(g + "conv_q_weight", model::DType::bf16, {H, 4}, Role::gdn, l, model::Component::linear_attention,
            S::Split::replicate, S::Store::raw);
        if (mode == ds2::GdnReaderMode::inblock_wy)
          add(g + "conv_kv_weight", model::DType::bf16, {3 * H, 4}, Role::gdn, l, model::Component::linear_attention,
              S::Split::replicate, S::Store::raw);
      }
      mat(g + "in_proj_z.weight", {2 * H, H}, Role::gdn, l, model::Component::linear_attention, S::Split::rows);
      add(g + "norm.weight", model::DType::bf16, {128}, Role::gdn, l, model::Component::norm, S::Split::replicate,
          S::Store::raw);  // the converter's literal GDN key width
      mat(g + "out_proj.weight", {H, 2 * H}, Role::gdn, l, model::Component::linear_attention, S::Split::cols);
      mat(g + "q_proj.weight", {H, H}, Role::gdn, l, model::Component::linear_attention, S::Split::rows);
      if (mode == ds2::GdnReaderMode::inblock_wy) {
        add(g + "A_log", model::DType::f32, {32}, Role::gdn, l, model::Component::linear_attention,
            S::Split::replicate, S::Store::raw);  // the converter's literal in-block WY width
        add(g + "dt_bias", model::DType::f32, {32}, Role::gdn, l, model::Component::linear_attention,
            S::Split::replicate, S::Store::raw);
        mat(g + "in_proj_a.weight", {32, H}, Role::gdn, l, model::Component::linear_attention, S::Split::replicate);
        mat(g + "in_proj_b.weight", {32, H}, Role::gdn, l, model::Component::linear_attention, S::Split::replicate);
        mat(g + "kv_proj.weight", {3 * H, H}, Role::gdn, l, model::Component::linear_attention, S::Split::rows);
      }
    }
  }
  return out;
}

LoadPlan load_plan(const model::Checkpoint &ck, const arch::dspine2::DSpine2Config &cfg, const LoadOptions &opt) {
  // The FP8 policy, before anything else. The loader binds the public checkpoint's BF16 / F32 / I64 draft tensors and
  // has no FP8 binding path: an FP8 weight selection fails by name with the supported checkpoint. use_fp8_weights in
  // config.json describes the FP8 target model, never the draft, so it is informational and never rejects on its own.
  if (opt.fp8)
    throw std::runtime_error(std::string(kPrefix) +
                             ": FP8 weight selection has no binding path; supported checkpoint: " + kSupported +
                             " (BF16 / F32 / I64 draft tensors); use_fp8_weights=true describes the FP8 target model, "
                             "not the draft");
  // Demanded FP8 tensor names (a caller's plan selecting FP8 tensors): each absent one fails through the shared
  // contract primitive, which names the missing tensor and the supported checkpoint.
  std::vector<std::string> present;
  present.reserve(ck.size());
  for (const auto &ti : ck.tensors()) present.push_back(ti.name);
  ds2::dspine2_check_demanded_tensors(cfg, opt.fp8_demanded, present);
  // A demanded name that resolves to a present tensor still has no FP8 binding path: the selection fails by name.
  for (const auto &name : opt.fp8_demanded) {
    const auto *t = ck.find(name);
    if (!t) continue;  // absent: the primitive above already failed it
    if (!is_fp8(t->dtype))
      throw std::runtime_error(std::string(kPrefix) + ": demanded FP8 tensor " + name + " is present as " +
                               dtype_str(t->dtype) + ", not FP8; no FP8 binding path exists; supported checkpoint: " +
                               kSupported);
    throw std::runtime_error(std::string(kPrefix) + ": demanded FP8 tensor " + name +
                             " has no FP8 binding path; supported checkpoint: " + kSupported +
                             " (BF16 / F32 / I64 draft tensors)");
  }

  const PackLayout layout = detect_pack_layout(ck.dir());
  const std::string layout_str = std::string(pack_layout_name(layout));
  std::vector<TensorSpec> contract = tensor_contract(cfg, layout);

  // Two-pass validation: every required tensor is present first -- a missing name is the primary signal of a wrong
  // layout or a stale checkpoint -- then dtype and shape are checked per tensor. A missing or malformed tensor is a
  // failure here, before any device allocation (the plan is built only after the whole checkpoint validates).
  for (const auto &t : contract) {
    if (!ck.find(t.name))
      throw std::runtime_error(std::string(kPrefix) + ": missing required tensor " + t.name + " -- the DSpine2 " +
                               layout_str +
                               " contract requires it; supported checkpoint: " + kSupported +
                               " (a raw Hugging Face directory is converted by scripts/qwen4/convert_dspine2_pack.py)");
  }
  for (const auto &t : contract) {
    const auto *ti = ck.find(t.name);
    if (ti->dtype != t.dtype) {
      if (is_fp8(ti->dtype))
        throw std::runtime_error(std::string(kPrefix) + ": tensor " + t.name + " is FP8 (" + dtype_str(ti->dtype) +
                                 "), the contract expects " + dtype_str(t.dtype) +
                                 " -- no FP8 binding path exists; supported checkpoint: " + kSupported +
                                 " (BF16 / F32 / I64 draft tensors); use_fp8_weights describes the FP8 target model, "
                                 "not the draft");
      throw std::runtime_error(std::string(kPrefix) + ": tensor " + t.name + " has dtype " + dtype_str(ti->dtype) +
                               ", the " + layout_str + " contract expects " + dtype_str(t.dtype) +
                               "; supported checkpoint: " + kSupported);
    }
    if (ti->shape != t.shape)
      throw std::runtime_error(std::string(kPrefix) + ": tensor " + t.name + " has shape " + shape_str(ti->shape) +
                               ", the " + layout_str + " contract expects " + shape_str(t.shape) +
                               "; supported checkpoint: " + kSupported);
  }

  // Stale or foreign names: every tensor the checkpoint holds must be in the contract. This is what rejects an
  // upstream conv kernel inside a tap-major pack, a DFlash `blocks.*` tensor, or an embed / lm_head table in the
  // draft directory (the draft shares the target's Qwen4 head tables; it carries none of its own).
  std::set<std::string> names;
  for (const auto &t : contract) names.insert(t.name);
  for (const auto &ti : ck.tensors()) {
    if (names.count(ti.name)) continue;
    std::string msg = std::string(kPrefix) + ": unexpected tensor " + ti.name + " -- not in the DSpine2 " +
                      layout_str + " contract; stale or foreign names are rejected (supported checkpoint: " +
                      kSupported + ")";
    if (has_head_name(ti.name))
      msg += "; the draft shares the target's Qwen4 embedding / lm_head tables (Head::embed_table / Head::lm_weights)"
             " and carries no tables of its own";
    throw std::runtime_error(std::move(msg));
  }

  // The placement: one DenseSpec per contract tensor (nothing appended, nothing skipped), grouped by role.
  LoadPlan plan;
  plan.layout = layout;
  plan.tensors = std::move(contract);
  for (const auto &t : plan.tensors) {
    S sp;
    sp.name = t.name;
    sp.split = t.split;
    sp.store = t.store;
    sp.comp = t.comp;
    sp.layer = t.layer;
    plan.dense.push_back(std::move(sp));
    plan.by_role[t.role].push_back(t.name);
  }
  plan.covered = plan.dense.size();
  if (plan.covered != plan.tensors.size())
    throw std::logic_error(std::string(kPrefix) + ": internal -- the placement covers " +
                           std::to_string(plan.covered) + " of " + std::to_string(plan.tensors.size()) +
                           " contract tensors");
  return plan;
}

}  // namespace xenithium::arch::qwen38::dspine2_loader