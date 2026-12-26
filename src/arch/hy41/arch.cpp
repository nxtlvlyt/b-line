#include "xenithium/arch/hy41/arch.hpp"

#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/arch/hy41/pack_format.hpp"

namespace xenithium::arch::hy41 {

namespace {

using model::Component;
using model::ModelConfig;

model::TensorRole classify_name(std::string_view name) {
  model::TensorRole r;
  if (name.find("embed_tokens") != std::string_view::npos) {
    r.comp = Component::embedding;
  } else if (name.find("lm_head") != std::string_view::npos) {
    r.comp = Component::lm_head;
  } else if (name.find("hyper_conn") != std::string_view::npos ||
             name.find("hyper_head") != std::string_view::npos) {
    r.comp = Component::hyper_connection;
  } else if (name.find("visual") != std::string_view::npos || name.find("vision") != std::string_view::npos) {
    r.comp = Component::vision;
  } else if (name.find("mtp.") != std::string_view::npos) {
    r.comp = Component::mtp;
  } else if (name.find("engram") != std::string_view::npos) {
    r.comp = (name.find("embedding") != std::string_view::npos) ? Component::ple_table : Component::ple;
  } else if (name.find("self_attn") != std::string_view::npos) {
    r.comp = Component::attention;
  } else if (name.find("mlp.gate") != std::string_view::npos) {
    r.comp = Component::router;
  } else if (name.find("shared_experts") != std::string_view::npos) {
    r.comp = Component::shared_expert;
  } else if (name.find("mlp.experts") != std::string_view::npos ||
             name.find("routed_expert") != std::string_view::npos) {
    r.comp = Component::routed_experts;
  } else if (name.find(".mlp.") != std::string_view::npos) {
    r.comp = Component::dense_mlp;
  } else if (name.find("norm") != std::string_view::npos) {
    r.comp = Component::norm;
  } else {
    r.comp = Component::other;
  }
  return r;
}

class Hy41Arch final : public model::Arch {
 public:
  explicit Hy41Arch(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "hy41"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "hy41 (Tencent Hy4.1-flash): " << c_.layers << " layers ("
      << c_.n_dsa_layers() << " global DSA-MLA + " << c_.n_swa_layers() << " SWA-MLA), "
      << "hidden " << c_.hidden << ", vocab " << c_.vocab << "\n"
      << "  LatentMoE: " << c_.n_routed_experts << " routed experts (top-" << c_.topk
      << ", " << c_.moe_hidden << "x" << c_.moe_intermediate << " INT4-g" << c_.moe_int4_group
      << ") + 1 shared expert, 4-stream iHC, 4-layer zero-VRAM Engram\n";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override { return classify_name(name); }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *) const override {
    std::vector<std::string> errs;
    auto req = [&](const std::string &name) {
      if (!ck.find(name)) errs.push_back("hy41: missing tensor " + name);
    };
    req("model.embed_tokens.weight");
    req("model.norm.weight");
    req("lm_head.weight");
    req("model.hc_head.hc_head_fn");
    req("model.hc_head.hc_head_base");
    req("model.hc_head.hc_head_scale");
    for (int i = 0; i < c_.layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i);
      req(p + ".input_layernorm.weight");
      req(p + ".post_attention_layernorm.weight");
      req(p + ".hc_attn_layer.hc_pre.hc_fn");
      req(p + ".hc_attn_layer.hc_pre.hc_base");
      req(p + ".hc_attn_layer.hc_pre.hc_scale");
      req(p + ".hc_mlp_layer.hc_pre.hc_fn");
      req(p + ".hc_mlp_layer.hc_pre.hc_base");
      req(p + ".hc_mlp_layer.hc_pre.hc_scale");
      req(p + ".self_attn.q_a_proj.weight");
      req(p + ".self_attn.q_a_layernorm.weight");
      req(p + ".self_attn.q_b_proj.weight");
      req(p + ".self_attn.kv_a_proj_with_mqa.weight");
      req(p + ".self_attn.kv_a_layernorm.weight");
      req(p + ".self_attn.kv_b_proj.weight");
      req(p + ".self_attn.linear_gate.weight");
      req(p + ".self_attn.o_proj.weight");
      req(p + ".self_attn.post_proj_norm.weight");
      req(p + ".self_attn.learnable_sink_param");
      if (c_.is_moe_layer(i)) {
        req(p + ".mlp.gate.weight");
        req(p + ".mlp.gate.e_score_correction_bias");
        req(p + ".mlp.routed_expert_down_proj.weight");
        req(p + ".mlp.routed_expert_up_proj.weight");
        req(p + ".mlp.combine_output_norm.weight");
        req(p + ".mlp.shared_experts.gate_proj.weight");
        req(p + ".mlp.shared_experts.up_proj.weight");
        req(p + ".mlp.shared_experts.down_proj.weight");
        auto check_expert_proj = [&](const std::string &base, int out_dim, int cols) {
          Hy41MatrixFmt fmt = Hy41MatrixFmt::int4;
          if (!try_detect_hy41_matrix_fmt(ck, base, fmt)) {
            errs.push_back("hy41: missing expert tensor " + base +
                           " (expected _packed+_scale or _iq3_s/_iq2_s/_iq2_xxs/_iq1_m/_iq1_s)");
            return;
          }
          const uint64_t n_exp = static_cast<uint64_t>(c_.n_routed_experts);
          if (fmt == Hy41MatrixFmt::int4) {
            const auto *pk = ck.find(base + "_packed");
            const auto *sc = ck.find(base + "_scale");
            const int grp = (c_.moe_int4_group > 0) ? c_.moe_int4_group : 128;
            if ((cols % 8) != 0 || (cols % grp) != 0) {
              errs.push_back("hy41: invalid INT4 dims for " + base);
              return;
            }
            const uint64_t exp_pk_b = n_exp * static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(cols / 8) * 4u;
            const uint64_t exp_sc_b =
                n_exp * static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(cols / grp) * 2u;
            if (!pk || pk->shape.empty() || pk->shape[0] != c_.n_routed_experts || pk->bytes != exp_pk_b) {
              errs.push_back("hy41: shape/byte mismatch on " + base + "_packed");
            }
            if (!sc || sc->shape.empty() || sc->shape[0] != c_.n_routed_experts || sc->bytes != exp_sc_b) {
              errs.push_back("hy41: shape/byte mismatch on " + base + "_scale");
            }
          } else {
            const std::string tname = base + "_" + hy41_matrix_fmt_name(fmt);
            const auto *ti = ck.find(tname);
            const uint64_t exp_b = n_exp * static_cast<uint64_t>(hy41_matrix_expert_bytes(out_dim, cols, fmt));
            if (!ti || ti->shape.empty() || ti->shape[0] != c_.n_routed_experts || ti->bytes != exp_b) {
              errs.push_back("hy41: shape/byte mismatch on " + tname);
            }
          }
        };
        check_expert_proj(p + ".mlp.experts.gate_up_proj", 2 * c_.moe_intermediate, c_.moe_hidden);
        check_expert_proj(p + ".mlp.experts.down_proj", c_.moe_hidden, c_.moe_intermediate);
      } else {
        req(p + ".mlp.gate_proj.weight");
        req(p + ".mlp.up_proj.weight");
        req(p + ".mlp.down_proj.weight");
        req(p + ".mlp.post_fc2_norm.weight");
      }
      if (c_.engram_slot(i) >= 0) {
        req(p + ".engram_layer.value_proj.weight");
        req(p + ".engram_layer.value_proj.bias");
        req(p + ".engram_layer.key_projs.0.weight");
        req(p + ".engram_layer.key_projs.0.bias");
        req(p + ".engram_layer.norm_key.0.weight");
        req(p + ".engram_layer.norm_query.0.weight");
        req(p + ".engram_layer.lookup_per_head_norms.0.weight");
        req(p + ".engram_layer.unified_pre_gamma");
        req(p + ".engram_layer.unified_per_hc_scales.0");
      }
    }
    return errs;
  }

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override {
    return {};
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    model::Budget b;
    // Matrix-absorbed MLA KV: only 576 elements/tok on 12 global DSA layers!
    const int64_t kv_dim = static_cast<int64_t>(c_.kv_lora_rank + c_.qk_rope_head_dim);
    const int64_t dsa_bpt = (p.kv_bytes == 1)
                                ? (kv_dim / 2 + (kv_dim / 32) * 2)  // int4 g32: 324 B/tok/layer
                                : (p.kv_bytes == 2 ? kv_dim * 2 : kv_dim + 4);
    b.kv_bytes_per_token = static_cast<int64_t>(c_.n_dsa_layers()) * dsa_bpt;
    b.experts_per_card = c_.expert_range(0, std::max(1, p.cards)).count;
    b.unique_experts = c_.n_routed_experts;

    bool used_pack = false;
    if (ck.size() > 0) {
      try {
        const auto pack = detect_hy41_pack_summary(
            ck, c_.layers, c_.first_k_dense_replace, c_.n_routed_experts, c_.moe_hidden, c_.moe_intermediate,
            c_.moe_int4_group);
        b.expert_bytes = static_cast<int64_t>(pack.routed_bytes_all_experts);
        if (c_.n_routed_experts > 0) {
          const uint64_t total = static_cast<uint64_t>(pack.routed_bytes_all_experts);
          const uint64_t n_exp = static_cast<uint64_t>(c_.n_routed_experts);
          const uint64_t topk = static_cast<uint64_t>(std::max(0, c_.topk));
          const uint64_t q = total / n_exp;
          const uint64_t rem = total % n_exp;
          b.expert_step_bytes = static_cast<int64_t>(q * topk + (rem * topk) / n_exp);
        } else {
          b.expert_step_bytes = 0;
        }
        used_pack = true;
      } catch (...) {
        // Incomplete/synthetic checkpoint: fall back to Wave-1 INT4 byte formula below.
      }
    }
    if (!used_pack) {
      const int64_t e_bytes = static_cast<int64_t>(3) * c_.moe_intermediate *
                              (c_.moe_hidden / 2 + (c_.moe_hidden / c_.moe_int4_group) * 2);
      const int64_t n_moe = c_.layers - c_.first_k_dense_replace;
      b.expert_bytes = n_moe * c_.n_routed_experts * e_bytes;
      b.expert_step_bytes = n_moe * c_.topk * e_bytes;
    }
    return b;
  }

 private:
  Config c_;
};

}  // namespace

model::ArchEntry entry() {
  return model::ArchEntry{
      "hy41",
      "Tencent Hy4.1-flash (42L Hybrid 3:1 SWA+DSA-MLA, LatentMoE INT4, 4-stream iHC, 4L Engram)",
      "Hy4.1-flash-INT4",
      "hy_v4_flash",
      [](const ModelConfig &c) { return Config::matches(c); },
      [](const ModelConfig &c) -> std::unique_ptr<model::Arch> {
        return std::make_unique<Hy41Arch>(Config::parse(c));
      },
  };
}

}  // namespace xenithium::arch::hy41
