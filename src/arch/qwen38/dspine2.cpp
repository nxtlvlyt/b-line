// B-Line v1.5.7 · Qwen4 (qwen38) opt-in DSpine2 zero-KV drafter adapter implementation.
#include "xenithium/arch/qwen38/dspine2.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "xenithium/arch/common/dspine2/chain_ref.hpp"
#include "xenithium/arch/qwen38/dspine2_chain.hpp"
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/kernels/drafter/dspine2.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::qwen38 {

Qwen38DSpine2::Qwen38DSpine2(xenithium::Fabric &fab, const std::string &dir, int slots, int num_target_layers)
    : fab_(fab), dir_(dir), nc_(static_cast<int>(fab.size())), slots_(std::max(1, slots)) {
  const auto info = arch::dspine2::detect_dspine2_dir(dir);
  if (!info.is_dspine2) {
    throw std::invalid_argument("qwen38 dspine2: directory does not declare a DSpine2 architecture: " + dir);
  }
  cfg_ = info.cfg;
  vram_ = arch::dspine2::compute_vram_accounting(cfg_, slots_);

  if (num_target_layers > kMaxTrackedTargetLayers) {
    throw std::invalid_argument("qwen38 dspine2: target layer count exceeds kMaxTrackedTargetLayers (64)");
  }
  target_layers_ = num_target_layers;
  // Every tap must name a layer the target actually has (QA: a tap past the target's
  // layer count fails during model construction, with the layer named).
  const auto tap_in_target = [&](int l, const char *what) {
    if (l < 0 || l >= num_target_layers)
      throw std::invalid_argument(std::string("qwen38 dspine2: ") + what + " tap layer " + std::to_string(l) +
                                  " is outside the target's 0.." + std::to_string(num_target_layers - 1));
  };
  for (int l : cfg_.aux_target_layers) tap_in_target(l, "feature");
  for (int l : cfg_.qsa_target_layers) tap_in_target(l, "qsa");
  eager_gdn_mask_.assign(static_cast<size_t>(std::max(1, num_target_layers)), false);
  for (int l : cfg_.gdn_layer_map) {
    if (l < 0) continue;
    if (l >= num_target_layers || l >= kMaxTrackedTargetLayers) {
      throw std::invalid_argument("qwen38 dspine2: gdn_layer_map entry out of target range: " + std::to_string(l));
    }
    if (!eager_gdn_mask_[static_cast<size_t>(l)]) {
      eager_gdn_mask_[static_cast<size_t>(l)] = true;
      eager_gdn_layers_.push_back(l);
    }
  }
  std::sort(eager_gdn_layers_.begin(), eager_gdn_layers_.end());

  slot_states_.resize(static_cast<size_t>(slots_));
  for (auto &st : slot_states_) st.init(cfg_);

  // Align each slot's persistent state slab to 256 bytes (~58 KiB/slot; 0 draft KV ring).
  const size_t raw_b = std::max<size_t>(cfg_.persistent_slot_bytes(), slot_states_[0].byte_size());
  slot_state_bytes_ = (raw_b + 255u) & ~size_t{255u};

  seg_pre_pin_ = static_cast<int32_t *>(fab_.alloc_host(std::max<size_t>(kSegWordsCount * sizeof(int32_t), 4096u)));
  std::memset(seg_pre_pin_, 0, kSegWordsCount * sizeof(int32_t));

  // The pinned read-back buffer slot_restored deserializes the slabs' persistent state from.
  snap_pin_ = static_cast<uint8_t *>(fab_.alloc_host(slot_state_bytes_));
  std::memset(snap_pin_, 0, slot_state_bytes_);

  card_slot_slab_.assign(static_cast<size_t>(nc_), nullptr);
  seg_pre_dev_.assign(static_cast<size_t>(nc_), nullptr);
  noise_.assign(static_cast<size_t>(slots_), NoiseRec{});
  // The step capture buffers: one per card, sized for the largest step (kernels::kMaxRows rows).
  const size_t feat_bytes = static_cast<size_t>(kernels::kMaxRows) * feature_cols() * sizeof(bf16);
  const size_t bnd_bytes = static_cast<size_t>(kernels::kMaxRows) * boundary_cols() * sizeof(bf16);
  feat_dev_.assign(static_cast<size_t>(nc_), nullptr);
  bnd_dev_.assign(static_cast<size_t>(nc_), nullptr);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    card_slot_slab_[static_cast<size_t>(c)] = fab_.alloc(static_cast<size_t>(c), slot_state_bytes_ * static_cast<size_t>(slots_));
    q.memset(card_slot_slab_[static_cast<size_t>(c)], 0, slot_state_bytes_ * static_cast<size_t>(slots_));
    seg_pre_dev_[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), kSegWordsCount * sizeof(int32_t)));
    q.memset(seg_pre_dev_[static_cast<size_t>(c)], 0, kSegWordsCount * sizeof(int32_t));
    feat_dev_[static_cast<size_t>(c)] = static_cast<bf16 *>(fab_.alloc(static_cast<size_t>(c), feat_bytes));
    bnd_dev_[static_cast<size_t>(c)] = static_cast<bf16 *>(fab_.alloc(static_cast<size_t>(c), bnd_bytes));
    q.wait();
  }

  std::fprintf(stderr,
               "qwen38: DSpine2 zero-KV drafter attached (%s, %zu B/slot, %.2f MiB @ %d slots, %.1f MiB VRAM saved vs DFlash2, %zu eager GDN layers)\n",
               cfg_.architecture.c_str(),
               slot_state_bytes_,
               static_cast<double>(slot_state_bytes_ * static_cast<size_t>(slots_)) / (1024.0 * 1024.0),
               slots_,
               static_cast<double>(-vram_.net_delta_bytes) / (1024.0 * 1024.0),
               eager_gdn_layers_.size());
}

Qwen38DSpine2::~Qwen38DSpine2() {
  for (void *p : card_slot_slab_) {
    if (p) fab_.release(p);
  }
  for (int32_t *p : seg_pre_dev_) {
    if (p) fab_.release(p);
  }
  for (bf16 *p : feat_dev_) {
    if (p) fab_.release(p);
  }
  for (bf16 *p : bnd_dev_) {
    if (p) fab_.release(p);
  }
  if (seg_pre_pin_) fab_.release(seg_pre_pin_);
  if (snap_pin_) fab_.release(snap_pin_);
}

bool Qwen38DSpine2::is_eager_gdn_layer(int target_layer) const {
  return target_layer >= 0 && static_cast<size_t>(target_layer) < eager_gdn_mask_.size() &&
         eager_gdn_mask_[static_cast<size_t>(target_layer)];
}

void Qwen38DSpine2::reset_slot(int slot) {
  if (slot < 0 || slot >= slots_) return;
  slot_states_[static_cast<size_t>(slot)].reset();
  const size_t off = static_cast<size_t>(slot) * slot_state_bytes_;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    q.memset(static_cast<uint8_t *>(card_slot_slab_[static_cast<size_t>(c)]) + off, 0, slot_state_bytes_);
    q.wait();
  }
}

std::vector<std::pair<void *, size_t>> Qwen38DSpine2::snap_pieces(int c, int slot) const {
  if (c < 0 || c >= nc_ || slot < 0 || slot >= slots_) return {};
  uint8_t *base = static_cast<uint8_t *>(card_slot_slab_[static_cast<size_t>(c)]);
  return {{base + static_cast<size_t>(slot) * slot_state_bytes_, slot_state_bytes_}};
}

void Qwen38DSpine2::prepare_precommitted_seg_records(const int32_t *base_seg_words,
                                                     int num_segs,
                                                     const bool *seg_precommitted_flags) {
  std::memcpy(seg_pre_pin_, base_seg_words, kSegWordsCount * sizeof(int32_t));
  for (int i = 0; i < num_segs; ++i) {
    if (seg_precommitted_flags && seg_precommitted_flags[i]) {
      int32_t *w = seg_pre_pin_ + i * kernels::kSegRec;
      w[kernels::kSegAccept] = 0;
      kernels::rec_word_set(w, kernels::kSegPath, kernels::kSegPathHi, 0ull);
    }
  }
}

void Qwen38DSpine2::upload_precommitted_seg_records(int c) {
  fab_.compute(c).memcpy(seg_pre_dev_[static_cast<size_t>(c)], seg_pre_pin_, kSegWordsCount * sizeof(int32_t));
}

void Qwen38DSpine2::check_strides(const arch::dspine2::DSpine2Config &cfg, const TargetStrides &st, int cards) {
  if (st.gdn_slot_S == 0 || st.gdn_slot_win == 0)
    throw std::invalid_argument("qwen38 dspine2: binding strides carry no per-slot GDN state (slot_S / slot_win must be positive)");
  if (st.qsa_ring_bytes == 0 || st.qsa_slot_pages <= 0)
    throw std::invalid_argument("qwen38 dspine2: binding strides carry no per-slot QSA ring / page table");
  const size_t state = static_cast<size_t>(cfg.gdn_num_v_heads / cards) * cfg.gdn_head_dim * cfg.gdn_head_dim;
  if (st.gdn_slot_S != state)
    throw std::invalid_argument("qwen38 dspine2: binding gdn_slot_S " + std::to_string(st.gdn_slot_S) + " differs from the " + std::to_string(state) +
                                " floats per slot the GDN reader reads on each of " + std::to_string(cards) + " card(s)");
}

void Qwen38DSpine2::check_server_qsa(const arch::dspine2::DSpine2Config &cfg, const ServerQsaLayout &q) {
  if (!q.present) return;  // the flat bf16 view: the chain reads it as-is (reference / test path)
  if (q.kv != static_cast<int>(kernels::QsaKv::bf16) && q.kv != static_cast<int>(kernels::QsaKv::i8))
    throw std::invalid_argument("qwen38 dspine2: the server QSA KV dtype " + std::to_string(q.kv) +
                                " is not supported by the draft chain's flat bf16 translation (bf16 / int8 only)");
  if (q.hkv != cfg.num_kv_heads || q.head_dim != cfg.head_dim)
    throw std::invalid_argument("qwen38 dspine2: the server QSA geometry (" + std::to_string(q.hkv) + " kv heads x " + std::to_string(q.head_dim) +
                                ") differs from the checkpoint contract (" + std::to_string(cfg.num_kv_heads) + " x " + std::to_string(cfg.head_dim) +
                                ") -- the chain's flat bf16 rows would misalign");
  if (q.page_tokens <= 0 || q.slot_pages <= 0 || q.pool_pages <= 0)
    throw std::invalid_argument("qwen38 dspine2: the server QSA layout carries page_tokens " + std::to_string(q.page_tokens) +
                                ", slot_pages " + std::to_string(q.slot_pages) + " or pool_pages " + std::to_string(q.pool_pages) +
                                " (all must be positive)");
  if (!q.pages)
    throw std::invalid_argument("qwen38 dspine2: the server QSA layout has no resident page table");
  if (q.kv == static_cast<int>(kernels::QsaKv::i8) && (!q.ks || !q.vs))
    throw std::invalid_argument("qwen38 dspine2: the server QSA int8 layout has no resident scale pool");
  const size_t k_row = static_cast<size_t>(q.hkv) * static_cast<size_t>(q.page_tokens) * static_cast<size_t>(q.head_dim) *
                       (q.kv == static_cast<int>(kernels::QsaKv::bf16) ? 2 : 1);
  if (q.k_page_bytes < k_row)
    throw std::invalid_argument("qwen38 dspine2: the server QSA layout's k_page_bytes " + std::to_string(q.k_page_bytes) +
                                " is undersized for the " + std::to_string(k_row) + " K bytes per page the layout declares");
  if (q.v_page_bytes == 0 || q.k_page_floats == 0 || q.v_page_floats == 0)
    throw std::invalid_argument("qwen38 dspine2: the server QSA layout carries zero per-page V bytes / scale floats");
}

void Qwen38DSpine2::bind_target(const TargetBinding &tb) {
  if (binding_.target_layers > 0)
    throw std::logic_error("qwen38 dspine2: bind_target twice (the read-only target view is bound once)");
  if (tb.target_layers <= 0 || tb.target_layers > kMaxTrackedTargetLayers)
    throw std::invalid_argument("qwen38 dspine2: binding target_layers outside 1.." + std::to_string(kMaxTrackedTargetLayers));
  if (tb.target_layers != target_layers_)
    throw std::invalid_argument("qwen38 dspine2: binding target layer count " + std::to_string(tb.target_layers) +
                                " differs from the adapter's " + std::to_string(target_layers_));
  if (static_cast<int>(tb.views.size()) != nc_)
    throw std::invalid_argument("qwen38 dspine2: binding holds " + std::to_string(tb.views.size()) + " card views, the adapter runs on " + std::to_string(nc_));
  if (static_cast<int>(tb.gdn_win_pair.size()) != nc_)
    throw std::invalid_argument("qwen38 dspine2: binding holds " + std::to_string(tb.gdn_win_pair.size()) + " card conv-window rows, the adapter runs on " + std::to_string(nc_));
  check_strides(cfg_, tb.strides, nc_);
  check_server_qsa(cfg_, tb.qsa);
  // The gdn_layer_map must cover every draft layer and name only layers the binding carries
  // (the supplied Qwen4 contract: [null, null, 34, 34, 38] -> eager GDN layers {34, 38}).
  if (static_cast<int>(cfg_.gdn_layer_map.size()) != cfg_.num_layers)
    throw std::invalid_argument("qwen38 dspine2: gdn_layer_map holds " + std::to_string(cfg_.gdn_layer_map.size()) +
                                " entries, the checkpoint declares " + std::to_string(cfg_.num_layers) + " draft layers");
  for (int l : cfg_.gdn_layer_map) {
    if (l < 0) continue;
    if (std::find(eager_gdn_layers_.begin(), eager_gdn_layers_.end(), l) == eager_gdn_layers_.end())
      throw std::invalid_argument("qwen38 dspine2: gdn_layer_map layer " + std::to_string(l) + " is not an eager GDN layer");
  }
  const int n_qsa = static_cast<int>(cfg_.qsa_target_layers.size());
  const int n_gdn = static_cast<int>(eager_gdn_layers_.size());
  if (n_qsa > arch::dspine2::DSpine2TargetView::kMaxQsaRefs)
    throw std::invalid_argument("qwen38 dspine2: " + std::to_string(n_qsa) + " QSA taps exceed the target view's capacity");
  if (n_gdn > arch::dspine2::DSpine2TargetView::kMaxGdnRefs)
    throw std::invalid_argument("qwen38 dspine2: " + std::to_string(n_gdn) + " GDN layers exceed the target view's capacity");
  for (int c = 0; c < nc_; ++c) {
    const auto &v = tb.views[static_cast<size_t>(c)];
    if (v.card != c)
      throw std::invalid_argument("qwen38 dspine2: card view " + std::to_string(c) + " declares card " + std::to_string(v.card));
    if (v.num_qsa != n_qsa)
      throw std::invalid_argument("qwen38 dspine2: card " + std::to_string(c) + " view holds " + std::to_string(v.num_qsa) +
                                  " QSA taps, the contract names " + std::to_string(n_qsa));
    for (int i = 0; i < n_qsa; ++i) {
      const int l = cfg_.qsa_target_layers[static_cast<size_t>(i)];
      if (v.qsa_layers[static_cast<size_t>(i)] != l)
        throw std::invalid_argument("qwen38 dspine2: card " + std::to_string(c) + " QSA tap " + std::to_string(i) +
                                    " is target layer " + std::to_string(v.qsa_layers[static_cast<size_t>(i)]) + ", the contract names " + std::to_string(l));
      if (l >= tb.target_layers)
        throw std::invalid_argument("qwen38 dspine2: QSA tap layer " + std::to_string(l) + " is past the target's " + std::to_string(tb.target_layers) + " layers");
      if (!v.qsa_k_cache[static_cast<size_t>(i)] || !v.qsa_v_cache[static_cast<size_t>(i)])
        throw std::invalid_argument("qwen38 dspine2: target QSA layer " + std::to_string(l) + " has no resident K / V cache on card " + std::to_string(c));
    }
    if (v.num_gdn != n_gdn)
      throw std::invalid_argument("qwen38 dspine2: card " + std::to_string(c) + " view holds " + std::to_string(v.num_gdn) +
                                  " GDN layers, the contract maps " + std::to_string(n_gdn));
    for (int i = 0; i < n_gdn; ++i) {
      const int el = eager_gdn_layers_[static_cast<size_t>(i)];
      if (v.gdn_layers[static_cast<size_t>(i)] != el)
        throw std::invalid_argument("qwen38 dspine2: card " + std::to_string(c) + " GDN ref " + std::to_string(i) +
                                    " is target layer " + std::to_string(v.gdn_layers[static_cast<size_t>(i)]) + ", the map names " + std::to_string(el));
      if (el >= tb.target_layers)
        throw std::invalid_argument("qwen38 dspine2: GDN map layer " + std::to_string(el) + " is past the target's " + std::to_string(tb.target_layers) + " layers");
      if (!v.gdn_S_readonly[static_cast<size_t>(i)])
        throw std::invalid_argument("qwen38 dspine2: target GDN layer " + std::to_string(el) + " has no resident read-only state on card " + std::to_string(c));
      const auto &wp = tb.gdn_win_pair[static_cast<size_t>(c)][static_cast<size_t>(i)];
      if (!wp.first || !wp.second)
        throw std::invalid_argument("qwen38 dspine2: target GDN layer " + std::to_string(el) + " has no committed conv window (both parities) on card " + std::to_string(c));
    }
  }
  binding_ = tb;
  // The orchestration lands with the server's own state: a paged QSA layout binding means
  // draft_chain translates the requested slot's pages into the chain's flat bf16 contract and
  // reads that slot's GDN state. A flat bf16
  // binding (the reference / test path) is not the server's state and leaves the flag off.
  orchestration_landed_ = tb.qsa.present;
}

void Qwen38DSpine2::on_target_commit(int slot, int accept_rows, int gdn_par,
                                     const std::function<void(int)> &mark_precommitted,
                                     const float *const *committed_rows) {
  if (slot < 0 || slot >= slots_ || accept_rows <= 0) return;  // nothing accepted: no replay
  arch::dspine2::DSpine2SlotSnapshot &st = slot_states_[static_cast<size_t>(slot)];
  // Explicit accepted-row replay into DSpine2's persistent state: advance each eager GDN layer's
  // 3-tap boundary ring with the committed hidden rows and the slot's committed position. The
  // target's GDN state is never written here -- the bound view holds read-only pointers, and the
  // rows arrive from the caller's committed capture (null = the device-side path alone).
  if (committed_rows) {
    const size_t n_g = eager_gdn_layers_.size();
    if (st.gdn_bnd.size() < n_g)
      throw std::logic_error("qwen38 dspine2: slot state holds no boundary rings (reset_slot / init missing)");
    // Validate every layer's rows BEFORE the first push: a malformed replay leaves the slot's
    // state untouched (no partial advance behind a named error).
    for (size_t g = 0; g < n_g; ++g) {
      if (!committed_rows[g])
        throw std::invalid_argument("qwen38 dspine2: on_target_commit committed_rows is null for eager GDN layer " +
                                    std::to_string(eager_gdn_layers_[g]));
    }
    for (size_t g = 0; g < n_g; ++g) st.gdn_bnd[g].push_commit(committed_rows[g], accept_rows, /*is_cont=*/true);
  }
  st.committed_pos += accept_rows;
  // Sync the replayed persistent state into the per-card slabs: the prefix-cache snapshot pieces
  // (snap_pieces) expose exactly these bytes, so a snapshot captures the replay.
  {
    const std::vector<uint8_t> bytes = st.serialize();
    const size_t off = static_cast<size_t>(slot) * slot_state_bytes_;
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      q.memcpy(static_cast<uint8_t *>(card_slot_slab_[static_cast<size_t>(c)]) + off, bytes.data(), bytes.size());
      q.wait();
    }
  }
  // The device-side eager commit executor (the runtime path): unchanged contract -- called for the
  // eager GDN layers; `mark_precommitted` fires ONLY when every layer's committed S was advanced.
  if (eager_commit_fn_ && !eager_gdn_layers_.empty()) {
    bool all_ok = true;
    for (int l : eager_gdn_layers_) {
      if (!eager_commit_fn_(slot, l, accept_rows, gdn_par)) all_ok = false;
    }
    if (all_ok && mark_precommitted) {
      for (int l : eager_gdn_layers_) mark_precommitted(l);
    }
  }
}

void Qwen38DSpine2::slot_restored(int slot) {
  if (slot < 0 || slot >= slots_) return;
  const size_t off = static_cast<size_t>(slot) * slot_state_bytes_;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    q.wait();  // the restore's copies have landed before the read-back (XEN_SNAP_NOSYNC=1 included)
    q.memcpy(snap_pin_, static_cast<uint8_t *>(card_slot_slab_[static_cast<size_t>(c)]) + off, slot_state_bytes_);
    q.wait();
  }
  // A partial / truncated / corrupt / foreign piece fails here with the named deserialization
  // error ("dspine2 snapshot: ..."), before the mirror adopts anything.
  arch::dspine2::DSpine2SlotSnapshot restored;
  restored.deserialize(snap_pin_, slot_state_bytes_);  // throws the named "dspine2 snapshot: ..." error
  if (restored.hidden != cfg_.hidden_size || restored.d_sp != cfg_.sdcb_spine_dim)
    throw std::runtime_error("dspine2 snapshot: geometry mismatch (hidden " + std::to_string(restored.hidden) + " != " +
                             std::to_string(cfg_.hidden_size) + ", spine " + std::to_string(restored.d_sp) + " != " +
                             std::to_string(cfg_.sdcb_spine_dim) + ") -- a foreign or stale slot state");
  slot_states_[static_cast<size_t>(slot)] = restored;  // the mirror adopts the restored state
}

// Retain all DSpine2 BMG ESIMD kernel wrappers in device AOT link for payload & spill verification.
const void *const *dspine2_kernel_table(size_t *count) {
  static const void *const kDSpine2KernelAnchors[] = {
    reinterpret_cast<const void *>(&kernels::dspine2::entry_aux_dual_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::slot_init_ctx0),
    reinterpret_cast<const void *>(&kernels::dspine2::conv2_prep_steer),
    reinterpret_cast<const void *>(&kernels::dspine2::conv2_finish_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_qsa_qkv_prep),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_qsa_splitk_indirect),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_qsa_combine_blk7_sink_gate),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_gdn_conv4_prep),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_gdn_state_wy7_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::clsm_gdn_gate_add),
    reinterpret_cast<const void *>(&kernels::dspine2::gdn_replay_commit_only),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_gather_dot_2d),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_core_dyn_softmax),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_weighted_gather_acc),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_qsp_spine7_fused),
    reinterpret_cast<const void *>(&kernels::dspine2::sdcb_writeback_ctx_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::tail_triple_norm),
    reinterpret_cast<const void *>(&kernels::dspine2::tail_pfx_attn),
    reinterpret_cast<const void *>(&kernels::dspine2::tail_cand_coupled_sample),
  };
  if (count) *count = sizeof(kDSpine2KernelAnchors) / sizeof(kDSpine2KernelAnchors[0]);
  return kDSpine2KernelAnchors;
}

// ---- runtime wiring (wave 5): head tables, weight consumption, noise, readiness --------------------------

void Qwen38DSpine2::bind_head(const HeadTables &ht) {
  if (head_.vocab > 0) throw std::logic_error("qwen38 dspine2: bind_head called twice");
  if (static_cast<int>(ht.embed.size()) != nc_ || static_cast<int>(ht.lm.size()) != nc_)
    throw std::invalid_argument("qwen38 dspine2: head tables must hold one entry per card (" + std::to_string(nc_) + ")");
  for (int c = 0; c < nc_; ++c) {
    if (!ht.embed[static_cast<size_t>(c)])
      throw std::invalid_argument("qwen38 dspine2: null embedding table on card " + std::to_string(c));
    if (!ht.lm[static_cast<size_t>(c)])
      throw std::invalid_argument("qwen38 dspine2: null lm_head weights on card " + std::to_string(c));
  }
  if (ht.hidden != cfg_.hidden_size)
    throw std::invalid_argument("qwen38 dspine2: head tables hidden " + std::to_string(ht.hidden) +
                                " != checkpoint hidden " + std::to_string(cfg_.hidden_size));
  if (ht.vocab <= 0) throw std::invalid_argument("qwen38 dspine2: head tables vocab must be positive");
  head_ = ht;
}

void Qwen38DSpine2::load_weights() {
  if (store_) return;  // exactly once; a second call is a no-op
  const model::Checkpoint ck = model::Checkpoint::open(dir_);
  const auto plan = dspine2_loader::load_plan(ck, cfg_);  // named "dspine2 loader" errors on a bad pack
  auto store = std::make_unique<load::DenseStore>(fab_);
  store->load(ck, plan.dense);
  weight_bytes_ = 0;
  for (uint64_t a : store->stats().card_alloc) weight_bytes_ += a;
  store_ = std::move(store);
  std::fprintf(stderr, "qwen38: DSpine2 draft weights placed (%.2f MiB, %.2f MiB adapter total)\n",
               weight_mib(), vram_total_mib());
}

const load::DeviceTensor &Qwen38DSpine2::weight(int card, const std::string &name) const {
  if (!store_ || card < 0 || card >= nc_)
    throw std::logic_error("qwen38 dspine2: weight(\"" + name + "\") requested before load_weights() or on a bad card");
  return store_->at(card, name);  // named error on an unknown tensor name
}

void Qwen38DSpine2::set_noise(int slot, uint64_t key, uint64_t pos, float inv_temp) {
  if (slot < 0 || slot >= slots_)
    throw std::invalid_argument("qwen38 dspine2: noise slot " + std::to_string(slot) + " out of range");
  NoiseRec &n = noise_[static_cast<size_t>(slot)];
  n.key = key;
  n.pos = pos;
  n.inv_temp = inv_temp;
  n.set = true;
}

bool Qwen38DSpine2::draft_ready() const {
  // Landed: with the server's paged QSA binding
  // draft_chain translates the requested slot's pages into the chain's flat bf16 contract and reads
  // that slot's GDN state; the chain remains a single-card pass, so TP>1 degrades to plain decode
  // (named). Without the paged binding (the flat reference path) the flag stays off and the engine
  // decodes plainly (model.cpp's depth gate) -- never a misleading success.
  if (nc_ != 1) return false;
  if (head_.vocab <= 0 || !store_) return false;
  if (gdn_probed_) return orchestration_landed_;
  gdn_probed_ = true;
  // One-shot device-capability probe: the GDN reader kernels' work group (head_dim lanes, capped at
  // the kernel's kMaxWg) must fit this device. A device that rejects the launch is permanently
  // blocked with the named reason; the engine's draft-depth routing gates on this.
  constexpr int kh = 1, vh = 2, hd = 128;  // valid GQA shape (vh % kh == 0, hd % 16 == 0), rows = 1
  auto &q = fab_.compute(0);
  auto *S = static_cast<float *>(fab_.alloc(0, static_cast<size_t>(vh) * hd * hd * sizeof(float)));
  auto *kl = static_cast<float *>(fab_.alloc(0, static_cast<size_t>(kh) * hd * sizeof(float)));
  auto *vl = static_cast<float *>(fab_.alloc(0, static_cast<size_t>(vh) * hd * sizeof(float)));
  auto *gl = static_cast<float *>(fab_.alloc(0, static_cast<size_t>(vh) * sizeof(float)));
  auto *bl = static_cast<float *>(fab_.alloc(0, static_cast<size_t>(vh) * sizeof(float)));
  try {
    kernels::dspine2::gdn_replay_commit_only(q, S, kl, vl, gl, bl, 1, vh, kh, hd);
    q.wait_and_throw();
  } catch (const std::exception &e) {
    gdn_blocked_ = true;
    gdn_blocked_reason_ = e.what();
  }
  fab_.release(S);
  fab_.release(kl);
  fab_.release(vl);
  fab_.release(gl);
  fab_.release(bl);
  return orchestration_landed_;
}

// =============================================================================================
// Chain orchestration. draft_chain() sequences the existing
// DSpine2 kernel family over the committed target state to emit `depth` draft tokens, mirroring
// drafter.py _draft_graph through chain_ref.hpp semantics: every gemm consumes bf16-rounded
// activations (the device dense_gemm contract; chain_ref's gemm mirror rounds its inputs
// internally, so both sides feed identical bf16 values to every gemm), and every kept rounding
// point uses crf::bf16r -- the identical helper the host mirror uses. The pass gates on
// slot/depth/weights/head/target/nc_ and returns {} (never throws) so the engine's plain-decode
// routing stays intact whenever the drafter is not ready.
// =============================================================================================

namespace {

// Host-mirror helpers (identical formulas to the reference the device kernels were validated
// against) + a card-0 scratch workspace whose allocations are all released when the pass returns.
namespace crf = xenithium::arch::dspine2::chain_ref;
namespace ds2 = xenithium::arch::dspine2;

struct ChainWs {
  const ChainOps &ops;
  std::vector<void *> held;
  explicit ChainWs(const ChainOps &o) : ops(o) {}
  ChainWs(const ChainWs &) = delete;
  ChainWs &operator=(const ChainWs &) = delete;
  ~ChainWs() {
    for (void *p : held)
      if (p) ops.release(p);
  }
  void *raw(size_t bytes) {
    if (bytes == 0) return nullptr;
    void *p = ops.alloc(bytes);
    held.push_back(p);
    return p;
  }
  float *f32(size_t n) { return static_cast<float *>(raw(n * sizeof(float))); }
  bf16 *bf16_buf(size_t n) { return static_cast<bf16 *>(raw(n * sizeof(bf16))); }
  int32_t *i32(size_t n) { return static_cast<int32_t *>(raw(n * sizeof(int32_t))); }
};

template <class... A>
std::function<void(A...)> on(sycl::queue &q, sycl::event (*kernel)(sycl::queue &, A...)) {
  return [&q, kernel](A... a) { kernel(q, a...); };
}

// Unpacks the packed bf16 dense tile layout (the exact inverse of src/kernels/pack.cpp's dense_offset:
// 16-row tiles x 128-column groups, kDenseCalls x kDenseCallElems per block, one k-pair = one 4-byte
// copy) into row-major [n][k]. The lm_head arrives as packed tiles on the card; the chain scores its
// rows from pinned host memory, so draft_chain unpacks once per pass. k % 128 != 0 carries a tail
// group per tile; the lm_head (k = hidden) has none, but the mapping stays the packer's exact inverse.
void lm_tiles_unpack(const uint16_t *tiles, int n, int k, uint16_t *out) {
  const int tiles_n = n / 16;
  const int full = k / 128;
  const int tail_calls = (k % 128) / 16;
  const size_t block = static_cast<size_t>(kernels::kDenseCalls) * kernels::kDenseCallElems;  // 2048 uint16 elems
  for (int r = 0; r < n; ++r) {
    const int t = r / 16, lane = r % 16;
    uint16_t *row = out + static_cast<size_t>(r) * k;
    for (int g = 0; g < full; ++g) {
      const uint16_t *blk = tiles + static_cast<size_t>(g * tiles_n + t) * block;
      for (int j = 0; j < 8; ++j)
        for (int p = 0; p < 8; ++p) {
          const uint16_t *src = blk + j * kernels::kDenseCallElems + p * 32 + lane * 2;
          uint16_t *dst = row + g * 128 + j * 16 + p * 2;
          dst[0] = src[0];
          dst[1] = src[1];
        }
    }
    if (tail_calls) {
      const uint16_t *blk =
          tiles + static_cast<size_t>(full) * tiles_n * block + static_cast<size_t>(t) * tail_calls * kernels::kDenseCallElems;
      for (int j = 0; j < tail_calls; ++j)
        for (int p = 0; p < 8; ++p) {
          const uint16_t *src = blk + j * kernels::kDenseCallElems + p * 32 + lane * 2;
          uint16_t *dst = row + full * 128 + j * 16 + p * 2;
          dst[0] = src[0];
          dst[1] = src[1];
        }
    }
  }
}

// Unpacks the packed int8 dense tile layout (pack_dense_i8 / dense_offset's exact inverse, one byte
// per element) into row-major [n][k] codes and dequantises each row on the way out:
// bf16(code * scale[row]) -- RNE via ds2::f32_to_bf16_bits, the same rounding the chain's gemm
// mirror applies to its inputs. The target deployment stores lm_head this way (int8 codes, one fp32
// scale per row -- DeployParams' dense_bytes default), and the dequantised rows are the values the
// on-card W8A8 head gemm scores (dense_ref_i8: acc * scale[row]). k % 128 != 0 carries a tail group
// per tile; the lm_head (k = hidden) has none, but the mapping stays the packer's exact inverse.
void lm_tiles_unpack_i8(const uint8_t *tiles, const float *scales, int n, int k, uint16_t *out) {
  const int tiles_n = n / 16;
  const int full = k / 128;
  const int tail_calls = (k % 128) / 16;
  const size_t block = static_cast<size_t>(kernels::kDenseCalls) * kernels::kDenseCallElems;  // 2048 int8 elems
  for (int r = 0; r < n; ++r) {
    const int t = r / 16, lane = r % 16;
    const float sc = scales[r];
    uint16_t *row = out + static_cast<size_t>(r) * k;
    for (int g = 0; g < full; ++g) {
      const uint8_t *blk = tiles + static_cast<size_t>(g * tiles_n + t) * block;
      for (int j = 0; j < 8; ++j)
        for (int p = 0; p < 8; ++p) {
          const uint8_t *src = blk + j * kernels::kDenseCallElems + p * 32 + lane * 2;
          uint16_t *dst = row + g * 128 + j * 16 + p * 2;
          dst[0] = ds2::f32_to_bf16_bits(static_cast<float>(static_cast<int8_t>(src[0])) * sc);
          dst[1] = ds2::f32_to_bf16_bits(static_cast<float>(static_cast<int8_t>(src[1])) * sc);
        }
    }
    if (tail_calls) {
      const uint8_t *blk =
          tiles + static_cast<size_t>(full) * tiles_n * block + static_cast<size_t>(t) * tail_calls * kernels::kDenseCallElems;
      for (int j = 0; j < tail_calls; ++j)
        for (int p = 0; p < 8; ++p) {
          const uint8_t *src = blk + j * kernels::kDenseCallElems + p * 32 + lane * 2;
          uint16_t *dst = row + full * 128 + j * 16 + p * 2;
          dst[0] = ds2::f32_to_bf16_bits(static_cast<float>(static_cast<int8_t>(src[0])) * sc);
          dst[1] = ds2::f32_to_bf16_bits(static_cast<float>(static_cast<int8_t>(src[1])) * sc);
        }
    }
  }
}
}  // namespace

std::vector<int32_t> Qwen38DSpine2::draft_chain(int slot, const DraftRoute &route, int depth) {
  // Gates: degrade to plain decode without throwing. The engine routes via draft_ready(); these
  // guards keep a direct call (parity tests) safe. nc_ != 1: the chain orchestrates card 0 only --
  // TP>1 degrades to plain decode (documented; the chain is a single-card pass).
  if (slot < 0 || slot >= slots_) return {};
  if (depth < 1) return {};
  if (!weights_loaded() || !head_bound() || !target_bound()) return {};
  if (nc_ != 1) return {};
  depth = std::min(depth, cfg_.block_proposals());
  if (depth < 1) return {};

  auto &q = fab_.compute(0);
  namespace k2 = kernels::dspine2;
  const ChainOps card0{
      .alloc = [this](size_t bytes) { return fab_.alloc(0, bytes); },
      .release = [this](void *p) { fab_.release(p); },
      .copy = [&q](void *dst, const void *src, size_t bytes) { q.memcpy(dst, src, bytes).wait_and_throw(); },
      .zero = [&q](void *dst, size_t bytes) { q.memset(dst, 0, bytes).wait_and_throw(); },
      .weight = [this](const std::string &name) -> const load::DeviceTensor & { return weight(0, name); },
      .dense_gemm = [&q](int rows, const bf16 *x, const kernels::DenseWeights &w, float *y) { kernels::dense_gemm(q, rows, x, w, y); },
      .entry_aux_dual_norm = on(q, k2::entry_aux_dual_norm),
      .conv2_prep_steer = on(q, k2::conv2_prep_steer),
      .conv2_finish_norm = on(q, k2::conv2_finish_norm),
      .clsm_qsa_qkv_prep = on(q, k2::clsm_qsa_qkv_prep),
      .clsm_qsa_splitk_indirect = on(q, k2::clsm_qsa_splitk_indirect),
      .clsm_qsa_combine_blk7_sink_gate = on(q, k2::clsm_qsa_combine_blk7_sink_gate),
      .clsm_gdn_conv4_prep = on(q, k2::clsm_gdn_conv4_prep),
      .clsm_gdn_state_wy7_norm = on(q, k2::clsm_gdn_state_wy7_norm),
      .clsm_gdn_gate_add = on(q, k2::clsm_gdn_gate_add),
      .sdcb_gather_dot_2d = on(q, k2::sdcb_gather_dot_2d),
      .sdcb_weighted_gather_acc = on(q, k2::sdcb_weighted_gather_acc),
      .sdcb_qsp_spine7_fused = on(q, k2::sdcb_qsp_spine7_fused),
      .sdcb_writeback_ctx_norm = on(q, k2::sdcb_writeback_ctx_norm),
      .tail_triple_norm = on(q, k2::tail_triple_norm),
      .tail_cand_coupled_sample = on(q, k2::tail_cand_coupled_sample),
  };
  // The slot's view: the GDN pointers offset to the requested slot's committed state (the binding
  // holds card-level slot-0 pointers), and -- with the server's paged QSA layout -- the target's
  // paged / quantized KV translated into the chain's flat bf16 contract. The translation is
  // per-pass scratch (the zero-KV contract holds: nothing persists between passes, no separate KV
  // cache); a malformed server state degrades to plain decode with the error named on stderr
  // (bind_target validated the layout at load).
  ds2::DSpine2TargetView view = slot_view(binding_.views[0], binding_.strides, slot);
  std::vector<void *> scratch;
  const auto release_scratch = [&] {
    for (void *p : scratch)
      if (p) card0.release(p);
  };
  if (binding_.qsa.present) {
    // The chain's shared QSA plan (run_draft_chain builds the identical one): the positions whose
    // rows the translation materialises.
    const ds2::ClsmQsaPlan plan =
        ds2::build_clsm_qsa_plan(static_cast<int32_t>(route.pos), {}, 0, 1, false, 2048, cfg_.qsa_local_window, cfg_.qsa_block_size);
    if (!plan.positions.empty()) {
      try {
        for (int li = 0; li < view.num_qsa; ++li) {
          void *kf = nullptr, *vf = nullptr;
          translate_paged_qsa_kv(card0, binding_.qsa, slot, plan.positions, view.qsa_k_cache[static_cast<size_t>(li)],
                                 view.qsa_v_cache[static_cast<size_t>(li)], kf, vf);
          scratch.push_back(kf);
          scratch.push_back(vf);
          view.qsa_k_cache[static_cast<size_t>(li)] = kf;
          view.qsa_v_cache[static_cast<size_t>(li)] = vf;
        }
      } catch (const std::exception &e) {
        std::fprintf(stderr, "qwen38 dspine2: draft chain degraded to plain decode (malformed server state): %s\n", e.what());
        release_scratch();
        return {};
      }
    }
  }
  // D1/D9: the chain scores the target lm_head rows at hop / pass-1 / tail (chain_ref's contract).
  // head_.lm[0] is the packed lm_head the target deployment stores (pointer-validated at bind_head):
  // the on-card default (DeployParams dense_bytes = 1) stores it as int8 codes with one fp32 scale
  // per row (arch.cpp's rows-split lm_head, quantised at load), and a bf16-stored head arrives as
  // packed bf16 tiles. Both storages are accepted: the tile layout is unpacked into row-major
  // pinned host memory once per pass -- correctness first, the per-pass cost is accepted (todo 4
  // caches it) -- and the int8 rows are dequantised on the way out (bf16(code * scale[row]), the
  // values the on-card W8A8 head gemm scores), so both feed the chain the same scoring math. A
  // missing / malformed pack degrades to plain decode with the reason named on stderr (the same
  // contract as the QSA translation above).
  const kernels::DenseWeights &lmw = *head_.lm[static_cast<size_t>(0)];
  const bool lm_i8 = lmw.kind == kernels::DenseKind::i8;
  if (!lmw.valid() || (lmw.kind != kernels::DenseKind::bf16 && !lm_i8) || lmw.n != head_.vocab ||
      lmw.k != cfg_.hidden_size || lmw.n != cfg_.vocab_size) {
    std::fprintf(stderr, "qwen38 dspine2: draft chain degraded to plain decode (lm_head pack missing or shape mismatch)\n");
    release_scratch();
    return {};
  }
  bf16 *lm_out = static_cast<bf16 *>(fab_.alloc_host(static_cast<size_t>(lmw.n) * lmw.k * sizeof(bf16)));
  scratch.push_back(lm_out);
  if (lm_i8) {
    // The store's two regions copied on their own (dense_store.cpp's layout): the packed codes
    // (pack_dense_i8's tiles, one byte per element) at the block head and the per-row scales
    // (one fp32 per row) at scale_off -- DenseWeights::bytes()'s single span assumes no padding.
    const size_t codes_bytes = static_cast<size_t>(lmw.n) * lmw.k;
    std::vector<uint8_t> codes_host(codes_bytes);
    std::vector<float> scales_host(static_cast<size_t>(lmw.n));
    q.memcpy(codes_host.data(), lmw.w, codes_bytes).wait_and_throw();
    q.memcpy(scales_host.data(), lmw.scale, scales_host.size() * sizeof(float)).wait_and_throw();
    lm_tiles_unpack_i8(codes_host.data(), scales_host.data(), lmw.n, lmw.k, reinterpret_cast<uint16_t *>(lm_out));
  } else {
    const size_t lm_bytes = lmw.bytes();  // n * k * 2 for bf16
    std::vector<uint8_t> lm_tiles_host(lm_bytes);
    q.memcpy(lm_tiles_host.data(), lmw.w, lm_bytes).wait_and_throw();
    lm_tiles_unpack(reinterpret_cast<const uint16_t *>(lm_tiles_host.data()), lmw.n, lmw.k,
                    reinterpret_cast<uint16_t *>(lm_out));
  }

  std::vector<int32_t> out = run_draft_chain(
      card0,
      {cfg_, view, slot_state(slot), head_.embed[0], reinterpret_cast<const bf16 *>(lm_out), feat_dev_[0], route,
       noise(slot)},
      depth);
  release_scratch();
  return out;
}

std::vector<int32_t> run_draft_chain(const ChainOps &ops, const ChainState &in, int depth) {
  const ds2::DSpine2Config &cfg = in.cfg;
  const Qwen38DSpine2::DraftRoute &route = in.route;
  const int H = cfg.hidden_size;
  const int L = cfg.num_layers;
  const int n_prop = cfg.block_proposals();
  const int rows = n_prop;
  const int n_aux = static_cast<int>(cfg.aux_target_layers.size());
  const int n_hops = static_cast<int>(cfg.qsp_hop_layers.size());
  const int qh = cfg.num_q_heads, kvh = cfg.num_kv_heads, hd = cfg.head_dim;
  const int q_cols = qh * hd, kv_rows = kvh * hd;
  const int d_sp = cfg.sdcb_spine_dim, sp_nh = cfg.sdcb_spine_heads;
  const int sp_hd = d_sp / sp_nh;
  const int k_core = cfg.sdcb_k_core, top_m = cfg.sdcb_top_m;
  const int I_sz = cfg.intermediate_size;
  const int kh_g = cfg.gdn_num_k_heads, vh_g = cfg.gdn_num_v_heads, hd_g = cfg.gdn_head_dim;
  const int kdim = kh_g * hd_g, vdim = vh_g * hd_g, C = kdim + kdim + vdim;
  const int read_rank = cfg.sdcb_read_rank;
  const int tail_i = cfg.tail.tail_intermediate_size;
  const int aux_r = cfg.aux_fusion_rank;
  const int k_cand = std::min(cfg.tail.k_cand, k_core);
  const float eps = cfg.rms_norm_eps;
  const float theta = cfg.rope_theta;
  const float scale_g = std::pow(static_cast<float>(hd_g), -0.5f);
  const bool valid = route.aux_valid;
  const int64_t pos = route.pos;
  const int L_c = static_cast<int>(pos);  // target QSA cache context length == committed length
  const int splits = 2;

  // D1: the chain scores the target lm_head rows (hop / pass-1 / tail) and gathers the expected
  // embedding (e_pred / e_cur / raw_e). Without either table it cannot score, so it degrades
  // honestly (empty) -- the same gate as chain_ref::chain_run.
  if (!in.embed || !in.lm) return {};

  ChainWs ws(ops);
  const bf16 *embed_tbl = in.embed;  // pinned host table, device-readable over PCIe
  const bf16 *lm_tbl = in.lm;        // pinned host lm_head table: the scoring table (D1)

  // -- host<->device movers ----------------------------------------------------------------------
  auto dl = [&](const float *dev, size_t n) {
    std::vector<float> h(n);
    ops.copy(h.data(), dev, n * sizeof(float));
    return h;
  };
  auto ul = [&](float *dev, const std::vector<float> &h) {
    ops.copy(dev, h.data(), h.size() * sizeof(float));
  };
  // fp32 host -> bf16 device (RNE): the dense_gemm x contract. chain_ref's gemm mirror rounds its
  // inputs internally, so both sides feed identical bf16 values to every gemm.
  auto ul_bf16 = [&](bf16 *dev, const std::vector<float> &h) {
    std::vector<bf16> b(h.size());
    for (size_t i = 0; i < h.size(); ++i) b[i] = bf16(h[i]);
    ops.copy(dev, b.data(), h.size() * sizeof(bf16));
  };
  // fp32 device -> bf16 device (RNE), via host.
  auto cast_d = [&](const float *src, size_t n) {
    std::vector<float> h(n);
    ops.copy(h.data(), src, n * sizeof(float));
    bf16 *dst = ws.bf16_buf(n);
    ul_bf16(dst, h);
    return dst;
  };
  // -- weight conversions ------------------------------------------------------------------------
  auto mat = [&](const std::string &name) { return ops.weight(name).dense(); };
  // bf16 raw tensor [n] -> fp32 device [n].
  auto raw_norm = [&](const std::string &name, size_t n) {
    const auto &t = ops.weight(name);
    std::vector<uint16_t> bits(n);
    ops.copy(bits.data(), t.ptr, n * sizeof(uint16_t));
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = ds2::bf16_bits_to_f32(bits[i]);
    float *dst = ws.f32(n);
    ul(dst, f);
    return dst;
  };
  // bf16 raw tensor [n] -> host f32 (for the host-side rms of the aux capture).
  auto raw_norm_h = [&](const std::string &name, size_t n) {
    const auto &t = ops.weight(name);
    std::vector<uint16_t> bits(n);
    ops.copy(bits.data(), t.ptr, n * sizeof(uint16_t));
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = ds2::bf16_bits_to_f32(bits[i]);
    return f;
  };
  auto raw_f32_dev = [&](const std::string &name) {
    return reinterpret_cast<const float *>(ops.weight(name).ptr);
  };
  // conv2 phase weights [2H] = [w_prev(H) | w_cur(H)] from the raw bf16 base_kernel [2][2][H]:
  // chain_ref passes base[p][1] as w_prev and base[p][0] as w_cur (the kernel loads conv2_w[c]
  // as the prev multiplier and conv2_w[H+c] as the cur multiplier).
  auto conv2_w = [&](const std::string &name, int phase) {
    const auto &t = ops.weight(name);
    std::vector<uint16_t> bits(4 * H);
    ops.copy(bits.data(), t.ptr, bits.size() * sizeof(uint16_t));
    std::vector<float> w(2 * H);
    for (int c = 0; c < H; ++c) {
      w[c] = ds2::bf16_bits_to_f32(bits[static_cast<size_t>(phase) * 2 * H + H + c]);      // base[p][1]
      w[H + c] = ds2::bf16_bits_to_f32(bits[static_cast<size_t>(phase) * 2 * H + c]);       // base[p][0]
    }
    float *dst = ws.f32(2 * H);
    ul(dst, w);
    return dst;
  };

  // Per-layer norm weights (device fp32; consumed by the per-row RMS kernel).
  std::vector<float *> in_norm_f32(L), post_norm_f32(L);
  for (int l = 0; l < L; ++l) {
    in_norm_f32[l] = raw_norm("layers." + std::to_string(l) + ".input_layernorm.weight", H);
    post_norm_f32[l] = raw_norm("layers." + std::to_string(l) + ".post_attention_layernorm.weight", H);
  }
  float *final_norm_f32 = raw_norm("norm.weight", H);
  float *ctx_norm_f32 = raw_norm("context_norm.weight", H);
  float *mtp_ew_f32 = raw_norm("mtp_slot0.enorm.weight", H);
  float *mtp_hw_f32 = raw_norm("mtp_slot0.hnorm.weight", H);
  float *si_ew_f32 = raw_norm("slot_init.enorm.weight", H);
  float *si_hw_f32 = raw_norm("slot_init.hnorm.weight", H);
  std::vector<std::vector<float>> aux_norms_h(n_aux);
  for (int i = 0; i < n_aux; ++i)
    aux_norms_h[i] = raw_norm_h("aux_fusion.norms." + std::to_string(i) + ".weight", H);

  // ---- entry: fused readout + slot init + context projection (chain_ref.hpp entry) -------------
  // raw_e = the anchor token's embedding row (pinned host table read directly).
  std::vector<float> raw_e_h(H);
  bf16 *raw_e_bf16;
  {
    const auto *row = reinterpret_cast<const uint16_t *>(embed_tbl) + static_cast<size_t>(route.anchor_tok) * H;
    std::vector<uint16_t> bits(H);
    std::memcpy(bits.data(), row, H * sizeof(uint16_t));
    for (int d = 0; d < H; ++d) raw_e_h[d] = ds2::bf16_bits_to_f32(bits[d]);
    raw_e_bf16 = ws.bf16_buf(H);
    ops.copy(raw_e_bf16, bits.data(), H * sizeof(uint16_t));
  }
  // h_prev: the route's target-final hidden at the anchor (host bf16 bits) -- zero when null.
  std::vector<float> h_prev_h(H, 0.f);
  if (route.h_prev) {
    std::vector<uint16_t> bits(H);
    std::memcpy(bits.data(), route.h_prev, H * sizeof(uint16_t));
    for (int d = 0; d < H; ++d) h_prev_h[d] = crf::bf16r(ds2::bf16_bits_to_f32(bits[d]));
  }
  // aux capture: the step's feature rows at the anchor's capture row, [n_aux][H] bf16 (device).
  std::vector<float> aux_h(static_cast<size_t>(n_aux) * H, 0.f);
  if (valid && route.anchor_row >= 0) {
    std::vector<uint16_t> bits(static_cast<size_t>(n_aux) * H);
    const auto *src = reinterpret_cast<const uint16_t *>(in.features) +
                      static_cast<size_t>(route.anchor_row) * static_cast<size_t>(n_aux) * H;
    ops.copy(bits.data(), src, bits.size() * sizeof(uint16_t));
    for (size_t i = 0; i < bits.size(); ++i) aux_h[i] = ds2::bf16_bits_to_f32(bits[i]);
  }
  // aux_cat: each captured row plain-RMS'd with its own norm weight, bf16-rounded (gemm input
  // form); zeros when !valid. The aux fusion itself runs unconditionally (chain_ref).
  bf16 *aux_cat_bf16 = ws.bf16_buf(static_cast<size_t>(n_aux) * H);
  {
    std::vector<float> aux_cat_h(static_cast<size_t>(n_aux) * H, 0.f);
    std::vector<float> tmp(H);
    if (valid)
      for (int i = 0; i < n_aux; ++i) {
        crf::rms_norm(H, aux_h.data() + static_cast<size_t>(i) * H, aux_norms_h[i].data(), eps, tmp.data(), true);
        for (int d = 0; d < H; ++d) aux_cat_h[static_cast<size_t>(i) * H + d] = tmp[d];
      }
    ul_bf16(aux_cat_bf16, aux_cat_h);
  }
  // aux_lat = silu(lin(aux_cat)) bf16-rounded; up_out = lin(aux_lat); h_fused = bf16r(h_prev + up_out).
  bf16 *aux_lat_bf16;
  {
    float *aux_lat_f32 = ws.f32(aux_r);
    ops.dense_gemm(1, aux_cat_bf16, mat("aux_fusion.down.weight"), aux_lat_f32);
    std::vector<float> lat = dl(aux_lat_f32, aux_r);
    for (auto &v : lat) v = crf::bf16r(crf::silu_f(v));
    aux_lat_bf16 = ws.bf16_buf(aux_r);
    ul_bf16(aux_lat_bf16, lat);
  }
  float *up_out_f32 = ws.f32(H);
  ops.dense_gemm(1, aux_lat_bf16, mat("aux_fusion.up.weight"), up_out_f32);
  std::vector<float> up_out_h = dl(up_out_f32, H);
  std::vector<float> h_fused_h(H);
  for (int d = 0; d < H; ++d) h_fused_h[d] = crf::bf16r(h_prev_h[d] + up_out_h[d]);
  bf16 *h_fused_bf16 = ws.bf16_buf(H);
  ul_bf16(h_fused_bf16, h_fused_h);
  // entry dual-norm: e_nmtp/e_nsi from raw_e (always); h_nmtp/h_nsi from h_fused (valid only).
  float *e_nmtp = ws.f32(H), *e_nsi = ws.f32(H), *h_nmtp = ws.f32(H), *h_nsi = ws.f32(H);
  ops.zero(h_nmtp, H * sizeof(float));
  ops.zero(h_nsi, H * sizeof(float));
  ops.entry_aux_dual_norm(raw_e_bf16, raw_e_bf16, mtp_ew_f32, si_ew_f32, e_nmtp, e_nsi, 1, H, H,
                          eps);
  if (valid)
    ops.entry_aux_dual_norm(h_fused_bf16, h_fused_bf16, mtp_hw_f32, si_hw_f32, h_nmtp, h_nsi, 1, H,
                            H, eps);
  std::vector<float> e_nmtp_h = dl(e_nmtp, H), e_nsi_h = dl(e_nsi, H);
  std::vector<float> h_nmtp_h = dl(h_nmtp, H), h_nsi_h = dl(h_nsi, H);
  // mtp branch: h0 = raw_e + eh_proj([e_nmtp; h_nmtp]) when valid.
  std::vector<float> mtp_delta_h(H);
  {
    std::vector<float> cat2(2 * H);
    for (int d = 0; d < H; ++d) {
      cat2[d] = e_nmtp_h[d];
      cat2[H + d] = h_nmtp_h[d];
    }
    bf16 *cat2_bf16 = ws.bf16_buf(2 * H);
    ul_bf16(cat2_bf16, cat2);
    float *mtp_delta_f32 = ws.f32(H);
    ops.dense_gemm(1, cat2_bf16, mat("mtp_slot0.eh_proj.weight"), mtp_delta_f32);
    mtp_delta_h = dl(mtp_delta_f32, H);
    // drafter.py :418 folds mtp_slot0.gate into eh_proj (w = proj * gate[:, None]); the store's
    // tensors are pre-packed tiles, so gate the gemm output instead -- the same values.
    const std::vector<float> mtp_gate_h = raw_norm_h("mtp_slot0.gate", H);
    for (int d = 0; d < H; ++d) mtp_delta_h[static_cast<size_t>(d)] *= mtp_gate_h[static_cast<size_t>(d)];
  }
  std::vector<float> h0_h(H);
  for (int d = 0; d < H; ++d) h0_h[d] = valid ? raw_e_h[d] + mtp_delta_h[d] : raw_e_h[d];
  // slot init: si_lat = silu(lin([e_nsi; h_nsi])) [(n_prop-1)][aux_r]; hs = anc_rms*(slot_embed + si_lat.si_up).
  std::vector<float> slot_embed_h(static_cast<size_t>(n_prop - 1) * H);
  std::vector<float> slot_up_h(static_cast<size_t>(n_prop - 1) * aux_r * H);
  {
    const auto &te = ops.weight("slot_init.slot_embed");
    std::vector<uint16_t> eb(te.bytes / 2);
    ops.copy(eb.data(), te.ptr, te.bytes);
    for (size_t i = 0; i < eb.size(); ++i) slot_embed_h[i] = ds2::bf16_bits_to_f32(eb[i]);
    const auto &tu = ops.weight("slot_init.up");
    std::vector<uint16_t> ub(tu.bytes / 2);
    ops.copy(ub.data(), tu.ptr, tu.bytes);
    for (size_t i = 0; i < ub.size(); ++i) slot_up_h[i] = ds2::bf16_bits_to_f32(ub[i]);
  }
  std::vector<float> si_lat_h(static_cast<size_t>(n_prop - 1) * aux_r);
  {
    std::vector<float> cat2(2 * H);
    for (int d = 0; d < H; ++d) {
      cat2[d] = e_nsi_h[d];
      cat2[H + d] = h_nsi_h[d];
    }
    bf16 *cat2_bf16 = ws.bf16_buf(2 * H);
    ul_bf16(cat2_bf16, cat2);
    float *si_lat_f32 = ws.f32(static_cast<size_t>(n_prop - 1) * aux_r);
    ops.dense_gemm(1, cat2_bf16, mat("slot_init.down.weight"), si_lat_f32);
    si_lat_h = dl(si_lat_f32, si_lat_h.size());
    for (auto &v : si_lat_h) v = crf::bf16r(crf::silu_f(v));
  }
  double e_sq = 0.0;
  for (int d = 0; d < H; ++d) e_sq += static_cast<double>(raw_e_h[d]) * raw_e_h[d];
  const float anc_rms = static_cast<float>(std::sqrt(std::max(e_sq / static_cast<double>(H), 1e-6)));
  std::vector<float> hs(static_cast<size_t>(n_prop - 1) * H);
  for (int j = 0; j < n_prop - 1; ++j)
    for (int d = 0; d < H; ++d) {
      double acc = 0.0;
      for (int r = 0; r < aux_r; ++r)
        acc += static_cast<double>(si_lat_h[static_cast<size_t>(j) * aux_r + r]) *
               static_cast<double>(slot_up_h[static_cast<size_t>(j) * aux_r * H + static_cast<size_t>(r) * H + d]);
      hs[static_cast<size_t>(j) * H + d] =
          anc_rms * (slot_embed_h[static_cast<size_t>(j) * H + d] + static_cast<float>(acc));
    }
  // context projection: taps6 = [aux*vp; h_prev*vp]; base_ctx + per-layer fusion residual -> ctx_delta.
  std::vector<float> taps6_h(static_cast<size_t>(n_aux + 1) * H, 0.f);
  if (valid) {
    for (int i = 0; i < n_aux; ++i)
      for (int d = 0; d < H; ++d) taps6_h[static_cast<size_t>(i) * H + d] = aux_h[static_cast<size_t>(i) * H + d];
    for (int d = 0; d < H; ++d) taps6_h[static_cast<size_t>(n_aux) * H + d] = h_prev_h[d];
  }
  std::vector<float> base_ctx_h(H);
  {
    bf16 *taps6_bf16 = ws.bf16_buf(static_cast<size_t>(n_aux + 1) * H);
    ul_bf16(taps6_bf16, taps6_h);
    float *base_ctx_f32 = ws.f32(H);
    ops.dense_gemm(1, taps6_bf16, mat("context_proj.weight"), base_ctx_f32);
    base_ctx_h = dl(base_ctx_f32, H);
  }
  std::vector<float> layer_fusion_h(static_cast<size_t>(L) * (n_aux + 1));
  {
    const auto &t = ops.weight("layer_fusion_weights");  // f32 raw [L][n_aux+1]
    ops.copy(layer_fusion_h.data(), t.ptr, t.bytes);
  }
  std::vector<float> ctx_delta_h(static_cast<size_t>(L) * H, 0.f);
  {
    float *ctx_delta_dev = ws.f32(static_cast<size_t>(L) * H);
    float *raw_ctx_f32 = ws.f32(H), *ctx5_f32 = ws.f32(H);
    // D6: upstream softmaxes the fusion weights over the tap axis (drafter.py: probs_5x6 =
    // softmax(layer_fusion_weights, axis=-1)); the raw weights were a documented divergence.
    std::vector<float> fusion_probs(static_cast<size_t>(n_aux + 1));
    for (int l = 0; l < L; ++l) {
      crf::softmax_ref(layer_fusion_h.data() + static_cast<size_t>(l) * (n_aux + 1), n_aux + 1,
                       fusion_probs.data());
      std::vector<float> res_ctx(H);
      for (int d = 0; d < H; ++d) {
        double acc = 0.0;
        for (int j = 0; j <= n_aux; ++j)
          acc += static_cast<double>(fusion_probs[static_cast<size_t>(j)]) *
                 static_cast<double>(taps6_h[static_cast<size_t>(j) * H + d]);
        res_ctx[d] = crf::bf16r(static_cast<float>(acc));
      }
      std::vector<float> raw_ctx(H);
      for (int d = 0; d < H; ++d) raw_ctx[d] = base_ctx_h[d] + res_ctx[d];
      ul(raw_ctx_f32, raw_ctx);
      ops.conv2_finish_norm(raw_ctx_f32, ctx_norm_f32, ctx5_f32, 1, H, eps);
      bf16 *ctx5_bf16 = cast_d(ctx5_f32, H);
      ops.dense_gemm(1, ctx5_bf16,
                     mat("layers." + std::to_string(l) + ".ctx_inject_proj.weight"),
                     ctx_delta_dev + static_cast<size_t>(l) * H);
    }
    ctx_delta_h = dl(ctx_delta_dev, static_cast<size_t>(L) * H);
    // drafter.py :430-433 folds ctx_inject_gate into the projection (w = proj * gate[:, None]);
    // gate the gemm output instead -- the gate scales the output rows, the same values.
    for (int l = 0; l < L; ++l) {
      const std::vector<float> g = raw_norm_h("layers." + std::to_string(l) + ".ctx_inject_gate", H);
      for (int d = 0; d < H; ++d) ctx_delta_h[static_cast<size_t>(l) * H + d] *= g[static_cast<size_t>(d)];
    }
  }
  // h = [h0; hs]; context injection: python broadcasts ctx_delta[0] over EVERY row (drafter.py
  // :1004) -- composed as gate_add with a ones gate; hn = rms(h, in_norm[0]) per row.
  float *ones_f32 = ws.f32(H);
  {
    std::vector<float> ones(H, 1.0f);
    ul(ones_f32, ones);
  }
  float *h_f32 = ws.f32(static_cast<size_t>(rows) * H);
  {
    std::vector<float> h_h(static_cast<size_t>(rows) * H);
    for (int d = 0; d < H; ++d) h_h[d] = h0_h[d];
    for (size_t i = 0; i < hs.size(); ++i) h_h[H + i] = hs[i];
    ul(h_f32, h_h);
  }
  if (valid) {
    float *ctx_bcast = ws.f32(static_cast<size_t>(rows) * H);
    std::vector<float> bcast(static_cast<size_t>(rows) * H);
    for (int r = 0; r < rows; ++r)
      for (int d = 0; d < H; ++d) bcast[static_cast<size_t>(r) * H + d] = ctx_delta_h[d];
    ul(ctx_bcast, bcast);
    ops.clsm_gdn_gate_add(h_f32, ctx_bcast, ones_f32, rows, H);
  }
  float *hn_f32 = ws.f32(static_cast<size_t>(rows) * H);
  ops.conv2_finish_norm(h_f32, in_norm_f32[0], hn_f32, rows, H, eps);

  // ---- shared scratch: core ids, rope table, gate-add ones, GDN zero/slope buffers -------------
  const auto &t_core = ops.weight("bridge.core_ids");
  std::vector<int32_t> core_ids_h(k_core);
  if (t_core.bytes == static_cast<size_t>(k_core) * sizeof(int32_t)) {
    ops.copy(core_ids_h.data(), t_core.ptr, t_core.bytes);
  } else {  // i64 pack
    std::vector<int64_t> w64(k_core);
    ops.copy(w64.data(), t_core.ptr, t_core.bytes);
    for (int i = 0; i < k_core; ++i) core_ids_h[i] = static_cast<int32_t>(w64[i]);
  }
  // sdcb_gather_dot_2d reads its ids as [rows][num_cands]: one copy of the shared shortlist per row.
  int32_t *core_ids_dev = ws.i32(static_cast<size_t>(rows) * k_core);
  for (int r = 0; r < rows; ++r)
    ops.copy(core_ids_dev + static_cast<size_t>(r) * k_core, core_ids_h.data(), k_core * sizeof(int32_t));
  // D4: the qkv_prep kernel rotates the FIXED half-split pairs (d, hd/2 + d) read from this table;
  // upstream QSA partial RoPE (partial_rotary_factor=0.25, drafter.py _qk_prep / _rope_cs) rotates
  // the pairs (i, i + qsa_rotary_dim/2) = (i, i + 32) over only the first 64 dims and passes
  // [64, hd) through -- a pairing the kernel cannot express through any table values. The table is
  // therefore the IDENTITY rotation (cos = 1, sin = 0): the kernel applies the Gemma (1 + w) norm
  // only, and the partial RoPE + the D8 q_scale are applied on the host right after it with the
  // oracle's own routine (ds2::apply_neox_rope_partial_f32, bit-exact -- see the QSA reader below).
  const int half = hd / 2;
  float *rope_f32 = ws.f32(static_cast<size_t>(pos + rows) * hd);
  {
    std::vector<float> rope(static_cast<size_t>(pos + rows) * hd);
    for (int64_t p = 0; p < pos + rows; ++p) {
      float *e = rope.data() + static_cast<size_t>(p) * hd;
      for (int i = 0; i < half; ++i) {
        e[i] = 1.0f;        // cos
        e[half + i] = 0.0f; // sin
      }
    }
    ul(rope_f32, rope);
  }

  // ---- layer loop (chain_ref.hpp layers): attention, GDN reader, conv2 residuals, hop ---------
  std::vector<int> eager;
  for (int v : cfg.gdn_layer_map)
    if (v >= 0 && std::find(eager.begin(), eager.end(), v) == eager.end()) eager.push_back(v);
  std::sort(eager.begin(), eager.end());
  auto ring_of = [&](int tlayer) {
    auto it = std::find(eager.begin(), eager.end(), tlayer);
    return it == eager.end() ? -1 : static_cast<int>(it - eager.begin());
  };
  const auto &view = in.view;

  // bridge hop weights (per qsp hop index) + shared spine projections + slope/gate buffers.
  std::vector<float *> read_norm_f32(n_hops), state_norm_f32(n_hops), emb_norm_f32(n_hops);
  std::vector<kernels::DenseWeights> read_gate(n_hops), read_down(n_hops), read_up(n_hops), write_proj(n_hops);
  for (int hi = 0; hi < n_hops; ++hi) {
    const std::string hstr = std::to_string(hi);
    read_norm_f32[hi] = raw_norm("bridge.read_norms." + hstr + ".weight", H);
    state_norm_f32[hi] = raw_norm("bridge.state_norms." + hstr + ".weight", H);
    emb_norm_f32[hi] = raw_norm("bridge.emb_norms." + hstr + ".weight", H);
    read_gate[hi] = mat("bridge.read_gate." + hstr + ".weight");
    read_down[hi] = mat("bridge.read_down." + hstr + ".weight");
    read_up[hi] = mat("bridge.read_up." + hstr + ".weight");
    write_proj[hi] = mat("bridge.write_projs." + hstr + ".weight");
  }
  std::vector<float> raw_inv_temp_h(n_hops), write_scales_h(n_hops), read_res_scales_h(n_hops);
  {
    const auto &t = ops.weight("bridge.raw_inv_temp");
    ops.copy(raw_inv_temp_h.data(), t.ptr, t.bytes);
    const auto &t2 = ops.weight("bridge.write_scales");
    ops.copy(write_scales_h.data(), t2.ptr, t2.bytes);
    // D5: bridge.read_res_scales[hop] scales the read_up projection (drafter.py).
    const auto &t3 = ops.weight("bridge.read_res_scales");
    ops.copy(read_res_scales_h.data(), t3.ptr, t3.bytes);
  }
  const kernels::DenseWeights pfx_q = mat("bridge.pfx_q.weight"), pfx_k = mat("bridge.pfx_k.weight"),
                               pfx_v = mat("bridge.pfx_v.weight");
  // D7: ALiBi slopes are computed from the head count, not a weight (drafter.py _alibi:
  // slopes[i] = -0.25 * 2^(i/max(1,nh-1))). The spine kernel subtracts slope*(m-j)
  // (sdcb_esimd.cpp), matching the oracle's sc[j] = dot*sp_scale - alibi_slope*(m-j), so the
  // per-head slope passed here is +0.25 * 2^(h/max(1,sp_nh-1)) -- the oracle's own values.
  float *slopes_f32 = ws.f32(sp_nh);
  {
    std::vector<float> sl(sp_nh);
    for (int h = 0; h < sp_nh; ++h)
      sl[h] = 0.25f * std::pow(2.0f, static_cast<float>(h) / static_cast<float>(std::max(1, sp_nh - 1)));
    ul(slopes_f32, sl);
  }
  float *rec_gate_b_dev = ws.f32(d_sp);  // one gate per spine channel; 1e30 opens it fully
  {
    std::vector<float> g(d_sp, 1e30f);
    ul(rec_gate_b_dev, g);
  }

  // The SDCB bridge hop: read shortlist -> expected embedding -> spine attention over
  // [raw_e; e_pred] -> upstream writeback h += rms(h) * write_scale * delta (h updated in place).
  auto hop_run = [&](float *hh, int hi) {
    float *hq = ws.f32(static_cast<size_t>(rows - 1) * H);
    ops.conv2_finish_norm(hh, read_norm_f32[hi], hq, rows - 1, H, eps);
    std::vector<float> hq_h = dl(hq, static_cast<size_t>(rows - 1) * H);
    bf16 *hq_bf16 = ws.bf16_buf(static_cast<size_t>(rows - 1) * H);
    ul_bf16(hq_bf16, hq_h);
    float *gd_gate = ws.f32(static_cast<size_t>(rows - 1) * read_rank);
    float *gd_down = ws.f32(static_cast<size_t>(rows - 1) * read_rank);
    ops.dense_gemm(rows - 1, hq_bf16, read_gate[hi], gd_gate);
    ops.dense_gemm(rows - 1, hq_bf16, read_down[hi], gd_down);
    std::vector<float> gg = dl(gd_gate, static_cast<size_t>(rows - 1) * read_rank);
    std::vector<float> gd_h = dl(gd_down, static_cast<size_t>(rows - 1) * read_rank);
    std::vector<float> swg(static_cast<size_t>(rows - 1) * read_rank);
    for (size_t i = 0; i < swg.size(); ++i) swg[i] = crf::bf16r(crf::silu_f(gg[i]) * gd_h[i]);
    bf16 *swg_bf16 = ws.bf16_buf(swg.size());
    ul_bf16(swg_bf16, swg);
    float *h_q_f32 = ws.f32(static_cast<size_t>(rows - 1) * H);
    ops.dense_gemm(rows - 1, swg_bf16, read_up[hi], h_q_f32);
    std::vector<float> hq_lin = dl(h_q_f32, static_cast<size_t>(rows - 1) * H);
    // D5: upstream scales the read_up projection by bridge.read_res_scales[hop] (drafter.py:
    // read_up = W(read_up.weight) * read_res_scales[hop]); the gemm output carries that scalar.
    const float read_res = read_res_scales_h[hi];
    for (size_t i = 0; i < hq_lin.size(); ++i) hq_lin[i] *= read_res;
    std::vector<float> h_q_h(static_cast<size_t>(rows - 1) * H);
    for (size_t i = 0; i < h_q_h.size(); ++i) h_q_h[i] = hq_h[i] + hq_lin[i];
    ul(h_q_f32, h_q_h);
    // shortlist: D1 -- the core logits score the LM head rows for the core ids (drafter.py :979),
    // never the embedding table; emb_core stays the e_pred gather below. Per-row bf16-rounded
    // top_m (ties to the lower id) -> scaled softmax.
    float *logits_hq = ws.f32(static_cast<size_t>(rows - 1) * k_core);
    ops.sdcb_gather_dot_2d(h_q_f32, lm_tbl, core_ids_dev, logits_hq, rows - 1, k_core, H, 1.0f);
    std::vector<float> logits_h = dl(logits_hq, static_cast<size_t>(rows - 1) * k_core);
    const float beta_hop = 0.5f + 11.5f * crf::sigmoid_f(raw_inv_temp_h[hi]);
    std::vector<int32_t> sel_abs(static_cast<size_t>(rows - 1) * top_m);
    std::vector<float> probs(static_cast<size_t>(rows - 1) * top_m);
    for (int r = 0; r < rows - 1; ++r) {
      std::vector<float> row_logits(k_core);
      for (int c = 0; c < k_core; ++c) row_logits[c] = crf::bf16r(logits_h[static_cast<size_t>(r) * k_core + c]);
      const std::vector<int32_t> top = crf::topk_idx(row_logits.data(), k_core, top_m);
      std::vector<float> sel(top_m);
      for (int m = 0; m < top_m; ++m) {
        sel_abs[static_cast<size_t>(r) * top_m + m] = core_ids_h[static_cast<size_t>(top[m])];
        sel[m] = crf::bf16r(row_logits[static_cast<size_t>(top[m])]) * beta_hop;
      }
      crf::softmax_ref(sel.data(), top_m, probs.data() + static_cast<size_t>(r) * top_m);
    }
    float *probs_dev = ws.f32(probs.size());
    ul(probs_dev, probs);
    int32_t *sel_abs_dev = ws.i32(sel_abs.size());
    ops.copy(sel_abs_dev, sel_abs.data(), sel_abs.size() * sizeof(int32_t));
    // e_pred = weighted gather over the selected core embeddings; e_in = [raw_e; e_pred].
    float *e_in = ws.f32(static_cast<size_t>(rows) * H);
    ul(e_in, raw_e_h);
    ops.sdcb_weighted_gather_acc(probs_dev, sel_abs_dev, embed_tbl, e_in + H, rows - 1, top_m, H);
    // spine: q from rms(hh, state_norm), k/v from rms(e_in, emb_norm); causal + ALiBi (D7: real
    // per-head slopes, not zeros).
    float *h_rms = ws.f32(static_cast<size_t>(rows) * H), *e_rms = ws.f32(static_cast<size_t>(rows) * H);
    ops.conv2_finish_norm(hh, state_norm_f32[hi], h_rms, rows, H, eps);
    ops.conv2_finish_norm(e_in, emb_norm_f32[hi], e_rms, rows, H, eps);
    bf16 *h_rms_bf16 = cast_d(h_rms, static_cast<size_t>(rows) * H);
    bf16 *e_rms_bf16 = cast_d(e_rms, static_cast<size_t>(rows) * H);
    float *q_sp = ws.f32(static_cast<size_t>(rows) * d_sp), *k_sp = ws.f32(static_cast<size_t>(rows) * d_sp);
    float *v_sp = ws.f32(static_cast<size_t>(rows) * d_sp);
    ops.dense_gemm(rows, h_rms_bf16, pfx_q, q_sp);
    ops.dense_gemm(rows, e_rms_bf16, pfx_k, k_sp);
    ops.dense_gemm(rows, e_rms_bf16, pfx_v, v_sp);
    float *u = ws.f32(static_cast<size_t>(rows) * d_sp);
    ops.sdcb_qsp_spine7_fused(q_sp, k_sp, v_sp, slopes_f32, nullptr, rec_gate_b_dev, u, rows,
                              sp_nh, sp_hd, 0);
    // writeback (D3): upstream composes h = hf + rms(hf) * write_scale * delta with
    // rms = sqrt(max(mean(hf^2), 1e-30)) -- NO eps, and delta is NOT renormalised by its own rms
    // (drafter.py :816-819). The device ratio-identity kernel renormalises wb_raw by rms(wb_raw),
    // which cannot express this, so host-compose the upstream formula exactly as the oracle does.
    float *delta = ws.f32(static_cast<size_t>(rows) * H);
    bf16 *u_bf16 = cast_d(u, static_cast<size_t>(rows) * d_sp);
    ops.dense_gemm(rows, u_bf16, write_proj[hi], delta);
    std::vector<float> hh_h = dl(hh, static_cast<size_t>(rows) * H);
    std::vector<float> delta_h = dl(delta, static_cast<size_t>(rows) * H);
    const float wsc = write_scales_h[hi];
    for (int r = 0; r < rows; ++r) {
      float *hr = hh_h.data() + static_cast<size_t>(r) * H;
      const float *dr = delta_h.data() + static_cast<size_t>(r) * H;
      double ms_h = 0.0;
      for (int d = 0; d < H; ++d) ms_h += static_cast<double>(hr[d]) * hr[d];
      const float rms_h = static_cast<float>(std::sqrt(std::max(ms_h / static_cast<double>(H), 1e-30)));
      for (int d = 0; d < H; ++d) hr[d] = hr[d] + rms_h * wsc * dr[d];
    }
    ul(hh, hh_h);
  };

  // per-layer l2n on host (the conv4 kernel fuses the silu; the head norm never re-applies it).
  auto l2n_host = [&](const float *src, int src_ld, int off, std::vector<float> &dst) {
    dst.assign(static_cast<size_t>(rows) * kh_g * hd_g, 0.f);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < kh_g; ++j) {
        const float *x = src + static_cast<size_t>(r) * src_ld + off + static_cast<size_t>(j) * hd_g;
        float *o = dst.data() + (static_cast<size_t>(r) * kh_g + j) * hd_g;
        double ss = 0.0;
        for (int d = 0; d < hd_g; ++d) {
          const float v = x[d];
          o[d] = v;
          ss += static_cast<double>(v) * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1e-6));  // the python _l2n's fixed eps
        for (int d = 0; d < hd_g; ++d) o[d] *= inv;
      }
  };

  // shared QSA plan: L_c == committed length, no selected blocks -> local-window/dense plan.
  const ds2::ClsmQsaPlan qsa_plan =
      ds2::build_clsm_qsa_plan(L_c, {}, 0, 1, false, 2048, cfg.qsa_local_window, cfg.qsa_block_size);
  const int num_pos = static_cast<int>(qsa_plan.positions.size());
  int32_t *pos_list_dev = ws.i32(num_pos);
  ops.copy(pos_list_dev, qsa_plan.positions.data(), static_cast<size_t>(num_pos) * sizeof(int32_t));
  float *part_f32 = ws.f32(static_cast<size_t>(rows) * qh * splits * hd);
  float *lse_f32 = ws.f32(static_cast<size_t>(rows) * qh * splits);

  // per-layer scratch (reused across layers).
  float *ak_f32 = ws.f32(static_cast<size_t>(rows) * 512);
  float *hn_conv_f32 = ws.f32(static_cast<size_t>(rows) * H);
  float *q_steer_f32 = ws.f32(static_cast<size_t>(rows) * H);
  float *tmp2_f32 = ws.f32(static_cast<size_t>(rows) * H);
  float *q_lin_f32 = ws.f32(static_cast<size_t>(rows) * 2 * q_cols);
  float *k_lin_f32 = ws.f32(static_cast<size_t>(rows) * kv_rows);
  float *v_lin_f32 = ws.f32(static_cast<size_t>(rows) * kv_rows);
  float *q_in_f32 = ws.f32(static_cast<size_t>(rows) * q_cols);
  float *q_rot_f32 = ws.f32(static_cast<size_t>(rows) * q_cols);
  float *k_rot_f32 = ws.f32(static_cast<size_t>(rows) * kv_rows);
  float *attn_out_f32 = ws.f32(static_cast<size_t>(rows) * q_cols);
  float *o_buf_f32 = ws.f32(static_cast<size_t>(rows) * H);
  float *ad_f32 = ws.f32(static_cast<size_t>(rows) * hd);
  float *mk_f32 = ws.f32(static_cast<size_t>(rows) * 512);
  float *hn_conv2_f32 = ws.f32(static_cast<size_t>(rows) * H);
  float *g_gate_f32 = ws.f32(static_cast<size_t>(rows) * I_sz);
  float *g_up_f32 = ws.f32(static_cast<size_t>(rows) * I_sz);
  float *mo_f32 = ws.f32(static_cast<size_t>(rows) * H);
  for (int li = 0; li < L; ++li) {
    const int tlayer = cfg.gdn_layer_map[static_cast<size_t>(li)];
    const ds2::GdnReaderMode mode = static_cast<size_t>(li) < cfg.gdn_modes.size()
                                        ? cfg.gdn_modes[static_cast<size_t>(li)]
                                        : ds2::GdnReaderMode::none;
    const bool has_gdn = tlayer >= 0 && mode != ds2::GdnReaderMode::none;
    const std::string lp = "layers." + std::to_string(li) + ".";

    // attention: k-steer projection + conv2 phase 0 (prep) over hn.
    bf16 *hn_bf16 = cast_d(hn_f32, static_cast<size_t>(rows) * H);
    ops.dense_gemm(rows, hn_bf16, mat(lp + "attn_conv.kernel_projection.weight"), ak_f32);
    std::vector<float> ak_h = dl(ak_f32, static_cast<size_t>(rows) * 512);
    std::vector<float> hn_h = dl(hn_f32, static_cast<size_t>(rows) * H);
    {
      std::vector<float> steer(static_cast<size_t>(rows) * H);
      const int G = H / 128;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < H; ++c) {
          const int g = c / G;
          const float a0 = ak_h[static_cast<size_t>(r) * 512 + g];
          const float a1 = ak_h[static_cast<size_t>(r) * 512 + 128 + g];
          const float cur = hn_h[static_cast<size_t>(r) * H + c];
          const float prev = (r > 0) ? hn_h[static_cast<size_t>(r - 1) * H + c] : 0.f;  // prev_valid = 0
          steer[static_cast<size_t>(r) * H + c] = a0 * cur + a1 * prev;
        }
      ul(q_steer_f32, steer);
    }
    ops.conv2_prep_steer(hn_f32, q_steer_f32, nullptr,
                         conv2_w(lp + "attn_conv.base_kernel", 0), hn_conv_f32, rows, H, 0);
    bf16 *hn_conv_bf16 = cast_d(hn_conv_f32, static_cast<size_t>(rows) * H);

    // QSA reader: fused q projection (D2: [qh][2*hd] per head = q | gate) + k/v, Gemma (1+w) norm
    // in the kernel + D4 partial RoPE / D8 q_scale on the host, split-K over the target cache,
    // combine with the intra-block causal rows + sink gate, D2 sigmoid output gate, o_proj.
    ops.dense_gemm(rows, hn_conv_bf16, mat(lp + "qsa_reader.q_proj.weight"), q_lin_f32);
    ops.dense_gemm(rows, hn_conv_bf16, mat(lp + "qsa_reader.k_proj.weight"), k_lin_f32);
    ops.dense_gemm(rows, hn_conv_bf16, mat(lp + "qsa_reader.v_proj.weight"), v_lin_f32);
    // D2: q_proj emits [qh][2*hd] per head -- head j: q = [j*2*hd, j*2*hd + hd), gate = [+hd, +2*hd)
    // (drafter.py qg.reshape(B, nq, 2*hd); q_raw, gate = qg[..., :hd], qg[..., hd:]; chain_ref D2).
    // The old code read the leading q_cols of each row, which mixed the first heads' q with their
    // gates. The gate is held for the output gate applied to attn_out before o_proj (below).
    std::vector<float> q_gate_h;
    {
      std::vector<float> ql = dl(q_lin_f32, static_cast<size_t>(rows) * 2 * q_cols);
      std::vector<float> q_in_h(static_cast<size_t>(rows) * q_cols);
      q_gate_h.assign(static_cast<size_t>(rows) * q_cols, 0.f);
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < qh; ++j)
          for (int d = 0; d < hd; ++d) {
            const float *blk =
                ql.data() + static_cast<size_t>(r) * 2 * q_cols + static_cast<size_t>(j) * 2 * hd;
            q_in_h[static_cast<size_t>(r) * q_cols + static_cast<size_t>(j) * hd + d] = blk[d];
            q_gate_h[static_cast<size_t>(r) * q_cols + static_cast<size_t>(j) * hd + d] = blk[hd + d];
          }
      ul(q_in_f32, q_in_h);
    }
    // The kernel applies the Gemma (1 + w) norm only (identity rope table above).
    ops.clsm_qsa_qkv_prep(q_in_f32, k_lin_f32, raw_norm(lp + "qsa_reader.q_norm.weight", hd),
                          raw_norm(lp + "qsa_reader.k_norm.weight", hd), rope_f32, q_rot_f32, k_rot_f32,
                          rows, qh, kvh, hd, static_cast<int32_t>(pos), eps);
    // D4 + D8 on the host, right after the kernel: partial RoPE over qsa_rotary_dim = 64 with the
    // oracle's own routine (bit-exact), then the per-head (1 + q_scale) on q only (drafter.py:
    // k gets no scale; the scale applies AFTER RoPE, over all hd dims). Position = pos + row,
    // matching the kernel's base_pos + row. A missing q_scale tensor throws by name (no silent drop).
    {
      const std::vector<float> q_scale_h = raw_norm_h(lp + "qsa_reader.q_scale", static_cast<size_t>(qh) * hd);
      std::vector<float> qr = dl(q_rot_f32, static_cast<size_t>(rows) * q_cols);
      std::vector<float> kr = dl(k_rot_f32, static_cast<size_t>(rows) * kv_rows);
      for (int r = 0; r < rows; ++r) {
        const int32_t p = static_cast<int32_t>(pos) + r;
        for (int j = 0; j < qh; ++j) {
          float *v = qr.data() + static_cast<size_t>(r) * q_cols + static_cast<size_t>(j) * hd;
          ds2::apply_neox_rope_partial_f32(v, hd, cfg.qsa_rotary_dim, p, theta);
          for (int d = 0; d < hd; ++d) v[d] *= 1.0f + q_scale_h[static_cast<size_t>(j) * hd + d];
        }
        for (int j = 0; j < kvh; ++j)
          ds2::apply_neox_rope_partial_f32(kr.data() + static_cast<size_t>(r) * kv_rows + static_cast<size_t>(j) * hd,
                                           hd, cfg.qsa_rotary_dim, p, theta);
      }
      ul(q_rot_f32, qr);
      ul(k_rot_f32, kr);
    }
    const bf16 *k_tgt = static_cast<const bf16 *>(view.qsa_k_cache[li]);
    const bf16 *v_tgt = static_cast<const bf16 *>(view.qsa_v_cache[li]);
    ops.clsm_qsa_splitk_indirect(q_rot_f32, k_tgt, v_tgt, pos_list_dev, part_f32, lse_f32, rows,
                                 num_pos, qh, kvh, hd, splits);
    ops.clsm_qsa_combine_blk7_sink_gate(q_rot_f32, k_rot_f32, v_lin_f32, part_f32, lse_f32,
                                        raw_f32_dev(lp + "qsa_reader.sink_logits"), nullptr, attn_out_f32,
                                        rows, qh, kvh, hd, splits);
    // D2: the elementwise sigmoid output gate is applied to the attention output BEFORE o_proj
    // (drafter.py ao_heads = (o * sigmoid(gate)).astype(BF16); chain_ref gates attn_out in f32 and
    // the gemm rounds its input to bf16 -- gating here in f32 + cast_d reproduces that rounding
    // exactly). The combine kernel's gate_w param stays nullptr: it gates a PER-HEAD scalar
    // (gate_w[qh]), but upstream's gate is elementwise over [B, nq*hd] -- the kernel param cannot
    // express it. A missing/short gate would have been caught by the D2 split above (named throw).
    {
      std::vector<float> ao = dl(attn_out_f32, static_cast<size_t>(rows) * q_cols);
      for (size_t i = 0; i < ao.size(); ++i) ao[i] *= crf::sigmoid_f(q_gate_h[i]);
      ul(attn_out_f32, ao);
    }
    bf16 *attn_out_bf16 = cast_d(attn_out_f32, static_cast<size_t>(rows) * q_cols);
    ops.dense_gemm(rows, attn_out_bf16, mat(lp + "qsa_reader.o_proj.weight"), o_buf_f32);
    ops.dense_gemm(rows, cast_d(o_buf_f32, static_cast<size_t>(rows) * H),
                   mat(lp + "qsa_reader.o_adapt_down.weight"), ad_f32);
    {
      std::vector<float> ad_h = dl(ad_f32, static_cast<size_t>(rows) * hd);
      for (auto &v : ad_h) v = crf::bf16r(crf::silu_f(v));
      bf16 *ad_bf16 = ws.bf16_buf(ad_h.size());
      ul_bf16(ad_bf16, ad_h);
      ops.dense_gemm(rows, ad_bf16, mat(lp + "qsa_reader.o_adapt_up.weight"), tmp2_f32);
    }
    // ao = o_buf + tmp2, composed as gate_add with a ones gate.
    ops.clsm_gdn_gate_add(o_buf_f32, tmp2_f32, ones_f32, rows, H);
    float *ao_ptr = o_buf_f32;

    // GDN reader: q projection over the boundary taps + the current block, masked conv4, l2n heads,
    // WY state kernel with the gated norm, out_proj lin, post-gemm base_scale (device gate_add).
    if (has_gdn) {
      const int ring = ring_of(tlayer);
      const std::string g = lp + "gdn_reader.";
      const float *S = (ring >= 0) ? static_cast<const float *>(view.gdn_S_readonly[ring]) : nullptr;
      std::vector<float> S_zero;
      if (!S) {
        S_zero.assign(static_cast<size_t>(vh_g) * hd_g * hd_g, 0.f);
        S = S_zero.data();  // host zeros: the kernel never reads an empty ring on this path
      }
      const int bnd_valid = (ring >= 0) ? in.slot.gdn_bnd[static_cast<size_t>(ring)].valid : 0;
      // boundary taps: host ring bits uploaded as bf16 (bit-identical), then the boundary lin(s).
      bf16 *bx_dev = ws.bf16_buf(3 * H);
      if (ring >= 0) {
        const auto &ring_st = in.slot.gdn_bnd[static_cast<size_t>(ring)];
        ops.copy(bx_dev, ring_st.taps_bf16.data(), 3u * H * sizeof(uint16_t));
      } else {
        ops.zero(bx_dev, 3u * H * sizeof(uint16_t));
      }
      float *qd_f32 = ws.f32(static_cast<size_t>(rows) * kdim);
      ops.dense_gemm(rows, hn_conv_bf16, mat(g + "q_proj.weight"), qd_f32);
      float *gdn_out_f32 = ws.f32(static_cast<size_t>(rows) * H);
      float *og_f32 = ws.f32(static_cast<size_t>(rows) * vdim);
      float *z_buf = ws.f32(static_cast<size_t>(rows) * vdim);
      ops.dense_gemm(rows, hn_conv_bf16, mat(g + "in_proj_z.weight"), z_buf);
      float *gdn_norm_f32 = raw_norm(g + "norm.weight", 128);
      if (mode == ds2::GdnReaderMode::readonly) {
        float *q_bnd_f32 = ws.f32(3 * kdim);
        ops.dense_gemm(3, bx_dev, mat(g + "q_proj.weight"), q_bnd_f32);
        std::vector<float> qb = dl(q_bnd_f32, 3 * kdim);
        for (auto &v : qb) v = crf::bf16r(v);  // the device conv4 consumes the boundary as bf16
        bf16 *q_bnd_bf16 = ws.bf16_buf(3 * kdim);
        ul_bf16(q_bnd_bf16, qb);
        float *qc_f32 = ws.f32(static_cast<size_t>(rows) * kdim);
        ops.clsm_gdn_conv4_prep(q_bnd_bf16, bnd_valid, qd_f32,
                                raw_norm(g + "conv_q_tapmajor", 4 * kdim), qc_f32, rows, kdim);
        std::vector<float> qc = dl(qc_f32, static_cast<size_t>(rows) * kdim);
        std::vector<float> q_blk_h;
        l2n_host(qc.data(), kdim, 0, q_blk_h);
        for (auto &v : q_blk_h) v *= scale_g;  // the WY ref carries no scale; the device applies hd^-0.5
        float *q_blk = ws.f32(q_blk_h.size());
        ul(q_blk, q_blk_h);
        float *k_zero = ws.f32(static_cast<size_t>(rows) * kdim);
        float *v_zero = ws.f32(static_cast<size_t>(rows) * vdim);
        float *g_zero = ws.f32(static_cast<size_t>(rows) * vh_g);
        float *b_zero = ws.f32(static_cast<size_t>(rows) * vh_g);
        ops.zero(k_zero, static_cast<size_t>(rows) * kdim * sizeof(float));
        ops.zero(v_zero, static_cast<size_t>(rows) * vdim * sizeof(float));
        ops.zero(g_zero, static_cast<size_t>(rows) * vh_g * sizeof(float));
        ops.zero(b_zero, static_cast<size_t>(rows) * vh_g * sizeof(float));
        ops.clsm_gdn_state_wy7_norm(S, q_blk, k_zero, v_zero, g_zero, b_zero, gdn_norm_f32, z_buf,
                                    og_f32, rows, vh_g, kh_g, hd_g, eps);
      } else {  // inblock_wy
        // conv4 reads whole rows of [q | k | v]; the projections come out as one block of q rows and one of k | v rows.
        auto qkv_rows = [&](int n, const float *q_dev, const float *kv_dev) {
          const std::vector<float> qp = dl(q_dev, static_cast<size_t>(n) * kdim);
          const std::vector<float> kvp = dl(kv_dev, static_cast<size_t>(n) * (kdim + vdim));
          std::vector<float> out(static_cast<size_t>(n) * C);
          for (int r = 0; r < n; ++r) {
            float *row = out.data() + static_cast<size_t>(r) * C;
            std::copy_n(qp.data() + static_cast<size_t>(r) * kdim, kdim, row);
            std::copy_n(kvp.data() + static_cast<size_t>(r) * (kdim + vdim), kdim + vdim, row + kdim);
          }
          return out;
        };
        float *bnd_q_f32 = ws.f32(3 * kdim), *bnd_kv_f32 = ws.f32(3 * (kdim + vdim));
        ops.dense_gemm(3, bx_dev, mat(g + "q_proj.weight"), bnd_q_f32);
        ops.dense_gemm(3, bx_dev, mat(g + "kv_proj.weight"), bnd_kv_f32);
        bf16 *bnd_qkv_bf16 = ws.bf16_buf(3 * C);
        ul_bf16(bnd_qkv_bf16, qkv_rows(3, bnd_q_f32, bnd_kv_f32));  // the device conv4 consumes the boundary as bf16
        float *kvzab_f32 = ws.f32(static_cast<size_t>(rows) * (kdim + vdim));
        float *a_buf = ws.f32(static_cast<size_t>(rows) * vh_g);
        float *b_buf = ws.f32(static_cast<size_t>(rows) * vh_g);
        ops.dense_gemm(rows, hn_conv_bf16, mat(g + "kv_proj.weight"), kvzab_f32);
        ops.dense_gemm(rows, hn_conv_bf16, mat(g + "in_proj_a.weight"), a_buf);
        ops.dense_gemm(rows, hn_conv_bf16, mat(g + "in_proj_b.weight"), b_buf);
        const std::vector<float> cur = qkv_rows(rows, qd_f32, kvzab_f32);
        float *cur_f32 = ws.f32(cur.size());
        ul(cur_f32, cur);
        float *yc_f32 = ws.f32(static_cast<size_t>(rows) * C);
        ops.clsm_gdn_conv4_prep(bnd_qkv_bf16, bnd_valid, cur_f32,
                                raw_norm(g + "conv_qkv_tapmajor", 4 * C), yc_f32, rows, C);
        std::vector<float> yc = dl(yc_f32, static_cast<size_t>(rows) * C);
        std::vector<float> q_blk_h, k_blk_h;
        l2n_host(yc.data(), C, 0, q_blk_h);
        l2n_host(yc.data(), C, kdim, k_blk_h);
        for (auto &v : q_blk_h) v *= scale_g;
        float *q_blk = ws.f32(q_blk_h.size()), *k_blk = ws.f32(k_blk_h.size());
        ul(q_blk, q_blk_h);
        ul(k_blk, k_blk_h);
        // v_blk = the fused-silu conv output slice (no second silu here).
        std::vector<float> v_blk_h(static_cast<size_t>(rows) * vdim);
        for (int r = 0; r < rows; ++r)
          for (int d = 0; d < vdim; ++d)
            v_blk_h[static_cast<size_t>(r) * vdim + d] =
                yc[static_cast<size_t>(r) * C + kdim + kdim + d];
        float *v_blk = ws.f32(v_blk_h.size());
        ul(v_blk, v_blk_h);
        // g/beta on host: g = -exp(A_log)*softplus(a + dt_bias); beta = sigmoid(b).
        std::vector<float> a_h = dl(a_buf, static_cast<size_t>(rows) * vh_g);
        std::vector<float> b_h = dl(b_buf, static_cast<size_t>(rows) * vh_g);
        std::vector<float> alog_h(vh_g), dt_h(vh_g);
        {
          const auto &t = ops.weight(g + "A_log");
          ops.copy(alog_h.data(), t.ptr, t.bytes);
          const auto &t2 = ops.weight(g + "dt_bias");
          ops.copy(dt_h.data(), t2.ptr, t2.bytes);
        }
        std::vector<float> g_h(static_cast<size_t>(rows) * vh_g), beta_h(static_cast<size_t>(rows) * vh_g);
        for (int r = 0; r < rows; ++r)
          for (int j = 0; j < vh_g; ++j) {
            const float x_sp = a_h[static_cast<size_t>(r) * vh_g + j] + dt_h[j];
            g_h[static_cast<size_t>(r) * vh_g + j] = -std::exp(alog_h[j]) * crf::softplus_f(x_sp);
            beta_h[static_cast<size_t>(r) * vh_g + j] = crf::sigmoid_f(b_h[static_cast<size_t>(r) * vh_g + j]);
          }
        float *g_dev = ws.f32(g_h.size()), *beta_dev = ws.f32(beta_h.size());
        ul(g_dev, g_h);
        ul(beta_dev, beta_h);
        ops.clsm_gdn_state_wy7_norm(S, q_blk, k_blk, v_blk, g_dev, beta_dev, gdn_norm_f32, z_buf,
                                    og_f32, rows, vh_g, kh_g, hd_g, eps);
      }
      // common tail: out_proj lin + post-gemm base_scale (python folds the scale into the weight;
      // the device scales post-gemm in fp32 -- the rounding divergence is documented).
      bf16 *og_bf16 = cast_d(og_f32, static_cast<size_t>(rows) * vdim);
      ops.dense_gemm(rows, og_bf16, mat(g + "out_proj.weight"), gdn_out_f32);
      ops.clsm_gdn_gate_add(ao_ptr, gdn_out_f32, raw_f32_dev(lp + "clsm_gate.base_scale"), rows, H);
    }
    // conv2 phase 1 (finish) over ao, then h = res_attn + tmp2 (h untouched since layer start).
    {
      std::vector<float> ao_h = dl(ao_ptr, static_cast<size_t>(rows) * H);
      std::vector<float> steer(static_cast<size_t>(rows) * H);
      const int G = H / 128;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < H; ++c) {
          const int g = c / G;
          const float a0 = ak_h[static_cast<size_t>(r) * 512 + 256 + g];
          const float a1 = ak_h[static_cast<size_t>(r) * 512 + 384 + g];
          const float cur = ao_h[static_cast<size_t>(r) * H + c];
          const float prev = (r > 0) ? ao_h[static_cast<size_t>(r - 1) * H + c] : 0.f;
          steer[static_cast<size_t>(r) * H + c] = a0 * cur + a1 * prev;
        }
      float *steer_dev = ws.f32(steer.size());
      ul(steer_dev, steer);
      ops.conv2_prep_steer(ao_ptr, steer_dev, nullptr, conv2_w(lp + "attn_conv.base_kernel", 1),
                           tmp2_f32, rows, H, 0);
      ops.clsm_gdn_gate_add(h_f32, tmp2_f32, ones_f32, rows, H);
    }
    // bridge hop (qsp layers), then the post-attention norm.
    {
      auto hit = std::find(cfg.qsp_hop_layers.begin(), cfg.qsp_hop_layers.end(), li);
      if (hit != cfg.qsp_hop_layers.end() && static_cast<int>(hit - cfg.qsp_hop_layers.begin()) < n_hops)
        hop_run(h_f32, static_cast<int>(hit - cfg.qsp_hop_layers.begin()));
    }
    ops.conv2_finish_norm(h_f32, post_norm_f32[li], hn_f32, rows, H, eps);
    // MLP sub-layer: k-steer + conv2 phase 0 over hn, swiglu, conv2 phase 1, h = res_mlp + tmp2.
    ops.dense_gemm(rows, cast_d(hn_f32, static_cast<size_t>(rows) * H),
                   mat(lp + "mlp_conv.kernel_projection.weight"), mk_f32);
    std::vector<float> mk_h = dl(mk_f32, static_cast<size_t>(rows) * 512);
    std::vector<float> hn_h2 = dl(hn_f32, static_cast<size_t>(rows) * H);
    {
      std::vector<float> steer(static_cast<size_t>(rows) * H);
      const int G = H / 128;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < H; ++c) {
          const int g = c / G;
          const float a0 = mk_h[static_cast<size_t>(r) * 512 + g];
          const float a1 = mk_h[static_cast<size_t>(r) * 512 + 128 + g];
          const float cur = hn_h2[static_cast<size_t>(r) * H + c];
          const float prev = (r > 0) ? hn_h2[static_cast<size_t>(r - 1) * H + c] : 0.f;
          steer[static_cast<size_t>(r) * H + c] = a0 * cur + a1 * prev;
        }
      ul(q_steer_f32, steer);
    }
    ops.conv2_prep_steer(hn_f32, q_steer_f32, nullptr, conv2_w(lp + "mlp_conv.base_kernel", 0),
                         hn_conv2_f32, rows, H, 0);
    bf16 *hn_conv2_bf16 = cast_d(hn_conv2_f32, static_cast<size_t>(rows) * H);
    ops.dense_gemm(rows, hn_conv2_bf16, mat(lp + "mlp.gate_proj.weight"), g_gate_f32);
    ops.dense_gemm(rows, hn_conv2_bf16, mat(lp + "mlp.up_proj.weight"), g_up_f32);
    {
      std::vector<float> gg = dl(g_gate_f32, static_cast<size_t>(rows) * I_sz);
      std::vector<float> gu = dl(g_up_f32, static_cast<size_t>(rows) * I_sz);
      std::vector<float> sw(gg.size());
      for (size_t i = 0; i < sw.size(); ++i) sw[i] = crf::bf16r(crf::silu_f(gg[i]) * gu[i]);
      bf16 *sw_bf16 = ws.bf16_buf(sw.size());
      ul_bf16(sw_bf16, sw);
      ops.dense_gemm(rows, sw_bf16, mat(lp + "mlp.down_proj.weight"), mo_f32);
    }
    {
      std::vector<float> mo_h = dl(mo_f32, static_cast<size_t>(rows) * H);
      std::vector<float> steer(static_cast<size_t>(rows) * H);
      const int G = H / 128;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < H; ++c) {
          const int g = c / G;
          const float a0 = mk_h[static_cast<size_t>(r) * 512 + 256 + g];
          const float a1 = mk_h[static_cast<size_t>(r) * 512 + 384 + g];
          const float cur = mo_h[static_cast<size_t>(r) * H + c];
          const float prev = (r > 0) ? mo_h[static_cast<size_t>(r - 1) * H + c] : 0.f;
          steer[static_cast<size_t>(r) * H + c] = a0 * cur + a1 * prev;
        }
      float *steer_dev = ws.f32(steer.size());
      ul(steer_dev, steer);
      ops.conv2_prep_steer(mo_f32, steer_dev, nullptr, conv2_w(lp + "mlp_conv.base_kernel", 1),
                           tmp2_f32, rows, H, 0);
      ops.clsm_gdn_gate_add(h_f32, tmp2_f32, ones_f32, rows, H);
    }
    // context injection (every row) + the next layer's input norm (or the final norm).
    if (li + 1 < L) {
      if (valid) {
        float *ctx_bcast = ws.f32(static_cast<size_t>(rows) * H);
        std::vector<float> bcast(static_cast<size_t>(rows) * H);
        for (int r = 0; r < rows; ++r)
          for (int d = 0; d < H; ++d)
            bcast[static_cast<size_t>(r) * H + d] = ctx_delta_h[static_cast<size_t>(li + 1) * H + d];
        ul(ctx_bcast, bcast);
        ops.clsm_gdn_gate_add(h_f32, ctx_bcast, ones_f32, rows, H);
      }
      ops.conv2_finish_norm(h_f32, in_norm_f32[li + 1], hn_f32, rows, H, eps);
    } else {
      ops.conv2_finish_norm(h_f32, final_norm_f32, hn_f32, rows, H, eps);
    }
  }

  // ---- pass-1: D9 -- the FULL-vocabulary top-k_cand per row (drafter.py scores the whole lm_head;
  // chain_ref.hpp's pass-1 is the reference): the candidate ids are absolute, no core restriction. ----
  const int V = cfg.vocab_size;
  std::vector<int32_t> all_vocab(static_cast<size_t>(rows) * V);
  for (int r = 0; r < rows; ++r)
    std::iota(all_vocab.begin() + static_cast<size_t>(r) * V, all_vocab.begin() + static_cast<size_t>(r + 1) * V, 0);
  int32_t *all_vocab_dev = ws.i32(all_vocab.size());
  ops.copy(all_vocab_dev, all_vocab.data(), all_vocab.size() * sizeof(int32_t));
  float *logits1 = ws.f32(static_cast<size_t>(rows) * V);
  ops.sdcb_gather_dot_2d(hn_f32, lm_tbl, all_vocab_dev, logits1, rows, V, H, 1.0f);
  std::vector<float> logits1_h = dl(logits1, static_cast<size_t>(rows) * V);
  std::vector<int32_t> cand_abs(static_cast<size_t>(rows) * k_cand);
  for (int r = 0; r < rows; ++r) {
    const std::vector<int32_t> top = crf::topk_idx(logits1_h.data() + static_cast<size_t>(r) * V, V, k_cand);
    for (int c = 0; c < k_cand; ++c)
      cand_abs[static_cast<size_t>(r) * k_cand + c] = top[static_cast<size_t>(c)];
  }
  int32_t *cand_abs_dev = ws.i32(cand_abs.size());
  ops.copy(cand_abs_dev, cand_abs.data(), cand_abs.size() * sizeof(int32_t));

  // ---- the causal tail walk: `depth` steps over the shortlists --------------------------------
  const float *tail_h_norm_f32 = raw_norm("tail_corrector.h_norm.weight", H);
  const float *tail_e_norm_f32 = raw_norm("tail_corrector.embed_norm.weight", H);
  const kernels::DenseWeights tail_gate = mat("tail_corrector.gate_proj.weight");
  const kernels::DenseWeights tail_up = mat("tail_corrector.up_proj.weight");
  const kernels::DenseWeights tail_down = mat("tail_corrector.down_proj.weight");
  const Qwen38DSpine2::NoiseRec &nr = in.noise;
  const bool greedy = !nr.set || nr.inv_temp <= 0.f || nr.inv_temp >= 1e5f;
  float *e_cur_f32 = ws.f32(H);
  float *cat_f32 = ws.f32(3 * H);
  bf16 *cat_bf16 = ws.bf16_buf(2 * H);  // the tail gemms read K = 2H (zero innovation never consumed)
  float *gu_g_f32 = ws.f32(tail_i), *gu_u_f32 = ws.f32(tail_i);
  float *sw_f32 = ws.f32(H);
  float *x_f32 = ws.f32(H);
  float *scores_f32 = ws.f32(k_cand);
  int32_t *top4_ids = ws.i32(4);
  float *top4_sc = ws.f32(4);
  std::vector<float> hn_h = dl(hn_f32, static_cast<size_t>(rows) * H);
  std::vector<int32_t> tokens;
  tokens.reserve(static_cast<size_t>(depth));
  int32_t cur = route.anchor_tok;
  for (int s = 0; s < depth; ++s) {
    // e_cur = the current token's embedding row (pinned host table read directly).
    const auto *erow = reinterpret_cast<const uint16_t *>(embed_tbl) + static_cast<size_t>(cur) * H;
    std::vector<uint16_t> ebits(H);
    std::memcpy(ebits.data(), erow, H * sizeof(uint16_t));
    std::vector<float> e_cur_h(H);
    for (int d = 0; d < H; ++d) e_cur_h[d] = ds2::bf16_bits_to_f32(ebits[d]);
    ul(e_cur_f32, e_cur_h);
    // cat = [rms(h_raw[s], tail_hn) | rms(e_cur, tail_en) | 0] -- the triple-norm layout.
    ops.tail_triple_norm(hn_f32 + static_cast<size_t>(s) * H, e_cur_f32, nullptr, tail_h_norm_f32,
                         tail_e_norm_f32, nullptr, cat_f32, 1, H, 0, eps);
    std::vector<float> cat_h = dl(cat_f32, 2 * H);
    ul_bf16(cat_bf16, cat_h);
    ops.dense_gemm(1, cat_bf16, tail_gate, gu_g_f32);
    ops.dense_gemm(1, cat_bf16, tail_up, gu_u_f32);
    std::vector<float> gg = dl(gu_g_f32, tail_i), guu = dl(gu_u_f32, tail_i);
    std::vector<float> swp(tail_i);
    for (int j = 0; j < tail_i; ++j) swp[j] = crf::bf16r(crf::silu_f(gg[j]) * guu[j]);
    bf16 *swp_bf16 = ws.bf16_buf(tail_i);
    ul_bf16(swp_bf16, swp);
    ops.dense_gemm(1, swp_bf16, tail_down, sw_f32);
    std::vector<float> sw_h = dl(sw_f32, H);
    std::vector<float> x_h(H);
    for (int d = 0; d < H; ++d) x_h[d] = hn_h[static_cast<size_t>(s) * H + d] + sw_h[d];
    ul(x_f32, x_h);
    // D1/D9: the walk scores the target lm_head rows for the candidate ids (drafter.py :1100); the
    // candidate set is the full-vocab pass-1 top-k_cand (absolute ids).
    ops.sdcb_gather_dot_2d(x_f32, lm_tbl, cand_abs_dev + static_cast<size_t>(s) * k_cand,
                           scores_f32, 1, k_cand, H, 1.0f);
    ops.tail_cand_coupled_sample(scores_f32, cand_abs_dev + static_cast<size_t>(s) * k_cand, top4_ids,
                                 top4_sc, 1, k_cand, nr.key,
                                 static_cast<uint64_t>(pos) + static_cast<uint64_t>(s), nr.inv_temp,
                                 greedy ? 1 : 0);
    std::vector<int32_t> t4(4);
    ops.copy(t4.data(), top4_ids, 4 * sizeof(int32_t));
    cur = t4[0];
    tokens.push_back(cur);
  }
  return tokens;
}

arch::dspine2::DSpine2TargetView slot_view(const arch::dspine2::DSpine2TargetView &base,
                                           const Qwen38DSpine2::TargetStrides &strides, int slot) {
  arch::dspine2::DSpine2TargetView v = base;
  if (slot < 0) return v;  // the caller gates the slot; a bad slot never offsets
  const size_t sS = static_cast<size_t>(slot) * strides.gdn_slot_S * sizeof(float);
  const size_t sW = static_cast<size_t>(slot) * strides.gdn_slot_win * sizeof(bf16);
  for (int i = 0; i < v.num_gdn; ++i) {
    if (v.gdn_S_readonly[i])
      v.gdn_S_readonly[i] = reinterpret_cast<const float *>(reinterpret_cast<const char *>(v.gdn_S_readonly[i]) + sS);
    if (v.gdn_win_readonly[i])
      v.gdn_win_readonly[i] = reinterpret_cast<const void *>(reinterpret_cast<const char *>(v.gdn_win_readonly[i]) + sW);
  }
  return v;
}

void translate_paged_qsa_kv(const ChainOps &ops, const Qwen38DSpine2::ServerQsaLayout &q, int slot,
                            const std::vector<int32_t> &positions, const void *k_pool, const void *v_pool,
                            void *&k_flat, void *&v_flat) {
  k_flat = v_flat = nullptr;
  if (positions.empty()) return;  // no context: the chain reads no row (num_pos = 0)
  if (slot < 0 || (q.kv != static_cast<int>(kernels::QsaKv::bf16) && q.kv != static_cast<int>(kernels::QsaKv::i8)))
    throw std::invalid_argument("qwen38 dspine2: paged QSA translation got slot " + std::to_string(slot) + " or KV dtype " +
                                std::to_string(q.kv) + " outside bf16 / int8 (bind_target rejects it)");
  int32_t max_pos = 0;
  for (int32_t p : positions) max_pos = std::max(max_pos, p);
  const size_t rows = static_cast<size_t>(max_pos) + 1;
  const size_t row_bytes = static_cast<size_t>(q.hkv) * static_cast<size_t>(q.head_dim) * sizeof(bf16);
  const size_t flat_bytes = rows * row_bytes;
  k_flat = ops.alloc(flat_bytes);
  v_flat = ops.alloc(flat_bytes);
  try {
    // The slot's page-table row (device -> host), then the pages the positions name.
    std::vector<int32_t> table(static_cast<size_t>(q.slot_pages));
    ops.copy(table.data(), reinterpret_cast<const char *>(q.pages) + static_cast<size_t>(slot) * static_cast<size_t>(q.slot_pages) * sizeof(int32_t),
             table.size() * sizeof(int32_t));
    std::vector<bf16> fk(flat_bytes / sizeof(bf16)), fv(flat_bytes / sizeof(bf16));
    std::vector<uint8_t> pk(q.k_page_bytes), pv(q.v_page_bytes);
    std::vector<uint8_t> pks(static_cast<size_t>(q.k_page_floats) * sizeof(float)), pvs(static_cast<size_t>(q.v_page_floats) * sizeof(float));
    int32_t cur_phys = -1;
    const auto fetch = [&](int32_t phys) {
      if (phys == cur_phys) return;
      ops.copy(pk.data(), reinterpret_cast<const char *>(k_pool) + static_cast<size_t>(phys) * q.k_page_bytes, q.k_page_bytes);
      ops.copy(pv.data(), reinterpret_cast<const char *>(v_pool) + static_cast<size_t>(phys) * q.v_page_bytes, q.v_page_bytes);
      if (q.kv == static_cast<int>(kernels::QsaKv::i8)) {
        ops.copy(pks.data(), reinterpret_cast<const char *>(q.ks) + static_cast<size_t>(phys) * q.k_page_floats * sizeof(float), pks.size());
        ops.copy(pvs.data(), reinterpret_cast<const char *>(q.vs) + static_cast<size_t>(phys) * q.v_page_floats * sizeof(float), pvs.size());
      }
      cur_phys = phys;
    };
    const int pt = q.page_tokens;
    for (int32_t p : positions) {
      const int32_t lp = p / pt;
      if (lp < 0 || lp >= q.slot_pages)
        throw std::invalid_argument("qwen38 dspine2: position " + std::to_string(p) + " maps to logical page " + std::to_string(lp) +
                                    " past the slot's page table (" + std::to_string(q.slot_pages) + " ints per slot)");
      const int32_t phys = table[static_cast<size_t>(lp)];
      if (phys < 0 || phys >= q.pool_pages)
        throw std::invalid_argument("qwen38 dspine2: page table (slot " + std::to_string(slot) + ", logical page " + std::to_string(lp) +
                                    ") addresses physical page " + std::to_string(phys) + " outside the pool's " + std::to_string(q.pool_pages) +
                                    " pages");
      fetch(phys);
      const int32_t tok = p % pt;
      for (int kh = 0; kh < q.hkv; ++kh) {
        bf16 *dk = fk.data() + (static_cast<size_t>(p) * q.hkv + static_cast<size_t>(kh)) * q.head_dim;
        bf16 *dv = fv.data() + (static_cast<size_t>(p) * q.hkv + static_cast<size_t>(kh)) * q.head_dim;
        if (q.kv == static_cast<int>(kernels::QsaKv::i8)) {
          // The code widens to bf16 exactly; the token's scale folds in fp32, RNE to bf16 (the
          // server's int8 contract: s = amax / 127, code = rne(x / s); an all-zero row stores s = 0).
          // The server's pools are head-major ([page][hkv][64][hd] codes, [page][hkv][64] scales --
          // qsa.hpp's cache contract, the kernel's own scale index (phys * hkv + kh) * 64 + tok);
          // the chain's flat rows are token-major per position ([pos][hkv][hd]).
          const float ks = reinterpret_cast<const float *>(pks.data())[static_cast<size_t>(kh) * pt + tok];
          const float vs = reinterpret_cast<const float *>(pvs.data())[static_cast<size_t>(kh) * pt + tok];
          const int8_t *ck = reinterpret_cast<const int8_t *>(pk.data()) + (static_cast<size_t>(kh) * pt + tok) * q.head_dim;
          const int8_t *cv = reinterpret_cast<const int8_t *>(pv.data()) + (static_cast<size_t>(kh) * pt + tok) * q.head_dim;
          for (int d = 0; d < q.head_dim; ++d) {
            dk[d] = bf16(static_cast<float>(ck[d]) * ks);
            dv[d] = bf16(static_cast<float>(cv[d]) * vs);
          }
        } else {
          const bf16 *sk = reinterpret_cast<const bf16 *>(pk.data()) + (static_cast<size_t>(kh) * pt + tok) * q.head_dim;
          const bf16 *sv = reinterpret_cast<const bf16 *>(pv.data()) + (static_cast<size_t>(kh) * pt + tok) * q.head_dim;
          std::copy_n(sk, q.head_dim, dk);
          std::copy_n(sv, q.head_dim, dv);
        }
      }
    }
    ops.copy(k_flat, fk.data(), flat_bytes);
    ops.copy(v_flat, fv.data(), flat_bytes);
  } catch (...) {
    ops.release(k_flat);
    ops.release(v_flat);
    k_flat = v_flat = nullptr;
    throw;
  }
}

}  // namespace xenithium::arch::qwen38
