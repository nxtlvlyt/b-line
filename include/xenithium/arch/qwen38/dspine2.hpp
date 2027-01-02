// B-Line v1.5.7 · Qwen4 (qwen38) opt-in DSpine2 zero-KV drafter adapter.
//
// Activated ONLY when `ModelOptions::dflash_dir` points to a checkpoint whose
// config.json declares `"Qwen4DSpine2DraftModel"` (or `"BLineDBlazeV4DraftModel"`).
// Existing DFlash2 / DBlaze / MTP checkpoints remain 100% untouched on `dflash_`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xenithium/arch/common/dspine2/config.hpp"
#include "xenithium/arch/common/dspine2/engine.hpp"
#include "xenithium/arch/common/dspine2/target_adapter.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/dtype.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::load {
struct DeviceTensor;  // defined in xenithium/load/dense_store.hpp
class DenseStore;
}  // namespace xenithium::load

namespace xenithium::kernels {
struct DenseWeights;  // defined in xenithium/kernels/gemm/dense.hpp
}  // namespace xenithium::kernels

namespace xenithium::arch::qwen38 {

// The checkpoint bf16 (the target head tables and the adapter's capture buffers hold these).
using bf16 = sycl::ext::oneapi::bfloat16;

// --------------------------------------------------------------------------------------------------------------------
// DSpine2 checkpoint weight loading (host side).
//
// The tensor contract and placement plan of the public DSpine2 checkpoint (tencent/Qwen4-35B-A3B-DSpine2-b8; its draft
// tensors are BF16 / F32 / I64). The contract mirrors scripts/qwen4/convert_dspine2_pack.py -- the source of truth for
// the names -- in both layouts it can hold: the upstream HF safetensors (per-tensor conv kernels, I64 core ids) and the
// converted B-Line pack (tap-major fused conv kernels, I32 core ids; config.json declares bline_dspine2_pack_version /
// gdn_conv_layout, or the manifest is beside the shards).
//
// DSpine2 carries no draft embedding and no lm_head of its own (has_embed_tokens = false, tail_use_lm_head_emb = false):
// the block rows gather from the target's Qwen4 embedding table and the drafts score with the target's lm_head rows --
// the Head::embed_table / Head::lm_weights tables, handed over as DFlashTarget does for DFlash. The loader therefore
// never allocates a separate draft embedding, and embed / lm_head names in the draft directory are rejected (they
// belong to the target's head tables, not to this checkpoint).
//
// The plan follows the dflash_dense_plan conventions (load::DenseSpec placement, DenseStore read-ahead grouping) with
// DSpine2-specific tensors: q / k / v / gate / up-like matrices split their rows, o / down-like matrices their columns,
// conv kernels, norms, scales, id tables and the 3-D stacks stay byte-exact (Store::raw, replicated). Unlike DFlash,
// no tensor is appended to another: the in-tree DSpine2 kernels take separate weight pointers. The plan is consumed by
// load::DenseStore where the adapter is built; this loader stays independent of the target forward pass (it never reads
// target state and never reloads safetensors during decode).
// --------------------------------------------------------------------------------------------------------------------
namespace dspine2_loader {

// The loader's tensor groups: what each tensor feeds.
enum class Role : uint8_t {
  clsm_qsa,      // CLSM / QSA: the per-layer sublayer norms, MLP, sublayer convolutions, context injection, qsa_reader
  gdn,           // GDN reader convolutions and state projections (present per gdn_mode)
  sdcb_bridge,   // QSP / SDB translator: bridge.* spine-attention state
  causal_tail,   // the causal tail corrector (tail_corrector.*)
  fused_readout, // slot initialisation + the MTP slot-0 fused readout (slot_init.*, mtp_slot0.*)
  aux_fusion,    // target-feature fusion (aux_fusion.*, context_*)
  final_mix,     // the final norm and the per-layer fusion weights
};

std::string_view role_name(Role r);

// One contract tensor: its name, the dtype and shape the checkpoint must hold, and its placement.
struct TensorSpec {
  std::string name;
  model::DType dtype = model::DType::unknown;
  std::vector<int64_t> shape;
  Role role = Role::final_mix;
  int layer = -1;  // the decoder layer it belongs to (-1 = not per layer)
  model::Component comp = model::Component::other;
  model::DenseSpec::Split split = model::DenseSpec::Split::replicate;
  model::DenseSpec::Store store = model::DenseSpec::Store::raw;
};

// The pack layout a directory holds.
enum class PackLayout : uint8_t {
  upstream,        // the HF safetensors as published
  bline_converted,  // scripts/qwen4/convert_dspine2_pack.py output
};

std::string_view pack_layout_name(PackLayout l);

// The layout a directory self-describes: config.json's bline_dspine2_pack_version / gdn_conv_layout, or the manifest
// beside the shards, marks the converted pack; row-major conv kernels (or no marker) are the upstream layout.
PackLayout detect_pack_layout(const std::string &dir);

struct LoadOptions {
  // The loader binds the public checkpoint's BF16 / F32 / I64 draft tensors. An FP8 weight selection (fp8) has no
  // binding path and fails by name; fp8_demanded lists FP8 tensor names a caller's plan demands -- each absent one
  // fails by name with the supported checkpoint. use_fp8_weights in config.json describes the FP8 target model, never
  // the draft: it is informational and does not reject on its own.
  bool fp8 = false;
  std::vector<std::string> fp8_demanded;
};

struct LoadPlan {
  PackLayout layout = PackLayout::upstream;
  std::vector<TensorSpec> tensors;                     // the validated contract, in contract order
  std::map<Role, std::vector<std::string>> by_role;    // role -> the tensor names it holds
  std::vector<model::DenseSpec> dense;                 // the placement, one spec per contract tensor
  size_t covered = 0;                                  // contract tensors the placement covers (== tensors.size())
};

// The contract alone: every tensor name / dtype / shape / role / placement the layout holds, without a checkpoint.
// This is the cross-check against the names scripts/qwen4/convert_dspine2_pack.py generates.
std::vector<TensorSpec> tensor_contract(const arch::dspine2::DSpine2Config &cfg, PackLayout layout);

// Validate `ck` against the contract for `cfg`'s geometry and the directory's pack layout, then build the placement.
// Every contract tensor must be present with its dtype and shape; missing, wrong-dtype, wrong-shape and unexpected
// (stale or foreign) names throw with the "dspine2 loader" prefix and the offending tensor's name -- a required tensor
// is never silently skipped, and the plan covers every contract tensor exactly once.
LoadPlan load_plan(const model::Checkpoint &ck, const arch::dspine2::DSpine2Config &cfg, const LoadOptions &opt = {});

}  // namespace dspine2_loader

class Qwen38DSpine2 {
 public:
  static constexpr int kMaxTrackedTargetLayers = 64;
  using EagerGdnCommitFn = std::function<bool(int slot, int target_layer, int accept_rows, int gdn_par)>;

  Qwen38DSpine2(xenithium::Fabric &fab, const std::string &dir, int slots, int num_target_layers);
  ~Qwen38DSpine2();

  Qwen38DSpine2(const Qwen38DSpine2 &) = delete;
  Qwen38DSpine2 &operator=(const Qwen38DSpine2 &) = delete;

  const arch::dspine2::DSpine2Config &config() const { return cfg_; }
  const arch::dspine2::DSpine2VramAccounting &vram() const { return vram_; }
  const std::string &dir() const { return dir_; }

  // Returns true iff target layer `l` is one of DSpine2's eager-committed GDN layers (e.g. L34, L38).
  bool is_eager_gdn_layer(int target_layer) const;
  const std::vector<int> &eager_gdn_layers() const { return eager_gdn_layers_; }

  // ---- target-state binding ----------------------------------------------------
  // The per-slot strides of the target buffers the bound views point into: the target's own layout
  // (GdnState::slot_S / slot_win elements per slot, the QSA raw-indexer-key ring bytes per slot,
  // the page-table ints per slot). They turn the card-level views into slot-indexed ones.
  struct TargetStrides {
    size_t gdn_slot_S = 0;      // floats per slot, per GDN layer (the committed S state)
    size_t gdn_slot_win = 0;    // bf16 elements per slot, per parity (the committed conv window)
    size_t qsa_ring_bytes = 0;  // bytes per slot of the raw indexer-key ring
    int qsa_slot_pages = 0;     // page-table ints per slot (logical page -> physical page)
  };

  // The server's paged QSA KV layout: what the chain's flat bf16 input contract is translated
  // FROM. The target keeps its QSA KV as pages
  // of `page_tokens` tokens (int8 codes + one fp32 scale per (token, kv head) by default), named
  // by a device page table [slots][slot_pages] (logical page -> physical page of the pool); the
  // draft chain reads flat bf16 [pos][hkv][head_dim] rows addressed by absolute position.
  // draft_chain translates the requested slot's pages into that contract as per-pass scratch --
  // the zero-KV contract holds: nothing persists between passes, no separate KV cache exists.
  // present = false: the view holds a flat bf16 cache the chain reads as-is (the reference /
  // test path -- not the server's state, and it does not land the orchestration).
  struct ServerQsaLayout {
    bool present = false;
    int kv = 0;               // the server's QsaKv as int (0 bf16, 1 i8, 2 i8v4, 3 i4)
    int hkv = 0;              // the target's kv heads this card holds
    int head_dim = 0;         // the target's QSA head dim (256)
    int page_tokens = 0;      // tokens per physical page (64; 32 with the split by tokens)
    int slot_pages = 0;       // page-table ints per slot (the row stride of `pages`)
    int pool_pages = 0;       // physical pages in the pool (an entry must address [0, pool_pages))
    const int32_t *pages = nullptr;  // device [slots][slot_pages]: logical page -> physical page
    const float *ks = nullptr;       // device K scales [pages][hkv][page_tokens] (int8)
    const float *vs = nullptr;       // device V scales (int8; i8v4 holds bf16 pairs -- unsupported)
    size_t k_page_bytes = 0;   // one physical page's K bytes (all hkv heads)
    size_t v_page_bytes = 0;   // one physical page's V bytes
    size_t k_page_floats = 0; // one page's K scale floats
    size_t v_page_floats = 0; // one page's V scale floats
  };

  // The read-only binding Model::Model hands the adapter once the target's resident state exists:
  // one arch::dspine2::DSpine2TargetView per card (the zero-copy descriptor of the target's QSA
  // caches and GDN state), both parities' committed conv windows per eager GDN layer per card, and
  // the strides above. Read-only by contract: the adapter never writes through these pointers, and
  // it allocates no separate DSpine2 KV cache (zero_draft_kv is part of the checkpoint contract).
  // The target buffers must outlive the adapter: ~Model releases dspine2_ before the cards' memory.
  struct TargetBinding {
    int target_layers = 0;  // the target's layer count the taps were validated against
    std::vector<arch::dspine2::DSpine2TargetView> views;                                    // [card]
    std::vector<std::vector<std::pair<const void *, const void *>>> gdn_win_pair;           // [card][eager GDN layer]: win[0], win[1]
    TargetStrides strides;
    ServerQsaLayout qsa;  // the server's paged QSA KV layout (present = false: flat bf16 views)
  };

  // Binds the view and validates that the target actually holds every tapped layer: the feature
  // taps (aux_target_layers, e.g. [19,23,27,31,35]) and the QSA taps (qsa_target_layers, e.g.
  // [23,27,31,35,39]) below the target's layer count, every QSA tap a target QSA layer with a
  // resident cache on every card, every gdn_layer_map entry (e.g. [null,null,34,34,38]) a target
  // GDN layer with a resident read-only state, and the strides positive. Throws a named error on
  // any violation; binds exactly once (a second bind is a logic error).
  void bind_target(const TargetBinding &tb);
  // bind_target's check of the strides: every count positive, and gdn_slot_S the whole [v_heads / cards][head_dim][head_dim]
  // state clsm_gdn_state_wy7_norm reads (a smaller one page-faults the card).
  static void check_strides(const arch::dspine2::DSpine2Config &cfg, const TargetStrides &st, int cards);
  // bind_target's check of the server QSA layout: the dtype the chain can translate (bf16 / int8;
  // i8v4 / int4 are named as unsupported), the geometry against the checkpoint contract (hkv /
  // head_dim / page_tokens), the resident pointers and the per-page strides. present = false
  // passes (the flat bf16 view path). Throws named "qwen38 dspine2: ..." errors.
  static void check_server_qsa(const arch::dspine2::DSpine2Config &cfg, const ServerQsaLayout &q);
  bool target_bound() const { return binding_.target_layers > 0; }
  const TargetBinding &target_binding() const { return binding_; }

  // Reset per-slot persistent state (~58 KiB/slot) on begin_sequence / prefix miss.
  void reset_slot(int slot);

  // Prefix-cache integration: exposes the slot's ~58 KiB persistent state buffer on card `c`.
  std::vector<std::pair<void *, size_t>> snap_pieces(int c, int slot) const;

  // Prepare the per-step zero-accept segment record buffer for eager-committed GDN layers
  // so `gdn_decode` skips double-replaying layers whose committed state S was already
  // advanced during `commit_batch`.
  void prepare_precommitted_seg_records(const int32_t *base_seg_words,
                                        int num_segs,
                                        const bool *seg_precommitted_flags);
  void upload_precommitted_seg_records(int c);
  const int32_t *seg_pre_dev(int c) const { return seg_pre_dev_[static_cast<size_t>(c)]; }

  // Bind/invoke the eager 2-layer GDN commit executor (called from Model::commit_batch).
  // `mark_precommitted(layer)` is invoked ONLY for layers whose committed S state was eagerly advanced.
  void set_eager_gdn_commit_fn(EagerGdnCommitFn fn) { eager_commit_fn_ = std::move(fn); }
  bool has_eager_gdn_commit_fn() const { return static_cast<bool>(eager_commit_fn_); }

  // The target committed `accept_rows` accepted rows for `slot` (Model::commit_batch). Explicit
  // accepted-row replay into DSpine2's persistent state: with `committed_rows` set -- one pointer
  // per eager GDN layer (eager_gdn_layers() order), each holding that layer's `accept_rows`
  // committed hidden rows [accept_rows][hidden_size], chronological -- the replay advances the
  // slot's 3-tap boundary rings and committed_pos with them and syncs the slot's persistent state
  // into the per-card slabs (the prefix-cache snapshot pieces). With `committed_rows` null the
  // device-side path stands alone: committed_pos advances and the eager commit executor (when set)
  // carries the boundary replay on the cards. The target's GDN state is NEVER mutated here: the
  // bound view holds read-only pointers and the replay only reads the caller's committed rows.
  void on_target_commit(int slot, int accept_rows, int gdn_par, const std::function<void(int)> &mark_precommitted,
                        const float *const *committed_rows = nullptr);

  // After a prefix snapshot restore / fork copied this slot's pieces back into the slabs
  // (Model::snap_apply): reads the slot's ~58 KiB persistent state back from the cards, checks it
  // (magic / version / geometry against this adapter's contract) and adopts it into the host
  // mirror. A partial, truncated, corrupt or foreign snapshot throws the named
  // "dspine2 snapshot: ..." deserialization error; the slot's state is left untouched on failure.
  void slot_restored(int slot);

  // Host-side state mirror for boundary shift-ring & snapshot verification.
  arch::dspine2::DSpine2SlotSnapshot &slot_state(int slot) { return slot_states_[static_cast<size_t>(slot)]; }
  const arch::dspine2::DSpine2SlotSnapshot &slot_state(int slot) const { return slot_states_[static_cast<size_t>(slot)]; }

  // ---- head-table handoff (the DFlash-proven seam) ----------------------------------------------------------
  // DSpine2 carries no draft embedding and no lm_head of its own: block rows gather from the target's
  // Qwen4 embedding table and the drafts score with the target's lm_head rows (Head::embed_table /
  // Head::lm_weights, handed over as DFlashTarget does for DFlash). bind_head validates the tables
  // against the checkpoint geometry and binds exactly once; a second bind, a null per-card table or a
  // geometry mismatch throws a named error.
  struct HeadTables {
    int hidden = 0;                                   // the target hidden size the tables were built with
    int vocab = 0;                                    // the target vocab size
    std::vector<const bf16 *> embed;                  // [card] the target embedding table (pinned host)
    std::vector<const kernels::DenseWeights *> lm;    // [card] the target lm_head weights
  };
  void bind_head(const HeadTables &ht);
  bool head_bound() const { return head_.vocab > 0; }
  const HeadTables &head() const { return head_; }

  // ---- draft-weight consumption -------------------------------------------------------------------------------
  // load_weights() opens dir_, validates the pack against the loader contract (dspine2_loader::load_plan)
  // and places every contract tensor through a load::DenseStore (the dflash_dense_plan conventions).
  // A malformed pack throws the named "dspine2 loader" error; loading happens exactly once. weight()
  // resolves a placed tensor by name (throws on an unknown name or before loading); weight_mib() /
  // vram_total_mib() fold the store's allocation into the adapter's VRAM accounting.
  void load_weights();
  bool weights_loaded() const { return store_ != nullptr; }
  const load::DeviceTensor &weight(int card, const std::string &name) const;
  double weight_mib() const { return static_cast<double>(weight_bytes_) / (1024.0 * 1024.0); }
  double vram_total_mib() const {
    return (static_cast<double>(weight_bytes_) + static_cast<double>(vram_.total_state_bytes)) / (1024.0 * 1024.0);
  }

  // ---- per-card step capture buffers ------------------------------------------------------------------------------
  // The target's aux-feature capture (the step's rows at the aux-tap layers, [rows][n_aux*hidden], stream
  // mean) and the eager GDN layers' boundary capture ([rows][n_eager*hidden]) live here, one buffer per
  // card, sized for the largest step (kernels::kMaxRows rows). The Model's decode loop captures into
  // them; the draft orchestration and the commit replay read them.
  bf16 *step_features(int c) { return feat_dev_[static_cast<size_t>(c)]; }
  bf16 *step_boundary(int c) { return bnd_dev_[static_cast<size_t>(c)]; }
  int feature_cols() const { return static_cast<int>(cfg_.aux_target_layers.size()) * cfg_.hidden_size; }
  int boundary_cols() const { return static_cast<int>(eager_gdn_layers_.size()) * cfg_.hidden_size; }

  // ---- chain-only draft orchestration (the port this tree's readiness gate waits on) -------------------------
  // One chain pass for one slot: the entry dual-norm, the five layers' conv/QSA/GDN reads over the target
  // QSA cache + the slot's GDN states, the SDCB bridge hops, the pass-1 shortlist and the causal tail
  // walk, sequenced over the existing kernel family (no new kernels). The route carries the anchor and
  // the capture pointers; depth is the number of tail-walk steps to emit (1..block_proposals).
  struct DraftRoute {
    int32_t anchor_tok = -1;          // the anchor token id (embed row 0 of the block)
    int anchor_row = -1;              // the capture-buffer row of the anchor (-1: no capture; aux invalid)
    bool aux_valid = false;           // aux/h_prev captures available (false: the entry's invalid path)
    const bf16 *h_prev = nullptr;     // [hidden] the target's final hidden at the anchor (null: zeros)
    int64_t pos = 0;                  // the committed length a (row r sits at position pos + r)
  };
  std::vector<int32_t> draft_chain(int slot, const DraftRoute &route, int depth);

  // ---- draft-noise forwarding ----------------------------------------------------------------------------------------
  // The chain walk's RNG state (the key / position / inverse temperature the engine samples with) per
  // slot; the engine forwards it before each draft call (StepModelAdapter::draft_sampling) and the
  // orchestration consumes it.
  struct NoiseRec {
    uint64_t key = 0;
    uint64_t pos = 0;
    float inv_temp = 0.f;
    bool set = false;
  };
  void set_noise(int slot, uint64_t key, uint64_t pos, float inv_temp);
  const NoiseRec &noise(int slot) const { return noise_[static_cast<size_t>(slot)]; }

  // ---- draft readiness ---------------------------------------------------------------------------------------------
  // True only when the adapter can actually draft: the head tables are bound, the checkpoint weights are
  // placed, this device can run the GDN reader kernels (a one-shot probe of clsm_gdn_state_wy7_norm;
  // a device that rejects its work group is permanently blocked and the reason is named), the run is
  // single-card (the chain is a single-card pass; TP>1 degrades to plain decode, named), AND the
  // device-chain orchestration is landed -- bind_target landed it when the binding carries the
  // server's own paged QSA KV layout (draft_chain then translates the requested slot's pages and
  // reads that slot's GDN state). A flat bf16 binding (the reference / test path) is not the
  // server's state and leaves the flag off: this honestly returns false and the engine's
  // draft-depth routing stays on plain decode -- never a misleading success.
  bool draft_ready() const;
  // Named reason draft_ready() is false, or nullptr when ready: head/weights not bound; the GDN probe
  // blocked (device reason); TP>1 (the chain is a single-card pass); or device orchestration not
  // landed (the binding carries no server paged KV -- flat reference path).
  const char *draft_blocked_reason() const {
    if (draft_ready()) return nullptr;
    if (head_.vocab <= 0 || !store_) return "head/weights not bound";
    if (gdn_blocked_) return gdn_blocked_reason_.c_str();
    if (nc_ != 1) return "TP>1 (nc_ != 1): the DSpine2 draft chain is a single-card pass -- plain decode";
    return "device orchestration not landed (the binding carries no server paged QSA KV -- flat reference path) -- plain decode";
  }

 private:
  xenithium::Fabric &fab_;
  std::string dir_;
  int nc_ = 1;
  int slots_ = 1;
  arch::dspine2::DSpine2Config cfg_;
  arch::dspine2::DSpine2VramAccounting vram_;
  std::vector<int> eager_gdn_layers_;
  std::vector<bool> eager_gdn_mask_;

  // Per-card persistent slot state slab [slots * slot_state_bytes] (~58 KiB/slot, zero draft KV!).
  size_t slot_state_bytes_ = 0;
  std::vector<void *> card_slot_slab_;

  // Tiny precommitted segment record copy (kMaxSegs * kSegRec * 4 B) so gdn_core.hpp stays untouched.
  static constexpr size_t kSegWordsCount = static_cast<size_t>(kernels::kMaxSegs) * static_cast<size_t>(kernels::kSegRec);
  int32_t *seg_pre_pin_ = nullptr;
  std::vector<int32_t *> seg_pre_dev_;

  EagerGdnCommitFn eager_commit_fn_;
  std::vector<arch::dspine2::DSpine2SlotSnapshot> slot_states_;

  // The read-only target binding + the pinned read-back buffer slot_restored deserializes from.
  TargetBinding binding_;
  int target_layers_ = 0;
  uint8_t *snap_pin_ = nullptr;

  // Runtime wiring (wave 5): head-table handoff, the draft-weight store, the per-card capture buffers,
  // the noise records and the one-shot GDN device-capability probe.
  HeadTables head_;
  std::unique_ptr<load::DenseStore> store_;
  std::vector<bf16 *> feat_dev_;  // [card] step aux-feature buffer [kMaxRows][feature_cols]
  std::vector<bf16 *> bnd_dev_;   // [card] step GDN-boundary buffer [kMaxRows][boundary_cols]
  std::vector<NoiseRec> noise_;   // [slot]
  uint64_t weight_bytes_ = 0;     // the DenseStore's aligned allocation total (bytes)
  // True once bind_target landed the orchestration: the binding carries the server's own paged QSA KV
  // (and the per-slot GDN strides), so draft_chain translates the requested slot's pages and reads
  // that slot's state. A flat bf16 binding leaves it false. mutable because the gate is evaluated
  // inside the const draft_ready().
  mutable bool orchestration_landed_ = false;
  mutable bool gdn_probed_ = false;
  mutable bool gdn_blocked_ = false;
  mutable std::string gdn_blocked_reason_;
};

const void *const *dspine2_kernel_table(size_t *count);

struct ChainOps;  // defined in xenithium/arch/qwen38/dspine2_chain.hpp

// The view the chain reads for one slot: the binding holds card-level (slot-0) GDN pointers, the
// chain reads the requested slot's committed state. Offsets each GDN pointer by slot * stride
// (gdn_slot_S floats, gdn_slot_win bf16 per parity); slot 0 (or a bad slot) offsets nothing.
arch::dspine2::DSpine2TargetView slot_view(const arch::dspine2::DSpine2TargetView &base, const Qwen38DSpine2::TargetStrides &strides, int slot);

// Translate one QSA tap's server paged / quantized KV into the chain's flat bf16 input contract:
// [rows][hkv][head_dim] bf16 K and V rows addressed by absolute position (the kernel indexes
// k_tgt[pos][hkv][head_dim]), rows = max(positions) + 1. Only the positions' rows are written --
// the kernel reads only those. ops moves bytes between the card and host (the host gate binds it
// to bounds-checked memory, where an undersized page fails by name). Throws named
// "qwen38 dspine2: ..." errors on malformed state (a position past the slot's page table, a page
// entry outside the pool, an unsupported dtype); k_flat / v_flat are allocated through ops and
// belong to the caller (released on throw: both stay null when an error surfaces).
void translate_paged_qsa_kv(const ChainOps &ops, const Qwen38DSpine2::ServerQsaLayout &q, int slot,
                            const std::vector<int32_t> &positions, const void *k_pool, const void *v_pool,
                            void *&k_flat, void *&v_flat);

}  // namespace xenithium::arch::qwen38
