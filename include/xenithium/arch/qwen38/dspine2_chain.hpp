// B-Line v1.5.7 · The DSpine2 draft chain behind the operations it runs on, so the card and the host gate share one body.
// Qwen38DSpine2::draft_chain binds them to card 0's queue; tests/test_dspine2_host.cpp binds them to bounds-checked host
// memory, where a buffer smaller than its kernel reads fails by name (on a card it page-faults and wedges the context).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "xenithium/arch/common/dspine2/clsm_reader.hpp"
#include "xenithium/arch/qwen38/dspine2.hpp"
#include "xenithium/kernels/drafter/dspine2.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/load/dense_store.hpp"

namespace xenithium::arch::qwen38 {

// A kernel with its queue bound: sycl::event(sycl::queue &, A...) as void(A...).
template <class F>
struct BoundKernel;
template <class... A>
struct BoundKernel<sycl::event(sycl::queue &, A...)> {
  using type = std::function<void(A...)>;
};
template <class F>
using Bound = typename BoundKernel<F>::type;

struct ChainOps {
  std::function<void *(size_t bytes)> alloc;
  std::function<void(void *p)> release;
  std::function<void(void *dst, const void *src, size_t bytes)> copy;  // blocking, either direction
  std::function<void(void *dst, size_t bytes)> zero;                   // blocking
  std::function<const load::DeviceTensor &(const std::string &name)> weight;
  // ---- The load-time derived cache, optional ----------------------------------------------------------
  // The card path fills these in Qwen38DSpine2 (the derived_ cache, built at load): a derived tensor is the raw
  // weight already converted to the form the chain consumes (fp32 norms on device, conv2_w phases), a host table is
  // a small weight already copied and converted to host memory (aux norms, gates, scales, the slot-init tables, the
  // boundary ids). When a hook is set and holds `name`, the chain reads the cached form instead of converting the
  // raw weight on every pass (the lm_head unpack alone cost ~533 ms per draft). The host gate leaves them unset and
  // keeps the per-pass conversion path -- both paths produce the same values; the cache just does it once.
  std::function<const load::DeviceTensor &(const std::string &)> derived;
  std::function<const std::vector<float> &(const std::string &)> host_derived;
  std::function<const std::vector<int32_t> &(const std::string &)> host_derived_i32;
  // The device-orchestration assertion: called when a cache hook misses and the per-pass
  // weight re-derivation runs instead (the card path never calls it -- the counter stays zero).
  std::function<void()> derived_fallback;
  std::function<void(int rows, const bf16 *x, const kernels::DenseWeights &w, float *y)> dense_gemm;
  Bound<decltype(kernels::dspine2::entry_aux_dual_norm)> entry_aux_dual_norm;
  Bound<decltype(kernels::dspine2::conv2_prep_steer)> conv2_prep_steer;
  Bound<decltype(kernels::dspine2::conv2_finish_norm)> conv2_finish_norm;
  Bound<decltype(kernels::dspine2::clsm_qsa_qkv_prep)> clsm_qsa_qkv_prep;
  Bound<decltype(kernels::dspine2::clsm_qsa_splitk_indirect)> clsm_qsa_splitk_indirect;
  Bound<decltype(kernels::dspine2::clsm_qsa_combine_blk7_sink_gate)> clsm_qsa_combine_blk7_sink_gate;
  Bound<decltype(kernels::dspine2::clsm_gdn_conv4_prep)> clsm_gdn_conv4_prep;
  Bound<decltype(kernels::dspine2::clsm_gdn_state_wy7_norm)> clsm_gdn_state_wy7_norm;
  Bound<decltype(kernels::dspine2::clsm_gdn_gate_add)> clsm_gdn_gate_add;
  Bound<decltype(kernels::dspine2::sdcb_gather_dot_2d)> sdcb_gather_dot_2d;
  Bound<decltype(kernels::dspine2::sdcb_weighted_gather_acc)> sdcb_weighted_gather_acc;
  Bound<decltype(kernels::dspine2::sdcb_qsp_spine7_fused)> sdcb_qsp_spine7_fused;
  Bound<decltype(kernels::dspine2::sdcb_writeback_ctx_norm)> sdcb_writeback_ctx_norm;
  Bound<decltype(kernels::dspine2::tail_triple_norm)> tail_triple_norm;
  Bound<decltype(kernels::dspine2::tail_cand_coupled_sample)> tail_cand_coupled_sample;
};

// What one pass reads besides the weights.
struct ChainState {
  const arch::dspine2::DSpine2Config &cfg;
  const arch::dspine2::DSpine2TargetView &view;    // the target's KV caches and GDN states on this card
  const arch::dspine2::DSpine2SlotSnapshot &slot;  // the slot's boundary rings
  const bf16 *embed = nullptr;                     // [vocab][hidden], readable by the host and the card
  const bf16 *lm = nullptr;                        // [vocab][hidden] target lm_head rows: the scoring table for
                                                   // hop / pass-1 / tail (D1), same pinned-host contract as embed
  const bf16 *features = nullptr;                  // the step's aux capture, [kMaxRows][n_aux * hidden]
  Qwen38DSpine2::DraftRoute route{};
  Qwen38DSpine2::NoiseRec noise{};
  // The per-tap QSA plans the caller built for the pass (draft_chain translates each tap's KV with
  // its own plan and hands the same plans over -- one build per tap, never two). Empty: the pass
  // builds the plans from the route's block lists itself (the direct-call / test path).
  std::vector<arch::dspine2::ClsmQsaPlan> qsa_plans{};
  // ---- Load-time device-resident constants + boundary taps, optional ------------------------------
  // The card path caches the pass-invariant constants once (the config fixes every size) and points
  // the boundary taps at the per-slot slab's ring taps (the bf16 bits the commit wrote,
  // device-resident); the pass then skips the per-pass build-and-upload and the per-layer tap upload.
  // Null => the pass builds / uploads them as before (the host gate's path). The per-ring validity ints
  // stay on the host mirror (they are kernel arguments, not data the card reads back).
  const float *k_rope_identity = nullptr;  // [rows][hd] identity-position rotation table
  const float *k_ones_gate = nullptr;      // [H] ones (the clsm gate's base_scale)
  const float *k_alibi_slopes = nullptr;   // [sp_nh] ALiBi slopes
  const float *k_rec_gate = nullptr;       // [d_sp] the spine's recurrent gate vector
  const int32_t *k_all_vocab = nullptr;    // [rows][V] every vocab id, row-major
  std::vector<const bf16 *> bnd_taps_dev;  // [ring] device-resident tap bits, or null to upload the host mirror
};

// The pass itself: `depth` draft tokens (1..block_proposals). Every readiness gate is the caller's (draft_chain).
std::vector<int32_t> run_draft_chain(const ChainOps &ops, const ChainState &in, int depth);

// The card-side ChainOps: the same kernels, alloc/release and queue bound over one card's queue and a
// weight lookup. draft_chain keeps its own inline construction (the derived-cache hooks and
// the round-trip counters); this factory leaves those hooks null -- the chain then takes the per-pass
// conversion path, which produces the same values -- and the synthetic GPU test passes the fixture's
// device tensors through it.
ChainOps card_chain_ops(Fabric &fab, int card,
                        const std::function<const load::DeviceTensor &(const std::string &)> &weight);

}  // namespace xenithium::arch::qwen38
