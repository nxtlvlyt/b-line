// Xenithium · ds41 attention: the argument structs of every attention op. Pure C++ (no sycl): the CPU path (attn_cpu.cpp) and the
// SYCL launchers (src/kernels/ds41/attn_*.cpp) take the same structs, so one host test drives the one contract.
// All matrices are row-major. bf16 = uint16_t storage. "[tok]" arrays have one entry per token of the call.
// Our port on Xenithium (Niluthon, Apache-2.0).
#pragma once

#include <cstdint>
#include <vector>

#include "attn_core.hpp"

namespace xenithium::ds41::attn {

// ---- rope frequencies, float32 as torch's precompute_freqs_cis builds them (YaRN when original_len > 0) --------------------------
std::vector<float> inv_freq_f32(int rope_dim, double base, int64_t original_len, double factor, double beta_fast, double beta_slow);

// ---- q prep: rope on the tail of every head of q[tok][heads * 512], in place ---------------------------------------------------------
struct QRopeArgs {
  int tokens = 0, heads = 0;
  uint16_t *q = nullptr;
  const int64_t *pos = nullptr;  // [tok]
  const float *inv = nullptr;    // [32]
  bool f64 = false;              // host only: the M1 refs' double-precision angle
};

// ---- kv prep: x[tok][512] (wkv output, bf16) -> rmsnorm -> rope(tail) -> [fp8 fake quant] -> window ring and / or linear rows --------
struct KvPrepArgs {
  int tokens = 0;
  const uint16_t *x = nullptr;
  const float *norm_w = nullptr;  // [512]
  float eps = 1e-20f;
  const int64_t *pos = nullptr;
  const float *inv = nullptr;
  bool fq_fp8 = false;
  uint16_t *ring = nullptr;      // [128][512] of token t at ring + t * ring_tok_stride (elements); slot = pos % 128; nullptr = none
  int64_t ring_tok_stride = 0;
  uint16_t *lin = nullptr;       // linear rows: row (pos - lin0) of lin; nullptr = none
  int64_t lin0 = 0;
  bool lin_rel = false;          // c785 (step graph, verify window): row t of lin, not row (pos[t] - lin0) (the same row when lin0 == pos[0]; no host position in the launch)
  bool f64 = false;
  bool lin_by_token = false;     // c774: row t of lin (a draft-tree verify: rows share positions, pos = the row's depth position)
};

// ---- compressor ---------------------------------------------------------------------------------------------------------------------
// One call = a batch of n tokens at positions pos0 .. pos0 + n - 1, rows kv / score fp32 [n][512] (score unused for ratio 1).
// Output groups: j in [j0, j1], j0 = pos0 / ratio, a group completes when its last position (j + 1) * ratio - 1 lies in the batch.
// Members before pos0 come from the state (slot p % ratio). comp_state_save() then stores the batch's unfinished tail group.
struct CompressArgs {
  int ratio = 2;
  int64_t pos0 = 0;
  int n = 0;
  const float *kv = nullptr, *score = nullptr;
  float *st_kv = nullptr, *st_score = nullptr;  // [ratio][512] fp32 (ratio 2 only)
  const float *norm_w = nullptr;
  float eps = 1e-20f;
  const float *inv = nullptr;
  bool fq_fp4 = false;               // the reference's fp4 (E4M3 scale per 16) round trip of the stored rows
  uint16_t *pool = nullptr;          // compressed rows: group j at pool + j * 512
  uint16_t *latent = nullptr;        // [groups][512] pre-rope latents, nullable (the indexer key reads them)
  bool f64 = false;
  // c694 step graph: when set, a one-token decode launches a fixed 1-group grid and reads pos0 from this device
  // buffer (the recorded step's pos slot); pos0 above is then unused by the kernel.
  const int64_t *pos0_dev = nullptr;
};
inline int64_t comp_first_group(const CompressArgs &a) {
  // the first group that completes inside the batch
  const int64_t j = a.pos0 / a.ratio;
  return (j + 1) * a.ratio - 1 >= a.pos0 ? j : j + 1;
}
inline int comp_groups(const CompressArgs &a) {
  const int64_t last_end = (a.pos0 + a.n) / a.ratio;  // groups with index < last_end are complete
  const int64_t j0 = comp_first_group(a);
  return last_end > j0 ? static_cast<int>(last_end - j0) : 0;
}

// ---- indexer ------------------------------------------------------------------------------------------------------------------------
struct IdxKeyArgs {  // latent -> index key rows
  int groups = 0, ratio = 2;
  int64_t j0 = 0;
  const uint16_t *latent = nullptr;  // [groups][512]
  const uint16_t *wk = nullptr;      // [128][512] bf16
  const float *knorm = nullptr;      // [128]
  float eps = 1e-20f;
  const float *inv = nullptr;
  bool fq_fp4 = false;               // E8M0 block 32
  uint16_t *index_k = nullptr;       // row j at index_k + j * 128
  bool f64 = false;
  // c694 step graph: fixed 1-group decode launch reading pos0 from device; groups/j0 above are unused by the kernel.
  const int64_t *pos0_dev = nullptr;
  int n = 1;  // c785: tokens of the call when pos0_dev is set (a verify window; 1 = the c694 decode step)
};
struct IdxQArgs {  // q[tok][32][128] bf16 in place: rope tail at the query position, fp4 fake quant
  int tokens = 0;
  uint16_t *q = nullptr;
  const int64_t *pos = nullptr;
  const float *inv = nullptr;
  bool fq_fp4 = false;
  bool f64 = false;
};
// scores of the tokens against `width` key rows (full row) or against the keys of listed candidate blocks
struct IdxScoreArgs {
  int tokens = 0;
  const uint16_t *q = nullptr;       // [tok][32 * 128]
  const uint16_t *w = nullptr;       // [tok][32] bf16: weights_proj(x)
  float wscale = 0;                  // idx_dim^-0.5 * heads^-0.5 (the reference multiplies the bf16 output)
  const uint16_t *keys = nullptr;    // index key rows [n][128]
  const uint8_t *keysq = nullptr, *keyss = nullptr;  // c715: nvfp4 index keys INSTEAD of keys: codes [n][64], e8m0 scales [n][4] (keys_tok_stride unused: one sequence)
  int64_t keys_tok_stride = 0;       // 0 = one sequence shared by every token
  int width = 0;                     // rows scored (full) or blocks listed (cand: max)
  const int32_t *visible = nullptr;  // [tok] compressed rows each token may see
  float *score = nullptr;            // [tok][stride]
  int64_t stride = 0;
  // candidate variant: score only the rows of these blocks (8 rows each), cblk [tok][cblk_w] ascending, ncblk[tok]
  const int32_t *cblk = nullptr;
  int cblk_w = 0;
  const int32_t *ncblk = nullptr;
  // c694 step graph: fixed launch grid `grid_rows` (and a.cblk_w = candidate_blocks); the real width is read from
  // visible[t] on device (full row) or ncblk[t] on device (candidate blocks).
  bool dyn_width = false;
  int grid_rows = 0;
  // c842: top-k and candidate-block counts of the selection that follows this score (the XEN_DS41_IDX_XMX exact-rescore band uses them:
  // rows near the `topk`-th key and, for the candidate source layer, blocks near the `blocks`-th block key). Defaults are the model's
  // index_topk / candidate_blocks; forward.cpp sets them from the config.
  int topk = 512;
  int blocks = 2048;
};
struct SelectArgs {  // exact top-k per token by score (ties: lowest index), ids ascending, ids >= visible -> -1
  int tokens = 0;
  const float *score = nullptr;      // [tok][stride]
  int64_t stride = 0;
  int width = 0;                     // full: scores per row; cand: scores = ncblk * 8 per row (stride the same)
  const int32_t *visible = nullptr;  // [tok]
  int topk = 512;
  const int32_t *cblk = nullptr;     // candidate variant: positions = cblk[i / 8] * 8 + i % 8
  int cblk_w = 0;
  const int32_t *ncblk = nullptr;
  int32_t *ids = nullptr;            // [tok][topk] (-1 fill)
  int32_t *nvalid = nullptr;         // [tok] ids >= 0 (= core's ncid)
  bool dyn_width = false;            // c694: full-row width is visible[t] on device (candidate variant already reads ncblk)
};
struct BlockSelectArgs {  // candidate blocks: 8 rows each; block score = best row; the newest visible block is pinned; -inf blocks dropped
  int tokens = 0;
  const float *score = nullptr;
  int64_t stride = 0;
  int width = 0;
  const int32_t *visible = nullptr;
  int blocks = 2048;
  int32_t *cblk = nullptr;           // [tok][blocks] ascending block ids
  int32_t *ncblk = nullptr;          // [tok]
  bool dyn_width = false;            // c694: width is visible[t] on device
};

// ---- core attention (the big kernel) ------------------------------------------------------------------------------------------
struct CoreArgs {
  int tokens = 0, hgroups = 1, nsplit = 1;
  const uint16_t *q = nullptr;       // [tok][hgroups * 16 * 512] bf16, rope applied
  const int64_t *pos = nullptr;      // [tok]
  // window rows. ring (decode): token t's ring at win + t * win_tok_stride, slots 0 .. min(pos + 1, 128) - 1.
  // linear (prefill): rows of the sequence from position lin0: key j of the window of position p is row (max(0, p - 127) - lin0) + j.
  bool win_ring = true;
  const uint16_t *win = nullptr;
  int64_t win_tok_stride = 0, lin0 = 0;
  const int32_t *win_n = nullptr;    // c555: [tok] window slots a token may read (nullptr = min(pos + 1, 128)); the DSpark block rows sit after the ring
  const uint16_t *pool = nullptr;    // compressed rows of the source layer; token t's at pool + t * pool_tok_stride
  int64_t pool_tok_stride = 0;
  const uint8_t *poolq = nullptr, *pools = nullptr;  // c715: nvfp4 pool of the source layer (codes [n][256], e4m3 scales [n][32]) INSTEAD of pool; one sequence for every token
  bool pool_host = false;            // c840: the compressed pool is pinned HOST memory (XEN_DS41_KV_HOST, the 8x1M preset's nvfp4 + host rows). c842-attn-mlp:
                                     // the nvfp4 K load batches every row's code/scale load before decode, so the XMX part kernel is allowed on the nvfp4
                                     // host pool; a bf16 host pool is still refused by core_xmx_supported (scalar fast core runs instead)
  const int32_t *cid = nullptr;      // [tok][cid_w] selected rows (nullptr: window only)
  int cid_w = 0;
  const int32_t *ncid = nullptr;     // [tok] valid ids
  const float *sink = nullptr;       // [hgroups * 16]
  const float *inv = nullptr;        // [32] for the inverse rope of the output
  float scale = 0.044194174f;        // 512^-0.5
  bool round_p = true, inv_rope = true, fq_o = false;
  uint16_t *out = nullptr;           // [tok][hgroups * 16 * 512] bf16
  // c715 token split: this card holds only some of the key rows. skip_window = the window rows belong to another card (it keeps only compressed rows);
  // part_only = stop after the partials (part_o / m / l, layout [tok * hgroups][nsplit]), the merge over every card's partials is attn_core_merge_parts
  bool skip_window = false, part_only = false;
  float *part_o = nullptr, *part_m = nullptr, *part_l = nullptr;  // scratch [tok * hgroups * nsplit] x ([16*512], [16], [16])
};
// c715: the cross-card merge of attention partials (flash-decoding): `nparts` partials per (token, head group) = every card's splits laid side by side
struct MergePartsArgs {
  int tokens = 0, hgroups = 1, nparts = 1;
  const float *part_o = nullptr, *part_m = nullptr, *part_l = nullptr;  // [tok * hgroups][nparts] x ([16 * 512], [16], [16])
  const float *sink = nullptr, *inv = nullptr;                          // [hgroups * 16], [32]
  const int64_t *pos = nullptr;                                         // [tok]
  bool inv_rope = true, fq_o = false;
  uint16_t *out = nullptr;                                              // [tok][hgroups * 16 * 512] bf16
};
// c715: global top-k of the per-card (row-split) indexer picks: `nshards * k` candidates (global row id or -1, score) per token -> the k best by
// (score desc, id asc), ids ascending, -1 fill. Exact: the global top-k is inside the union of the per-card top-k.
struct TopkMergeArgs {
  int tokens = 0, ncand = 0, k = 512;
  const int32_t *gid = nullptr;  // [tok][ncand]
  const float *sc = nullptr;     // [tok][ncand]
  int32_t *ids = nullptr;        // [tok][k]
  int32_t *nvalid = nullptr;     // [tok]
};
inline TokDesc core_desc(const CoreArgs &a, int t) {
  TokDesc d;
  const int64_t p = a.pos[t];
  d.pos = p;
  d.win_valid = a.skip_window ? 0 : (a.win_n ? a.win_n[t] : (p + 1 < kWindow ? static_cast<int>(p + 1) : kWindow));
  d.win = a.win + static_cast<int64_t>(t) * a.win_tok_stride;
  d.win_first = a.win_ring ? 0 : static_cast<int>((p - kWindow + 1 > 0 ? p - kWindow + 1 : 0) - a.lin0);
  d.pool = a.pool ? a.pool + static_cast<int64_t>(t) * a.pool_tok_stride : nullptr;
  d.poolq = a.poolq;
  d.pools = a.pools;
  d.cid = a.cid ? a.cid + static_cast<int64_t>(t) * a.cid_w : nullptr;
  d.ncid = a.cid ? a.ncid[t] : 0;
  return d;
}
inline size_t core_scratch_floats(const CoreArgs &a) {
  return static_cast<size_t>(a.tokens) * a.hgroups * a.nsplit * (kHG * kD + 2 * kHG);
}

// ---- the CPU path (host emulation of the kernels above, same phases) --------------------------------------------------------------
void q_rope_cpu(const QRopeArgs &a);
void kv_prep_cpu(const KvPrepArgs &a);
void compress_cpu(const CompressArgs &a);
void comp_state_save_cpu(const CompressArgs &a);
void idx_key_cpu(const IdxKeyArgs &a);
void idx_q_cpu(const IdxQArgs &a);
void idx_score_cpu(const IdxScoreArgs &a);
void idx_block_select_cpu(const BlockSelectArgs &a);
void idx_select_cpu(const SelectArgs &a);
// the c509 fast indexer's CPU path (src/arch/ds41/attn_index_fast_cpu.cpp, device: src/kernels/ds41/attn_index_fast.cpp):
// the same outputs bit-identically; the score twin also writes the tile maxima (tm) / pinned tile maxima (bm) / 8-row block
// keys (bk) the fast selects read (any nullable, full rows only for bk). `fallbacks` (optional) counts the heavy-tie /
// short-row fallbacks to the old select path. Gate: tests/ds41_indexer_fast.cpp.
void idx_score_fast_cpu(const IdxScoreArgs &a, uint32_t *tm, uint32_t *bm, uint32_t *bk);
void idx_select_fast_cpu(const SelectArgs &a, const uint32_t *tm, int *fallbacks);
void idx_block_select_fast_cpu(const BlockSelectArgs &a, const uint32_t *bm, const uint32_t *bk, int *fallbacks);
void core_cpu(const CoreArgs &a);  // part + merge
// the fast core's CPU path (src/arch/ds41/attn_core_fast_cpu.cpp, device: src/kernels/ds41/attn_core_fast.cpp; switch
// core_fast::enabled in src/arch/ds41/attn_core_fast.hpp): the same outputs bit-identically (gate: tests/ds41_core_fast.cpp).
void core_fast_cpu(const CoreArgs &a);  // part + merge, the c501b mapping

}  // namespace xenithium::ds41::attn

#include "attn_fp_end.hpp"
