// Xenithium · ds41 runtime: the small SYCL ops the forward pass needs between the kernels of src/kernels/ds41 (embedding fan-out,
// RMSNorm, a plain bf16 GEMM, the reference's fp8 activation fake-quant, the window-ring seed). Correctness first: the GEMM is one
// work-group per output element, not a DPAS tile; the M3 speed work replaces it with the engine's dense GEMM.
// Compile-only until the M2 GPU window. Our port on Niluthon's Xenithium (Apache-2.0); formulas follow the DeepSeek-V4.1 reference (MIT).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::ds41::ops {

// out[row][h][i] = embed[ids[row]][i] for the `streams` copies (the reference's h.unsqueeze(2).repeat(1, 1, hc_mult, 1)). bf16 bits.
sycl::event embed_expand(sycl::queue &q, const int32_t *ids, const uint16_t *embed, int rows, int hidden, int streams, uint16_t *out);

// TP4 embed: rows is the gathered [rows][hidden] bf16 token rows; out[row][h][i] = rows[row][i] for `streams` copies.
sycl::event embed_expand_rows(sycl::queue &q, const uint16_t *rows_in, int rows, int hidden, int streams, uint16_t *out);

// out = bf16(w * (x * rsqrt(mean(x^2) + eps))) per row of n; fp32 maths. X = float or uint16_t (bf16 bits). round_in: x is first rounded
// to bf16 (the reference's hc_pre returns the stream dtype before the norm).
template <class X>
sycl::event rmsnorm(sycl::queue &q, const X *x, const float *w, int rows, int n, float eps, bool round_in, uint16_t *out);

// out[r][j] = sum_k x[r][k] * w[j][k] in fp32, w bf16 bits [n][k]. X = float or bf16 bits; O = float or bf16 bits (O = uint16_t rounds
// to nearest even; O = float with round_out rounds the value to bf16 and keeps it as float).
template <class X, class O>
sycl::event gemm_bf16(sycl::queue &q, const X *x, const uint16_t *w, int rows, int n, int k, O *out, bool round_out = false);
// block-diagonal GEMM (wo_a): x [rows][groups][kg], w [groups * ng][kg], out [rows][groups][ng], bf16 in and out.
sycl::event gemm_bf16_grouped(sycl::queue &q, const uint16_t *x, const uint16_t *w, int rows, int groups, int kg, int ng, uint16_t *out);

// c542 fp8 trunk: wo_a with the weights native fp8: w [groups * ng][kg] e4m3 codes, ws = its e8m0 scales [ceil(groups * ng / 32)][ceil(kg / 32)] (32 x 32
// blocks). Bit identical to gemm_bf16_grouped (the GEMV path) on the dequantised weights. Needs XEN_DS41_GEMV on (default) and an even ng, else throws.
sycl::event gemm_fp8_grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups, int kg, int ng, uint16_t *out);

// ds-15 fp8 trunk: the same GEMM with the dense weights left NATIVE fp8 on the card. w = e4m3 codes [n][k], ws = the e8m0 block
// scales (one byte per kScaleBlock x kScaleBlock weight block, row-major [ceil(n/B)][ceil(k/B)], value 2^(b - 127)); the dequant
// happens here, inside the kernel, so no bf16 copy is ever uploaded. out[r][j] = sum_k x[r][k] * (e4m3(w[j][k]) * ws[j / B][k / B])
// accumulated in fp32, stored exactly like gemm_bf16 (O = uint16_t -> nearest even; O = float + round_out -> rounded to bf16).
// Activation side: the caller runs ops::fq_fp8_rows_bf16 on x first (the reference's act_quant, groups of 32, ue8m0), so x already
// carries its own activation scale and only the weight scale is applied here -- that is the reference's fp8 Linear
// (model.py linear() -> kernel.py fp8_gemm) with a bf16 activation in place of the separate fp8 activation + scale array.
// kScaleBlock: 32 is what DeepSeek-V4.1-Flash actually stores (SPEC 1.1: wq_a.scale [40, 160] for a [1280, 5120] weight; the
// reference's fp8_block_size = 32). 128 is instantiated too, for a converter that ever emits 128 x 128 blocks. n % B == k % B == 0
// or it throws std::invalid_argument (same style as fq_fp8_rows).
// kRefBlockAccum (default true) keeps the reference's rounding point: the fp32 partial of each kScaleBlock-wide k block is scaled
// by its e8m0 scale and added to the fp32 accumulator (kernel.py: C_local_accum += C_local * scale_a * scale_b). false folds the
// power-of-two scale into every product instead, which is exact and makes the result BIT IDENTICAL to gemm_bf16 on the same
// dequantised weights (the only difference between the two is how the fp32 additions are grouped).
template <class X, class O, int kScaleBlock = 32, bool kRefBlockAccum = true>
sycl::event gemm_fp8(sycl::queue &q, const X *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k, O *out, bool round_out = false);

// ds-15 sub-5: the trunk GEMM selection in one function, the one forward.cpp's trunk Linears call. fp8_w / fp8_s null -- the
// bf16 default, LayerWeights::fp8_mat() is null for every name -- this is gemm_bf16, the unchanged path with the same arguments
// and the same guards; non-null (DS41_TRUNK=fp8 uploaded this Linear as fp8) it is gemm_fp8 in the folded-scale order
// (kRefBlockAccum = false): exact, and bit identical to gemm_bf16 on the same dequantised weights, which is the order sub-4's
// RESULT and sub-6's bit-exact gate run. kScaleBlock must be the Linear's Fp8Mat::block (32 for this checkpoint's file sets).
template <class X, class O, int kScaleBlock = 32>
sycl::event trunk_gemm(sycl::queue &q, const X *x, const uint16_t *bf16_w, const uint8_t *fp8_w, const uint8_t *fp8_s,
                       int rows, int n, int k, O *out, bool round_out = false);

// kernel.py act_quant(block 32, ue8m0, inplace) on bf16 rows / on fp32 rows (the latter first rounds to bf16, as `x.to(dtype)`
// before the Linear does). n % 32 == 0.
sycl::event fq_fp8_rows_bf16(sycl::queue &q, uint16_t *x, int64_t rows, int n);
sycl::event fq_fp8_rows_f32(sycl::queue &q, float *x, int64_t rows, int n);
// c542: the same on two row sets (a: rows_a rows, b: rows_b rows, both n wide) in one kernel.
sycl::event fq_fp8_rows_f32_2(sycl::queue &q, float *a, int64_t rows_a, float *b, int64_t rows_b, int n);
// c542: dst = fq_fp8_rows_bf16(copy of src), in one kernel (src and dst must not overlap).
sycl::event fq_fp8_rows_bf16_to(sycl::queue &q, const uint16_t *src, uint16_t *dst, int64_t rows, int n);
// c842 (XEN_DS41_WOA_FP8): the wo_a exchange in act_quant form (woa_fp8.hpp). pack: [rows][n] bf16 -> [rows][n + n/32] bytes (n e4m3 codes then
// n/32 e8m0 scales per row, n % 32 == 0); unpack: the gathered [rows][ranks * (slice_n + slice_n/32)] layout (slice_n = full_n / ranks) ->
// [rows][full_n] bf16. unpack(pack(x)) == fq_fp8_rows_bf16(x) bit for bit; row layout and arithmetic shared with tests/host/ds41_woa_fp8.cpp.
sycl::event fq_pack_fp8_rows(sycl::queue &q, const uint16_t *x, uint8_t *packed, int64_t rows, int n);
sycl::event unpack_fp8_rows(sycl::queue &q, const uint8_t *packed, uint16_t *out, int64_t rows, int full_n, int ranks);
// x = bf16(x), in place on fp32 storage.
sycl::event round_bf16_f32(sycl::queue &q, float *x, int64_t n);

// c360 (XEN_DS41_ENGRAM): the Engram gate. stream [rows][hc][dim] bf16 += gate * value in place; kv [rows][(hc + 1) * dim] bf16 = wkv output (hc keys, then the
// shared value); qw / kw f32 [hc][dim]. One work-group per (row, stream); maths in engram_gate_math.hpp. Never run on a card.
sycl::event engram_gate(sycl::queue &q, uint16_t *stream, const uint16_t *kv, const float *qw, const float *kw, int rows, int dim, int hc, float eps, float clamp);

// ring[(pos0 + t) % 128] = lin[t] for the last min(n, 128) rows of a prefill call (rows of 512 bf16).
sycl::event ring_seed(sycl::queue &q, const uint16_t *lin, int n, int64_t pos0, uint16_t *ring, const int64_t *pos_dev = nullptr);  // c785: pos_dev (the call's position array) replaces pos0 inside the kernel (step graph)

}  // namespace xenithium::arch::ds41::ops
