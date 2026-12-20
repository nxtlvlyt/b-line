// Xenithium · ds41 runtime: forward ops. See forward_ops.hpp. Compile-only until the M2 GPU window.
#include "arch/ds41/launch_stats.hpp"
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference (MIT).
#include "forward_ops.hpp"
#include "ds41/id_range_guard.hpp"

#include <stdexcept>
#include <type_traits>

#include "attn_core.hpp"
#include "engram_gate_math.hpp"
#include "gemv_fast.hpp"
#include "ds41/gemv.hpp"
#include "ds41/trunk_dpas.hpp"
#include "woa_fp8.hpp"

namespace xenithium::arch::ds41::ops {

namespace A = xenithium::ds41::attn;

namespace {
constexpr int kWg = 128;

template <class T>
inline float to_f(T v) {
  if constexpr (std::is_same_v<T, uint16_t>) return A::bf16f(v);
  else return static_cast<float>(v);
}
template <class T>
inline void store_f(T *p, float v, bool round) {
  if constexpr (std::is_same_v<T, uint16_t>) *p = A::f2bf(v);
  else *p = round ? A::bfround(v) : v;
}

// ---- ds-15 fp8 trunk number formats (e4m3 weights + e8m0 block scales: SPEC 1.1, docs/ds41/FORMAT.md) -------------------------
// Both decoders are exact, which is the whole point of the fp8 trunk: an e4m3 value carries 4 significant bits and an e8m0 value
// is a power of two, so e4m3 * e8m0 is exact in fp32 and -- for the scales the converter emits -- exactly a bf16. The bf16 trunk
// and this path therefore hold the same numbers, and the products below are the same products gemm_bf16 multiplies.
// 0x7F / 0xFF are NaN (OCP e4m3fn / e8m0fnu), exactly as the tables in tools/ds41/dequant.py.
inline float e4m3f(uint8_t b) {
  const int e = static_cast<int>((b >> 3) & 15), m = static_cast<int>(b & 7);
  if (e == 15 && m == 7) return __builtin_nanf("");
  const float v = (e == 0) ? static_cast<float>(m) * 0.125f * A::pow2i(-6)  // subnormal: m / 8 * 2^-6
                           : (1.0f + static_cast<float>(m) * 0.125f) * A::pow2i(e - 7);
  return (b & 0x80) ? -v : v;
}
inline float e8m0f(uint8_t b) {  // 2^(b - 127)
  if (b == 255) return __builtin_nanf("");
  const int e = static_cast<int>(b) - 127;
  if (e >= -126) return A::pow2i(e);
  return __builtin_bit_cast(float, 1u << (e + 149));  // 2^-127 is an fp32 subnormal (smallest normal is 2^-126)
}

class EmbedK;
template <class X>
class RmsK;
template <class X, class O>
class GemmK;
template <class X, class O, int B, bool REF>
class GemmFp8K;
class GemmGK;
class FqBf16K;
class FqF32K;
class FqBf16ToK;
class FqF32K2;
class FqPackFp8K;
class UnpackFp8K;
class RoundK;
class RingK;
class EngramGateK;
}  // namespace

sycl::event embed_expand(sycl::queue &q, const int32_t *ids, const uint16_t *embed, int rows, int hidden, int streams, uint16_t *out) {
  ::xenithium::arch::ds41::note_launch();
  return q.parallel_for<EmbedK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(hidden)), [=](sycl::id<2> id) {
    const int64_t r = static_cast<int64_t>(id[0]), i = static_cast<int64_t>(id[1]);
    const uint16_t v = embed[static_cast<int64_t>(ids[r]) * hidden + i];
    for (int h = 0; h < streams; ++h) out[(r * streams + h) * hidden + i] = v;
  });
}

namespace {
class EmbedRowsK;
}
sycl::event embed_expand_rows(sycl::queue &q, const uint16_t *rows_in, int rows, int hidden, int streams, uint16_t *out) {
  return q.parallel_for<EmbedRowsK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(hidden)), [=](sycl::id<2> id) {
    const int64_t r = static_cast<int64_t>(id[0]), i = static_cast<int64_t>(id[1]);
    const uint16_t v = rows_in[r * hidden + i];
    for (int h = 0; h < streams; ++h) out[(r * streams + h) * hidden + i] = v;
  });
}

template <class X>
sycl::event rmsnorm(sycl::queue &q, const X *x, const float *w, int rows, int n, float eps, bool round_in, uint16_t *out) {
  ::xenithium::arch::ds41::note_launch();
  return q.parallel_for<RmsK<X>>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int64_t r = static_cast<int64_t>(it.get_group(0));
    const int li = static_cast<int>(it.get_local_id(0));
    const X *xr = x + r * n;
    float ss = 0.f;
    for (int i = li; i < n; i += kWg) {
      float v = to_f(xr[i]);
      if (round_in) v = A::bfround(v);
      ss += v * v;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float rs = 1.0f / sycl::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = li; i < n; i += kWg) {
      float v = to_f(xr[i]);
      if (round_in) v = A::bfround(v);
      out[r * n + i] = A::f2bf(w[i] * (v * rs));
    }
  });
}

template <class X, class O>
sycl::event gemm_bf16(sycl::queue &q, const X *x, const uint16_t *w, int rows, int n, int k, O *out, bool round_out) {
  ::xenithium::arch::ds41::note_launch();
  // c542: XEN_DS41_GEMV (default on) -> the sub-group GEMV with a fixed per-output summation order; "0" = the kernel below
  if (xenithium::ds41::gemv_fast::enabled()) return xenithium::kernels::ds41::gemv_bf16<X, O>(q, x, w, rows, n, k, out, round_out);
  return q.parallel_for<GemmK<X, O>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(n) * kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
    const int64_t r = static_cast<int64_t>(it.get_group(0)), j = static_cast<int64_t>(it.get_group(1));
    const int li = static_cast<int>(it.get_local_id(1));
    const X *xr = x + r * k;
    const uint16_t *wr = w + j * k;
    float a = 0.f;
    for (int i = li; i < k; i += kWg) a += to_f(xr[i]) * A::bf16f(wr[i]);
    a = sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>());
    if (li == 0) store_f(out + r * n + j, a, round_out);
  });
}

// ds-15: gemm_fp8. Same launch shape, same fp32 accumulate and same store as gemm_bf16 (one work-group per output element, 128
// lanes striding k, one reduce, li == 0 stores); only the weight read changes: e4m3 code + its e8m0 block scale instead of bf16
// bits. See forward_ops.hpp for the two accumulation orders and for why kScaleBlock defaults to 32.
template <class X, class O, int B, bool REF>
sycl::event gemm_fp8(sycl::queue &q, const X *x, const uint8_t *w, const uint8_t *ws, int rows, int n, int k, O *out, bool round_out) {
  ::xenithium::arch::ds41::note_launch();
  if (n % B || k % B) throw std::invalid_argument("gemm_fp8: n or k is not a multiple of the e8m0 scale block");
  const int sk = k / B;
  return q.parallel_for<GemmFp8K<X, O, B, REF>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(n) * kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
    const int64_t r = static_cast<int64_t>(it.get_group(0)), j = static_cast<int64_t>(it.get_group(1));
    const int li = static_cast<int>(it.get_local_id(1));
    const X *xr = x + r * k;
    const uint8_t *wr = w + j * k;
    const uint8_t *sr = ws + (j / B) * sk;  // this output row's e8m0 scales, one per k block
    float a = 0.f;
    if constexpr (REF) {
      // kernel.py fp8_gemm_kernel: a fp32 partial per kScaleBlock-wide k block, scaled by the block's e8m0, added to the accumulator
      for (int b = 0; b < sk; ++b) {
        float p = 0.f;
        for (int i = li; i < B; i += kWg) p += to_f(xr[b * B + i]) * e4m3f(wr[b * B + i]);
        p = sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
        a += p * e8m0f(sr[b]);
      }
    } else {
      // the scale is a power of two, so folding it into the product is exact: same addends as gemm_bf16 in the same order
      for (int i = li; i < k; i += kWg) a += to_f(xr[i]) * (e4m3f(wr[i]) * e8m0f(sr[i / B]));
    }
    a = sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>());
    if (li == 0) store_f(out + r * n + j, a, round_out);
  });
}

// ds-15 sub-5: the trunk GEMM selection. One branch, no new maths: fp8 buffers null -> gemm_bf16 with the same arguments (the
// unchanged path, including its guards); fp8 -> gemm_fp8 in the folded-scale order, which is exact and bit identical to gemm_bf16
// on the same dequantised weights. Defined here (not inline in the header) and explicitly instantiated below, the same pattern
// as gemm_bf16 / gemm_fp8 themselves, so forward.cpp links the two combinations it calls.
template <class X, class O, int B>
sycl::event trunk_gemm(sycl::queue &q, const X *x, const uint16_t *bf16_w, const uint8_t *fp8_w, const uint8_t *fp8_s,
                       int rows, int n, int k, O *out, bool round_out) {
  // c542: XEN_DS41_GEMV (default on) + the checkpoint's 32 x 32 scales -> the sub-group fp8 GEMV: bit identical to gemm_bf16 (= gemv_bf16)
  // on the same dequantised weights, half the bytes read. "0" keeps the old one-work-group-per-output gemm_fp8.
  if (fp8_w != nullptr && B == 32 && xenithium::ds41::gemv_fast::enabled()) return xenithium::kernels::ds41::gemv_fp8<X, O>(q, x, fp8_w, fp8_s, rows, n, k, out, round_out);
  if (fp8_w != nullptr) return gemm_fp8<X, O, B, false>(q, x, fp8_w, fp8_s, rows, n, k, out, round_out);
  return gemm_bf16<X, O>(q, x, bf16_w, rows, n, k, out, round_out);
}

sycl::event gemm_bf16_grouped(sycl::queue &q, const uint16_t *x, const uint16_t *w, int rows, int groups, int kg, int ng, uint16_t *out) {
  ::xenithium::arch::ds41::note_launch();
  if (xenithium::ds41::gemv_fast::enabled() && ng % 2 == 0) return xenithium::kernels::ds41::gemv_bf16_grouped(q, x, w, rows, groups, kg, ng, out);
  const size_t cols = static_cast<size_t>(groups) * static_cast<size_t>(ng);
  return q.parallel_for<GemmGK>(sycl::nd_range<2>({static_cast<size_t>(rows), cols * kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
    const int64_t r = static_cast<int64_t>(it.get_group(0)), c = static_cast<int64_t>(it.get_group(1));  // c = g * ng + j
    const int li = static_cast<int>(it.get_local_id(1));
    const int64_t g = c / ng;
    const uint16_t *xr = x + (r * groups + g) * kg;
    const uint16_t *wr = w + c * kg;
    float a = 0.f;
    for (int i = li; i < kg; i += kWg) a += A::bf16f(xr[i]) * A::bf16f(wr[i]);
    a = sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>());
    if (li == 0) out[r * static_cast<int64_t>(cols) + c] = A::f2bf(a);
  });
}

// c542: wo_a with fp8 weights: only the sub-group kernel exists (XEN_DS41_GEMV on), ng even (the caller's refusal list keeps the layer out otherwise).
sycl::event gemm_fp8_grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *ws, int rows, int groups, int kg, int ng, uint16_t *out) {
  ::xenithium::arch::ds41::note_launch();
  if (xenithium::kernels::ds41::dpas_woa_enabled()) {
    sycl::event dev;
    if (xenithium::kernels::ds41::dpas_gemv_grouped(q, x, w, ws, rows, groups, kg, ng, out, &dev)) return dev;
  }  // c747 (XEN_DS41_DPAS_WOA, default off)
  if (!xenithium::ds41::gemv_fast::enabled() || ng % 2 != 0) throw std::invalid_argument("gemm_fp8_grouped: needs XEN_DS41_GEMV on and an even ng");
  return xenithium::kernels::ds41::gemv_fp8_grouped(q, x, w, ws, rows, groups, kg, ng, out);
}

sycl::event fq_fp8_rows_bf16(sycl::queue &q, uint16_t *x, int64_t rows, int n) {
  ::xenithium::arch::ds41::note_launch();
  if (n % 32) throw std::invalid_argument("fq_fp8_rows: n % 32 != 0");
  const int nb = n / 32;
  return q.parallel_for<FqBf16K>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(nb)), [=](sycl::id<2> id) {
    uint16_t *p = x + static_cast<int64_t>(id[0]) * n + static_cast<int64_t>(id[1]) * 32;
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bf16f(p[i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) p[i] = A::f2bf(t[i]);
  });
}

// c542: the same act_quant, out of place: dst = fq(src) (replaces a memcpy + the in-place kernel; same arithmetic, one command)
sycl::event fq_fp8_rows_bf16_to(sycl::queue &q, const uint16_t *src, uint16_t *dst, int64_t rows, int n) {
  ::xenithium::arch::ds41::note_launch();
  if (n % 32) throw std::invalid_argument("fq_fp8_rows: n % 32 != 0");
  const int nb = n / 32;
  return q.parallel_for<FqBf16ToK>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(nb)), [=](sycl::id<2> id) {
    const int64_t off = static_cast<int64_t>(id[0]) * n + static_cast<int64_t>(id[1]) * 32;
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bf16f(src[off + i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) dst[off + i] = A::f2bf(t[i]);
  });
}

// c842 XEN_DS41_WOA_FP8: pack / unpack the wo_a exchange in act_quant form (woa_fp8.hpp). One work-item per 32-element block; the arithmetic
// is fq_fp8_block's step for step, so unpack(pack(x)) == fq_fp8_rows_bf16(x) bit for bit (host gate tests/host/ds41_woa_fp8.cpp).
sycl::event fq_pack_fp8_rows(sycl::queue &q, const uint16_t *x, uint8_t *packed, int64_t rows, int n) {
  ::xenithium::arch::ds41::note_launch();
  if (n % 32) throw std::invalid_argument("fq_pack_fp8_rows: n % 32 != 0");
  const int nb = n / 32;
  const int64_t rb = A::fq_fp8_slice_bytes(n);
  return q.parallel_for<FqPackFp8K>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(nb)), [=](sycl::id<2> id) {
    const int64_t r = static_cast<int64_t>(id[0]);
    A::fq_fp8_pack_block(x + r * n, packed + r * rb, n, static_cast<int>(id[1]));
  });
}

sycl::event unpack_fp8_rows(sycl::queue &q, const uint8_t *packed, uint16_t *out, int64_t rows, int full_n, int ranks) {
  ::xenithium::arch::ds41::note_launch();
  if (ranks < 1 || full_n % ranks) throw std::invalid_argument("unpack_fp8_rows: full_n must be a multiple of ranks");
  const int slice_n = full_n / ranks;
  if (slice_n % 32) throw std::invalid_argument("unpack_fp8_rows: the slice is not a multiple of 32");
  const int nb = full_n / 32;
  const int64_t row_full = A::fq_fp8_slice_bytes(slice_n) * ranks;
  return q.parallel_for<UnpackFp8K>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(nb)), [=](sycl::id<2> id) {
    const int64_t r = static_cast<int64_t>(id[0]);
    A::fq_fp8_unpack_block(packed + r * row_full, slice_n, static_cast<int>(id[1]), out + r * full_n);
  });
}

// c542: fq_fp8_rows_f32 on two independent row sets (rows_a of a, then rows_b of b, same n) in one launch: the same per-block arithmetic
sycl::event fq_fp8_rows_f32_2(sycl::queue &q, float *a, int64_t rows_a, float *b, int64_t rows_b, int n) {
  ::xenithium::arch::ds41::note_launch();
  if (n % 32) throw std::invalid_argument("fq_fp8_rows: n % 32 != 0");
  const int nb = n / 32;
  return q.parallel_for<FqF32K2>(sycl::range<2>(static_cast<size_t>(rows_a + rows_b), static_cast<size_t>(nb)), [=](sycl::id<2> id) {
    const int64_t r = static_cast<int64_t>(id[0]);
    float *p = (r < rows_a ? a + r * n : b + (r - rows_a) * n) + static_cast<int64_t>(id[1]) * 32;
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bfround(p[i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) p[i] = t[i];
  });
}

sycl::event fq_fp8_rows_f32(sycl::queue &q, float *x, int64_t rows, int n) {
  ::xenithium::arch::ds41::note_launch();
  if (n % 32) throw std::invalid_argument("fq_fp8_rows: n % 32 != 0");
  const int nb = n / 32;
  return q.parallel_for<FqF32K>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(nb)), [=](sycl::id<2> id) {
    float *p = x + static_cast<int64_t>(id[0]) * n + static_cast<int64_t>(id[1]) * 32;
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bfround(p[i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) p[i] = t[i];
  });
}

sycl::event round_bf16_f32(sycl::queue &q, float *x, int64_t n) {
  ::xenithium::arch::ds41::note_launch();
  return q.parallel_for<RoundK>(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) { x[id[0]] = A::bfround(x[id[0]]); });
}

sycl::event engram_gate(sycl::queue &q, uint16_t *stream, const uint16_t *kv, const float *qw, const float *kw, int rows, int dim, int hc, float eps, float clamp) {
  ::xenithium::arch::ds41::note_launch();
  return q.parallel_for<EngramGateK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(hc) * kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
    const int64_t r = static_cast<int64_t>(it.get_group(0)), c = static_cast<int64_t>(it.get_group(1));
    const int li = static_cast<int>(it.get_local_id(1));
    uint16_t *h = stream + (r * hc + c) * dim;
    const uint16_t *key = kv + r * (hc + 1) * dim + c * dim, *value = kv + r * (hc + 1) * dim + static_cast<int64_t>(hc) * dim;
    const float *q_w = qw + c * dim, *k_w = kw + c * dim;
    float hh = 0.f, kk = 0.f, dt = 0.f;
    for (int i = li; i < dim; i += kWg) {
      const float hv = A::bf16f(h[i]), kv_ = A::bf16f(key[i]);
      hh += hv * hv;
      kk += kv_ * kv_;
      dt += hv * (q_w[i] * k_w[i]) * kv_;
    }
    hh = sycl::reduce_over_group(it.get_group(), hh, sycl::plus<float>());
    kk = sycl::reduce_over_group(it.get_group(), kk, sycl::plus<float>());
    dt = sycl::reduce_over_group(it.get_group(), dt, sycl::plus<float>());
    const float g = xenithium::ds41::engram_math::gate_of(hh, kk, dt, dim, eps, clamp);  // every work-item computes the same value from the same sums
    for (int i = li; i < dim; i += kWg) h[i] = A::f2bf(A::bf16f(h[i]) + g * A::bf16f(value[i]));  // the reduces are barriers: every read of h is done
  });
}

sycl::event ring_seed(sycl::queue &q, const uint16_t *lin, int n, int64_t pos0, uint16_t *ring, const int64_t *pos_dev) {
  ::xenithium::arch::ds41::note_launch();
  const int cnt = n < A::kWindow ? n : A::kWindow, t0 = n - cnt;
  return q.parallel_for<RingK>(sycl::range<2>(static_cast<size_t>(cnt), static_cast<size_t>(A::kD)), [=](sycl::id<2> id) {
    const int t = t0 + static_cast<int>(id[0]);
    const int c = static_cast<int>(id[1]);
    const int64_t pp = pos_dev ? pos_dev[t] : pos0 + t;
    ring[(pp % A::kWindow) * A::kD + c] = lin[static_cast<int64_t>(t) * A::kD + c];
  });
}

#define DS41_OPS_RMS(X) template sycl::event rmsnorm<X>(sycl::queue &, const X *, const float *, int, int, float, bool, uint16_t *);
DS41_OPS_RMS(float)
DS41_OPS_RMS(uint16_t)
#undef DS41_OPS_RMS
#define DS41_OPS_GEMM(X, O) template sycl::event gemm_bf16<X, O>(sycl::queue &, const X *, const uint16_t *, int, int, int, O *, bool);
DS41_OPS_GEMM(uint16_t, uint16_t)
DS41_OPS_GEMM(uint16_t, float)
DS41_OPS_GEMM(float, float)
#undef DS41_OPS_GEMM
// ds-15 fp8 trunk: the same three (X, O) combinations in the reference's block-scaled order, the two bf16-in ones in the
// bit-identical folded order, and one 128-block case for a converter that ever emits 128 x 128 e8m0 blocks.
#define DS41_OPS_GEMM_FP8(X, O, B, REF) \
  template sycl::event gemm_fp8<X, O, B, REF>(sycl::queue &, const X *, const uint8_t *, const uint8_t *, int, int, int, O *, bool);
DS41_OPS_GEMM_FP8(uint16_t, uint16_t, 32, true)
DS41_OPS_GEMM_FP8(uint16_t, float, 32, true)
DS41_OPS_GEMM_FP8(float, float, 32, true)
DS41_OPS_GEMM_FP8(uint16_t, uint16_t, 32, false)
DS41_OPS_GEMM_FP8(uint16_t, float, 32, false)
DS41_OPS_GEMM_FP8(uint16_t, uint16_t, 128, true)
#undef DS41_OPS_GEMM_FP8
// ds-15 sub-5: the two trunk combinations forward.cpp dispatches through trunk_gemm (attn wq_a / wq_b / wkv: uint16 in and out;
// attn wo_b: uint16 in, float out with round_out). Both call gemm_fp8 instantiations that exist above, and gemm_bf16 unchanged.
#define DS41_OPS_TRUNK_GEMM(X, O) \
  template sycl::event trunk_gemm<X, O>(sycl::queue &, const X *, const uint16_t *, const uint8_t *, const uint8_t *, int, int, int, O *, bool);
DS41_OPS_TRUNK_GEMM(uint16_t, uint16_t)
DS41_OPS_TRUNK_GEMM(uint16_t, float)
#undef DS41_OPS_TRUNK_GEMM

}  // namespace xenithium::arch::ds41::ops
