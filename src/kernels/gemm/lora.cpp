// Xenithium · low-rank (LoRA) deltas (kernels/gemm/lora.hpp). The two GEMMs reuse the engine's bf16 DPAS bodies
// (dense_gemm for a decode step, pf_dense for a prefill chunk); only the mid's bf16 rounding and the
// scaled accumulate into the caller's fp32 buffer are new (the trivial elementwise launches below).
#include "xenithium/kernels/gemm/lora.hpp"

#include <cstdlib>
#include <stdexcept>

#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {

sycl::event lora_f32_to_bf16(sycl::queue &q, int m, int n, const float *src, bf16 *dst) {
  if (m < 1 || n < 1) throw std::invalid_argument("lora_f32_to_bf16: m, n >= 1");
  const size_t total = static_cast<size_t>(m) * n;
  return q.parallel_for(total, [=](sycl::id<1> i) { dst[i[0]] = static_cast<bf16>(src[i[0]]); });
}

sycl::event lora_accum(sycl::queue &q, int m, int n, int ld, const float *delta, float *out, float scale) {
  if (m < 1 || n < 1) throw std::invalid_argument("lora_accum: m, n >= 1");
  if (ld < n) throw std::invalid_argument("lora_accum: the out stride is shorter than the module");
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n)), [=](sycl::id<2> i) {
    out[i[0] * ld + i[1]] += scale * delta[i[0] * n + i[1]];
  });
}

namespace {
// The fused epilogue path (candidate B): 2 launches, the A GEMM stores bf16 mid directly and the B GEMM adds
// scale * delta into `out` at out_off / out_ld in its epilogue (no mid_f32 / delta round trip). XEN_LORA_FUSE=0
// selects the upstream 4-launch sequence (the fallback, kept bit-for-bit as it was).
bool lora_fuse_on() {
  static const bool on = [] {
    const char *v = std::getenv("XEN_LORA_FUSE");
    return !v || std::atoi(v) != 0;
  }();
  return on;
}
}  // namespace

sycl::event lora_apply(sycl::queue &q, int m, const bf16 *x, const LoraModule &lm, float *out, int out_ld, LoraScratch &sc, int ksplit) {
  if (m < 1) throw std::invalid_argument("lora_apply: m >= 1");
  if (!lm.present()) return sycl::event{};
  if (lm.r16 > sc.r16 || lm.n > sc.n_max) throw std::invalid_argument("lora_apply: the scratch is short of the module");
  if ((m <= kMaxShape ? row_shape(m) : m) > sc.rows) throw std::invalid_argument("lora_apply: the scratch is short of the call's rows");
  if (out_ld < lm.n + lm.out_off) throw std::invalid_argument("lora_apply: the out stride is short of the module's columns");
  DenseWeights a{reinterpret_cast<const void *>(lm.a), nullptr, DenseKind::bf16, lm.r16, lm.k};
  DenseWeights b{reinterpret_cast<const void *>(lm.b), nullptr, DenseKind::bf16, lm.n, lm.r16};
  if (!a.valid() || !b.valid()) throw std::invalid_argument("lora_apply: A / B do not pack (n and k multiples of 16)");
  if (w4a16_pf_codes_only(q, x, lm.k, lm.k))  // (the prefill norms and the fused GLU under W4A8: their bf16 rows are stale)
    throw std::logic_error("lora_apply: an input written as codes only (w4a16_pf_a8_input / w4a16_pf_set_h_codes_only) has no bf16 values to read");
  sycl::event e;
  if (lora_fuse_on()) {  // 2 launches: mid (bf16) from A's epilogue, then B's epilogue accumulates into out
    if (m <= kMaxShape) {  // a decode step (rows 1..64): the dense GEMM
      e = dense_gemm_bf16_out(q, m, x, a, sc.mid_b16, ksplit);
      e = dense_gemm_accum(q, m, sc.mid_b16, b, out, lm.out_off, out_ld, lm.scale, 0);
    } else {  // a prefill chunk (many rows): the many-row GEMM
      PfOut mid{nullptr, sc.mid_b16, lm.r16};
      e = pf_dense(q, m, a, x, lm.k, mid);
      e = pf_dense_accum(q, m, b, sc.mid_b16, lm.r16, out, lm.out_off, out_ld, lm.scale);
    }
    return e;
  }
  if (m <= kMaxShape) {  // a decode step (rows 1..64): the dense GEMM
    e = dense_gemm(q, m, x, a, sc.mid_f32, ksplit);
    e = lora_f32_to_bf16(q, m, lm.r16, sc.mid_f32, sc.mid_b16);
    e = dense_gemm(q, m, sc.mid_b16, b, sc.delta, 0);
    e = lora_accum(q, m, lm.n, out_ld, sc.delta, out + lm.out_off, lm.scale);
  } else {  // a prefill chunk (many rows): the many-row GEMM
    PfOut mid{sc.mid_f32, nullptr, lm.r16};
    e = pf_dense(q, m, a, x, lm.k, mid);
    e = lora_f32_to_bf16(q, m, lm.r16, sc.mid_f32, sc.mid_b16);
    PfOut dl{sc.delta, nullptr, lm.n};
    e = pf_dense(q, m, b, sc.mid_b16, lm.r16, dl);
    e = lora_accum(q, m, lm.n, out_ld, sc.delta, out + lm.out_off, lm.scale);
  }
  return e;
}

}  // namespace xenithium::kernels
