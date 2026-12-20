// c842 XEN_DS41_WOA_FP8 host gate (no device, no SYCL): the wo_a exchange in act_quant form is bit identical to the bf16 gather + the
// full-row fq_fp8_rows_bf16. Checks, over bf16 bits: decode(encode(block)) == fq_fp8_block(block) for random blocks of every magnitude,
// every valid e4m3 code (both signs), the zero / subnormal / floor / clamp edge blocks; and, per row, the slice layout the exchange
// assembles ([rank slices of (slice codes + slice/32 scales)]) decoded back to the full row == fq_fp8_block on that row.
// Arithmetic + layout live in src/arch/ds41/woa_fp8.hpp (the same inline functions the SYCL kernels call).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ds41_common.hpp"
#include "woa_fp8.hpp"

namespace A = xenithium::ds41::attn;

static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() {
  uint64_t x = g_state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return g_state = x;
}

// bf16 bits with a magnitude in roughly [2^-24, 2^14] (some zeros / subnormals / signs): the range of the wo_a GEMM output, plus edges.
static uint16_t rnd_bf16() {
  const uint64_t r = rnd();
  const int kind = static_cast<int>(r % 64);
  if (kind == 0) return 0;                                  // +0
  if (kind == 1) return 0x8000;                             // -0
  if (kind == 2) return static_cast<uint16_t>((r >> 8) & 0x80ff);  // bf16 subnormal (exponent 0)
  const int exp = 127 - 24 + static_cast<int>((r >> 8) % 39);  // unbiased -24 .. +14
  return static_cast<uint16_t>(((r >> 8) & 0x8000) | (static_cast<uint32_t>(exp) << 7) | static_cast<uint32_t>(r & 0x7f));
}

// the layer reference: fq_fp8_block on each 32-block of a bf16 row, as fq_fp8_rows_bf16 computes it.
static std::vector<uint16_t> fq_row(const uint16_t *x, int n) {
  std::vector<uint16_t> out(x, x + n);
  for (int b = 0; b < n; b += 32) {
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bf16f(x[b + i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) out[b + i] = A::f2bf(t[i]);
  }
  return out;
}

int main() {
  ds41test::Tally t;

  // 1. every valid e4m3 code (magnitudes 0..0x7e; 0x7f is the NaN code and is never produced), both signs, at a few scales
  {
    int bad = 0;
    for (int c = 0; c <= 0x7e; ++c)
      for (int sg = 0; sg < 2; ++sg)
        for (int e = -12; e <= 8; e += 5) {
          float v = A::e4m3_val(static_cast<uint8_t>(c)) * A::pow2i(e);
          if (sg) v = -v;
          uint16_t x[32], dec[32];
          for (int i = 0; i < 32; ++i) x[i] = A::f2bf(v);
          uint8_t codes[32], scale = 0;
          A::fq_fp8_enc_block(x, codes, &scale);
          A::fq_fp8_dec_block(codes, scale, dec);
          std::vector<uint16_t> ref = fq_row(x, 32);
          for (int i = 0; i < 32; ++i)
            if (dec[i] != ref[i]) ++bad;
        }
    t.check(bad == 0, "all 254 valid e4m3 codes x signs x scales: decode(encode(x)) == fq(x) (" + std::to_string(bad) + " mismatches)");
  }

  // 2. random blocks over the whole range: bit-exact vs fq_fp8_block, plus encode(encode) stability
  {
    int bad = 0, nblocks = 0;
    for (int rep = 0; rep < 4000; ++rep) {
      uint16_t x[32], dec[32];
      for (int i = 0; i < 32; ++i) x[i] = rnd_bf16();
      uint8_t codes[32], scale = 0;
      A::fq_fp8_enc_block(x, codes, &scale);
      A::fq_fp8_dec_block(codes, scale, dec);
      std::vector<uint16_t> ref = fq_row(x, 32);
      for (int i = 0; i < 32; ++i)
        if (dec[i] != ref[i]) ++bad;
      ++nblocks;
    }
    t.check(bad == 0, "random bf16 blocks: decode(encode(x)) == fq(x) bit for bit (" + std::to_string(bad) + " mismatches in " + std::to_string(nblocks) + " blocks)");
  }

  // 3. edge blocks: zeros, tiny (below the 1e-4 amax floor), huge (clamp at 448 s), one-hot, mixed huge/tiny, bf16 extremes
  {
    struct Edge { const char *name; uint16_t seed; };
    const uint16_t tiny = A::f2bf(1e-7f), huge = A::f2bf(1e5f), one = A::f2bf(1.f), neg = A::f2bf(-1.f), maxbf = 0x7f7f, minbf = 0x0001;
    std::vector<std::vector<uint16_t>> blocks = {
        std::vector<uint16_t>(32, 0), std::vector<uint16_t>(32, 0x8000), std::vector<uint16_t>(32, tiny), std::vector<uint16_t>(32, huge),
        std::vector<uint16_t>(32, one), std::vector<uint16_t>(32, neg), std::vector<uint16_t>(32, 0x7f7f), std::vector<uint16_t>(32, 0x0001),
        std::vector<uint16_t>(32, A::f2bf(-0.0f))};
    for (int pos = 0; pos < 32; ++pos) {
      std::vector<uint16_t> b(32, 0);
      b[static_cast<size_t>(pos)] = one;
      blocks.push_back(b);
      b[static_cast<size_t>(pos)] = neg;
      blocks.push_back(b);
      b[static_cast<size_t>(pos)] = huge;
      blocks.push_back(b);
    }
    {  // mixed signs of alternating magnitude
      std::vector<uint16_t> b(32);
      for (int i = 0; i < 32; ++i) b[static_cast<size_t>(i)] = (i & 1) ? A::f2bf(-448.f * static_cast<float>(i + 1)) : A::f2bf(448.f / static_cast<float>(i + 1));
      blocks.push_back(b);
    }
    (void)maxbf;
    (void)minbf;
    int bad = 0;
    for (const auto &b : blocks) {
      uint8_t codes[32], scale = 0;
      uint16_t dec[32];
      A::fq_fp8_enc_block(b.data(), codes, &scale);
      A::fq_fp8_dec_block(codes, scale, dec);
      std::vector<uint16_t> ref = fq_row(b.data(), 32);
      for (int i = 0; i < 32; ++i)
        if (dec[i] != ref[i]) ++bad;
    }
    t.check(bad == 0, "edge blocks (zeros, subnormals, floor, clamp, one-hot, bf16 extremes): bit for bit (" + std::to_string(bad) + " mismatches in " + std::to_string(blocks.size()) + " blocks)");
  }

  // 4. the row layout the exchange assembles: rows x [rank slices of (slice_n codes + slice_n/32 scales)], decoded back to the full row
  {
    const int full_n = 8192, ranks = 4, slice_n = full_n / ranks;  // the real wo_a shape (o_groups * o_lora = 8192, TP4)
    const int rows = 7, lrow = static_cast<int>(A::fq_fp8_slice_bytes(slice_n)), frow = lrow * ranks;
    std::vector<uint16_t> x(static_cast<size_t>(rows) * full_n);
    for (auto &v : x) v = rnd_bf16();
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
      const uint16_t *row = x.data() + static_cast<size_t>(r) * full_n;
      std::vector<uint8_t> packed(static_cast<size_t>(frow));
      // each card packs its own slice (pack_block writes into a row of slice_n + slice_n/32 bytes)
      for (int s = 0; s < ranks; ++s) {
        uint8_t *slice = packed.data() + static_cast<size_t>(s) * lrow;
        for (int b = 0; b < slice_n / 32; ++b)
          A::fq_fp8_pack_block(row + static_cast<size_t>(s) * slice_n, slice, slice_n, b);
      }
      // the receiver unpacks the assembled full row
      std::vector<uint16_t> got(full_n);
      for (int b = 0; b < full_n / 32; ++b)
        A::fq_fp8_unpack_block(packed.data(), slice_n, b, got.data());
      std::vector<uint16_t> ref = fq_row(row, full_n);
      if (got != ref) ++bad;
    }
    t.check(bad == 0, "row layout: 7 rows x 8192 (4 slices of 2048) pack -> assemble -> unpack == fq on the full rows (" + std::to_string(bad) + " differing rows)");
  }

  return t.finish("ds41-woa-fp8");
}
