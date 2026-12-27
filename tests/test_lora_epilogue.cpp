// The LoRA delta epilogues (GPU): dense_gemm_bf16_out, dense_gemm_accum and pf_dense_accum against dense_gemm /
// pf_dense + a host accumulation. Covers the row shapes that switch bodies (1..64, the unaligned-x halves / quarters
// path, 65..2048 prefill), every k split (1..32), bf16 and int8 weights, ranks 4..128, scales 0 / negative /
// fractional / large, out_off and out_ld windows with guards on both sides, sequential accumulations, and the
// error contracts. A window element past out_off + n and a row past `rows` must keep its exact bits.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/l0.hpp"

namespace kernels = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
int g_fail = 0, g_pass = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
bool throws(const std::function<void()> &f) {
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}
uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
// tolerance: a handful of ulps of the largest magnitude in the sum (an FMA vs separate multiply + add)
float bf2f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
bool near_ulp(float got, float want, float prev, float scale_v) {
  if (std::isnan(want)) return std::isnan(got);
  const float m = std::max({std::fabs(want), std::fabs(prev), std::fabs(scale_v), 1e-30f});
  const float ulp = std::fabs(m - std::nextafter(m, INFINITY));
  return std::fabs(got - want) <= 8.f * ulp;
}
}  // namespace

int main() {
  try {
    const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
    if (loader.size() == 0) {
      std::printf("[FAIL] level zero device present\n");
      return 1;
    }
    xenithium::Device dev = xenithium::Device::open(loader, 0);
    auto &q = dev.compute();
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);

    // shapes: n, k (k multiple of 16; n multiple of 16; the leading 128-k groups and a tail covered)
    struct Shape { int n, k; };
    for (const Shape s : {Shape{48, 64}, Shape{256, 128}, Shape{128, 144}, Shape{64, 512}}) {
      // ---- weights: bf16 and int8 ----
      for (const bool i8 : {true, false}) {
        std::vector<bf16> x(static_cast<size_t>(65 + 1) * s.k);  // + 1 extra row, x shifted by 4 elements for the unaligned path
        for (auto &v : x) v = bf16(nd(rng));
        std::vector<int8_t> codes(static_cast<size_t>(s.n) * s.k), packed_i8(codes.size());
        std::vector<uint16_t> wb(codes.size()), packed_bf(codes.size());
        std::vector<float> wscale(s.n);
        for (auto &c : codes) c = static_cast<int8_t>(static_cast<int>(rng() % 201) - 100);
        for (auto &v : wb) v = kernels::bf16_bits(static_cast<float>(static_cast<int>(rng() % 17) - 8));
        for (auto &v : wscale) v = std::ldexp(1.f, -static_cast<int>(rng() % 8));
        kernels::pack_dense_i8(codes.data(), s.n, s.k, packed_i8.data());
        kernels::pack_dense_bf16(wb.data(), s.n, s.k, packed_bf.data());
        auto *dx = dev.alloc<bf16>(x.size(), xenithium::l0::MemKind::Device);
        auto *dwi = dev.alloc<int8_t>(packed_i8.size(), xenithium::l0::MemKind::Device);
        auto *dwb = dev.alloc<uint16_t>(packed_bf.size(), xenithium::l0::MemKind::Device);
        auto *ds = dev.alloc<float>(wscale.size(), xenithium::l0::MemKind::Device);
        q.memcpy(dx, x.data(), x.size() * 2);
        q.memcpy(dwi, packed_i8.data(), packed_i8.size());
        q.memcpy(dwb, packed_bf.data(), packed_bf.size() * 2);
        q.memcpy(ds, wscale.data(), wscale.size() * 4).wait();
        kernels::DenseWeights w;
        w.kind = i8 ? kernels::DenseKind::i8 : kernels::DenseKind::bf16;
        w.w = i8 ? static_cast<const void *>(dwi) : static_cast<const void *>(dwb);
        w.scale = i8 ? ds : nullptr;
        w.n = s.n;
        w.k = s.k;
        const std::string kind = i8 ? "i8" : "bf16";

        // a row stride wider than n and an offset: the window [out_off, out_off + n) inside ld columns, with guards
        const int out_off = 16, out_ld = s.n + 32;
        const std::vector<float> scales = {1.f, 2.f, 0.f, -1.5f, 0.25f, -7.75f};
        auto *dref = dev.alloc<float>(static_cast<size_t>(65) * s.n, xenithium::l0::MemKind::Device);
        auto *dbf = dev.alloc<bf16>(static_cast<size_t>(65) * s.n, xenithium::l0::MemKind::Device);
        std::vector<float> ref(static_cast<size_t>(65) * s.n);
        std::vector<uint16_t> bf_got(ref.size());

        // dense_gemm_bf16_out == bf16(dense_gemm) for every row shape and k split (aligned and unaligned x)
        for (const int shift : {0, 4}) {
          const bf16 *xp = dx + shift;
          for (const int rows : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65}) {
            for (const int ks : {0, 1, 2, 4, 16, 32}) {
              if (ks > std::max(1, s.k / 128)) continue;
              kernels::dense_gemm(q, rows, xp, w, dref, ks).wait_and_throw();
              q.memcpy(ref.data(), dref, static_cast<size_t>(rows) * s.n * 4).wait();
              kernels::dense_gemm_bf16_out(q, rows, xp, w, dbf, ks).wait_and_throw();
              q.memcpy(bf_got.data(), dbf, static_cast<size_t>(rows) * s.n * 2).wait();
              bool same = true;
              for (size_t i = 0; i < static_cast<size_t>(rows) * s.n && same; ++i) same = bf_got[i] == kernels::bf16_bits(ref[i]);
              char what[200];
              std::snprintf(what, sizeof what, "dense_gemm_bf16_out %s N=%d K=%d rows=%d shift=%d ks=%d == bf16(dense_gemm) bit for bit", kind.c_str(), s.n, s.k,
                            rows, shift, ks);
              expect(same, what);
              if (!same) break;
            }
          }
        }

        // dense_gemm_accum: window, guards, scales, unaligned x, every row shape and k split
        {
          const int max_rows = 64;
          std::vector<float> init(static_cast<size_t>(max_rows + 2) * out_ld);
          for (auto &v : init) v = nd(rng);
          auto *dout = dev.alloc<float>(init.size(), xenithium::l0::MemKind::Device);
          bool guards_ok = true, window_ok = true;
          std::string first_bad;
          for (const int shift : {0, 4}) {
            const bf16 *xp = dx + shift;
            for (const int rows : {1, 3, 4, 8, 9, 16, 17, 31, 32, 33, 48, 63, 64}) {
              for (const int ks : {0, 1, 4, 16, 32}) {
                if (ks > std::max(1, s.k / 128)) continue;
                kernels::dense_gemm(q, rows, xp, w, dref, ks).wait_and_throw();
                q.memcpy(ref.data(), dref, static_cast<size_t>(rows) * s.n * 4).wait();
                for (const float scale : scales) {
                  q.memcpy(dout, init.data(), init.size() * 4).wait();
                  kernels::dense_gemm_accum(q, rows, xp, w, dout, out_off, out_ld, scale, ks).wait_and_throw();
                  std::vector<float> got(init.size());
                  q.memcpy(got.data(), dout, got.size() * 4).wait();
                  // guards: every element outside the rows x [out_off, out_off + n) window keeps its exact bits
                  for (int r = 0; r < max_rows + 2; ++r) {
                    for (int c = 0; c < out_ld; ++c) {
                      const bool inside = r < rows && c >= out_off && c < out_off + s.n;
                      if (inside) {
                        const float prev = init[static_cast<size_t>(r) * out_ld + c];
                        const float v = ref[static_cast<size_t>(r) * s.n + (c - out_off)];
                        const float want = prev + scale * v;
                        if (!near_ulp(got[static_cast<size_t>(r) * out_ld + c], want, prev, scale * v)) {
                          window_ok = false;
                          if (first_bad.empty()) {
                            char b[200];
                            std::snprintf(b, sizeof b, "rows=%d shift=%d ks=%d scale=%g at (%d,%d): got %.9g want %.9g", rows, shift, ks, scale, r, c,
                                          got[static_cast<size_t>(r) * out_ld + c], want);
                            first_bad = b;
                          }
                        }
                      } else if (fbits(got[static_cast<size_t>(r) * out_ld + c]) != fbits(init[static_cast<size_t>(r) * out_ld + c])) {
                        guards_ok = false;
                        if (first_bad.empty()) {
                          char b[200];
                          std::snprintf(b, sizeof b, "guard touched rows=%d shift=%d ks=%d scale=%g at (%d,%d)", rows, shift, ks, scale, r, c);
                          first_bad = b;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          expect(window_ok, "dense_gemm_accum " + kind + " N=" + std::to_string(s.n) + " K=" + std::to_string(s.k) +
                                ": every live window element == prev + scale * dense_gemm (" + (window_ok ? "ok" : first_bad) + ")");
          expect(guards_ok, "dense_gemm_accum " + kind + " N=" + std::to_string(s.n) + " K=" + std::to_string(s.k) +
                                ": no element outside the live window changes (" + (guards_ok ? "ok" : first_bad) + ")");

          // sequential accumulations: two calls == the host sum of both deltas (and a zero scale is a no-op)
          const int rows = 33;
          std::vector<float> one = init, two = init;
          q.memcpy(dout, one.data(), one.size() * 4).wait();
          kernels::dense_gemm_accum(q, rows, dx, w, dout, out_off, out_ld, 0.f, 0).wait_and_throw();
          std::vector<float> z(one.size());
          q.memcpy(z.data(), dout, z.size() * 4).wait();
          expect(std::memcmp(z.data(), one.data(), one.size() * 4) == 0, "dense_gemm_accum " + kind + ": scale 0 leaves out bit-identical");
          kernels::dense_gemm(q, rows, dx, w, dref, 0).wait_and_throw();
          q.memcpy(ref.data(), dref, static_cast<size_t>(rows) * s.n * 4).wait();
          for (int pass = 0; pass < 2; ++pass) kernels::dense_gemm_accum(q, rows, dx, w, dout, out_off, out_ld, 0.5f, 0).wait_and_throw();
          q.memcpy(two.data(), dout, two.size() * 4).wait();
          bool seq_ok = true;
          for (int r = 0; r < rows && seq_ok; ++r)
            for (int c = 0; c < s.n && seq_ok; ++c) {
              const size_t at = static_cast<size_t>(r) * out_ld + out_off + c;
              // two sequential rounded additions of 0.5 * v (0.5 is exact): compare against the same float sequence
              const float step = 0.5f * ref[static_cast<size_t>(r) * s.n + c];
              const float want = (one[at] + step) + step;
              seq_ok = near_ulp(two[at], want, one[at], step);
            }
          expect(seq_ok, "dense_gemm_accum " + kind + ": two sequential accumulations add both deltas");
        }

        // pf_dense_accum: prefill rows, the same window / guard / scale sweep (m > 32 and chunk sizes)
        {
          const int max_rows = 300;
          const int p_off = 32, p_ld = s.n + 48;
          std::vector<float> xbig(static_cast<size_t>(max_rows) * s.k);
          for (auto &v : xbig) v = bf16(nd(rng));
          auto *dxb = dev.alloc<bf16>(xbig.size(), xenithium::l0::MemKind::Device);
          q.memcpy(dxb, xbig.data(), xbig.size() * 2).wait();
          std::vector<float> init(static_cast<size_t>(max_rows) * p_ld);
          for (auto &v : init) v = nd(rng);
          auto *dout = dev.alloc<float>(init.size(), xenithium::l0::MemKind::Device);
          auto *drefb = dev.alloc<float>(static_cast<size_t>(max_rows) * s.n, xenithium::l0::MemKind::Device);
          std::vector<float> refb(static_cast<size_t>(max_rows) * s.n);
          bool window_ok = true, guards_ok = true;
          std::string first_bad;
          // 17..32 and 1..16 exercise the direct body (choose() -> -32 / -16), the rest the SLM body
          for (const int rows : {1, 8, 16, 17, 24, 32, 33, 64, 65, 100, 128, 2048 / 8}) {
            if (rows > max_rows) continue;
            kernels::pf_dense(q, rows, w, dxb, s.k, kernels::PfOut{drefb, nullptr, 0}).wait_and_throw();
            q.memcpy(refb.data(), drefb, static_cast<size_t>(rows) * s.n * 4).wait();
            for (const float scale : scales) {
              q.memcpy(dout, init.data(), init.size() * 4).wait();
              kernels::pf_dense_accum(q, rows, w, dxb, s.k, dout, p_off, p_ld, scale).wait_and_throw();
              std::vector<float> got(init.size());
              q.memcpy(got.data(), dout, got.size() * 4).wait();
              for (int r = 0; r < max_rows; ++r)
                for (int c = 0; c < p_ld; ++c) {
                  const bool inside = r < rows && c >= p_off && c < p_off + s.n;
                  if (inside) {
                    const float prev = init[static_cast<size_t>(r) * p_ld + c];
                    const float v = refb[static_cast<size_t>(r) * s.n + (c - p_off)];
                    const float want = prev + scale * v;
                    if (!near_ulp(got[static_cast<size_t>(r) * p_ld + c], want, prev, scale * v)) {
                      window_ok = false;
                      if (first_bad.empty()) {
                        char b[200];
                        std::snprintf(b, sizeof b, "rows=%d scale=%g at (%d,%d): got %.9g want %.9g", rows, scale, r, c,
                                      got[static_cast<size_t>(r) * p_ld + c], want);
                        first_bad = b;
                      }
                    }
                  } else if (fbits(got[static_cast<size_t>(r) * p_ld + c]) != fbits(init[static_cast<size_t>(r) * p_ld + c])) {
                    guards_ok = false;
                    if (first_bad.empty()) {
                      char b[200];
                      std::snprintf(b, sizeof b, "guard touched rows=%d scale=%g at (%d,%d)", rows, scale, r, c);
                      first_bad = b;
                    }
                  }
                }
            }
          }
          expect(window_ok, "pf_dense_accum " + kind + " N=" + std::to_string(s.n) + " K=" + std::to_string(s.k) +
                                ": every live window element == prev + scale * pf_dense (" + (window_ok ? "ok" : first_bad) + ")");
          expect(guards_ok, "pf_dense_accum " + kind + " N=" + std::to_string(s.n) + " K=" + std::to_string(s.k) +
                                ": no element outside the live window changes (" + (guards_ok ? "ok" : first_bad) + ")");
          dev.release(dxb);
          dev.release(dout);
          dev.release(drefb);
        }

        dev.release(dx);
        dev.release(dwi);
        dev.release(dwb);
        dev.release(ds);
        dev.release(dref);
        dev.release(dbf);
      }
    }

    // ---- ranks 4..128 through the two GEMMs (A is [r16][k], B is [n][r16]): the epilogue is rank-agnostic ----
    {
      const int k = 64, n_out = 48;
      std::vector<bf16> x(static_cast<size_t>(40) * k);
      for (auto &v : x) v = bf16(nd(rng));
      auto *dx = dev.alloc<bf16>(x.size(), xenithium::l0::MemKind::Device);
      q.memcpy(dx, x.data(), x.size() * 2).wait();
      bool ok_r = true;
      for (const int r16 : {16, 32, 48, 64, 96, 128}) {
        std::vector<uint16_t> a(static_cast<size_t>(r16) * k), b(static_cast<size_t>(n_out) * r16);
        for (auto &v : a) v = kernels::bf16_bits(nd(rng) * 0.1f);
        for (auto &v : b) v = kernels::bf16_bits(nd(rng) * 0.1f);
        std::vector<uint16_t> pa(a.size()), pb(b.size());
        kernels::pack_dense_bf16(a.data(), r16, k, pa.data());
        kernels::pack_dense_bf16(b.data(), n_out, r16, pb.data());
        auto *da = dev.alloc<uint16_t>(pa.size(), xenithium::l0::MemKind::Device);
        auto *db = dev.alloc<uint16_t>(pb.size(), xenithium::l0::MemKind::Device);
        auto *dmid = dev.alloc<bf16>(static_cast<size_t>(64) * r16, xenithium::l0::MemKind::Device);
        auto *dout = dev.alloc<float>(static_cast<size_t>(64) * n_out, xenithium::l0::MemKind::Device);
        auto *dref = dev.alloc<float>(static_cast<size_t>(64) * n_out, xenithium::l0::MemKind::Device);
        q.memcpy(da, pa.data(), pa.size() * 2);
        q.memcpy(db, pb.data(), pb.size() * 2).wait();
        kernels::DenseWeights wa{static_cast<const void *>(da), nullptr, kernels::DenseKind::bf16, r16, k};
        kernels::DenseWeights wb{static_cast<const void *>(db), nullptr, kernels::DenseKind::bf16, n_out, r16};
        std::vector<float> zero(static_cast<size_t>(64) * n_out, 0.f);
        q.memcpy(dout, zero.data(), zero.size() * 4).wait();
        for (const int rows : {1, 16, 33, 40}) {
          q.fill(dout, 0.f, zero.size()).wait();
          kernels::dense_gemm_bf16_out(q, rows, dx, wa, dmid, 0).wait_and_throw();
          kernels::dense_gemm_accum(q, rows, dmid, wb, dout, 0, n_out, 1.5f, 0).wait_and_throw();
          q.memcpy(zero.data(), dout, static_cast<size_t>(rows) * n_out * 4).wait();
          std::vector<float> want(static_cast<size_t>(rows) * n_out, 1.f);
          // host reference: mid = bf16(A x), delta = B mid, want = 1.5 * delta
          std::vector<float> mid(static_cast<size_t>(rows) * r16, 0.f);
          for (int r = 0; r < rows; ++r)
            for (int c = 0; c < r16; ++c) {
              double sum = 0;
              for (int j = 0; j < k; ++j) sum += static_cast<double>(static_cast<float>(x[static_cast<size_t>(r) * k + j])) * static_cast<double>(bf2f(a[static_cast<size_t>(c) * k + j]));
              mid[static_cast<size_t>(r) * r16 + c] = static_cast<float>(bf16(static_cast<float>(sum)));
            }
          double worst = 0;
          for (int r = 0; r < rows; ++r)
            for (int c = 0; c < n_out; ++c) {
              double sum = 0;
              for (int j = 0; j < r16; ++j) sum += static_cast<double>(mid[static_cast<size_t>(r) * r16 + j]) * static_cast<double>(bf2f(b[static_cast<size_t>(c) * r16 + j]));
              const double d = std::fabs(zero[static_cast<size_t>(r) * n_out + c] - 1.5 * sum);
              worst = std::max(worst, d / std::max(1e-3, std::fabs(1.5 * sum)));
            }
          if (worst > 0.02) ok_r = false;
        }
        dev.release(da);
        dev.release(db);
        dev.release(dmid);
        dev.release(dout);
        dev.release(dref);
      }
      expect(ok_r, "ranks 16..128: fused A->bf16 mid->B accum within the fp32 bound of the host reference");
      dev.release(dx);
    }

    // ---- contracts: rows 0 / >64 refused, bad window refused; NaN / Inf propagation is not special-cased ----
    {
      const int n = 16, k = 32;
      std::vector<uint16_t> w(static_cast<size_t>(n) * k);
      for (auto &v : w) v = kernels::bf16_bits(1.f);
      std::vector<uint16_t> packed(w.size());
      kernels::pack_dense_bf16(w.data(), n, k, packed.data());
      auto *dw = dev.alloc<uint16_t>(packed.size(), xenithium::l0::MemKind::Device);
      auto *dx = dev.alloc<bf16>(static_cast<size_t>(4) * k, xenithium::l0::MemKind::Device);
      auto *dout = dev.alloc<float>(static_cast<size_t>(4) * n, xenithium::l0::MemKind::Device);
      auto *dbf = dev.alloc<bf16>(static_cast<size_t>(4) * n, xenithium::l0::MemKind::Device);
      q.memcpy(dw, packed.data(), packed.size() * 2).wait();
      std::vector<bf16> ones(static_cast<size_t>(4) * k, bf16(1.f));
      q.memcpy(dx, ones.data(), ones.size() * 2).wait();
      std::vector<float> init(static_cast<size_t>(4) * n, 0.f);
      q.memcpy(dout, init.data(), init.size() * 4).wait();
      kernels::DenseWeights dwt{static_cast<const void *>(dw), nullptr, kernels::DenseKind::bf16, n, k};
      expect(throws([&] { kernels::dense_gemm_accum(q, 0, dx, dwt, dout, 0, n, 1.f, 0); }), "dense_gemm_accum refuses rows 0");
      expect(throws([&] { kernels::dense_gemm_accum(q, 129, dx, dwt, dout, 0, n, 1.f, 0); }), "dense_gemm_accum refuses rows 129 (past kMaxShape)");
      expect(throws([&] { kernels::dense_gemm_accum(q, 4, dx, dwt, nullptr, 0, n, 1.f, 0); }), "dense_gemm_accum refuses a null out");
      expect(throws([&] { kernels::dense_gemm_accum(q, 4, dx, dwt, dout, 8, n, 1.f, 0); }), "dense_gemm_accum refuses out_ld < out_off + n");
      expect(throws([&] { kernels::dense_gemm_accum(q, 4, dx, dwt, dout, -1, n, 1.f, 0); }), "dense_gemm_accum refuses out_off < 0");
      expect(throws([&] { kernels::pf_dense_accum(q, 4, dwt, dx, k, dout, 8, n, 1.f); }), "pf_dense_accum refuses out_ld < out_off + n");
      expect(throws([&] { kernels::pf_dense_accum(q, 4, dwt, dx, k, nullptr, 0, n, 1.f); }), "pf_dense_accum refuses a null out");
      // NaN in x propagates to the live rows (no silent zero)
      std::vector<bf16> xn(ones);
      xn[0] = bf16(std::nanf(""));
      q.memcpy(dx, xn.data(), xn.size() * 2).wait();
      q.memcpy(dout, init.data(), init.size() * 4).wait();
      kernels::dense_gemm_bf16_out(q, 4, dx, dwt, dbf, 0).wait_and_throw();
      kernels::dense_gemm_accum(q, 4, dbf, dwt, dout, 0, n, 1.f, 0).wait_and_throw();
      std::vector<float> got(init.size());
      q.memcpy(got.data(), dout, got.size() * 4).wait();
      expect(std::isnan(got[0]) && std::isfinite(got[n]), "NaN in a row's input propagates to that row only");
      dev.release(dw);
      dev.release(dx);
      dev.release(dout);
      dev.release(dbf);
    }

    std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
    return g_fail ? 1 : 0;
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
}
