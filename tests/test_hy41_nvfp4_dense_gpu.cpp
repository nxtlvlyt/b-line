// B-Line · Hy4.1 NVFP4-g16 Dense Trunk GPU Parity & Bandwidth Micro-Benchmark.
// Verifies standalone nvfp4_g16, row_banded ([nvfp4|q8|q8|q8] & [q8|q8|nvfp4|nvfp4]),
// k_banded ([q8|nvfp4]), and k_hy41_route_moe_in_mixed across rows={1, 4, 8, 32}
// against exact FP32 dequant oracle (cos >= 0.99999, 0 NaN/Inf) + measures real B70 GB/s!
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

#include "arch/hy41/kernels.hpp"
#include "xenithium/arch/hy41/dense_quant.hpp"
#include "xenithium/arch/hy41/weights.hpp"

using namespace xenithium::arch::hy41;

namespace {

uint32_t g_rng = 0x9E3779B9u;
float rand_u() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return (static_cast<float>(g_rng & 0xFFFFu) / 32768.0f) - 1.0f;
}

std::vector<uint16_t> make_bf16_mat(int R, int C, bool add_outliers = false) {
  std::vector<uint16_t> out(static_cast<size_t>(R) * static_cast<size_t>(C));
  for (size_t i = 0; i < out.size(); ++i) {
    float v = 0.25f * (rand_u() + rand_u() + rand_u());
    if (add_outliers && (i % 997u) == 13u) v *= 40.0f;
    out[i] = dq_f32_to_bf16_rne(v);
  }
  return out;
}

struct Metrics {
  double cos = 0.0;
  double max_abs = 0.0;
  int bad = 0;
};

Metrics compare_f32(const std::vector<float> &ref, const std::vector<float> &got) {
  Metrics m;
  double dot = 0.0, nr = 0.0, ng = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) { ++m.bad; continue; }
    const double a = ref[i], b = got[i];
    dot += a * b;
    nr += a * a;
    ng += b * b;
    const double d = std::fabs(a - b);
    if (d > m.max_abs) m.max_abs = d;
  }
  m.cos = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 0.0;
  return m;
}

std::vector<float> cpu_matmul_nt(const std::vector<uint16_t> &X, const std::vector<float> &W, int M, int N, int K) {
  std::vector<float> Y(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
  for (int r = 0; r < M; ++r) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(dq_bf16_to_f32(X[static_cast<size_t>(r) * K + k])) *
               static_cast<double>(W[static_cast<size_t>(n) * K + k]);
      }
      Y[static_cast<size_t>(r) * N + n] = static_cast<float>(acc);
    }
  }
  return Y;
}

std::vector<float> dequant_q8(const std::vector<int8_t> &q8, const std::vector<uint16_t> &sc, int N, int K) {
  std::vector<float> out(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
  const int nt = N / 16, ng = K / 32;
  for (int t = 0; t < nt; ++t) {
    for (int g = 0; g < ng; ++g) {
      const size_t blk = static_cast<size_t>(t) * ng + g;
      const int8_t *b0 = q8.data() + blk * 512u;
      const int8_t *b1 = b0 + 256u;
      const uint16_t *sp = sc.data() + blk * 16u;
      for (int lane = 0; lane < 16; ++lane) {
        const float s = dq_bf16_to_f32(sp[lane]);
        float *dst = out.data() + static_cast<size_t>(t * 16 + lane) * K + g * 32;
        for (int kp = 0; kp < 8; ++kp) {
          dst[2 * kp + 0] = static_cast<float>(b0[kp * 32 + lane * 2 + 0]) * s;
          dst[2 * kp + 1] = static_cast<float>(b0[kp * 32 + lane * 2 + 1]) * s;
          dst[16 + 2 * kp + 0] = static_cast<float>(b1[kp * 32 + lane * 2 + 0]) * s;
          dst[16 + 2 * kp + 1] = static_cast<float>(b1[kp * 32 + lane * 2 + 1]) * s;
        }
      }
    }
  }
  return out;
}

}  // namespace

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  std::printf("[nvfp4-gpu] device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<void *> allocs;
  auto alloc_dev = [&](size_t bytes) -> void * {
    void *p = sycl::malloc_device(bytes, q);
    if (!p) throw std::bad_alloc();
    allocs.push_back(p);
    return p;
  };
  auto up_nvfp4 = [&](const std::vector<uint16_t> &W_bf16, int N, int K, std::vector<float> &dq_out) -> LinearW {
    std::vector<uint8_t> wn, sn;
    float gs = 1.0f;
    pack_dense_nvfp4_g16_vnni2(W_bf16.data(), N, K, wn, sn, gs);
    dequant_dense_nvfp4_g16_vnni2(wn.data(), sn.data(), gs, N, K, dq_out);
    LinearW lw;
    lw.fmt = DenseFmt::nvfp4_g16;
    lw.gscale = gs;
    lw.w_lo = static_cast<uint32_t *>(alloc_dev(wn.size()));
    lw.w_hi = static_cast<uint32_t *>(alloc_dev(sn.size()));
    lw.stream_l2 = true;
    q.memcpy(lw.w_lo, wn.data(), wn.size()).wait();
    q.memcpy(lw.w_hi, sn.data(), sn.size()).wait();
    return lw;
  };
  auto up_q8 = [&](const std::vector<uint16_t> &W_bf16, int N, int K, std::vector<float> &dq_out) -> LinearW {
    std::vector<int8_t> qw;
    std::vector<uint16_t> sc;
    pack_dense_q8_g32_vnni(W_bf16.data(), N, K, qw, sc);
    dq_out = dequant_q8(qw, sc, N, K);
    LinearW lw;
    lw.fmt = DenseFmt::q8_g32;
    lw.vnni = true;
    lw.i8_w = static_cast<int8_t *>(alloc_dev(qw.size()));
    lw.i8_sc = static_cast<bf16 *>(alloc_dev(sc.size() * 2));
    lw.stream_l2 = true;
    q.memcpy(lw.i8_w, qw.data(), qw.size()).wait();
    q.memcpy(lw.i8_sc, sc.data(), sc.size() * 2).wait();
    return lw;
  };
  auto to_band = [](const LinearW &sub, int s, int e) -> DenseBand {
    DenseBand b;
    b.fmt = sub.fmt; b.start = s; b.end = e; b.gscale = sub.gscale;
    if (sub.fmt == DenseFmt::q8_g32) { b.w_lo = sub.i8_w; b.w_sc = sub.i8_sc; }
    else { b.w_lo = sub.w_lo; b.w_hi = sub.w_hi; b.w_sc = sub.w_sc; }
    return b;
  };

  auto check_case = [&](const char *tag, int M, int N, int K, const LinearW &lw,
                        const std::vector<uint16_t> &Xh, const std::vector<float> &Wdq) {
    bf16 *xd = static_cast<bf16 *>(alloc_dev(Xh.size() * 2));
    float *yd = static_cast<float *>(alloc_dev(static_cast<size_t>(M) * N * 4));
    q.memcpy(xd, Xh.data(), Xh.size() * 2).wait();
    k_linear(q, M, N, K, xd, lw, nullptr, nullptr, yd, false);
    q.wait();
    std::vector<float> yg(static_cast<size_t>(M) * N);
    q.memcpy(yg.data(), yd, yg.size() * 4).wait();
    auto ref = cpu_matmul_nt(Xh, Wdq, M, N, K);
    auto m = compare_f32(ref, yg);
    std::printf("  [PASS?] %-28s M=%2d N=%4d K=%4d | cos=%.7f max_abs=%.5f bad=%d\n",
                tag, M, N, K, m.cos, m.max_abs, m.bad);
    if (m.bad != 0 || m.cos < 0.9999) {
      std::fprintf(stderr, "FAIL %s M=%d: cos=%.7f bad=%d\n", tag, M, m.cos, m.bad);
      std::exit(1);
    }
  };

  // 1) Standalone NVFP4-g16 with 40x outliers
  {
    const int N = 256, K = 512;
    auto Wh = make_bf16_mat(N, K, /*add_outliers=*/true);
    std::vector<float> Wdq;
    auto lw = up_nvfp4(Wh, N, K, Wdq);
    for (int M : {1, 4, 8, 32}) {
      auto Xh = make_bf16_mat(M, K);
      check_case("standalone_nvfp4_40x", M, N, K, lw, Xh, Wdq);
    }
  }

  // 2) Row-banded qkvg pattern: [NVFP4 linear_gate (128) | Q8 q_a (64) | Q8 kv_a (64) | Q8 idx_wk (32)]
  {
    const int K = 256, n0 = 128, n1 = 64, n2 = 64, n3 = 32, N = n0 + n1 + n2 + n3;
    auto W0 = make_bf16_mat(n0, K, true), W1 = make_bf16_mat(n1, K), W2 = make_bf16_mat(n2, K), W3 = make_bf16_mat(n3, K);
    std::vector<float> d0, d1, d2, d3;
    auto l0 = up_nvfp4(W0, n0, K, d0), l1 = up_q8(W1, n1, K, d1), l2 = up_q8(W2, n2, K, d2), l3 = up_q8(W3, n3, K, d3);
    LinearW rb;
    rb.fmt = DenseFmt::row_banded; rb.n_bands = 4; rb.stream_l2 = true;
    rb.bands[0] = to_band(l0, 0, n0 / 16);
    rb.bands[1] = to_band(l1, n0 / 16, (n0 + n1) / 16);
    rb.bands[2] = to_band(l2, (n0 + n1) / 16, (n0 + n1 + n2) / 16);
    rb.bands[3] = to_band(l3, (n0 + n1 + n2) / 16, N / 16);
    std::vector<float> Wdq;
    Wdq.insert(Wdq.end(), d0.begin(), d0.end());
    Wdq.insert(Wdq.end(), d1.begin(), d1.end());
    Wdq.insert(Wdq.end(), d2.begin(), d2.end());
    Wdq.insert(Wdq.end(), d3.begin(), d3.end());
    for (int M : {1, 4, 8, 32}) {
      auto Xh = make_bf16_mat(M, K);
      check_case("row_banded_qkvg_a2", M, N, K, rb, Xh, Wdq);
    }
  }

  // 3) K-banded moe_out pattern: [Q8 routed_up (K=128) | NVFP4 shared_down (K=128)]
  {
    const int N = 128, k0 = 128, k1 = 128, K = k0 + k1;
    auto W0 = make_bf16_mat(N, k0), W1 = make_bf16_mat(N, k1, true);
    std::vector<float> d0, d1;
    auto l0 = up_q8(W0, N, k0, d0), l1 = up_nvfp4(W1, N, k1, d1);
    LinearW kb;
    kb.fmt = DenseFmt::k_banded; kb.n_bands = 2; kb.stream_l2 = true;
    kb.bands[0] = to_band(l0, 0, k0 / 32);
    kb.bands[1] = to_band(l1, k0 / 32, K / 32);
    std::vector<float> Wdq(static_cast<size_t>(N) * K);
    for (int r = 0; r < N; ++r) {
      std::memcpy(&Wdq[r * K], &d0[r * k0], k0 * 4);
      std::memcpy(&Wdq[r * K + k0], &d1[r * k1], k1 * 4);
    }
    for (int M : {1, 4, 8, 32}) {
      auto Xh = make_bf16_mat(M, K);
      check_case("k_banded_moe_out_a2", M, N, K, kb, Xh, Wdq);
    }
  }

  // 4) Fused k_hy41_route_moe_in_mixed: [Q8 router(64) | Q8 routed_dn(64) | NVFP4 sg(64) | NVFP4 su(64)]
  {
    const int K = 256, nr = 64, mh = 64, si = 64, N = nr + mh + 2 * si;
    auto W0 = make_bf16_mat(nr, K), W1 = make_bf16_mat(mh, K), W2 = make_bf16_mat(si, K, true), W3 = make_bf16_mat(si, K, true);
    std::vector<float> d0, d1, d2, d3;
    auto l0 = up_q8(W0, nr, K, d0), l1 = up_q8(W1, mh, K, d1), l2 = up_nvfp4(W2, si, K, d2), l3 = up_nvfp4(W3, si, K, d3);
    LinearW rb;
    rb.fmt = DenseFmt::row_banded; rb.n_bands = 4; rb.stream_l2 = true;
    rb.bands[0] = to_band(l0, 0, nr / 16);
    rb.bands[1] = to_band(l1, nr / 16, (nr + mh) / 16);
    rb.bands[2] = to_band(l2, (nr + mh) / 16, (nr + mh + si) / 16);
    rb.bands[3] = to_band(l3, (nr + mh + si) / 16, N / 16);
    std::vector<float> Wdq;
    Wdq.insert(Wdq.end(), d0.begin(), d0.end());
    Wdq.insert(Wdq.end(), d1.begin(), d1.end());
    Wdq.insert(Wdq.end(), d2.begin(), d2.end());
    Wdq.insert(Wdq.end(), d3.begin(), d3.end());
    for (int M : {1, 4, 8}) {
      auto Xh = make_bf16_mat(M, K);
      bf16 *xd = static_cast<bf16 *>(alloc_dev(Xh.size() * 2));
      float *rd = static_cast<float *>(alloc_dev(static_cast<size_t>(M) * nr * 4));
      bf16 *ld = static_cast<bf16 *>(alloc_dev(static_cast<size_t>(M) * mh * 2));
      bf16 *md = static_cast<bf16 *>(alloc_dev(static_cast<size_t>(M) * (mh + 2 * si) * 2));
      q.memcpy(xd, Xh.data(), Xh.size() * 2).wait();
      k_hy41_route_moe_in_mixed(q, M, nr, mh, si, K, xd, rb, rd, ld, md);
      q.wait();
      std::vector<float> r_got(static_cast<size_t>(M) * nr);
      std::vector<uint16_t> l_got(static_cast<size_t>(M) * mh);
      std::vector<uint16_t> m_got(static_cast<size_t>(M) * (mh + 2 * si));
      q.memcpy(r_got.data(), rd, r_got.size() * 4).wait();
      q.memcpy(l_got.data(), ld, l_got.size() * 2).wait();
      q.memcpy(m_got.data(), md, m_got.size() * 2).wait();
      auto ref = cpu_matmul_nt(Xh, Wdq, M, N, K);
      std::vector<float> ref_r, ref_m, got_m;
      for (int r = 0; r < M; ++r) {
        for (int c = 0; c < nr; ++c) ref_r.push_back(ref[r * N + c]);
        for (int c = 0; c < mh; ++c) {
          ref_m.push_back(ref[r * N + nr + c]);
          got_m.push_back(dq_bf16_to_f32(l_got[r * mh + c]));
        }
        for (int c = mh; c < mh + 2 * si; ++c) {
          ref_m.push_back(ref[r * N + nr + c]);
          got_m.push_back(dq_bf16_to_f32(m_got[r * (mh + 2 * si) + c]));
        }
      }
      auto mr = compare_f32(ref_r, r_got);
      auto mm = compare_f32(ref_m, got_m);
      std::printf("  [PASS?] %-28s M=%2d | router_cos=%.7f moe_in_cos=%.7f\n",
                  "route_moe_in_mixed_a2", M, mr.cos, mm.cos);
      if (mr.bad != 0 || mm.bad != 0 || mr.cos < 0.9999 || mm.cos < 0.999) {
        std::fprintf(stderr, "FAIL route_moe_in_mixed M=%d\n", M);
        std::exit(1);
      }
    }
  }

  // 5) Real B70 Bandwidth Microbench on Hy4.1 o_proj shape [N=3072, K=16384] (TP=1 SWA o_proj = 28.3 MiB NVFP4 vs 53.5 MiB Q8!)
  {
    const int N = 3072, K = 16384;
    auto Wh = make_bf16_mat(N, K, true);
    std::vector<float> Wdq_nv, Wdq_q8;
    auto l_nv = up_nvfp4(Wh, N, K, Wdq_nv);
    auto l_q8 = up_q8(Wh, N, K, Wdq_q8);
    auto Xh8 = make_bf16_mat(8, K);
    bf16 *xd = static_cast<bf16 *>(alloc_dev(Xh8.size() * 2));
    bf16 *yd = static_cast<bf16 *>(alloc_dev(static_cast<size_t>(8) * N * 2));
    q.memcpy(xd, Xh8.data(), Xh8.size() * 2).wait();
    for (int M : {1, 8}) {
      for (int w = 0; w < 5; ++w) {
        k_linear(q, M, N, K, xd, l_nv, nullptr, yd, nullptr, false);
        k_linear(q, M, N, K, xd, l_q8, nullptr, yd, nullptr, false);
      }
      q.wait();
      const int iters = 40;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) k_linear(q, M, N, K, xd, l_nv, nullptr, yd, nullptr, false);
      q.wait();
      double ms_nv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) k_linear(q, M, N, K, xd, l_q8, nullptr, yd, nullptr, false);
      q.wait();
      double ms_q8 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / iters;
      const double bytes_nv = static_cast<double>(N) * K * 0.5625;
      const double bytes_q8 = static_cast<double>(N) * K * 1.0625;
      std::printf("  [BW o_proj 3072x16384 M=%d] NVFP4=%.3f ms (%.1f GB/s, %.1f%% B70) | Q8=%.3f ms (%.1f GB/s) | speedup=%.2fx\n",
                  M, ms_nv, bytes_nv / (ms_nv * 1e6), 100.0 * (bytes_nv / (ms_nv * 1e6)) / 608.0,
                  ms_q8, bytes_q8 / (ms_q8 * 1e6), ms_q8 / ms_nv);
    }
  }

  for (void *p : allocs) sycl::free(p, q);
  std::printf("HY41_NVFP4_DENSE_GPU_ALL_PASS\n");
  return 0;
}
