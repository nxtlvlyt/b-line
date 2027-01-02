// Xenithium · native ESIMD XMX QAT g256 decode GEMM (m <= 32, 128 GRF).
// Computes out[m, n] = (aq[m, k] * sa[m, ng]) @ (w_ba_s4[n, k/2]^T * s256[ng, n]) + rs_bf16[m, ng_pad] @ corr_bf16[ng_pad, n]
// in a single launch, reading oneDNN's existing [n][k/2] s4 weight buffer directly via Xe2 transposed 2D block loads
// (load_2d<uint32_t, 8, 16, 1, true>) with zero extra VRAM, zero weight shuffling, and zero separate corr launch.
#include "xenithium/kernels/gemm/onednn_pf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/rt/card.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kTileW = 16;
constexpr int kGroup = 256;

constexpr int qat_rows_of(int live) {
  return live <= 1 ? 1 : live <= 2 ? 2 : live <= 4 ? 4 : live <= 8 ? 8 : live <= 16 ? 16 : live <= 24 ? 24 : 32;
}

template <int KS, int R, bool WITH_CORR>
class QatG256RowsK;

template <int KS, int R, bool WITH_CORR>
sycl::event launch_qat_rows(sycl::queue &q, int live, int n, int k, const int8_t *aq, const float *sa,
                            const bf16 *rs_bf16, const uint8_t *w_ba_s4, const sycl::half *s256,
                            const bf16 *corr_bf16, float *out, int ldc) {
  static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16 || R == 24 || R == 32);
  constexpr int kAcc = R * kTileW;
  constexpr int NC = (R + 7) / 8;
  constexpr int RC = R >= 8 ? 8 : R;
  // Always keep work-group size >= 8..16 threads so Xe2 does not hit the hardware work-group-per-core cap when KS == 1 or 2,
  // while keeping SLM <= 16 KB per work-group even at R == 32.
  constexpr int kWg = (R <= 16) ? 16 : 8;
  constexpr int kTw = kWg / KS;
  static_assert(kWg % KS == 0 && kTw >= 1);

  const int ntiles = n / kTileW;
  const int wgs = (ntiles + kTw - 1) / kTw;
  const int ng = k / kGroup;
  const int ng_pad = (ng + 15) & ~15;
  const auto *w32 = reinterpret_cast<const uint32_t *>(w_ba_s4);
  const auto *a8 = reinterpret_cast<const uint8_t *>(aq);
  const auto *a32 = reinterpret_cast<const uint32_t *>(aq);
  const uint32_t w_pitch = static_cast<uint32_t>(k / 2 - 1);
  const uint32_t w_height = static_cast<uint32_t>(n - 1);
  const uint32_t a_pitch = static_cast<uint32_t>(k - 1);
  const uint32_t a_height = static_cast<uint32_t>(live - 1);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<QatG256RowsK<KS, R, WITH_CORR>>(
        sycl::nd_range<1>(static_cast<size_t>(wgs) * kWg, kWg),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          if constexpr (KS > 1) esimd::slm_init<kWg * kAcc * sizeof(float)>();
          constexpr auto kCached = esimd::properties{
              esimd::cache_hint_L1<esimd::cache_hint::cached>,
              esimd::cache_hint_L2<esimd::cache_hint::cached>,
          };
          constexpr auto kS4 = xmx::dpas_argument_type::s4;
          constexpr auto kS8 = xmx::dpas_argument_type::s8;

          const int wg = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int ti = lid / KS;
          const int part = lid % KS;
          const int raw_tile = wg * kTw + ti;
          const bool valid = raw_tile < ntiles;
          const int tile = valid ? raw_tile : (ntiles - 1);
          const int g0 = part * ng / KS;
          const int g1 = (part + 1) * ng / KS;
          const int col0 = tile * kTileW;

          if (g0 < g1) {
            esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, g0 * 128, col0, kCached);
            esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, g0 * 128 + 64, col0, kCached);
          }

          esimd::simd<float, kAcc> acc(0.0f);

          for (int g = g0; g < g1; ++g) {
            if (g + 1 < g1) {
              esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, (g + 1) * 128, col0, kCached);
              esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, (g + 1) * 128 + 64, col0, kCached);
            }
            const esimd::simd<float, kTileW> scale =
                esimd::block_load<sycl::half, kTileW>(s256 + static_cast<size_t>(g) * n + col0, kCached);
            esimd::simd<float, kTileW> corr(0.0f);
            if constexpr (WITH_CORR) {
              corr = esimd::block_load<bf16, kTileW>(corr_bf16 + static_cast<size_t>(g) * n + col0, kCached);
            }
            esimd::simd<int32_t, kAcc> gs(0);

#pragma unroll
            for (int q64 = 0; q64 < 4; ++q64) {
              // [16 cols][8 dwords = 64 s4 nibbles] transposed in HW to [8 dwords][16 cols].
              // Cached L1+L2 so q64=1 hits the second 32 B of the 64 B cache line fetched by q64=0 (and q64=3 hits q64=2).
              esimd::simd<uint32_t, 128> bw = esimd::load_2d<uint32_t, 8, 16, 1, true, false>(
                  w32, w_pitch, w_height, w_pitch, g * 32 + q64 * 8, col0, kCached);
              const int k_base = g * kGroup + q64 * 64;
              esimd::simd<uint8_t, R * 64> a64;
              if constexpr (R == 1) {
                a64 = esimd::block_load<uint8_t, 64>(a8 + k_base, kCached);
              } else if constexpr (R == 2) {
                a64.template select<64, 1>(0) = esimd::block_load<uint8_t, 64>(a8 + k_base, kCached);
                a64.template select<64, 1>(64) =
                    live > 1 ? esimd::block_load<uint8_t, 64>(a8 + k + k_base, kCached) : esimd::simd<uint8_t, 64>(0);
              } else {
                esimd::simd<uint32_t, 2 * R * 8> av2 =
                    esimd::load_2d<uint32_t, 8, R, 2>(a32, a_pitch, a_height, a_pitch, k_base / 4, 0, kCached);
                a64 = av2.template bit_cast_view<uint8_t>().read();
              }
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                esimd::simd<uint32_t, 64> bsub = bw.template select<64, 1>(hf * 64);
                const esimd::simd<uint8_t, 256> bc = bsub.template bit_cast_view<uint8_t>().read();
                esimd::simd<uint8_t, R * 32> at;
                if constexpr (R == 1) {
                  at = a64.template select<32, 1>(hf * 32);
                } else if constexpr (R == 2) {
                  at.template select<32, 1>(0) = a64.template select<32, 1>(hf * 32);
                  at.template select<32, 1>(32) = a64.template select<32, 1>(64 + hf * 32);
                } else {
                  at = a64.template select<R * 32, 1>(hf * R * 32);
                }
#pragma unroll
                for (int ch = 0; ch < NC; ++ch) {
                  auto gv = gs.template select<RC * kTileW, 1>(ch * 8 * kTileW);
                  const esimd::simd<int32_t, RC * kTileW> cur = gv;
                  gv = xmx::dpas<8, RC, int32_t, int32_t, uint8_t, uint8_t, kS4, kS8, RC * kTileW, 256, RC * 32>(
                      cur, bc, esimd::simd<uint8_t, RC * 32>(at.template select<RC * 32, 1>(ch * 8 * 32).read()));
                }
              }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
              if (r < live) {
                const float sar = sa[static_cast<size_t>(r) * ng + g];
                const esimd::simd<float, kTileW> f =
                    esimd::simd<int32_t, kTileW>(gs.template select<kTileW, 1>(r * kTileW).read());
                if constexpr (WITH_CORR) {
                  const float rsr = static_cast<float>(rs_bf16[static_cast<size_t>(r) * ng_pad + g]);
                  acc.template select<kTileW, 1>(r * kTileW) += f * (scale * sar) + corr * rsr;
                } else {
                  acc.template select<kTileW, 1>(r * kTileW) += f * (scale * sar);
                }
              }
            }
          }

          float *out_tile = out + static_cast<size_t>(col0);
          if constexpr (KS == 1) {
            if (!valid) return;
#pragma unroll
            for (int row = 0; row < R; ++row) {
              if (row < live) {
                const esimd::simd<float, kTileW> o = acc.template select<kTileW, 1>(row * kTileW);
                esimd::block_store<float, kTileW>(out_tile + static_cast<size_t>(row) * ldc, o);
              }
            }
          } else {
            const uint32_t base_slm = static_cast<uint32_t>(ti * KS * kAcc * sizeof(float));
            esimd::slm_block_store<float, kAcc>(base_slm + static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
            esimd::barrier();
            if (!valid) return;
            for (int row = part; row < live; row += KS) {
              esimd::simd<float, kTileW> sum(0.0f);
#pragma unroll
              for (int p = 0; p < KS; ++p) {
                sum += esimd::slm_block_load<float, kTileW>(
                    base_slm + static_cast<uint32_t>((p * kAcc + row * kTileW) * sizeof(float)));
              }
              esimd::block_store<float, kTileW>(out_tile + static_cast<size_t>(row) * ldc, sum);
            }
          }
        });
  });
}

template <int R, bool WITH_CORR>
sycl::event dispatch_ks(sycl::queue &q, int ks, int live, int n, int k, const int8_t *aq, const float *sa,
                        const bf16 *rs_bf16, const uint8_t *w_ba_s4, const sycl::half *s256,
                        const bf16 *corr_bf16, float *out, int ldc) {
  if (ks >= 8) return launch_qat_rows<8, R, WITH_CORR>(q, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
  if (ks >= 4) return launch_qat_rows<4, R, WITH_CORR>(q, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
  if (ks >= 2) return launch_qat_rows<2, R, WITH_CORR>(q, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
  return launch_qat_rows<1, R, WITH_CORR>(q, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
}

template <bool WITH_CORR>
sycl::event dispatch_r(sycl::queue &q, int ks, int live, int n, int k, const int8_t *aq, const float *sa,
                       const bf16 *rs_bf16, const uint8_t *w_ba_s4, const sycl::half *s256,
                       const bf16 *corr_bf16, float *out, int ldc) {
  switch (qat_rows_of(live)) {
    case 1: return dispatch_ks<1, WITH_CORR>(q, ks, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
    case 2: return dispatch_ks<2, WITH_CORR>(q, ks, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
    case 4: return dispatch_ks<4, WITH_CORR>(q, ks, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
    case 8: return dispatch_ks<8, WITH_CORR>(q, ks, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
    case 16: return dispatch_ks<16, WITH_CORR>(q, ks, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
    case 24: return dispatch_ks<24, WITH_CORR>(q, ks, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
    default: return dispatch_ks<32, WITH_CORR>(q, ks, live, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
  }
}

template <int R>
class QatG256GluQatK;

template <int R>
sycl::event launch_qat_glu_qat(sycl::queue &q, int live, int inter, int k, const int8_t *aq, const float *sa,
                               const bf16 *rs_bf16, const uint8_t *w_ba_s4, const sycl::half *s256,
                               const bf16 *corr_bf16, int8_t *aq_out, float *sa_out, bf16 *rs_out) {
  static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16);
  constexpr int kAcc = R * kTileW;
  constexpr int NC = (R + 7) / 8;
  constexpr int RC = R >= 8 ? 8 : R;
  constexpr uint32_t kUpBytes = static_cast<uint32_t>(16 * kAcc * sizeof(float));
  constexpr uint32_t kMaxOff = kUpBytes;
  constexpr uint32_t kSumOff = kMaxOff + static_cast<uint32_t>(R * 16 * sizeof(float));
  constexpr uint32_t kSlmBytes = kSumOff + static_cast<uint32_t>(R * 16 * sizeof(float));

  const int n = 2 * inter;
  const int ng = k / kGroup;
  const int ng_pad = (ng + 15) & ~15;
  const int ng_out = inter / kGroup;
  const int ng_out_pad = (ng_out + 15) & ~15;
  const auto *w32 = reinterpret_cast<const uint32_t *>(w_ba_s4);
  const auto *a8 = reinterpret_cast<const uint8_t *>(aq);
  const auto *a32 = reinterpret_cast<const uint32_t *>(aq);
  const uint32_t w_pitch = static_cast<uint32_t>(k / 2 - 1);
  const uint32_t w_height = static_cast<uint32_t>(n - 1);
  const uint32_t a_pitch = static_cast<uint32_t>(k - 1);
  const uint32_t a_height = static_cast<uint32_t>(live - 1);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<QatG256GluQatK<R>>(
        sycl::nd_range<1>(static_cast<size_t>(ng_out) * 32, 32),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          constexpr auto kCached = esimd::properties{
              esimd::cache_hint_L1<esimd::cache_hint::cached>,
              esimd::cache_hint_L2<esimd::cache_hint::cached>,
          };
          constexpr auto kS4 = xmx::dpas_argument_type::s4;
          constexpr auto kS8 = xmx::dpas_argument_type::s8;

          const int go = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const bool is_up = lid >= 16;
          const int tl = lid & 15;
          const int col0 = (is_up ? inter : 0) + go * kGroup + tl * kTileW;

          if (ng > 0) {
            esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, 0, col0, kCached);
            esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, 64, col0, kCached);
          }

          esimd::simd<float, kAcc> acc(0.0f);
          for (int g = 0; g < ng; ++g) {
            if (g + 1 < ng) {
              esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, (g + 1) * 128, col0, kCached);
              esimd::prefetch_2d<uint8_t, 64, 16>(w_ba_s4, w_pitch, w_height, w_pitch, (g + 1) * 128 + 64, col0, kCached);
            }
            const esimd::simd<float, kTileW> scale =
                esimd::block_load<sycl::half, kTileW>(s256 + static_cast<size_t>(g) * n + col0, kCached);
            const esimd::simd<float, kTileW> corr =
                esimd::block_load<bf16, kTileW>(corr_bf16 + static_cast<size_t>(g) * n + col0, kCached);
            esimd::simd<int32_t, kAcc> gs(0);

#pragma unroll
            for (int q64 = 0; q64 < 4; ++q64) {
              esimd::simd<uint32_t, 128> bw = esimd::load_2d<uint32_t, 8, 16, 1, true, false>(
                  w32, w_pitch, w_height, w_pitch, g * 32 + q64 * 8, col0, kCached);
              const int k_base = g * kGroup + q64 * 64;
              esimd::simd<uint8_t, R * 64> a64;
              if constexpr (R == 1) {
                a64 = esimd::block_load<uint8_t, 64>(a8 + k_base, kCached);
              } else if constexpr (R == 2) {
                a64.template select<64, 1>(0) = esimd::block_load<uint8_t, 64>(a8 + k_base, kCached);
                a64.template select<64, 1>(64) =
                    live > 1 ? esimd::block_load<uint8_t, 64>(a8 + k + k_base, kCached) : esimd::simd<uint8_t, 64>(0);
              } else {
                esimd::simd<uint32_t, 2 * R * 8> av2 =
                    esimd::load_2d<uint32_t, 8, R, 2>(a32, a_pitch, a_height, a_pitch, k_base / 4, 0, kCached);
                a64 = av2.template bit_cast_view<uint8_t>().read();
              }
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                esimd::simd<uint32_t, 64> bsub = bw.template select<64, 1>(hf * 64);
                const esimd::simd<uint8_t, 256> bc = bsub.template bit_cast_view<uint8_t>().read();
                esimd::simd<uint8_t, R * 32> at;
                if constexpr (R == 1) {
                  at = a64.template select<32, 1>(hf * 32);
                } else if constexpr (R == 2) {
                  at.template select<32, 1>(0) = a64.template select<32, 1>(hf * 32);
                  at.template select<32, 1>(32) = a64.template select<32, 1>(64 + hf * 32);
                } else {
                  at = a64.template select<R * 32, 1>(hf * R * 32);
                }
#pragma unroll
                for (int ch = 0; ch < NC; ++ch) {
                  auto gv = gs.template select<RC * kTileW, 1>(ch * 8 * kTileW);
                  const esimd::simd<int32_t, RC * kTileW> cur = gv;
                  gv = xmx::dpas<8, RC, int32_t, int32_t, uint8_t, uint8_t, kS4, kS8, RC * kTileW, 256, RC * 32>(
                      cur, bc, esimd::simd<uint8_t, RC * 32>(at.template select<RC * 32, 1>(ch * 8 * 32).read()));
                }
              }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
              if (r < live) {
                const float sar = sa[static_cast<size_t>(r) * ng + g];
                const float rsr = static_cast<float>(rs_bf16[static_cast<size_t>(r) * ng_pad + g]);
                const esimd::simd<float, kTileW> f =
                    esimd::simd<int32_t, kTileW>(gs.template select<kTileW, 1>(r * kTileW).read());
                acc.template select<kTileW, 1>(r * kTileW) += f * (scale * sar) + corr * rsr;
              }
            }
          }

          if (is_up) {
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(tl * kAcc * sizeof(float)), acc);
          }
          esimd::barrier();

          esimd::simd<bf16, kAcc> h_out;
          if (!is_up) {
            esimd::simd<float, kAcc> u_acc =
                esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(tl * kAcc * sizeof(float)));
#pragma unroll
            for (int r = 0; r < R; ++r) {
              if (r < live) {
                const esimd::simd<float, kTileW> gv = esimd::simd<bf16, kTileW>(
                    esimd::simd<float, kTileW>(acc.template select<kTileW, 1>(r * kTileW)));
                const esimd::simd<float, kTileW> uv = esimd::simd<bf16, kTileW>(
                    esimd::simd<float, kTileW>(u_acc.template select<kTileW, 1>(r * kTileW)));
                const esimd::simd<float, kTileW> sg = esimd::inv(esimd::simd<float, kTileW>(1.0f + esimd::exp<float, kTileW>(-gv)));
                const esimd::simd<float, kTileW> silu_b = esimd::simd<bf16, kTileW>(gv * sg);
                const esimd::simd<bf16, kTileW> hb = silu_b * uv;
                h_out.template select<kTileW, 1>(r * kTileW) = hb;
                const esimd::simd<float, kTileW> hf = hb;
                esimd::slm_block_store<float, 1>(
                    kMaxOff + static_cast<uint32_t>((r * 16 + tl) * sizeof(float)),
                    esimd::simd<float, 1>(esimd::hmax<float>(esimd::abs(hf))));
                esimd::slm_block_store<float, 1>(
                    kSumOff + static_cast<uint32_t>((r * 16 + tl) * sizeof(float)),
                    esimd::simd<float, 1>(esimd::reduce<float>(hf, std::plus<>{})));
              }
            }
          }
          esimd::barrier();

          if (!is_up) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
              if (r < live) {
                const float amax = esimd::hmax<float>(
                    esimd::slm_block_load<float, 16>(kMaxOff + static_cast<uint32_t>(r * 16 * sizeof(float))));
                const float s = amax > 1e-30f ? (amax / 127.0f) : 0.0f;
                const float inv_q = amax > 1e-30f ? (127.0f / amax) : 0.0f;
                const esimd::simd<float, kTileW> hf = esimd::simd<bf16, kTileW>(h_out.template select<kTileW, 1>(r * kTileW));
                esimd::simd<float, kTileW> qv = esimd::rnde<float, kTileW>(hf * inv_q);
                qv = esimd::min<float, kTileW>(esimd::max<float, kTileW>(qv, esimd::simd<float, kTileW>(-127.0f)),
                                               esimd::simd<float, kTileW>(127.0f));
                esimd::simd<int8_t, kTileW> qb = esimd::convert<int8_t>(esimd::convert<int32_t>(qv));
                esimd::block_store<uint32_t, kTileW / 4>(
                    reinterpret_cast<uint32_t *>(aq_out + static_cast<size_t>(r) * inter + static_cast<size_t>(go) * kGroup + tl * kTileW),
                    qb.template bit_cast_view<uint32_t>().read());
                if (tl == 0) {
                  const float rsum = esimd::reduce<float>(
                      esimd::slm_block_load<float, 16>(kSumOff + static_cast<uint32_t>(r * 16 * sizeof(float))), std::plus<>{});
                  sa_out[static_cast<size_t>(r) * ng_out + go] = s;
                  const size_t rs_row = static_cast<size_t>(r) * ng_out_pad;
                  rs_out[rs_row + go] = static_cast<bf16>(rsum);
                  if (go == 0) {
                    for (int gp = ng_out; gp < ng_out_pad; ++gp) rs_out[rs_row + gp] = static_cast<bf16>(0.0f);
                  }
                }
              }
            }
          }
        });
  });
}

}  // namespace

sycl::event esimd_qat_g256_rows(sycl::queue &q, int m, int n, int k, const int8_t *aq, const float *sa,
                                const bf16 *rs_bf16, const uint8_t *w_ba_s4, const sycl::half *s256,
                                const bf16 *corr_bf16, float *out, int ldc, bool with_corr) {
  if (m < 1 || m > 32 || (n % kTileW) != 0 || (k % kGroup) != 0 || ldc < n)
    throw std::invalid_argument("esimd_qat_g256_rows: shape");
  const int ntiles = n / kTileW;
  const int ng = k / kGroup;
  static const int ks_env = [] {
    const char *e = std::getenv("XEN_MUSE_QAT_ESIMD_KS");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  int ks = ks_env;
  if (ks <= 0) {
    // Prefer KS=1 (zero SLM barrier) once ntiles fills >= 32 threads/core (e.g. mlp_gu ntiles=1664 on 32-core B70 -> 545 GB/s);
    // use KS=4/8 on narrow matrices (qkvg, o_proj, mlp_dn) to saturate all 32 Xe-cores at 64 threads/core.
    const int cores = std::max(1, rt::launch_profile(q.get_device()).xe_cores);
    if (ntiles >= cores * 32) ks = 1;
    else if (ntiles * 2 >= cores * 64) ks = 2;
    else if (ntiles * 4 >= cores * 64) ks = 4;
    else ks = 8;
  }
  ks = std::min(ks, ng);
  if (with_corr && corr_bf16 && rs_bf16)
    return dispatch_r<true>(q, ks, m, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
  return dispatch_r<false>(q, ks, m, n, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, out, ldc);
}

sycl::event esimd_qat_g256_glu_qat(sycl::queue &q, int m, int inter, int k, const int8_t *aq, const float *sa,
                                   const bf16 *rs_bf16, const uint8_t *w_ba_s4, const sycl::half *s256,
                                   const bf16 *corr_bf16, int8_t *aq_out, float *sa_out, bf16 *rs_out) {
  if (m < 1 || m > 16 || (inter % kGroup) != 0 || (k % kGroup) != 0 || !rs_bf16 || !corr_bf16)
    throw std::invalid_argument("esimd_qat_g256_glu_qat: shape");
  switch (qat_rows_of(m)) {
    case 1: return launch_qat_glu_qat<1>(q, m, inter, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, aq_out, sa_out, rs_out);
    case 2: return launch_qat_glu_qat<2>(q, m, inter, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, aq_out, sa_out, rs_out);
    case 4: return launch_qat_glu_qat<4>(q, m, inter, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, aq_out, sa_out, rs_out);
    case 8: return launch_qat_glu_qat<8>(q, m, inter, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, aq_out, sa_out, rs_out);
    default: return launch_qat_glu_qat<16>(q, m, inter, k, aq, sa, rs_bf16, w_ba_s4, s256, corr_bf16, aq_out, sa_out, rs_out);
  }
}

}  // namespace xenithium::kernels
