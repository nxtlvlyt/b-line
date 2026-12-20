// Xenithium · ds41 sparse attention core on XMX (ESIMD, bf16 DPAS). See attn_core_xmx.hpp. Own TU in xenithium_ds41_xl (256 GRF, -doubleGRF at link).
// Work-group = kNW ESIMD threads for one (token, head group of 16, split). Per 32-key step:
//   1. every thread copies its share of the K = V rows (global bf16, zero for empty rows) to SLM row-major (Kt, padded rows);
//   2. barrier; thread w builds its share of Vt = the same rows as key PAIRS interleaved per dim (the VNNI B operand of P V) while it computes its K-dim slice
//      (dims w*512/kNW ..) of the scores: A = q fragments (8 heads x 16 dims, SLM, loaded once), B = 16 keys x 16 dims gathered as dwords from Kt;
//   3. the kNW partial scores go to SLM, barrier, every thread sums them in fixed order, applies scale / mask, the online softmax (m, l, alpha, p) redundantly;
//   4. O[16 heads x its dim slice] = O * alpha + P V with P (bf16, rounded once) as the A operand, Vt blocks as B;
//   5. barrier (K / V / partial buffers are reused).
// Empty 32-key halves are skipped (uniform over the group). Partials are written exactly as attn_core_fast_store does.
#include <sycl/ext/intel/esimd.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "arch/ds41/attn_core.hpp"
#include "ds41/attn_core_xmx.hpp"
#include "ds41/id_range_guard.hpp"

namespace xenithium::kernels::ds41 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
namespace A = xenithium::ds41::attn;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
class AttnCoreXmxK;  // plain (not a template): the name launch_sizes.hpp registers
constexpr int kNW = 8;                 // threads per work-group
constexpr int kHPT = 16 / kNW;         // heads whose softmax one thread owns
static_assert(kNW == 4 || kNW == 8, "mappings below are written for 4 or 8 threads");
constexpr int kKT = 32;                // keys per step
constexpr int kDPT = A::kD / kNW;      // dims per thread
constexpr int kKSP = A::kD / 16 / kNW; // 16-dim steps (scores) per thread
constexpr int kDBP = kDPT / 16;        // 16-dim blocks (P V) per thread
constexpr int kKStride = 1040;         // bytes per Kt row (512 bf16 + 16 B pad)
constexpr uint32_t kOffQ = 0;                              // q fragments [hb 2][ks 32] x 256 B
constexpr uint32_t kOffK = kOffQ + 2 * 32 * 256;           // Kt [32][1040 B]
constexpr uint32_t kOffV = kOffK + kKT * kKStride;         // Vt [ks2 2][db 32][p 8] x 64 B
constexpr uint32_t kOffS = kOffV + 2 * 32 * 8 * 64;        // score partials [w][hb 2][kb 2] x 512 B
constexpr uint32_t kOffP = kOffS + kNW * 4 * 512;          // P fragments [hb 2][ks2 2] x 256 B (bf16, rows = heads)
constexpr uint32_t kOffA = kOffP + 4 * 256;                // alpha [16] floats
constexpr uint32_t kSlmBytes = kOffA + 64;
static_assert(kSlmBytes <= 131072, "SLM budget");
static_assert(A::kD == 512 && A::kHG == 16 && kKT == 32, "layout assumes 16 heads x 512 dims, 32-key steps");

// c840: e2m1 nibble -> float (exact; magnitudes {0,.5,1,1.5,2,3,4,6}, sign bit 3), vectorised, no table: the same values as
// attn_core.hpp e2m1_val. Bit assembly for m >= 2: exponent 126 + (m >> 1), mantissa bit 22 = m & 1; m = 0 / 1 special-cased. Sign =
// nibble bit 3, so code 8 stays -0.0. Used by the nvfp4 compressed-row decode (XEN_DS41_KV_FP4 pools).
template <int N>
inline esimd::simd<float, N> e2m1_f32(const esimd::simd<uint32_t, N> &nib) {
  const esimd::simd<uint32_t, N> m = nib & 7u;
  esimd::simd<uint32_t, N> bits = ((esimd::simd<uint32_t, N>(126u) + (m >> 1)) << 23) | ((m & 1u) << 22);
  bits.merge(esimd::simd<uint32_t, N>(0u), m == 0u);
  bits.merge(esimd::simd<uint32_t, N>(0x3f000000u), m == 1u);
  bits |= (nib & 8u) << 28;
  return bits.template bit_cast_view<float>();
}
// c840: e4m3 byte -> float, the same arithmetic as attn_core.hpp e4m3_val (block-16 scale of a compressed KV row).
inline float e4m3_f(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  if (e == 0) return static_cast<float>(m) * (1.0f / 512.0f);
  return (1.0f + static_cast<float>(m) * 0.125f) * __builtin_bit_cast(float, static_cast<uint32_t>(e + 120) << 23);
}
}  // namespace

namespace {
std::atomic<uint64_t> &launch_counter() { static std::atomic<uint64_t> n{0}; return n; }
}  // namespace

bool core_xmx_enabled() {
  static const bool on = [] { const char *e = std::getenv("XEN_DS41_CORE_XMX"); return e && std::strcmp(e, "1") == 0; }();
  return on;
}
bool core_xmx_supported(const A::CoreArgs &a) {
  // c840: prefill chunks only (linear window, no per-token window copy / win_n drafter block, no token split), bf16 or nvfp4 pool rows
  // (XEN_DS41_KV_FP4 decodes the selected rows to bf16 in the K load, the window rows stay bf16), P rounded to bf16 once.
  // c842-attn-mlp: an nvfp4 pool in pinned HOST memory (XEN_DS41_KV_HOST / the 8x1M preset's nvfp4 + host rows) is now ALLOWED: its K load
  // batches all kRows rows' 256 B code + 32 B scale loads before any decode/store (see the nvfp4 branch below), which lifts the PCIe
  // memory-level parallelism past the 256-item scalar core. A bf16 host pool (not produced by the engine: XEN_DS41_KV_HOST requires nvfp4)
  // is still refused — its K load keeps the 2-row batch and was not re-measured on host rows. Decode / verify / drafter rows and the c715
  // token-split path keep the scalar core / MLA.
  // c842-attn-fp4: a WINDOW-ONLY layer (compress ratio 0 = layers 0 and 1 of the model: no compressed pool at all) also ran the scalar core on
  // the host-tier sequence, because `pool_host` is set for the whole sequence while `poolq` is null for those layers. It reads only the bf16
  // window rows from the card, so the host-pool clause must let it through: a layer with no pool/poolq/cid never touches the host pool.
  // (The 1M host read's launch log proved it: 145,168 launches = layers 2..39 only vs 161,216 for all 40 -> layers 0/1 were scalar.)
  const bool no_pool = a.pool == nullptr && a.poolq == nullptr && a.cid == nullptr;
  return !a.win_ring && !a.skip_window && a.win_n == nullptr && a.win_tok_stride == 0 && (!a.pool_host || a.poolq != nullptr || no_pool) && (a.poolq == nullptr || a.pools != nullptr) && a.round_p && a.q && a.win && a.pos &&
         a.tokens >= 1 && a.hgroups >= 1 && a.nsplit >= 1 && a.nsplit <= A::kMaxSplit;
}

uint64_t core_xmx_launch_count() { return launch_counter().load(); }

sycl::event attn_core_xmx_part(sycl::queue &q, const A::CoreArgs &args) {
  auto &launches = launch_counter();  // production-path proof: logged on the first launch and every 4096th (stderr)
  if (const uint64_t n = launches.fetch_add(1) + 1; n == 1 || n % 4096 == 0) std::fprintf(stderr, "c840: XEN_DS41_CORE_XMX attention core launch #%llu (tokens %d, hgroups %d, nsplit %d, round_p %d)\n", static_cast<unsigned long long>(n), args.tokens, args.hgroups, args.nsplit, args.round_p ? 1 : 0);
  using namespace A;
  if (!core_xmx_supported(args)) throw std::invalid_argument("attn_core_xmx_part: unsupported arguments");
  if (!args.pos || !args.win || !args.part_o || !args.part_m || !args.part_l) throw std::invalid_argument("attn_core_xmx_part: missing buffer");
  if (args.cid && (!args.ncid || args.cid_w < 1 || !(args.pool || (args.poolq && args.pools)))) throw std::invalid_argument("attn_core_xmx_part: cid needs ncid, cid_w and pool");
  if (q.get_device().get_info<sycl::info::device::local_mem_size>() < kSlmBytes) throw std::runtime_error("attn_core_xmx_part: device SLM smaller than the XMX core needs");
  const CoreArgs a = args;
  const size_t groups = static_cast<size_t>(a.tokens) * a.hgroups * a.nsplit;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<AttnCoreXmxK>(sycl::nd_range<1>(groups * kNW, kNW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kSlmBytes>();
      const int w = static_cast<int>(it.get_local_id(0));
      const int64_t g = static_cast<int64_t>(it.get_group(0));
      const int sp = static_cast<int>(g % a.nsplit);
      const int64_t th = g / a.nsplit;
      const int t = static_cast<int>(th / a.hgroups);
      TokDesc d = core_desc(a, t);
      if (d.ncid > a.cid_w) d.ncid = a.cid_w;  // entry rule ncid <= cid_w enforced here (the counts live on the device)
      const int T = core_tiles(d);
      const int t0 = sp * T / a.nsplit, t1 = (sp + 1) * T / a.nsplit;
      const float ninf = -__builtin_huge_valf();

      // q fragments: thread w owns dims w * kDPT .., i.e. k-steps w * kKSP ..; fragment (hb, ks) = 8 heads x 16 dims row-major (256 B)
      {
        const uint16_t *qg = a.q + th * (kHG * kD);
#pragma unroll
        for (int hh = 0; hh < kHG; ++hh) {
          esimd::simd<uint16_t, kDPT> row = esimd::block_load<uint16_t, kDPT>(qg + hh * kD + w * kDPT);
#pragma unroll
          for (int i = 0; i < kKSP; ++i)
            esimd::slm_block_store<uint16_t, 16>(kOffQ + ((hh >> 3) * 32 + w * kKSP + i) * 256 + (hh & 7) * 32, row.template select<16, 1>(i * 16));
        }
      }
      esimd::simd<float, 128> O[2][kDBP];
#pragma unroll
      for (int hb = 0; hb < 2; ++hb)
#pragma unroll
        for (int db = 0; db < kDBP; ++db) O[hb][db] = 0.f;
      // running max / sum of the 4 heads this thread owns for the softmax (heads w * 4 .. w * 4 + 3)
      esimd::simd<float, kHPT> mown(ninf), lown(0.f);
      const esimd::simd<uint32_t, 16> lane(0, 1);
      const int s0 = 2 * t0, s1 = 2 * t1;

      // row index of each of the 32 keys of step s (-1 = empty), vectorised: the window rows are contiguous, the selected compressed rows come from cid
      auto rows_of = [&](int s, bool &is_win) SYCL_ESIMD_FUNCTION {
        const int kb0 = core_tile_key0(d, s >> 1) + (s & 1) * kKT;
        esimd::simd<int32_t, kKT> ridx;
        is_win = kb0 < kWindow;
        if (is_win) {
          const esimd::simd<int32_t, kKT> j = esimd::simd<int32_t, kKT>(0, 1) + kb0;
          ridx = j + d.win_first;
          ridx.merge(esimd::simd<int32_t, kKT>(-1), j >= d.win_valid);
        } else {
          const int c0 = kb0 - kWindow;
          ridx = esimd::simd<int32_t, kKT>(-1);  // explicit null guard; never read a cid element at or past cid_w (audit cca1b0e item 1)
          if (d.cid) {
            if (c0 + kKT <= a.cid_w) ridx = esimd::block_load<int32_t, kKT>(d.cid + c0);
            else {  // last, partial 32-id group of a row: only the ids that exist (c0 + lane < ncid <= cid_w) are loaded
              const esimd::simd<uint32_t, kKT> off = esimd::simd<uint32_t, kKT>(0, 1) * 4u;
              const esimd::simd_mask<kKT> ok = (esimd::simd<int32_t, kKT>(0, 1) + c0) < a.cid_w;
              ridx = esimd::gather<int32_t, kKT>(d.cid + c0, off, ok);
            }
          }
          ridx.merge(esimd::simd<int32_t, kKT>(-1), (esimd::simd<int32_t, kKT>(0, 1) + c0) >= d.ncid);
        }
        return ridx;
      };

      for (int s = s0; s < s1; ++s) {
        bool is_win;
        esimd::simd<int32_t, kKT> ridx = rows_of(s, is_win);
        const esimd::simd_mask<kKT> vmask = ridx >= 0;
        if (!vmask.any()) continue;  // uniform: every thread computed the same mask
        const uint16_t *rbase = is_win ? d.win : d.pool;

        // 1. K rows to SLM: all loads of a batch first, then the stores (the global latency is paid once per batch)
        {
          constexpr int kRows = kKT / kNW;
          if (!is_win && d.poolq) {
            // c840: nvfp4 compressed rows (XEN_DS41_KV_FP4): 256 code bytes + 32 e4m3 scales per 512-dim row; decode to bf16 into the Kt tile with
            // the same arithmetic as core_fp4_chunk (e2m1 nibble, low = even dim; e4m3 block-16 scale; bf16 rounded), the window rows stay bf16.
            // c842-attn-mlp: the 8x1M preset's pool is pinned HOST memory (XEN_DS41_KV_HOST). The c840 loop did 8 x 32 B code loads + 32 scalar
            // scale-byte loads per row, load->decode->store row by row, so the 8 threads of a work-group exposed the PCIe latency (bench: nvfp4 in
            // VRAM 1.32x, small host pool 1.00x, in-engine 1.42x SLOWER than the 256-item x 5-split scalar core). Now all kRows rows issue their
            // whole 256 B code load and 32 B scale load FIRST (kRows x 288 B in flight per thread, 8 threads per work-group), then decode + store.
            esimd::simd<uint32_t, 64> cod[kRows];  // 256 code bytes = 512 e2m1 nibbles
            esimd::simd<uint32_t, 8> scl[kRows];   // 32 e4m3 block-16 scales
            int ri[kRows];
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr) {
              const int row = w * kRows + rr;
              ri[rr] = ridx[row];
              if (ri[rr] >= 0) {
                cod[rr] = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(d.poolq + static_cast<int64_t>(ri[rr]) * A::kKvQBytes));
                scl[rr] = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(d.pools + static_cast<int64_t>(ri[rr]) * A::kKvSBytes));
              }
            }
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr) {
              const int row = w * kRows + rr;
              const uint32_t dbase = kOffK + row * kKStride;
              if (ri[rr] < 0) {
#pragma unroll
                for (int c = 0; c < 8; ++c) esimd::slm_block_store<uint32_t, 32>(dbase + c * 128, esimd::simd<uint32_t, 32>(0u));
              } else {
                esimd::simd<uint8_t, 256> cb = cod[rr].template bit_cast_view<uint8_t>();
#pragma unroll
                for (int c = 0; c < 8; ++c) {  // 64 dims: 32 code bytes, 4 scales
                  const esimd::simd<uint8_t, 32> c32 = cb.template select<32, 1>(c * 32);
                  const esimd::simd<uint32_t, 32> olo = c32 & 0x0fu, ohi = c32 >> 4;
                  const uint32_t sw = scl[rr][c];  // 4 e4m3 scale bytes of this 64-dim chunk
                  esimd::simd<float, 32> sv(e4m3_f(static_cast<uint8_t>(sw)));
                  sv.template select<8, 1>(8) = esimd::simd<float, 8>(e4m3_f(static_cast<uint8_t>(sw >> 8)));
                  sv.template select<8, 1>(16) = esimd::simd<float, 8>(e4m3_f(static_cast<uint8_t>(sw >> 16)));
                  sv.template select<8, 1>(24) = esimd::simd<float, 8>(e4m3_f(static_cast<uint8_t>(sw >> 24)));
                  esimd::simd<bf16, 32> blo = e2m1_f32(olo) * sv, bhi = e2m1_f32(ohi) * sv;
                  const esimd::simd<uint32_t, 32> ulo = blo.template bit_cast_view<uint16_t>(), uhi = bhi.template bit_cast_view<uint16_t>();
                  esimd::slm_block_store<uint32_t, 32>(dbase + c * 128, ulo | (uhi << 16));
                }
              }
            }
          } else {
          constexpr int kBatch = 2;
#pragma unroll
          for (int rb = 0; rb < kRows; rb += kBatch) {
            esimd::simd<uint32_t, 64> v[kBatch][4];
#pragma unroll
            for (int rr = 0; rr < kBatch; ++rr) {
              const int ri = ridx[w * kRows + rb + rr];
              const uint32_t *src = ri >= 0 ? reinterpret_cast<const uint32_t *>(rbase + static_cast<int64_t>(ri) * kD) : nullptr;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                v[rr][c] = 0u;
                if (src) v[rr][c] = esimd::block_load<uint32_t, 64>(src + c * 64);
              }
            }
#pragma unroll
            for (int rr = 0; rr < kBatch; ++rr)
#pragma unroll
              for (int c = 0; c < 4; ++c) esimd::slm_block_store<uint32_t, 64>(kOffK + (w * kRows + rb + rr) * kKStride + c * 256, v[rr][c]);
          }
          }
        }
        esimd::barrier();

        // 2a. Vt: key pairs (2j, 2j + 1) interleaved per dim: dword (p, dim) = (V[2p][dim], V[2p + 1][dim]) inside a 16-key step
#pragma unroll
          for (int jj = 0; jj < 16 / kNW; ++jj) {
            const int j = w * (16 / kNW) + jj, ks2 = j >> 3, p = j & 7;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              esimd::simd<uint16_t, 64> ra = esimd::slm_block_load<uint16_t, 64>(kOffK + (2 * j) * kKStride + c * 128);
              esimd::simd<uint16_t, 64> rb2 = esimd::slm_block_load<uint16_t, 64>(kOffK + (2 * j + 1) * kKStride + c * 128);
              esimd::simd<uint16_t, 128> o;
              o.template select<64, 2>(0) = ra;
              o.template select<64, 2>(1) = rb2;
#pragma unroll
              for (int q4 = 0; q4 < 4; ++q4) esimd::slm_block_store<uint16_t, 32>(kOffV + ((ks2 * 32 + c * 4 + q4) * 8 + p) * 64, o.template select<32, 1>(q4 * 32));
            }
          }
        // 2b. partial scores over this thread's dims: acc[hb][kb] = 8 heads x 16 keys
        esimd::simd<float, 128> sc[2][2];
#pragma unroll
        for (int hb = 0; hb < 2; ++hb)
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) sc[hb][kb] = 0.f;
#pragma unroll
          for (int ksi = 0; ksi < kKSP; ++ksi) {
            const int ks = w * kKSP + ksi;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
              const esimd::simd<uint32_t, 16> offs = (lane + static_cast<uint32_t>(kb * 16)) * static_cast<uint32_t>(kKStride) + static_cast<uint32_t>(kOffK + ks * 32);
              esimd::simd<uint32_t, 128> Bu;
#pragma unroll
              for (int p = 0; p < 8; ++p) Bu.template select<16, 1>(p * 16) = esimd::slm_gather<uint32_t, 16>(offs + static_cast<uint32_t>(p * 4));
              const esimd::simd<bf16, 256> B = Bu.template bit_cast_view<bf16>();
#pragma unroll
              for (int hb = 0; hb < 2; ++hb) {
                esimd::simd<uint16_t, 128> Au = esimd::slm_block_load<uint16_t, 128>(kOffQ + (hb * 32 + ks) * 256);
                const esimd::simd<bf16, 128> Ab = Au.template bit_cast_view<bf16>();
                sc[hb][kb] = xmx::dpas<8, 8, float, float, bf16, bf16>(sc[hb][kb], B, Ab);
              }
            }
          }
#pragma unroll
        for (int hb = 0; hb < 2; ++hb)
#pragma unroll
          for (int kb = 0; kb < 2; ++kb)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) esimd::slm_block_store<float, 64>(kOffS + w * 2048 + (hb * 2 + kb) * 512 + hf * 256, sc[hb][kb].template select<64, 1>(hf * 64));
        esimd::barrier();

        // 3. softmax of this thread's 4 heads: sum the partials in fixed order, scale, mask, online max / sum; P (bf16, rounded once) and alpha go to SLM
        {
          const esimd::simd_mask<16> inv0 = ridx.template select<16, 1>(0) < 0, inv1 = ridx.template select<16, 1>(16) < 0;
          const int hb = (w * kHPT) >> 3;
          esimd::simd<float, 16> x[kHPT][2];
          esimd::simd<float, kHPT> tmv(ninf);
#pragma unroll
          for (int i = 0; i < kHPT; ++i) {
            const int m = ((w * kHPT) & 7) + i;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
              esimd::simd<float, 16> acc(0.f);
#pragma unroll
              for (int ww = 0; ww < kNW; ++ww) acc += esimd::slm_block_load<float, 16>(kOffS + ww * 2048 + (hb * 2 + kb) * 512 + m * 64);
              x[i][kb] = acc * a.scale;
            }
            x[i][0].merge(esimd::simd<float, 16>(ninf), inv0);
            x[i][1].merge(esimd::simd<float, 16>(ninf), inv1);
            const float tm0 = esimd::hmax<float, float, 16>(x[i][0]), tm1 = esimd::hmax<float, float, 16>(x[i][1]);
            tmv[i] = tm0 > tm1 ? tm0 : tm1;
          }
          const esimd::simd<float, kHPT> mn = esimd::max<float, kHPT>(mown, tmv);
          esimd::simd<float, kHPT> alpha = esimd::exp<float, kHPT>(mown - mn);
          alpha.merge(esimd::simd<float, kHPT>(1.f), mn == ninf);
          esimd::simd<float, kHPT> lsum(0.f);
#pragma unroll
          for (int i = 0; i < kHPT; ++i) {
            const int m = ((w * kHPT) & 7) + i;
            const float mh = mn[i];
            esimd::simd<float, 16> p0 = esimd::exp<float, 16>(x[i][0] - mh), p1 = esimd::exp<float, 16>(x[i][1] - mh);
            if (mh == ninf) { p0 = 0.f; p1 = 0.f; }
            lsum[i] = esimd::reduce<float>(p0 + p1, std::plus<>());
            esimd::simd<bf16, 16> b0 = p0, b1 = p1;
            esimd::slm_block_store<uint16_t, 16>(kOffP + (hb * 2 + 0) * 256 + m * 32, b0.template bit_cast_view<uint16_t>().read());
            esimd::slm_block_store<uint16_t, 16>(kOffP + (hb * 2 + 1) * 256 + m * 32, b1.template bit_cast_view<uint16_t>().read());
          }
          lown = lown * alpha + lsum;
          mown = mn;
          esimd::slm_scatter<float, kHPT>(esimd::simd<uint32_t, kHPT>(kOffA + w * kHPT * 4, 4u), alpha);
        }
        esimd::barrier();

        // 4. O = O * alpha + P V over this thread's dims
        {
          const esimd::simd<float, 16> alpha = esimd::slm_block_load<float, 16>(kOffA);
          if ((alpha != 1.f).any()) {
#pragma unroll
            for (int hb = 0; hb < 2; ++hb)
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                const float al = alpha[hb * 8 + m];
#pragma unroll
                for (int db = 0; db < kDBP; ++db) O[hb][db].template select<16, 1>(m * 16) = O[hb][db].template select<16, 1>(m * 16) * al;
              }
          }
        }
        esimd::simd<bf16, 128> PA[2][2];
#pragma unroll
        for (int hb = 0; hb < 2; ++hb)
#pragma unroll
          for (int ks2 = 0; ks2 < 2; ++ks2) {
            esimd::simd<uint16_t, 128> pu = esimd::slm_block_load<uint16_t, 128>(kOffP + (hb * 2 + ks2) * 256);
            PA[hb][ks2] = pu.template bit_cast_view<bf16>();
          }
#pragma unroll
          for (int ks2 = 0; ks2 < 2; ++ks2)
#pragma unroll
            for (int db = 0; db < kDBP; ++db) {
              const uint32_t vb = kOffV + (ks2 * 32 + w * kDBP + db) * 8 * 64;
              esimd::simd<uint32_t, 128> Bu;
              Bu.template select<64, 1>(0) = esimd::slm_block_load<uint32_t, 64>(vb);
              Bu.template select<64, 1>(64) = esimd::slm_block_load<uint32_t, 64>(vb + 256);
              const esimd::simd<bf16, 256> B = Bu.template bit_cast_view<bf16>();
#pragma unroll
              for (int hb = 0; hb < 2; ++hb) O[hb][db] = xmx::dpas<8, 8, float, float, bf16, bf16>(O[hb][db], B, PA[hb][ks2]);
            }
        // End-of-step barrier: all threads are done with this step's Vt / P / alpha / partial reads before the next step's stores begin (the argument for
        // omitting it was sound, but a barrier is cheaper than a proof the reviewers cannot test).
        esimd::barrier();
      }

      float *po = a.part_o + g * (kHG * kD);
#pragma unroll
      for (int hb = 0; hb < 2; ++hb)
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
          for (int db = 0; db < kDBP; ++db) esimd::block_store<float, 16>(po + (hb * 8 + m) * kD + w * kDPT + db * 16, O[hb][db].template select<16, 1>(m * 16));
      esimd::scatter<float, kHPT>(a.part_m + g * kHG + w * kHPT, esimd::simd<uint32_t, kHPT>(0, 4), mown);
      esimd::scatter<float, kHPT>(a.part_l + g * kHG + w * kHPT, esimd::simd<uint32_t, kHPT>(0, 4), lown);
    });
  });
}
}  // namespace xenithium::kernels::ds41
