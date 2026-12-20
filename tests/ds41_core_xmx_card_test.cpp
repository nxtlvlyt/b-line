// Xenithium · ds41 c727: ONE-CARD gate for the sparse attention core on XMX (attn_core_xmx.cpp) vs the exact scalar fast core (attn_core_fast.cpp, part_only).
// Random bf16 q / window / pool rows at the real shape (16 heads x 512 dims per group, 4 head groups, linear prefill window, selected compressed rows),
// partials of both kernels merged on the host (log-sum-exp over the splits) and compared: output (o / l) rel L2 <= 2e-3 (c677 rule), l and m relative error,
// then both timed. GPU label, not a default host gate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include "ds41/attn_core_xmx.hpp"
#include "ds41/attn.hpp"

using namespace xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;
namespace esimd = sycl::ext::intel::esimd;

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }

// c842-attn-fp4: cid_mode 0 = the c842 sparse disjoint-slice selections; 1 = a shared sliding window over the same pool
// (token t gets perm[t*stride .. +cid_w], so adjacent tokens share most rows, like the indexer's top-512 on a real prompt).
// full_time: after the part-only timing also time the FULL attn_core_fast call (part + merge): the scalar arm runs with the
// switch unset here, the XMX arm in the re-exec'd `fullx` process (XEN_DS41_CORE_XMX=1, one split + the shared merge).
struct Case { const char *name; int tokens, hgroups, nsplit, pos0, npool, ncid; float sigma; int cid_w = 512; bool fp4 = false; bool host_pool = false; int cid_sets = 1; int cid_mode = 0; int cid_stride = 0; bool full_time = false; };

int dispatch_check();
int bw_probe();
int main(int argc, char **argv) {
  if (argc > 1 && std::strcmp(argv[1], "dispatch") == 0) return dispatch_check();
  if (argc > 1 && std::strcmp(argv[1], "bw") == 0) return bw_probe();  // c842-attn-fp4: host-read bandwidth probe + link state
  const bool fullx = argc > 1 && std::strcmp(argv[1], "fullx") == 0;   // c842-attn-fp4: the XMX arm of the full-path (part+merge) timing
  const bool bench = argc > 1 && (std::strcmp(argv[1], "bench") == 0 || fullx);  // c840: only the 1M prompt-shape cases (A/B bench)
  if (!fullx) unsetenv("XEN_DS41_CORE_XMX");  // the reference must be the scalar core even when the shell has the switch on (attn_core_fast parses it once, before its first call)
  if (!fullx && core_xmx_enabled()) { std::printf("FAIL: scalar reference would take the XMX path\n"); return 1; }
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::printf("device: %s, local_mem %zu B, compute units %zu\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
              q.get_device().get_info<sycl::info::device::local_mem_size>(), q.get_device().get_info<sycl::info::device::max_compute_units>());
  std::mt19937_64 rng(0xc727);
  int fails = 0;
  const Case cases[] = {
      {"mid-ctx 4 groups split 5", 256, 4, 5, 4000, 8192, 512, 1.5f},
      {"early tokens (partial window, few ids)", 200, 4, 5, 0, 4096, 37, 1.5f},
      {"window only", 130, 4, 1, 10, 1024, 0, 1.5f},
      {"ids 1 of last tile", 96, 4, 3, 2000, 4096, 449, 2.0f},
      {"sharp softmax", 128, 4, 5, 6000, 8192, 512, 3.0f},
      {"chunk 2048", 2048, 4, 5, 30000, 16384, 512, 1.5f},
      {"chunk 2048 nsplit 1", 2048, 4, 1, 30000, 16384, 512, 1.5f},
      {"cid_w 500 = ncid (gather path)", 128, 4, 3, 3000, 4096, 500, 1.5f, 500},
      {"cid_w 500, ncid 487 (gather, partial)", 128, 4, 3, 3000, 4096, 487, 1.5f, 500},
      {"cid_w 64 = ncid (block path, full group)", 96, 4, 2, 3000, 4096, 64, 1.5f, 64},
      {"cid_w 100 = ncid (gather in 4th group)", 96, 4, 2, 3000, 4096, 100, 1.5f, 100},
      // c840: the 1M prompt-read shape: one 512-row chunk, one head group (16 heads) per card, 128-window + 512 selected = 640 keys per token,
      // nsplit 5 (the forward's core_split). The pool ids are random over 65536 rows (the attention cost does not depend on the context length).
      // split 1 / 2 are the candidate cheaper split counts: with a single split each group loads q once and walks all 10 tiles (the c727 2048-row
      // bench was 3.33x at split 1 vs 2.26x at split 5), so the XMX dispatch may prefer fewer splits than the scalar 5.
      {"BENCH 1M prompt chunk R=512 hg1 split5", 512, 1, 5, 30000, 65536, 512, 1.5f},
      {"BENCH 1M prompt chunk R=512 hg1 split10", 512, 1, 10, 30000, 65536, 512, 1.5f},
      {"BENCH 1M prompt chunk R=512 hg1 split1", 512, 1, 1, 30000, 65536, 512, 1.5f},
      {"BENCH 1M prompt chunk R=512 hg1 split2", 512, 1, 2, 30000, 65536, 512, 1.5f},
      {"BENCH prompt chunk R=512 hg4 split5", 512, 4, 5, 30000, 65536, 512, 1.5f},
      // c840: the 1M prompt-read KV format (XEN_DS41_KV_FP4 = nvfp4 compressed rows): the selected rows are nvfp4 (256 code bytes + 32 e4m3 scales,
      // block 16), the window rows stay bf16. The scalar core decodes the same rows with core_fp4_chunk, so the comparison is the XMX nvfp4 decode.
      {"BENCH nvfp4 pool 1M prompt chunk R=512 hg1 split5", 512, 1, 5, 30000, 65536, 512, 1.5f, 512, true},
      {"BENCH nvfp4 pool 1M prompt chunk R=512 hg1 split1", 512, 1, 1, 30000, 65536, 512, 1.5f, 512, true},
      // c842-attn-mlp: the 8x1M preset's HOST-ROW regime. Per layer the nvfp4 pool is ~500K rows (ratio 2: 151 MB) or ~1M rows (ratio 1: 302 MB) of
      // pinned host memory read over PCIe, and the selected rows are sparse and move from chunk to chunk. The earlier 65,536-row (18.9 MB) host pool
      // fits L3 and showed 1.00x; these use the real per-layer pool size, and cid_sets different selections cycled over the timed reps so the reads do
      // not stay L3-resident. pool_host stays false here: the bench compares the two kernels on the same host memory regardless of the dispatch guard.
      {"BENCH nvfp4 HOST pool 19 MB R=512 hg1 split1", 512, 1, 1, 30000, 65536, 512, 1.5f, 512, true, true, 1},
      {"BENCH nvfp4 HOST pool 151 MB sparse R=512 hg1 split1", 512, 1, 1, 30000, 524288, 512, 1.5f, 512, true, true, 8, 0, 0, true},
      {"BENCH nvfp4 HOST pool 302 MB sparse R=512 hg1 split1", 512, 1, 1, 30000, 1048576, 512, 1.5f, 512, true, true, 4, 0, 0, true},
      {"BENCH nvfp4 HOST pool 302 MB sparse R=512 hg1 split5", 512, 1, 5, 30000, 1048576, 512, 1.5f, 512, true, true, 4, 0, 0, true},
      {"BENCH nvfp4 VRAM pool 302 MB sparse R=512 hg1 split1", 512, 1, 1, 30000, 1048576, 512, 1.5f, 512, true, false, 4},
      // c842-attn-fp4: window-only layers (ratio 0, layers 0/1 of the model) at the same chunk shape: pins the W term in the
      // in-engine per-launch inversion (in-engine scalar W and XMX W).
      {"BENCH window only R=512 hg1 split1", 512, 1, 1, 30000, 1024, 0, 1.5f, 512, false, false, 1, 0, 0, true},
      {"BENCH window only R=512 hg1 split5", 512, 1, 5, 30000, 1024, 0, 1.5f, 512, false, false, 1, 0, 0, true},
      // c842-attn-fp4: shared-cid overlap probe. Does the GPU's 24 MiB L2 cache reads of pinned HOST memory? If a sliding cid
      // window (adjacent tokens share rows) is much faster than the disjoint 151 MB case, host reads are cacheable and the
      // real prompt's cid overlap (and explicit dedup) is a lever; if not, host rows are always a PCIe round trip.
      {"BENCH nvfp4 HOST pool 151 MB shared cid x8 (stride 64)", 512, 1, 1, 30000, 524288, 512, 1.5f, 512, true, true, 1, 1, 64, true},
      {"BENCH nvfp4 HOST pool 151 MB shared cid x32 (stride 8)", 512, 1, 1, 30000, 524288, 512, 1.5f, 512, true, true, 1, 1, 8, true},
      {"nvfp4 pool mid-ctx 4 groups split 5", 256, 4, 5, 4000, 8192, 512, 1.5f, 512, true},
      {"nvfp4 pool, partial ids (487 of 500)", 128, 4, 3, 3000, 4096, 487, 1.5f, 500, true},
  };
  for (const Case &c : cases) {
    const bool is_bench = std::strncmp(c.name, "BENCH", 5) == 0;
    if (is_bench != bench && !(bench && c.fp4)) continue;  // c840: the bench mode also runs the nvfp4-gate cases
    if (fullx && !c.full_time) continue;  // c842-attn-fp4: the fullx re-exec only times the full-path cases
    std::normal_distribution<float> nd(0.f, c.sigma);
    const int T = c.tokens, HG = c.hgroups, NS = c.nsplit, D = A::kD;
    const int rows = c.pos0 + T;  // window buffer rows, token t at position pos0 + t; key j of its window = row (max(0, p - 127)) + j
    std::vector<uint16_t> hq(static_cast<size_t>(T) * HG * 16 * D), hwin(static_cast<size_t>(rows) * D), hpool;
    for (auto &x : hq) x = bf(nd(rng));
    for (auto &x : hwin) x = bf(nd(rng));
    if (!c.fp4) { hpool.resize(static_cast<size_t>(c.npool) * D); for (auto &x : hpool) x = bf(nd(rng)); }
    // c840: nvfp4 pool rows (fq_fp4_block arithmetic: e2m1 codes x e4m3 block-16 scale, the same bytes kv_fp4.cpp's encoder writes).
    // c842-attn-mlp: encode straight from the RNG so a large pool needs no bf16 staging buffer (a 1M-row pool would be 1 GB).
    std::vector<uint8_t> hpoolq, hpools;
    if (c.fp4) {
      const size_t nrow = static_cast<size_t>(c.npool);
      hpoolq.resize(nrow * A::kKvQBytes); hpools.resize(nrow * A::kKvSBytes);
      for (size_t r = 0; r < nrow; ++r) {
        for (int b = 0; b < A::kD / 16; ++b) {
          float vals[16];
          for (int j = 0; j < 16; ++j) vals[j] = A::bf16f(bf(nd(rng)));
          float amax = 0.f;
          for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(vals[j]));
          amax = std::max(amax, 6.f * (1.0f / 512.0f));
          const float s = A::q_e4m3(amax / 6.f);
          hpools[r * A::kKvSBytes + b] = A::e4m3_byte(s);
          for (int j = 0; j < 16; j += 2) {
            uint8_t nb[2];
            for (int h = 0; h < 2; ++h) {
              float t = vals[j + h] / s;
              t = t > 6.f ? 6.f : (t < -6.f ? -6.f : t);
              nb[h] = A::e2m1_nib(A::q_e2m1(t));
            }
            hpoolq[r * A::kKvQBytes + (b * 16 + j) / 2] = static_cast<uint8_t>(nb[0] | (nb[1] << 4));
          }
        }
      }
    }
    std::vector<int64_t> hpos(T);
    const int CW = c.cid_w;
    const int CS = c.cid_sets;
    std::vector<int32_t> hcid(static_cast<size_t>(CS) * T * CW, -1), hn(static_cast<size_t>(CS) * T);
    for (int t = 0; t < T; ++t) hpos[t] = c.pos0 + t;
    if (c.ncid > 0 && c.cid_mode == 1) {
      // c842-attn-fp4: shared sliding-window selections: token t of set r reads perm[base .. base+cid_w) (sorted ascending).
      std::vector<int32_t> perm(c.npool);
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int r = 0; r < CS; ++r)
        for (int t = 0; t < T; ++t) {
          const int n = std::min(CW, std::max(1, c.ncid == CW ? CW : c.ncid - (t % 3)));
          const int64_t base = (static_cast<int64_t>(r) * T * c.cid_stride + static_cast<int64_t>(t) * c.cid_stride) % static_cast<int64_t>(c.npool - CW);
          std::vector<int32_t> ids(perm.begin() + static_cast<long>(base), perm.begin() + static_cast<long>(base) + n);
          std::sort(ids.begin(), ids.end());
          for (int i = 0; i < n; ++i) hcid[(static_cast<size_t>(r) * T + t) * CW + i] = ids[i];
          hn[static_cast<size_t>(r) * T + t] = n;
        }
    } else if (c.ncid > 0) {
      // c842-attn-mlp: one random permutation of the pool, dealt out in slices; cid set r is a different sparse selection over the same pool, so
      // cycling the sets in the timing loop makes the timed reads cold for a pool larger than L3.
      std::vector<int32_t> perm(c.npool);
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), rng);
      size_t off = 0;
      for (int r = 0; r < CS; ++r)
        for (int t = 0; t < T; ++t) {
          const int n = std::min(CW, std::max(1, c.ncid == CW ? CW : c.ncid - (t % 3)));
          if (off + static_cast<size_t>(n) > perm.size()) off = 0;
          std::vector<int32_t> ids(perm.begin() + static_cast<long>(off), perm.begin() + static_cast<long>(off) + n);
          off += static_cast<size_t>(n);
          std::sort(ids.begin(), ids.end());
          for (int i = 0; i < n; ++i) hcid[(static_cast<size_t>(r) * T + t) * CW + i] = ids[i];
          hn[static_cast<size_t>(r) * T + t] = n;
        }
    }
    auto dq = sycl::malloc_device<uint16_t>(hq.size(), q); auto dwin = sycl::malloc_device<uint16_t>(hwin.size(), q); auto dpool = sycl::malloc_device<uint16_t>(c.fp4 ? 1 : hpool.size(), q);
    // c842-attn-mlp: the pinned host pool is 256-byte aligned (as the engine's host arena pieces are) so the XMX kernel's 256 B row loads are aligned.
    auto dpoolq = c.fp4 ? (c.host_pool ? static_cast<uint8_t *>(sycl::aligned_alloc_host(256, hpoolq.size(), q)) : sycl::malloc_device<uint8_t>(hpoolq.size(), q)) : nullptr;
    auto dpools = c.fp4 ? (c.host_pool ? static_cast<uint8_t *>(sycl::aligned_alloc_host(256, hpools.size(), q)) : sycl::malloc_device<uint8_t>(hpools.size(), q)) : nullptr;
    auto dpos = sycl::malloc_device<int64_t>(T, q); auto dcid = sycl::malloc_device<int32_t>(hcid.size(), q); auto dn = sycl::malloc_device<int32_t>(hn.size(), q);
    const size_t groups = static_cast<size_t>(T) * HG * NS;
    auto po1 = sycl::malloc_device<float>(groups * 16 * D, q), po2 = sycl::malloc_device<float>(groups * 16 * D, q);
    auto pm1 = sycl::malloc_device<float>(groups * 16, q), pm2 = sycl::malloc_device<float>(groups * 16, q), pl1 = sycl::malloc_device<float>(groups * 16, q), pl2 = sycl::malloc_device<float>(groups * 16, q);
    q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dwin, hwin.data(), hwin.size() * 2);
    if (c.fp4) {
      if (c.host_pool) { std::memcpy(dpoolq, hpoolq.data(), hpoolq.size()); std::memcpy(dpools, hpools.data(), hpools.size()); }
      else { q.memcpy(dpoolq, hpoolq.data(), hpoolq.size()); q.memcpy(dpools, hpools.data(), hpools.size()); }
    } else q.memcpy(dpool, hpool.data(), hpool.size() * 2);
    q.memcpy(dpos, hpos.data(), T * 8); q.memcpy(dcid, hcid.data(), hcid.size() * 4); q.memcpy(dn, hn.data(), hn.size() * 4).wait();
    A::CoreArgs a;
    a.tokens = T; a.hgroups = HG; a.nsplit = NS; a.q = dq; a.pos = dpos; a.win_ring = false; a.win = dwin; a.win_tok_stride = 0; a.lin0 = 0;
    a.pool = c.fp4 ? nullptr : dpool; a.poolq = dpoolq; a.pools = dpools; a.pool_tok_stride = 0; a.cid = c.ncid ? dcid : nullptr; a.cid_w = CW; a.ncid = dn; a.scale = 1.0f / std::sqrt(512.f);
    a.round_p = true; a.part_only = true;
    if (c.fp4) std::printf("  pool nvfp4 %s: %d rows, code %zu MB + scale %zu MB, cid sets %d, base align %zu B\n", c.host_pool ? "HOST" : "VRAM", c.npool,
                           hpoolq.size() >> 20, hpools.size() >> 20, CS, static_cast<size_t>(reinterpret_cast<uintptr_t>(dpoolq) & 255));
    A::CoreArgs a1 = a, a2 = a;
    a1.part_o = po1; a1.part_m = pm1; a1.part_l = pl1; a2.part_o = po2; a2.part_m = pm2; a2.part_l = pl2;
    // c842-attn-mlp: rotate the cid set over the timed reps (cid_sets 1 = the same selection every rep, as before)
    auto set_rep = [&](int r) {
      if (c.ncid) {
        const size_t o = static_cast<size_t>(r % CS) * T;
        a1.cid = dcid + o * CW; a2.cid = a1.cid; a1.ncid = dn + o; a2.ncid = a1.ncid;
      }
    };
    set_rep(0);
    if (!core_xmx_supported(a)) { std::printf("FAIL %s: not supported\n", c.name); ++fails; continue; }
    attn_core_fast(q, a1).wait();     // XEN_DS41_CORE_XMX unset: the scalar core
    attn_core_xmx_part(q, a2).wait();
    std::vector<float> o1(groups * 16 * D), o2(o1.size()), m1(groups * 16), m2(m1.size()), l1(m1.size()), l2(m1.size());
    q.memcpy(o1.data(), po1, o1.size() * 4); q.memcpy(o2.data(), po2, o2.size() * 4); q.memcpy(m1.data(), pm1, m1.size() * 4); q.memcpy(m2.data(), pm2, m2.size() * 4);
    q.memcpy(l1.data(), pl1, l1.size() * 4); q.memcpy(l2.data(), pl2, l2.size() * 4).wait();
    // merge over splits per (token, head group, head), normalise
    double num = 0, den = 0, lerr = 0, merr = 0;
    long nonfin = 0, cnt = 0;
    for (size_t tg = 0; tg < static_cast<size_t>(T) * HG; ++tg)
      for (int h = 0; h < 16; ++h) {
        float M1 = -INFINITY, M2 = -INFINITY;
        for (int s = 0; s < NS; ++s) { M1 = std::max(M1, m1[(tg * NS + s) * 16 + h]); M2 = std::max(M2, m2[(tg * NS + s) * 16 + h]); }
        double L1 = 0, L2 = 0;
        std::vector<double> acc1(D, 0.0), acc2(D, 0.0);
        for (int s = 0; s < NS; ++s) {
          const size_t gi = tg * NS + s;
          const double w1 = m1[gi * 16 + h] == -INFINITY ? 0.0 : std::exp((double)m1[gi * 16 + h] - M1), w2 = m2[gi * 16 + h] == -INFINITY ? 0.0 : std::exp((double)m2[gi * 16 + h] - M2);
          L1 += w1 * l1[gi * 16 + h]; L2 += w2 * l2[gi * 16 + h];
          for (int d = 0; d < D; ++d) { acc1[d] += w1 * o1[(gi * 16 + h) * D + d]; acc2[d] += w2 * o2[(gi * 16 + h) * D + d]; }
        }
        if (!(std::isfinite(L2) && L2 > 0) && L1 > 0) ++nonfin;
        if (L1 > 0 && L2 > 0) {
          lerr = std::max(lerr, std::fabs(L1 - L2) / L1);
          merr = std::max(merr, (double)std::fabs(M1 - M2));
          for (int d = 0; d < D; ++d) { const double x1 = acc1[d] / L1, x2 = acc2[d] / L2; num += (x1 - x2) * (x1 - x2); den += x1 * x1; if (!std::isfinite(x2)) ++nonfin; }
        } else if ((L1 > 0) != (L2 > 0)) ++nonfin;
        ++cnt;
      }
    const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
    // timing
    auto timeit = [&](bool xmx) {
      for (int i = 0; i < 2; ++i) { set_rep(i); (xmx ? attn_core_xmx_part(q, a2) : attn_core_fast(q, a1)).wait(); }
    const auto t0 = std::chrono::steady_clock::now();
      const int it = bench ? 16 : 8;
      for (int i = 0; i < it; ++i) { set_rep(i); (xmx ? attn_core_xmx_part(q, a2) : attn_core_fast(q, a1)).wait(); }
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / it;
    };
    const double ts = timeit(false), tx = timeit(true);
    // c842-attn-fp4: in the `fullx` re-exec (XEN_DS41_CORE_XMX=1) the "scalar" arm also takes the XMX path, so only the XMX arm is valid there
    const bool ok = fullx ? (nonfin == 0) : (rel <= 2e-3 && nonfin == 0 && lerr <= 1e-3 && merr <= 1e-3);
    std::printf("%s %-40s rel_L2 %.3e  l_relerr_max %.2e  m_abs_max %.2e  nonfinite/mismatch %ld  %s %.3f ms  xmx %.3f ms  (%.2fx)\n", ok ? "PASS" : "FAIL", c.name, rel, lerr, merr, nonfin,
                fullx ? "(xmx)" : "scalar", ts, tx, ts / tx);
    if (!ok) ++fails;
    if (c.full_time) {  // c842-attn-fp4: part + merge, the quantity the engine's `attention core` phase actually measures
      auto dsink = sycl::malloc_device<float>(16, q), dinv = sycl::malloc_device<float>(32, q);
      auto dout = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * HG * 16 * D, q);
      q.memset(dsink, 0, 16 * 4); q.memset(dinv, 0, 32 * 4); q.memset(dout, 0, static_cast<size_t>(T) * HG * 16 * D * 2);
      A::CoreArgs af = a; af.part_only = false; af.sink = dsink; af.inv = dinv; af.out = dout; af.inv_rope = false; af.fq_o = false;
      auto timefull = [&]() {
        for (int i = 0; i < 2; ++i) { set_rep(i); attn_core_fast(q, af).wait(); }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 8; ++i) { set_rep(i); attn_core_fast(q, af).wait(); }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8;
      };
      const double tf = timefull();
      std::printf("      FULL (part+merge) %-4s nsplit %d: %.3f ms  (merge = %.3f ms over the part-only time)\n", fullx ? "XMX" : "scalar",
                  fullx ? 1 : NS, tf, tf - (fullx ? tx : ts));
      sycl::free(dsink, q); sycl::free(dinv, q); sycl::free(dout, q);
    }
    sycl::free(dq, q); sycl::free(dwin, q); sycl::free(dpool, q); sycl::free(dpos, q); sycl::free(dcid, q); sycl::free(dn, q);
    sycl::free(po1, q); sycl::free(po2, q); sycl::free(pm1, q); sycl::free(pm2, q); sycl::free(pl1, q); sycl::free(pl2, q);
    if (dpoolq) sycl::free(dpoolq, q);
    if (dpools) sycl::free(dpools, q);
  }
  std::printf(fails ? "RESULT FAIL (%d)\n" : "RESULT PASS (%d fails)\n", fails);
  if (fails) return 1;
  if (bench && !fullx) {  // c842-attn-fp4: re-exec for the XMX arm of the full-path (part+merge) timing
    setenv("XEN_DS41_CORE_XMX", "1", 1);
    std::fflush(stdout);
    char arg0[] = "fullx", a0[] = "x";
    char *av[] = {a0, arg0, nullptr};
    execv("/proc/self/exe", av);
    std::printf("FAIL: re-exec for the full-path XMX arm failed\n");
    return 1;
  }
  // phase 2: the production dispatch. Re-exec this binary with XEN_DS41_CORE_XMX=1 (the switch is parsed once per process) and check that attn_core_fast takes the XMX path.
  setenv("XEN_DS41_CORE_XMX", "1", 1);
  std::fflush(stdout);
  char arg0[] = "dispatch";
  char *av[] = {argv[0], arg0, nullptr};
  execv("/proc/self/exe", av);
  std::printf("FAIL: re-exec for the dispatch check failed\n");
  return 1;
}

// attn_core_fast with XEN_DS41_CORE_XMX=1 must launch the XMX part kernel for a prefill call (round_p, linear window, bf16 pool) and produce partials equal to a direct XMX call
int dispatch_check() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  if (!core_xmx_enabled()) { std::printf("FAIL dispatch: switch not on\n"); return 1; }
  std::mt19937_64 rng(7); std::normal_distribution<float> nd(0.f, 1.5f);
  const int T = 64, HG = 2, NS = 3, D = A::kD, CW = 100, rows = 2000 + T, npool = 1024;
  std::vector<uint16_t> hq(static_cast<size_t>(T) * HG * 16 * D), hwin(static_cast<size_t>(rows) * D), hpool(static_cast<size_t>(npool) * D);
  for (auto &x : hq) x = bf(nd(rng));
  for (auto &x : hwin) x = bf(nd(rng));
  for (auto &x : hpool) x = bf(nd(rng));
  std::vector<int64_t> hpos(T); std::vector<int32_t> hcid(static_cast<size_t>(T) * CW), hn(T, CW);
  for (int t = 0; t < T; ++t) { hpos[t] = 2000 + t; for (int i = 0; i < CW; ++i) hcid[static_cast<size_t>(t) * CW + i] = i * 9; }
  auto dq = sycl::malloc_device<uint16_t>(hq.size(), q); auto dwin = sycl::malloc_device<uint16_t>(hwin.size(), q); auto dpool = sycl::malloc_device<uint16_t>(hpool.size(), q);
  auto dpos = sycl::malloc_device<int64_t>(T, q); auto dcid = sycl::malloc_device<int32_t>(hcid.size(), q); auto dn = sycl::malloc_device<int32_t>(T, q);
  const size_t groups = static_cast<size_t>(T) * HG * NS;
  auto po1 = sycl::malloc_device<float>(groups * 16 * D, q), po2 = sycl::malloc_device<float>(groups * 16 * D, q);
  auto pm1 = sycl::malloc_device<float>(groups * 16, q), pm2 = sycl::malloc_device<float>(groups * 16, q), pl1 = sycl::malloc_device<float>(groups * 16, q), pl2 = sycl::malloc_device<float>(groups * 16, q);
  q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dwin, hwin.data(), hwin.size() * 2); q.memcpy(dpool, hpool.data(), hpool.size() * 2);
  q.memcpy(dpos, hpos.data(), T * 8); q.memcpy(dcid, hcid.data(), hcid.size() * 4); q.memcpy(dn, hn.data(), T * 4).wait();
  A::CoreArgs a;
  a.tokens = T; a.hgroups = HG; a.nsplit = NS; a.q = dq; a.pos = dpos; a.win_ring = false; a.win = dwin; a.pool = dpool; a.cid = dcid; a.cid_w = CW; a.ncid = dn;
  a.scale = 1.0f / std::sqrt(512.f); a.round_p = true; a.part_only = true;
  A::CoreArgs a1 = a, a2 = a;
  a1.part_o = po1; a1.part_m = pm1; a1.part_l = pl1; a2.part_o = po2; a2.part_m = pm2; a2.part_l = pl2;
  a2.nsplit = 1;  // c840: attn_core_fast puts the XMX part on one split; the direct reference call uses the same split
  const uint64_t c0 = core_xmx_launch_count();
  attn_core_fast(q, a1).wait();
  const uint64_t c1 = core_xmx_launch_count();
  attn_core_xmx_part(q, a2).wait();
  std::vector<float> o1(groups * 16 * D), o2(o1.size());
  q.memcpy(o1.data(), po1, o1.size() * 4); q.memcpy(o2.data(), po2, o2.size() * 4).wait();
  const size_t used = static_cast<size_t>(T) * HG * 16 * D;  // the one-split partials both calls write (the scratch is sized for NS splits)
  const bool took = c1 == c0 + 1, same = std::memcmp(o1.data(), o2.data(), used * 4) == 0;
  std::printf("%s dispatch: attn_core_fast with XEN_DS41_CORE_XMX=1 took the XMX kernel (launch count %llu -> %llu), partials identical to a direct XMX call: %s\n", took && same ? "PASS" : "FAIL",
              (unsigned long long)c0, (unsigned long long)c1, same ? "yes" : "no");

  // c842-attn-mlp: the 8x1M preset's nvfp4 + HOST rows. After the batched nvfp4 K-load the XMX core is ALLOWED on the pinned-host pool:
  // XEN_DS41_CORE_XMX=1 with pool_host=true and an nvfp4 pool must take the XMX kernel (launch count +1), and the full output must equal the
  // same call with pool_host=false on the same host pointers byte-identically. The scalar-vs-XMX numerics on the host pool are in the main
  // gate above (HOST 19/151/302 MB cases, relL2 <= 2e-3). A bf16 pool in host memory (not produced by the engine: XEN_DS41_KV_HOST requires
  // nvfp4) stays refused by the dispatch and runs the scalar fast core.
  std::vector<uint8_t> hp_q(static_cast<size_t>(npool) * A::kKvQBytes), hp_s(static_cast<size_t>(npool) * A::kKvSBytes);
  for (int r = 0; r < npool; ++r) {
    float row[A::kD];
    for (int d = 0; d < A::kD; ++d) row[d] = A::bf16f(hpool[static_cast<size_t>(r) * A::kD + d]);
    for (int b = 0; b < A::kD / 16; ++b) {
      float amax = 0.f;
      for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(row[b * 16 + j]));
      amax = std::max(amax, 6.f * (1.0f / 512.0f));
      const float sc = A::q_e4m3(amax / 6.f);
      hp_s[static_cast<size_t>(r) * A::kKvSBytes + b] = A::e4m3_byte(sc);
      for (int j = 0; j < 16; j += 2) {
        uint8_t nb[2];
        for (int h = 0; h < 2; ++h) {
          float t = row[b * 16 + j + h] / sc;
          t = t > 6.f ? 6.f : (t < -6.f ? -6.f : t);
          nb[h] = A::e2m1_nib(A::q_e2m1(t));
        }
        hp_q[static_cast<size_t>(r) * A::kKvQBytes + (b * 16 + j) / 2] = static_cast<uint8_t>(nb[0] | (nb[1] << 4));
      }
    }
  }
  uint8_t *hq_host = static_cast<uint8_t *>(sycl::aligned_alloc_host(256, hp_q.size(), q)), *hs_host = static_cast<uint8_t *>(sycl::aligned_alloc_host(256, hp_s.size(), q));
  std::memcpy(hq_host, hp_q.data(), hp_q.size()); std::memcpy(hs_host, hp_s.data(), hp_s.size());
  auto dsink = sycl::malloc_device<float>(16, q), dinv = sycl::malloc_device<float>(32, q);
  auto dout1 = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * HG * 16 * D, q), dout2 = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * HG * 16 * D, q);
  { std::vector<float> sk(16, -1.0f), iv(32); for (int i = 0; i < 32; ++i) iv[i] = 0.01f * static_cast<float>(i + 1);
    q.memcpy(dsink, sk.data(), 64); q.memcpy(dinv, iv.data(), 128).wait(); }
  A::CoreArgs ha = a;  // same q / window / cid / ncid; nvfp4 pool in aligned HOST memory, pool_host set
  ha.pool = nullptr; ha.poolq = hq_host; ha.pools = hs_host; ha.pool_host = true;
  ha.part_only = false; ha.sink = dsink; ha.inv = dinv; ha.out = dout1;
  ha.part_o = po1; ha.part_m = pm1; ha.part_l = pl1;
  const bool hsup = core_xmx_supported(ha);
  const uint64_t cc0 = core_xmx_launch_count();
  attn_core_fast(q, ha).wait();  // switch on: the nvfp4 host pool takes the XMX path
  const uint64_t cc1 = core_xmx_launch_count();
  A::CoreArgs hax = ha; hax.pool_host = false; hax.out = dout2; hax.part_o = po2; hax.part_m = pm2; hax.part_l = pl2;
  const bool xsup = core_xmx_supported(hax);
  const uint64_t cc2 = core_xmx_launch_count();
  attn_core_fast(q, hax).wait();  // same host pointers, pool_host=false
  const uint64_t cc3 = core_xmx_launch_count();
  const size_t nout = static_cast<size_t>(T) * HG * 16 * D;
  std::vector<uint16_t> ho1(nout), ho2(nout);
  q.memcpy(ho1.data(), dout1, nout * 2); q.memcpy(ho2.data(), dout2, nout * 2).wait();
  long bad = 0;
  for (size_t i = 0; i < nout; ++i) if (!std::isfinite(A::bf16f(ho1[i])) || !std::isfinite(A::bf16f(ho2[i]))) ++bad;
  const bool host_same = std::memcmp(ho1.data(), ho2.data(), nout * 2) == 0;
  const bool host_took = hsup && cc1 == cc0 + 1 && xsup && cc3 == cc2 + 1 && host_same && bad == 0;
  std::printf("%s host-pool nvfp4 dispatch: XEN_DS41_CORE_XMX=1 with pool_host: supported=%d, attn_core_fast took the XMX kernel (launch count %llu -> %llu); pool_host=0 on the same inputs: supported=%d (launch %llu -> %llu); outputs identical: %s, nonfinite %ld\n",
              host_took ? "PASS" : "FAIL", hsup ? 1 : 0, (unsigned long long)cc0, (unsigned long long)cc1, xsup ? 1 : 0, (unsigned long long)cc2, (unsigned long long)cc3, host_same ? "yes" : "no", bad);
  // bf16 pool in pinned host memory stays guarded (the 2-row bf16 K load was not re-measured on host rows): scalar fallback, launch count unchanged.
  uint16_t *hpool_host = static_cast<uint16_t *>(sycl::aligned_alloc_host(256, hpool.size() * 2, q));
  std::memcpy(hpool_host, hpool.data(), hpool.size() * 2);
  A::CoreArgs hb = a; hb.pool = hpool_host; hb.pool_host = true; hb.ncid = dn; hb.part_o = po1; hb.part_m = pm1; hb.part_l = pl1;
  const bool bsup = core_xmx_supported(hb);
  const uint64_t bc0 = core_xmx_launch_count();
  attn_core_fast(q, hb).wait();
  const uint64_t bc1 = core_xmx_launch_count();
  const bool bguard = !bsup && bc1 == bc0;
  std::printf("%s bf16 host-pool guard: XEN_DS41_CORE_XMX=1 with a bf16 pool in pinned host memory: XMX refused (supported=%d), scalar core (launch count %llu -> %llu)\n",
              bguard ? "PASS" : "FAIL", bsup ? 1 : 0, (unsigned long long)bc0, (unsigned long long)bc1);
  // c842-attn-fp4: a WINDOW-ONLY layer on the host-tier sequence (compress ratio 0 = layers 0 and 1: pool / poolq / cid all null, pool_host
  // true) must take the XMX core now: the host-pool clause only refuses a host POOL. The 1M host read's launch log showed these two layers were
  // scalar (145,168 launches = layers 2..39). Gate: supported=1, launch count +1, finite output.
  A::CoreArgs hw = ha;
  hw.pool = nullptr; hw.poolq = nullptr; hw.pools = nullptr; hw.cid = nullptr; hw.ncid = dn; hw.pool_host = true;
  hw.out = dout2; hw.part_o = po2; hw.part_m = pm2; hw.part_l = pl2;
  const bool wsup = core_xmx_supported(hw);
  const uint64_t wc0 = core_xmx_launch_count();
  attn_core_fast(q, hw).wait();
  const uint64_t wc1 = core_xmx_launch_count();
  bool wfin = true;
  {
    std::vector<uint16_t> ho(nout);
    q.memcpy(ho.data(), dout2, nout * 2).wait();
    for (size_t i = 0; i < nout; ++i)
      if (!std::isfinite(A::bf16f(ho[i]))) { wfin = false; break; }
  }
  const bool window_only = wsup && wc1 == wc0 + 1 && wfin;
  std::printf("%s window-only host-tier dispatch: XEN_DS41_CORE_XMX=1 with pool_host and NO pool/poolq/cid: supported=%d, attn_core_fast took the XMX kernel (launch count %llu -> %llu), output finite: %s\n",
              window_only ? "PASS" : "FAIL", wsup ? 1 : 0, (unsigned long long)wc0, (unsigned long long)wc1, wfin ? "yes" : "no");
  return took && same && host_took && bguard && window_only ? 0 : 1;
}

// c842-attn-fp4: host-read bandwidth probe. The same 75.5 MB payload as one attention launch (512 tokens x 512 rows x 288 B) read
// from pinned host memory with no decode / DPAS / SLM, in three layouts:
//   - the kernel's own sparse cid pattern (512 work-groups x 8 threads, 20 steps x 4 rows, 4 cid sets cycled);
//   - contiguous streaming reads with 512 / 4096 / 16384 work-groups x 8 threads.
// If every pattern lands at the same ms, 12 GB/s is the Gen4 x8 link wire ceiling (the bench XMX result is already at it); if the
// high-group-count patterns are faster, the attention kernel is occupancy/MLP limited and there is headroom. Also prints the PCIe
// link width of the B70 root ports while loaded (sysfs).
class BwCidReadK;
class BwStreamReadK;
namespace {
std::vector<int> read_link_widths() {
  std::vector<int> out;
  for (const char *bdf : {"83:00.0", "87:00.0", "8b:00.0", "8f:00.0", "c3:00.0", "c7:00.0", "cb:00.0", "cf:00.0", "03:00.0", "07:00.0", "44:00.0", "48:00.0", "d3:00.0"}) {
    std::string p = std::string("/sys/bus/pci/devices/0000:") + bdf + "/current_link_width";
    std::FILE *f = std::fopen(p.c_str(), "r");
    if (!f) continue;
    int w = 0;
    if (std::fscanf(f, "%d", &w) == 1) out.push_back(w);
    std::fclose(f);
  }
  return out;
}
}  // namespace

int bw_probe() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  const int ROWS = 1048576;
  const size_t codeB = static_cast<size_t>(ROWS) * 256, scaleB = static_cast<size_t>(ROWS) * 32;
  uint8_t *hq = static_cast<uint8_t *>(sycl::aligned_alloc_host(256, codeB, q));
  uint8_t *hs = static_cast<uint8_t *>(sycl::aligned_alloc_host(256, scaleB, q));
  for (size_t i = 0; i < codeB; i += 4096) hq[i] = static_cast<uint8_t>(i * 131u);
  for (size_t i = 0; i < scaleB; i += 4096) hs[i] = static_cast<uint8_t>(i * 17u);
  const int T = 512, CW = 512, CS = 4;
  std::mt19937_64 rng(0xb0b);
  std::vector<int32_t> perm(ROWS);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int32_t> hcid(static_cast<size_t>(CS) * T * CW);
  {
    size_t off = 0;
    for (int r = 0; r < CS; ++r)
      for (int t = 0; t < T; ++t) {
        std::vector<int32_t> ids(perm.begin() + static_cast<long>(off), perm.begin() + static_cast<long>(off) + CW);
        std::sort(ids.begin(), ids.end());
        for (int i = 0; i < CW; ++i) hcid[(static_cast<size_t>(r) * T + t) * CW + i] = ids[i];
        off += CW;
      }
  }
  auto dcid = sycl::malloc_device<int32_t>(hcid.size(), q);
  auto dout = sycl::malloc_device<uint32_t>(static_cast<size_t>(16384) * 8 * 8, q);
  q.memcpy(dcid, hcid.data(), hcid.size() * 4).wait();
  const double payload = static_cast<double>(T) * CW * 288.0;  // 75.5 MB
  auto bench_one = [&](const char *label, const std::function<void(int)> &launch) {
    for (int i = 0; i < 2; ++i) { launch(i); q.wait(); }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 8; ++i) launch(i);
    q.wait();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8;
    std::printf("BW %-52s %.3f ms  %.2f GB/s payload (75.5 MB)\n", label, ms, payload / (ms * 1e6));
  };
  bench_one("cid read, kernel pattern (512 g x 8 t, 20 x 4 rows)", [&](int rep) {
    const int r = rep & (CS - 1);
    q.parallel_for<BwCidReadK>(sycl::nd_range<1>(static_cast<size_t>(T) * 8, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int w = static_cast<int>(it.get_local_id(0)), g = static_cast<int>(it.get_group(0));
      esimd::simd<uint32_t, 8> acc(0u);
      const int32_t *cid = dcid + (static_cast<size_t>(r) * T + g) * CW;
      for (int s = 0; s < 16; ++s) {  // 16 steps x 32 rows = the 512 selected rows (the window steps read VRAM, not host)
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int row = cid[s * 32 + w * 4 + rr];
          esimd::simd<uint32_t, 64> c = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(hq + static_cast<size_t>(row) * 256));
          esimd::simd<uint32_t, 8> sc = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(hs + static_cast<size_t>(row) * 32));
#pragma unroll
          for (int k = 0; k < 8; ++k) acc ^= c.template select<8, 1>(k * 8);
          acc ^= sc;
        }
      }
      esimd::block_store<uint32_t, 8>(dout + (static_cast<size_t>(g) * 8 + w) * 8, acc);
    });
  });
  auto stream_case = [&](const char *label, int groups, int rows_pt) {
    bench_one(label, [&](int) {
      q.parallel_for<BwStreamReadK>(sycl::nd_range<1>(static_cast<size_t>(groups) * 8, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int w = static_cast<int>(it.get_local_id(0)), g = static_cast<int>(it.get_group(0));
        const int64_t tid = static_cast<int64_t>(g) * 8 + w;
        esimd::simd<uint32_t, 8> acc(0u);
        for (int rr = 0; rr < rows_pt; ++rr) {
          const int64_t row = tid * rows_pt + rr;
          esimd::simd<uint32_t, 64> c = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(hq + static_cast<size_t>(row) * 256));
          esimd::simd<uint32_t, 8> sc = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(hs + static_cast<size_t>(row) * 32));
#pragma unroll
          for (int k = 0; k < 8; ++k) acc ^= c.template select<8, 1>(k * 8);
          acc ^= sc;
        }
        esimd::block_store<uint32_t, 8>(dout + tid * 8, acc);
      });
    });
  };
  stream_case("stream contiguous (512 g x 8 t x 64 rows)", 512, 64);
  stream_case("stream contiguous (4096 g x 8 t x 8 rows)", 4096, 8);
  stream_case("stream contiguous (16384 g x 8 t x 2 rows)", 16384, 2);
  {
    const std::vector<int> lw = read_link_widths();
    std::printf("BW PCIe current_link_width of the B70 endpoints after the reads:");
    for (int w : lw) std::printf(" %d", w);
    std::printf("\n");
  }
  sycl::free(hq, q); sycl::free(hs, q); sycl::free(dcid, q); sycl::free(dout, q);
  return 0;
}
