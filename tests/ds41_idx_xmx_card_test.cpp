// Xenithium · ds41 c707/c842: ONE-CARD gate for the XMX indexer score (idx_xmx.cpp) vs the exact scalar kernel attn_idx_score_fast.
// Random bf16 q / keys / weights at the real shape (32 heads x 128 dims), causal-like visible rows per token, widths that are and are not multiples of 16,
// plus the tied / near-tied cases of the c842 exact-rescore band (duplicated key rows; q = 0 -> every score equal).
// Checks: invisible rows are -inf in both; score rel L2 <= 2e-3 (c677 rule); tm / bm / bk are exactly the keys of the XMX kernel's own scores (internal consistency)
// and equal the scalar kernel's in the share of tiles reported; the XMX top-512 / block selection BEFORE the rescore (the c840 behaviour, reported as
// ids differing from scalar) and AFTER it (c842: the ids, nvalid, cblk and ncblk must be IDENTICAL to the scalar path, every selected row's score / tile / block
// key must be bit-identical to scalar, and every row the rescore left approximate must be strictly below the exact k-th key ); times scalar, XMX and XMX+rescore.
// GPU label, not a default host gate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <unistd.h>

#include <sycl/sycl.hpp>

#include "ds41/attn_index_fast.hpp"
#include "ds41/idx_xmx.hpp"

using namespace xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }
static uint32_t skey(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

int dispatch_check();
int main(int argc, char **argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;  // c840: only the 1M-width cases (A/B bench)
  if (argc > 1 && std::strcmp(argv[1], "dispatch") == 0) { setenv("XEN_DS41_IDX_XMX", "1", 1); return dispatch_check(); }
  setenv("XEN_DS41_IDX_XMX", "0", 1);  // before the first dispatch (parsed once): attn_idx_score_fast is the SCALAR reference here
  if (idx_xmx_enabled()) { std::printf("FAIL: scalar reference would take the XMX path\n"); return 1; }
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::mt19937_64 rng(0xc707);
  std::normal_distribution<float> nd(0.f, 1.f);
  int fails = 0;
  // kind: 0 random keys; 1 duplicated key rows (24 base rows, residue 0 = the base, residue 1 = the base with one bf16 element +1 ulp -> heavy exact ties
  // and a near-tie pair; the top-512 are a block of equal scores); 2 q = 0 (every score exactly 0 -> the whole row is one tie).
  struct Case { int tokens, width; int base_vis; bool fp4 = false; int kind = 0; };
  for (const Case c : {Case{40, 300, 1}, Case{40, 300, 63}, Case{40, 300, 64}, Case{40, 300, 65}, Case{37, 100, 40}, Case{64, 4093, 3000}, Case{256, 8192, 6000}, Case{128, 32768, 30000},
                       // c842: tied cases (non-bench widths)
                       Case{32, 65536, 60000, false, 1}, Case{16, 65536, 60000, false, 2},
                       // c840: the 1M prompt-read indexer shape: XEN_DS41_IDX_TILE=64 tokens per score call, ratio-2 layer width 524288 and ratio-1 layer 20 width 1048576
                       // (matching width / stride; the host fill and comparison dominate the test time, not the kernels)
                       Case{64, 524288, 524288}, Case{64, 1048576, 1048576},
                       // c840: the 1M prompt-read KV format (XEN_DS41_KV_FP4 index keys: 64 code bytes + 4 e8m0 scales per 128-dim row)
                       Case{64, 4096, 3000, true}, Case{64, 524288, 524288, true}, Case{64, 1048576, 1048576, true},
                       // c842: the tied cases at the 1M shape (heavy ties: the whole top-512 is one equal-score block)
                       Case{8, 1048576, 1048576, false, 1}, Case{8, 524288, 524288, true, 1}}) {
    const bool is_bench = c.width >= 500000;
    if (is_bench != bench) continue;
    const int T = c.tokens, W = c.width, H = 32, D = 128;
    std::vector<uint16_t> hq(static_cast<size_t>(T) * H * D), hk(static_cast<size_t>(W) * D), hw(static_cast<size_t>(T) * H);
    for (auto &x : hq) x = bf(nd(rng) * 0.3f);
    for (auto &x : hw) x = bf(std::fabs(nd(rng)));
    if (c.kind == 2) std::fill(hq.begin(), hq.end(), static_cast<uint16_t>(0));  // q = 0: every score exactly 0
    if (c.kind == 1) {  // 24 base rows; row r = base[r % 24]; base[1] = base[0] with element 0 +1 bf16 ulp
      const int nb = 24;
      std::vector<uint16_t> base(static_cast<size_t>(nb) * A::kIdxDim);
      for (auto &x : base) x = bf(nd(rng) * 0.3f);
      base[A::kIdxDim] = static_cast<uint16_t>(base[0] + 1);  // (positive bf16 ~0.3: +1 is the next magnitude)
      for (int r = 0; r < W; ++r) std::memcpy(&hk[static_cast<size_t>(r) * A::kIdxDim], &base[static_cast<size_t>(r % nb) * A::kIdxDim], A::kIdxDim * 2);
    } else {
      for (auto &x : hk) x = bf(nd(rng) * 0.3f);
    }
    // c840: nvfp4 index keys (fp4_enc_block: e2m1 codes x e8m0 block-32 scale, the same bytes kv_fp4.cpp's encoder writes)
    std::vector<uint8_t> hkq, hks;
    if (c.fp4) {
      hkq.resize(static_cast<size_t>(W) * A::kIdxQBytes); hks.resize(static_cast<size_t>(W) * A::kIdxSBytes);
      for (int r = 0; r < W; ++r) {
        float row[A::kIdxDim];
        for (int d = 0; d < A::kIdxDim; ++d) row[d] = A::bf16f(hk[static_cast<size_t>(r) * A::kIdxDim + d]);
        for (int b = 0; b < A::kIdxDim / 32; ++b)
          A::fp4_enc_block(row + b * 32, 32, false, &hkq[static_cast<size_t>(r) * A::kIdxQBytes + b * 16], &hks[static_cast<size_t>(r) * A::kIdxSBytes + b]);
      }
    }
    std::vector<int32_t> hv(T);
    for (int t = 0; t < T; ++t) hv[t] = std::min(W, c.base_vis + t);
    const int64_t stride = ((W + 127) / 128) * 128;
    const int64_t tmst = (stride + 15) / 16, bkst = (stride + 7) / 8;
    const int blocks = std::min((W + 7) / 8, 2048);
    auto dq = sycl::malloc_device<uint16_t>(hq.size(), q); auto dk = sycl::malloc_device<uint16_t>(c.fp4 ? 1 : hk.size(), q); auto dw = sycl::malloc_device<uint16_t>(hw.size(), q);
    auto dkq = c.fp4 ? sycl::malloc_device<uint8_t>(hkq.size(), q) : nullptr, dks = c.fp4 ? sycl::malloc_device<uint8_t>(hks.size(), q) : nullptr;
    auto dv = sycl::malloc_device<int32_t>(T, q);
    auto ds = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q), ds2 = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q);
    auto tm1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q), tm2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q);
    auto bm1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q), bm2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q);
    auto bk1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * bkst, q), bk2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * bkst, q);
    auto id1 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * 512, q), id2 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * 512, q), id3 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * 512, q);
    auto nv1 = sycl::malloc_device<int32_t>(T, q), nv2 = sycl::malloc_device<int32_t>(T, q), nv3 = sycl::malloc_device<int32_t>(T, q);
    auto cb1 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * blocks, q), cb2 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * blocks, q), cb3 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * blocks, q);
    auto ncb1 = sycl::malloc_device<int32_t>(T, q), ncb2 = sycl::malloc_device<int32_t>(T, q), ncb3 = sycl::malloc_device<int32_t>(T, q);
    auto dstats = sycl::malloc_device<uint32_t>(2, q);
    q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dw, hw.data(), hw.size() * 2); q.memcpy(dv, hv.data(), T * 4);
    if (c.fp4) { q.memcpy(dkq, hkq.data(), hkq.size()); q.memcpy(dks, hks.data(), hks.size()); } else q.memcpy(dk, hk.data(), hk.size() * 2);
    q.memset(dstats, 0, 8);
    q.wait();
    A::IdxScoreArgs a;
    a.tokens = T; a.q = dq; a.w = dw; a.wscale = 1.0f / std::sqrt(128.f) / std::sqrt(32.f); a.keys = c.fp4 ? nullptr : dk; a.keysq = dkq; a.keyss = dks;
    a.keys_tok_stride = 0; a.width = W; a.visible = dv; a.score = ds; a.stride = stride; a.topk = 512; a.blocks = 2048;
    attn_idx_score_fast(q, a, tm1, bm1, bk1).wait();  // XEN_DS41_IDX_XMX unset in the test environment: the scalar path
    A::IdxScoreArgs b = a; b.score = ds2;
    attn_idx_score_xmx(q, b, tm2, bm2, bk2).wait();  // raw XMX (the c840 behaviour, before the rescore)
    std::vector<float> s1(static_cast<size_t>(T) * stride), s2(s1.size());
    std::vector<uint32_t> t1(static_cast<size_t>(T) * tmst), t2(t1.size()), m1(t1.size()), m2(t1.size()), k1(static_cast<size_t>(T) * bkst), k2(k1.size());
    q.memcpy(s1.data(), ds, s1.size() * 4); q.memcpy(s2.data(), ds2, s2.size() * 4); q.memcpy(t1.data(), tm1, t1.size() * 4); q.memcpy(t2.data(), tm2, t2.size() * 4);
    q.memcpy(m1.data(), bm1, m1.size() * 4); q.memcpy(m2.data(), bm2, m2.size() * 4); q.memcpy(k1.data(), bk1, k1.size() * 4); q.memcpy(k2.data(), bk2, k2.size() * 4).wait();
    double ssq = 0, ssd = 0; long inf_bad = 0, nvis = 0;
    for (int t = 0; t < T; ++t)
      for (int r = 0; r < W; ++r) {
        const float x = s1[static_cast<size_t>(t) * stride + r], y = s2[static_cast<size_t>(t) * stride + r];
        if (r >= hv[t]) { if (!(std::isinf(x) && std::isinf(y) && x < 0 && y < 0)) ++inf_bad; continue; }
        ++nvis; ssq += double(x) * x; ssd += (double(x) - y) * (double(x) - y);
      }
    const double rel = std::sqrt(ssd / std::max(ssq, 1e-30));
    // internal consistency of the XMX kernel's tm / bk against its own scores (raw, before the rescore)
    long tm_bad = 0, bk_bad = 0, tm_same = 0, tm_tot = 0;
    for (int t = 0; t < T; ++t) {
      const int pin = hv[t] >= 1 ? (hv[t] - 1) / 8 : -1;
      for (int tl = 0; tl < (W + 15) / 16; ++tl) {
        uint32_t mx = skey(-INFINITY);
        for (int r = tl * 16; r < std::min(W, tl * 16 + 16); ++r) mx = std::max(mx, skey(s2[static_cast<size_t>(t) * stride + r]));
        if (t2[static_cast<size_t>(t) * tmst + tl] != mx) ++tm_bad;
        const uint32_t want_bm = (pin >= 0 && tl == pin / 2) ? 0xFFFFFFFFu : mx;
        if (m2[static_cast<size_t>(t) * tmst + tl] != want_bm) ++tm_bad;
        ++tm_tot; tm_same += t1[static_cast<size_t>(t) * tmst + tl] == t2[static_cast<size_t>(t) * tmst + tl];
      }
      for (int b = 0; b * 8 < W; ++b) {
        uint32_t mx = skey(-INFINITY);
        for (int r = b * 8; r < std::min(W, b * 8 + 8); ++r) mx = std::max(mx, skey(s2[static_cast<size_t>(t) * stride + r]));
        if (k2[static_cast<size_t>(t) * bkst + b] != (b == pin ? 0xFFFFFFFFu : mx)) ++bk_bad;
      }
    }
    // the pin (0xFFFFFFFF for the newest visible 8-row block / its 16-row tile) must sit exactly where the SCALAR kernel put it (independent of the formula above)
    long pin_bad = 0;
    for (int t = 0; t < T; ++t) {
      for (int tl = 0; tl < (W + 15) / 16; ++tl) {
        const size_t i = static_cast<size_t>(t) * tmst + tl;
        pin_bad += (m1[i] == 0xFFFFFFFFu) != (m2[i] == 0xFFFFFFFFu);
      }
      for (int b = 0; b * 8 < W; ++b) {
        const size_t i = static_cast<size_t>(t) * bkst + b;
        pin_bad += (k1[i] == 0xFFFFFFFFu) != (k2[i] == 0xFFFFFFFFu);
      }
    }
    // ---- the selections: scalar (id1/nv1/cb1/ncb1), raw XMX (id2/nv2/cb2/ncb2), rescored XMX (id3/nv3/cb3/ncb3)
    A::SelectArgs e;
    e.tokens = T; e.stride = stride; e.width = W; e.visible = dv; e.topk = 512;
    A::BlockSelectArgs ba;
    ba.tokens = T; ba.stride = stride; ba.width = W; ba.visible = dv; ba.blocks = blocks;
    auto run_select = [&](float *sc, uint32_t *tm, int32_t *ids, int32_t *nvs, int32_t *cblk, int32_t *ncblk) {
      e.score = sc; e.ids = ids; e.nvalid = nvs;
      attn_idx_select_fast(q, e, tm, nullptr);
      ba.score = sc; ba.cblk = cblk; ba.ncblk = ncblk;
      attn_idx_block_select_fast(q, ba, tm == tm1 ? bm1 : bm2, tm == tm1 ? bk1 : bk2, nullptr);  // tm arg only selects the bm/bk set
    };
    run_select(ds, tm1, id1, nv1, cb1, ncb1);   // scalar
    run_select(ds2, tm2, id2, nv2, cb2, ncb2);  // raw XMX
    q.wait();
    // c842: the exact rescore of the borderline tiles, then the same two selections
    attn_idx_rescore_fast(q, b, tm2, bm2, bk2, dstats).wait();
    run_select(ds2, tm2, id3, nv3, cb3, ncb3);  // XMX + rescore
    q.wait();
    std::vector<int32_t> h1(static_cast<size_t>(T) * 512), h2(h1.size()), h3(h1.size()), n1(T), n2(T), n3(T);
    std::vector<int32_t> c1(static_cast<size_t>(T) * blocks), c2(c1.size()), c3(c1.size()), q1(T), q2(T), q3(T);
    std::vector<uint32_t> st(2);
    q.memcpy(h1.data(), id1, h1.size() * 4); q.memcpy(h2.data(), id2, h2.size() * 4); q.memcpy(h3.data(), id3, h3.size() * 4);
    q.memcpy(n1.data(), nv1, T * 4); q.memcpy(n2.data(), nv2, T * 4); q.memcpy(n3.data(), nv3, T * 4);
    q.memcpy(c1.data(), cb1, c1.size() * 4); q.memcpy(c2.data(), cb2, c2.size() * 4); q.memcpy(c3.data(), cb3, c3.size() * 4);
    q.memcpy(q1.data(), ncb1, T * 4); q.memcpy(q2.data(), ncb2, T * 4); q.memcpy(q3.data(), ncb3, T * 4);
    q.memcpy(st.data(), dstats, 8).wait();
    auto cmp = [&](const std::vector<int32_t> &x, const std::vector<int32_t> &y) { long d = 0; for (size_t i = 0; i < x.size(); ++i) d += x[i] != y[i]; return d; };
    // cblk entries at positions >= ncblk[t] are not written by the block select (only the first ncblk blocks are the result); compare
    // the counts and the written prefix only.
    auto cmp_blk = [&](const std::vector<int32_t> &ca, const std::vector<int32_t> &na, const std::vector<int32_t> &cb, const std::vector<int32_t> &nbv) {
      long d = 0;
      for (int t = 0; t < T; ++t) {
        d += na[t] != nbv[t];
        const int m = std::min(std::min(na[t], nbv[t]), blocks);
        for (int j = 0; j < m; ++j) d += ca[static_cast<size_t>(t) * blocks + j] != cb[static_cast<size_t>(t) * blocks + j];
      }
      return d;
    };
    const long id_raw = cmp(h1, h2), id_diff = cmp(h1, h3), nv_raw = cmp(n1, n2), nv_diff = cmp(n1, n3);
    const long cb_raw = cmp_blk(c1, q1, c2, q2), cb_diff = cmp_blk(c1, q1, c3, q3), ncb_raw = cmp(q1, q2), ncb_diff = cmp(q1, q3);
    // c842: the rescored score / tm / bm / bk are bit-identical to scalar for every selected row's tile and block, and every row the rescore left
    // approximate is strictly below the exact k-th key (so it can never be selected).
    q.memcpy(s2.data(), ds2, s2.size() * 4); q.memcpy(t2.data(), tm2, t2.size() * 4); q.memcpy(m2.data(), bm2, m2.size() * 4); q.memcpy(k2.data(), bk2, k2.size() * 4).wait();
    long sel_bad = 0, approx_above = 0, approx_rows = 0, tiles_changed = 0;
    for (int t = 0; t < T; ++t) {
      uint32_t kth = 0xFFFFFFFFu;
      for (int j = 0; j < 512; ++j)
        if (h1[static_cast<size_t>(t) * 512 + j] >= 0) kth = std::min(kth, skey(s1[static_cast<size_t>(t) * stride + h1[static_cast<size_t>(t) * 512 + j]]));
      for (int j = 0; j < 512; ++j) {
        const int r = h1[static_cast<size_t>(t) * 512 + j];
        if (r < 0) continue;
        const int tl = r / 16, blk = r / 8;
        if (std::memcmp(&s2[static_cast<size_t>(t) * stride + r], &s1[static_cast<size_t>(t) * stride + r], 4) != 0) ++sel_bad;
        if (t2[static_cast<size_t>(t) * tmst + tl] != t1[static_cast<size_t>(t) * tmst + tl]) ++sel_bad;
        if (m2[static_cast<size_t>(t) * tmst + tl] != m1[static_cast<size_t>(t) * tmst + tl]) ++sel_bad;
        if (k2[static_cast<size_t>(t) * bkst + blk] != k1[static_cast<size_t>(t) * bkst + blk]) ++sel_bad;
      }
      for (int tl = 0; tl < (W + 15) / 16; ++tl) tiles_changed += t2[static_cast<size_t>(t) * tmst + tl] != t1[static_cast<size_t>(t) * tmst + tl];
      for (int r = 0; r < hv[t]; ++r) {
        if (std::memcmp(&s2[static_cast<size_t>(t) * stride + r], &s1[static_cast<size_t>(t) * stride + r], 4) == 0) continue;
        ++approx_rows;
        if (skey(s1[static_cast<size_t>(t) * stride + r]) > kth) ++approx_above;  // a row left approximate that the scalar path ranks in the top-512
      }
    }
    // timing: best of 5 (bench: 7) repetitions each
    auto timeit = [&](int what) {  // 0 scalar, 1 raw XMX, 2 XMX + rescore
      double best = 1e9;
      for (int rep = 0; rep < (bench ? 7 : 5); ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (what == 0) attn_idx_score_fast(q, a, tm1, bm1, bk1).wait();
        else {
          attn_idx_score_xmx(q, b, tm2, bm2, bk2);
          if (what == 2) attn_idx_rescore_fast(q, b, tm2, bm2, bk2, nullptr);
          q.wait();
        }
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      return best;
    };
    const double ms_s = timeit(0), ms_x = timeit(1), ms_xr = timeit(2);
    const bool ok = inf_bad == 0 && rel <= 2e-3 && tm_bad == 0 && bk_bad == 0 && pin_bad == 0 && nv_diff == 0 && id_diff == 0 && cb_diff == 0 && ncb_diff == 0 && sel_bad == 0 &&
                    approx_above == 0;
    std::printf("[%s] T=%d width=%d vis~%d kind=%d: score rel_L2 %.3e (%ld visible), -inf bad %ld, tm/bm own-consistency bad %ld, bk bad %ld, pin bad %ld, tm equal scalar %ld/%ld | "
                "raw XMX: ids differing %ld, block cblk differing %ld, nvalid %ld | RESCORED: top-512 ids differing %ld, nvalid %ld, block cblk differing %ld, ncblk %ld, "
                "selected rows not bit-exact %ld, rows left approximate %ld above exact k-th %ld, tiles with tm differing %ld, rescored tiles %u rows %u | "
                "scalar %.3f ms, XMX %.3f ms (%.2fx), XMX+rescore %.3f ms (%.2fx; rescore %.3f ms = %.1f%% of XMX)\n",
                ok ? "PASS" : "FAIL", T, W, c.base_vis, c.kind, rel, nvis, inf_bad, tm_bad, bk_bad, pin_bad, tm_same, tm_tot, id_raw, cb_raw, nv_raw, id_diff, nv_diff, cb_diff, ncb_diff, sel_bad,
                approx_rows, approx_above, tiles_changed, st[0], st[1], ms_s, ms_x, ms_s / ms_x, ms_xr, ms_s / ms_xr, ms_xr - ms_x, 100.0 * (ms_xr - ms_x) / ms_x);
    fails += !ok;
    for (void *p : {(void *)dq, (void *)dk, (void *)dw, (void *)dv, (void *)ds, (void *)ds2, (void *)tm1, (void *)tm2, (void *)bm1, (void *)bm2, (void *)bk1, (void *)bk2, (void *)id1, (void *)id2,
                    (void *)id3, (void *)nv1, (void *)nv2, (void *)nv3, (void *)cb1, (void *)cb2, (void *)cb3, (void *)ncb1, (void *)ncb2, (void *)ncb3, (void *)dstats})
      sycl::free(p, q);
    if (dkq) sycl::free(dkq, q);
    if (dks) sycl::free(dks, q);
  }
  std::printf("ds41_idx_xmx_card: %s\n", fails ? "FAILED" : "all passed");
  if (fails) return 1;
  // c840/c842: the production dispatch. Re-exec with XEN_DS41_IDX_XMX=1 (parsed once per process): attn_idx_score_fast must take the XMX kernel and
  // then the exact rescore, so the buffers equal a direct XMX call followed by attn_idx_rescore_fast, and the selection equals the scalar one.
  setenv("XEN_DS41_IDX_XMX", "1", 1);
  std::fflush(stdout);
  char arg0[] = "dispatch";
  char *av[] = {argv[0], arg0, nullptr};
  execv("/proc/self/exe", av);
  std::printf("FAIL: re-exec for the dispatch check failed\n");
  return 1;
}

int dispatch_check() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  if (!idx_xmx_enabled()) { std::printf("FAIL dispatch: switch not on\n"); return 1; }
  std::mt19937_64 rng(11); std::normal_distribution<float> nd(0.f, 0.3f);
  // c842: width 65536 -> Tn = 4096 tiles, so the rescore band is active (both the row and the block floor paths); 8 tokens.
  const int T = 8, W = 65536, H = 32, D = 128; const int64_t stride = 65536, tmst = (stride + 15) / 16, bkst = (stride + 7) / 8;
  std::vector<uint16_t> hq(static_cast<size_t>(T) * H * D), hk(static_cast<size_t>(W) * D), hw(static_cast<size_t>(T) * H);
  for (auto &x : hq) x = bf(nd(rng)); for (auto &x : hk) x = bf(nd(rng)); for (auto &x : hw) x = bf(std::fabs(nd(rng)));
  std::vector<int32_t> hv(T);
  for (int t = 0; t < T; ++t) hv[t] = W - 500 + t;
  auto dq = sycl::malloc_device<uint16_t>(hq.size(), q), dk = sycl::malloc_device<uint16_t>(hk.size(), q), dw = sycl::malloc_device<uint16_t>(hw.size(), q);
  auto dv = sycl::malloc_device<int32_t>(T, q);
  auto ds1 = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q), ds2 = sycl::malloc_device<float>(static_cast<size_t>(T) * stride, q);
  auto tm1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q), tm2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q);
  auto bm1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q), bm2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * tmst, q);
  auto bk1 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * bkst, q), bk2 = sycl::malloc_device<uint32_t>(static_cast<size_t>(T) * bkst, q);
  auto id1 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * 512, q), id2 = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * 512, q);
  auto nv1 = sycl::malloc_device<int32_t>(T, q), nv2 = sycl::malloc_device<int32_t>(T, q);
  q.memcpy(dq, hq.data(), hq.size() * 2); q.memcpy(dk, hk.data(), hk.size() * 2); q.memcpy(dw, hw.data(), hw.size() * 2); q.memcpy(dv, hv.data(), T * 4).wait();
  A::IdxScoreArgs a;
  a.tokens = T; a.q = dq; a.w = dw; a.wscale = 1.0f / std::sqrt(128.f) / std::sqrt(32.f); a.keys = dk; a.keys_tok_stride = 0; a.width = W; a.visible = dv; a.score = ds1; a.stride = stride;
  a.topk = 512; a.blocks = 2048;
  const uint64_t c0 = idx_xmx_launch_count(), r0 = attn_idx_rescore_launch_count();
  attn_idx_score_fast(q, a, tm1, bm1, bk1).wait();  // switch on: dispatch -> XMX + exact rescore
  const uint64_t c1 = idx_xmx_launch_count(), r1 = attn_idx_rescore_launch_count();
  A::IdxScoreArgs b = a; b.score = ds2;
  attn_idx_score_xmx(q, b, tm2, bm2, bk2).wait();
  attn_idx_rescore_fast(q, b, tm2, bm2, bk2, nullptr).wait();
  std::vector<float> s1(static_cast<size_t>(T) * stride), s2(s1.size());
  std::vector<uint32_t> t1(static_cast<size_t>(T) * tmst), t2(t1.size()), m1(t1.size()), m2(t1.size()), k1(static_cast<size_t>(T) * bkst), k2(k1.size());
  q.memcpy(s1.data(), ds1, s1.size() * 4); q.memcpy(s2.data(), ds2, s2.size() * 4); q.memcpy(t1.data(), tm1, t1.size() * 4); q.memcpy(t2.data(), tm2, t2.size() * 4);
  q.memcpy(m1.data(), bm1, m1.size() * 4); q.memcpy(m2.data(), bm2, m2.size() * 4); q.memcpy(k1.data(), bk1, k1.size() * 4); q.memcpy(k2.data(), bk2, k2.size() * 4).wait();
  A::SelectArgs e;
  e.tokens = T; e.stride = stride; e.width = W; e.visible = dv; e.topk = 512; e.score = ds1; e.ids = id1; e.nvalid = nv1;
  attn_idx_select_fast(q, e, tm1, nullptr).wait();
  e.score = ds2; e.ids = id2; e.nvalid = nv2;
  attn_idx_select_fast(q, e, tm2, nullptr).wait();
  std::vector<int32_t> h1(static_cast<size_t>(T) * 512), h2(h1.size()), n1(T), n2(T);
  q.memcpy(h1.data(), id1, h1.size() * 4); q.memcpy(h2.data(), id2, h2.size() * 4); q.memcpy(n1.data(), nv1, T * 4); q.memcpy(n2.data(), nv2, T * 4).wait();
  const bool took_xmx = c1 == c0 + 1, took_rescore = r1 == r0 + 1;
  const bool same_bufs = std::memcmp(s1.data(), s2.data(), s1.size() * 4) == 0 && std::memcmp(t1.data(), t2.data(), t1.size() * 4) == 0 &&
                         std::memcmp(m1.data(), m2.data(), m1.size() * 4) == 0 && std::memcmp(k1.data(), k2.data(), k1.size() * 4) == 0;
  const bool same_ids = h1 == h2 && n1 == n2;
  const bool ok = took_xmx && took_rescore && same_bufs && same_ids;
  std::printf("%s dispatch: attn_idx_score_fast with XEN_DS41_IDX_XMX=1 took the XMX kernel + the exact rescore (launch counts XMX %llu -> %llu, rescore %llu -> %llu), "
              "score/tm/bm/bk identical to a direct XMX + rescore call: %s, top-512 ids/nvalid identical: %s\n",
              ok ? "PASS" : "FAIL", (unsigned long long)c0, (unsigned long long)c1, (unsigned long long)r0, (unsigned long long)r1, same_bufs ? "yes" : "no", same_ids ? "yes" : "no");
  return ok ? 0 : 1;
}
