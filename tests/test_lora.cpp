// LoRA adapter gate (GPU): the delta kernels (kernels::lora_apply) against the host reference, and the qwen35
// runtime's loader (arch::qwen35::LoraSet: every card's slice of every module, packed and uploaded) through them. One
// card runs the reference and the zero-adapter invariance; two cards also exercise the row / column slices. The
// reference rounds where the kernel does (the mid to bf16, once); the DPAS bodies sum in tile order, so the bound is a
// small relative tolerance. The adapter reader and the placement have their own host gate (test_adapter).
#include <algorithm>
#include <cmath>

#include "lora_fixture.hpp"
#include "xenithium/arch/qwen35/lora.hpp"
#include "xenithium/kernels/gemm/lora.hpp"
#include "xenithium/kernels/gemm/lora_ref.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

using namespace lora_fixture;
namespace k = xenithium::kernels;
namespace q35 = xenithium::arch::qwen35;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

// A [rows][cols] row-major matrix padded with zero rows / columns.
std::vector<uint16_t> padded(const std::vector<uint16_t> &src, int rows, int cols, int rows_pad, int cols_pad) {
  std::vector<uint16_t> o(static_cast<size_t>(rows_pad) * cols_pad, 0);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) o[static_cast<size_t>(r) * cols_pad + c] = src[static_cast<size_t>(r) * cols + c];
  return o;
}
// Card c's columns of a [rows][cols] matrix (a module's padded A, the input x) when the module is split by columns.
std::vector<uint16_t> card_cols(const std::vector<uint16_t> &src, int rows, int cols, int c, int C, bool by_rows) {
  if (by_rows) return src;  // A and x whole
  const int k_ = cols / C, c0 = c * k_;
  std::vector<uint16_t> o(static_cast<size_t>(rows) * k_);
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < k_; ++i) o[static_cast<size_t>(r) * k_ + i] = src[static_cast<size_t>(r) * cols + c0 + i];
  return o;
}
// Card c's rows of a module's padded B [out][r16] when the module is split by rows.
std::vector<uint16_t> card_rows(const std::vector<uint16_t> &b, int out, int r16, int c, int C, bool by_rows) {
  if (!by_rows) return b;  // B whole
  const int n = out / C;
  return {b.begin() + static_cast<ptrdiff_t>(c) * n * r16, b.begin() + static_cast<ptrdiff_t>(c + 1) * n * r16};
}
// The module's delta start and row stride in a card's target buffer: the q | k | v row, the gate | up row, or hidden.
int out_off(const Mod &m, const Geom &g, int C) {
  const std::string p = m.path;
  return p == "self_attn.k_proj" ? g.q_n() / C : p == "self_attn.v_proj" ? (g.q_n() + g.k_n()) / C : p == "mlp.up_proj" ? g.inter / C : 0;
}
int out_ld(const Mod &m, const Geom &g, int C) {
  if (!m.by_rows) return g.hidden;  // o, down: the partial
  return m.attention ? (g.q_n() + 2 * g.k_n()) / C : 2 * g.inter / C;
}
const k::LoraModule &module_of(const q35::LoraSet &set, int c, int l, const Mod &m) {
  static const k::LoraModule none;
  const std::string p = m.path;
  if (m.attention) {
    const k::GqaLora *a = set.attn(c, l);
    return !a ? none : p == "self_attn.q_proj" ? a->q : p == "self_attn.k_proj" ? a->k : p == "self_attn.v_proj" ? a->v : a->o;
  }
  const q35::MlpLora *mlp = set.mlp(c, l);
  return !mlp ? none : p == "mlp.gate_proj" ? mlp->gate : p == "mlp.up_proj" ? mlp->up : mlp->down;
}

// A fp32 comparison with the "same rounding points" bound: the worst relative deviation (of max(|ref|, the
// row's rms)) is small and at most 1 % of the elements are off an absolute + relative floor.
bool fp32_cmp(const std::vector<float> &got, const std::vector<float> &ref, size_t row, double &worst, size_t &off) {
  worst = 0;
  off = 0;
  if (!row) row = got.size();
  for (size_t r0 = 0; r0 < got.size(); r0 += row) {
    double ss = 0;
    for (size_t i = r0; i < r0 + row && i < got.size(); ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double rms = std::sqrt(ss / static_cast<double>(row));
    for (size_t i = r0; i < r0 + row && i < got.size(); ++i) {
      const double d = std::fabs(got[i] - ref[i]);
      worst = std::max(worst, d / std::max<double>({static_cast<double>(std::fabs(ref[i])), rms, 1e-30}));
      off += d > 2e-3 + 4e-3 * std::max<double>(static_cast<double>(std::fabs(ref[i])), rms);
    }
  }
  return worst <= 0.02 && off * 100 <= got.size();
}

// One device buffer filled from host data, released with the scope.
template <typename T>
struct Dev {
  xenithium::Fabric &fab;
  T *p;
  Dev(xenithium::Fabric &f, int card, const void *src, size_t bytes) : fab(f), p(static_cast<T *>(f.alloc(static_cast<size_t>(card), std::max<size_t>(bytes, 4096)))) {
    fab.copy(static_cast<size_t>(card)).copy(p, src, bytes, true);
  }
  ~Dev() { fab.release(p); }
  Dev(const Dev &) = delete;
  Dev &operator=(const Dev &) = delete;
};

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    const int C = std::min(2, static_cast<int>(loader.size()));
    std::vector<size_t> ranks(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) ranks[static_cast<size_t>(c)] = static_cast<size_t>(c);
    xenithium::Fabric fab(loader, ranks, false);
    const Geom g;
    const q35::Config cfg = g.config();
    const fs::path base = tmpdir("lora");

    // ---- the loaded adapter: every card's modules through lora_apply vs the host reference (decode + prefill rows) ----
    for (const int rank : {16, 12}) {  // 12: the rank padded to 16 with zero rows / columns
      const int alpha = 2 * rank, r16 = 16;
      const fs::path d = base / ("r" + std::to_string(rank));
      write_adapter(d, g, rank, alpha, false);
      q35::LoraSet set(fab, cfg, d.string(), 128);  // calls of up to 128 rows (decode 4, prefill 100)
      const std::string tag = "rank " + std::to_string(rank);
      expect(set.plan().cards == C && set.plan().rank == rank && set.plan().rank16 == r16 && set.plan().scale == 2.0f, tag + ": cards, rank, padded rank, scale");
      expect(set.name() == d.filename().string() && set.base_model() == "test-base", tag + ": the adapter's name and base model");
      expect(set.reads_attn_input(0) && !set.reads_attn_input(1) && set.reads_mlp_input(0) && set.reads_mlp_input(1),
             tag + ": which layers' deltas read the attention / MLP input");
      for (int c = 0; c < C; ++c) {
        const k::GqaLora *a0 = set.attn(c, 0);
        const q35::MlpLora *m0 = set.mlp(c, 0), *m1 = set.mlp(c, 1);
        expect(a0 && a0->q.present() && a0->k.present() && a0->v.present() && a0->o.present() && a0->scratch, tag + ": the attention layer carries q / k / v / o and the card's scratch");
        expect(!set.attn(c, 1), tag + ": the GDN layer has no attention deltas (null)");
        expect(m0 && m1 && m1->gate.present() && m1->up.present() && m1->down.present() && m0->scratch == a0->scratch, tag + ": both layers carry the MLP's gate / up / down");
      }
      for (const int m : {4, 100}) {
        std::vector<uint16_t> x(static_cast<size_t>(m) * 64);
        for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_bits(val(0xABCDu, i));
        for (int c = 0; c < C; ++c)
          for (int l = 0; l < g.layers; ++l)
            for (const Mod &md : all_mods(g)) {
              if (md.attention && l != 0) continue;
              const k::LoraModule &lm = module_of(set, c, l, md);
              const std::vector<uint16_t> a = card_cols(padded(bf16_of(full_a(md, l, rank, false)), rank, md.in, r16, md.in), r16, md.in, c, C, md.by_rows);
              const std::vector<uint16_t> b = card_rows(padded(bf16_of(full_b(md, l, rank, false)), md.out, rank, md.out, r16), md.out, r16, c, C, md.by_rows);
              const std::vector<uint16_t> xc = card_cols(x, m, md.in, c, C, md.by_rows);
              const int off = out_off(md, g, C), ld = out_ld(md, g, C);
              std::vector<float> ref(static_cast<size_t>(m) * ld, 0.f);
              k::lora_apply_ref(a.data(), b.data(), r16, lm.k, lm.n, xc.data(), m, 2.0f, off, ld, ref.data());
              const Dev<bf16> d_x(fab, c, xc.data(), xc.size() * 2);
              const std::vector<float> zero(ref.size(), 0.f);
              const Dev<float> d_out(fab, c, zero.data(), zero.size() * 4);
              k::lora_apply(fab.compute(static_cast<size_t>(c)), m, d_x.p, lm, d_out.p, ld, *set.attn(c, 0)->scratch);
              fab.compute(static_cast<size_t>(c)).wait_and_throw();
              std::vector<float> got(ref.size());
              fab.copy(static_cast<size_t>(c)).copy(got.data(), d_out.p, got.size() * 4, true);
              double worst = 0;
              size_t n_off = 0;
              const bool ok = lm.present() && lm.out_off == off && fp32_cmp(got, ref, static_cast<size_t>(ld), worst, n_off);
              char what[200];
              std::snprintf(what, sizeof what, "%s: %s layer %d card %d m=%d == host reference (worst %.1e, %zu off)", tag.c_str(), md.path, l, c, m, worst, n_off);
              expect(ok, what);
            }
      }
    }

    // ---- the fused epilogue path vs the 4-launch sequence and the host reference, at the row boundaries -------------
    // Every module, both cards, the row shapes that switch bodies (1, 4, 8, 33, 64, 65, 100 and 2048 prefill): the
    // fused path (A's epilogue writes bf16 mid, B's epilogue scales and adds into out) must stay within the same fp32
    // bound of the host reference; its rounding points are the 4-launch sequence's, so the two agree to the last word
    // or within a few ulps. A zero adapter leaves out bit-identical through the fused path too.
    for (const int prefill_rows : {128, 2048}) {
      const fs::path d = base / ("fuse" + std::to_string(prefill_rows));
      write_adapter(d, g, 16, 32, false);
      q35::LoraSet set(fab, cfg, d.string(), prefill_rows);
      const std::string tag = "fused rows " + std::to_string(prefill_rows);
      for (int c = 0; c < C; ++c) {
        auto &q = fab.compute(static_cast<size_t>(c));
        for (const int m : {1, 4, 8, 33, 64, 65, 100, 128, 2048}) {
          if (m > prefill_rows) continue;
          for (int l = 0; l < g.layers; ++l)
            for (const Mod &md : all_mods(g)) {
              if (md.attention && l != 0) continue;
              const k::LoraModule &lm = module_of(set, c, l, md);
              if (!lm.present()) continue;
              std::vector<uint16_t> x(static_cast<size_t>(m) * 64);
              for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_bits(val(0xABCDu, i));
              const std::vector<uint16_t> xc = card_cols(x, m, md.in, c, C, md.by_rows);
              const int off = out_off(md, g, C), ld = out_ld(md, g, C);
              const std::vector<uint16_t> a =
                  card_cols(padded(bf16_of(full_a(md, l, 16, false)), 16, md.in, 16, md.in), 16, md.in, c, C, md.by_rows);
              const std::vector<uint16_t> b = card_rows(padded(bf16_of(full_b(md, l, 16, false)), md.out, 16, md.out, 16), md.out, 16, c, C, md.by_rows);
              std::vector<float> ref(static_cast<size_t>(m) * ld, 0.f);
              k::lora_apply_ref(a.data(), b.data(), 16, lm.k, lm.n, xc.data(), m, 2.0f, off, ld, ref.data());
              const std::vector<float> init(static_cast<size_t>(m) * ld, 0.f);
              const Dev<bf16> d_x(fab, c, xc.data(), xc.size() * 2);
              const Dev<float> d_f(fab, c, init.data(), init.size() * 4), d_g(fab, c, init.data(), init.size() * 4);
              k::LoraScratch &sc = *set.attn(c, 0)->scratch;
              // fused 2-launch sequence
              k::DenseWeights wa{reinterpret_cast<const void *>(lm.a), nullptr, k::DenseKind::bf16, lm.r16, lm.k};
              k::DenseWeights wb{reinterpret_cast<const void *>(lm.b), nullptr, k::DenseKind::bf16, lm.n, lm.r16};
              if (m <= k::kMaxShape) {
                k::dense_gemm_bf16_out(q, m, d_x.p, wa, sc.mid_b16);
                k::dense_gemm_accum(q, m, sc.mid_b16, wb, d_f.p, off, ld, lm.scale);
              } else {
                k::pf_dense(q, m, wa, d_x.p, lm.k, k::PfOut{nullptr, sc.mid_b16, lm.r16});
                k::pf_dense_accum(q, m, wb, sc.mid_b16, lm.r16, d_f.p, off, ld, lm.scale);
              }
              // the 4-launch sequence (XEN_LORA_FUSE=0 selects it inside lora_apply; here explicit)
              if (m <= k::kMaxShape) {
                k::dense_gemm(q, m, d_x.p, wa, sc.mid_f32);
                k::lora_f32_to_bf16(q, m, lm.r16, sc.mid_f32, sc.mid_b16);
                k::dense_gemm(q, m, sc.mid_b16, wb, sc.delta);
                k::lora_accum(q, m, lm.n, ld, sc.delta, d_g.p + off, lm.scale);
              } else {
                k::pf_dense(q, m, wa, d_x.p, lm.k, k::PfOut{sc.mid_f32, nullptr, lm.r16});
                k::lora_f32_to_bf16(q, m, lm.r16, sc.mid_f32, sc.mid_b16);
                k::pf_dense(q, m, wb, sc.mid_b16, lm.r16, k::PfOut{sc.delta, nullptr, lm.n});
                k::lora_accum(q, m, lm.n, ld, sc.delta, d_g.p + off, lm.scale);
              }
              q.wait_and_throw();
              std::vector<float> gf(ref.size()), gg(ref.size());
              fab.copy(static_cast<size_t>(c)).copy(gf.data(), d_f.p, gf.size() * 4, true);
              fab.copy(static_cast<size_t>(c)).copy(gg.data(), d_g.p, gg.size() * 4, true);
              double worst = 0;
              size_t n_off = 0;
              const bool ok = fp32_cmp(gf, ref, static_cast<size_t>(ld), worst, n_off);
              size_t diff = 0;
              for (size_t i = 0; i < gf.size(); ++i)
                if (std::memcmp(&gf[i], &gg[i], 4) != 0) ++diff;
              char what[220];
              std::snprintf(what, sizeof what, "%s: %s layer %d card %d m=%d fused == host (worst %.1e, %zu off), %zu words vs 4-launch", tag.c_str(),
                            md.path, l, c, m, worst, n_off, diff);
              expect(ok && diff == 0, what);
            }
        }
      }
    }
    // fused path with an all-zero adapter: out bit-identical
    {
      const fs::path d = base / "zero-fuse";
      write_adapter(d, g, 16, 32, true);
      q35::LoraSet set(fab, cfg, d.string(), 64);
      const k::GqaLora &attn = *set.attn(0, 0);
      for (const int m : {4, 64}) {
        std::vector<uint16_t> x(static_cast<size_t>(m) * attn.q.k);
        for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_bits(val(0x4321u, i));
        const int ld = out_ld(all_mods(g)[0], g, C);
        std::vector<float> init(static_cast<size_t>(m) * ld);
        for (size_t i = 0; i < init.size(); ++i) init[i] = val(0x8765u, i);
        const Dev<bf16> d_x(fab, 0, x.data(), x.size() * 2);
        const Dev<float> d_out(fab, 0, init.data(), init.size() * 4);
        auto &q = fab.compute(0);
        k::DenseWeights wa{reinterpret_cast<const void *>(attn.q.a), nullptr, k::DenseKind::bf16, attn.q.r16, attn.q.k};
        k::DenseWeights wb{reinterpret_cast<const void *>(attn.q.b), nullptr, k::DenseKind::bf16, attn.q.n, attn.q.r16};
        k::dense_gemm_bf16_out(q, m, d_x.p, wa, attn.scratch->mid_b16);
        k::dense_gemm_accum(q, m, attn.scratch->mid_b16, wb, d_out.p, attn.q.out_off, ld, attn.q.scale);
        q.wait_and_throw();
        std::vector<float> got(init.size());
        fab.copy(0).copy(got.data(), d_out.p, got.size() * 4, true);
        expect(got == init, "zero adapter: fused path leaves the output bit-identical (m=" + std::to_string(m) + ")");
      }
    }
    // ---- an all-zero adapter leaves the output bit-identical; the scratch and codes-only guards ------------------------
    {
      const fs::path d = base / "zero";
      write_adapter(d, g, 16, 32, true);
      q35::LoraSet set(fab, cfg, d.string(), 16);
      const int m = 4, c = 0;
      const k::GqaLora &attn = *set.attn(c, 0);
      const k::LoraModule &lm = attn.q;
      std::vector<uint16_t> x(static_cast<size_t>(m) * lm.k);
      for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_bits(val(0x1234u, i));
      const int ld = out_ld(all_mods(g)[0], g, C);
      std::vector<float> init(static_cast<size_t>(m) * ld);
      for (size_t i = 0; i < init.size(); ++i) init[i] = val(0x5678u, i);
      const Dev<bf16> d_x(fab, c, x.data(), x.size() * 2);
      const Dev<float> d_out(fab, c, init.data(), init.size() * 4);
      auto &q = fab.compute(static_cast<size_t>(c));
      k::lora_apply(q, m, d_x.p, lm, d_out.p, ld, *attn.scratch);
      q.wait_and_throw();
      std::vector<float> got(init.size());
      fab.copy(static_cast<size_t>(c)).copy(got.data(), d_out.p, got.size() * 4, true);
      expect(got == init, "zero adapter: lora_apply leaves the output bit-identical (the delta is exactly 0)");
      // the scratch holds the largest row shape (k::kMaxShape rows), whatever was asked: a longer call throws before any
      // launch (so the short x / out buffers are never read)
      expect(attn.scratch->rows == k::kMaxShape, "scratch: reserved for 16 rows it holds the largest row shape");
      expect(throws([&] { k::lora_apply(q, k::kMaxShape + 1, d_x.p, lm, d_out.p, ld, *attn.scratch); }),
             "scratch: a call past the reserved rows throws");
      // rows registered as written codes only (the prompt path's int8-code norms) have no bf16 values to read
      const int kw = 128;  // the registry takes whole 128-column groups
      const std::vector<float> filler(1024, 1.f);
      const Dev<bf16> d_xw(fab, c, filler.data(), static_cast<size_t>(m) * kw * 2);
      const Dev<int8_t> codes(fab, c, filler.data(), 4096);
      const Dev<float> scales(fab, c, filler.data(), 4096);
      k::LoraModule wide = lm;
      wide.k = kw;  // only its shape is read before the refusal
      k::w4a16_pf_a8_input(q, d_xw.p, kw, m, kw, codes.p, scales.p, 4, nullptr, true);
      std::string msg;
      expect(throws([&] { k::lora_apply(q, m, d_xw.p, wide, d_out.p, ld, *attn.scratch); }, &msg) && msg.find("codes only") != std::string::npos,
             "codes-only input: lora_apply refuses rows written without bf16 values (" + msg + ")");
      k::w4a16_pf_a8_input_clear(q);
      expect(!k::w4a16_pf_codes_only(q, d_xw.p, kw, kw), "codes-only input: the mark goes with the registration");
    }

    fs::remove_all(base);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
