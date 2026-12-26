// Host unit tests for B-Line Hy4.1-flash (config, EP=1/2/3/4 sharding, HY41ENG1 FP8 bit-exact reader,
// INT4-g128 offset-8 unpack, FP8 block-128 dequant, iHC 4-stream FP32, GLM RoPE, chat template).
#include <cmath>
#include <random>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <array>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/hy41/arch.hpp"
#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/arch/hy41/engram.hpp"
#include "xenithium/arch/hy41/dense_quant.hpp"
#include "xenithium/arch/hy41/host_ops.hpp"
#include "xenithium/arch/hy41/pack_format.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

using namespace xenithium::arch::hy41;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

void test_config_and_sharding() {
  namespace fs = std::filesystem;
  const fs::path tmp = "/tmp/xenithium_test_hy41_cfg";
  fs::create_directories(tmp);
  const std::string cfg_json = R"({
    "model_type": "hy_v4_flash",
    "architectures": ["HYV4FlashForConditionalGeneration"],
    "image_token_id": 120120,
    "dfly_num_hidden_layers": 5,
    "dfly_block_size": 8,
    "text_config": {
      "hidden_size": 3072,
      "num_hidden_layers": 42,
      "vocab_size": 120832,
      "intermediate_size": 13824,
      "first_k_dense_replace": 1,
      "n_routed_experts": 512,
      "n_shared_experts": 1,
      "num_experts_per_tok": 16,
      "routed_expert_hidden_size": 1536,
      "moe_intermediate_size": 1536,
      "routed_scaling_factor": 3.998,
      "swiglu_limit": 10.0,
      "num_attention_heads": 32,
      "swa_num_attention_heads": 64,
      "q_lora_rank": 1024,
      "kv_lora_rank": 512,
      "qk_nope_head_dim": 192,
      "qk_rope_head_dim": 64,
      "v_head_dim": 256,
      "sliding_window": 512,
      "hc_mult": 4,
      "hc_magnitude": 2.0,
      "hc_eps": 1e-6,
      "rms_norm_eps": 1e-5,
      "engram_layer_ids": [2, 12, 22, 32],
      "eos_token_id": 120025,
      "max_position_embeddings": 1048576
    }
  })";
  {
    std::ofstream f(tmp / "config.json");
    f << cfg_json;
  }

  auto mc = xenithium::model::ModelConfig::load(tmp.string());
  CHECK(Config::matches(mc), "Config::matches hy_v4_flash");
  auto c = Config::parse(mc);
  CHECK(c.hidden == 3072 && c.layers == 42 && c.vocab == 120832, "Core dims");
  CHECK(c.n_dsa_layers() == 12 && c.n_swa_layers() == 30, "12 DSA + 30 SWA layout");
  CHECK(c.is_dsa_layer(0) && c.is_dsa_layer(1) && c.is_swa_layer(2) && c.is_dsa_layer(5) && c.is_dsa_layer(41), "3:1 pattern");
  CHECK(!c.is_moe_layer(0) && c.is_moe_layer(1) && c.is_moe_layer(41), "L0 dense + L1..41 MoE");
  CHECK(c.engram_slot(1) == 0 && c.engram_slot(11) == 1 && c.engram_slot(21) == 2 && c.engram_slot(31) == 3, "0-based Engram slots");
  CHECK(c.engram_slot(0) == -1 && c.engram_slot(2) == -1, "Non-Engram slots");

  // Verify exact EP=1, 2, 3, 4 partitioning invariants!
  for (int tp : {1, 2, 3, 4}) {
    int sum_e = 0, sum_dsa = 0, sum_swa = 0;
    for (int r = 0; r < tp; ++r) {
      auto er = c.expert_range(r, tp);
      auto dr = c.dsa_head_range(r, tp);
      auto sr = c.swa_head_range(r, tp);
      CHECK(er.begin == sum_e, "Contiguous expert range");
      CHECK(dr.begin == sum_dsa, "Contiguous DSA head range");
      CHECK(sr.begin == sum_swa, "Contiguous SWA head range");
      sum_e += er.count;
      sum_dsa += dr.count;
      sum_swa += sr.count;
    }
    CHECK(sum_e == 512 && sum_dsa == 32 && sum_swa == 64, "Full coverage across TP ranks");
  }

  // Explicitly check EP=3 {171, 171, 170}, DSA {11, 11, 10}, SWA {22, 21, 21}
  CHECK(c.expert_range(0, 3).count == 171 && c.expert_range(1, 3).count == 171 && c.expert_range(2, 3).count == 170, "EP=3 experts {171,171,170}");
  CHECK(c.dsa_head_range(0, 3).count == 11 && c.dsa_head_range(1, 3).count == 11 && c.dsa_head_range(2, 3).count == 10, "TP3 DSA {11,11,10}");
  CHECK(c.swa_head_range(0, 3).count == 22 && c.swa_head_range(1, 3).count == 21 && c.swa_head_range(2, 3).count == 21, "TP3 SWA {22,21,21}");

  // Verify Arch registry entry
  auto ae = entry();
  CHECK(ae.id == "hy41" && ae.matches(mc), "ArchEntry matches");
  auto arch = ae.create(mc);
  CHECK(arch->id() == "hy41", "Arch id");
  xenithium::model::Checkpoint empty_ck;
  xenithium::model::DeployParams dp;
  dp.cards = 4;
  dp.kv_bytes = 1;
  auto b = arch->budget(empty_ck, dp);
  // 1M tokens * 12 DSA layers * 324 B/tok (int4-g32 BF16 scales) = 3.797 GiB!
  const double kv_1m_gib = static_cast<double>(b.kv_bytes_per_token) * 1048576.0 / (1024.0 * 1024.0 * 1024.0);
  CHECK(kv_1m_gib > 3.7 && kv_1m_gib < 4.0, "1M INT4-g32 KV budget ~3.80 GiB");
  const double exp_gib = static_cast<double>(b.expert_bytes) / (1024.0 * 1024.0 * 1024.0);
  CHECK(exp_gib > 71.0 && exp_gib < 71.7, "INT4 routed expert budget ~71.35 GiB");

  fs::remove_all(tmp);
}

void test_engram_fp8_and_store() {
  // Verify FP8-E4M3FN LUT boundary values
  CHECK(fp8_e4m3fn_to_f32(0x00) == 0.0f, "FP8 +0");
  CHECK(fp8_e4m3fn_to_f32(0x38) == 1.0f, "FP8 +1.0");
  CHECK(fp8_e4m3fn_to_f32(0xB8) == -1.0f, "FP8 -1.0");
  CHECK(fp8_e4m3fn_to_f32(0x7E) == 448.0f, "FP8 max +448.0");
  CHECK(fp8_e4m3fn_to_f32(0xFE) == -448.0f, "FP8 min -448.0");
  CHECK(std::isnan(fp8_e4m3fn_to_f32(0x7F)), "FP8 NaN");

  // Synthetic HY41ENG1 round-trip test for BOTH mmap & pread!
  namespace fs = std::filesystem;
  const fs::path tmp = "/tmp/xenithium_test_hy41_eng";
  fs::create_directories(tmp);
  const std::string bin_p = (tmp / "engram_L1.bin").string();
  const std::string lut_p = (tmp / "lookup_table_L1.bin").string();

  std::vector<int32_t> lut(256);
  for (int i = 0; i < 256; ++i) lut[static_cast<size_t>(i)] = i * 3 + 7;
  {
    std::ofstream lf(lut_p, std::ios::binary);
    lf.write(reinterpret_cast<const char *>(lut.data()), static_cast<std::streamsize>(lut.size() * 4));
  }

  // Write 32 rows (2 rows per head * 16 heads)
  uint8_t hdr[64] = {};
  std::memcpy(hdr, "HY41ENG1", 8);
  auto put_u32 = [&](int off, uint32_t v) { std::memcpy(hdr + off, &v, 4); };
  auto put_u64 = [&](int off, uint64_t v) { std::memcpy(hdr + off, &v, 8); };
  put_u32(8, 1);    // version
  put_u32(12, 1);   // mode = fp8_e4m3
  put_u32(16, 1);   // layer_idx = 1
  put_u64(20, 32);  // n_rows = 32
  put_u32(28, 96);  // head_dim
  put_u32(32, 100); // row_bytes

  std::vector<uint8_t> rows(32 * 100, 0);
  const float scale_val = 0.25f;
  for (int r = 0; r < 32; ++r) {
    for (int j = 0; j < 96; ++j) {
      rows[static_cast<size_t>(r * 100 + j)] = (j % 2 == 0) ? 0x38 : 0xB8;  // +1.0, -1.0
    }
    std::memcpy(rows.data() + r * 100 + 96, &scale_val, 4);
  }
  {
    std::ofstream bf(bin_p, std::ios::binary);
    bf.write(reinterpret_cast<const char *>(hdr), 64);
    bf.write(reinterpret_cast<const char *>(rows.data()), static_cast<std::streamsize>(rows.size()));
  }

  std::vector<int64_t> hvs(16, 2), offs(16), mults = {101, 211, 307};
  for (int h = 0; h < 16; ++h) offs[static_cast<size_t>(h)] = h * 2;

  for (EngramBackend be : {EngramBackend::mmap, EngramBackend::pread}) {
    EngramLayerReader lr;
    lr.open(bin_p, lut_p, 1, hvs, offs, mults, 0, be);
    int64_t flat[16];
    lr.hash_token(10, 20, 30, flat);
    std::vector<uint16_t> out(16 * 96);
    lr.lookup_rows_bf16(flat, 16, out.data());
    for (int h = 0; h < 16; ++h) {
      CHECK(flat[h] >= offs[static_cast<size_t>(h)] && flat[h] < offs[static_cast<size_t>(h)] + 2, "Hash index in head range");
      CHECK(std::fabs(bf16_to_f32(out[static_cast<size_t>(h * 96 + 0)]) - 0.25f) == 0.0f, "FP8 decoded +0.25 exact");
      CHECK(std::fabs(bf16_to_f32(out[static_cast<size_t>(h * 96 + 1)]) + 0.25f) == 0.0f, "FP8 decoded -0.25 exact");
    }
  }
  // Synthetic 4-layer EngramStore test for persistent pool + lookup_slots_bf16 + start_async_slots/wait_async
  {
    const int lids[4] = {1, 11, 21, 31};
    std::ostringstream mj;
    mj << "{\n  \"engram_pad_id\": 0,\n  \"layers\": {\n";
    for (int s = 0; s < 4; ++s) {
      const int lid = lids[s];
      put_u32(16, static_cast<uint32_t>(lid));
      const std::string bname = "engram_L" + std::to_string(lid) + ".bin";
      const std::string lname = "lookup_table_L" + std::to_string(lid) + ".bin";
      {
        std::ofstream lf(tmp / lname, std::ios::binary);
        lf.write(reinterpret_cast<const char *>(lut.data()), static_cast<std::streamsize>(lut.size() * 4));
      }
      {
        std::ofstream bf(tmp / bname, std::ios::binary);
        bf.write(reinterpret_cast<const char *>(hdr), 64);
        bf.write(reinterpret_cast<const char *>(rows.data()), static_cast<std::streamsize>(rows.size()));
      }
      mj << "    \"" << lid << "\": {\"file\": \"" << bname << "\", \"lookup_table_file\": \"" << lname
         << "\", \"head_vocab_sizes\": [2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2], "
            "\"head_offsets\": [0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30], "
            "\"hash_multipliers\": [101, 211, 307]}" << (s < 3 ? ",\n" : "\n");
    }
    mj << "  }\n}\n";
    std::ofstream mf(tmp / "engram_meta.json");
    mf << mj.str();
  }
  {
    const uint64_t probed = EngramStore::probe_total_bytes(tmp.string());
    CHECK(probed > 0u, "EngramStore::probe_total_bytes returns non-zero size for synthetic store");
    CHECK(EngramStore::probe_total_bytes((tmp / "no_such_dir").string()) == 0u,
          "EngramStore::probe_total_bytes returns 0 cleanly on missing dir");
    EngramStore smm, spr;
    smm.open(tmp.string(), EngramBackend::mmap);
    spr.open(tmp.string(), EngramBackend::pread);
    CHECK(smm.is_mmap() && smm.total_bytes() == probed,
          "EngramStore::total_bytes matches probe_total_bytes in mmap mode");
    CHECK(!spr.is_mmap() && spr.total_bytes() == probed,
          "EngramStore::total_bytes matches exact on-disk file size in pread mode too");
    {
      const fs::path bad_dir = tmp / "bad_meta";
      fs::create_directories(bad_dir);
      std::ofstream bf(bad_dir / "engram_meta.json");
      bf << "{ invalid json ";
      bf.close();
      CHECK(EngramStore::probe_total_bytes(bad_dir.string()) == 0u,
            "EngramStore::probe_total_bytes returns 0 cleanly on malformed engram_meta.json");
    }
    const int32_t t0[3] = {10, 20, 30}, tm1[3] = {5, 10, 20}, tm2[3] = {0, 5, 10};
    std::vector<uint16_t> bm[4], bp[4], ba[4];
    uint16_t *pm[4], *pp[4], *pa[4];
    for (int i = 0; i < 4; ++i) {
      bm[i].assign(3 * 16 * 96, 0);
      bp[i].assign(3 * 16 * 96, 0);
      ba[i].assign(3 * 16 * 96, 0);
      pm[i] = bm[i].data();
      pp[i] = bp[i].data();
      pa[i] = ba[i].data();
    }
    smm.lookup_slots_bf16(0, 4, 3, t0, tm1, tm2, pm);
    spr.lookup_slots_bf16(0, 4, 3, t0, tm1, tm2, pp);
    spr.start_async_slots(0, 1, 3, t0, tm1, tm2, pa);
    spr.wait_async();
    spr.start_async_slots(1, 4, 3, t0, tm1, tm2, pa);
    spr.wait_async();
    for (int i = 0; i < 4; ++i) {
      std::vector<uint16_t> ref(3 * 16 * 96, 0);
      smm.lookup_batch_bf16(i, 3, t0, tm1, tm2, ref.data());
      CHECK(bm[i] == ref, "lookup_slots_bf16 mmap matches lookup_batch_bf16");
      CHECK(bp[i] == ref, "lookup_slots_bf16 pread matches lookup_batch_bf16");
      CHECK(ba[i] == ref, "start_async_slots/wait_async matches lookup_batch_bf16");
    }
  }
  fs::remove_all(tmp);

  // If live repacked Engram store exists on this machine, open & verify real lookup on BOTH mmap & pread!
  const std::string live_dir = "/mnt/kvssd/hy41-flash/packs/engram-fp8";
  if (fs::exists(fs::path(live_dir) / "engram_meta.json")) {
    EngramStore st_mm, st_pr;
    st_mm.open(live_dir, EngramBackend::mmap);
    st_pr.open(live_dir, EngramBackend::pread);
    const int32_t t0[2] = {791, 6864}, tm1[2] = {120002, 791}, tm2[2] = {120002, 120002};
    std::vector<uint16_t> o_mm(2 * 16 * 96), o_pr(2 * 16 * 96);
    st_mm.lookup_batch_bf16(0, 2, t0, tm1, tm2, o_mm.data());
    st_pr.lookup_batch_bf16(0, 2, t0, tm1, tm2, o_pr.data());
    CHECK(o_mm == o_pr, "Live 61.47 GiB engram-fp8 mmap vs pread BIT-EXACT match");
  }
}

void test_quant_and_ihc_ops() {
  // 1) INT4-g128 symmetric offset-8 unpack
  std::vector<uint32_t> packed(16, 0);
  for (int w = 0; w < 16; ++w) {
    uint32_t v = 0;
    for (int b = 0; b < 8; ++b) {
      const uint32_t nib = static_cast<uint32_t>((w * 8 + b) % 16);  // 0..15 -> -8..+7
      v |= (nib << (4 * b));
    }
    packed[static_cast<size_t>(w)] = v;
  }
  const uint16_t sc = f32_to_bf16_rne(0.5f);
  std::vector<float> out(128);
  unpack_int4_g128_row(packed.data(), &sc, 128, out.data());
  for (int i = 0; i < 128; ++i) {
    const float exp_v = static_cast<float>((i % 16) - 8) * 0.5f;
    CHECK(std::fabs(out[static_cast<size_t>(i)] - exp_v) < 1e-6f, "INT4-g128 offset-8 exact");
  }

  // 2) SwiGLU limit=10.0 clamp
  const float s_hi = swiglu_limit_scalar(25.0f, 30.0f, 10.0f);
  const float s_ref = (10.0f / (1.0f + std::exp(-10.0f))) * 10.0f;
  CHECK(std::fabs(s_hi - s_ref) < 1e-5f, "SwiGLU positive clamp=10.0");
  const float s_neg = swiglu_limit_scalar(-20.0f, -30.0f, 10.0f);
  const float s_neg_ref = (-20.0f / (1.0f + std::exp(20.0f))) * (-10.0f);
  CHECK(std::fabs(s_neg - s_neg_ref) < 1e-5f, "SwiGLU gate unclamped min, up clamped -10.0");

  // 3) iHC 4-stream FP32 zero-weight identity check
  const int H = 8;
  std::vector<float> streams(4 * H, 1.0f), fn(8 * 4 * H, 0.0f), base(8, 0.0f), sc2 = {1.0f, 1.0f};
  float post[4];
  std::vector<float> hout(H);
  ihc_pre_post_host(streams.data(), fn.data(), base.data(), sc2.data(), H, 2.0f, 1e-6f, 1e-5f, post, hout.data());
  for (int s = 0; s < 4; ++s) CHECK(std::fabs(post[s] - (1.0f + 1e-6f)) < 1e-6f, "iHC post sigmoid(0)*2 + eps");
  for (int j = 0; j < H; ++j) CHECK(std::fabs(hout[static_cast<size_t>(j)] - (2.0f + 4e-6f)) < 1e-5f, "iHC pre mix");

  // 4) GLM interleaved RoPE preserves norm
  std::vector<float> rvec(64);
  for (int i = 0; i < 64; ++i) rvec[static_cast<size_t>(i)] = static_cast<float>(i - 32) * 0.1f;
  double n0 = 0.0;
  for (float x : rvec) n0 += x * x;
  apply_rope_glm_host(rvec.data(), 64, 12345, 10000000.0f);
  double n1 = 0.0;
  for (float x : rvec) n1 += x * x;
  CHECK(std::fabs(n0 - n1) < 1e-3, "GLM RoPE norm preservation");
}

}  // namespace

void test_dense_quant_and_banding() {
  // 1) Synthetic Gaussian + 100x outlier test matrix [64, 128]
  const int N = 64, K = 128;
  std::vector<uint16_t> w_gauss(N * K), w_out(N * K);
  uint32_t rng = 0x12345678u;
  auto next_f = [&]() -> float {
    rng = rng * 1664525u + 1013904223u;
    float u1 = (static_cast<float>((rng >> 8) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    rng = rng * 1664525u + 1013904223u;
    float u2 = (static_cast<float>((rng >> 8) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2) * 0.05f;
  };
  for (int i = 0; i < N * K; ++i) {
    const uint16_t b = dq_f32_to_bf16_rne(next_f());
    w_gauss[static_cast<size_t>(i)] = b;
    w_out[static_cast<size_t>(i)] = b;
  }
  // Inject a 100x weight spike at (row=7, col=19)
  w_out[7 * K + 19] = dq_f32_to_bf16_rne(5.0f);
  CHECK(compute_bf16_w_outlier(w_gauss.data(), w_gauss.size()) < 10.0f, "Gaussian w_out < 10x");
  CHECK(compute_bf16_w_outlier(w_out.data(), w_out.size()) > 60.0f, "Spiky w_out > 60x");

  auto calc_snr = [](const std::vector<uint16_t> &ref, const std::vector<float> &dq) -> double {
    double s2 = 0.0, e2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const double r = dq_bf16_to_f32(ref[i]);
      const double d = r - static_cast<double>(dq[i]);
      s2 += r * r;
      e2 += d * d;
    }
    return -10.0 * std::log10(std::max(e2 / std::max(s2, 1e-30), 1e-30));
  };

  // I4_G32 roundtrip & SNR on Gaussian
  std::vector<uint32_t> i4_lo;
  std::vector<uint16_t> i4_sc;
  std::vector<float> i4_dq;
  pack_dense_i4_g32_soa16(w_gauss.data(), N, K, i4_lo, i4_sc);
  CHECK(i4_lo.size() == static_cast<size_t>((N / 16) * (K / 32) * 64), "I4_G32 lo size");
  CHECK(i4_sc.size() == static_cast<size_t>((N / 16) * (K / 32) * 16), "I4_G32 sc size");
  dequant_dense_i4_g32_soa16(i4_lo.data(), i4_sc.data(), N, K, i4_dq);
  CHECK(calc_snr(w_gauss, i4_dq) > 19.5, "I4_G32 Gaussian SNR > 19.5 dB");

  // Q6_G32 roundtrip & SNR on BOTH Gaussian and 100x outlier!
  std::vector<uint32_t> q6_lo, q6_hi;
  std::vector<uint16_t> q6_sc;
  std::vector<float> q6_dq;
  pack_dense_q6_g32_soa16(w_out.data(), N, K, q6_lo, q6_hi, q6_sc);
  CHECK(q6_lo.size() == static_cast<size_t>((N / 16) * (K / 32) * 64), "Q6_G32 lo size");
  CHECK(q6_hi.size() == static_cast<size_t>((N / 16) * (K / 32) * 32), "Q6_G32 hi size");
  CHECK(q6_sc.size() == static_cast<size_t>((N / 16) * (K / 32) * 16), "Q6_G32 sc size");
  dequant_dense_q6_g32_soa16(q6_lo.data(), q6_hi.data(), q6_sc.data(), N, K, q6_dq);
  std::printf("  [diag] I4_gauss=%.2f dB | Q6_out=%.2f dB\n", calc_snr(w_gauss, i4_dq), calc_snr(w_out, q6_dq));
  CHECK(calc_snr(w_out, q6_dq) > 27.0, "Q6_G32 100x outlier SNR > 27 dB");
  pack_dense_q6_g32_soa16(w_gauss.data(), N, K, q6_lo, q6_hi, q6_sc);
  dequant_dense_q6_g32_soa16(q6_lo.data(), q6_hi.data(), q6_sc.data(), N, K, q6_dq);
  std::printf("  [diag] Q6_gauss=%.2f dB\n", calc_snr(w_gauss, q6_dq));
  CHECK(calc_snr(w_gauss, q6_dq) > 32.0, "Q6_G32 Gaussian SNR > 32 dB");

  // NVFP4_G16 fake-quant on 100x outlier holds > 19.5 dB!
  std::vector<uint16_t> w_fp4 = w_out;
  fake_quant_nvfp4_g16_bf16(w_fp4, N, K);
  std::vector<float> fp4_f(N * K);
  for (size_t i = 0; i < w_fp4.size(); ++i) fp4_f[i] = dq_bf16_to_f32(w_fp4[i]);
  CHECK(calc_snr(w_out, fp4_f) > 19.5, "NVFP4_G16 100x outlier SNR > 19.5 dB");

  // Exact ESIMD unpack shift-formula verification against dequant_dense_q6_g32_soa16 & dequant_dense_i4_g32_soa16!
  {
    const size_t blk = 1 * (K / 32) + 2; // tile=1, g=2
    for (int lane = 0; lane < 16; ++lane) {
      const int row = 16 + lane;
      const float sc_q6 = dq_bf16_to_f32(q6_sc[blk * 16 + lane]);
      const float sc_i4 = dq_bf16_to_f32(i4_sc[blk * 16 + lane]);
      for (int h = 0; h < 2; ++h) {
        const uint32_t w_a = q6_lo[blk * 64 + h * 32 + 0 + lane];
        const uint32_t w_b = q6_lo[blk * 64 + h * 32 + 16 + lane];
        const uint32_t h32 = q6_hi[blk * 32 + h * 16 + lane];
        const uint32_t i4_a = i4_lo[blk * 64 + h * 32 + 0 + lane];
        const uint32_t i4_b = i4_lo[blk * 64 + h * 32 + 16 + lane];
        for (int qi = 0; qi < 4; ++qi) {
          const int k0 = 2 * 32 + h * 16 + qi * 2;
          const float q6_e = (static_cast<float>(((w_a >> (8 * qi)) & 0xFu) | (((h32 >> (4 * qi)) & 0x3u) << 4)) - 32.0f) * sc_q6;
          const float q6_o = (static_cast<float>(((w_a >> (8 * qi + 4)) & 0xFu) | (((h32 >> (4 * qi + 2)) & 0x3u) << 4)) - 32.0f) * sc_q6;
          CHECK(std::fabs(q6_e - q6_dq[row * K + k0]) < 1e-6f, "Q6 ESIMD lo-half even bit match");
          CHECK(std::fabs(q6_o - q6_dq[row * K + k0 + 1]) < 1e-6f, "Q6 ESIMD lo-half odd bit match");
          const float i4_e = (static_cast<float>((i4_a >> (8 * qi)) & 0xFu) - 8.0f) * sc_i4;
          const float i4_o = (static_cast<float>((i4_a >> (8 * qi + 4)) & 0xFu) - 8.0f) * sc_i4;
          CHECK(std::fabs(i4_e - i4_dq[row * K + k0]) < 1e-6f, "I4 ESIMD lo-half even bit match");
          CHECK(std::fabs(i4_o - i4_dq[row * K + k0 + 1]) < 1e-6f, "I4 ESIMD lo-half odd bit match");
          const int k1 = 2 * 32 + h * 16 + 8 + qi * 2;
          const float q6_e2 = (static_cast<float>(((w_b >> (8 * qi)) & 0xFu) | (((h32 >> (16 + 4 * qi)) & 0x3u) << 4)) - 32.0f) * sc_q6;
          const float q6_o2 = (static_cast<float>(((w_b >> (8 * qi + 4)) & 0xFu) | (((h32 >> (16 + 4 * qi + 2)) & 0x3u) << 4)) - 32.0f) * sc_q6;
          CHECK(std::fabs(q6_e2 - q6_dq[row * K + k1]) < 1e-6f, "Q6 ESIMD hi-half even bit match");
          CHECK(std::fabs(q6_o2 - q6_dq[row * K + k1 + 1]) < 1e-6f, "Q6 ESIMD hi-half odd bit match");
          const float i4_e2 = (static_cast<float>((i4_b >> (8 * qi)) & 0xFu) - 8.0f) * sc_i4;
          const float i4_o2 = (static_cast<float>((i4_b >> (8 * qi + 4)) & 0xFu) - 8.0f) * sc_i4;
          CHECK(std::fabs(i4_e2 - i4_dq[row * K + k1]) < 1e-6f, "I4 ESIMD hi-half even bit match");
          CHECK(std::fabs(i4_o2 - i4_dq[row * K + k1 + 1]) < 1e-6f, "I4 ESIMD hi-half odd bit match");
        }
      }
    }
  }

  // 1b) Bit-exact NVFP4-g16 E4M3fn encode/decode, Cascade 3 widen_e2m1 ALU formula, bf16(E2M1*E4M3) exactness & pack/dequant SNR!
  {
    for (uint32_t c = 0; c <= 0x7Eu; ++c) {
      const float fv = dq_fp8_e4m3_to_f32(static_cast<uint8_t>(c));
      const uint8_t re = dq_f32_to_fp8_e4m3_pos(fv);
      CHECK(re == static_cast<uint8_t>(c), "FP8 E4M3fn positive code exact roundtrip");
    }
    CHECK(dq_fp8_e4m3_to_f32(0x7Fu) == 0.0f && dq_fp8_e4m3_to_f32(0xFFu) == 0.0f, "FP8 E4M3fn NaN -> 0");
    CHECK(dq_f32_to_fp8_e4m3_pos(1000.0f) == 0x7Eu && dq_f32_to_fp8_e4m3_pos(-1.0f) == 0u, "FP8 E4M3fn clamp");

    for (uint16_t n = 0; n < 16u; ++n) {
      const uint16_t m = n & 7u;
      uint16_t bits = static_cast<uint16_t>((m << 6) + 0x3F00u);
      if (m == 0u) bits = 0u;
      if (m == 1u) bits = 0x3F00u;
      bits = static_cast<uint16_t>(bits | ((n & 8u) << 12));
      const float got = dq_bf16_to_f32(bits);
      const float ref = dq_e2m1_to_f32(static_cast<uint8_t>(n));
      CHECK(got == ref, "Cascade 3 widen_e2m1_256 ALU bit-exact vs E2M1 LUT");
    }

    for (uint8_t c4 = 0; c4 < 16u; ++c4) {
      const float v4 = dq_e2m1_to_f32(c4);
      for (uint8_t c8 = 0; c8 <= 0x7Eu; ++c8) {
        const float prod = v4 * dq_fp8_e4m3_to_f32(c8);
        const float rt = dq_bf16_to_f32(dq_f32_to_bf16_rne(prod));
        CHECK(rt == prod, "bf16(E2M1 * FP8_E4M3) bit-exact lossless theorem");
      }
    }

    std::vector<uint8_t> nv_wg, nv_sg, nv_wo, nv_so;
    float gsg = 0.0f, gso = 0.0f;
    std::vector<float> dq_g, dq_o;
    pack_dense_nvfp4_g16_vnni2(w_gauss.data(), N, K, nv_wg, nv_sg, gsg);
    CHECK(nv_wg.size() == static_cast<size_t>((N / 16) * (K / 16) * 128), "NVFP4 VNNI-2 weight byte size");
    CHECK(nv_sg.size() == static_cast<size_t>((N / 16) * (K / 16) * 16), "NVFP4 VNNI-2 scale byte size");
    dequant_dense_nvfp4_g16_vnni2(nv_wg.data(), nv_sg.data(), gsg, N, K, dq_g);
    pack_dense_nvfp4_g16_vnni2(w_out.data(), N, K, nv_wo, nv_so, gso);
    dequant_dense_nvfp4_g16_vnni2(nv_wo.data(), nv_so.data(), gso, N, K, dq_o);
    const double snr_g = calc_snr(w_gauss, dq_g);
    const double snr_o = calc_snr(w_out, dq_o);
    std::printf("  [diag] NVFP4_G16_gauss=%.2f dB | NVFP4_G16_100x_out=%.2f dB\n", snr_g, snr_o);
    CHECK(snr_g > 19.5, "NVFP4_G16 VNNI-2 Gaussian SNR > 19.5 dB");
    CHECK(snr_o > 19.5, "NVFP4_G16 VNNI-2 100x outlier SNR > 19.5 dB");
  }

  // 2) TP=1, 2, 3, 4 exact tile-band & K-band divisibility oracle!
  Config cfg;
  for (int tp = 1; tp <= 4; ++tp) {
    const int si = cfg.moe_intermediate / tp;
    CHECK(cfg.moe_intermediate % tp == 0 && (si % 32) == 0 && (si % 16) == 0, "TP shared_inter_local % 32 == 0");
    CHECK((cfg.n_routed_experts % 16) == 0 && (cfg.moe_hidden % 32) == 0 && (cfg.hidden % 32) == 0, "MoE band % 16/32");
    for (int rank = 0; rank < tp; ++rank) {
      for (int lid : {0, 1, 2, 3}) {
        const ShardRange hr = cfg.head_range(lid, rank, tp);
        const int n_lg = hr.count * cfg.v_head_dim;
        const int n_qb = hr.count * cfg.qk_head_dim();
        CHECK((n_lg % 16) == 0 && (n_lg % 32) == 0, "linear_gate & o_proj K % 32 == 0");
        CHECK((n_qb % 16) == 0 && (cfg.q_lora_rank % 32) == 0, "q_b_proj % 16/32");
        CHECK((cfg.q_lora_rank % 16) == 0 && (576 % 16) == 0 && (128 % 16) == 0, "qkvg_proj bands % 16");
      }
    }
  }
}


static void test_engram_nf4_g32() {
  // 4,096-row Gaussian round-trip test for HY41ENG1 mode=3 (NF4_G32, 54 B/row) across mmap & pread!
  const int N = 4096;
  std::mt19937 rng(20261225);
  std::normal_distribution<float> nd(0.0f, 0.89f);

  std::vector<uint16_t> orig(static_cast<size_t>(N) * 96u);
  std::vector<uint8_t> enc(static_cast<size_t>(N) * 54u);
  for (int r = 0; r < N; ++r) {
    for (int i = 0; i < 96; ++i) {
      orig[static_cast<size_t>(r) * 96u + i] = f32_to_bf16_rne(nd(rng));
    }
    encode_engram_row_nf4_g32(orig.data() + static_cast<size_t>(r) * 96u, enc.data() + static_cast<size_t>(r) * 54u);
  }

  // Write valid HY41ENG1 mode=3 binary + dummy LUT and read back via both mmap & pread!
  namespace fs = std::filesystem;
  const fs::path tmpdir = fs::temp_directory_path() / ("hy41_engram_nf4_test_" + std::to_string(::getpid()));
  fs::create_directories(tmpdir);
  const std::string bin_p = (tmpdir / "engram_L1.bin").string();
  const std::string lut_p = (tmpdir / "lookup_table_L1.bin").string();
  {
    std::ofstream bf(bin_p, std::ios::binary);
    uint8_t hdr[64]{};
    std::memcpy(hdr, "HY41ENG1", 8);
    auto put32 = [&](int off, uint32_t v) { std::memcpy(hdr + off, &v, 4); };
    auto put64 = [&](int off, uint64_t v) { std::memcpy(hdr + off, &v, 8); };
    put32(8, 1u);
    put32(12, 3u);   // mode = 3 (NF4_G32)
    put32(16, 1u);   // layer_idx = 1
    put64(20, static_cast<uint64_t>(N));
    put32(28, 96u);  // head_dim = 96
    put32(32, 54u);  // row_bytes = 54
    bf.write(reinterpret_cast<const char *>(hdr), 64);
    bf.write(reinterpret_cast<const char *>(enc.data()), static_cast<std::streamsize>(enc.size()));
    std::ofstream lf(lut_p, std::ios::binary);
    std::vector<int32_t> lut(128, 0);
    for (int i = 0; i < 128; ++i) lut[static_cast<size_t>(i)] = i;
    lf.write(reinterpret_cast<const char *>(lut.data()), static_cast<std::streamsize>(lut.size() * 4));
  }

  std::vector<int64_t> hvs(16, N / 16), offs(16), mults = {3, 5, 7};
  for (int h = 0; h < 16; ++h) offs[static_cast<size_t>(h)] = static_cast<int64_t>(h) * (N / 16);

  EngramLayerReader r_mmap, r_pread;
  r_mmap.open(bin_p, lut_p, 1, hvs, offs, mults, 0, EngramBackend::mmap);
  r_pread.open(bin_p, lut_p, 1, hvs, offs, mults, 0, EngramBackend::pread);
  CHECK(r_mmap.mode() == 3u && r_mmap.row_bytes() == 54, "NF4_G32 header mode=3 row_bytes=54");

  std::vector<int64_t> idxs(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) idxs[static_cast<size_t>(i)] = i;
  std::vector<uint16_t> out_m(static_cast<size_t>(N) * 96u), out_p(static_cast<size_t>(N) * 96u);
  r_mmap.lookup_rows_bf16(idxs.data(), N, out_m.data());
  r_pread.lookup_rows_bf16(idxs.data(), N, out_p.data());
  CHECK(out_m == out_p, "NF4_G32 mmap == pread bit-exact across 4096 rows");

  double cos_sum = 0.0;
  for (int r = 0; r < N; ++r) {
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int i = 0; i < 96; ++i) {
      const double a = bf16_to_f32(orig[static_cast<size_t>(r) * 96u + i]);
      const double b = bf16_to_f32(out_m[static_cast<size_t>(r) * 96u + i]);
      dot += a * b; n1 += a * a; n2 += b * b;
    }
    cos_sum += dot / std::sqrt(std::max(n1 * n2, 1e-24));
  }
  const double mean_cos = cos_sum / static_cast<double>(N);
  std::printf("[PASS] Engram NF4_G32 (mode=3, 54 B/row): 4096-row mean cos=%.6f, mmap==pread exact\n", mean_cos);
  CHECK(mean_cos >= 0.996, "NF4_G32 4096-row mean cosine >= 0.996");

  r_mmap.close();
  r_pread.close();
  std::error_code ec;
  fs::remove_all(tmpdir, ec);
}

void test_engram_pread_row_cache() {
  // 1. Env parser checks
  CHECK(parse_engram_cache_mb_env(nullptr) == 256u, "cache_mb env nullptr -> 256");
  CHECK(parse_engram_cache_mb_env("") == 256u && parse_engram_cache_mb_env("   ") == 256u, "cache_mb env empty/ws -> 256");
  CHECK(parse_engram_cache_mb_env("0") == 0u && parse_engram_cache_mb_env("off") == 0u &&
            parse_engram_cache_mb_env("FALSE") == 0u && parse_engram_cache_mb_env("no") == 0u,
        "cache_mb env off words -> 0");
  CHECK(parse_engram_cache_mb_env("512") == 512u && parse_engram_cache_mb_env(" 128 ") == 128u,
        "cache_mb env numeric parsing");
  CHECK(parse_engram_cache_mb_env("999999") == 65536u, "cache_mb env clamps at 65536");
  CHECK(parse_engram_cache_mb_env("-5") == 256u && parse_engram_cache_mb_env("abc") == 256u,
        "cache_mb env invalid falls back to 256");

  namespace fs = std::filesystem;
  const fs::path tmpdir = fs::temp_directory_path() / ("hy41_engram_cache_test_" + std::to_string(::getpid()));
  fs::create_directories(tmpdir);

  constexpr int N = 2048;
  std::mt19937 rng(0xC0FFEE41u);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_real_distribution<float> sdist(0.01f, 0.5f);

  // Create a 4-layer EngramStore directory with FP8 (mode=1) tables so we test both layer & store paths
  const int layer_ids[4] = {1, 11, 21, 31};
  std::vector<int32_t> lut(256);
  for (int i = 0; i < 256; ++i) lut[static_cast<size_t>(i)] = (i * 17 + 3) & 255;

  for (int s = 0; s < 4; ++s) {
    const std::string bin_p = (tmpdir / ("engram_L" + std::to_string(layer_ids[s]) + ".bin")).string();
    const std::string lut_p = (tmpdir / ("lookup_table_L" + std::to_string(layer_ids[s]) + ".bin")).string();
    std::ofstream bf(bin_p, std::ios::binary);
    uint8_t hdr[64] = {};
    std::memcpy(hdr, "HY41ENG1", 8);
    auto put32 = [&](int off, uint32_t v) { std::memcpy(hdr + off, &v, 4); };
    auto put64 = [&](int off, uint64_t v) { std::memcpy(hdr + off, &v, 8); };
    put32(8, 1u);
    put32(12, 1u);  // FP8
    put32(16, static_cast<uint32_t>(layer_ids[s]));
    put64(20, static_cast<uint64_t>(N));
    put32(28, 96u);
    put32(32, 100u);
    bf.write(reinterpret_cast<const char *>(hdr), 64);
    std::vector<uint8_t> raw(static_cast<size_t>(N) * 100u);
    for (int r = 0; r < N; ++r) {
      uint8_t *p = raw.data() + static_cast<size_t>(r) * 100u;
      for (int j = 0; j < 96; ++j) p[j] = static_cast<uint8_t>(bdist(rng) & 0x7Eu);
      const float sc = sdist(rng);
      std::memcpy(p + 96, &sc, 4);
    }
    bf.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    std::ofstream lf(lut_p, std::ios::binary);
    lf.write(reinterpret_cast<const char *>(lut.data()), static_cast<std::streamsize>(lut.size() * 4));
  }
  {
    std::ofstream mf(tmpdir / "engram_meta.json");
    mf << "{\n  \"engram_pad_id\": 0,\n  \"layers\": {\n";
    for (int s = 0; s < 4; ++s) {
      mf << "    \"" << layer_ids[s] << "\": {\n"
         << "      \"file\": \"engram_L" << layer_ids[s] << ".bin\",\n"
         << "      \"lookup_table_file\": \"lookup_table_L" << layer_ids[s] << ".bin\",\n"
         << "      \"head_vocab_sizes\": [128,128,128,128,128,128,128,128,128,128,128,128,128,128,128,128],\n"
         << "      \"head_offsets\": [0,128,256,384,512,640,768,896,1024,1152,1280,1408,1536,1664,1792,1920],\n"
         << "      \"hash_multipliers\": [3, 5, 7]\n"
         << "    }" << (s < 3 ? "," : "") << "\n";
    }
    mf << "  }\n}\n";
  }

  // 2. Zero-allocation guarantee in mmap mode & disabled pread mode
  EngramStore st_mmap, st_pread_off, st_pread_on;
  st_mmap.open(tmpdir.string(), EngramBackend::mmap);
  st_pread_off.open(tmpdir.string(), EngramBackend::pread, /*pread_cache_mb=*/0);
  st_pread_on.open(tmpdir.string(), EngramBackend::pread, /*pread_cache_mb=*/4);  // 1 MiB / layer (~5000 rows/layer)
  CHECK(st_mmap.cache_stats().bytes == 0u && st_mmap.cache_stats().capacity_rows == 0u,
        "mmap mode allocates 0 EngramRowCache bytes");
  CHECK(st_pread_off.cache_stats().bytes == 0u && st_pread_off.cache_stats().capacity_rows == 0u,
        "pread cache=0 allocates 0 EngramRowCache bytes");
  CHECK(st_pread_on.cache_stats().bytes > 0u && st_pread_on.cache_stats().capacity_rows >= 4u * 4096u,
        "pread cache=4 MiB allocates >= 4*4096 rows across 4 layers");

  // 3. Bit-exactness (cache ON == cache OFF == mmap) + intra-batch dedup + warm cache hit rate across all 4 slots
  constexpr int kRows = 64;
  std::vector<int32_t> t0(kRows), t1(kRows), t2(kRows);
  // Zipf-like repeated token triples so both intra-batch dedup and cross-step cache hits trigger heavily
  for (int r = 0; r < kRows; ++r) {
    const int hot = (r % 8 == 0) ? (r / 8) : (r % 6);
    t0[static_cast<size_t>(r)] = (hot * 3 + 1) & 255;
    t1[static_cast<size_t>(r)] = (hot * 5 + 2) & 255;
    t2[static_cast<size_t>(r)] = (hot * 7 + 4) & 255;
  }
  std::array<std::vector<uint16_t>, 4> out_m, out_off, out_on1, out_on2, out_async;
  uint16_t *pm[4], *poff[4], *pon1[4], *pon2[4], *pasync[4];
  for (int s = 0; s < 4; ++s) {
    const size_t n = static_cast<size_t>(kRows) * 16u * 96u;
    out_m[static_cast<size_t>(s)].resize(n);
    out_off[static_cast<size_t>(s)].resize(n);
    out_on1[static_cast<size_t>(s)].resize(n);
    out_on2[static_cast<size_t>(s)].resize(n);
    out_async[static_cast<size_t>(s)].resize(n);
    pm[s] = out_m[static_cast<size_t>(s)].data();
    poff[s] = out_off[static_cast<size_t>(s)].data();
    pon1[s] = out_on1[static_cast<size_t>(s)].data();
    pon2[s] = out_on2[static_cast<size_t>(s)].data();
    pasync[s] = out_async[static_cast<size_t>(s)].data();
  }
  st_mmap.lookup_slots_bf16(0, 4, kRows, t0.data(), t1.data(), t2.data(), pm);
  st_pread_off.lookup_slots_bf16(0, 4, kRows, t0.data(), t1.data(), t2.data(), poff);
  st_pread_on.lookup_slots_bf16(0, 4, kRows, t0.data(), t1.data(), t2.data(), pon1);
  const EngramCacheStats st1 = st_pread_on.cache_stats();
  // Second pass with identical working set: must hit 100% in dedup + 2-way cache (0 new ::pread calls!)
  st_pread_on.lookup_slots_bf16(0, 4, kRows, t0.data(), t1.data(), t2.data(), pon2);
  const EngramCacheStats st2 = st_pread_on.cache_stats();
  // Async prefetch path parity check
  st_pread_on.start_async_slots(0, 4, kRows, t0.data(), t1.data(), t2.data(), pasync);
  st_pread_on.wait_async();

  for (int s = 0; s < 4; ++s) {
    CHECK(out_on1[static_cast<size_t>(s)] == out_off[static_cast<size_t>(s)],
          "pread RowCache cold pass bit-exact vs uncached pread");
    CHECK(out_on2[static_cast<size_t>(s)] == out_off[static_cast<size_t>(s)],
          "pread RowCache warm pass bit-exact vs uncached pread");
    CHECK(out_async[static_cast<size_t>(s)] == out_m[static_cast<size_t>(s)],
          "pread RowCache async slots bit-exact vs mmap");
  }
  CHECK(st1.dedup_hits > 0u && st1.pread_calls > 0u && st1.pread_calls < static_cast<uint64_t>(4 * kRows * 16),
        "cold pass intra-batch dedup cuts ::pread calls strictly below total indices");
  CHECK(st2.pread_calls == st1.pread_calls && st2.hits > st1.hits,
        "warm pass achieves 100% cache+dedup hit rate with 0 new ::pread calls");

  // 4. Tiny-cache eviction + 8-thread concurrent hammering (stripe mutex + race-free eviction stress)
  const std::string bin0 = (tmpdir / "engram_L1.bin").string();
  const std::string lut0 = (tmpdir / "lookup_table_L1.bin").string();
  std::vector<int64_t> hvs(16, N / 16), offs(16), mults = {3, 5, 7};
  for (int h = 0; h < 16; ++h) offs[static_cast<size_t>(h)] = static_cast<int64_t>(h) * (N / 16);

  EngramLayerReader ref_uncached, tiny_cached;
  ref_uncached.open(bin0, lut0, 1, hvs, offs, mults, 0, EngramBackend::pread, /*pread_cache_bytes=*/0);
  tiny_cached.open(bin0, lut0, 1, hvs, offs, mults, 0, EngramBackend::pread, /*pread_cache_bytes=*/16u * 1024u);
  CHECK(tiny_cached.cache_stats().capacity_rows > 0u && tiny_cached.cache_stats().capacity_rows < 128u,
        "tiny cache forces heavy 2-way evictions across 2048 rows");

  std::vector<int64_t> all_idx(N);
  for (int i = 0; i < N; ++i) all_idx[static_cast<size_t>(i)] = i;
  std::vector<uint16_t> ref_all(static_cast<size_t>(N) * 96u);
  ref_uncached.lookup_rows_bf16(all_idx.data(), N, ref_all.data());

  // 4a. Eviction sweep via lookup_rows_bf16 with duplicates
  std::vector<int64_t> mix_idx;
  mix_idx.reserve(static_cast<size_t>(N) * 2u);
  for (int i = 0; i < N; ++i) {
    mix_idx.push_back(i);
    mix_idx.push_back(i % 64);  // hot repeating keys mixed with streaming eviction keys
  }
  std::vector<uint16_t> mix_out(mix_idx.size() * 96u);
  tiny_cached.lookup_rows_bf16(mix_idx.data(), static_cast<int>(mix_idx.size()), mix_out.data());
  bool mix_exact = true;
  for (size_t i = 0; i < mix_idx.size(); ++i) {
    const int64_t r = mix_idx[i];
    if (std::memcmp(mix_out.data() + i * 96u, ref_all.data() + static_cast<size_t>(r) * 96u, 96u * 2u) != 0) {
      mix_exact = false;
      break;
    }
  }
  CHECK(mix_exact, "tiny 2-way cache under heavy eviction + dedup matches uncached pread bit-exact");

  // 4b. 8 concurrent threads hammering lookup_row_range_bf16 directly on the SAME reader
  std::atomic<int> race_mismatches{0};
  std::vector<std::thread> threads;
  constexpr int kThreads = 8;
  constexpr int kRounds = 128;
  constexpr int kBatch = 32;
  for (int tid = 0; tid < kThreads; ++tid) {
    threads.emplace_back([&, tid]() {
      std::mt19937 trng(0x13579Bu + static_cast<uint32_t>(tid) * 997u);
      std::vector<int64_t> q(kBatch);
      std::vector<uint16_t> out(static_cast<size_t>(kBatch) * 96u);
      for (int rd = 0; rd < kRounds; ++rd) {
        for (int j = 0; j < kBatch; ++j) {
          // 70% hot working set [0..47], 30% cold eviction [0..2047]
          q[static_cast<size_t>(j)] = (trng() % 10u < 7u) ? static_cast<int64_t>(trng() % 48u)
                                                          : static_cast<int64_t>(trng() % static_cast<uint32_t>(N));
        }
        tiny_cached.lookup_row_range_bf16(q.data(), 0, kBatch, out.data());
        for (int j = 0; j < kBatch; ++j) {
          const int64_t r = q[static_cast<size_t>(j)];
          if (std::memcmp(out.data() + static_cast<size_t>(j) * 96u,
                          ref_all.data() + static_cast<size_t>(r) * 96u, 96u * 2u) != 0) {
            race_mismatches.fetch_add(1, std::memory_order_relaxed);
            return;
          }
        }
      }
    });
  }
  for (auto &th : threads) th.join();
  const EngramCacheStats tstats = tiny_cached.cache_stats();
  CHECK(race_mismatches.load() == 0, "8-thread concurrent pread RowCache stress: 0 torn/corrupt rows");
  CHECK(tstats.hits > 0u && tstats.misses > 0u, "8-thread stress exercised both hits and evicting misses");
  const double hit_pct = 100.0 * static_cast<double>(tstats.hits) /
                         static_cast<double>(std::max<uint64_t>(1u, tstats.hits + tstats.misses));
  std::printf("[PASS] Engram pread RowCache: mmap=0B, cache=0->0B, warm_pread_delta=0, 8T_stress_mismatches=0, tiny_cache_hit=%.1f%% (hits=%llu misses=%llu dedup=%llu)\n",
              hit_pct, static_cast<unsigned long long>(tstats.hits),
              static_cast<unsigned long long>(tstats.misses),
              static_cast<unsigned long long>(tstats.dedup_hits));

  ref_uncached.close();
  tiny_cached.close();
  std::error_code ec;
  fs::remove_all(tmpdir, ec);
}

void test_engram_background_prefault() {
  // 1) Env parser checks
  CHECK(parse_engram_prefault_env(nullptr) == EngramPrefaultMode::auto_mode, "prefault env nullptr -> auto");
  CHECK(parse_engram_prefault_env("") == EngramPrefaultMode::auto_mode, "prefault env empty -> auto");
  CHECK(parse_engram_prefault_env("auto") == EngramPrefaultMode::auto_mode, "prefault env auto -> auto");
  CHECK(parse_engram_prefault_env("AUTO") == EngramPrefaultMode::auto_mode, "prefault env AUTO -> auto");
  CHECK(parse_engram_prefault_env("1") == EngramPrefaultMode::on, "prefault env 1 -> on");
  CHECK(parse_engram_prefault_env("on") == EngramPrefaultMode::on, "prefault env on -> on");
  CHECK(parse_engram_prefault_env("true") == EngramPrefaultMode::on, "prefault env true -> on");
  CHECK(parse_engram_prefault_env("0") == EngramPrefaultMode::off, "prefault env 0 -> off");
  CHECK(parse_engram_prefault_env("off") == EngramPrefaultMode::off, "prefault env off -> off");
  CHECK(parse_engram_prefault_env("false") == EngramPrefaultMode::off, "prefault env false -> off");
  CHECK(parse_engram_prefault_env("bogus") == EngramPrefaultMode::auto_mode, "prefault env unknown -> auto");

  // 2) Pure policy checks (128+ GB ON, <= 64 GB OFF, pread strictly OFF, overflow-safe)
  constexpr uint64_t GiB = uint64_t{1} << 30;
  const uint64_t kEngram61 = static_cast<uint64_t>(61.5 * static_cast<double>(GiB));
  CHECK(should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::auto_mode, kEngram61, 120 * GiB),
        "auto prefault ON for 61.5 GiB Engram on 128 GB host (120 GiB MemAvail)");
  CHECK(!should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::auto_mode, kEngram61, 58 * GiB),
        "auto prefault strictly OFF for 61.5 GiB Engram on 64 GB host (58 GiB MemAvail)");
  CHECK(should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::auto_mode, kEngram61,
                               kEngram61 + kEngramPrefaultAutoHeadroomBytes),
        "auto prefault ON at exact total + 32 GiB boundary");
  CHECK(!should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::auto_mode, kEngram61,
                                kEngram61 + kEngramPrefaultAutoHeadroomBytes - 1),
        "auto prefault OFF 1 byte below total + 32 GiB boundary");
  CHECK(!should_prefault_engram(EngramBackend::pread, EngramPrefaultMode::on, kEngram61, 512 * GiB),
        "prefault strictly OFF in pread mode even when forced ON");
  CHECK(!should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::off, kEngram61, 512 * GiB),
        "prefault strictly OFF when mode == off");
  CHECK(should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::on, kEngram61, 16 * GiB),
        "prefault explicit ON enables mmap prefault regardless of MemAvail");
  CHECK(!should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::auto_mode, 0u, 512 * GiB),
        "prefault OFF when total_bytes == 0");
  CHECK(!should_prefault_engram(EngramBackend::mmap, EngramPrefaultMode::auto_mode, ~uint64_t{0} - 10u, ~uint64_t{0}),
        "prefault policy overflow-safe on huge total_bytes");

  // 3) Live synthetic 4-layer EngramStore tests (4 x ~8 MiB = 32 MiB)
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / ("hy41_engram_prefault_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  struct EnvGuard {
    std::string prev;
    bool had_prev = false;
    EnvGuard() {
      if (const char *v = std::getenv("XEN_HY41_ENGRAM_PREFAULT")) {
        had_prev = true;
        prev = v;
      }
      ::unsetenv("XEN_HY41_ENGRAM_PREFAULT");
    }
    ~EnvGuard() {
      if (had_prev) ::setenv("XEN_HY41_ENGRAM_PREFAULT", prev.c_str(), 1);
      else ::unsetenv("XEN_HY41_ENGRAM_PREFAULT");
    }
  } env_guard;

  auto write_u32_le = [](uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
  };
  auto write_u64_le = [](uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFF);
  };

  // 16 heads x 5120 rows = 81920 rows x 100 B = 8.192 MiB per layer (~32.8 MiB total across 4 layers)
  constexpr int kVocabPerHead = 5120;
  constexpr uint64_t kRowsPerLayer = 16ull * static_cast<uint64_t>(kVocabPerHead);
  constexpr int kLayerIds[4] = {1, 11, 21, 31};
  std::vector<int32_t> lut(256);
  for (int i = 0; i < 256; ++i) lut[static_cast<size_t>(i)] = i;
  const std::vector<uint8_t> payload(static_cast<size_t>(kRowsPerLayer) * 100u, 0x3Cu);

  std::ostringstream mj;
  mj << "{\n  \"engram_pad_id\": 0,\n  \"layers\": {\n";
  for (int s = 0; s < 4; ++s) {
    const int lid = kLayerIds[s];
    const std::string bname = "engram_L" + std::to_string(lid) + ".bin";
    const std::string lname = "engram_L" + std::to_string(lid) + "_lut.bin";
    {
      std::ofstream lf(tmp / lname, std::ios::binary);
      lf.write(reinterpret_cast<const char *>(lut.data()), static_cast<std::streamsize>(lut.size() * 4));
    }
    {
      uint8_t hdr[64] = {};
      std::memcpy(hdr, "HY41ENG1", 8);
      write_u32_le(hdr + 8, 1);
      write_u32_le(hdr + 12, 1);
      write_u32_le(hdr + 16, static_cast<uint32_t>(lid));
      write_u64_le(hdr + 20, kRowsPerLayer);
      write_u32_le(hdr + 28, 96);
      write_u32_le(hdr + 32, 100);
      std::ofstream bf(tmp / bname, std::ios::binary);
      bf.write(reinterpret_cast<const char *>(hdr), 64);
      bf.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    mj << "    \"" << lid << "\": {\n"
       << "      \"file\": \"" << bname << "\",\n"
       << "      \"lookup_table_file\": \"" << lname << "\",\n"
       << "      \"head_vocab_sizes\": [";
    for (int h = 0; h < 16; ++h) mj << (h ? "," : "") << kVocabPerHead;
    mj << "],\n      \"head_offsets\": [";
    for (int h = 0; h < 16; ++h) mj << (h ? "," : "") << (h * kVocabPerHead);
    mj << "],\n      \"hash_multipliers\": [1000003, 1000033, 1000037]\n    }" << (s < 3 ? "," : "") << "\n";
  }
  mj << "  }\n}\n";
  {
    std::ofstream mf(tmp / "engram_meta.json");
    mf << mj.str();
  }

  // Case A: auto + 128 GiB mock RAM -> prefault starts and touches 100% of all 4 mmap layers!
  {
    EngramStore st;
    st.open(tmp.string(), EngramBackend::mmap, EngramStore::kCacheMbFromEnv, true, 128 * GiB);
    CHECK(st.prefault_started(), "auto + 128 GiB mock RAM launches background prefault");
    st.wait_prefault();
    CHECK(st.prefault_done(), "background prefault reaches done == true");
    CHECK(st.prefault_bytes_touched() == st.total_bytes(),
          "background prefault touches 100% of total_bytes across all 4 mmap layers");
  }

  // Case B: auto + 16 GiB mock RAM (<= 64 GB host / below total + 32 GiB) -> strictly OFF!
  {
    EngramStore st;
    st.open(tmp.string(), EngramBackend::mmap, EngramStore::kCacheMbFromEnv, true, 16 * GiB);
    CHECK(!st.prefault_started(), "auto + <= 64 GB mock RAM keeps prefault strictly OFF");
    CHECK(st.prefault_bytes_touched() == 0u, "prefault_bytes_touched == 0 when disabled");
  }

  // Case C: pread backend + forced XEN_HY41_ENGRAM_PREFAULT=1 + 512 GiB mock RAM -> strictly OFF!
  {
    ::setenv("XEN_HY41_ENGRAM_PREFAULT", "1", 1);
    EngramStore st;
    st.open(tmp.string(), EngramBackend::pread, EngramStore::kCacheMbFromEnv, true, 512 * GiB);
    CHECK(!st.prefault_started(), "pread mode keeps prefault strictly OFF even with PREFAULT=1");
  }

  // Case D: explicit XEN_HY41_ENGRAM_PREFAULT=0 + 512 GiB mock RAM -> strictly OFF!
  {
    ::setenv("XEN_HY41_ENGRAM_PREFAULT", "0", 1);
    EngramStore st;
    st.open(tmp.string(), EngramBackend::mmap, EngramStore::kCacheMbFromEnv, true, 512 * GiB);
    CHECK(!st.prefault_started(), "XEN_HY41_ENGRAM_PREFAULT=0 disables prefault even on 512 GiB RAM");
  }

  // Case E: Immediate ~EngramStore() + move-assign interrupt mid-prefault joins cleanly without leak/hang!
  {
    ::unsetenv("XEN_HY41_ENGRAM_PREFAULT");
    const auto t0 = std::chrono::steady_clock::now();
    {
      EngramStore st;
      st.open(tmp.string(), EngramBackend::mmap, EngramStore::kCacheMbFromEnv, true, 128 * GiB);
      CHECK(st.prefault_started(), "mid-prefault interrupt test started prefault");
      EngramStore moved(std::move(st));
      CHECK(moved.is_open(), "move-constructing EngramStore mid-prefault safely stops prefault and preserves store");
      CHECK(moved.start_prefault(128 * GiB), "moved EngramStore can cleanly restart background prefault");
      // Destructor runs immediately mid-prefault!
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 1000.0, "mid-prefault move + ~EngramStore() interrupt joins quickly with zero hang");
  }

  fs::remove_all(tmp);
  std::printf("[PASS] Engram background mmap prefault (policy + 128G/16G/pread + mid-prefault destroy)\n");
}

void test_carbon_audit_p1_fixes() {
  // ---- P1-1: Fail-closed cold-expert policy on IQ / Hadamard packs ----
  auto expect_throw = [](auto fn, const char *msg) {
    bool threw = false;
    try {
      fn();
    } catch (const std::runtime_error &) {
      threw = true;
    }
    CHECK(threw, msg);
  };
  auto expect_no_throw = [](auto fn, const char *msg) {
    bool threw = false;
    try {
      fn();
    } catch (...) {
      threw = true;
    }
    CHECK(!threw, msg);
  };
  expect_throw([]() { validate_hy41_cold_moe_policy(/*any_cold=*/true, /*use_cpu_moe=*/false, /*has_any_iq=*/true, 0); },
               "P1-1: cold IQ experts with cpu_moe=0 must fail closed");
  expect_throw([]() { validate_hy41_cold_moe_policy(/*any_cold=*/true, /*use_cpu_moe=*/false, /*has_any_iq=*/false, 128); },
               "P1-1: cold Hadamard experts with cpu_moe=0 must fail closed");
  expect_no_throw([]() { validate_hy41_cold_moe_policy(true, true, true, 128); },
                  "P1-1: cold IQ+Hadamard with cpu_moe=1 allowed");
  expect_no_throw([]() { validate_hy41_cold_moe_policy(false, false, true, 128); },
                  "P1-1: pure-VRAM IQ+Hadamard with cpu_moe=0 allowed");
  expect_no_throw([]() { validate_hy41_cold_moe_policy(true, false, false, 0); },
                  "P1-1: cold pure-INT4 non-Hadamard with cpu_moe=0 allowed (legacy INT4 bounce)");

  // ---- P1-2: Hy41Arch::validate() & budget() across Wave-1 INT4, Wave-2 pure IQ2_XXS, and mixed IQ+INT4 ----
  namespace fs = std::filesystem;
  const fs::path base_dir = fs::temp_directory_path() / ("hy41_p12_validate_" + std::to_string(::getpid()));
  fs::create_directories(base_dir);

  struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t elem_bytes;
  };
  auto write_synth_pack = [&](const fs::path &dir, const std::string &gu_mode, const std::string &dn_mode,
                              bool corrupt_dn_bytes = false, bool omit_dn = false) {
    fs::create_directories(dir);
    // Minimal 2-layer Hy4.1 config (L0 dense, L1 MoE+Engram, 4 routed experts, 256 hidden/inter)
    const std::string cfg_json = R"({
      "model_type": "hy_v4_flash",
      "architectures": ["HYV4FlashForConditionalGeneration"],
      "text_config": {
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "vocab_size": 64,
        "intermediate_size": 256,
        "first_k_dense_replace": 1,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "routed_expert_hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_attention_heads": 4,
        "swa_num_attention_heads": 4,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "v_head_dim": 64,
        "sliding_window": 512,
        "hc_mult": 4,
        "engram_layer_ids": [2]
      }
    })";
    { std::ofstream cf(dir / "config.json"); cf << cfg_json; }

    std::vector<SynthTensor> ts;
    auto add1 = [&](const std::string &n) { ts.push_back({n, "BF16", {1}, 2}); };
    add1("model.embed_tokens.weight");
    add1("model.norm.weight");
    add1("lm_head.weight");
    add1("model.hc_head.hc_head_fn");
    add1("model.hc_head.hc_head_base");
    add1("model.hc_head.hc_head_scale");
    for (int i = 0; i < 2; ++i) {
      const std::string p = "model.layers." + std::to_string(i);
      for (const char *suf : {
               ".input_layernorm.weight", ".post_attention_layernorm.weight",
               ".hc_attn_layer.hc_pre.hc_fn", ".hc_attn_layer.hc_pre.hc_base", ".hc_attn_layer.hc_pre.hc_scale",
               ".hc_mlp_layer.hc_pre.hc_fn", ".hc_mlp_layer.hc_pre.hc_base", ".hc_mlp_layer.hc_pre.hc_scale",
               ".self_attn.q_a_proj.weight", ".self_attn.q_a_layernorm.weight", ".self_attn.q_b_proj.weight",
               ".self_attn.kv_a_proj_with_mqa.weight", ".self_attn.kv_a_layernorm.weight", ".self_attn.kv_b_proj.weight",
               ".self_attn.linear_gate.weight", ".self_attn.o_proj.weight", ".self_attn.post_proj_norm.weight",
               ".self_attn.learnable_sink_param"}) {
        add1(p + suf);
      }
      if (i == 0) {
        for (const char *suf : {".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight", ".mlp.post_fc2_norm.weight"}) {
          add1(p + suf);
        }
      } else {
        for (const char *suf : {
                 ".mlp.gate.weight", ".mlp.gate.e_score_correction_bias",
                 ".mlp.routed_expert_down_proj.weight", ".mlp.routed_expert_up_proj.weight",
                 ".mlp.combine_output_norm.weight",
                 ".mlp.shared_experts.gate_proj.weight", ".mlp.shared_experts.up_proj.weight",
                 ".mlp.shared_experts.down_proj.weight",
                 ".engram_layer.value_proj.weight", ".engram_layer.value_proj.bias",
                 ".engram_layer.key_projs.0.weight", ".engram_layer.key_projs.0.bias",
                 ".engram_layer.norm_key.0.weight", ".engram_layer.norm_query.0.weight",
                 ".engram_layer.lookup_per_head_norms.0.weight",
                 ".engram_layer.unified_pre_gamma", ".engram_layer.unified_per_hc_scales.0"}) {
          add1(p + suf);
        }
        auto add_proj = [&](const std::string &base, const std::string &mode, int out_dim, int cols, bool corrupt) {
          if (mode == "int4") {
            ts.push_back({base + "_packed", "U32", {4, out_dim, cols / 8}, 4});
            ts.push_back({base + "_scale", "BF16", {4, out_dim, cols / 128}, 2});
          } else {
            const Hy41MatrixFmt f = (mode == "iq3_s") ? Hy41MatrixFmt::iq3s
                                  : (mode == "iq2_s") ? Hy41MatrixFmt::iq2s
                                                      : Hy41MatrixFmt::iq2xxs;
            const int64_t row_b = static_cast<int64_t>(hy41_matrix_expert_bytes(out_dim, cols, f) / static_cast<size_t>(out_dim));
            const int64_t actual_row_b = corrupt ? (row_b - 2) : row_b;
            ts.push_back({base + "_" + mode, "U8", {4, out_dim, actual_row_b}, 1});
          }
        };
        add_proj(p + ".mlp.experts.gate_up_proj", gu_mode, 512, 256, false);
        if (!omit_dn) add_proj(p + ".mlp.experts.down_proj", dn_mode, 256, 256, corrupt_dn_bytes);
      }
    }

    // Build minimal safetensors file
    std::string hdr = "{";
    uint64_t cur = 0;
    for (size_t idx = 0; idx < ts.size(); ++idx) {
      const auto &t = ts[idx];
      uint64_t n = 1;
      for (int64_t d : t.shape) n *= static_cast<uint64_t>(d);
      const uint64_t b = n * t.elem_bytes;
      if (idx > 0) hdr += ",";
      hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
      for (size_t j = 0; j < t.shape.size(); ++j) {
        if (j > 0) hdr += ",";
        hdr += std::to_string(t.shape[j]);
      }
      hdr += "],\"data_offsets\":[" + std::to_string(cur) + "," + std::to_string(cur + b) + "]}";
      cur += b;
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char *>(&hlen), 8);
    sf.write(hdr.data(), static_cast<std::streamsize>(hlen));
    std::vector<char> zeros(static_cast<size_t>(cur), 0);
    sf.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  };

  const fs::path d_int4 = base_dir / "pack_int4";
  const fs::path d_iq2xxs = base_dir / "pack_iq2xxs";
  const fs::path d_mixed = base_dir / "pack_mixed";
  const fs::path d_corrupt = base_dir / "pack_corrupt";
  const fs::path d_missing = base_dir / "pack_missing";
  write_synth_pack(d_int4, "int4", "int4");
  write_synth_pack(d_iq2xxs, "iq2_xxs", "iq2_xxs");
  write_synth_pack(d_mixed, "iq3_s", "int4");
  write_synth_pack(d_corrupt, "iq2_xxs", "iq2_xxs", /*corrupt_dn_bytes=*/true);
  write_synth_pack(d_missing, "iq2_xxs", "iq2_xxs", false, /*omit_dn=*/true);

  auto open_arch_and_ck = [](const fs::path &d) {
    auto mc = xenithium::model::ModelConfig::load(d.string());
    auto arch = xenithium::model::open_arch(mc);
    auto ck = xenithium::model::Checkpoint::open(d.string(), false);
    return std::make_pair(std::move(arch), std::move(ck));
  };
  xenithium::model::DeployParams dp;
  dp.cards = 1;
  dp.kv_bytes = 1;

  auto [a_i4, ck_i4] = open_arch_and_ck(d_int4);
  auto [a_iq, ck_iq] = open_arch_and_ck(d_iq2xxs);
  auto [a_mx, ck_mx] = open_arch_and_ck(d_mixed);
  auto [a_bd, ck_bd] = open_arch_and_ck(d_corrupt);
  auto [a_ms, ck_ms] = open_arch_and_ck(d_missing);

  CHECK(a_i4->validate(ck_i4, nullptr).empty(), "P1-2: Wave-1 INT4 pack validates with 0 errors");
  CHECK(a_iq->validate(ck_iq, nullptr).empty(), "P1-2: Wave-2 pure IQ2_XXS pack validates with 0 errors");
  CHECK(a_mx->validate(ck_mx, nullptr).empty(), "P1-2: Wave-2 mixed (iq3_s + int4) pack validates with 0 errors");
  CHECK(!a_bd->validate(ck_bd, nullptr).empty(), "P1-2: corrupted IQ2_XXS byte size caught by validate()");
  CHECK(!a_ms->validate(ck_ms, nullptr).empty(), "P1-2: missing down_proj caught by validate()");

  const auto ps_i4 = detect_hy41_pack_summary(ck_i4, 2, 1, 4, 256, 256);
  const auto ps_iq = detect_hy41_pack_summary(ck_iq, 2, 1, 4, 256, 256);
  const auto ps_mx = detect_hy41_pack_summary(ck_mx, 2, 1, 4, 256, 256);
  CHECK(!ps_i4.has_any_iq && ps_i4.has_any_int4, "P1-2: INT4 summary flags");
  CHECK(ps_iq.has_any_iq && !ps_iq.has_any_int4, "P1-2: pure IQ2_XXS summary flags (saves 4.69 MiB bounce)");
  CHECK(ps_mx.has_any_iq && ps_mx.has_any_int4, "P1-2: mixed IQ+INT4 summary flags");

  const auto b_i4 = a_i4->budget(ck_i4, dp);
  const auto b_iq = a_iq->budget(ck_iq, dp);
  const auto b_mx = a_mx->budget(ck_mx, dp);
  CHECK(b_i4.expert_bytes == static_cast<int64_t>(ps_i4.routed_bytes_all_experts), "P1-2: INT4 budget exact");
  CHECK(b_iq.expert_bytes == static_cast<int64_t>(ps_iq.routed_bytes_all_experts), "P1-2: IQ2_XXS budget exact");
  CHECK(b_mx.expert_bytes == static_cast<int64_t>(ps_mx.routed_bytes_all_experts), "P1-2: mixed budget exact");
  CHECK(b_iq.expert_bytes * 2 == b_i4.expert_bytes, "P1-2: IQ2_XXS (66B/256) == 0.5x INT4 (132B/256)");
  CHECK(b_iq.expert_step_bytes == b_iq.expert_bytes / 2, "P1-2: IQ2_XXS step bytes = topk/E * expert_bytes");

  // ---- P1-3: K=1024 fused q_a RMSNorm + Q8_G32 q_b_proj Split-K=8 math parity ----
  {
    constexpr int K = 1024;
    constexpr int ntiles = 4;  // N = 64 output rows
    constexpr int N = ntiles * 16;
    constexpr int G = K / 32;  // 32 groups
    std::mt19937 rng(0x1024BEEFu);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> id(-127, 127);
    std::vector<float> qa_in(K), qa_w(K), qb_sc(static_cast<size_t>(ntiles) * G * 16u);
    std::vector<int8_t> qb_w(static_cast<size_t>(ntiles) * G * 512u);
    for (int i = 0; i < K; ++i) { qa_in[static_cast<size_t>(i)] = ud(rng); qa_w[static_cast<size_t>(i)] = 0.5f + 0.5f * ud(rng); }
    for (auto &v : qb_w) v = static_cast<int8_t>(id(rng));
    for (auto &v : qb_sc) v = 0.01f + 0.05f * std::fabs(ud(rng));

    std::vector<float> got_norm(K, 0.0f), got_q(N, 0.0f);
    hy41_qb_qa_m1_k1024_splitk8_ref(ntiles, qa_in.data(), qa_w.data(), qb_w.data(), qb_sc.data(),
                                    1e-5f, got_norm.data(), got_q.data());

    // Naive full-K FP64 oracle
    double ss = 0.0;
    for (int i = 0; i < K; ++i) ss += static_cast<double>(qa_in[static_cast<size_t>(i)]) * qa_in[static_cast<size_t>(i)];
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(K) + 1e-5);
    std::vector<double> ref_norm(K);
    double max_norm_err = 0.0;
    for (int i = 0; i < K; ++i) {
      ref_norm[static_cast<size_t>(i)] = static_cast<double>(qa_in[static_cast<size_t>(i)]) * inv * qa_w[static_cast<size_t>(i)];
      max_norm_err = std::max(max_norm_err, std::fabs(ref_norm[static_cast<size_t>(i)] - got_norm[static_cast<size_t>(i)]));
    }
    double max_q_err = 0.0;
    for (int wg = 0; wg < ntiles; ++wg) {
      for (int r = 0; r < 16; ++r) {
        double acc = 0.0;
        for (int g = 0; g < G; ++g) {
          const size_t blk = static_cast<size_t>(wg) * G + static_cast<size_t>(g);
          const int8_t *wb = qb_w.data() + blk * 512u + static_cast<size_t>(r) * 32u;
          const double sc = qb_sc[blk * 16u + static_cast<size_t>(r)];
          double dot = 0.0;
          for (int c = 0; c < 32; ++c) dot += static_cast<double>(wb[c]) * ref_norm[static_cast<size_t>(g * 32 + c)];
          acc += dot * sc;
        }
        max_q_err = std::max(max_q_err, std::fabs(acc - got_q[static_cast<size_t>(wg * 16 + r)]));
      }
    }
    CHECK(max_norm_err < 1e-5 && max_q_err < 1e-3, "P1-3: K=1024 Split-K=8 (8x4 groups, pr<2) matches FP64 oracle");
    std::printf("[PASS] Carbon Audit P1 fixes: P1-1 fail-closed OK, P1-2 INT4/IQ2_XXS/Mixed validate+budget OK, P1-3 K=1024 max_q_err=%.2e\n",
                max_q_err);
  }

  std::error_code ec;
  fs::remove_all(base_dir, ec);
}

int main() {
  test_config_and_sharding();
  test_engram_fp8_and_store();
  test_engram_nf4_g32();
  test_engram_pread_row_cache();
  test_engram_background_prefault();
  test_carbon_audit_p1_fixes();
  test_quant_and_ihc_ops();
  test_dense_quant_and_banding();
  if (g_fail == 0) {
    // Verify XEN_HY41_DENSE_QUANT parser & labels for all NVFP4 modes
  {
    const auto check_mode = [](const char *val, xenithium::arch::hy41::Hy41DenseQuantMode exp, const char *exp_lbl) {
      setenv("XEN_HY41_DENSE_QUANT", val, 1);
      if (xenithium::arch::hy41::parse_hy41_dense_quant_mode() != exp) {
        std::fprintf(stderr, "FAIL parse_hy41_dense_quant_mode(%s)\n", val);
        std::exit(1);
      }
      if (std::string(xenithium::arch::hy41::hy41_dense_quant_mode_label(exp, true)) != exp_lbl) {
        std::fprintf(stderr, "FAIL hy41_dense_quant_mode_label(%s)\n", val);
        std::exit(1);
      }
    };
    check_mode("nvfp4", xenithium::arch::hy41::Hy41DenseQuantMode::nvfp4, "NVFP4-A2+Q8");
    check_mode("a2", xenithium::arch::hy41::Hy41DenseQuantMode::nvfp4, "NVFP4-A2+Q8");
    check_mode("nvfp4_eng_lm", xenithium::arch::hy41::Hy41DenseQuantMode::nvfp4_eng_lm, "NVFP4-A2+EngLM+Q8");
    check_mode("nvfp4_clean", xenithium::arch::hy41::Hy41DenseQuantMode::nvfp4_clean, "NVFP4-A3+Q8");
    check_mode("a3", xenithium::arch::hy41::Hy41DenseQuantMode::nvfp4_clean, "NVFP4-A3+Q8");
    unsetenv("XEN_HY41_DENSE_QUANT");
    if (xenithium::arch::hy41::parse_hy41_dense_quant_mode() != xenithium::arch::hy41::Hy41DenseQuantMode::q8) {
      std::fprintf(stderr, "FAIL default dense quant mode != q8\n");
      std::exit(1);
    }
  }
  std::printf("hy41-host: ALL CHECKS PASSED!\n");
    return 0;
  }
  std::fprintf(stderr, "hy41-host: %d FAILURES\n", g_fail);
  return 1;
}
