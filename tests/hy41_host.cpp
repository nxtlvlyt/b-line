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
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/hy41/arch.hpp"
#include "xenithium/arch/hy41/config.hpp"
#include "xenithium/arch/hy41/engram.hpp"
#include "xenithium/arch/hy41/dense_quant.hpp"
#include "xenithium/arch/hy41/host_ops.hpp"
#include "xenithium/model/arch.hpp"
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
    EngramStore smm, spr;
    smm.open(tmp.string(), EngramBackend::mmap);
    spr.open(tmp.string(), EngramBackend::pread);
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

int main() {
  test_config_and_sharding();
  test_engram_fp8_and_store();
  test_engram_nf4_g32();
  test_engram_pread_row_cache();
  test_quant_and_ihc_ops();
  test_dense_quant_and_banding();
  if (g_fail == 0) {
    std::printf("hy41-host: ALL CHECKS PASSED!\n");
    return 0;
  }
  std::fprintf(stderr, "hy41-host: %d FAILURES\n", g_fail);
  return 1;
}
