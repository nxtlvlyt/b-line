#include "../src/arch/nemochonk/attention.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

using namespace xenithium::nemochonk;

static void check_index(sycl::queue &q) {
  constexpr int ctx = 262144, top = 2048, width = top + 1;
  StageScratch scratch(q, 36); // exactly four outputs plus eight tiles per row
  Layer l(q, 0, ctx, &scratch);
  std::vector<uint32_t> ranks(4 * ctx);
  std::mt19937 rng(43);
  for (int i = 0; i < ctx; ++i) {
    ranks[i] = rng();
    ranks[ctx + i] = 7; // all equal
    ranks[2 * ctx + i] = i % 5; // >32767 ties at the threshold
    ranks[3 * ctx + i] = i;
  }
  auto *keys = l.alloc<uint32_t>(ranks.size());
  q.copy(ranks.data(), keys, ranks.size());
  auto *out = l.alloc<int32_t>(scratch.rows * width);
  for (int pos : {65535, 65536, 98302, 131070, 133118, ctx - 4}) {
    for (int rows = 1; rows <= 4; ++rows) {
      select_sparse(l, keys, out, pos, rows, true);
      std::vector<int32_t> ids(rows * width);
      q.copy(out, ids.data(), ids.size()).wait_and_throw();
      for (int r = 0; r < rows; ++r) {
        std::vector<int> order(pos + r + 1);
        std::iota(order.begin(), order.end(), 0);
        const auto *rank = ranks.data() + r * ctx;
        std::partial_sort(order.begin(), order.begin() + top, order.end(),
                          [&](int a, int b) { return rank[a] == rank[b] ? a < b : rank[a] > rank[b]; });
        std::sort(order.begin(), order.begin() + top);
        if (ids[r * width + top] != top ||
            !std::equal(order.begin(), order.begin() + top, ids.begin() + r * width))
          throw std::runtime_error("incorrect causal top-k selection");
      }
    }
  }
}

// Compare every FP32 head output, including the last partial segment and
// noncontiguous causal selections that differ between the verifier rows.
static void check_attention(sycl::queue &q) {
  constexpr int ctx = 2112, top = 2048, width = 16 * 256;
  Layer l(q, 0, ctx);
  PackedKV kv;
  kv.allocate(l);
  std::mt19937 rng(17);
  auto input = [&](int n) {
    std::vector<float> values(n);
    for (float &v : values)
      v = (int(rng() % 1024) - 512) / 256.f;
    auto *dst = l.alloc<float>(n);
    q.memcpy(dst, values.data(), n * sizeof(float)).wait_and_throw();
    return dst;
  };
  auto *query = input(kRows * width);
  auto *keys = input(ctx * 256);
  auto *values = input(ctx * 256);
  for (int pos = 0; pos < ctx; pos += kRows)
    kv.append(q, keys + pos * 256, values + pos * 256, pos, kRows);
  std::vector<int32_t> indices(kRows * (top + 1));
  for (int r = 0; r < kRows; ++r)
    for (int i = 0; i < top; ++i)
      indices[r * (top + 1) + i] = i + r + (i >= 513);
  auto *selected = l.alloc<int32_t>(indices.size());
  q.memcpy(selected, indices.data(), indices.size() * sizeof(int32_t));
  auto *partial = l.alloc<float>(kRows * 16 * 16 * 258);
  auto *out = l.alloc<float>(kRows * width);
  auto compare = [&](int pos, int rows, const int32_t *selection) {
    using Mode = PackedKV::HeadMode;
    std::vector<float> ref(rows * width), actual(rows * width);
    for (Mode mode : {Mode::single, Mode::pair, Mode::adaptive}) {
      const bool baseline = mode == Mode::single;
      q.memset(out, baseline ? 0 : 0xff, ref.size() * sizeof(float));
      kv.attend(q, query, selection, pos, rows, partial, out, nullptr, mode);
      q.memcpy(baseline ? ref.data() : actual.data(), out, ref.size() * sizeof(float)).wait_and_throw();
      if (!baseline && actual != ref)
        throw std::runtime_error("grouped packed attention mismatch");
    }
  };
  compare(0, 1, nullptr);
  compare(99, 29, nullptr);
  compare(2044, 4, nullptr);
  for (int rows = 1; rows <= 4; ++rows)
    compare(2048, rows, selected);
  compare(2048, kRows, selected);
}

// Full replacement, hits shared across verifier rows, invalidation after a
// rejected suffix and a rewind from host storage to identity addressing.
static void check_stream(sycl::queue &q, int slots) {
  constexpr int top = 2048, width = 16 * 256;
  const int rows = slots / top, ctx = 2 * slots + 33;
  Layer l(q, 0, ctx);
  PackedKV full, gpu;
  StreamKV stream;
  full.allocate(l);
  gpu.allocate(l, slots);
  stream.allocate(l, slots, true);
  auto input = [&](int n, int seed) {
    float *p = l.alloc<float>(n);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
      const unsigned x = (unsigned(id[0]) + seed) * 2654435769u;
      p[id] = float(int((x ^ (x >> 16)) & 1023) - 512) / 256;
    });
    return p;
  };
  auto *k = input(ctx * 256, 12), *v = input(ctx * 256, 47), *query = input(rows * width, 97);
  full.append(q, k, v, 0, ctx);
  gpu.append(q, k, v, 0, slots);
  stream.spill(l, gpu, slots);
  stream.host.append(q, k + slots * 256, v + slots * 256, slots, ctx - slots);
  auto *partial = l.alloc<float>(rows * 16 * 16 * 258);
  auto *out = l.alloc<float>(rows * width);
  std::vector<int32_t> ids(rows * (top + 1));
  auto *selected = l.alloc<int32_t>(ids.size());
  auto compare = [&](int start, int stride, bool direct = false) {
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < top; ++i)
        ids[r * (top + 1) + i] = start + r * stride + i;
    q.copy(ids.data(), selected, ids.size());
    auto compute = [&](PackedKV kv) {
      std::vector<float> result(rows * width);
      kv.attend(q, query, selected, ctx - rows, rows, partial, out, nullptr, PackedKV::HeadMode::adaptive);
      q.copy(out, result.data(), result.size()).wait_and_throw();
      return result;
    };
    const auto ref = compute(full);
    if (!direct)
      stream.resolve(l, gpu, selected, rows);
    const auto actual = compute(gpu);
    if (std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)))
      throw std::runtime_error("streamed attention changed head output");
  };
  compare(slots, top);
  compare(slots - 79, 1);
  // The second tile overlaps the previous one except for the 79 positions
  // below slots. Count the shared cold references separately from true hits.
  StreamKV::Reads stats[2];
  stream.drain(l, stats);
  if (stats[0].references || stats[1].references != 2u * slots || stats[1].misses != slots + 79u ||
      stats[1].merged != uint64_t(rows * 79 - rows * (rows - 1) / 2 - 79))
    throw std::runtime_error("incorrect KV demand statistics");
  l.prefill = true;
  compare(0, top);
  stream.drain(l, stats);
  if (stats[0].references != unsigned(slots) || stats[0].misses != unsigned(slots - 79) ||
      stats[0].merged || stats[1].references)
    throw std::runtime_error("KV interval reset or phase mismatch");
  compare(slots, top);
  const int p = 2 * slots - 3;
  stream.rewind(l, gpu, p, ctx);
  full.append(q, v, k, p, ctx - p);
  stream.host.append(q, v, k, p, ctx - p);
  compare(slots, top);
  stream.rewind(l, gpu, slots - 1, ctx);
  compare(0, 1, true);
  // Cross again on a partial batch, including a rewritten last GPU row.
  stream.spill(l, gpu, slots - 1);
  full.append(q, v, k, slots - 1, 17);
  stream.host.append(q, v, k, slots - 1, 17);
  compare(1, top);
}

int main() try {
  static_assert(xenithium::arch::nemochonk::cache_bytes(true) == 660);
  static_assert(xenithium::arch::nemochonk::cache_bytes(false) == 1280);
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  Layer l(q, 0, kRows);
  PackedKV kv;
  kv.allocate(l);
  constexpr int n = kRows * 256;
  float k[n]{}, v[n]{}, actual[2 * n], ks[kRows];
  int8_t keys[n];
  uint8_t values[n / 2];
  uint16_t vs[n / 32];
  std::mt19937 rng(42);
  for (int i = 256; i < n; ++i) {
    k[i] = (int(rng() % 2048) - 1024) * .013f;
    v[i] = (int(rng() % 2048) - 1024) * .017f * (i / 32 % 9);
  }
  // Exact ties, mixed signs, distinct scales and both nibble positions.
  k[256] = 127.f;
  v[256] = 7.f;
  for (int i = 1; i < 32; ++i)
    k[256 + i] = v[256 + i] = float(i % 14) - 6.5f;
  auto *dk = l.alloc<float>(n), *dv = l.alloc<float>(n), *decoded = l.alloc<float>(2 * n);
  q.memcpy(dk, k, sizeof k);
  q.memcpy(dv, v, sizeof v);
  kv.append(q, dk, dv, 0, kRows);
  kv.append(q, dk, dv, 5, 2);
  std::memcpy(k + 5 * 256, k, 512 * sizeof(float));
  std::memcpy(v + 5 * 256, v, 512 * sizeof(float));
  q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
    const int i = id[0];
    decoded[i] = kv.key(i / 256, i % 256);
    decoded[i + n] = kv.value(i / 256, i % 256);
  });
  q.memcpy(actual, decoded, sizeof actual);
  q.memcpy(keys, kv.keys, sizeof keys);
  q.memcpy(values, kv.values, sizeof values);
  q.memcpy(ks, kv.ks, sizeof ks);
  q.memcpy(vs, kv.vs, sizeof vs);
  q.wait_and_throw();
  for (int r = 0; r < kRows; ++r) {
    int8_t kc[256], vc[256];
    float scale;
    uint16_t scales[8];
    xenithium::kernels::qsa_ref_i8(k + r * 256, 256, kc, &scale);
    xenithium::kernels::qsa_ref_v4(v + r * 256, vc, scales);
    if (ks[r] != scale || std::memcmp(vs + r * 8, scales, sizeof scales))
      throw std::runtime_error("KV scale mismatch");
    for (int i = 0; i < 256; ++i) {
      const int j = r * 256 + i;
      uint32_t bits = uint32_t(scales[i / 32]) << 16;
      float s;
      std::memcpy(&s, &bits, sizeof s);
      if (keys[j] != kc[i] || ((values[j / 2] >> (4 * (i & 1))) & 15) != (vc[i] & 15) || actual[j] != kc[i] * scale ||
          actual[n + j] != vc[i] * s)
        throw std::runtime_error("KV code or decode mismatch");
    }
  }
  check_attention(q);
  check_index(q);
  check_stream(q, 16384);
  check_stream(q, 32768);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
