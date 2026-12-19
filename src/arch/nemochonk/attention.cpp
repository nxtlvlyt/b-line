#include "attention.hpp"

#include "../../kernels/attention/topk_wg.hpp"

#include <sycl/ext/intel/math.hpp>
#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <limits>
#include <stdexcept>

namespace xenithium::nemochonk {
namespace {

constexpr int kChannels = 3072;
constexpr int kHeads = 16, kDim = 256; // one shared MQA key/value per token
constexpr int kIndexHeads = 4, kIndexDim = 128;
constexpr int kTop = 2048;
constexpr int kSegment = 128;      // one work group per (head, segment)
constexpr int kPartial = kDim + 2; // unnormalised weighted sum, maximum, denominator
constexpr int kSG = 16;
constexpr int kWG = 256;

// Both indexer norms are affine LayerNorm (not the trunk's RMSNorm).
template <int N, class Output>
void layer_norm(sycl::queue &q, const float *x, const float *scale, const float *bias, Output *dst, int rows = 1) {
  q.parallel_for(sycl::nd_range<1>(rows * kWG, kWG), [=](sycl::nd_item<1> it) {
    const int i = it.get_local_linear_id();
    const int off = it.get_group_linear_id() * N;
    const auto group = it.get_group();
    float s = 0;
    for (int j = i; j < N; j += kWG)
      s += x[off + j];
    const float mean = sycl::reduce_over_group(group, s, sycl::plus<float>()) / N;
    float ss = 0;
    for (int j = i; j < N; j += kWG) {
      const float d = x[off + j] - mean;
      ss += d * d;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(group, ss, sycl::plus<float>()) / N + 1e-6f);
    for (int j = i; j < N; j += kWG)
      dst[off + j] = Output((x[off + j] - mean) * inv * scale[j] + bias[j]);
  });
}

// One sub-group per live key. ReLU precedes the signed per-head weights.
// Sortable uint32 keys allow reuse of B-Line's radix selector for signed scores.
sycl::event index_scores(sycl::queue &q, const float *query, const sycl::half *keys, const float *weights,
                         uint32_t *ranks, int pos, int rows, int stride) {
  constexpr int rows_per_group = kWG / kSG;
  const size_t groups = (pos + rows + rows_per_group - 1) / rows_per_group;
  return q.parallel_for(sycl::nd_range<1>(rows * groups * kWG, kWG),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                   const auto sg = it.get_sub_group();
                   const int r = it.get_group_linear_id() / groups;
                   const int count = pos + r + 1;
                   const int token = (it.get_group_linear_id() % groups) * rows_per_group + sg.get_group_linear_id();
                   if (token >= count)
                     return;
                   const int lane = sg.get_local_linear_id();
                   float dots[kIndexHeads] = {};
                   for (int j = lane; j < kIndexDim; j += kSG) {
                     const float k = float(keys[token * kIndexDim + j]);
                     for (int h = 0; h < kIndexHeads; ++h)
                       dots[h] += query[(r * kIndexHeads + h) * kIndexDim + j] * k;
                   }
                   float score = 0;
                   for (int h = 0; h < kIndexHeads; ++h) {
                     const float dot = sycl::reduce_over_group(sg, dots[h], sycl::plus<float>());
                     score += sycl::fmax(dot, 0.f) *
                              (weights[r * kIndexHeads + h] * (1.f / sycl::sqrt(float(kIndexDim * kIndexHeads))));
                   }
                   if (lane == 0) {
                     const auto bits = score == 0.f ? 0u : sycl::bit_cast<uint32_t>(score);
                     ranks[r * stride + token] = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
                   }
                 });
}

sycl::event select_tokens(sycl::queue &q, const uint32_t *ranks, int32_t *selected, int pos, int rows, int stride) {
  namespace tk = xenithium::kernels::topk;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    h.parallel_for(sycl::nd_range<1>(rows * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
      const int r = it.get_group_linear_id();
      const int count = pos + r + 1;
      auto *dst = selected + r * (kTop + 1);
      // The wide scan handles even >32767 scores tied at the threshold.
      // Exactly kTop valid indices are emitted in ascending position order.
      tk::topk_wg<true>(
          it, {&hist[0], &scratch[0]}, count, [](int) { return true; }, [=](int i) { return ranks[r * stride + i]; },
          [](int i) { return i; }, kTop, dst, dst + kTop);
    });
  });
}

// Unrotated MQA with inline KV decoding and FP32 arithmetic. Only selected positions
// participate in either softmax or the value reduction. Segment maxima keep
// both the local and cross-segment normalisation numerically stable.
// Each query row selects the same positions for all 16 MQA heads.
// Heads in a group share KV decoding and keep independent reductions.
template <int Heads, class Cache>
void attend_heads(sycl::queue &q, const float *query, Cache cache, const int32_t *selected, int pos, int rows,
                  float *partials, float *result, KernelTimes *events) {
  static_assert(kHeads % Heads == 0);
  const int segments = selected ? kTop / kSegment : pos / kSegment + 1;
  auto att = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> scores(Heads * kSegment, h);
    sycl::local_accessor<int32_t> positions(kSegment, h);
    h.parallel_for(sycl::nd_range<1>(rows * (kHeads / Heads) * segments * kWG, kWG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
                     const int g = it.get_group_linear_id();
                     const int head = (g / segments) * Heads, start = (g % segments) * kSegment;
                     const int row = head / kHeads;
                     const int count = selected ? kTop : pos + row + 1;
                     const int n = sycl::min(count - start, kSegment);
                     const int i = it.get_local_linear_id();
                     const auto group = it.get_group();
                     const auto sg = it.get_sub_group();
                     const int lane = sg.get_local_linear_id();
                     for (int r = sg.get_group_linear_id(); r < n; r += kWG / kSG) {
                       const int p = selected ? selected[row * (kTop + 1) + start + r] : start + r;
                       float dot[Heads]{};
                       for (int j = lane; j < kDim; j += kSG) {
                         const float key = cache.key(p, j);
#pragma unroll
                         for (int h = 0; h < Heads; ++h)
                           dot[h] += query[(head + h) * kDim + j] * key;
                       }
#pragma unroll
                       for (int h = 0; h < Heads; ++h) {
                         const float sum = sycl::reduce_over_group(sg, dot[h], sycl::plus<float>());
                         if (lane == 0)
                           scores[h * kSegment + r] = sum * (1.f / 16.f);
                       }
                       if (lane == 0)
                         positions[r] = p;
                     }
                     sycl::group_barrier(group);
                     float maximum[Heads], denom[Heads], y[Heads]{};
#pragma unroll
                     for (int h = 0; h < Heads; ++h) {
                       const float s = i < n ? scores[h * kSegment + i] : -std::numeric_limits<float>::infinity();
                       maximum[h] = sycl::reduce_over_group(group, s, sycl::maximum<float>());
                       const float a = i < n ? sycl::exp(s - maximum[h]) : 0.f;
                       denom[h] = sycl::reduce_over_group(group, a, sycl::plus<float>());
                       if (i < n)
                         scores[h * kSegment + i] = a;
                     }
                     sycl::group_barrier(group);
                     for (int r = 0; r < n; ++r) {
                       const float value = cache.value(positions[r], i);
#pragma unroll
                       for (int h = 0; h < Heads; ++h)
                         y[h] += scores[h * kSegment + r] * value;
                     }
#pragma unroll
                     for (int h = 0; h < Heads; ++h) {
                       if (segments == 1) {
                         result[(head + h) * kDim + i] = y[h] / denom[h];
                       } else {
                         const int slot = (head + h) * segments + g % segments;
                         float *partial = partials + slot * kPartial;
                         partial[i] = y[h];
                         if (i == 0) {
                           partial[kDim] = maximum[h];
                           partial[kDim + 1] = denom[h];
                         }
                       }
                     }
                   });
  });
  if (events)
    events->add(att, "attention");
  if (segments == 1)
    return;
  auto merge = q.parallel_for(sycl::range<1>(rows * kHeads * kDim), [=](sycl::id<1> id) {
    const int i = id[0];
    const float *p = partials + (i / kDim) * segments * kPartial;
    float maximum = p[kDim];
    for (int s = 1; s < segments; ++s)
      maximum = sycl::fmax(maximum, p[s * kPartial + kDim]);
    float sum = 0, denom = 0;
    for (int s = 0; s < segments; ++s, p += kPartial) {
      const float a = sycl::exp(p[kDim] - maximum);
      sum += a * p[i % kDim];
      denom += a * p[kDim + 1];
    }
    result[i] = sum / denom;
  });
  if (events)
    events->add(merge, "attention_merge");
}

} // namespace

void select_sparse(Layer &l, const uint32_t *ranks, int32_t *selected, int pos, int rows, bool tiled) {
  namespace tk = xenithium::kernels::topk;
  constexpr int tile = 32768;
  const int stride = l.ctx;
  const int tiles = (pos + rows + tile - 1) / tile;
  if (!tiled || rows > 4 || pos < 2 * tile || rows * (tiles + 1) > std::min(l.capacity, kSegment)) {
    l.record(select_tokens(l.q, ranks, selected, pos, rows, stride), "index_select");
    return;
  }
  // A position outside its tile's best kTop cannot win globally. Within
  // equal ranks the earlier position wins, both locally and at merge.
  auto *ids = selected + rows * (kTop + 1);
  auto partial = l.q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    h.parallel_for(sycl::nd_range<1>(rows * tiles * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
      const int g = it.get_group_linear_id(), r = g / tiles, start = (g % tiles) * tile;
      const int count = sycl::min(tile, pos + r + 1 - start);
      if (count <= 0)
        return;
      auto *dst = ids + g * (kTop + 1);
      tk::topk_wg<true>(
          it, {&hist[0], &scratch[0]}, count, [](int) { return true; },
          [=](int i) { return ranks[r * stride + start + i]; }, [=](int i) { return start + i; }, kTop, dst, dst + kTop);
    });
  });
  l.record(partial, "index_tiles");
  auto merge = l.q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    h.parallel_for(sycl::nd_range<1>(rows * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
      const int r = it.get_group_linear_id(), count = pos + r + 1;
      // Full tiles yield kTop candidates. The last tile may be shorter
      // than kTop, or empty for earlier rows in the same causal batch.
      const int candidates = count / tile * kTop + sycl::min(count % tile, kTop);
      const auto *src = ids + r * tiles * (kTop + 1);
      auto id = [=](int i) { return src[i + i / kTop]; };
      auto *dst = selected + r * (kTop + 1);
      tk::topk_wg<true>(
          it, {&hist[0], &scratch[0]}, candidates, [](int) { return true; },
          [=](int i) { return ranks[r * stride + id(i)]; }, id, kTop, dst, dst + kTop);
    });
  });
  l.record(merge, "index_select");
}

void PackedKV::attend(sycl::queue &q, const float *query, const int32_t *selected, int pos, int rows,
                      float *partials, float *result, KernelTimes *events, HeadMode mode) const {
  // Indexed rows always have 16 segments. Keep more groups in flight
  // for small decode batches and for the growing, unindexed prefix.
  if (mode == HeadMode::adaptive && selected && rows >= 3)
    attend_heads<16>(q, query, *this, selected, pos, rows, partials, result, events);
  else if (mode == HeadMode::adaptive && selected)
    attend_heads<4>(q, query, *this, selected, pos, rows, partials, result, events);
  else if (mode != HeadMode::single)
    attend_heads<2>(q, query, *this, selected, pos, rows, partials, result, events);
  else
    attend_heads<1>(q, query, *this, selected, pos, rows, partials, result, events);
}

void PackedKV::allocate(Layer &l, int rows, bool host) {
  if (!rows)
    rows = l.ctx;
  auto buffer = [&]<class T>(T *&dst, size_t n) {
    if (!host) {
      dst = l.alloc<T>(n);
      return;
    }
    dst = sycl::aligned_alloc_host<T>(128, n, l.q);
    if (!dst)
      throw std::bad_alloc();
    l.owned.push_back(dst);
  };
  buffer(keys, rows * kDim);
  buffer(values, rows * kDim / 2);
  buffer(ks, rows);
  buffer(vs, rows * kDim / 32);
}

void StreamKV::allocate(Layer &l, int capacity, bool stats) {
  slots = capacity;
  host.allocate(l, l.ctx, true);
  location = l.alloc<int>(l.ctx);
  owner = l.alloc<int>(slots);
  busy = l.alloc<int>(slots + 1 + int(stats)); // unique misses, then optional merged references
  misses = l.alloc<int>(slots);
  cursor = l.alloc<unsigned>(1);
  if (stats) {
    reads = l.alloc<Reads>(2);
    l.q.memset(reads, 0, 2 * sizeof(Reads));
  }
}

void StreamKV::drain(Layer &l, Reads (&result)[2]) const {
  if (!reads)
    throw std::logic_error("KV statistics disabled");
  l.q.copy(reads, result, 2).wait_and_throw();
  l.q.memset(reads, 0, sizeof(result));
}

static void copy_prefix(sycl::queue &q, const PackedKV &dst, const PackedKV &src, int n) {
  if (!n)
    return;
  q.copy(src.keys, dst.keys, n * kDim);
  q.copy(src.values, dst.values, n * kDim / 2);
  q.copy(src.ks, dst.ks, n);
  q.copy(src.vs, dst.vs, n * kDim / 32);
}

// The short path uses identity addressing until the first overflowing batch.
// Transfer the live prefix just once, then append directly into pinned RAM.
void StreamKV::spill(Layer &l, const PackedKV &gpu, int pos) const {
  copy_prefix(l.q, host, gpu, pos);
  const auto s = *this;
  l.q.parallel_for(sycl::range<1>(l.ctx), [=](sycl::id<1> id) {
    const int i = id[0];
    s.location[i] = i < pos ? i : -1;
    if (i < s.slots)
      s.owner[i] = s.location[i];
    if (i == 0)
      *s.cursor = pos;
  });
}

// Rolled-back rows can be rewritten by the verifier or a new conversation.
// Returning to the short path also restores the unindexed dense prefix.
void StreamKV::rewind(Layer &l, const PackedKV &gpu, int pos, int end) const {
  if (pos <= slots) {
    copy_prefix(l.q, gpu, host, pos);
    return;
  }
  const auto s = *this;
  l.q.parallel_for(sycl::range<1>(end - pos), [=](sycl::id<1> id) {
    const int p = pos + id[0], slot = s.location[p];
    if (slot >= 0) {
      s.owner[slot] = -1;
      s.location[p] = -1;
    }
  });
}

template <class T>
using DeviceAtomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>;

void StreamKV::resolve(Layer &l, const PackedKV &gpu, int32_t *selected, int rows) const {
  // No selection may be evicted until every head has finished reading it.
  // Even completely disjoint rows fit by construction.
  if (rows < 1 || rows > slots / kTop)
    throw std::logic_error("NemoChonk KV working set exceeded");
  const auto s = *this;
  const int n = rows * kTop;
  l.q.memset(busy, 0, (slots + 1 + int(reads != nullptr)) * sizeof(int));
  auto mark = l.q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
    const int i = id[0], p = selected[i + i / kTop];
    int slot = -1;
    if (DeviceAtomic<int>(s.location[p]).compare_exchange_strong(slot, -2)) {
      const int m = DeviceAtomic<int>(s.busy[s.slots]).fetch_add(1);
      s.misses[m] = p;
    } else if (slot >= 0) {
      DeviceAtomic<int>(s.busy[slot]).store(1);
    } else if (s.reads) {
      // The first reference marked this cold row -2. Its other consumers
      // share the fetch but were not hits in the pre-existing working set.
      DeviceAtomic<int>(s.busy[s.slots + 1]).fetch_add(1);
    }
  });
  l.record(mark, "kv_mark");

  // One subgroup per missing row. Tickets skip protected hits. As hits +
  // unique misses <= slots, at most one full turn of tickets is issued.
  // Power-of-two capacities keep the order intact across unsigned wrap.
  const int groups = std::min(n, 2048);
  auto *stats = reads ? reads + int(!l.prefill) : nullptr;
  auto fetch = l.q.parallel_for(sycl::nd_range<1>(groups * kSG, kWG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
        if (stats && it.get_global_linear_id() == 0) {
          stats->references += n;
          stats->misses += s.busy[s.slots];
          stats->merged += s.busy[s.slots + 1];
        }
        auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        for (int m = it.get_global_linear_id() / kSG; m < s.busy[s.slots]; m += groups) {
          const int p = s.misses[m];
          int dst = 0;
          if (!lane) {
            do {
              dst = DeviceAtomic<unsigned>(*s.cursor).fetch_add(1) & (s.slots - 1);
            } while (s.busy[dst]);
            const int old = s.owner[dst];
            if (old >= 0)
              s.location[old] = -1;
            s.location[p] = dst;
            s.owner[dst] = p;
            gpu.ks[dst] = s.host.ks[p];
          }
          dst = sycl::group_broadcast(sg, dst, 0);
          if (lane < 8)
            gpu.vs[dst * 8 + lane] = s.host.vs[p * 8 + lane];
#pragma unroll
          for (int j = lane; j < kDim; j += kSG)
            gpu.keys[dst * kDim + j] = s.host.keys[p * kDim + j];
#pragma unroll
          for (int j = lane; j < kDim / 2; j += kSG)
            gpu.values[dst * kDim / 2 + j] = s.host.values[p * kDim / 2 + j];
        }
      });
  l.record(fetch, "kv_fetch");
  // Preserve logical top-k order. The existing attention kernels see only
  // device addresses and perform the same floating-point reductions.
  auto remap = l.q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
    const int i = id[0], j = i + i / kTop;
    selected[j] = s.location[selected[j]];
  });
  l.record(remap, "kv_remap");
}

// Match QSA's int8-v4 quantizer. Each subgroup covers one 32-value group,
// with adjacent dimensions packed by the same lane. Every append replaces
// both scales and codes, including rewrites after speculative rollback.
sycl::event PackedKV::append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const {
  const auto out = *this;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> inv(9, h);
    h.parallel_for(sycl::nd_range<1>(rows * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      namespace math = sycl::ext::intel::math;
      const int row = it.get_group_linear_id(), p = pos + row;
      const int i = it.get_local_linear_id(), j = row * kDim + 2 * i;
      const float a = key[j], b = key[j + 1], c = value[j], d = value[j + 1];
      const float ka =
          sycl::reduce_over_group(it.get_group(), sycl::fmax(sycl::fabs(a), sycl::fabs(b)), sycl::maximum<float>());
      const float va =
          sycl::reduce_over_group(it.get_sub_group(), sycl::fmax(sycl::fabs(c), sycl::fabs(d)), sycl::maximum<float>());
      if (i == 0)
        inv[8] = ka > 0 ? math::fdiv_rn(127.f, ka) : 0.f;
      if (i == 64)
        out.ks[p] = ka > 0 ? math::fdiv_rn(ka, 127.f) : 0.f;
      if (i % 16 == 0) {
        const bf16 scale(va > 0 ? math::fdiv_rn(va, 7.f) : 0.f);
        out.vs[p * 8 + i / 16] = scale;
        inv[i / 16] = float(scale) > 0 ? math::fdiv_rn(1.f, float(scale)) : 0.f;
      }
      sycl::group_barrier(it.get_group());
      const float ki = inv[8], vi = inv[i / 16];
      out.keys[p * kDim + 2 * i] = int8_t(sycl::clamp(sycl::rint(a * ki), -127.f, 127.f));
      out.keys[p * kDim + 2 * i + 1] = int8_t(sycl::clamp(sycl::rint(b * ki), -127.f, 127.f));
      const int lo = int(sycl::clamp(sycl::rint(c * vi), -7.f, 7.f));
      const int hi = int(sycl::clamp(sycl::rint(d * vi), -7.f, 7.f));
      out.values[p * 128 + i] = uint8_t((lo & 15) | ((hi & 15) << 4));
    });
  });
}

Attention::Attention(Layer &l, bool v4) : owner_(&l) {
  if (l.ctx < 1 || l.ctx > (1 << 20) || !l.q.is_in_order()) {
    throw std::invalid_argument("invalid NemoChonk attention context or queue");
  }
  const int slots = configured_kv_slots(l.ctx, v4);
  if (v4) {
    packed_.allocate(l, slots);
    if (slots)
      stream_.allocate(l, slots, prefill_option("XEN_NEMO_KV_STATS"));
    if (const char *flag = std::getenv("XEN_NEMO_ATTN_HEADS")) {
      const std::string_view mode(flag);
      if (mode == "auto")
        head_mode_ = PackedKV::HeadMode::adaptive;
      else if (mode == "2")
        head_mode_ = PackedKV::HeadMode::pair;
      else if (!mode.empty() && mode != "1")
        throw std::invalid_argument("XEN_NEMO_ATTN_HEADS expects 1, 2 or auto");
    }
  } else {
    half_.keys = l.alloc<sycl::half>(l.ctx * kDim);
    half_.values = l.alloc<sycl::half>(l.ctx * kDim);
  }
  index_keys_ = l.alloc<sycl::half>(l.ctx * kIndexDim);
  query_ = l.work<float>(Slot::att_query, l.capacity * kHeads * kDim);
  key_ = l.work<float>(Slot::att_key, l.capacity * kDim);
  value_ = l.work<float>(Slot::att_value, l.capacity * kDim);
  result_ = l.work<float>(Slot::att_result, l.capacity * kHeads * kDim);
  // Only ranks, segmented reductions and selected indices are reused
  // within the layer. Project and append the entire physical batch once.
  const int tile = std::min(l.capacity, kSegment);
  partials_ = l.work<float>(Slot::partials, tile * kHeads * (kTop / kSegment) * kPartial);
  index_key_ = l.work<float>(Slot::att_index_key, l.capacity * kIndexDim);
  normal_ = l.work<float>(Slot::att_normal, l.capacity * kChannels);
  index_query_ = l.work<float>(Slot::att_index_query, l.capacity * kIndexHeads * kIndexDim);
  head_weights_ = l.work<float>(Slot::att_head_weights, l.capacity * kIndexHeads);
  ranks_ = l.work<uint32_t>(Slot::ranks, size_t(tile) * l.ctx);
  selected_ = l.work<int32_t>(Slot::att_selected, tile * (kTop + 1));
}

void Attention::reset(Layer &l) {
  if (&l != owner_)
    throw std::invalid_argument("attention layer mismatch");
  // Only the contiguous prefix [0, next_) is readable. Each row is overwritten
  // on the in-order queue before it joins that prefix, including after reset.
  next_ = 0;
}

void Attention::report() {
  if (!stream_.reads)
    return;
  constexpr uint64_t bytes = kDim + kDim / 2 + sizeof(float) + kDim / 32 * sizeof(PackedKV::bf16);
  StreamKV::Reads stats[2];
  stream_.drain(*owner_, stats);
  for (int i = 0; i < 2; ++i) {
    const auto &s = stats[i];
    if (s.references)
      std::fprintf(stderr, "NemoChonk kv %s layer=%d refs=%llu hits=%llu merged=%llu fetches=%llu fetch_bytes=%llu\n",
                   owner_->id == 41 ? "draft" : (i ? "decode" : "prefill"), owner_->id,
                   (unsigned long long)s.references, (unsigned long long)(s.references - s.misses - s.merged),
                   (unsigned long long)s.merged, (unsigned long long)s.misses, (unsigned long long)(s.misses * bytes));
  }
  if (written_ || restored_)
    std::fprintf(stderr, "NemoChonk kv transfers layer=%d write_bytes=%llu restore_bytes=%llu\n", owner_->id,
                 (unsigned long long)(written_ * bytes), (unsigned long long)(restored_ * bytes));
  written_ = restored_ = 0;
}

void Attention::append(Layer &l, const float *x, int pos, int rows) {
  if (&l != owner_ || pos != next_ || rows < 1 || rows > l.capacity || pos > l.ctx - rows)
    throw std::out_of_range("attention position");
  l.mv("attn_k.weight", x, key_, rows);
  l.mv("attn_v.weight", x, value_, rows);
  if (packed_.keys) {
    const bool spill = stream_.slots && pos + rows > stream_.slots;
    if (spill && pos <= stream_.slots)
      stream_.spill(l, packed_, pos);
    if (spill && stream_.reads)
      written_ += rows + (pos <= stream_.slots ? pos : 0);
    const auto &kv = spill ? stream_.host : packed_;
    l.record(kv.append(l.q, key_, value_, pos, rows), "kv_store");
  } else {
    auto *keys = half_.keys + pos * kDim;
    auto *values = half_.values + pos * kDim;
    const auto *key = key_;
    const auto *value = value_;
    auto store = l.q.parallel_for(sycl::range<1>(rows * kDim), [=](sycl::id<1> i) {
      keys[i] = sycl::half(key[i]);
      values[i] = sycl::half(value[i]);
    });
    l.record(store, "kv_store");
  }
  l.mv("indexer.attn_k.weight", x, index_key_, rows);
  layer_norm<kIndexDim>(l.q, index_key_, l.param("indexer.k_norm.weight"), l.param("indexer.k_norm.bias"),
                        index_keys_ + pos * kIndexDim, rows);
  next_ += rows;
}
void Attention::step(Layer &l, const float *x, float *out, int pos, int rows) {
  append(l, x, pos, rows);
  l.mv("attn_q.weight", x, query_, rows);
  if (pos + rows > kTop) {
    layer_norm<kChannels>(l.q, x, l.param("indexer.q_norm.weight"), l.param("indexer.q_norm.bias"), normal_, rows);
    l.mv("indexer.attn_q_b.weight", normal_, index_query_, rows);
    l.mv("indexer.proj.weight", x, head_weights_, rows);
  }
  // Batch queries with the same number of causal reduction segments.
  // Bound temporary selection storage even at the context ceiling.
  for (int r = 0; r < rows;) {
    const int start = pos + r;
    const bool sparse = start >= kTop;
    const int n = sparse ? std::min(kSegment, rows - r) : std::min(rows - r, kSegment - start % kSegment);
    if (sparse) {
      auto scores = index_scores(l.q, index_query_ + r * kIndexHeads * kIndexDim, index_keys_,
                                 head_weights_ + r * kIndexHeads, ranks_, start, n, l.ctx);
      l.record(scores, "index_scores");
      select_sparse(l, ranks_, selected_, start, n, tiled_);
    }
    auto *queries = query_ + r * kHeads * kDim;
    auto *result = result_ + r * kHeads * kDim;
    auto *selection = sparse ? selected_ : nullptr;
    if (stream_.slots && next_ > stream_.slots) {
      // A physical batch can select many more unique positions than fit.
      // Split only the gather and attention, keeping the index scan batched.
      const int tile = stream_.slots / kTop;
      for (int j = 0; j < n; j += tile) {
        const int count = std::min(tile, n - j);
        auto *ids = selection + j * (kTop + 1);
        stream_.resolve(l, packed_, ids, count);
        packed_.attend(l.q, queries + j * kHeads * kDim, ids, start + j, count, partials_,
                       result + j * kHeads * kDim, l.events, head_mode_);
      }
    } else if (packed_.keys)
      packed_.attend(l.q, queries, selection, start, n, partials_, result, l.events, head_mode_);
    else
      attend_heads<1>(l.q, queries, half_, selection, start, n, partials_, result, l.events);
    r += n;
  }
  l.mv("attn_output.weight", result_, out, rows);
}

} // namespace xenithium::nemochonk
