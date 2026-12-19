#pragma once

#include "layer.hpp"
#include <cstdint>

namespace xenithium::nemochonk {

// One ascending list of 2048 positions and a count per sparse query. A
// second pass may use the unused rows of the layer's selection buffer.
void select_sparse(Layer &l, const uint32_t *ranks, int32_t *selected, int pos, int rows, bool tiled);

// Device views owned by Layer. Exactly one representation is allocated.
struct HalfKV {
  sycl::half *keys{}, *values{};
  float key(int p, int i) const { return float(keys[p * 256 + i]); }
  float value(int p, int i) const { return float(values[p * 256 + i]); }
};

struct PackedKV {
  enum class HeadMode { single, pair, adaptive };
  using bf16 = sycl::ext::oneapi::bfloat16;
  int8_t *keys{};
  uint8_t *values{};
  float *ks{};
  bf16 *vs{};
  void allocate(Layer &l, int rows = 0, bool host = false);
  sycl::event append(sycl::queue &q, const float *key, const float *value, int pos, int rows) const;
  // One causal segment batch, or a separate ordered sparse selection per query.
  void attend(sycl::queue &q, const float *query, const int32_t *selected, int pos, int rows,
              float *partials, float *result, KernelTimes *events, HeadMode mode) const;
  float key(int p, int i) const { return float(keys[p * 256 + i]) * ks[p]; }
  float value(int p, int i) const {
    const int code = (values[p * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return float((code ^ 8) - 8) * float(vs[p * 8 + i / 32]);
  }
};

// Above the working set the host copy is authoritative. Each in-order queue
// resolves one bounded selection at a time, without a CPU readback.
struct StreamKV {
  struct Reads {
    uint64_t references, misses, merged;
  };
  int slots{};
  PackedKV host;
  int *location{}, *owner{}, *busy{}, *misses{};
  unsigned *cursor{};
  Reads *reads{};
  void allocate(Layer &l, int capacity, bool stats = false);
  // Drain the two phase counters on the owning queue, outside the hot path.
  void drain(Layer &l, Reads (&result)[2]) const;
  void spill(Layer &l, const PackedKV &gpu, int pos) const;
  void rewind(Layer &l, const PackedKV &gpu, int pos, int end) const;
  void resolve(Layer &l, const PackedKV &gpu, int32_t *selected, int rows) const;
};

// NemoChonk Nano Preview, one causal sequence. The owning Layer supplies the
// in-order queue and owns all allocations. No KV is shared between layers.
struct Attention {
  explicit Attention(Layer &l, bool v4 = false);
  void report();
  void reset(Layer &l);
  // The engine invalidates snapshots on writes below their prefix.
  void rewind(int pos) {
    if (pos < 0 || pos > next_)
      throw std::logic_error("attention rewind outside live prefix");
    if (stream_.slots && next_ > stream_.slots && pos != next_) {
      stream_.rewind(*owner_, packed_, pos, next_);
      if (stream_.reads && pos <= stream_.slots)
        restored_ += pos;
    }
    next_ = pos;
  }
  // Prime the draft cache from known target pairs without computing queries.
  void append(Layer &l, const float *x, int pos, int rows);
  void step(Layer &l, const float *x, float *out, int pos, int rows = 1);

private:
  Layer *owner_;
  int next_ = 0;
  HalfKV half_;
  PackedKV packed_;
  StreamKV stream_;
  bool tiled_ = prefill_option("XEN_NEMO_INDEX_TILES");
  uint64_t written_ = 0, restored_ = 0;
  PackedKV::HeadMode head_mode_ = PackedKV::HeadMode::single;
  sycl::half *index_keys_;
  float *query_, *key_, *value_, *result_, *partials_;
  float *index_key_, *normal_, *index_query_, *head_weights_;
  uint32_t *ranks_;
  int32_t *selected_;
};

} // namespace xenithium::nemochonk
