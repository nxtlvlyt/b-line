// MXFP4 values in the GGUF base. Each exponent precedes two 16-value planes.
#include "host.hpp"
#include "prefill.hpp"
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <cstddef>
#include <stdexcept>
#if defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace xenithium::nemochonk {
namespace {
alignas(64) constexpr float lut[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0.f, -.5, -1, -1.5, -2, -3, -4, -6};
template <int N> inline float dot(const uint8_t *p, const float *x) {
#if defined(__AVX512BW__)
  const auto table = _mm512_load_ps(lut);
  auto acc = _mm512_setzero_ps();
  for (int j = 0; j < N; j += 32, p += 17) {
    auto z = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 1)));
    auto lo = _mm512_permutexvar_ps(z, table);
    auto hi = _mm512_permutexvar_ps(_mm512_srli_epi32(z, 4), table);
    auto scale = _mm512_castsi512_ps(_mm512_set1_epi32(int(p[0]) << 23));
    auto pair = _mm512_fmadd_ps(lo, _mm512_loadu_ps(x + j), _mm512_mul_ps(hi, _mm512_loadu_ps(x + j + 16)));
    acc = _mm512_fmadd_ps(pair, scale, acc);
  }
  return _mm512_reduce_add_ps(acc);
#else
  float sum = 0;
  for (int j = 0; j < N; j += 32, p += 17) {
    float v = 0;
    for (int b = 0; b < 16; b++)
      v += lut[p[1 + b] & 15] * x[j + b] + lut[p[1 + b] >> 4] * x[j + b + 16];
    sum += std::ldexp(v, int(p[0]) - 127);
  }
  return sum;
#endif
}
// One packed matrix row shared by up to eight routes. Retain the original
// pairwise FMA and reduction order for each input independently.
template <bool Up, int R, bool Local = false>
void tile(const uint8_t *matrix, const float *input, float *output, const int *slots, int start) {
  constexpr int k = Up ? 768 : 4096;
  constexpr int n = Up ? 4096 : 768;
  const float *x[R];
  float *y[R];
  for (int i = 0; i < R; ++i) {
    x[i] = input + (Up ? slots[i] / 10 : Local ? i : slots[i]) * k;
    y[i] = output + (Up && Local ? i : slots[i]) * n;
  }
  for (int j = start; j < start + (Local ? n : n / 4); ++j) {
    auto *p = matrix + j * (k / 32 * 17);
    float sum[R];
#if defined(__AVX512BW__)
    if constexpr (R > 1) {
      const auto table = _mm512_load_ps(lut);
      __m512 acc[R];
      for (int i = 0; i < R; ++i)
        acc[i] = _mm512_setzero_ps();
      for (int col = 0; col < k; col += 32, p += 17) {
        auto z = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 1)));
        auto lo = _mm512_permutexvar_ps(z, table);
        auto hi = _mm512_permutexvar_ps(_mm512_srli_epi32(z, 4), table);
        auto scale = _mm512_castsi512_ps(_mm512_set1_epi32(int(p[0]) << 23));
        for (int i = 0; i < R; ++i) {
          auto pair =
              _mm512_fmadd_ps(lo, _mm512_loadu_ps(x[i] + col), _mm512_mul_ps(hi, _mm512_loadu_ps(x[i] + col + 16)));
          acc[i] = _mm512_fmadd_ps(pair, scale, acc[i]);
        }
      }
      for (int i = 0; i < R; ++i)
        sum[i] = _mm512_reduce_add_ps(acc[i]);
    } else
#endif
      for (int i = 0; i < R; ++i)
        sum[i] = dot<k>(p, x[i]);
    for (int i = 0; i < R; ++i) {
      float v = sum[i];
      if constexpr (Up) {
        v = v <= 0.f ? 0.f : 16.f * std::tanh(v / 16.f);
        v *= v;
      }
      y[i][j] = v;
    }
  }
}
struct Bin {
  int start, count;
};
template <class Work>
void by_size(int count, Work work) {
  switch (count) {
  case 1: return work.template operator()<1>();
  case 2: return work.template operator()<2>();
  case 3: return work.template operator()<3>();
  case 4: return work.template operator()<4>();
  case 5: return work.template operator()<5>();
  case 6: return work.template operator()<6>();
  case 7: return work.template operator()<7>();
  case 8: return work.template operator()<8>();
  }
}
template <bool Up>
void project(const uint8_t *stack, const float *input, float *output, const int *ids, const int *order, const Bin *bins,
             int size) {
  constexpr int n = Up ? 4096 : 768;
// Split an expert over four output slices for balance on short tails.
#pragma omp for schedule(dynamic, 1)
  for (int i = 0; i < size * 4; ++i) {
    auto b = bins[i / 4];
    auto slots = order + b.start;
    auto w = stack + size_t(ids[slots[0]]) * 4096 * 408;
    const int j = (i % 4) * (n / 4);
    by_size(b.count, [&]<int R>() { tile<Up, R>(w, input, output, slots, j); });
  }
}

#if defined(__AVX512BW__)
// A full eight-route down tile has 128 KiB of input. Load each input pair
// once for two adjacent output channels (four on narrower bins), retaining
// 16 or fewer accumulators and each original dot product's dependency chain.
template <bool Up, int R>
void panel(const uint8_t *matrix, const float *input, float *output, const int *slots) {
  constexpr int k = Up ? 768 : 4096, n = Up ? 4096 : 768;
  constexpr int cols = R > 4 ? 2 : 4, stride = k / 32 * 17;
  const auto table = _mm512_load_ps(lut);
  for (int j = 0; j < n; j += cols) {
    __m512 acc[cols][R]{};
    for (int col = 0; col < k; col += 32) {
      __m512 lo[cols], hi[cols], scale[cols];
#pragma unroll
      for (int t = 0; t < cols; ++t) {
        const auto *p = matrix + (j + t) * stride + col / 32 * 17;
        auto z = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 1)));
        lo[t] = _mm512_permutexvar_ps(z, table);
        hi[t] = _mm512_permutexvar_ps(_mm512_srli_epi32(z, 4), table);
        scale[t] = _mm512_castsi512_ps(_mm512_set1_epi32(int(p[0]) << 23));
      }
#pragma unroll
      for (int i = 0; i < R; ++i) {
        const float *x = input + (Up ? slots[i] / 10 : i) * k + col;
        const auto a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
#pragma unroll
        for (int t = 0; t < cols; ++t) {
          auto pair = _mm512_fmadd_ps(lo[t], a, _mm512_mul_ps(hi[t], b));
          acc[t][i] = _mm512_fmadd_ps(pair, scale[t], acc[t][i]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < cols; ++t)
      for (int i = 0; i < R; ++i) {
        float v = _mm512_reduce_add_ps(acc[t][i]);
        if constexpr (Up) {
          v = v <= 0.f ? 0.f : 16.f * std::tanh(v / 16.f);
          v *= v;
        }
        output[(Up ? i : slots[i]) * n + j + t] = v;
      }
  }
}
#endif

// Give the whole bin to one worker. Only the projected 768-vectors
// survive until the ordered reduction, even with 1,024 prompt rows.
void fused_bins(const uint8_t *up, const uint8_t *down, const float *input, float *output,
                const int *ids, const int *order, const Bin *bins, int size, bool paired) {
  alignas(64) thread_local float mid[8 * 4096];
#pragma omp for schedule(dynamic, 1)
  for (int i = 0; i < size; ++i) {
    const auto b = bins[i];
    const int *slots = order + b.start;
    const size_t offset = size_t(ids[slots[0]]) * 4096 * 408;
    by_size(b.count, [&]<int R>() {
#if defined(__AVX512BW__)
      if (paired) {
        panel<true, R>(up + offset, input, mid, slots);
        panel<false, R>(down + offset, mid, output, slots);
        return;
      }
#endif
      tile<true, R, true>(up + offset, input, mid, slots, 0);
      tile<false, R, true>(down + offset, mid, output, slots, 0);
    });
  }
}

} // namespace
// Use the same compiler flags, tanh and route multiply-add order as the
// host-only reference. Host IDs have been checked before indexing resident.
void host_activate(float *mid, const int *ids, const int *resident, int rows) {
#pragma omp parallel for num_threads(8) schedule(static)
  for (int i = 0; i < rows * 10 * 4096; ++i) {
    if (resident[ids[i / 4096]] >= 0) {
      float v = mid[i];
      v = v <= 0.f ? 0.f : 16.f * std::tanh(v / 16.f);
      mid[i] = v * v;
    }
  }
}
void host_merge(float *out, const float *hot, const float *cold, const float *weights,
                const int *ids, const int *resident, int rows) {
#pragma omp parallel for num_threads(8) schedule(static)
  for (int j = 0; j < rows * 768; ++j) {
    float v = 0;
    for (int r = 0; r < 10; ++r) {
      const int i = (j / 768) * 10 + r;
      const float *src = resident[ids[i]] >= 0 ? hot : cold;
      v += weights[i] * src[i * 768 + j % 768];
    }
    out[j] = v;
  }
}
void host_moe(const uint8_t *up, const uint8_t *down, const float *latent, const int *ids, const float *weights,
              float *out, int rows, const int *resident, HostPrefill options) {
  if (rows < 1 || rows > kMaxRows)
    throw std::invalid_argument("invalid CPU row count");
  if (rows > 1 || resident) {
    // Sort the task list only. Each projection writes to the original
    // (token,route) slot, so the final ten-term reduction keeps its order.
    const int count = rows * 10;
    for (int i = 0; i < count; ++i)
      if (unsigned(ids[i]) >= 512)
        throw std::runtime_error("invalid CPU expert");
    thread_local std::vector<float> scratch;
    const bool fused = options.fused || options.panel;
    const int mid_size = fused ? 0 : count * 4096;
    scratch.resize(mid_size + (resident ? 0 : count * 768));
    auto *mid = scratch.data();
    auto *result = resident ? out : mid + mid_size;
    int order[kMaxRows * 10];
    int cold = 0;
    if (options.counting) {
      // Expert ids have already been range checked. Exclusive offsets
      // preserve token order within each expert without moving activations.
      std::array<int, 512> next{};
      for (int i = 0; i < count; ++i)
        if (!resident || resident[ids[i]] < 0)
          ++next[ids[i]];
      for (int &n : next) {
        int start = cold;
        cold += n;
        n = start;
      }
      for (int i = 0; i < count; ++i)
        if (!resident || resident[ids[i]] < 0)
          order[next[ids[i]]++] = i;
    } else {
      for (int i = 0; i < count; ++i)
        if (!resident || resident[ids[i]] < 0)
          order[cold++] = i;
      std::sort(order, order + cold, [&](int a, int b) { return ids[a] < ids[b]; });
    }
    if (!cold)
      return;
    const int width = options.eight ? 8 : 4;
    Bin bins[kMaxRows * 10];
    int nb = 0;
    for (int i = 0; i < cold;) {
      int j = i + 1;
      while (j < cold && j - i < width && ids[order[j]] == ids[order[i]])
        ++j;
      bins[nb++] = {i, j - i};
      i = j;
    }
    // Static partition for a two-stage prompt pipeline on eight cores.
    // Each team still uses dynamic scheduling within its own queue.
    const int threads = options.split_team ? 4 : 8;
#pragma omp parallel num_threads(threads)
    {
      if (fused) {
        fused_bins(up, down, latent, result, ids, order, bins, nb, options.panel);
      } else {
        project<true>(up, latent, mid, ids, order, bins, nb);
        project<false>(down, mid, result, ids, order, bins, nb);
      }
#pragma omp for schedule(static)
      for (int j = 0; j < (resident ? 0 : rows * 768); ++j) {
        float v = 0;
        for (int r = 0; r < 10; ++r) {
          int i = (j / 768) * 10 + r;
          v += weights[i] * result[i * 768 + j % 768];
        }
        out[j] = v;
      }
    }
    return;
  }
  for (int r = 0; r < 10; ++r)
    if (unsigned(ids[r]) >= 512)
      throw std::runtime_error("invalid CPU expert");
  alignas(64) float mid[10][4096], z[10][768];
#pragma omp parallel num_threads(8)
  {
#pragma omp for schedule(static)
    for (int i = 0; i < 10 * 4096; i++) {
      int r = i / 4096, j = i % 4096;
      float value = dot<768>(up + (size_t(ids[r]) * 4096 + j) * 408, latent);
      value = value <= 0.f ? 0.f : 16.f * std::tanh(value / 16.f);
      mid[r][j] = value * value;
    }
#pragma omp for schedule(static)
    for (int i = 0; i < 10 * 768; i++) {
      int r = i / 768, j = i % 768;
      z[r][j] = dot<4096>(down + (size_t(ids[r]) * 768 + j) * 2176, mid[r]);
    }
#pragma omp for schedule(static)
    for (int j = 0; j < 768; j++) {
      float v = 0;
      for (int r = 0; r < 10; r++)
        v += weights[r] * z[r][j];
      out[j] = v;
    }
  }
}
} // namespace xenithium::nemochonk
