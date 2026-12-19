#pragma once
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace xenithium::nemochonk {
// Offline diagnostic only. Each instance belongs to one block of one loaded
// model, so neither weights nor expert placement can change between jobs.
class HostReplay {
  struct Frame {
    int pos;
    std::vector<float> inputs, weights, outputs;
    std::vector<int> ids;
  };
  std::vector<Frame> frames;
  size_t cursor = 0;
  bool capturing = false;

  template <class T>
  static bool same(const std::vector<T> &a, const T *b, size_t n) {
    return a.size() == n && !std::memcmp(a.data(), b, n * sizeof(T));
  }

public:
  void begin(bool capture) {
    if (capture)
      frames.clear();
    else if (frames.empty())
      throw std::logic_error("missing CPU expert capture");
    cursor = 0;
    capturing = capture;
  }
  void finish() const {
    if (frames.empty() || cursor != frames.size())
      throw std::runtime_error("incomplete CPU expert replay");
  }
  template <class Compute>
  void run(int pos, int rows, const float *input, const int *ids, const float *weights, float *out, Compute compute) {
    if (pos < 0 || rows <= 0 || pos >= 4096 || rows > 4096 - pos)
      throw std::invalid_argument("CPU replay requires a fresh prompt of at most 4096 rows");
    const size_t n = rows * 768, routes = rows * 10;
    if (capturing) {
      compute();
      frames.push_back({pos, {input, input + n}, {weights, weights + routes}, {out, out + n}, {ids, ids + routes}});
    } else {
      if (cursor >= frames.size())
        throw std::runtime_error("unexpected CPU expert batch");
      const auto &f = frames[cursor];
      if (pos != f.pos || !same(f.ids, ids, routes) || !same(f.weights, weights, routes) || !same(f.inputs, input, n))
        throw std::runtime_error("CPU expert replay input mismatch");
      std::copy(f.outputs.begin(), f.outputs.end(), out);
    }
    ++cursor;
  }
};
} // namespace xenithium::nemochonk
