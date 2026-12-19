// Optional two-device test. Load one real INT4 stack pair rather than the
// entire trunk. Force repeated routes across both halves of the ID space.
#include "../src/arch/nemochonk/experts.hpp"
#include "../src/arch/nemochonk/layer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>

using namespace xenithium::nemochonk;

static void check_router(sycl::queue &q) {
  constexpr int k = 3072, n = 512, rows = 513;
  Layer layer(q, 4, kMaxRows);
  layer.router_min_rows = 5;
  layer.prefill = true;
  std::vector<float> w(n * k), x(rows * k), a(rows * n), b(rows * n);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = (int((i * 1009 + i / 17) % 199) - 98) / 193.f;
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = (int((i * 31 + i / 7) % 149) - 73) / 137.f;
  auto weight = layer.alloc<float>(w.size());
  auto input = layer.alloc<float>(x.size());
  auto out = layer.alloc<float>(a.size());
  q.memcpy(weight, w.data(), w.size() * sizeof(float));
  q.memcpy(input, x.data(), x.size() * sizeof(float)).wait_and_throw();
  const std::string key = "ffn_gate_inp.weight";
  layer.tensors[key] = Tensor{weight, w.size() * sizeof(float), k, n, 1, false};
  for (int count : {4, 5, 8, 37, 512, 513}) {
    for (bool tiled : {false, true}) {
      layer.router_tile = tiled;
      q.memset(out, 0xff, a.size() * sizeof(float));
      layer.mv(key, input, out, count);
      q.memcpy(tiled ? b.data() : a.data(), out, a.size() * sizeof(float)).wait_and_throw();
    }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
      throw std::runtime_error("FP32 router tile mismatch at " + std::to_string(count));
  }
}

int main() try {
  const char *dir = std::getenv("XEN_NEMO_TEST_MODEL");
  if (!dir || !*dir)
    return 77;
  std::ifstream index(std::string(dir) + "/tensors.tsv");
  std::string prefix, up, down;
  for (std::string line; std::getline(index, line);) {
    std::istringstream row(line);
    std::string key, sha;
    row >> key;
    for (int i = 0; i < 7; ++i)
      row >> sha;
    if (sha.size() != 64)
      continue;
    if (prefix.empty() && key.ends_with("ffn_up_exps.weight")) {
      prefix = key.substr(0, key.find("ffn_up_exps.weight"));
      up = sha;
    } else if (!prefix.empty() && key == prefix + "ffn_down_exps.weight") {
      down = sha;
      break;
    }
  }
  if (up.empty() || down.empty())
    throw std::runtime_error("missing INT4 expert pair");
  const std::string path = std::string(dir) + "/int4/" + prefix + "ffn_";
  auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (devices.size() != 2)
    throw std::runtime_error("select two GPUs via ONEAPI_DEVICE_SELECTOR");
  sycl::context context(devices);
  sycl::queue q(context, devices[0], sycl::property::queue::in_order{});
  sycl::queue peer(context, devices[1], sycl::property::queue::in_order{});
  check_router(q);
  Layer storage(q, 0, kMaxRows);
  constexpr int routes = 10, latent = 768;
  std::vector<float> input(kMaxRows * latent), mass(kMaxRows * routes);
  std::vector<int> ids(mass.size());
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = (int(i * 43 % 193) - 96) / 128.f;
  // Exercise signed low-byte carries, the 32640 endpoint, all zeros,
  // an unrepresentable small lane and the worst-case dot bound. Place
  // them on adjacent rows to vary the guard decision on partial tiles.
  for (int row = 0; row < kMaxRows; ++row) {
    float *v = input.data() + row * latent;
    std::fill_n(v, 128, 0.f);
    v[128] = 1.9921875f;
    v[129] = -1.9921875f;
    v[256] = 1.f;
    v[257] = -0.0078125f;
    if (row % 3)
      v[258] = 0x1p-25f;
    std::fill_n(v + 384, 128, 1.75f);
  }
  for (int r = 0; r < kMaxRows; ++r) {
    for (int j = 0; j < routes; ++j) {
      // Runs of 1, 3, 5, ..., 19 exercise every tier and partial bins.
      ids[r * routes + j] = (j % 2) * 256 + j + 10 * ((r / (2 * j + 1)) % 24);
      mass[r * routes + j] = (j + 1) / 64.f;
    }
  }
  auto *x = storage.alloc<float>(input.size());
  auto *weights = storage.alloc<float>(mass.size());
  auto *indices = storage.alloc<int>(ids.size());
  auto *y = storage.alloc<float>(input.size());
  q.memcpy(x, input.data(), input.size() * sizeof(float));
  q.memcpy(weights, mass.data(), mass.size() * sizeof(float));
  q.memcpy(indices, ids.data(), ids.size() * sizeof(int)).wait_and_throw();

  std::vector<float> ref(input.size()), out(input.size());
  if (setenv("XEN_NEMO_EXPERT_A8", "1", 1))
    throw std::runtime_error("cannot configure expert A8");
  // Requesting histograms would force binned execution on both paths.
  if (unsetenv("XEN_NEMO_BIN_STATS"))
    throw std::runtime_error("cannot disable bin diagnostics");
  const char *bench = std::getenv("XEN_NEMO_EXPERT_BENCH");
  const bool measure = bench && std::string_view(bench) == "1";
  for (auto width : {"4", "8", "16", "32"}) {
    if (setenv("XEN_NEMO_BIN_ROWS", width, 1))
      throw std::runtime_error("cannot configure bin rows");
    for (int mode = 0; mode < 3; ++mode) {
      // Compare direct EP at narrow widths to both the single-card reference
      // and the binned prompt path on the same queues and route IDs.
      if (setenv("XEN_NEMO_DIRECT_EP", mode == 2 ? "1" : "0", 1))
        throw std::runtime_error("cannot configure direct EP");
      StageScratch local(q, kMaxRows), remote(peer, kMaxRows);
      Experts experts(q, path + "up_exps.weight.i4", path + "down_exps.weight.i4", up, down,
                      mode ? &peer : nullptr, mode == 2, &local, mode ? &remote : nullptr);
      for (int n : {kMaxRows, kMaxRows - 1, 129, 128, 127, 37, 33, 32, 8, 5, 4, 3, 2, 1}) {
        q.memset(y, 0xff, out.size() * sizeof(float));
        experts.step(x, indices, weights, y, n);
        q.memcpy(out.data(), y, n * latent * sizeof(float)).wait_and_throw();
        if (*width == '4' && !mode && n == kMaxRows) {
          if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("non-finite reference output");
          ref = out;
        }
        if (!std::equal(out.begin(), out.begin() + n * latent, ref.begin()))
          throw std::runtime_error("expert result mismatch at width " + std::string(width) +
                                   ", layout " + std::to_string(mode) + ", rows " + std::to_string(n));
        // Repeat on the prompt-only path. Narrow draft/verification
        // tiles must keep the baseline and all layouts must agree exactly.
        experts.step(x, indices, weights, y, n, nullptr, nullptr, true);
        q.memcpy(out.data(), y, n * latent * sizeof(float)).wait_and_throw();
        // Rounding the inputs to one signed byte used to accumulate
        // enough error to change routing after only a few layers.
        const auto &expected = ref;
        for (int j = 0; j < n * latent; ++j)
          if (out[j] != expected[j])
            throw std::runtime_error("A8 mismatch at width " + std::string(width) + ", layout " +
                                     std::to_string(mode) + ", rows " + std::to_string(n) + ", index " +
                                     std::to_string(j) + ", got " + std::to_string(out[j]) +
                                     ", expected " + std::to_string(expected[j]));
      }
      if (mode == 2 && *width == '8') {
        // Stress full reuse, zero reuse, the 255/256 boundary and an idle
        // owner. Prompt tails always use grouped BF16 at these widths.
        std::vector<int> cases(4 * routes);
        std::vector<float> grouped(4 * latent);
        for (std::string_view pattern : {"shared", "distinct", "remote"}) {
          for (int i = 0; i < 4 * routes; ++i) {
            int j = pattern == "shared" ? i % routes : i;
            cases[i] = pattern == "remote" ? 511 - j : (j % 2 ? 256 + j / 2 : 255 - j / 2);
          }
          q.memcpy(indices, cases.data(), cases.size() * sizeof(int)).wait_and_throw();
          for (int n : {1, 2, 3, 4}) {
            auto run = [&](bool binned) {
              experts.step(x, indices, weights, y, n, nullptr, nullptr, binned);
            };
            run(true);
            q.memcpy(grouped.data(), y, n * latent * sizeof(float)).wait_and_throw();
            q.memset(y, 0xff, n * latent * sizeof(float));
            run(false);
            q.memcpy(out.data(), y, n * latent * sizeof(float)).wait_and_throw();
            if (!std::equal(out.begin(), out.begin() + n * latent, grouped.begin()))
              throw std::runtime_error("direct EP mismatch for " + std::string(pattern));
            if (!measure)
              continue;
            // Alternate order to reduce clock drift. Each owner reduction
            // depends on the peer copy, so draining the owner fences both.
            using Clock = std::chrono::steady_clock;
            for (int t = 0; t < 14; ++t) {
              bool binned = ((t + t / 2) % 2) == 0;
              auto start = Clock::now();
              constexpr int reps = 32;
              for (int r = 0; r < reps; ++r)
                run(binned);
              q.wait_and_throw();
              double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / reps;
              std::cout << "expert_us " << pattern << ' ' << n << (binned ? " grouped " : " direct ") << us << '\n';
            }
          }
        }
        q.memcpy(indices, ids.data(), ids.size() * sizeof(int)).wait_and_throw();
      }
    }
    if (*width == '8') {
      const auto original = input;
      if (setenv("XEN_NEMO_EXPERT_REG", "1", 1) || unsetenv("XEN_NEMO_EXPERT_A8"))
        throw std::runtime_error("cannot configure register expert prefill");
      StageScratch storage(q, kMaxRows);
      Experts candidate(q, path + "up_exps.weight.i4", path + "down_exps.weight.i4", up, down, nullptr, false, &storage);
      // Include non-BF16 inputs near rounding boundaries. Compare to
      // the same weights, input and route IDs through the ordinary kernel.
      for (size_t j = 0; j < input.size(); j += 13)
        input[j] = (int(j % 173) - 86) / 113.f;
      q.memcpy(x, input.data(), input.size() * sizeof(float)).wait_and_throw();
      std::vector<float> baseline(input.size());
      for (int n : {1, 4, 5, 8, 37, 127, 128, 129, 511, 512, kMaxRows}) {
        const size_t bytes = n * latent * sizeof(float);
        candidate.step(x, indices, weights, y, n);
        q.memcpy(baseline.data(), y, bytes).wait_and_throw();
        q.memset(y, 0xff, bytes);
        candidate.step(x, indices, weights, y, n, nullptr, nullptr, true);
        q.memcpy(out.data(), y, bytes).wait_and_throw();
        if (std::memcmp(out.data(), baseline.data(), bytes))
          throw std::runtime_error("register expert mismatch at rows " + std::to_string(n));
      }
      input = original;
      q.memcpy(x, input.data(), input.size() * sizeof(float)).wait_and_throw();
      if (setenv("XEN_NEMO_EXPERT_A8", "1", 1) || unsetenv("XEN_NEMO_EXPERT_REG"))
        throw std::runtime_error("cannot reset register expert prefill");
    }
    std::cout << "expert bin width " << width << " OK" << std::endl;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
