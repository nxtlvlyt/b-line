#pragma once
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <map>
#include <string>
#include <vector>

namespace xenithium::nemochonk {

// On dual B60s we observed Xe copy-engine faults with cross-device event
// dependencies between profiling queues. Keep event collection diagnostic:
// stage through the host on the two in-order queues and wait before reusing
// storage. Normal execution retains asynchronous device-to-device copies.
inline void profile_transfer(sycl::queue &src_q, const void *src, sycl::queue &dst_q, void *dst, size_t bytes) {
  thread_local std::vector<uint8_t> staging;
  if (staging.size() < bytes)
    staging.resize(bytes);
  src_q.memcpy(staging.data(), src, bytes).wait_and_throw();
  dst_q.memcpy(dst, staging.data(), bytes).wait_and_throw();
}

// One collector per queue and phase. Only the thread submitting to that queue
// may record events. Bound the number of retained Level Zero event handles.
class KernelTimes {
  struct Total {
    size_t calls = 0;
    uint64_t ns = 0;
  };
  std::map<std::string, Total> totals;
  struct Pending {
    Total *total;
    sycl::event event;
  };
  std::vector<Pending> pending;

  void drain() {
    using namespace sycl::info::event_profiling;
    for (auto &p : pending) {
      const auto begin = p.event.get_profiling_info<command_start>();
      const auto end = p.event.get_profiling_info<command_end>();
      if (end < begin)
        throw std::runtime_error("invalid NemoChonk kernel timestamps");
      p.total->ns += end - begin;
      ++p.total->calls;
    }
    pending.clear();
  }

public:
  // Retain the event returned by the kernel. Asking for a queue's last
  // event may time a lightweight marker instead of the submitted work.
  void add(const sycl::event &ev, const std::string &name) {
    pending.push_back({&totals[name], ev});
    if (pending.size() >= 2048)
      drain();
  }
  void report(int card, const char *phase) noexcept {
    try {
      drain();
      for (const auto &[name, t] : totals)
        std::fprintf(stderr, "NemoChonk kernel %s card=%d op=%s calls=%zu ms=%.6f\n", phase, card, name.c_str(),
                     t.calls, t.ns / 1e6);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "NemoChonk incomplete kernel profile card=%d phase=%s: %s\n", card, phase, e.what());
    }
    pending.clear();
    totals.clear();
  }
};
} // namespace xenithium::nemochonk
