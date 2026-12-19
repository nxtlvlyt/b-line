// The server planner reads only host metadata. Keep it independent of SYCL.
#include "placement.hpp"
#include "prefill.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"

#include <algorithm>
#include <stdexcept>

namespace xenithium::nemochonk {
constexpr size_t hot_per_row = kMtpScratchBytes + 10 * 768 * sizeof(float);

OverlapPlan plan_overlap(const Index &index, const HotMap &hot, int batch, int window, bool graphs) {
  if (batch >= window || window < 1024 || graphs || prefill_option("XEN_NEMO_SERIAL") ||
      prefill_option("XEN_NEMO_EVENTS") || !prefill_option("XEN_NEMO_SPLIT_PREFILL") ||
      !prefill_option("XEN_NEMO_HOST_WORKER") || prefill_option("XEN_NEMO_TP_EXPERTS") ||
      prefill_option("XEN_NEMO_STAGE"))
    throw std::invalid_argument("XEN_NEMO_OVERLAP_BATCHES requires pipelined split prefill with layer-owned experts, "
                                "host workers and no staging, graphs or event profiling");

  OverlapPlan plans{};
  for (int card = 0; card < 2; ++card) {
    const int start = card * 20;
    std::vector<int> host;
    for (int j = start; j < start + 20; ++j) {
      if (!hot[j].empty())
        throw std::invalid_argument("XEN_NEMO_OVERLAP_BATCHES cannot share hot expert scratch");
      for (const auto &s : index[j])
        if (s.key == "ffn_up_exps.weight" && s.sha == "-")
          host.push_back(j);
    }
    if (host.size() != 2 || host[1] + 2 >= start + 20)
      throw std::invalid_argument("XEN_NEMO_OVERLAP_BATCHES requires two host expert layers followed by "
                                  "a GPU suffix on each card");
    plans[card] = {start, host[0], host[1], start + 20};
  }
  return plans;
}

Placement plan_placement(const std::string &dir, const std::string &mtp, int window, bool graphs) {
  Placement plan;
  plan.tp = prefill_option("XEN_NEMO_TP_BACKBONE");
  plan.split_prefill = prefill_option("XEN_NEMO_SPLIT_PREFILL");
  if (plan.split_prefill && !plan.tp)
    throw std::invalid_argument("XEN_NEMO_SPLIT_PREFILL requires XEN_NEMO_TP_BACKBONE=1");
  plan.tp_experts = prefill_option("XEN_NEMO_TP_EXPERTS");
  plan.whole_experts = plan.tp_experts && prefill_option("XEN_NEMO_EP");
  plan.tp_gdp = plan.tp && prefill_option("XEN_NEMO_INT8") && prefill_option("XEN_NEMO_TP_GDP");
  const auto index = read_index(dir, plan.gpu_blocks);
  const auto hot = hot_map(index);
  if (prefill_option("XEN_NEMO_OVERLAP_BATCHES"))
    plan_overlap(index, hot, configured_prefill_rows(), window, graphs);
  for (size_t i = 0; i < hot.size(); ++i)
    if (!hot[i].empty()) {
      plan.hot[i / 20] += hot[i].size();
      plan.hot_scratch[i / 20] += std::max(arch::nemochonk::kPrefillRows, configured_prefill_rows()) * hot_per_row + 512 * sizeof(int);
    }
  const bool int8 = prefill_option("XEN_NEMO_INT8");
  auto count = [&](int card, const std::vector<Spec> &tensors, bool trunk = false) {
    for (const auto &s : tensors) {
      const auto bytes = dense_bytes(s.key, s.type == "BF16", s.n, s.e, s.bytes, int8);
      if ((s.key == "output.weight" && prefill_option("XEN_NEMO_TP_HEAD")) ||
          trunk_plane(s.key, s.type == "BF16", s.n, s.k, s.e, trunk && plan.tp)) {
        plan.dense[0] += bytes / 2;
        plan.dense[1] += bytes / 2;
        if (trunk && plan.split_prefill)
          plan.dense[card] += bytes / 2;
      } else {
        plan.dense[card] += bytes;
      }
    }
  };
  for (size_t i = 0; i < index.size(); ++i)
    count(i < 20 ? 0 : 1, index[i], i < 40); // the shared output head is at index 40
  if (!mtp.empty()) {
    count(1, read_mtp_index(mtp));
    const int n = static_cast<int>(draft_ids().size());
    plan.dense[1] += dense_bytes("output.weight", true, n, 1, size_t(n) * kHiddenDim * 2, int8);
  }
  return plan;
}

} // namespace xenithium::nemochonk
