#pragma once
#include <cstdint>
namespace xenithium::nemochonk {
void host_activate(float *mid, const int *ids, const int *resident, int rows);
void host_merge(float *out, const float *hot, const float *cold, const float *weights,
                const int *ids, const int *resident, int rows);
// Only populated for wide prompt batches. Verification and draft code use
// the original grouping, independent of the prompt policy.
struct HostPrefill {
  bool eight = false, counting = false, fused = false, split_team = false, panel = false;
};
// With resident != nullptr, emit one unweighted 768-vector per cold route
// into out[rows][10][768]. The GPU owns the other slots and the reduction.
void host_moe(const uint8_t *up, const uint8_t *down, const float *latent, const int *ids, const float *weights,
              float *out, int rows = 1, const int *resident = nullptr, HostPrefill options = {});
}
