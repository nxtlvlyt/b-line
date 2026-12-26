// Xenithium · ds41 (c786): the XEN_DS41_GRAPH switch and its one hazard. Plain host code (no SYCL), header only, shared by rt/device.cpp, forward.cpp and the server.
// XEN_DS41_GRAPH parses like the DPAS switches: unset / "" / "0" / "false" / "no" / "off" (any case) = off; "2" = plain steps + verify windows; any other value = 1 (plain steps).
// The step graph is NOT supported with the nvfp4 / host KV rows (XEN_DS41_KV_FP4, XEN_DS41_KV_HOST): the graph's index-key write goes to a null pool and the compressor encode bakes
// record-time offsets. resolve() therefore turns the graph off when either KV switch is on (explicitly or through the server's AUTO KV policy) and says why.
#pragma once

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace xenithium::rt::graph_policy {

inline bool is_off_word(const char *e) {
  if (!e || !*e) return true;
  std::string v(e);
  for (char &ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return v == "0" || v == "false" || v == "no" || v == "off";
}
// 0 off, 1 plain steps, 2 plain steps + verify windows
inline int mode_from(const char *e) {
  if (is_off_word(e)) return 0;
  return std::atoi(e) >= 2 ? 2 : 1;
}
inline bool kv_fp4_from(const char *e) { return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0); }  // = kvfp4::enabled()
inline bool kv_host_from(const char *e) { return !is_off_word(e); }
// the graph mode after the KV rule; *why (when non-null) says what was switched off
inline int resolve(const char *graph_env, bool kv_fp4, bool kv_host, std::string *why = nullptr) {
  const int m = mode_from(graph_env);
  if (m != 0 && (kv_fp4 || kv_host)) {
    if (why) *why = std::string("XEN_DS41_GRAPH=") + graph_env + " is switched OFF: the step graph does not support the nvfp4 / host KV rows (" + (kv_fp4 ? "XEN_DS41_KV_FP4" : "XEN_DS41_KV_HOST") + " is on)";
    return 0;
  }
  return m;
}
inline int mode_from_env() { return resolve(std::getenv("XEN_DS41_GRAPH"), kv_fp4_from(std::getenv("XEN_DS41_KV_FP4")), kv_host_from(std::getenv("XEN_DS41_KV_HOST"))); }

// Under oneAPI 2026.2 UR Level Zero v1 (SYCL_UR_USE_LEVEL_ZERO_V2=0) + NEO 26.44,
// alternating GPU oneDNN vision matmuls with SYCL direct command-graph submits
// (`submit_graph_direct_with_event_impl`) exhausts an internal ~256-slot event pool
// and aborts (`SIGABRT` in libze_intel_gpu.so.1) around request ~255.
// Auto-disable SYCL step/draft graphs when GPU vision + UR L0 v1 are both active
// unless the user explicitly passed --graphs.
inline std::string trim_ascii(const char *s) {
  if (!s) return {};
  size_t b = 0, e = std::strlen(s);
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s + b, e - b);
}
inline bool ur_l0_v1_active(const char *ur_v2_env) {
  return trim_ascii(ur_v2_env) == "0";
}
inline bool draft_graphs_disabled(const char *draft_graphs_env) {
  return trim_ascii(draft_graphs_env) == "0";
}
// Hy4.1 GPU vision runs stably under UR Level Zero v2 alongside L0-42L-single persistent graphs
// (224/224 live requests verified on Arc Pro B65/B70; Issue #129), whereas Muse and other oneDNN
// GPU vision paths require UR Level Zero v1 by default. Exempt only `hy41` unless the user
// explicitly requested SYCL_UR_USE_LEVEL_ZERO_V2=0.
inline bool arch_exempt_vision_l0_v1(std::string_view arch_id) {
  return arch_id == "hy41";
}
struct VisionUrDecision {
  bool set_ur_l0_v1 = false;    // setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "0", 1) when UR L0 v1 is selected
  bool disable_graphs = false;  // auto-disable SYCL step & draft graphs
};
// Evaluated BEFORE mutating SYCL_UR_USE_LEVEL_ZERO_V2 in server_main:
// - For architectures not exempted by arch_exempt_vision_l0_v1 (e.g. Muse/Inkling2/etc.), if GPU
//   vision is active and user did not set a non-whitespace SYCL_UR_USE_LEVEL_ZERO_V2, select UR L0 v1
//   (avoiding oneDNN v3.13.2 + UR L0 v2 segfault).
// - For exempted architectures (`hy41`), leave UR L0 v2 active when unset/empty/whitespace so
//   persistent step graphs remain enabled out of the box (still honors explicit "0").
// - Whenever GPU vision runs under UR L0 v1 (synthesized or user-set "0") and graphs are on
//   without an explicit --graphs flag, auto-disable SYCL graphs to prevent the ~255-request SIGABRT.
inline VisionUrDecision resolve_vision_ur(bool gpu_vision, const char *user_ur_v2_env,
                                          bool graphs_explicit, bool graphs_on,
                                          std::string_view arch_id = {}) {
  VisionUrDecision d;
  if (!gpu_vision) return d;
  const std::string trimmed = trim_ascii(user_ur_v2_env);
  const bool user_set = !trimmed.empty();
  const bool force_v1_by_default = !arch_exempt_vision_l0_v1(arch_id);
  const bool effective_v1 = (trimmed == "0") || (!user_set && force_v1_by_default);
  d.set_ur_l0_v1 = effective_v1;
  d.disable_graphs = effective_v1 && graphs_on && !graphs_explicit;
  return d;
}

}  // namespace xenithium::rt::graph_policy
