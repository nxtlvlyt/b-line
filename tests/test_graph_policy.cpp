// c786: XEN_DS41_GRAPH parsing (false / no / off / 0 = off like the DPAS switches) and the rule "the step graph is off with the nvfp4 / host KV rows". Header only, no device.
#include <cstdio>
#include <string>

#include "xenithium/rt/graph_policy.hpp"

namespace gp = xenithium::rt::graph_policy;
static int g_fail = 0;
static void check(bool ok, const std::string &w) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", w.c_str());
  if (!ok) ++g_fail;
}

int main() {
  for (const char *off : {"", "0", "false", "FALSE", "no", "No", "off", "OFF", "Off"}) check(gp::mode_from(off) == 0, std::string("off word: [") + off + "]");
  check(gp::mode_from(nullptr) == 0, "unset = off");
  check(gp::mode_from("1") == 1, "1 = plain steps");
  check(gp::mode_from("2") == 2, "2 = plus verify windows");
  check(gp::mode_from("on") == 1, "any other word = 1");
  check(gp::mode_from("3") == 2, "3 = 2");
  std::string why;
  check(gp::resolve("2", false, false, &why) == 2 && why.empty(), "no KV switch: graph stays on");
  check(gp::resolve("2", true, false, &why) == 0 && !why.empty(), "KV_FP4: graph off, with a reason");
  why.clear();
  check(gp::resolve("1", false, true, &why) == 0 && why.find("KV_HOST") != std::string::npos, "KV_HOST: graph off, reason names it");
  why.clear();
  check(gp::resolve("off", true, true, &why) == 0 && why.empty(), "graph already off: no message");
  check(gp::kv_fp4_from("1") && gp::kv_fp4_from("on") && !gp::kv_fp4_from("0") && !gp::kv_fp4_from(nullptr) && !gp::kv_fp4_from("true"), "KV_FP4 parse = kvfp4::enabled() (1 / on only)");
  check(gp::kv_host_from("1") && !gp::kv_host_from("0") && !gp::kv_host_from("") && !gp::kv_host_from(nullptr), "KV_HOST parse (set and not 0)");
  check(gp::ur_l0_v1_active("0") && gp::ur_l0_v1_active(" 0 ") && !gp::ur_l0_v1_active("1") && !gp::ur_l0_v1_active("") &&
            !gp::ur_l0_v1_active("  ") && !gp::ur_l0_v1_active("00") && !gp::ur_l0_v1_active("off") && !gp::ur_l0_v1_active(nullptr),
        "UR L0 v1 trimmed equality detection");
  check(gp::draft_graphs_disabled("0") && gp::draft_graphs_disabled(" 0") && gp::draft_graphs_disabled("0 ") &&
            !gp::draft_graphs_disabled("1") && !gp::draft_graphs_disabled("00") &&
            !gp::draft_graphs_disabled("") && !gp::draft_graphs_disabled(nullptr),
        "XEN_DRAFT_GRAPHS=0 trimmed disable detection");
  {
    const auto d_prod = gp::resolve_vision_ur(true, nullptr, false, true);
    check(d_prod.set_ur_l0_v1 && d_prod.disable_graphs, "GPU vision + unset env -> set UR v1 + disable graphs");
    const auto d_v1 = gp::resolve_vision_ur(true, "0", false, true);
    check(d_v1.set_ur_l0_v1 && d_v1.disable_graphs, "GPU vision + explicit UR v1 -> normalize UR v1 + disable graphs");
    const auto d_v1ws = gp::resolve_vision_ur(true, " 0 ", false, true);
    check(d_v1ws.set_ur_l0_v1 && d_v1ws.disable_graphs, "GPU vision + whitespace-padded 0 -> normalize to 0 + disable graphs");
    const auto d_v2 = gp::resolve_vision_ur(true, "1", false, true);
    check(!d_v2.set_ur_l0_v1 && !d_v2.disable_graphs, "GPU vision + explicit UR v2 -> keep graphs on");
    const auto d_exp = gp::resolve_vision_ur(true, nullptr, true, true);
    check(d_exp.set_ur_l0_v1 && !d_exp.disable_graphs, "GPU vision + explicit --graphs 1 -> set UR v1, keep graphs on");
    const auto d_off = gp::resolve_vision_ur(true, nullptr, false, false);
    check(d_off.set_ur_l0_v1 && !d_off.disable_graphs, "GPU vision + graphs already off -> no redundant disable");
    const auto d_cpu = gp::resolve_vision_ur(false, "0", false, true);
    check(!d_cpu.set_ur_l0_v1 && !d_cpu.disable_graphs, "CPU vision / text-only -> keep graphs on");
    const auto d_empty = gp::resolve_vision_ur(true, "", false, true);
    check(d_empty.set_ur_l0_v1 && d_empty.disable_graphs, "GPU vision + empty env -> overwrite to UR v1 + disable graphs");
    const auto d_ws = gp::resolve_vision_ur(true, "   ", false, true);
    check(d_ws.set_ur_l0_v1 && d_ws.disable_graphs, "GPU vision + whitespace env -> overwrite to UR v1 + disable graphs");
    const auto d_exp_v1 = gp::resolve_vision_ur(true, "0", true, true);
    check(d_exp_v1.set_ur_l0_v1 && !d_exp_v1.disable_graphs, "GPU vision + explicit UR v1 + explicit --graphs 1 -> keep graphs on");
    const auto d_exp_v2 = gp::resolve_vision_ur(true, "1", true, true);
    check(!d_exp_v2.set_ur_l0_v1 && !d_exp_v2.disable_graphs, "GPU vision + explicit UR v2 + explicit --graphs 1 -> keep graphs on");
    const auto d_cpu2 = gp::resolve_vision_ur(false, "0", true, true);
    check(!d_cpu2.set_ur_l0_v1 && !d_cpu2.disable_graphs, "CPU vision + explicit -> keep graphs on");

    // Issue #129: hy41 GPU vision stays on UR L0 v2 + graphs ON by default; muse/other archs stay on UR L0 v1.
    check(gp::arch_exempt_vision_l0_v1("hy41"), "hy41 is exempt from forced GPU vision UR L0 v1");
    check(!gp::arch_exempt_vision_l0_v1("muse") && !gp::arch_exempt_vision_l0_v1("dory2") &&
              !gp::arch_exempt_vision_l0_v1("inkling2") && !gp::arch_exempt_vision_l0_v1(""),
          "muse / non-hy41 archs remain protected by GPU vision UR L0 v1");
    const auto d_hy_def = gp::resolve_vision_ur(true, nullptr, false, true, "hy41");
    check(!d_hy_def.set_ur_l0_v1 && !d_hy_def.disable_graphs,
          "hy41 + GPU vision + unset env -> keep UR L0 v2 and keep graphs on");
    const auto d_hy_empty = gp::resolve_vision_ur(true, "", false, true, "hy41");
    check(!d_hy_empty.set_ur_l0_v1 && !d_hy_empty.disable_graphs,
          "hy41 + GPU vision + empty env -> keep UR L0 v2 and keep graphs on");
    const auto d_hy_ws = gp::resolve_vision_ur(true, "  ", false, true, "hy41");
    check(!d_hy_ws.set_ur_l0_v1 && !d_hy_ws.disable_graphs,
          "hy41 + GPU vision + whitespace env -> keep UR L0 v2 and keep graphs on");
    const auto d_hy_v2 = gp::resolve_vision_ur(true, "1", false, true, "hy41");
    check(!d_hy_v2.set_ur_l0_v1 && !d_hy_v2.disable_graphs,
          "hy41 + GPU vision + explicit UR v2 -> keep UR L0 v2 and keep graphs on");
    const auto d_hy_v1 = gp::resolve_vision_ur(true, "0", false, true, "hy41");
    check(d_hy_v1.set_ur_l0_v1 && d_hy_v1.disable_graphs,
          "hy41 + GPU vision + explicit UR v1 -> honor UR L0 v1 and auto-disable graphs");
    const auto d_hy_v1_exp = gp::resolve_vision_ur(true, "0", true, true, "hy41");
    check(d_hy_v1_exp.set_ur_l0_v1 && !d_hy_v1_exp.disable_graphs,
          "hy41 + GPU vision + explicit UR v1 + explicit --graphs 1 -> honor both");
    const auto d_muse_def = gp::resolve_vision_ur(true, nullptr, false, true, "muse");
    check(d_muse_def.set_ur_l0_v1 && d_muse_def.disable_graphs,
          "muse + GPU vision + unset env -> force UR L0 v1 and auto-disable graphs");
    const auto d_muse_v2 = gp::resolve_vision_ur(true, "1", false, true, "muse");
    check(!d_muse_v2.set_ur_l0_v1 && !d_muse_v2.disable_graphs,
          "muse + GPU vision + explicit UR v2 -> honor user env");
  }
  std::printf("graph-policy: %d failed\n", g_fail);
  return g_fail ? 1 : 0;
}
