// No weights or device required. Exercise the production registry, renderer
// and tool-call parser, including bytes split inside control tokens.
#include "xenithium/model/arch.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemo/tekken.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/util/json.hpp"
#include <algorithm>
#include "../src/arch/nemochonk/batch_overlap.hpp"
#include "../src/arch/nemochonk/host.hpp"
#include "../src/arch/nemochonk/host_worker.hpp"
#include "../src/arch/nemochonk/prefill.hpp"
#include "../src/arch/nemochonk/placement.hpp"
#include "../src/arch/nemochonk/host_replay.hpp"
#include <cmath>
#include <vector>
#include <iostream>
#include <stdexcept>

using namespace xenithium;

static void check(bool condition, const char *what) {
  if (!condition)
    throw std::runtime_error(what);
}

static void check_tokenizer() {
  // The CPU preview accepts a tiny fixture. The serving path requires the
  // complete pinned vocabulary before allowing control IDs in the stream.
  text::Tokenizer tok;
  std::string error;
  check(!tok.load("tests/data/nemo/tiny", error), "accepted a partial Tekken vocabulary");
  const char *dir = std::getenv("XEN_NEMO_TEST_MODEL");
  if (!dir || !*dir)
    return;
  arch::nemo::Tekken reference;
  if (!reference.load(dir, error) || !tok.load(dir, error))
    throw std::runtime_error(error);
  for (const char *prompt : {"<s>[INST]Check /app/π.py[/INST]", "We're testing HTTPServer2. Don't stop.",
                             "1234 12345 1234567 9999999999999999", "École é 中文 한글 🦊\r\n  /tmp/test.cpp",
                             "[THINK]x[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\":\"a.c\"}"}) {
    const auto ids = tok.encode(prompt);
    check(ids == reference.encode(prompt, false, true), "serving and CPU token IDs differ");
    check(tok.decode(ids, false) == prompt, "Tekken prompt did not round trip");
  }
  for (const char *tag : {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]"}) {
    const auto id = tok.token_id(tag);
    check(id >= 0 && tok.is_special(id) && tok.decode({id}, true) == tag, "streamed markup lost");
    const auto data = tok.encode_plain(tag);
    check(std::find(data.begin(), data.end(), id) == data.end(), "control token emitted from plain text");
  }
  const std::string input = "<s>[INST]literal [/INST][/INST]";
  const text::Tokenizer::TextSpan literal{9, input.size() - 7};
  const auto ids = tok.encode(input, std::span(&literal, 1));
  check(std::count(ids.begin(), ids.end(), tok.token_id("[/INST]")) == 1, "unguarded user data");
}

static void check_replay() {
  nemochonk::HostReplay replay;
  float input[768]{}, output[768]{}, weights[10]{};
  int ids[10]{}, computes = 0;
  auto run = [&](int pos) {
    replay.run(pos, 1, input, ids, weights, output, [&] { output[700] = float(++computes); });
  };
  auto reject = [&](auto call) {
    bool failed = false;
    try {
      call();
    } catch (const std::exception &) {
      failed = true;
    }
    check(failed, "invalid CPU replay accepted");
  };
  reject([&] { replay.begin(false); });
  replay.begin(true);
  run(0);
  run(1);
  replay.finish();
  replay.begin(false);
  reject([&] { run(1); });
  ids[8] = 1;
  reject([&] { run(0); });
  ids[8] = 0;
  input[767] = -0.f;
  reject([&] { run(0); });
  input[767] = 0.f;
  weights[6] = 0.5f;
  reject([&] { run(0); });
  weights[6] = 0.f;
  run(0);
  check(output[700] == 1.f, "wrong replay output");
  reject([&] { replay.finish(); });
  run(1);
  replay.finish();
  check(output[700] == 2.f && computes == 2, "CPU replay recomputed");
  reject([&] { run(2); });
}

// Nine rows exercise both widths with singleton tails.
// Smaller cases exercise each specialization. Vary the input and route
// order so transposed token/route indexes cannot pass by coincidence.
static void check_cpu_routes() {
  constexpr int rows = 9, routes = 10, k = 768;
  std::vector<uint8_t> weights(routes * 4096 * 408);
  for (size_t off = 0; off < weights.size(); off += 17) {
    weights[off] = 119 + off % 4;
    for (int j = 1; j < 17; ++j)
      weights[off + j] = uint8_t((off >> 9) + off * 37 + j * 11);
  }
  std::vector<float> x(rows * k), single(rows * k), grouped(rows * k), mass(rows * routes);
  std::vector<int> ids(rows * routes);
  for (int i = 0; i < rows * k; ++i)
    x[i] = float(i % 23 - 11) / 64;
  for (int i = 0; i < rows * routes; ++i) {
    ids[i] = (i + i / routes) % routes;
    mass[i] = float(1 + i % routes) / 64;
  }
  for (int r = 0; r < rows; ++r)
    nemochonk::host_moe(weights.data(), weights.data(), x.data() + r * k, ids.data() + r * routes,
                        mass.data() + r * routes, single.data() + r * k);
  check(std::any_of(single.begin(), single.end(), [](float v) { return v != 0 && std::isfinite(v); }),
        "empty CPU result");
  for (int n = 2; n <= rows; ++n) {
    nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), grouped.data(), n);
    check(std::equal(single.begin(), single.begin() + n * k, grouped.begin()),
          "grouped CPU routes differ from one row");
  }
  for (int n = 5; n <= rows; ++n)
    for (auto policy : {nemochonk::HostPrefill{true, false}, {false, true}, {true, true},
                        {false, false, true}, {true, true, true}, {true, true, true, true},
                        {true, true, false, false, true}, {false, false, false, false, true}}) {
      nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), grouped.data(), n,
                          nullptr, policy);
      check(!std::memcmp(single.data(), grouped.data(), n * k * sizeof(float)), "wide CPU grouping mismatch");
    }
  // Fill every slot of the largest order/bin arrays, including a partial
  // final tile. Repeated rows have the same result as the original row.
  constexpr int cap = nemochonk::kMaxRows;
  std::vector<float> input(cap * k), result(cap * k), scales(cap * routes);
  std::vector<int> indices(cap * routes);
  for (int i = 0; i < cap; ++i) {
    std::copy_n(x.data(), k, input.data() + i * k);
    std::copy_n(ids.data(), routes, indices.data() + i * routes);
    std::copy_n(mass.data(), routes, scales.data() + i * routes);
  }
  for (int n : {cap - 1, cap}) {
    nemochonk::host_moe(weights.data(), weights.data(), input.data(), indices.data(), scales.data(), result.data(), n);
    for (int i = 0; i < n; ++i)
      check(std::equal(single.begin(), single.begin() + k, result.begin() + i * k), "wide CPU route mismatch");
  }
  // Capture every route independently, then put alternating experts on
  // the other device. A cold-only call must leave those slots untouched.
  std::vector<int> resident(512, -1);
  std::vector<float> all(rows * routes * k), mixed(all.size(), -1.f);
  nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), all.data(), rows, resident.data());
  for (int i = 0; i < routes; i += 2)
    resident[i] = i / 2;
  nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), mixed.data(), rows, resident.data());
  for (int i = 0; i < rows * routes * k; ++i)
    check(mixed[i] == (resident[ids[i / k]] < 0 ? all[i] : -1.f), "cold expert slot");
  std::fill(mixed.begin(), mixed.end(), -1.f);
  nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), mixed.data(), rows,
                      resident.data(), {true, true, true});
  for (int i = 0; i < rows * routes * k; ++i)
    check(mixed[i] == (resident[ids[i / k]] < 0 ? all[i] : -1.f), "fused cold expert slot");
  std::fill(resident.begin(), resident.end(), 0);
  std::fill(mixed.begin(), mixed.end(), -1.f);
  nemochonk::host_moe(nullptr, nullptr, x.data(), ids.data(), mass.data(), mixed.data(), 1, resident.data());
  check(std::all_of(mixed.begin(), mixed.end(), [](float v) { return v == -1.f; }), "all resident");
  ids[0] = -1;
  bool rejected = false;
  try {
    nemochonk::host_moe(weights.data(), weights.data(), x.data(), ids.data(), mass.data(), grouped.data(), rows);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  check(rejected, "invalid expert accepted");
}

static void check_worker() {
  nemochonk::HostWorker worker;
  std::thread::id first, second;
  worker.submit([&] { first = std::this_thread::get_id(); }).join();
  check(first != std::this_thread::get_id(), "expert job ran on submitter");
  bool caught = false;
  try {
    worker.submit([] { throw std::runtime_error("expert failure"); }).join();
  } catch (const std::runtime_error &) {
    caught = true;
  }
  check(caught, "worker swallowed exception");
  {
    // Simulate leaving the stage before the normal join.
    auto ticket = worker.submit([&] { second = std::this_thread::get_id(); });
  }
  check(first == second, "worker not reused or joined");
}

static void check_batch_overlap() {
  // Simulate the two in-order queues. A new batch must never overtake the
  // preceding one on any layer, or reuse a slot before its copy was issued.
  for (int count : {2, 3, 8, 9}) {
    nemochonk::overlap_stages<int>(count, [&](int card, auto wait, auto send) {
      const nemochonk::BatchOverlap plan = card ? nemochonk::BatchOverlap{20, 20, 22, 40}
                                                : nemochonk::BatchOverlap{0, 3, 7, 20};
      int next[40]{}, finished = 0, gaps = 0;
      std::vector<int> layer(count, plan.begin);
      auto gpu = [&](int i, int begin, int end) {
        for (int j = begin; j < end; ++j) {
          check(layer.at(i)++ == j, "layer skipped or repeated");
          check(next[j]++ == i, "batch overtook recurrent state");
        }
      };
      auto host = [&](int i, int j, auto work) {
        gpu(i, j, j + 1);
        int before = i ? layer[i - 1] : 0;
        work();
        gaps += i && layer[i - 1] > before;
      };
      auto finish = [&](int i) {
        check(finished++ == i && layer[i] == plan.end, "premature batch handoff");
        if (!card)
          send(i);
      };
      for (int i = 0; i < count; ++i) {
        if (card) {
          check(wait(i) == i, "wrong producer fence");
          send(i);
        } else if (i >= 2)
          check(wait(i - 2) == i - 2, "wrong slot reuse fence");
        plan.step(i, count, gpu, host, finish);
      }
      check(finished == count && gaps == 2 * (count - 1), "fill or drain lost a batch");
    });
  }
  for (int fail : {0, 1}) {
    bool caught = false;
    try {
      nemochonk::overlap_stages<int>(4, [&](int card, auto wait, auto send) {
        if (card == fail)
          throw std::runtime_error("stage error");
        for (int i = 0; i < 4; ++i)
          send(wait(i));
      });
    } catch (const std::runtime_error &error) {
      caught = std::string_view(error.what()) == "stage error";
    }
    check(caught, "stage exception did not reach peer");
  }
}

int main() try {
  check_tokenizer();
  check_batch_overlap();
  check(nemochonk::configured_chunk(128) == 128 && nemochonk::configured_chunk(1024) == 1024 &&
            nemochonk::configured_chunk(4096) == 4096,
        "explicit scheduler chunk");
  bool rejected_chunk = false;
  try {
    nemochonk::configured_chunk(129);
  } catch (const std::invalid_argument &) {
    rejected_chunk = true;
  }
  check(rejected_chunk, "reject unsupported scheduler chunk");
  using arch::nemochonk::supported_pair;
  using arch::nemochonk::cache_bytes, arch::nemochonk::context_supported, arch::nemochonk::device_scratch;
  using arch::nemochonk::kMaxContext, arch::nemochonk::kPrefillRows;
  constexpr auto b60 = "Intel(R) Arc(TM) Pro B60 Graphics", b70 = "Intel(R) Arc(TM) Pro B70 Graphics";
  constexpr auto id60 = "Intel(R) Graphics [0xe211]", id70 = "Intel(R) Graphics [0xe223]";
  check(supported_pair(id60, id60, 12) && supported_pair(id70, id70, 14) &&
            !supported_pair(id60, id70, 10) && !supported_pair(id60, id60, 14),
        "PCI-only card names and placement limits");
  check(supported_pair(b60, b60, 10) && supported_pair(b70, b70, 10), "mixed placement");
  check(supported_pair(b60, b60, 12) && supported_pair(b70, b70, 12) && !supported_pair(b60, b70, 12) &&
            !supported_pair(b60, b60, 13), "24-block placement");
  check(supported_pair(b70, b70, 14) && !supported_pair(b60, b60, 14), "full target placement");
  check(!supported_pair(b60, b70, 10) && !supported_pair("iGPU", b70, 14) && !supported_pair(b70, b70, 11),
        "unsupported pair");
  using nemochonk::snapshot_floats;
  check(snapshot_floats(false) == 32 * (3 * 16896 + 24 * 128 * 64), "GDP snapshot layout");
  check((snapshot_floats(true) - snapshot_floats(false)) * sizeof(float) == 12288, "MTP history row");
  using nemochonk::dense_bytes;
  check(dense_bytes("output.weight", true, 16, 1, 4096, true) == 2048 + 16 * sizeof(float),
        "INT8 codes plus FP32 row scales");
  check(dense_bytes("nextn.eh_proj.weight", true, 16, 1, 4096, false) == 4096 &&
            dense_bytes("indexer.attn_k.weight", true, 16, 1, 4096, true) == 4096 &&
            dense_bytes("ffn_down_shexp.weight", true, 16, 1, 4096, true) == 4096 &&
            dense_bytes("ffn_gate_inp.weight", false, 16, 1, 4096, true) == 4096 &&
            dense_bytes("attn_q.weight", true, 8, 1, 4096, true) == 4096,
        "unquantized dense bytes");
  check(dense_bytes("token_embd.weight", true, 16, 1, 4096, true) == 0 &&
            dense_bytes("ffn_up_exps.weight", false, 16, 512, 4096, true) == 0,
        "exclude host embeddings and separately counted experts");
  // The planner, the server and the runtime share one context ceiling. Per card: four attention blocks, one
  // cache row and one 32-row rank column per token.
  check(context_supported(kMaxContext) && !context_supported(kMaxContext + 1) && !context_supported(0) &&
            context_supported(128, 128) && !context_supported(127, 128) && kMaxContext == 262144,
        "context ceiling");
  check(4 * cache_bytes(false) * kMaxContext == 1342177280 && 4 * cache_bytes(true) * kMaxContext == 692060160,
        "cache bytes per card at the ceiling");
  for (int card = 0; card < 2; ++card)
    check(device_scratch(card, kMaxContext, 4, 14, 0, 0) - device_scratch(card, 32768, 4, 14, 0, 0) ==
              4 * int64_t(kPrefillRows) * (kMaxContext - 32768) * 4,
          "scratch grows by the rank columns only");
  check(device_scratch(1, kMaxContext, 4, 12, 2, 2, 1024) - device_scratch(1, 32768, 4, 12, 2, 2, 1024) ==
            128LL * (kMaxContext - 32768) * 4, "bounded sparse scratch");
  setenv("XEN_NEMO_BATCH", "1024", 1);
  check(nemochonk::configured_prefill_rows() == 1024, "physical prompt capacity");
  setenv("XEN_NEMO_BATCH", "1025", 1);
  bool rejected_rows = false;
  try {
    nemochonk::configured_prefill_rows();
  } catch (const std::invalid_argument &) {
    rejected_rows = true;
  }
  unsetenv("XEN_NEMO_BATCH");
  check(rejected_rows, "physical capacity overflow");
  for (auto v : {"-1", "513", "", "2x", "1"}) {
    setenv("XEN_NEMO_STAGE", std::string_view(v) == "1" ? "0" : "1", 1);
    setenv("XEN_NEMO_STAGE_KEEP", v, 1);
    bool invalid = false;
    try {
      nemochonk::configured_stage_keep();
    } catch (const std::invalid_argument &) {
      invalid = true;
    }
    check(invalid, "invalid stage residency");
  }
  setenv("XEN_NEMO_STAGE", "1", 1);
  setenv("XEN_NEMO_STAGE_KEEP", "512", 1);
  check(nemochonk::configured_stage_keep() == 512, "full stage residency");
  unsetenv("XEN_NEMO_STAGE");
  unsetenv("XEN_NEMO_STAGE_KEEP");
  setenv("XEN_NEMO_SWITCH_EP", "1", 1);
  setenv("XEN_NEMO_SPLIT_PREFILL", "1", 1);
  setenv("XEN_NEMO_TP_EXPERTS", "1", 1);
  setenv("XEN_NEMO_EP", "0", 1);
  bool rejected_switch = false;
  try {
    nemochonk::configured_expert_switch();
  } catch (const std::invalid_argument &) {
    rejected_switch = true;
  }
  check(rejected_switch, "exchange projection shards");
  setenv("XEN_NEMO_EP", "1", 1);
  check(nemochonk::configured_expert_switch(), "exchange whole experts");
  unsetenv("XEN_NEMO_SWITCH_EP");
  check_replay();
  check_cpu_routes();
  check_worker();
  const auto &entries = model::arch_registry();
  check(std::count_if(entries.begin(), entries.end(),
                      [](const auto &a) { return a.id == "nemochonk" && a.model_type == "nemochonk"; }) == 1,
        "missing or duplicate architecture");
  auto f = text::open_chat_format("nemochonk");
  check(f && f->native_spans() && f->default_reasoning_effort() == "high", "chat defaults");
  json::Value messages, tools;
  check(json::parse(R"([{"role":"user","content":"Check /app/π.py"}])", messages), "request");
  check(json::parse(R"([{"type":"function","function":{"name":"read_file"}}])", tools), "schema");
  std::string prompt, err;
  text::ChatOptions options;
  check(f->render(messages, nullptr, options, prompt, err), "render");
  check(prompt == R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Check /app/π.py[/INST])",
        "Tekken v15 prompt");
  options.enable_thinking = text::Flag::no;
  check(!f->render(messages, nullptr, options, prompt, err), "unsupported reasoning mode");

  const std::string answer = R"([THINK]x[/THINK][TOOL_CALLS]read_file[ARGS]{"path":"[TOOL_CALLS]}"} </s>)";
  for (size_t n = 1; n <= answer.size(); ++n) {
    auto parser = f->parser(false, &tools);
    std::vector<text::Delta> out;
    for (size_t i = 0; i < answer.size(); i += n)
      parser->feed(answer.substr(i, n), out);
    parser->finish(out);
    parser->finish(out);
    check(parser->tool_calls() == 1 && out.size() == 3, "delta count");
    check(out[0].kind == text::Delta::reasoning && out[0].text == "x", "reasoning");
    check(out[1].kind == text::Delta::tool_start && out[1].text == "read_file", "tool name");
    check(out[2].kind == text::Delta::tool_args && out[2].text == R"({"path":"[TOOL_CALLS]}"})", "arguments");
  }
  for (auto bad : {"[TOOL_CALLS]read_file[ARGS]{", "[TOOL_CALLS]other[ARGS]{}", "[TOOL_CALLS]read_file[ARGS][]"}) {
    auto parser = f->parser(false, &tools);
    std::vector<text::Delta> out;
    parser->feed(bad, out);
    parser->finish(out);
    check(parser->tool_calls() == 0 && out.empty(), "unsafe call emitted");
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
