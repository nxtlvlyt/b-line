// Optional dual-card test with a prepared text model and native NextN sidecar.
#include "xenithium/arch/nemochonk/model.hpp"
#include "../src/arch/nemochonk/prefill.hpp"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using xenithium::nemochonk::Model;

static void check(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Result {
  std::vector<float> logits;
  std::vector<int32_t> draft;
};

static Result continuation(Model &model, int32_t token, int depth) {
  model.prefill(0, &token, 1, -1);
  Result r;
  model.prefill_logits(r.logits);
  r.draft = model.first_drafts(0, model.prefill_pick(), depth, 1);
  check(!r.draft.empty(), "no proposals");
  return r;
}

static void compare(const Result &cold, const Result &warm) {
  check(cold.logits == warm.logits, "target logits changed");
  check(cold.draft == warm.draft, "draft tokens changed");
}

static void exercise(Model &model, int n, int depth) {
  std::vector<int32_t> tokens(n);
  for (int i = 0; i < n; ++i)
    tokens[i] = 1000 + i % 61;
  auto start = [&] {
    model.begin(0);
    model.set_depth(depth);
    for (int i = 0; i < n; i += model.prefill_chunk())
      model.prefill(0, tokens.data() + i, std::min(n - i, model.prefill_chunk()), -1);
  };
  start();
  const auto cold = continuation(model, 2025, depth);
  start();
  const int id = model.snap_save(0);
  check(id >= 0 && model.snap_save(0) == -1, "one-entry cache");
  const int32_t first = model.prefill_pick();
  const auto proposals = model.first_drafts(0, first, depth, 1);
  // Abandon speculative rows and try a different first suffix token.
  model.resume(0);
  compare(cold, continuation(model, 2025, depth));
  model.snap_restore(0, id);
  check(model.first_drafts(0, first, depth, 1) == proposals, "restored history changed");

  // Force a one-row commit and leave the next proposals outstanding.
  int32_t chain[] = {first, 111, 222, 333};
  model.verify({{0, chain, 4}});
  check(!model.snap_live(0), "uncommitted verification exposed as live");
  int32_t picks[4];
  model.picks(4, picks);
  const auto next = model.accept({{1, picks, depth}}).at(0);
  model.resume(0);
  check(model.first_drafts(0, picks[0], depth, 1) == next, "live draft rewind changed");
  model.snap_restore(0, id);
  compare(cold, continuation(model, 2025, depth));
  model.snap_free(id);

  // Recycle the buffer with new contents and exercise a nonempty suffix.
  const int reused = model.snap_save(0);
  check(reused == id, "snapshot not recycled");
  const auto another = continuation(model, 3012, depth);
  model.snap_restore(0, reused);
  compare(another, continuation(model, 3012, depth));
  model.snap_free(reused);
  std::cout << "prefix " << n << " depth " << depth << " OK" << std::endl;
}

// Single-batch calls bypass overlap. Compare the same physical batches
// with the pipeline, starting mid-context and ending in a partial batch.
static void check_overlap(Model &model) {
  const int batch = xenithium::nemochonk::configured_prefill_rows();
  const int n = std::min(model.prefill_chunk() - 1, 2 * batch + 1);
  std::vector<int32_t> tokens(n);
  for (int i = 0; i < n; ++i)
    tokens[i] = 2050 + (i * 13) % 1031;
  auto run = [&](int stride) {
    model.begin(0);
    model.set_depth(3);
    const int32_t first = 1;
    model.prefill(0, &first, 1, -1);
    for (int i = 0; i < n; i += stride)
      model.prefill(0, tokens.data() + i, std::min(stride, n - i), -1);
    Result r;
    model.prefill_logits(r.logits);
    r.draft = model.first_drafts(0, model.prefill_pick(), 3, 1);
    return r;
  };
  auto reference = run(batch), pipeline = run(n);
  compare(reference, pipeline);
  check(!reference.logits.empty() && !reference.draft.empty() &&
            !std::memcmp(reference.logits.data(), pipeline.logits.data(), reference.logits.size() * sizeof(float)),
        "overlap lost bit parity");
}

int main() try {
  const char *dir = std::getenv("XEN_NEMO_TEST_MODEL");
  const char *mtp = std::getenv("XEN_NEMO_TEST_MTP");
  if (!dir && !mtp) {
    std::cout << "Set XEN_NEMO_TEST_MODEL and XEN_NEMO_TEST_MTP for the dual-card test.\n";
    return 77;
  }
  check(dir && mtp && *dir && *mtp, "set both model directories");
  const char *kv = std::getenv("XEN_NEMO_KV");
  const bool packed = kv && std::string_view(kv) == "int8-v4";
  const int slots = xenithium::nemochonk::configured_kv_slots(65536, packed);
  Model model(dir, slots ? slots + 128 : 4096, 1, false, mtp, 3, packed);
  check(!model.prefix_strict(), "unexpected look-ahead requirement");
  exercise(model, 1, 1);
  exercise(model, 127, 2);
  exercise(model, 2048, 3);
  if (slots)
    exercise(model, slots + 17, 3);
  if (xenithium::nemochonk::prefill_option("XEN_NEMO_OVERLAP_BATCHES"))
    check_overlap(model);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
