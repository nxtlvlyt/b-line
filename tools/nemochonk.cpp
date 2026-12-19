// Offline single-sequence correctness and throughput runner. Job rows:
// name, input token count, output cap, mode (0 EOS, 1 fixed, 2 score, 3 check prefill, 4 check commits, 5 final prompt logits),
// depth (only with an MTP directory), token IDs.
#include "xenithium/arch/nemochonk/model.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
using namespace std;
static double now() {
  return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int argc, char **argv) try {
  if (argc != 5 && argc != 6)
    throw invalid_argument("usage: xenithium-nemochonk MODEL_DIR CTX JOBS OUT_DIR [MTP_DIR]");
  setbuf(stdout, nullptr);
  int ctx = stoi(argv[2]);
  ifstream jobs(argv[3]);
  filesystem::path out(argv[4]);
  if (!jobs || !filesystem::is_directory(out))
    throw invalid_argument("invalid job file or results directory");
  const char *kv = std::getenv("XEN_NEMO_KV");
  const bool v4 = kv && string(kv) == "int8-v4";
  if (kv && !v4 && string(kv) != "fp16")
    throw invalid_argument("XEN_NEMO_KV must be fp16 or int8-v4");
  const auto *timing = std::getenv("XEN_NEMO_VERIFY_TIMING");
  const bool time_verify = timing && string(timing) == "1";
  double start = now();
  printf("phase %.6f load\n", start);
  xenithium::nemochonk::Model native(argv[1], ctx, 0,
                                     std::getenv("XEN_NEMO_GRAPHS") && string(std::getenv("XEN_NEMO_GRAPHS")) == "1",
                                     argc == 6 ? argv[5] : "", 0, v4);
  xenithium::core::StepModel &model = native;
  printf("loaded %.5f\n", now() - start);
  const char *replay = std::getenv("XEN_NEMO_HOST_REPLAY");
  const bool diagnostic = replay && string(replay) == "1";
  const char *intervals = std::getenv("XEN_NEMO_PROFILE_JOBS");
  const bool per_job = intervals && string(intervals) == "1";
  vector<int32_t> captured;
  set<string> seen;
  string name;
  while (jobs >> name) {
    if (per_job && !seen.empty())
      native.flush_profile();
    int n, cap, mode;
    if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != string::npos ||
        !seen.insert(name).second || !(jobs >> n >> cap >> mode) || n < 1 || n > ctx || cap < 1 || cap > ctx - n ||
        mode < 0 || mode > 5)
      throw invalid_argument("invalid request " + name);
    if (per_job)
      fprintf(stderr, "NemoChonk profile job=%s prompt=%d\n", name.c_str(), n);
    // With an MTP directory each job includes depth before token IDs.
    // Mode 4 exercises all four commit lengths against serial target logits.
    int depth = 0;
    if (argc == 6 && (!(jobs >> depth) || depth < 0 || depth > 3))
      throw invalid_argument("bad depth");
    if (mode == 4 && (!depth || cap < 5))
      throw invalid_argument("rollback check needs MTP and five spare positions");
    vector<int32_t> ids(n);
    for (auto &id : ids)
      if (!(jobs >> id) || id < 0 || id >= model.vocab())
        throw invalid_argument("bad token");
    auto path = out / (name + ((mode == 2 || mode == 5) ? ".logits" : ".tokens"));
    if (filesystem::exists(path))
      throw invalid_argument("refusing to overwrite " + path.string());
    ofstream reply(path, ios::binary);
    reply.exceptions(ios::failbit | ios::badbit);
    model.begin(0);
    native.set_depth(depth);
    if (diagnostic) {
      if (n > 4096 || (mode != 5 && mode != 1) || (!captured.empty() && captured != ids))
        throw runtime_error("CPU replay requires identical prompts (<=4096, mode 5 or 1)");
      native.begin_host_replay(captured.empty());
      printf("diagnostic_host_%s %s exclude_from_throughput\n", captured.empty() ? "capture" : "replay", name.c_str());
      if (captured.empty())
        captured = ids;
    }
    printf("phase %.6f prefill %s %d\n", now(), name.c_str(), n);
    double t = now();
    if (mode == 2) {
      vector<float> row;
      for (int j = 0; j < n; j++) {
        model.prefill(0, &ids[j], 1, -1);
        model.prefill_logits(row);
        reply.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
      }
      reply.close();
      printf("teacher %s %d\n", name.c_str(), n);
      continue;
    }
    if (mode == 3) {
      // Compare exactly the same token IDs. Check the entire vocabulary at
      // each chunk boundary, including the very last partial batch.
      vector<vector<float>> reference;
      for (int j = 0; j < n; ++j) {
        model.prefill(0, &ids[j], 1, -1);
        if ((j + 1) % model.prefill_chunk() == 0 || j + 1 == n) {
          reference.emplace_back();
          model.prefill_logits(reference.back());
        }
      }
      model.begin(0);
      vector<float> row;
      for (int j = 0; j < n; j += model.prefill_chunk()) {
        const int b = min(n - j, model.prefill_chunk());
        model.prefill(0, ids.data() + j, b, j + b < n ? ids[j + b] : -1);
        model.prefill_logits(row);
        if (row != reference[j / model.prefill_chunk()])
          throw runtime_error("prefill mismatch at " + to_string(j + b));
        if (model.prefill_pick() != max_element(row.begin(), row.end()) - row.begin())
          throw runtime_error("greedy pick mismatch");
      }
      reply << model.prefill_pick() << " ";
      reply.close();
      printf("parity %s %d ok\n", name.c_str(), n);
      continue;
    }
    auto fill = [&] {
      for (int j = 0; j < n; j += model.prefill_chunk()) {
        int b = min(n - j, model.prefill_chunk());
        model.prefill(0, ids.data() + j, b, j + b < n ? ids[j + b] : -1);
        if (n >= 512)
          printf("progress %s %d %.4f\n", name.c_str(), j + b, now() - t);
      }
      if (diagnostic)
        native.finish_host_replay();
    };
    if (mode == 5) {
      // Keep the actual batched prefill path, including a partial final tile.
      fill();
      const int pick = model.prefill_pick();
      const double end = now();
      printf("prefill_only %s %d %.6f %.6f %.6f %d\n", name.c_str(), n, end, end - t, n / (end - t), pick);
      vector<float> row;
      model.prefill_logits(row);
      reply.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
      reply.close();
      printf("batched %s %d\n", name.c_str(), n);
      continue;
    }
    if (mode == 4) {
      vector<vector<float>> ref(5);
      int32_t chain[6];
      native.set_depth(0);
      fill();
      chain[0] = model.prefill_pick();
      for (int j = 0; j < 5; j++) {
        model.step({0}, chain + j);
        model.logits(1, ref[j]);
        model.picks(1, chain + j + 1);
      }
      for (int keep = 1; keep <= 4; ++keep) {
        model.begin(0);
        native.set_depth(depth);
        fill();
        if (model.prefill_pick() != chain[0])
          throw runtime_error("prefill pick mismatch");
        model.first_drafts(0, chain[0], depth, 1);
        int32_t forced[4], picks[4];
        copy_n(chain, 4, forced);
        for (int j = keep; j < 4; ++j)
          forced[j] = (forced[j] + 17) % model.vocab();
        model.verify({{0, forced, 4}});
        vector<float> rows;
        model.logits(4, rows);
        model.picks(4, picks);
        for (int j = 0; j < keep; j++) {
          if (picks[j] != chain[j + 1] || !equal(ref[j].begin(), ref[j].end(), rows.begin() + j * model.vocab()))
            throw runtime_error("verify logits mismatch at row " + to_string(j));
        }
        auto proposals = model.accept({{keep, picks, depth}}).at(0);
        model.verify({{0, chain + keep, 1}});
        model.logits(1, rows);
        if (rows != ref[keep])
          throw runtime_error("rollback mismatch at " + to_string(keep));
        model.accept({{1, chain + keep + 1, 0}});
        // Compare repaired draft KV to a fresh target prefix at the same point.
        model.begin(0);
        fill();
        model.prefill(0, chain, keep, chain[keep]);
        if (model.first_drafts(0, chain[keep], depth, 1) != proposals)
          throw runtime_error("draft cache mismatch");
        printf("rollback %s %d ok\n", name.c_str(), keep);
      }
      continue;
    }
    std::array<vector<double>, 4> verify_ms;
    fill();
    int32_t token = model.prefill_pick();
    double first = now();
    printf("phase %.6f decode %s %.4f t/s\n", first, name.c_str(), n / (first - t));
    int count = 0, eos = 0;
    double to_eos = 0;
    auto emit = [&](int32_t id) {
      reply << id << " " << flush;
      ++count;
      if (id == 2 && !eos) {
        eos = count;
        to_eos = now() - first;
      }
      return count == cap || (mode == 0 && eos);
    };
    bool done = emit(token);
    int steps = 0, proposed = 0, accepted = 0;
    int commits[4] = {};
    auto remaining = [&] { return done ? 0 : min(depth, cap - count - 1); };
    vector<int32_t> drafts;
    if (depth && !done)
      drafts = model.first_drafts(0, token, remaining(), 1);
    while (!done) {
      ++steps;
      if (!depth) {
        model.step({0}, &token);
        model.picks(1, &token);
        done = emit(token);
        continue;
      }
      int32_t inputs[4] = {token}, picks[4];
      copy(drafts.begin(), drafts.end(), inputs + 1);
      int rows = 1 + int(drafts.size());
      proposed += rows - 1;
      const double before = time_verify ? now() : 0;
      model.verify({{0, inputs, rows}});
      model.picks(rows, picks);
      if (time_verify)
        verify_ms[rows - 1].push_back(1000 * (now() - before));
      int keep = 0;
      while (keep < rows) {
        token = picks[keep++];
        done = emit(token);
        if (keep == rows || token != inputs[keep])
          break;
        ++accepted;
        if (done)
          break;
      }
      ++commits[keep - 1];
      drafts = model.accept({{keep, picks, remaining()}}).at(0);
    }
    double elapsed = now() - first;
    reply.close();
    // Print samples outside the timed interval. No extra queue synchronization.
    if (time_verify) {
      for (int i = 0; i < 4; ++i)
        for (double ms : verify_ms[i])
          printf("verify_ms %s %d %.6f\n", name.c_str(), i + 1, ms);
    }
    if (proposed)
      printf("draft_ms %s %.6f %.6f\n", name.c_str(), 1000 * native.draft_seconds(),
             1000 * native.draft_seconds() / proposed);
    if (eos > 1)
      printf("to_eos %s %d %.5f %.5f\n", name.c_str(), eos, to_eos, (eos - 1) / to_eos);
    printf("spec %s %d %d %d %d %d %d %d %d\n", name.c_str(), depth, steps, proposed, accepted, commits[0], commits[1],
           commits[2], commits[3]);
    printf("result %s %d %d %.5f %.5f %.5f %d\n", name.c_str(), n, count, first - t, n / (first - t),
           count == 1 ? 0 : (count - 1) / elapsed, eos);
  }
  if (diagnostic && seen.size() < 2)
    throw runtime_error("CPU replay requires at least two jobs");
  if (seen.empty())
    throw runtime_error("no jobs");
  printf("phase %.6f unload\n", now());
  return 0;
} catch (const exception &e) {
  fprintf(stderr, "NemoChonk: %s\n", e.what());
  return 1;
}
