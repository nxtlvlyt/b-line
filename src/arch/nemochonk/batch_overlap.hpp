#pragma once
#include <exception>
#include <future>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xenithium::nemochonk {

// Each stage has two CPU expert layers. They consume the incoming residual
// before attention, leaving two independent intervals for GPU-only work.
// Cut the previous batch's suffix in half. Never run a layer on batch i+1
// before its state update for batch i, even across the fill and drain.
struct BatchOverlap {
  int begin, first, second, end;

  template <class GPU, class Host, class Finish>
  void step(int i, int count, GPU gpu, Host host, Finish finish) const {
    const int tail = second + 1, middle = tail + (end - tail) / 2;
    gpu(i, begin, first);
    host(i, first, [&] {
      if (i)
        gpu(i - 1, tail, middle);
    });
    gpu(i, first + 1, second);
    host(i, second, [&] {
      if (i) {
        gpu(i - 1, middle, end);
        finish(i - 1);
      }
    });
    if (i + 1 == count) {
      gpu(i, tail, end);
      finish(i);
    }
  }
};

// The producer publishes a ready fence for each completed suffix. The
// consumer immediately returns the copy fence, before starting its layers.
// Both threads submit work independently, with backpressure only at reuse
// of a producer slot. Release all pending waits on failure in either thread.
template <class Fence, class Stage>
void overlap_stages(int count, Stage stage) {
  std::vector<std::promise<Fence>> ready(count), copied(count);
  auto run = [&](int card) {
    auto &input = card ? ready : copied;
    auto &output = card ? copied : ready;
    int sent = 0;
    try {
      stage(card, [&](int i) { return input.at(i).get_future().get(); }, [&](Fence fence) {
        output.at(sent).set_value(std::move(fence));
        ++sent;
      });
      if (sent != count)
        throw std::logic_error("incomplete NemoChonk batch handoff");
    } catch (...) {
      for (; sent < count; ++sent)
        output[sent].set_exception(std::current_exception());
      throw;
    }
  };
  auto producer = std::async(std::launch::async, run, 0);
  run(1);
  producer.get();
}
} // namespace xenithium::nemochonk
