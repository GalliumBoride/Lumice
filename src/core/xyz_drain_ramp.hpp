#ifndef LUMICE_CORE_XYZ_DRAIN_RAMP_HPP_
#define LUMICE_CORE_XYZ_DRAIN_RAMP_HPP_

#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>

namespace lumice {

// Length of each device XYZ drain window, in backend calls, for a backend with
// SupportsEarlyDrain(). The first window of
// a generation ends with the first batch that finishes kFirstWindow or more
// after its tracing began, each following one is twice the last, and none is
// longer than the configured cap.
//
// The first picture is the one a dragged slider shows, because the next step
// replaces the run as soon as it is on screen. Its window decides both how
// grainy that picture is and how far it lags behind the slider, and no batch
// count serves every scene: on one card a plain lamp scene traces sixteen
// batches in the time a heavy one needs for a single batch. Doubling from there
// keeps the second readback clear of that same step, and once at the cap the
// cadence is the fixed one, so a run pays at most log2(cap) extra readbacks.
class XyzDrainRamp {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::milliseconds kFirstWindow{ 25 };

  // Call before each backend call. The first one of a generation starts it over.
  void Begin(uint64_t generation, Clock::time_point now) {
    if (generation_ != generation) {
      generation_ = generation;
      window_ = 0;
      start_ = now;
    }
  }

  // Call after each backend call: whether a window of `calls` calls is full.
  // `batch_done` is false between the wavelengths of one batch, where a window
  // shorter than the cap must not end: the picture would lack the colours not
  // traced yet.
  bool Full(uint32_t calls, uint32_t cap, bool batch_done, Clock::time_point now) {
    if (calls < cap) {
      if (!batch_done || (window_ == 0 ? now - start_ < kFirstWindow : calls < window_)) {
        return false;
      }
    }
    window_ = calls <= std::numeric_limits<uint32_t>::max() / 2 ? calls * 2 : calls;
    return true;
  }

 private:
  std::optional<uint64_t> generation_;
  uint32_t window_ = 0;  // 0: the first window of the generation, which ends by the clock
  Clock::time_point start_;
};

}  // namespace lumice

#endif  // LUMICE_CORE_XYZ_DRAIN_RAMP_HPP_
