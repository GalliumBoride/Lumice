#ifndef LUMICE_CORE_XYZ_DRAIN_RAMP_HPP_
#define LUMICE_CORE_XYZ_DRAIN_RAMP_HPP_

#include <algorithm>
#include <cstdint>

namespace lumice {

// Length of each device XYZ drain window, in batches. The first window of a
// generation is one batch long and each following one twice the last, up to
// the configured cap.
//
// A batch of a lamp scene with several crystals or a pyramid takes tens of
// milliseconds, so a first window at the full cap held back the first picture
// of every slider step by seconds, and the next step cancelled it before it
// landed. Once at the cap the cadence is the fixed one: a run pays
// log2(cap) extra readbacks in total. Counting batches rather than reading a
// clock keeps a fixed-seed run reproducible.
class XyzDrainRamp {
 public:
  // Whether a window of `calls` batches is full. Call once after each batch.
  bool Full(uint64_t generation, uint32_t calls, uint32_t cap) {
    if (generation != generation_) {
      generation_ = generation;
      window_ = 1;
    }
    if (calls < std::min(window_, cap)) {
      return false;
    }
    window_ = window_ < cap ? window_ * 2 : cap;
    return true;
  }

 private:
  uint64_t generation_ = 0;
  uint32_t window_ = 1;
};

}  // namespace lumice

#endif  // LUMICE_CORE_XYZ_DRAIN_RAMP_HPP_
