// The drain-window schedule behind the first GPU picture after a commit. The schedule is a pure
// function of the batch count, so the windows are spelled out rather than observed on a device.

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "core/xyz_drain_ramp.hpp"

namespace lumice {
namespace {

std::vector<uint32_t> Windows(XyzDrainRamp& ramp, uint64_t generation, uint32_t cap, uint32_t batches) {
  std::vector<uint32_t> windows;
  uint32_t calls = 0;
  for (uint32_t i = 0; i < batches; ++i) {
    if (ramp.Full(generation, ++calls, cap)) {
      windows.push_back(calls);
      calls = 0;
    }
  }
  return windows;
}

TEST(XyzDrainRamp, DoublesFromOneBatchUpToTheCap) {
  XyzDrainRamp ramp;
  EXPECT_EQ(Windows(ramp, 1, 64, 255), (std::vector<uint32_t>{ 1, 2, 4, 8, 16, 32, 64, 64, 64 }));
}

TEST(XyzDrainRamp, EveryGenerationStartsOver) {
  XyzDrainRamp ramp;
  Windows(ramp, 1, 64, 191);
  EXPECT_EQ(Windows(ramp, 2, 64, 7), (std::vector<uint32_t>{ 1, 2, 4 }));
}

TEST(XyzDrainRamp, NeverExceedsACapThatIsNotAPowerOfTwo) {
  XyzDrainRamp ramp;
  EXPECT_EQ(Windows(ramp, 1, 5, 22), (std::vector<uint32_t>{ 1, 2, 4, 5, 5, 5 }));
}

TEST(XyzDrainRamp, CapOneDrainsEveryBatch) {
  XyzDrainRamp ramp;
  EXPECT_EQ(Windows(ramp, 1, 1, 4), (std::vector<uint32_t>{ 1, 1, 1, 1 }));
}

}  // namespace
}  // namespace lumice
