// The drain-window schedule behind the first GPU picture after a commit. The schedule is a function
// of the call count and of the times handed to it, so a made-up clock spells the windows out.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <vector>

#include "core/xyz_drain_ramp.hpp"

namespace lumice {
namespace {

using std::chrono::microseconds;

// The windows of a run of `calls` backend calls of `call_time` each, `per_batch` of them to a batch.
std::vector<uint32_t> Windows(XyzDrainRamp& ramp, uint64_t generation, uint32_t cap, uint32_t calls,
                              microseconds call_time, uint32_t per_batch = 1) {
  std::vector<uint32_t> windows;
  XyzDrainRamp::Clock::time_point now{ std::chrono::hours(1) };
  uint32_t in_window = 0;
  for (uint32_t i = 1; i <= calls; ++i) {
    ramp.Begin(generation, now);
    now += call_time;
    if (ramp.Full(++in_window, cap, i % per_batch == 0, now)) {
      windows.push_back(in_window);
      in_window = 0;
    }
  }
  return windows;
}

using Expected = std::vector<uint32_t>;

TEST(XyzDrainRamp, TheFirstWindowEndsByTheClockAndTheRestDouble) {
  XyzDrainRamp ramp;
  EXPECT_EQ(Windows(ramp, 1, 64, 180, microseconds(2500)), (Expected{ 10, 20, 40, 64 })) << "a quick scene";
  EXPECT_EQ(Windows(ramp, 2, 64, 191, microseconds(40000)), (Expected{ 1, 2, 4, 8, 16, 32, 64, 64 }))
      << "one batch of a slow scene is worth showing";
}

TEST(XyzDrainRamp, EveryGenerationStartsOver) {
  XyzDrainRamp ramp;
  Windows(ramp, 1, 64, 191, microseconds(2500));
  EXPECT_EQ(Windows(ramp, 2, 64, 30, microseconds(2500)), (Expected{ 10, 20 }));
  EXPECT_EQ(Windows(ramp, 0, 64, 30, microseconds(2500)), (Expected{ 10, 20 }));
}

TEST(XyzDrainRamp, NoWindowIsLongerThanTheCap) {
  XyzDrainRamp ramp;
  EXPECT_EQ(Windows(ramp, 1, 5, 15, microseconds(1000)), (Expected{ 5, 5, 5 })) << "reached before the clock";
  EXPECT_EQ(Windows(ramp, 2, 5, 17, microseconds(40000)), (Expected{ 1, 2, 4, 5, 5 }));
  EXPECT_EQ(Windows(ramp, 3, 1, 4, microseconds(1000)), (Expected{ 1, 1, 1, 1 }));
}

// Each wavelength of a discrete spectrum is a call of its own. A window that ended after the first
// one would show a picture in a single colour.
TEST(XyzDrainRamp, AShortWindowHoldsWholeBatches) {
  XyzDrainRamp ramp;
  EXPECT_EQ(Windows(ramp, 1, 64, 54, microseconds(40000), 9), (Expected{ 9, 18 })) << "27 calls are not enough for 36";
  EXPECT_EQ(Windows(ramp, 2, 64, 21, microseconds(5000), 3), (Expected{ 6, 12 }));
  EXPECT_EQ(Windows(ramp, 3, 4, 12, microseconds(1000), 9), (Expected{ 4, 4, 4 })) << "the cap is not a short window";
}

}  // namespace
}  // namespace lumice
