#include <gtest/gtest.h>

#include <vector>

#include "core/plane_pool.hpp"

namespace lumice {
namespace {

TEST(PlanePool, HandsTheSamePlaneOutAgain) {
  PlanePool pool;
  std::vector<float> plane = pool.Take(12);
  ASSERT_EQ(plane.size(), 12u);
  const float* const memory = plane.data();
  pool.Give(std::move(plane));
  EXPECT_EQ(pool.FreeCountForTest(), 1u);
  EXPECT_EQ(pool.Take(12).data(), memory);
  EXPECT_EQ(pool.FreeCountForTest(), 0u);
}

TEST(PlanePool, OnlyTheRightSizeFits) {
  PlanePool pool;
  pool.Give(std::vector<float>(12));
  EXPECT_EQ(pool.Take(24).size(), 24u);
  EXPECT_EQ(pool.FreeCountForTest(), 1u);
  pool.Give({});  // a plane somebody kept
  EXPECT_EQ(pool.FreeCountForTest(), 1u);
}

// A resolution that is no longer drawn must not keep its planes for good.
TEST(PlanePool, UnusedSizesMakeRoom) {
  PlanePool pool;
  for (int i = 0; i < 10; ++i) {
    pool.Give(std::vector<float>(12));
  }
  const size_t kept = pool.FreeCountForTest();
  EXPECT_LT(kept, 10u);
  for (size_t i = 0; i < kept; ++i) {
    pool.Give(std::vector<float>(24));
  }
  EXPECT_EQ(pool.FreeCountForTest(), kept);
  for (size_t i = 0; i < kept; ++i) {
    pool.Take(24);
  }
  EXPECT_EQ(pool.FreeCountForTest(), 0u) << "a plane of the old size is still held";
}

}  // namespace
}  // namespace lumice
