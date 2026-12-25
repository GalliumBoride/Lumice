// The first device plane after a Reset is its own snapshot: RenderConsumer keeps it instead of
// adding it to the running sums (ConsumeOwned, sole_plane_). That is a shortcut past a clear, an
// addition and a narrowing, so the reference for it is the same consumer without it. Consume() only
// borrows a batch and can never keep its plane, which makes one consumer fed through Consume() and
// one through ConsumeOwned() the two arms of every case below. They must agree to the bit.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "config/render_config.hpp"
#include "config/sim_data.hpp"
#include "core/lamp_transmission.hpp"
#include "server/render.hpp"
#include "support/thread_budget.hpp"

namespace lumice {
namespace {

constexpr int kW = 16;
constexpr int kH = 8;
constexpr size_t kFloats = static_cast<size_t>(kW * kH) * 3u;

RenderConfig MakeConfig(LensParam::LensType lens) {
  RenderConfig cfg;
  cfg.id_ = 0;
  cfg.lens_.type_ = lens;
  cfg.lens_.fov_ = 60.0f;
  cfg.resolution_[0] = kW;
  cfg.resolution_[1] = kH;
  cfg.view_.el_ = 90.0f;
  cfg.visible_ = RenderConfig::kFull;
  cfg.ev_mode_ = RenderConfig::kAbsolute;
  return cfg;
}

// One drain window: a third of the plane lit, over ten decades, and direct light in a few pixels,
// one of which the plane leaves dark.
SimData MakeWindow(uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  SimData data;
  data.curr_wl_ = 550.0f;
  data.root_ray_count_ = 1000 + seed;
  data.emitted_energy_ = 1000.0f + 0.1f * static_cast<float>(seed);
  std::vector<float> plane(kFloats, 0.0f);
  for (float& v : plane) {
    if (u(rng) < 0.33f) {
      v = std::pow(10.0f, 10.0f * u(rng) - 6.0f);
    }
  }
  auto direct = std::make_shared<TransmissionPlanes>();
  for (const int pixel : { 3, 40, 77 }) {
    direct->image[pixel] = { 0.1 * u(rng), 7.0 * u(rng), 1.0e-9 * u(rng) };
  }
  std::fill_n(plane.begin() + 40 * 3, 3, 0.0f);
  direct->landed = 12.3 + u(rng);
  data.transmission_ = std::move(direct);
  data.xyz_pixel_data_.push_back(std::move(plane));
  data.xyz_landed_weight_.assign(1, 100.0f * u(rng));
  return data;
}

struct Picture {
  std::vector<uint32_t> bits;
  float intensity = 0.0f;
  float emitted = 0.0f;
  int lit = 0;
  bool operator==(const Picture& o) const {
    return bits == o.bits && intensity == o.intensity && emitted == o.emitted && lit == o.lit;
  }
};

Picture TakePicture(RenderConsumer& rc) {
  rc.PrepareSnapshot();
  rc.CountEffectivePixels();
  const RawXyzResult raw = rc.GetRawXyzResult();
  Picture out{ std::vector<uint32_t>(kFloats), raw.snapshot_intensity_, raw.snapshot_emitted_energy_,
               raw.effective_pixels_ };
  std::memcpy(out.bits.data(), raw.xyz_buffer_, kFloats * sizeof(float));
  return out;
}

class RenderConsumerSolePlane : public ::testing::Test {
 protected:
  // Feeds one window to both arms; returns whether the second one kept the plane.
  bool Feed(uint32_t seed) {
    SimData window = MakeWindow(seed);
    lent.Consume(window);
    owned.ConsumeOwned(window);
    return window.xyz_pixel_data_[0].empty();
  }

  RenderConfig cfg = MakeConfig(LensParam::kLinear);
  RenderConsumer lent{ cfg, lumice::test::kTestThreadBudget };
  RenderConsumer owned{ cfg, lumice::test::kTestThreadBudget };
};

TEST_F(RenderConsumerSolePlane, EveryWindowGivesTheSamePicture) {
  for (uint32_t run = 0; run < 3; ++run) {
    for (uint32_t k = 1; k <= 5; ++k) {
      EXPECT_EQ(Feed(100 * run + k), k == 1) << "only the first plane of a run is kept";
      const Picture want = TakePicture(lent);
      EXPECT_GT(want.lit, 0);
      EXPECT_TRUE(want == TakePicture(owned)) << "run " << run << ", window " << k;
      EXPECT_TRUE(want == TakePicture(owned)) << "a second look at the same light";
    }
    lent.Reset();
    owned.Reset();
  }
}

// A picture of nothing brings the sums up to date, so the plane after it is added like any other.
TEST_F(RenderConsumerSolePlane, APictureBeforeAnyLightIsBlack) {
  for (int run = 0; run < 2; ++run) {
    const Picture dark = TakePicture(owned);
    EXPECT_TRUE(dark == TakePicture(lent)) << "run " << run;
    EXPECT_EQ(dark.bits, std::vector<uint32_t>(kFloats, 0u)) << "run " << run;
    EXPECT_FALSE(Feed(7));
    EXPECT_TRUE(TakePicture(lent) == TakePicture(owned)) << "run " << run;
    lent.Reset();
    owned.Reset();
  }
}

// The kept plane is shared with whoever holds the picture made from it, so the windows that follow
// must read it and never write it.
TEST_F(RenderConsumerSolePlane, AHeldPictureDoesNotChange) {
  ASSERT_TRUE(Feed(1));
  owned.PrepareSnapshot();
  const std::shared_ptr<const float[]> held = owned.SnapshotXyzStorage();
  const std::vector<float> before(held.get(), held.get() + kFloats);
  Feed(2);
  owned.PrepareSnapshot();
  EXPECT_NE(owned.SnapshotXyzStorage(), held);
  owned.Reset();
  Feed(3);
  EXPECT_EQ(0, std::memcmp(held.get(), before.data(), kFloats * sizeof(float)));
}

// Light that arrives as rays goes into the sums directly, so it has to find the kept plane there.
TEST_F(RenderConsumerSolePlane, RaysAfterAPlaneAddToIt) {
  ASSERT_TRUE(Feed(1));
  SimData rays;
  rays.curr_wl_ = 550.0f;
  rays.root_ray_count_ = 1;
  rays.emitted_energy_ = 1.0f;
  rays.outgoing_d_ = { 0.0f, 0.0f, -1.0f };
  rays.outgoing_w_ = { 0.5f };
  lent.Consume(rays);
  owned.ConsumeOwned(rays);
  const Picture want = TakePicture(lent);
  EXPECT_TRUE(want == TakePicture(owned));
}

// With a far side to subtract the picture is not the plane, so the plane must not stand for it.
TEST(RenderConsumerSolePlaneGlobe, AFarSideKeepsTheSums) {
  RenderConfig cfg = MakeConfig(LensParam::kGlobe);
  cfg.visible_ = RenderConfig::kUpper;
  cfg.globe_back_fade_ = 0.8f;
  RenderConsumer rc(cfg, lumice::test::kTestThreadBudget);
  SimData window = MakeWindow(1);
  rc.ConsumeOwned(window);
  EXPECT_EQ(window.xyz_pixel_data_[0].size(), kFloats);
}

}  // namespace
}  // namespace lumice
