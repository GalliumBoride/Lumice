#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "config/filter_config.hpp"
#include "config/proj_config.hpp"
#include "core/backend/wl_pool.hpp"
#include "core/crystal.hpp"
#include "core/device_filter_desc.hpp"
#include "core/lamp_aperture.hpp"
#include "core/lamp_transmission.hpp"
#include "core/math.hpp"
#include "core/shared/divergent_shared.h"
#include "core/shared/lamp_aperture_shared.h"

namespace lumice {
namespace {
namespace ap = aperture;
namespace dv = divergent;

constexpr double kPi = 3.14159265358979323846;
constexpr uint8_t kPbd = sym::kSymP | sym::kSymB | sym::kSymD;

struct Vec {
  double x, y, z;
};
Vec operator*(double s, const Vec& a) {
  return { s * a.x, s * a.y, s * a.z };
}
Vec operator+(const Vec& a, const Vec& b) {
  return { a.x + b.x, a.y + b.y, a.z + b.z };
}
double Dot(const Vec& a, const Vec& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
Vec Cross(const Vec& a, const Vec& b) {
  return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
Vec Unit(const Vec& a) {
  return 1 / std::sqrt(Dot(a, a)) * a;
}

struct Scene {
  Crystal crystal;
  CrystalParam param;
  AxisDistribution axis{};
  FilterConfig filter{};
  std::shared_ptr<const ap::Plan> plan;

  Scene(std::vector<IdType> path, uint8_t symmetry, float height = 1, bool pyramid = false)
      : crystal(MakeCrystal(height, pyramid)) {
    if (pyramid) {
      param = PyramidCrystalParam{};
    } else {
      PrismCrystalParam prism{};
      prism.h_ = { DistributionType::kNoRandom, height, 0 };
      param = prism;
    }
    axis.azimuth_dist = { DistributionType::kUniform, 0, 360 };
    axis.roll_dist = axis.azimuth_dist;
    axis.latitude_dist = { DistributionType::kGaussian, 0, 1 };
    filter.symmetry_ = symmetry;
    filter.param_ = SimpleFilterParam{ RaypathFilterParam{ std::move(path) } };
  }

  static Crystal MakeCrystal(float height, bool pyramid) {
    if (!pyramid) {
      return Crystal::CreatePrism(height);
    }
    constexpr float kDistances[6] = { 1, 1.1f, .88f, 1, 1.05f, .96f };
    return Crystal::CreatePyramid(28, 33, .55f, .45f, .45f, kDistances);
  }

  const char* Build(uint32_t straight = 0, size_t populations = 1) {
    TransmissionPlan integrated;
    integrated.mask = straight;
    const auto made = MakeLampAperture(param, crystal, filter, detail::BuildDeviceFilterDesc(filter, crystal, axis),
                                       integrated, populations);
    plan = made.plan;
    return made.reason;
  }
  std::vector<std::vector<IdType>> Sequences() const {
    return LampFaceSequences(crystal, filter, detail::BuildDeviceFilterDesc(filter, crystal, axis));
  }
  std::vector<IdType> Labels(uint32_t word) const {
    std::vector<IdType> labels;
    for (; word; word = ap::RestOfSequence(word)) {
      labels.push_back(crystal.GetFn(static_cast<IdType>(ap::FirstPolygon(word))));
    }
    return labels;
  }
};

// Independent double-precision trace over the crystal's planes. Returns the
// Fresnel product, which is zero under total reflection at the exit, or a
// negative value once the ray leaves the sequence.
double Follow(const Crystal& crystal, uint32_t word, double n, const Vec& incident, Vec p) {
  const float* normals = crystal.GetPolygonFaceNormal();
  const float* distances = crystal.GetPolygonFaceDist();
  const auto normal = [&](uint32_t i) { return Unit({ normals[3 * i], normals[3 * i + 1], normals[3 * i + 2] }); };
  uint32_t face = ap::FirstPolygon(word);
  const Vec entry = normal(face);
  const double ci = -Dot(incident, entry);
  if (ci <= 0) {
    return -1;
  }
  const double ct = std::sqrt(1 - (1 - ci * ci) / (n * n));
  const double es = (ci - n * ct) / (ci + n * ct), ep = (n * ci - ct) / (n * ci + ct);
  double power = 1 - .5 * (es * es + ep * ep);
  Vec d = 1 / n * incident + (ci / n - ct) * entry;
  for (word = ap::RestOfSequence(word); word; word = ap::RestOfSequence(word)) {
    double nearest = std::numeric_limits<double>::infinity();
    uint32_t hit = 0xffffffffu;
    for (uint32_t i = 0; i < crystal.PolygonFaceCount(); ++i) {
      const double along = Dot(d, normal(i));
      if (i != face && along > 1e-12) {
        const double t = -(Dot(p, normal(i)) + distances[i]) / along;
        if (t < nearest) {
          nearest = t;
          hit = i;
        }
      }
    }
    if (hit != ap::FirstPolygon(word)) {
      return -1;
    }
    face = hit;
    p = p + nearest * d;
    const double c = Dot(d, normal(face)), out2 = 1 - n * n * (1 - c * c);
    double r = 1;
    if (out2 > 0) {
      const double out = std::sqrt(out2);
      const double s = (n * c - out) / (n * c + out), q = (c - n * out) / (c + n * out);
      r = .5 * (s * s + q * q);
    }
    if (!ap::RestOfSequence(word)) {
      return power * (1 - r);
    }
    power *= r;
    d = d + (-2 * c) * normal(face);
  }
  return -1;
}

struct Mean {
  double sum = 0, squares = 0;
  size_t count = 0;
  void Add(double x) {
    sum += x;
    squares += x * x;
    ++count;
  }
  double Value() const { return sum / count; }
  double Error() const { return std::sqrt((squares / count - Value() * Value()) / count); }
};

Vec ToVec(const dv::Vec3& a) {
  return { a.x, a.y, a.z };
}

// The estimate the aperture replaces: a point uniform on the entry face and a
// direction uniform in the projected hemisphere, traced without any plan.
Mean PlainEstimate(const Scene& s, double n, uint32_t draws) {
  Mean mean;
  double surface = 0;
  std::vector<double> areas;
  std::vector<std::vector<Vec>> corners;
  const auto& geom = s.crystal.CfGeom();
  for (int slot = 0; slot < geom.face_cnt; ++slot) {
    if (!geom.face_present[slot]) {
      continue;
    }
    const int count = geom.face_vtx_cnt[slot];
    auto& face = corners.emplace_back();
    for (int k = 0; k < count; ++k) {
      const float* v = geom.face_vtx + 3 * (slot * kCrystalGeomMaxVtxPerFace + k);
      face.push_back({ v[0], v[1], v[2] });
    }
    Vec twice{ 0, 0, 0 };
    for (int k = 2; k < count; ++k) {
      twice = twice + Cross(face[k - 1] + -1 * face[0], face[k] + -1 * face[0]);
    }
    areas.push_back(.5 * std::sqrt(Dot(twice, twice)));
    surface += areas.back();
  }
  for (uint32_t i = 0; i < draws; ++i) {
    lm_pcg::PcgStream rng{ 911, i, 0 };
    double value = 0;
    for (uint32_t j = 0; j < s.plan->count; ++j) {
      const auto word = s.plan->sequences[j].word;
      const auto& face = corners[ap::FirstPolygon(word)];
      // Uniform over the face: pick a triangle of the fan by its area.
      double pick = dv::OpenUniform(rng) * areas[ap::FirstPolygon(word)];
      size_t k = 2;
      for (;; ++k) {
        const Vec twice = Cross(face[k - 1] + -1 * face[0], face[k] + -1 * face[0]);
        pick -= .5 * std::sqrt(Dot(twice, twice));
        if (pick <= 0 || k + 1 == face.size()) {
          break;
        }
      }
      const double a = std::sqrt(dv::OpenUniform(rng)), b = dv::OpenUniform(rng);
      const Vec point = (1 - a) * face[0] + (a * (1 - b)) * face[k - 1] + (a * b) * face[k];
      const float* m = s.crystal.GetPolygonFaceNormal() + 3 * ap::FirstPolygon(word);
      const Vec normal = Unit({ m[0], m[1], m[2] });
      const Vec tangent = Unit(Cross(std::abs(normal.z) < .9 ? Vec{ 0, 0, 1 } : Vec{ 1, 0, 0 }, normal));
      const double r = std::sqrt(dv::OpenUniform(rng)), phi = 2 * kPi * dv::OpenUniform(rng);
      const Vec direction =
          (r * std::cos(phi)) * tangent + (r * std::sin(phi)) * Cross(normal, tangent) + -std::sqrt(1 - r * r) * normal;
      // |cos| dOmega integrates to pi, over 4*pi directions and S/2.
      value +=
          areas[ap::FirstPolygon(word)] * std::max(0., Follow(s.crystal, word, n, direction, point)) / (2 * surface);
    }
    mean.Add(value);
  }
  return mean;
}

TEST(LampAperture, SequenceWordsRoundTrip) {
  EXPECT_EQ(ap::FirstPolygon(0), 0xffffffffu);
  uint32_t word = 0;
  const std::array<uint32_t, ap::kMaxHits> polygons{ 19, 0, 7, 19, 1, 0, 19 };
  for (auto it = polygons.rbegin(); it != polygons.rend(); ++it) {
    word = word * ap::kRadix + *it + 1;
  }
  for (const auto polygon : polygons) {
    EXPECT_EQ(ap::FirstPolygon(word), polygon);
    word = ap::RestOfSequence(word);
  }
  EXPECT_EQ(word, 0u);
}

// The solver places corners to about 2e-5, so an edge about that long can point
// anywhere. It must not cut into its own face. Here one of face 15 did, and took
// half of the face away.
TEST(LampAperture, NoEdgeCutsItsOwnFace) {
  constexpr float kUneven[6] = { 1.03471506f, 1.04001737f, 1.09604585f, 1.01784492f, .957518935f, .827741325f };
  const auto crystal = Crystal::CreatePyramid(28, 28, 1, .2f, 1, kUneven);
  ap::Face faces[ap::kMaxFaces];
  float half_surface = 0;
  ASSERT_TRUE(FillLampFaces(crystal, faces, half_surface));
  double worst = 0;
  for (uint32_t i = 0; i < crystal.PolygonFaceCount(); ++i) {
    const auto& face = faces[i];
    for (uint32_t k = 0; k < face.count; ++k) {
      const auto corner = ap::AddScaled(ap::AddScaled(face.center, face.tangent, face.corners[k].x), face.up,  //
                                        face.corners[k].y);
      for (uint32_t e = 0; e < face.count; ++e) {
        worst = std::max<double>(worst, dv::Dot(face.edges[e].outward, corner) - face.edges[e].offset);
      }
    }
  }
  EXPECT_LT(worst, 1e-6);
}

// The solver drops a face of some irregular pyramids and says so in the log.
// What is left does not close, and the trace runs on through the hole.
TEST(LampAperture, RefusesACrystalWithAHole) {
  constexpr float kUneven[6] = { 1.34f, .61f, 1.01f, 1.21f, .89f, 1.14f };
  ap::Face faces[ap::kMaxFaces];
  float half_surface = 0;
  EXPECT_FALSE(FillLampFaces(Crystal::CreatePyramid(28, 28, .51f, .08f, .92f, kUneven), faces, half_surface));
}

// One root stands for its whole entry polygon. Its weight has to give the same
// transmitted light as uniform entry points traced one by one.
TEST(LampAperture, DrawMatchesUniformEntryPoints) {
  struct Case {
    std::vector<IdType> path;
    uint8_t symmetry;
    float height;
    bool pyramid;
    uint32_t plain_draws;
  };
  for (const auto& c :
       { Case{ { 3, 5 }, kPbd, 1, false, 100000 }, Case{ { 3, 5 }, sym::kSymNone, .02f, false, 1500000 },
         Case{ { 1, 3 }, kPbd, 1, false, 100000 }, Case{ { 3, 1, 6 }, kPbd, 6, false, 100000 },
         Case{ { 3, 5, 1, 8 }, kPbd, 1, false, 100000 }, Case{ { 13, 5, 2 }, 0, 1, true, 1500000 } }) {
    SCOPED_TRACE(testing::PrintToString(c.path) + " height " + std::to_string(c.height));
    Scene s(c.path, c.symmetry, c.height, c.pyramid);
    if (const auto* reason = s.Build()) {
      ADD_FAILURE() << reason;
      continue;
    }
    for (const float n : { 1.3075f, 1.3185f }) {
      Mean drawn;
      double strays = 0;
      for (uint32_t i = 0; i < 100000; ++i) {
        lm_pcg::PcgStream rng{ 1387, i, 0 };
        const auto root = ap::Sample(*s.plan, n, rng);
        const double power = root.word ? Follow(s.crystal, root.word, n, ToVec(root.direction), ToVec(root.point)) : 0;
        strays += power < 0 ? root.factor : 0;
        drawn.Add(root.factor * std::max(0., power));
      }
      const auto plain = PlainEstimate(s, n, c.plain_draws);
      const double error = std::hypot(drawn.Error(), plain.Error());
      EXPECT_LT(error, .03 * plain.Value());  // The comparison below must mean something.
      EXPECT_NEAR(drawn.Value(), plain.Value(), 4.5 * error);
      EXPECT_LT(strays / drawn.count, 1e-3 * drawn.Value());
    }
  }
}

// The 32^3 midpoint count of test/support/lamp_31582_oracle.py is geometry
// only, so take the Fresnel product out of the weight.
TEST(LampAperture, RarePathMatchesIndependentGeometryCount) {
  Scene s({ 3, 1, 5, 8, 2 }, kPbd);
  ASSERT_EQ(s.Build(), nullptr);
  EXPECT_EQ(s.plan->count, 24u);
  Mean area;
  for (uint32_t i = 0; i < 131072; ++i) {
    lm_pcg::PcgStream rng{ 1387, i, 0 };
    const float n = s.crystal.GetRefractiveIndex(380.f + (i % 64 + .5f) * 6.25f);
    const auto root = ap::Sample(*s.plan, n, rng);
    if (!root.word) {
      area.Add(0);
      continue;
    }
    const auto& d = root.direction;
    const double apothem = std::sqrt(3.) / 4;
    double projected = 1.5 * apothem * std::abs(d.z);
    for (int k = 0; k < 6; ++k) {
      const double phi = k * kPi / 3;
      projected += .5 * std::max(0., -std::cos(phi) * d.x - std::sin(phi) * d.y);
    }
    const bool follows = Follow(s.crystal, root.word, n, ToVec(d), ToVec(root.point)) > 0;
    area.Add(follows ? root.factor * 1.5 * (1 + apothem) / projected : 0);
  }
  EXPECT_NEAR(area.Value() * 2e8, 402.55, 402.55 * .02 + 4 * area.Error() * 2e8);
}

TEST(LampAperture, TablesLeaveNoDirectionOut) {
  Scene s({ 4, 1, 2 }, kPbd);
  ASSERT_EQ(s.Build(), nullptr);
  EXPECT_EQ(s.plan->cdf[0], 0u);
  EXPECT_EQ(s.plan->cdf[s.plan->count], lm_pcg::kUniformCount);
  for (uint32_t i = 0; i < s.plan->count; ++i) {
    EXPECT_LT(s.plan->cdf[i], s.plan->cdf[i + 1]);
    const auto& guide = s.plan->sequences[i].guide;
    EXPECT_EQ(guide.cdf[0], 0u);
    EXPECT_EQ(guide.cdf[ap::kCells], lm_pcg::kUniformCount);
    EXPECT_EQ(std::adjacent_find(std::begin(guide.cdf), std::end(guide.cdf), std::greater_equal<>()),
              std::end(guide.cdf));
    for (uint32_t k = 0; k < ap::kIndices; ++k) {
      EXPECT_LT(guide.u[k].lo, guide.u[k].hi);
      EXPECT_LT(guide.v[k].lo, guide.v[k].hi);
      EXPECT_GE(guide.u[k].lo, 0);
      EXPECT_LE(guide.u[k].hi, 1);
      EXPECT_GE(guide.v[k].lo, 0);
      EXPECT_LE(guide.v[k].hi, 1);
    }
  }
  EXPECT_LT(LampApertureBytes(*s.plan), sizeof(ap::Plan));
}

std::pair<IdType, SimpleFilterParam> Raypath(IdType id, std::vector<IdType> path) {
  return { id, RaypathFilterParam{ std::move(path) } };
}

// The tables are kept between runs, so they must follow what they depend on.
TEST(LampAperture, ReusedTablesFollowCrystalAndPath) {
  Scene s({ 3, 5 }, kPbd);
  ASSERT_EQ(s.Build(), nullptr);
  Scene thin({ 3, 5 }, kPbd, .1f), longer({ 3, 5, 1, 8 }, kPbd), again({ 3, 5 }, kPbd);
  const auto same = [&](const Scene& other) {
    const auto &a = s.plan->sequences[0].guide, &b = other.plan->sequences[0].guide;
    return std::equal(std::begin(a.cdf), std::end(a.cdf), std::begin(b.cdf));
  };
  ASSERT_EQ(again.Build(), nullptr);
  EXPECT_TRUE(same(again));
  ASSERT_EQ(thin.Build(), nullptr);
  EXPECT_FALSE(same(thin));
  ASSERT_EQ(longer.Build(), nullptr);
  EXPECT_FALSE(same(longer));
  ASSERT_EQ(again.Build(), nullptr);
  EXPECT_TRUE(same(again));
  EXPECT_EQ(again.plan->count, s.plan->count);
}

// A layer of many crystals comes round to each of them once per run. All of
// their tables have to be there still, also while one crystal keeps changing.
TEST(LampAperture, ALayerKeepsTheTablesOfAllItsCrystals) {
  constexpr size_t kPopulations = 12;
  std::vector<Scene> layer;
  for (size_t i = 0; i < kPopulations; ++i) {
    layer.emplace_back(std::vector<IdType>{ 3, 5 }, sym::kSymNone, 1 + .125f * static_cast<float>(i));
  }
  std::vector<std::shared_ptr<const ap::Plan>> first;
  for (auto& s : layer) {
    EXPECT_EQ(s.Build(0, kPopulations), nullptr);
    first.push_back(s.plan);
  }
  for (int run = 1; run < 4; ++run) {
    layer[5] = Scene({ 3, 5 }, sym::kSymNone, .5f * static_cast<float>(run));
    int rebuilt = 0;
    for (size_t i = 0; i < kPopulations; ++i) {
      EXPECT_EQ(layer[i].Build(0, kPopulations), nullptr);
      rebuilt += layer[i].plan != first[i] ? 1 : 0;
    }
    EXPECT_EQ(rebuilt, 1) << "run " << run;
  }
}

TEST(LampAperture, CompoundFiltersListEachSequenceOnce) {
  Scene s({ 3, 5 }, sym::kSymNone);
  using Paths = std::vector<std::vector<IdType>>;
  s.filter.param_ =
      ComplexFilterParam{ { { Raypath(1, { 3, 5 }) }, { Raypath(2, { 3, 5, 1, 8 }) }, { Raypath(3, { 3, 5 }) } } };
  EXPECT_EQ(s.Sequences(), (Paths{ { 3, 5 }, { 3, 5, 1, 8 } }));
  ASSERT_EQ(s.Build(), nullptr);
  EXPECT_EQ(s.plan->count, 2u);

  // A raypath bounds its clause whatever else the clause asks for.
  const std::pair<IdType, SimpleFilterParam> heading{ 4, DirectionFilterParam{} };
  s.filter.param_ = ComplexFilterParam{ { { heading, Raypath(1, { 3, 5 }) } } };
  EXPECT_EQ(s.Sequences(), (Paths{ { 3, 5 } }));
  s.filter.param_ = ComplexFilterParam{ { { Raypath(1, { 3, 5 }) }, { heading } } };
  EXPECT_TRUE(s.Sequences().empty());
  EXPECT_NE(s.Build(), nullptr);
  EXPECT_EQ(s.plan, nullptr);
}

TEST(LampAperture, LeavesOutTheSequencesIntegratedElsewhere) {
  Scene s({ 3, 6 }, sym::kSymNone);
  const auto straight = dv::LampExitBit(2, 3, 6, 0);
  s.filter.param_ = ComplexFilterParam{ { { Raypath(1, { 3, 6 }) }, { Raypath(2, { 3, 5 }) } } };
  ASSERT_EQ(s.Build(), nullptr);
  EXPECT_EQ(s.plan->count, 2u);
  ASSERT_EQ(s.Build(straight), nullptr);
  ASSERT_EQ(s.plan->count, 1u);
  EXPECT_EQ(s.Labels(s.plan->sequences[0].word), (std::vector<IdType>{ 3, 5 }));
  // Something still has to be traced when nothing is left.
  s.filter.param_ = SimpleFilterParam{ RaypathFilterParam{ { 3, 6 } } };
  ASSERT_EQ(s.Build(straight), nullptr);
  EXPECT_EQ(s.plan->count, 1u);
}

// Averaged over all orientations, the light straight through a crystal is what
// uniform incident rays carry along the sequences of two parallel faces.
TEST(LampAperture, ParallelFacesOfAPyramidMatchAnIndependentTrace) {
  constexpr float kDistances[6] = { 1, 1.1f, .88f, 1, 1.05f, .96f };
  Scene s({ 3, 6 }, kPbd);
  PyramidCrystalParam pyramid{};
  s.param = pyramid;
  s.crystal = Crystal::CreatePyramid(28, 28, .5f, .7f, .4f, kDistances);
  s.filter.param_ =
      ComplexFilterParam{ { { Raypath(1, { 3, 6 }) }, { Raypath(2, { 1, 2 }) }, { Raypath(3, { 13, 26 }) } } };
  ASSERT_EQ(s.Build(), nullptr);
  ASSERT_EQ(s.plan->count, 20u);
  constexpr double kIndex = 1.31;
  const auto traced = PlainEstimate(s, kIndex, 400000);

  SceneConfig scene{};
  scene.max_hits_ = 8;
  auto& lamp = scene.light_source_.lamp_.emplace();
  lamp.distance_ = 20;
  lamp.altitude_ = 12;
  auto& setting = scene.ms_.emplace_back().setting_.emplace_back();
  setting.crystal_proportion_ = 1;
  setting.crystal_.param_ = s.param;
  setting.crystal_.axis_.azimuth_dist = setting.crystal_.axis_.roll_dist = { DistributionType::kUniform, 0, 360 };
  setting.crystal_.axis_.latitude_dist = { DistributionType::kUniform, 90, 360 };
  const auto filter = detail::BuildDeviceFilterDesc(FilterConfig{}, s.crystal, setting.crystal_.axis_);
  const std::vector<WlEntry> pool{ { static_cast<float>(kIndex), 1, 0, 0, 0 } };
  constexpr size_t kRoots = size_t{ 1 } << 26;
  const auto plan = PlanTransmission(scene, s.crystal, filter, pool, kRoots, LampEntry{});
  EXPECT_EQ(plan.mask, 255u);
  EXPECT_EQ(plan.pyramid_mask, 0xfffu);
  std::optional<RandomNumberGenerator> stream;
  Mean mean;
  const auto samples = SampleTransmission(scene, plan, pool, 42, stream);
  for (size_t i = 0; i < plan.TotalAttempts(); ++i) {
    // Every point of the segment sees the same crystals: one over its length.
    mean.Add(i < samples.size() ? samples[i].weight * plan.TotalAttempts() / kRoots * lamp.distance_ : 0);
  }
  EXPECT_NEAR(mean.Value(), traced.Value(), 4 * std::hypot(mean.Error(), traced.Error()));
  EXPECT_LT(mean.Error() + traced.Error(), .01 * traced.Value());

  const auto sole = PlanTransmission(scene, s.crystal, filter, pool, kRoots);
  EXPECT_EQ(sole.mask, 255u);
  EXPECT_EQ(sole.pyramid_mask, 0u);

  // Two different wedge angles leave no parallel pyramidal faces.
  const auto skew = Crystal::CreatePyramid(28, 33, .5f, .7f, .4f, kDistances);
  const auto other = PlanTransmission(scene, skew, filter, pool, kRoots, LampEntry{});
  EXPECT_EQ(other.mask, 255u);
  EXPECT_EQ(other.pyramid_mask, 0u);
}

TEST(LampAperture, UnsupportedDispatchGivesNoPlan) {
  Scene s({ 3, 5 }, kPbd);
  const auto reject = [&] {
    EXPECT_NE(s.Build(), nullptr);
    EXPECT_EQ(s.plan, nullptr);
  };
  ASSERT_EQ(s.Build(), nullptr);
  ASSERT_NE(s.plan, nullptr);
  s.filter.action_ = FilterConfig::kFilterOut;
  reject();
  s.filter.action_ = FilterConfig::kFilterIn;
  for (const auto& param :
       { SimpleFilterParam{ NoneFilterParam{} }, SimpleFilterParam{ EntryExitFilterParam{ 3, 5, 2, 8 } },
         SimpleFilterParam{ RaypathFilterParam{ { 3 } } },
         SimpleFilterParam{ RaypathFilterParam{ { 3, 5, 7, 3, 5, 7, 3, 5 } } } }) {
    s.filter.param_ = param;
    reject();
  }
  s.filter.param_ = SimpleFilterParam{ RaypathFilterParam{ { 3, 5 } } };
  std::get<PrismCrystalParam>(s.param).h_ = { DistributionType::kUniform, 1, .5f };
  reject();
}

}  // namespace
}  // namespace lumice
