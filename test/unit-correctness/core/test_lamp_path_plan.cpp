#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <vector>

#include "analytic/entry_measure.hpp"
#include "core/backend/wl_pool.hpp"
#include "core/filter_spec.hpp"
#include "core/lamp_aperture.hpp"
#include "core/lamp_aperture_shared.hpp"
#include "core/lamp_path_plan.hpp"
#include "core/optics.hpp"
#include "core/shared/filter_shared.h"

namespace lumice {
namespace {
namespace dv = divergent;
constexpr uint8_t kPbd = sym::kSymP | sym::kSymB | sym::kSymD;

struct Scene {
  Crystal crystal = Crystal::CreatePrism(1);
  PrismCrystalParam prism{};
  AxisDistribution axis{};
  FilterConfig filter{};
  std::vector<WlEntry> pool{ WlEntry{ 1.31f, 1, 1, 1, 1 } };
  dv::LampPlan plan{};

  explicit Scene(std::vector<IdType> path) {
    for (auto& d : prism.d_) {
      d.center = 1;
    }
    axis.azimuth_dist = { DistributionType::kUniform, 0, 360 };
    axis.roll_dist = axis.azimuth_dist;
    axis.latitude_dist = { DistributionType::kGaussian, 0, 1 };
    filter.symmetry_ = kPbd;
    filter.param_ = SimpleFilterParam{ RaypathFilterParam{ path } };
  }

  DeviceFilterDesc Descriptor() const { return detail::BuildDeviceFilterDesc(filter, crystal, axis); }
  const char* Build() { return MakeLampPlan(prism, crystal, Descriptor(), pool, 1, false, plan); }
};

// Enumerate actual polygon strings, not group actions. In particular D may be
// inactive, rotate the mirror axis, or stabilize a word already reached by P.
void CheckOrbit(Scene& s) {
  ASSERT_EQ(s.Build(), nullptr);
  const auto desc = s.Descriptor();
  const auto spec = FilterSpec::Create(s.filter, s.crystal, s.axis);
  const auto fn = detail::BuildDeviceGetFnBytes(s.crystal);
  std::set<uint32_t> expected, actual;
  for (uint32_t i = 0; i < s.plan.count; ++i) {
    actual.insert(s.plan.paths[i].polygons);
  }
  ASSERT_EQ(actual.size(), s.plan.count);
  const auto len = std::get<RaypathFilterParam>(std::get<SimpleFilterParam>(s.filter.param_)).raypath_.size();
  ASSERT_LE(len, dv::kLampMaxHits);
  for (uint32_t word = 0; word < (1u << (3 * len)); ++word) {
    uint32_t packed = 0;
    uint8_t poly[dv::kLampMaxHits]{};
    RaypathRecorder rec;
    rec.Clear();
    for (size_t i = 0; i < len; ++i) {
      poly[i] = (word >> (3 * i)) & 7u;
      packed |= (poly[i] + 1u) << (4 * i);
      rec << s.crystal.GetFn(poly[i]);
    }
    const bool accepted = spec->Check(RaySeg{}, rec);
    if (accepted != lm_filter::DeviceFilterCheck(desc, nullptr, nullptr, poly, static_cast<uint32_t>(len), fn.data(), 0,
                                                 nullptr, 0)) {
      ADD_FAILURE() << "CPU/device filter disagreement at " << packed;
      continue;
    }
    if (accepted) {
      expected.insert(packed);
    }
  }
  EXPECT_EQ(actual, expected);
}

TEST(LampPathPlan, LiteralOwnershipMatchesBothGates) {
  Scene column({ 3, 1, 5, 8, 2 });
  for (uint8_t mask = 0; mask <= kPbd; ++mask) {
    column.filter.symmetry_ = mask;
    CheckOrbit(column);
  }
  EXPECT_EQ(column.plan.count, 24u);
  column.axis.roll_dist = { DistributionType::kGaussian, 17, 1 };
  CheckOrbit(column);
  EXPECT_EQ(column.plan.count, 12u);
  column.axis.roll_dist.center = 30;
  CheckOrbit(column);
  Scene fixed({ 3, 1, 6 });
  CheckOrbit(fixed);
  EXPECT_EQ(fixed.plan.count, 12u);
}

// Follow the refracted child at entry, then the reflected child until
// transmission at the last face. The CPU finds the next face among ALL planes.
bool Follows(const Crystal& crystal, uint32_t word, float n, float* dir, float* point) {
  float outgoing[6], weights[2], pos[3], unit = 1;
  auto face = static_cast<IdType>((word & 15u) - 1);
  bool entering = true;
  while (word) {
    if (face + 1u != (word & 15u)) {
      return false;
    }
    word >>= 4;
    HitSurface(crystal, n, 1, float_bf_t(dir), float_bf_t(&unit), id_bf_t(&face), { outgoing, 3 * sizeof(float) },
               float_bf_t(weights));
    if (!word) {
      return weights[1] > 0;
    }
    std::copy_n(outgoing + (entering ? 3 : 0), 3, dir);
    entering = false;
    IdType next;
    Propagate(crystal, 1, 1, float_bf_t(dir), float_bf_t(point), float_bf_t(&unit), id_bf_t(&face), float_bf_t(pos),
              id_bf_t(&next));
    if (next == kInvalidId) {
      return false;
    }
    face = next;
    std::copy_n(pos, 3, point);
  }
  return false;
}

bool Contains(dv::LampRange range, float x) {
  return x >= range.lo && x <= range.hi;
}

void CheckSupport(const Scene& s, const dv::LampPath& path, float n) {
  analytic::CrystalShape shape;
  shape.height = 1;
  std::fill_n(shape.face_distance, 6, 1.0);
  analytic::FaceNormalTable normals;
  analytic::FacePolygonTable polygons;
  ASSERT_EQ(analytic::BuildFaceNormals(shape, &normals, &polygons), analytic::Status::kOk);
  std::vector<int> faces;
  for (auto word = path.polygons; word; word >>= 4) {
    faces.push_back(s.crystal.GetFn((word & 15u) - 1));
  }
  int slots[dv::kLampMaxHits];
  const int len = static_cast<int>(faces.size());
  ASSERT_EQ(analytic::ResolveFaceSequence(normals, faces.data(), len, slots), analytic::Status::kOk);
  analytic::Corridor corridor(normals, polygons, slots, len);
  const int entry = faces.front() - 3;
  const double nx = kHexFaceCos[entry], ny = kHexFaceSin[entry];
  ASSERT_FLOAT_EQ(path.nx, static_cast<float>(nx));
  ASSERT_FLOAT_EQ(path.ny, static_cast<float>(ny));
  int directions = 0, points = 0, integrated = 0;
  // Coarse air disk plus both signs of the rare side-to-basal band. Neither
  // grid is derived from the proposal, so shrinking it cannot hide the loss.
  for (int grid = 0; grid < (len == 5 ? 2 : 1); ++grid) {
    for (int i = -10; i < 10; ++i) {
      const float z = grid == 0 ? (i + 0.5f) / 10 : std::copysign(.834f + .004f * std::abs(i + .5f), i + .5f);
      for (int j = -10; j < 10; ++j) {
        const float t = grid == 0 ? (j + .5f) / 10 : std::copysign(.487f + .005f * std::abs(j + .5f), j + .5f);
        const double x2 = 1. - double(z) * z - double(t) * t;
        if (x2 <= 0) {
          continue;
        }
        const double x = -std::sqrt(x2);
        const double u[] = { x * nx - t * ny, x * ny + t * nx, z };
        const bool covered =
            Contains(dv::LampZRange(path, n), path.z_sign < 0 ? -z : z) && Contains(dv::LampTRange(path, n, z), t);
        if (corridor.OverlapMargin(u, n) > 0) {
          ++directions;
          if (!covered) {
            ADD_FAILURE() << "lost direction z=" << z << " t=" << t;
          }
        }
        const auto yr = dv::LampYRange(path, n, z, t);
        if (covered && yr.hi > yr.lo) {
          const auto measure = corridor.Evaluate(u, n);
          dv::LampVertex point{};
          const float area = dv::LampEntryArea(path, 1, n, z, t, point);
          if (area > 0 && measure.value > 0) {
            // Independent double-precision polygon walk in the plane normal
            // to the incident ray. Its area includes the entry cosine.
            ++integrated;
            EXPECT_NEAR(area * -x, measure.value, 2e-6);
            float dir[] = { float(u[0]), float(u[1]), z };
            float p[] = { float(dv::kLampApothem * nx - point.y * ny), float(dv::kLampApothem * ny + point.y * nx),
                          z < 0 ? -point.h : point.h };
            EXPECT_TRUE(Follows(s.crystal, path.polygons, n, dir, p));
          }
        }
        // Probe outside each proposed edge as well as across the full face.
        for (float y :
             { -.245f, -.225f, -.145f, -.041f, .041f, .145f, .225f, .245f, yr.lo - .00005f, yr.hi + .00005f }) {
          if (std::abs(y) >= dv::kLampHalfWidth) {
            continue;
          }
          const auto band = dv::LampHeightRange(path, 1, n, z, t, y);
          for (float h : { -.42f, -.16f, .08f, .29f, .47f }) {
            float dir[] = { float(u[0]), float(u[1]), z };
            float p[] = { float(dv::kLampApothem * nx - y * ny), float(dv::kLampApothem * ny + y * nx), h };
            if (Follows(s.crystal, path.polygons, n, dir, p)) {
              ++points;
              if (!covered || !Contains(yr, y) || !Contains(band, z < 0 ? -h : h)) {
                ADD_FAILURE() << "lost point " << z << ' ' << t << ' ' << y << ' ' << h;
              }
            }
          }
        }
      }
    }
  }
  EXPECT_GT(directions, 0);
  EXPECT_GT(points, 0);
  EXPECT_GT(integrated, 0);
}

TEST(LampPathPlan, ProposalContainsIndependentCorridorAndCpuHits) {
  for (const auto& path : std::vector<std::vector<IdType>>{
           { 3, 1, 5, 8, 2 }, { 3, 5 }, { 3, 1, 6 }, { 3, 5, 7, 1, 3, 5 }, { 3, 5, 7, 3, 5, 7, 3 } }) {
    Scene s(path);
    if (const auto* error = s.Build()) {
      ADD_FAILURE() << error;
      continue;
    }
    CheckOrbit(s);
    for (uint32_t i = 0; i < s.plan.count; ++i) {
      SCOPED_TRACE(s.plan.paths[i].polygons);
      for (float wl : { 410.f, 710.f }) {
        CheckSupport(s, s.plan.paths[i], s.crystal.GetRefractiveIndex(wl));
      }
    }
  }
}

void CheckIntegratedEntry(const Scene& s, const dv::LampPath& path, float n) {
  analytic::CrystalShape shape;
  shape.height = 1;
  std::fill_n(shape.face_distance, 6, 1.0);
  analytic::FaceNormalTable normals;
  analytic::FacePolygonTable polygons;
  ASSERT_EQ(analytic::BuildFaceNormals(shape, &normals, &polygons), analytic::Status::kOk);
  std::vector<int> faces;
  for (auto word = path.polygons; word; word >>= 4) {
    faces.push_back(s.crystal.GetFn((word & 15u) - 1));
  }
  const int count = static_cast<int>(faces.size());
  int slots[dv::kLampMaxHits];
  ASSERT_EQ(analytic::ResolveFaceSequence(normals, faces.data(), count, slots), analytic::Status::kOk);
  analytic::Corridor corridor(normals, polygons, slots, count);
  const double nx = kHexFaceCos[faces.front() - 3], ny = kHexFaceSin[faces.front() - 3];
  const auto zr = dv::LampZRange(path, n);
  int hits = 0;
  for (int i = 0; i < 48; ++i) {
    const float z = (zr.lo + (zr.hi - zr.lo) * (i + .5f) / 48) * (path.z_sign < 0 ? -1.f : 1.f);
    const auto tr = dv::LampTRange(path, n, z);
    if (tr.hi <= tr.lo) {
      continue;
    }
    for (int j = 0; j < 48; ++j) {
      const float t = tr.lo + (tr.hi - tr.lo) * (j + .5f) / 48;
      const double x = -std::sqrt(1. - double(z) * z - double(t) * t);
      const double u[] = { x * nx - t * ny, x * ny + t * nx, z };
      const auto measure = corridor.Evaluate(u, n);
      dv::LampVertex point{};
      const float area = dv::LampEntryArea(path, 1, n, z, t, point);
      if (area <= 0) {
        continue;  // The sampler explicitly falls back to point sampling here.
      }
      float dir[] = { float(u[0]), float(u[1]), z };
      float p[] = { float(dv::kLampApothem * nx - point.y * ny), float(dv::kLampApothem * ny + point.y * nx),
                    z < 0 ? -point.h : point.h };
      if (measure.status == analytic::EntryMeasureStatus::kExitCriticalAngle) {
        // A finite entrance polygon is possible even when the last face totally reflects.
        EXPECT_FALSE(Follows(s.crystal, path.polygons, n, dir, p));
        EXPECT_EQ(measure.value, 0);
        continue;
      }
      EXPECT_NEAR(area * -x, measure.value, 2e-6);
      if (measure.value < 2e-6) {
        continue;
      }
      ++hits;
      EXPECT_TRUE(Follows(s.crystal, path.polygons, n, dir, p));
    }
  }
  EXPECT_GT(hits, 0);
}

TEST(LampPathPlan, IntegratedEntryMatchesFiniteFacesForBasalAndSideExits) {
  for (const auto& path : std::vector<std::vector<IdType>>{ { 3, 5, 1, 8 }, { 4, 1, 2 }, { 3, 4, 5, 1 } }) {
    Scene s(path);
    if (const auto* error = s.Build()) {
      ADD_FAILURE() << error;
      continue;
    }
    EXPECT_GT(s.plan.count, 0u);
    for (uint32_t i = 0; i < s.plan.count; ++i) {
      SCOPED_TRACE(s.plan.paths[i].polygons);
      for (float wl : { 410.f, 710.f }) {
        CheckIntegratedEntry(s, s.plan.paths[i], s.crystal.GetRefractiveIndex(wl));
      }
    }
  }
}

void AddLampClause(ComplexFilterParam& filter, const std::vector<IdType>& path) {
  auto& clause = filter.filters_.emplace_back();
  clause.emplace_back(static_cast<IdType>(filter.filters_.size()), SimpleFilterParam{ RaypathFilterParam{ path } });
}

void CheckLampMemberTickets(const uint32_t* cdf, uint32_t count) {
  EXPECT_EQ(cdf[0], 0u);
  EXPECT_EQ(cdf[count], lm_pcg::kUniformCount);
  for (uint32_t i = 0; i < count; ++i) {
    EXPECT_GT(cdf[i + 1], cdf[i]);
    EXPECT_GE(cdf[i + 1] - cdf[i], lm_pcg::kUniformCount / (4 * count));
    EXPECT_EQ(dv::LampCdfIndex(cdf, count, cdf[i]), i);
    EXPECT_EQ(dv::LampCdfIndex(cdf, count, cdf[i + 1] - 1), i);
  }
}

TEST(LampPathPlan, CompoundKeepsProperPrefixesAndCountsDuplicatesOnce) {
  Scene s({ 3, 5 });
  s.filter.symmetry_ = 0;
  auto& compound = s.filter.param_.emplace<ComplexFilterParam>();
  AddLampClause(compound, { 3, 5, 7 });
  AddLampClause(compound, { 3, 5 });
  AddLampClause(compound, { 3, 5, 7 });
  const auto desc = s.Descriptor();
  const LampLiterals expected{ { 3, 5 }, { 3, 5, 7 } };
  EXPECT_EQ(ExpandLampLiterals(s.crystal, desc, &compound), expected);
  ASSERT_EQ(MakeLampPlan(s.prism, s.crystal, desc, s.pool, 1, false, s.plan, &compound), nullptr);
  ASSERT_EQ(s.plan.count, 2u);
  EXPECT_EQ(s.plan.paths[1].polygons & 0xffu, s.plan.paths[0].polygons);

  auto guides = std::make_unique<LampGuideSet>();
  BuildLampGuides(s.crystal, s.plan, 1.31f, {}, false, true, *guides);
  CheckLampMemberTickets(guides->member_cdf, s.plan.count);
  EXPECT_EQ(guides->member_cdf[1], lm_pcg::kUniformCount / 2);
  BuildLampGuides(s.crystal, s.plan, 1.31f, {}, true, true, *guides);
  CheckLampMemberTickets(guides->member_cdf, s.plan.count);
  EXPECT_GT(guides->member_cdf[1], lm_pcg::kUniformCount / 2);
  for (uint32_t i = 0; i < s.plan.count; ++i) {
    EXPECT_EQ(guides->tables[i].cdf[dv::kLampCells], lm_pcg::kUniformCount);
  }

  const auto aperture = MakeLampAperture(s.crystal, desc, 1.31f, true, {}, &compound);
  ASSERT_NE(aperture, nullptr);
  ASSERT_EQ(LampMemberCount(*aperture), 2u);
  CheckLampMemberTickets(aperture->member_cdf, 2);
  EXPECT_GT(aperture->member_cdf[1], lm_pcg::kUniformCount / 2);
}

TEST(LampPathPlan, CompoundRejectsUnrepresentableClauseCounts) {
  Scene s({ 3, 5 });
  auto& compound = s.filter.param_.emplace<ComplexFilterParam>();
  AddLampClause(compound, { 3, 5 });
  const auto term = compound.filters_.front().front();
  compound.filters_.front().resize(255, term);
  EXPECT_TRUE(detail::FitsComplexDescriptor(compound));
  compound.filters_.front().push_back(term);
  EXPECT_FALSE(detail::FitsComplexDescriptor(compound));
  EXPECT_TRUE(ExpandLampLiterals(s.crystal, s.Descriptor(), &compound).empty());
  compound.filters_.resize(kDeviceFilterOrClauseSanityCap + 1);
  compound.filters_.front().resize(1);
  EXPECT_FALSE(detail::FitsComplexDescriptor(compound));
}

TEST(LampPathPlan, CompoundCapacityDoesNotDropAnUncoveredTail) {
  Scene s({ 3, 5 });
  s.filter.symmetry_ = 0;
  auto& compound = s.filter.param_.emplace<ComplexFilterParam>();
  // Generate distinct three-face words, skipping adjacent repetitions.
  for (IdType a = 3; a <= 8; ++a) {
    for (IdType b = 3; b <= 8; ++b) {
      for (IdType c = 3; c <= 8; ++c) {
        if (a != b && b != c && compound.filters_.size() < kLampUnionCapacity) {
          AddLampClause(compound, { a, b, c });
        }
      }
    }
  }
  const auto full = MakeLampAperture(s.crystal, s.Descriptor(), 1.31f, false, {}, &compound);
  ASSERT_NE(full, nullptr);
  ASSERT_EQ(LampMemberCount(*full), kLampUnionCapacity);
  CheckLampMemberTickets(full->member_cdf, LampMemberCount(*full));
  AddLampClause(compound, { 3, 5 });
  const auto desc = s.Descriptor();
  EXPECT_TRUE(ExpandLampLiterals(s.crystal, desc, &compound).empty());
  EXPECT_FALSE(MakeLampAperture(s.crystal, desc, 1.31f, false, {}, &compound));
  s.plan.count = 1;
  EXPECT_NE(MakeLampPlan(s.prism, s.crystal, desc, s.pool, 1, false, s.plan, &compound), nullptr);
  EXPECT_EQ(s.plan.count, 0u);
}

TEST(LampPathPlan, WideCompactFacesRoundTripThroughCudaEntryBuffer) {
  EXPECT_EQ(lamp_clip::First(0u), 0xffffffffu);
  EXPECT_EQ(lamp_clip::Pack(0), 0u);
  for (unsigned first = 1; first <= 20; ++first) {
    for (unsigned len = 2; len <= 7; ++len) {
      uint64_t path = first;
      for (unsigned i = 1; i < len; ++i) {
        path |= uint64_t(20) << (8 * i);
      }
      uint32_t value = lamp_clip::Pack(path);
      for (unsigned i = 0; i < len; ++i) {
        EXPECT_FALSE(lamp_clip::Finished(value));
        EXPECT_EQ(lamp_clip::First(value), i ? 19u : first - 1);
        value = lamp_clip::Rest(value);
      }
      EXPECT_TRUE(lamp_clip::Finished(value));
      EXPECT_EQ(lamp_clip::First(value), 0xffffffffu);
    }
  }
  EXPECT_TRUE(lamp_clip::Finished(0u));
  // Regular plans retain one nibble per compact face.
  for (auto regular = 0x0828513u; regular; regular >>= 4) {
    EXPECT_FALSE(lamp_clip::Finished(regular));
    EXPECT_EQ(lamp_clip::Finished(lamp_clip::Rest(regular)), regular < 16u);
    EXPECT_EQ(lamp_clip::First(regular), dv::LampEntryPolygon(regular));
    EXPECT_EQ(lamp_clip::Rest(regular), regular >> 4);
  }
}

TEST(LampPathPlan, ProposalTicketsArePositiveAndNormalize) {
  Scene scene({ 3, 1, 5, 8, 2 });
  ASSERT_EQ(scene.Build(), nullptr);
  const auto guide = MakeLampGuide(scene.crystal, scene.plan, 1.31f);
  EXPECT_EQ(guide.cdf[0], 0u);
  EXPECT_EQ(guide.cdf[dv::kLampCells], lm_pcg::kUniformCount);
  uint32_t smallest = lm_pcg::kUniformCount, largest = 0;
  for (uint32_t j = 0; j < dv::kLampCells; ++j) {
    const auto width = guide.cdf[j + 1] - guide.cdf[j];
    smallest = std::min(smallest, width);
    largest = std::max(largest, width);
  }
  EXPECT_GE(smallest, lm_pcg::kUniformCount / (32 * dv::kLampCells) - 1);
  EXPECT_GT(largest, 2 * smallest);
  // Integrate the proposal correction alone, including cells with zero flux.
  double total = 0;
  for (unsigned j = 0; j < 65536; ++j) {
    lm_pcg::PcgStream rng{ 175u, j, 0 };
    auto draw = dv::DrawLampCell(guide, rng);
    EXPECT_GT(draw.u, 0);
    EXPECT_LT(draw.u, 1);
    EXPECT_GT(draw.v, 0);
    EXPECT_LT(draw.v, 1);
    total += draw.inverse_pdf;
  }
  EXPECT_NEAR(total / 65536, 1.0, 0.04);
}

TEST(LampPathPlan, HeightWitnessWarpsOnlyTheProposalAndKeepsItsFullSupport) {
  Scene scene({ 3, 1, 5, 8, 2 });
  scene.filter.symmetry_ = 0;
  ASSERT_EQ(scene.Build(), nullptr);
  const auto guide = MakeLampGuide(scene.crystal, scene.plan, 1.31f, { { 0.855f, 0.51f } });
  EXPECT_EQ(guide.cdf[0], 0u);
  EXPECT_EQ(guide.cdf[dv::kLampCells], lm_pcg::kUniformCount);
  EXPECT_NE(guide.u_edges[8], 0.25f);
  for (const auto* edges : { guide.u_edges, guide.v_edges }) {
    EXPECT_EQ(edges[0], 0.f);
    EXPECT_EQ(edges[dv::kLampGrid], 1.f);
    for (unsigned i = 0; i < dv::kLampGrid; ++i) {
      EXPECT_GE(edges[i + 1] - edges[i], 1.f / 512);
    }
  }
  for (unsigned k = 0; k < dv::kLampCells; ++k) {
    EXPECT_GT(guide.cdf[k + 1], guide.cdf[k]) << k;
  }
  double total = 0;
  for (unsigned k = 0; k < 131072; ++k) {
    lm_pcg::PcgStream rng{ 783u, k, 0 };
    const auto draw = dv::DrawLampCell(guide, rng);
    auto bin = [](const auto* edges, float x) {
      return std::upper_bound(edges, edges + dv::kLampGrid + 1, x) - edges - 1;
    };
    const auto i = bin(guide.u_edges, draw.u), j = bin(guide.v_edges, draw.v);
    if (i < 0 || i >= dv::kLampGrid || j < 0 || j >= dv::kLampGrid) {
      ADD_FAILURE() << "Out-of-range lamp bin at draw " << k << ": " << i << ", " << j;
      continue;
    }
    const auto cell = i * dv::kLampGrid + j;
    const auto area = (guide.u_edges[i + 1] - guide.u_edges[i]) * (guide.v_edges[j + 1] - guide.v_edges[j]);
    EXPECT_FLOAT_EQ(draw.inverse_pdf, area * lm_pcg::kUniformCount / (guide.cdf[cell + 1] - guide.cdf[cell]));
    total += draw.inverse_pdf;
  }
  EXPECT_NEAR(total / 131072, 1., 0.05);
}

TEST(LampPathPlan, ParallelStripMatchesConvexIntegrationForBothHandednesses) {
  Scene scene({ 3, 1, 5, 8, 2 });
  ASSERT_EQ(scene.Build(), nullptr);
  for (uint32_t j = 0; j < scene.plan.count; ++j) {
    const auto path = scene.plan.paths[j];
    EXPECT_TRUE(path.recipe == 2 || path.recipe == 3);
    const float z = path.z_sign * 0.855f, t = path.recipe == 2 ? 0.51f : -0.51f;
    auto other = path;
    other.recipe = 0;
    for (float height : { 0.9f, 1.f, 1.25f, 1.5f, 1.72f }) {
      dv::LampVertex point{}, reference{};
      const float fast = dv::LampStripArea(path, height, 1.31f, z, t, point);
      EXPECT_GT(fast, 0);
      EXPECT_NEAR(fast, dv::LampEntryArea(other, height, 1.31f, z, t, reference), 3e-7);
      if (height == 1.f) {
        EXPECT_NEAR(fast, 0.002740870808, 2e-7);
      }
    }
  }
}

void CheckPyramidAperture(const std::vector<IdType>& literal, double z, double t) {
  const float dist[] = { 1.f, 1.1f, .88f, 1.f, 1.05f, .96f };
  Scene scene(literal);
  scene.filter.symmetry_ = sym::kSymNone;
  scene.crystal = Crystal::CreatePyramid(28.f, 33.f, .55f, .45f, .45f, dist);
  const auto plan = MakeLampAperture(scene.crystal, scene.Descriptor(), 1.31f, true);
  ASSERT_NE(plan, nullptr);
  EXPECT_EQ(LampMemberCount(*plan), 1u);
  const auto sample = EvaluateAperture(*plan, 0, 1.31, z, t);
  EXPECT_GT(sample.area, 0);
  EXPECT_GT(sample.transmission, 0);
  auto word = sample.literal;
  for (auto fn : literal) {
    const auto poly = static_cast<IdType>((word & 255u) - 1u);
    EXPECT_EQ(scene.crystal.GetFn(poly), fn);
    word >>= 8;
  }
  EXPECT_EQ(word, 0u);
  analytic::CrystalShape shape{};
  shape.kind = analytic::CrystalShapeKind::kPyramid;
  shape.height = .45f;
  shape.upper_h = .55f;
  shape.lower_h = .45f;
  shape.upper_wedge_deg = 28;
  shape.lower_wedge_deg = 33;
  std::copy_n(dist, 6, shape.face_distance);
  analytic::FaceNormalTable normals;
  analytic::FacePolygonTable polygons;
  ASSERT_EQ(analytic::BuildFaceNormals(shape, &normals, &polygons), analytic::Status::kOk);
  std::vector<int> faces(literal.begin(), literal.end());
  int slots[dv::kLampMaxHits];
  const auto count = static_cast<int>(faces.size());
  ASSERT_EQ(analytic::ResolveFaceSequence(normals, faces.data(), count, slots), analytic::Status::kOk);
  analytic::Corridor corridor(normals, polygons, slots, count);
  const double u[] = { sample.direction[0], sample.direction[1], sample.direction[2] };
  const auto measure = corridor.Evaluate(u, 1.31);
  EXPECT_EQ(measure.status, analytic::EntryMeasureStatus::kOk);
  EXPECT_NEAR(sample.area * std::sqrt(1 - z * z - t * t), measure.value, 2e-6);
}

TEST(LampPathPlan, PyramidUsesActualTruncationsAndWideFaceIds) {
  CheckPyramidAperture({ 13, 25 }, -.8, .32);
  CheckPyramidAperture({ 13, 5, 2 }, -.56, .64);
  CheckPyramidAperture({ 13, 2, 16 }, -.88, -.08);
}

TEST(LampPathPlan, WavelengthTicketsRecoverUniformPool) {
  // Deliberately coarse grid. Using ideal rather than rounded masses would
  // fail to recover 1/M for each slot. Include both kinds of zero signal.
  const std::vector<WlEntry> pool{
    { 1.31f, 1, 3, 4, 0 }, { 1.31f, 0, 1, 1, 1 }, { 1.31f, 2, 0, 0, 5 }, { 1.31f, 1, 0, 0, 0 }
  };
  constexpr uint32_t kTickets = 101;
  const auto cdf = LampWavelengthCdf(pool, kTickets);
  // Norms 5,0,10,0 with 1/16 uniform mass.
  ASSERT_EQ(cdf, (std::vector<uint32_t>{ 0, 33, 35, 99, 101 }));
  double totals[4]{};
  for (uint32_t ticket = 0; ticket < kTickets; ++ticket) {
    const auto draw = dv::SelectLampWavelength(cdf.data(), 4, ticket);
    if (draw.index >= 4) {
      ADD_FAILURE() << ticket;
      continue;
    }
    EXPECT_LE(cdf[draw.index], ticket);
    EXPECT_GT(cdf[draw.index + 1], ticket);
    totals[draw.index] += draw.correction;
  }
  for (double total : totals) {
    EXPECT_NEAR(total / kTickets, .25, 1e-7);
  }
  const auto dark = LampWavelengthCdf(std::vector<WlEntry>(kWlPoolSizeMax), lm_pcg::kUniformCount);
  EXPECT_EQ(dark.front(), 0u);
  EXPECT_EQ(dark.back(), lm_pcg::kUniformCount);
  for (size_t i = 1; i < dark.size(); ++i) {
    EXPECT_GT(dark[i], dark[i - 1]);
  }
}

TEST(LampPathPlan, CpuIlluminantPreservesContinuousBandAndActualIntervalMass) {
  // Nonuniform integer breakpoints, including a one-ticket interval.
  const std::vector<uint32_t> cdf{ 0, 1, 5, 14, 16 };
  double mass = 0, moment = 0;
  for (unsigned k = 0; k < 32; ++k) {
    const float u = (k + .5f) / 32;
    const auto wl = SampleLampIlluminant(cdf, IlluminantType::kE, u);
    const unsigned i = k < 2 ? 0 : k < 10 ? 1 : k < 28 ? 2 : 3;
    const unsigned width = cdf[i + 1] - cdf[i];
    EXPECT_NEAR(wl.wl_, 380 + 100 * (i + (16 * u - cdf[i]) / width), 1e-4);
    EXPECT_FLOAT_EQ(wl.weight_, 4.f / width);
    mass += wl.weight_;
    moment += wl.weight_ * wl.wl_;
  }
  EXPECT_NEAR(mass / 32, 1, 1e-6);
  EXPECT_NEAR(moment / 32, 580, 1e-4);
  EXPECT_FLOAT_EQ(SampleLampIlluminant(cdf, IlluminantType::kE, 5.f / 16).wl_, 580);
  EXPECT_FLOAT_EQ(SampleLampIlluminant({ 0, 16 }, IlluminantType::kE, .125f).wl_, 430);
}

TEST(LampPathPlan, HeightUsesMixtureDensityAndKeepsFullSupport) {
  // A vertical unfolded segment one unit inwards. With z/normal=3/4,
  // the band switches ends after a basal reflection.
  dv::LampPath path{};
  path.sides = 1;
  path.bounds[0][0] = path.bounds[0][2] = -1;
  path.bounds[0][1] = -.25f;
  path.bounds[0][3] = .25f;
  const auto band = dv::LampHeightRange(path, 1, 1.25f, -.75f, 0, 0);
  EXPECT_FLOAT_EQ(band.lo, -.5f);
  EXPECT_NEAR(band.hi, -.25f + dv::kLampGuard, 1e-6f);
  path.basal_before[0] = 1;
  const auto reflected = dv::LampHeightRange(path, 1, 1.25f, .75f, 0, 0);
  EXPECT_NEAR(reflected.lo, -.25f - dv::kLampGuard, 1e-6f);
  EXPECT_FLOAT_EQ(reflected.hi, .5f);

  int outside = 0, full_inside = 0;
  for (uint32_t i = 0; i < 4096; ++i) {
    lm_pcg::PcgStream rng{ 51, i, 0 };
    auto branch = rng;
    float h;
    const float weight = dv::DrawLampHeight(band, 1, rng, h);
    EXPECT_LE(std::abs(h), .5f);
    if (h > band.hi) {
      ++outside;
      EXPECT_FLOAT_EQ(weight, 32);
    } else {
      full_inside += lm_pcg::pcg_uniform(branch) < 1.f / 32;
      EXPECT_NEAR(weight, 32 / (1 + 31 / (band.hi - band.lo)), 1e-6);
    }
  }
  EXPECT_GT(outside, 0);
  EXPECT_GT(full_inside, 0);
  for (auto cut : { dv::LampRange{ .4f, -.1f }, dv::LampRange{ 0, .5f * dv::kLampGuard } }) {
    lm_pcg::PcgStream rng{ 53, 1, 0 };
    auto reference = rng;
    float h;
    EXPECT_FLOAT_EQ(dv::DrawLampHeight(cut, 2, rng, h), 2);
    EXPECT_FLOAT_EQ(h, 2 * dv::OpenUniform(reference) - 1);
  }
}

// End-to-end check of the shared draw, including the reciprocal proposal
// density. Undo A_proj/(S/2) to recover the old uniform-sphere hit probability.
// Reproduce the 32^3 midpoint count with test/support/lamp_31582_oracle.py.
// This is a geometry count before Fresnel attenuation.
void CheckGeometricMeasure(bool guide_height, bool integrate = false) {
  Scene s({ 3, 1, 5, 8, 2 });
  ASSERT_EQ(s.Build(), nullptr);
  constexpr uint32_t kDraws = 131072;
  s.plan.integrate_entry = integrate;
  double sum = 0;
  for (uint32_t i = 0; i < kDraws; ++i) {
    lm_pcg::PcgStream rng{ 1387, i, 0 };
    const float n = s.crystal.GetRefractiveIndex(380.f + (i % 64 + .5f) * 6.25f);
    float d[3]{}, p[3]{};
    uint32_t word = 0;
    const float weight = dv::SampleLampPath(s.plan, n, rng, d, p, word, guide_height);
    if (!word) {
      if (weight != 0) {
        ADD_FAILURE() << "miss has weight";
      }
      continue;
    }
    const auto polygon = dv::LampEntryPolygon(word);
    if (polygon >= 8 || weight <= 0) {
      ADD_FAILURE() << "invalid directed root";
      continue;
    }
    const float* normal = s.crystal.GetPolygonFaceNormal() + 3 * polygon;
    const float radial = normal[0] * p[0] + normal[1] * p[1];
    if (std::abs(radial - dv::kLampApothem) > 1e-6f || std::abs(p[2]) > .5f) {
      ADD_FAILURE() << "off entry face";
      continue;
    }
    double projected = 1.5 * dv::kLampApothem * std::abs(d[2]);
    for (int j = 0; j < 6; ++j) {
      projected += .5 * std::max(0., -kHexFaceCos[j] * d[0] - kHexFaceSin[j] * d[1]);
    }
    if (Follows(s.crystal, word, n, d, p)) {
      sum += weight * 1.5 * (1 + dv::kLampApothem) / projected;
    }
  }
  // Roughly 16k hits; allow 6% for MC noise and the discretized wavelength pool.
  EXPECT_NEAR(sum * 2e8 / kDraws, 402.55, 24.);
  EXPECT_EQ(dv::LampEntryPolygon(0), 0xffffffffu);
}

TEST(LampPathPlan, DrawRecoversOrdinaryGeometricMeasure) {
  CheckGeometricMeasure(false);
  CheckGeometricMeasure(true);
  CheckGeometricMeasure(false, true);
  CheckGeometricMeasure(true, true);
}

TEST(LampPathPlan, UnsupportedDispatchClearsPreviousLiteralSet) {
  Scene s({ 3, 5 });
  ASSERT_EQ(s.Build(), nullptr);
  auto reject = [&](const CrystalParam& param, DeviceFilterDesc filter, size_t populations = 1, bool injected = false) {
    s.plan.count = 1;
    EXPECT_NE(MakeLampPlan(param, s.crystal, filter, s.pool, populations, injected, s.plan), nullptr);
    EXPECT_EQ(s.plan.count, 0u);
  };
  const auto f = s.Descriptor();
  reject(s.prism, f, 2);
  reject(s.prism, f, 1, true);
  reject(PyramidCrystalParam{}, f);
  auto prism = s.prism;
  prism.h_.type = DistributionType::kUniform;
  reject(prism, f);
  prism = s.prism;
  prism.sync_group_[0] = prism.sync_group_[kShapeScalarFace0] = 1;
  reject(prism, f);
  prism = s.prism;
  prism.d_[1].center = .9f;
  reject(prism, f);
  prism = s.prism;
  for (float h : { .04f, 5.1f }) {
    prism.h_.center = h;
    reject(prism, f);
  }
  auto desc = f;
  desc.action = 1;
  reject(s.prism, desc);
  desc = f;
  desc.type = kDeviceFilterTypeComplex;
  reject(s.prism, desc);
  desc = f;
  desc.canonical_bytes[0] = 1;
  reject(s.prism, desc);
  desc = f;
  desc.canonical_bytes[1] = 9;
  reject(s.prism, desc);
  desc = f;
  desc.fn_period = -1;
  reject(s.prism, desc);
  desc = f;
  for (int len : { 1, 8 }) {
    desc.canonical_len = static_cast<uint8_t>(len);
    reject(s.prism, desc);
  }
  s.pool.push_back(s.pool.front());
  for (float n : { 1.2f, 1.4f }) {
    s.pool.back().n_idx = n;
    reject(s.prism, f);
  }
  s.pool.clear();
  reject(s.prism, f);
}
}  // namespace
}  // namespace lumice
