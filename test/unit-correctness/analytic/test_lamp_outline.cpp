#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <vector>

#include "analytic/dp_field.hpp"
#include "analytic/lamp_outline.hpp"
#include "analytic/path_chain.hpp"

namespace lumice::analytic {
namespace {

constexpr double kN = 1.31;
constexpr double kDeg = math::kDegreeToRadD;

struct Crystal {
  FaceNormalTable normals;
  FacePolygonTable polygons;
  explicit Crystal(double height = 1) {
    LUMICE_ANALYTIC_Crystal crystal{};
    crystal.kind = LUMICE_ANALYTIC_CRYSTAL_PRISM;
    crystal.height = height;
    for (double& d : crystal.face_distance) {
      d = 1;
    }
    EXPECT_EQ(BuildFaceNormals(crystal, &normals, &polygons), Status::kOk);
  }
  std::vector<int> Slots(const std::vector<int>& faces) const {
    std::vector<int> slots(faces.size());
    EXPECT_EQ(ResolveFaceSequence(normals, faces.data(), static_cast<int>(faces.size()), slots.data()), Status::kOk);
    return slots;
  }
};

struct Case {
  std::vector<int> faces;
  LampLaw law;
  double altitude;
  LampOutlineOptions options;
};

LampLaw Fixed(double x, double y, double z) {
  return { false, { x, y, z }, 1 };
}
LampLaw Spinning(double x, double y, double z, double cosine) {
  return { true, { x, y, z }, cosine };
}
const LampLaw kPlate = Fixed(0, 0, 1), kParry = Fixed(1, 0, 0);
const LampLaw kColumn = Spinning(0, 0, 1, 0), kTilted = Spinning(0, 0, 1, 0.5), kLowitz = Spinning(0, 1, 0, 0);

LampOutlineOptions Unbounded() {
  LampOutlineOptions options;
  options.finite_faces = false;
  return options;
}

struct Traced {
  double lamp[3];
  std::vector<int> slots;
  LampOutline outline;
};
Traced Trace(const Crystal& crystal, const Case& c) {
  Traced out;
  AltAzDegToSky(c.altitude, 0, out.lamp);
  out.slots = crystal.Slots(c.faces);
  out.outline = TraceLampOutline(crystal.normals, crystal.polygons, out.slots.data(),
                                 static_cast<int>(out.slots.size()), kN, c.law, out.lamp, c.options);
  return out;
}

std::vector<Case> Cases() {
  return { { { 3, 5 }, kPlate, 10, {} },
           { { 1, 3 }, kPlate, 25, {} },
           { { 3, 5, 6, 8 }, kParry, 34.5, Unbounded() },
           { { 3, 5 }, kColumn, 10, {} },
           { { 3, 1, 5, 8 }, kColumn, 34.5, {} },
           { { 4, 6 }, kLowitz, 10.5, {} },
           { { 3, 1, 5, 8 }, kLowitz, 20, Unbounded() },
           { { 3, 5 }, kTilted, 15, Unbounded() },
           { { 3, 4, 5 }, kLowitz, 10.5, Unbounded() },
           { { 1, 3 }, kColumn, -20, Unbounded() } };
}

// One ray by hand, with the eye at the origin: refraction, mirror images, refraction.
bool Send(const Crystal& crystal, const std::vector<int>& slots, const double pose[9], const double place[3],
          const double lamp[3], double out[3]) {
  double world[] = { place[0] - lamp[0], place[1] - lamp[1], place[2] - lamp[2] }, d[3];
  so3::Normalize3(world);
  for (int j = 0; j < 3; ++j) {
    d[j] = pose[j] * world[0] + pose[3 + j] * world[1] + pose[6 + j] * world[2];
  }
  const double* face = crystal.normals.normal[slots.front()];
  double cosine = -so3::Dot3(d, face);
  if (!(cosine > 0)) {
    return false;
  }
  const double entry = cosine / kN - std::sqrt(1 - (1 - cosine * cosine) / (kN * kN));
  for (int i = 0; i < 3; ++i) {
    d[i] = d[i] / kN + entry * face[i];
  }
  for (size_t k = 1; k + 1 < slots.size(); ++k) {
    face = crystal.normals.normal[slots[k]];
    cosine = so3::Dot3(d, face);
    if (!(cosine > 0)) {
      return false;
    }
    for (int i = 0; i < 3; ++i) {
      d[i] -= 2 * cosine * face[i];
    }
  }
  face = crystal.normals.normal[slots.back()];
  cosine = so3::Dot3(d, face);
  const double leaving = 1 - kN * kN * (1 - cosine * cosine);
  if (!(cosine > 0) || !(leaving > 0)) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    d[i] = kN * d[i] + (std::sqrt(leaving) - kN * cosine) * face[i];
  }
  for (int i = 0; i < 3; ++i) {
    out[i] = so3::Dot3(pose + 3 * i, d);
  }
  return true;
}

// Rotates x about the unit vector axis.
void Turned(const double axis[3], double angle, double x[3]) {
  double side[3];
  so3::Cross3(axis, x, side);
  const double along = so3::Dot3(axis, x), c = std::cos(angle), s = std::sin(angle);
  for (int i = 0; i < 3; ++i) {
    x[i] = c * x[i] + s * side[i] + (1 - c) * along * axis[i];
  }
}

double Gap(const LampNode& n, const double lamp[3]) {
  const double way[] = { n.distance * n.sky[0] - lamp[0], n.distance * n.sky[1] - lamp[1],
                         n.distance * n.sky[2] - lamp[2] };
  return so3::Norm3(way);
}

TEST(LampOutline, EveryNodeSendsTheLampsLightToTheEye) {
  const Crystal crystal;
  for (const Case& c : Cases()) {
    const auto traced = Trace(crystal, c);
    EXPECT_EQ(traced.outline.status, BoundaryStatus::kSampled);
    EXPECT_FALSE(traced.outline.collapsed);
    double worst = 0, law = 0;
    size_t nodes = 0, lost = 0;
    for (const auto& line : traced.outline.lines) {
      EXPECT_GE(line.nodes.size(), 2u);
      for (const auto& n : line.nodes) {
        if (Gap(n, traced.lamp) < 1e-3) {
          continue;  // the lamp itself: no direction to speak of
        }
        const double place[] = { n.distance * n.sky[0], n.distance * n.sky[1], n.distance * n.sky[2] };
        double out[3];
        ++nodes;
        if (!Send(crystal, traced.slots, n.pose, place, traced.lamp, out)) {
          ++lost;
          continue;
        }
        const double back[] = { -out[0], -out[1], -out[2] };
        worst = std::max(worst, so3::AngleBetween(back, n.sky));
        law = std::max(law, std::fabs(so3::Dot3(n.pose + 6, c.law.axis) - c.law.cosine));
      }
    }
    EXPECT_GT(nodes, 200u);
    EXPECT_EQ(lost, 0u);
    EXPECT_LT(worst, 1e-6);
    EXPECT_LT(law, 1e-9);
  }
}

// Holding the sight line, no turn the law allows and no slide along it moves the light across one
// direction. That is what a fold is, whatever the formula that found it.
std::optional<double> Flatness(const Crystal& crystal, const Traced& traced, const LampLaw& law, const LampNode& n,
                               double stretch) {
  constexpr double kStep = 1e-6;
  double across[2][3];
  const double pick[] = { std::fabs(n.sky[2]) < 0.8 ? 0.0 : 1.0, 0, std::fabs(n.sky[2]) < 0.8 ? 1.0 : 0.0 };
  so3::Cross3(n.sky, pick, across[0]);
  so3::Normalize3(across[0]);
  so3::Cross3(n.sky, across[0], across[1]);
  double sums[3] = {};
  for (int knob = 0; knob < (law.spins ? 3 : 2); ++knob) {
    double side[2][3];
    for (int s = 0; s < 2; ++s) {
      const double by = s == 0 ? -kStep : kStep;
      double pose[9], place[3];
      std::copy_n(n.pose, 9, pose);
      const double up[] = { 0, 0, 1 };
      if (knob == 0) {
        for (int j = 0; j < 3; ++j) {
          double column[] = { pose[j], pose[3 + j], pose[6 + j] };
          Turned(up, by, column);
          for (int i = 0; i < 3; ++i) {
            pose[3 * i + j] = column[i];
          }
        }
      } else if (knob == 2) {
        for (int i = 0; i < 3; ++i) {
          Turned(law.axis, by, pose + 3 * i);
        }
      }
      for (int i = 0; i < 3; ++i) {
        place[i] = stretch * n.distance * (1 + (knob == 1 ? by : 0)) * n.sky[i];
      }
      if (!Send(crystal, traced.slots, pose, place, traced.lamp, side[s])) {
        return std::nullopt;
      }
    }
    double moved[2] = {};
    for (int i = 0; i < 3; ++i) {
      moved[0] += (side[1][i] - side[0][i]) / (2 * kStep) * across[0][i];
      moved[1] += (side[1][i] - side[0][i]) / (2 * kStep) * across[1][i];
    }
    sums[0] += moved[0] * moved[0];
    sums[1] += moved[1] * moved[1];
    sums[2] += moved[0] * moved[1];
  }
  const double trace = sums[0] + sums[1];
  return std::sqrt(std::max(0.0, sums[0] * sums[1] - sums[2] * sums[2])) / trace;
}

TEST(LampOutline, FoldsAreWhereTheImageStopsMovingAcross) {
  const Crystal crystal;
  size_t folds = 0;
  for (const Case& c : Cases()) {
    const auto traced = Trace(crystal, c);
    std::vector<double> at, beside;
    for (const auto& line : traced.outline.lines) {
      if (line.kind != LampLineKind::kFold) {
        continue;
      }
      for (const auto& n : line.nodes) {
        if (Gap(n, traced.lamp) < 0.02 || n.distance < 0.02 || n.distance > 20) {
          continue;
        }
        const auto here = Flatness(crystal, traced, c.law, n, 1), there = Flatness(crystal, traced, c.law, n, 1.2);
        if (here && there) {
          at.push_back(*here);
          beside.push_back(*there);
        }
      }
    }
    if (at.empty()) {
      continue;
    }
    folds += at.size();
    std::sort(at.begin(), at.end());
    std::sort(beside.begin(), beside.end());
    EXPECT_LT(at[at.size() * 95 / 100], 1e-4);
    EXPECT_GT(beside[beside.size() / 2], 1e-3);
  }
  EXPECT_GT(folds, 1000u);
}

// Altitude and azimuth of the direction v from the eye, for a crystal whose vertical is e: finds the
// place on the sight line by Newton's method, where the outline uses a quadratic.
bool Look(const double u[3], const double v[3], const double e[3], double altitude_sine, double k, double out[2]) {
  double way[3];
  for (int i = 0; i < 20; ++i) {
    const auto height = [&](double x) {
      for (int j = 0; j < 3; ++j) {
        way[j] = u[j] + x * v[j];
      }
      return so3::Dot3(way, e) / so3::Norm3(way) - altitude_sine;
    };
    const double step = 1e-6 * (1 + k), slope = (height(k + step) - height(k - step)) / (2 * step);
    const double shift = height(k) / slope;
    k -= shift;
    if (!std::isfinite(k) || k <= 0) {
      return false;
    }
    if (std::fabs(shift) < 1e-13 * (1 + k)) {
      break;
    }
  }
  double turn[3];
  so3::Cross3(way, v, turn);
  const double up = so3::Dot3(v, e);
  out[0] = std::asin(up);
  out[1] = std::atan2(so3::Dot3(e, turn), so3::Dot3(way, v) - so3::Dot3(way, e) * up);
  return true;
}

// With two free angles a condition that ends the path holds on a surface of states. Its image is
// drawn out by turning the vertical, and the outline touches every one of those curves.
TEST(LampOutline, EndsTouchTheCurvesTheyEnvelop) {
  const Crystal crystal;
  size_t checked = 0;
  for (Case c : Cases()) {
    if (!c.law.spins) {
      continue;
    }
    c.options.max_step = 0.02 * kDeg;
    c.options.max_sky_step = 0.05 * kDeg;
    const auto traced = Trace(crystal, c);
    std::vector<double> miss;
    for (const auto& line : traced.outline.lines) {
      if (line.kind == LampLineKind::kFold || line.kind == LampLineKind::kCorner) {
        continue;
      }
      for (size_t k = 1; k + 1 < line.nodes.size(); ++k) {
        const LampNode &a = line.nodes[k - 1], &n = line.nodes[k], &b = line.nodes[k + 1];
        const double gap = Gap(n, traced.lamp);
        if (gap < 0.02 || n.distance < 0.02 || n.distance > 20 || std::fabs(n.sky[2]) > 0.98) {
          continue;
        }
        double v[3], side[2][2];
        for (int j = 0; j < 3; ++j) {
          v[j] = n.pose[j] * n.sky[0] + n.pose[3 + j] * n.sky[1] + n.pose[6 + j] * n.sky[2];
        }
        bool found = true;
        for (int s = 0; s < 2 && found; ++s) {
          double e[] = { n.pose[6], n.pose[7], n.pose[8] };
          Turned(c.law.axis, s == 0 ? -1e-6 : 1e-6, e);
          found = Look(n.u, v, e, traced.lamp[2], n.distance / gap, side[s]);
        }
        const double flat = std::sqrt(1 - n.sky[2] * n.sky[2]);
        const double turned[] = { side[1][0] - side[0][0],
                                  std::remainder(side[1][1] - side[0][1], 2 * math::kPiD) * flat };
        const double run[] = {
          std::asin(b.sky[2]) - std::asin(a.sky[2]),
          std::remainder(std::atan2(b.sky[1], b.sky[0]) - std::atan2(a.sky[1], a.sky[0]), 2 * math::kPiD) * flat
        };
        const double lengths = std::hypot(turned[0], turned[1]) * std::hypot(run[0], run[1]);
        if (found && std::hypot(turned[0], turned[1]) > 2e-8 && std::hypot(run[0], run[1]) > 1e-6) {
          miss.push_back(std::fabs(turned[0] * run[1] - turned[1] * run[0]) / lengths);
        }
      }
    }
    if (miss.empty()) {
      continue;
    }
    checked += miss.size();
    std::sort(miss.begin(), miss.end());
    EXPECT_LT(miss[miss.size() / 2], 2e-3);
    EXPECT_LT(miss[miss.size() * 95 / 100], 0.05);
  }
  EXPECT_GT(checked, 5000u);
}

TEST(LampOutline, CornersKeepOneRayThatMeetsTwoConditions) {
  const Crystal crystal;
  size_t corners = 0;
  for (Case c : Cases()) {
    c.options.finite_faces = false;
    const auto traced = Trace(crystal, c);
    for (const auto& line : traced.outline.lines) {
      if (line.kind != LampLineKind::kCorner) {
        continue;
      }
      EXPECT_TRUE(c.law.spins);
      ++corners;
      double moved = 0;
      for (const auto& n : line.nodes) {
        moved = std::max(moved, so3::AngleBetween(n.u, line.nodes.front().u));
      }
      EXPECT_LT(moved, 1e-9);
      const double body[] = { -line.nodes.front().u[0], -line.nodes.front().u[1], -line.nodes.front().u[2] };
      const double pose[] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
      ChainInterfaceDiagnostics<double> faces;
      double out[3], margins[kMaxFaceCount + 2];
      ChainDomain domain{ margins };
      TracePathChain<double, ChainEvaluation::kEvaluateAll>(crystal.normals, traced.slots.data(),
                                                            static_cast<int>(traced.slots.size()), kN, body, pose, out,
                                                            nullptr, &domain, &faces, nullptr);
      const int last = static_cast<int>(traced.slots.size()) - 1;
      int met = std::fabs(faces.incidence[last] - std::sqrt(1 - 1 / (kN * kN))) < 1e-5;
      for (int k = 0; k < last; ++k) {
        met += std::fabs(faces.incidence[k]) < 1e-5;
      }
      EXPECT_GE(met, 2);
    }
  }
  EXPECT_GT(corners, 10u);
}

// Points read off the lines of another engine, written separately and with other formulas (the
// lamp's surface in space, unfolded shell by shell). Unbounded faces.
TEST(LampOutline, AgreesWithAnIndependentEngine) {
  struct Reference {
    double altitude, azimuth, distance;
  };
  const struct {
    Case scene;
    std::vector<Reference> points;
  } kRows[] = {
    { { { 3, 5 }, kPlate, 10, {} },
      { { 9.822, 13.766, 0.3954 }, { 9.812, 11.223, 0.5098 }, { 9.455, 33.075, 0.2736 }, { 9.653, 5.959, 0.8865 } } },
    { { { 1, 3 }, kPlate, 25, {} }, { { 57.804, 23.694, 0.4994 }, { 67.574, 64.213, 0.0691 } } },
    { { { 3, 5, 6, 8 }, kParry, 34.5, {} },
      { { -21.634, 31.592, 0.3991 }, { -58.989, 0.262, 0.4998 }, { 13.297, -89.287, 0.1001 } } },
    { { { 3, 1, 5 }, kParry, 87.5, {} },
      { { 69.856, 162.463, 0.4108 }, { 64.827, 49.576, 0.4868 }, { 43.801, 63.932, 0.6994 } } },
    { { { 1, 3 }, kColumn, 20, {} },
      { { 28.710, -43.580, 0.5333 }, { -0.703, -3.598, 0.7106 }, { -16.697, -52.358, 0.1872 } } },
    { { { 3, 5 }, kColumn, 10, {} },
      { { 11.088, 0, 0.9527 }, { -28.832, -16.592, 0.1431 }, { 28.260, 20.007, 0.5277 } } },
    { { { 3, 5 }, kTilted, 15, {} },
      { { 23.382, 4.786, 0.6063 }, { -17.297, 19.224, 0.1522 }, { 24.056, 27.017, 0.5116 } } },
    { { { 4, 6 }, kLowitz, 10.5, {} },
      { { 10.195, 25.022, 0.2435 }, { 12.735, 39.102, 0.1259 }, { -9.588, 36.445, 0.1953 } } },
    { { { 3, 1, 5, 8 }, kLowitz, 20, {} },
      { { 25.709, 3.180, 1.0964 }, { 33.012, 11.359, 2.5945 }, { -66.104, -78.245, 1.5716 } } },
  };
  const Crystal crystal;
  for (const auto& row : kRows) {
    Case scene = row.scene;
    scene.options.finite_faces = false;
    scene.options.max_sky_step = 0.05 * kDeg;
    const auto traced = Trace(crystal, scene);
    for (const auto& point : row.points) {
      double sky[3], best = 10, distance = 0;
      AltAzDegToSky(point.altitude, point.azimuth, sky);
      for (const auto& line : traced.outline.lines) {
        for (const auto& n : line.nodes) {
          const double off = so3::AngleBetween(n.sky, sky);
          if (off < best) {
            best = off;
            distance = n.distance;
          }
        }
      }
      EXPECT_LT(best, 0.05 * kDeg);
      EXPECT_NEAR(distance, point.distance, 0.03 * point.distance);
    }
  }
}

// No light falls outside. In any direction the farthest light is on the outline or, for crystals at
// the eye, on the curve the sun would draw there.
TEST(LampOutline, HoldsTheLightOfRandomCrystals) {
  const Crystal crystal;
  std::mt19937 random(20261225);
  std::uniform_real_distribution<double> part(0, 1);
  for (const Case& c : { Case{ { 3, 5 }, kPlate, 10, {} }, Case{ { 3, 5 }, kColumn, 10, {} },
                         Case{ { 1, 3 }, kColumn, 25, {} }, Case{ { 4, 6 }, kLowitz, 10.5, {} } }) {
    const auto traced = Trace(crystal, c);
    Corridor corridor(crystal.normals, crystal.polygons, traced.slots.data(), static_cast<int>(traced.slots.size()));
    constexpr int kWays = 24;
    double ways[kWays][3], line[kWays], light[kWays], eye[kWays];  // farthest along each way, as a cosine
    for (int w = 0; w < kWays; ++w) {
      const double z = 1 - 2 * (w + 0.5) / kWays;
      ways[w][0] = std::sqrt(1 - z * z) * std::cos(2.4 * w);
      ways[w][1] = std::sqrt(1 - z * z) * std::sin(2.4 * w);
      ways[w][2] = z;
      line[w] = light[w] = eye[w] = -2;
    }
    const auto reach = [&](const double sky[3], double top[kWays]) {
      for (int w = 0; w < kWays; ++w) {
        top[w] = std::max(top[w], so3::Dot3(ways[w], sky));
      }
    };
    for (const auto& l : traced.outline.lines) {
      for (const auto& n : l.nodes) {
        reach(n.sky, line);
      }
    }
    double side[2][3];
    const double pick[] = { std::fabs(c.law.axis[0]) < 0.6 ? 1.0 : 0.0, std::fabs(c.law.axis[0]) < 0.6 ? 0.0 : 1.0, 0 };
    so3::Cross3(c.law.axis, pick, side[0]);
    so3::Normalize3(side[0]);
    so3::Cross3(c.law.axis, side[0], side[1]);
    size_t seen = 0;
    for (int trial = 0; trial < 400000; ++trial) {
      // Any direction to the lamp and any allowed vertical; then the place that suits the lamp.
      const double spin = 2 * math::kPiD * part(random), z = 2 * part(random) - 1, turn = 2 * math::kPiD * part(random);
      const double u[] = { std::sqrt(1 - z * z) * std::cos(turn), std::sqrt(1 - z * z) * std::sin(turn), z };
      const double body[] = { -u[0], -u[1], -u[2] };
      if (!(corridor.OverlapMargin(body, kN) > 0)) {
        continue;
      }
      double e[3], out[3];
      const double sine = std::sqrt(1 - c.law.cosine * c.law.cosine);
      for (int i = 0; i < 3; ++i) {
        e[i] = c.law.cosine * c.law.axis[i] + sine * (std::cos(spin) * side[0][i] + std::sin(spin) * side[1][i]);
      }
      const double origin[] = { 0, 0, 0 }, unit[] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
      if (!Send(crystal, traced.slots, unit, origin, u, out)) {
        continue;
      }
      const double v[] = { -out[0], -out[1], -out[2] };
      double before = so3::Dot3(e, u) - traced.lamp[2];
      for (int k = 1; k <= 60; ++k) {  // every sign change of the lamp's height along the sight line
        const double x = std::tan(k * math::kPiD / 122), way[] = { u[0] + x * v[0], u[1] + x * v[1], u[2] + x * v[2] };
        const double height = so3::Dot3(e, way) / so3::Norm3(way) - traced.lamp[2];
        double seen_at[2];
        if ((height > 0) != (before > 0) && Look(u, v, e, traced.lamp[2], x, seen_at)) {
          const double sky[] = { std::cos(seen_at[0]) * std::cos(seen_at[1]),
                                 std::cos(seen_at[0]) * std::sin(seen_at[1]), std::sin(seen_at[0]) };
          reach(sky, light);
          ++seen;
        }
        before = height;
      }
    }
    EXPECT_GT(seen, 300u);
    // At the eye the lamp is a sun: the same directions with the lamp in place of the way to it.
    for (int trial = 0; trial < 400000; ++trial) {
      double pose[9], up[3];
      const double spin = 2 * math::kPiD * part(random), turn = 2 * math::kPiD * part(random);
      const double sine = std::sqrt(1 - c.law.cosine * c.law.cosine);
      for (int i = 0; i < 3; ++i) {
        up[i] = c.law.cosine * c.law.axis[i] + sine * (std::cos(spin) * side[0][i] + std::sin(spin) * side[1][i]);
      }
      double x[3], y[3];
      so3::Cross3(up, std::fabs(up[0]) < 0.6 ? side[0] : side[1], x);
      if (so3::Norm3(x) < 1e-3) {
        continue;
      }
      so3::Normalize3(x);
      so3::Cross3(up, x, y);
      for (int j = 0; j < 3; ++j) {
        pose[j] = std::cos(turn) * x[j] - std::sin(turn) * y[j];
        pose[3 + j] = std::sin(turn) * x[j] + std::cos(turn) * y[j];
        pose[6 + j] = up[j];
      }
      const double origin[] = { 0, 0, 0 };
      double body[3], out[3];
      for (int j = 0; j < 3; ++j) {
        body[j] = -(pose[j] * traced.lamp[0] + pose[3 + j] * traced.lamp[1] + pose[6 + j] * traced.lamp[2]);
      }
      if (corridor.OverlapMargin(body, kN) > 0 && Send(crystal, traced.slots, pose, origin, traced.lamp, out)) {
        const double sky[] = { -out[0], -out[1], -out[2] };
        reach(sky, eye);
      }
    }
    int asked = 0;
    for (int w = 0; w < kWays; ++w) {
      if (light[w] < std::cos(5 * kDeg)) {  // else the way itself is in the light, which has no edge there
        ++asked;
        EXPECT_LT(light[w], std::max(line[w], eye[w]) + 1e-4);
      }
    }
    EXPECT_GT(asked, 15);
  }
}

TEST(LampOutline, LawOfTheUsualOrientations) {
  LampLaw law;
  ASSERT_TRUE(LampLawOf(PoseManifold::Plate(), &law));
  EXPECT_FALSE(law.spins);
  EXPECT_NEAR(law.axis[2], 1, 1e-12);
  ASSERT_TRUE(LampLawOf(PoseManifold::Column(), &law));
  EXPECT_TRUE(law.spins);
  EXPECT_NEAR(law.axis[2], 1, 1e-12);
  EXPECT_NEAR(law.cosine, 0, 1e-12);
  EXPECT_FALSE(LampLawOf(PoseManifold{}, &law));  // three free angles: the outline is not a curve
  PoseManifold still = PoseManifold::Plate();
  still.axes[PoseManifold::kAxisAzimuth] = PoseAxis::PinnedRad(0.0);
  EXPECT_FALSE(LampLawOf(still, &law));
  PoseManifold part = PoseManifold::Column();
  part.axes[PoseManifold::kAxisRoll] = PoseAxis::FreeRad(0.0, 1.0, false);
  EXPECT_FALSE(LampLawOf(part, &law));
  EXPECT_FALSE(LampLawOf(PoseManifold::Plate(), nullptr));
}

TEST(LampOutline, ReportsLightThatFillsNoAreaAndUnfinishedWork) {
  const Crystal crystal;
  const auto straight = Trace(crystal, { { 1, 2 }, kPlate, 20, {} });
  EXPECT_EQ(straight.outline.status, BoundaryStatus::kSampled);
  EXPECT_TRUE(straight.outline.collapsed);
  EXPECT_TRUE(straight.outline.lines.empty());
  const auto dark = Trace(crystal, { { 3, 5, 6, 8 }, kParry, 34.5, {} });  // no straight way through this crystal
  EXPECT_FALSE(dark.outline.collapsed);
  EXPECT_TRUE(dark.outline.lines.empty());
  Case small{ { 3, 5 }, kColumn, 10, {} };
  small.options.max_evaluations = 1000;
  EXPECT_EQ(Trace(crystal, small).outline.status, BoundaryStatus::kBudget);
  EXPECT_EQ(Trace(crystal, { { 3, 5 }, kColumn, 90, {} }).outline.status, BoundaryStatus::kInvalidInput);
  EXPECT_EQ(Trace(crystal, { { 3 }, kColumn, 10, {} }).outline.status, BoundaryStatus::kInvalidInput);
  small.options = {};
  small.options.max_step = 0;
  EXPECT_EQ(Trace(crystal, small).outline.status, BoundaryStatus::kInvalidInput);
}

}  // namespace
}  // namespace lumice::analytic
