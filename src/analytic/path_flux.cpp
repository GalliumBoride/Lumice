#include "analytic/path_flux.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include "analytic/path_evaluation.hpp"
#include "analytic/path_rank.hpp"
#include "core/math.hpp"

namespace lumice::analytic {
namespace {
using Vec = FluxDirection;
constexpr double kPi = math::kPiD;
constexpr double kDeg = math::kDegreeToRadD;

double Dot(Vec a, Vec b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Vec Unit(Vec d) {
  const double r = std::sqrt(Dot(d, d));
  return { d[0] / r, d[1] / r, d[2] / r };
}
Vec Mix(Vec a, Vec b, double x, double y) {
  return { x * a[0] + y * b[0], x * a[1] + y * b[1], x * a[2] + y * b[2] };
}
double Clamp(double x) {
  return std::clamp(x, -1., 1.);
}
double Uniform(std::mt19937& rng) {
  return (rng() + 0.5) / 4294967296.;
}

// Right-handed orthonormal basis. p points towards increasing latitude.
struct Frame {
  Vec u, p, q;
  double r;
  explicit Frame(Vec d) : u(d), r(std::hypot(d[0], d[1])) {
    const double x = r > 0 ? d[0] / r : 1, y = r > 0 ? d[1] / r : 0;
    p = { -x * d[2], -y * d[2], r };
    q = { y, -x, 0 };
  }
};

struct Transport {
  const FluxMember& path;
  double index;
  Corridor corridor;
  Transport(const FluxMember& m, double n)
      : path(m), index(n), corridor(*m.normals, *m.polygons, m.slots->data(), static_cast<int>(m.slots->size())) {}

  double Trace(Vec source, Vec& sight) {
    constexpr double identity[] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const double incident[] = { -source[0], -source[1], -source[2] };
    double directions[3 * (kMaxFaceCount + 1)], factors[kMaxFaceCount];
    PathOutputs result{};
    result.segment_directions = directions;
    result.interface_transmittances = factors;
    if (!EvaluatePath(*path.normals, path.slots->data(), static_cast<int>(path.slots->size()), index, incident,
                      identity, &result)) {
      return 0;
    }
    for (int i = 0; i < 3; ++i) {
      sight[i] = -result.outgoing_direction[i];
    }
    // EntryMeasure is projected area. Multiplying by incidence again biases grazing paths.
    return result.fresnel_transmission * corridor.Evaluate(incident, index).value;
  }
};

// Given the body Sun, latitude has sin(lambda) = a + b cos(twist).
// Importance sampling only. All law factors are evaluated on the final SO(3) pose.
struct Proposal {
  Frame sun;
  double center, sigma;

  Proposal(Vec s, const Distribution& dist)
      : sun(s), center(dist.center * kDeg), sigma(dist.type == DistributionType::kGaussian ? dist.spread * kDeg : 0) {}

  struct Windows {
    double lo[4]{}, hi[4]{ kPi, kPi, kPi, kPi };
    double score = 1;
    double Draw(std::mt19937& rng, double& ratio) const {
      constexpr double mix[] = { .55, .32, .08, .05 };
      double pick = Uniform(rng);
      int k = 0;
      while (k < 3 && pick >= mix[k]) {
        pick -= mix[k++];
      }
      const double t = lo[k] + Uniform(rng) * (hi[k] - lo[k]);
      ratio = 0;
      for (int i = 0; i < 4; ++i) {
        if (t >= lo[i] && t <= hi[i]) {
          ratio += mix[i] * kPi / (hi[i] - lo[i]);
        }
      }
      return Uniform(rng) < .5 ? -t : t;
    }
  };

  Windows At(double z) const {
    Windows w;
    if (!(sigma > 0)) {
      return w;
    }
    const double a = z * sun.u[2], b = sun.r * std::sqrt(std::max(0., 1 - z * z));
    const double delta = center - std::clamp(center, std::asin(Clamp(a - b)), std::asin(Clamp(a + b)));
    if (b > 1e-14) {
      constexpr double widths[] = { 1., 3., 6. };
      auto angle = [&](double lat) {
        return std::acos(Clamp((std::sin(std::clamp(lat, -kPi * .5, kPi * .5)) - a) / b));
      };
      for (int i = 0; i < 3; ++i) {
        const double span = std::hypot(delta, widths[i] * sigma);
        const double lo = angle(center + span), hi = angle(center - span);
        if (hi - lo > 1e-13) {
          w.lo[i] = lo;
          w.hi[i] = hi;
        }
      }
    }
    w.score = std::exp(-.5 * (delta / sigma) * (delta / sigma)) * (w.hi[0] - w.lo[0]) / kPi;
    return w;
  }

  // Refine near the basal critical angle and the tracks of a nearly pinned axis.
  std::vector<double> Edges(double index) const {
    std::vector<double> edges;
    for (int j = -64; j <= 64; ++j) {
      edges.push_back(j / 64.);
    }
    const double crit = std::sqrt(std::max(0., index * index - 1));
    if (crit < 1) {
      for (int j = 0; j < 64; ++j) {
        const double z = crit + (1 - crit) * j / 64;
        edges.push_back(z);
        edges.push_back(-z);
      }
    }
    if (sigma > 0) {
      const double alt = std::asin(Clamp(sun.u[2]));
      for (int j = -32; j <= 32; ++j) {
        const double lambda = center + j * sigma / 4;
        edges.push_back(std::cos(alt - lambda));
        edges.push_back(-std::cos(alt + lambda));
      }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    return edges;
  }
};

constexpr int kPhi = 192;
Vec Body(double z, double j) {
  const double phi = j * (2 * kPi / kPhi), r = std::sqrt(std::max(0., 1 - z * z));
  return { r * std::cos(phi), r * std::sin(phi), z };
}

// A jittered pilot estimates useful directions. Its draws are never counted as flux.
// Independent pilots for the three sets make missed small components easier to detect.
bool SamplePath(Transport& transport, const Proposal& prop, const AxisPoseDensity& density, int count,
                std::mt19937& rng, const DiscoveryStop& stop, std::vector<FluxSample>& samples) {
  const auto edges = prop.Edges(transport.index);
  const int rows = static_cast<int>(edges.size()) - 1;
  std::vector<double> weights(rows * kPhi);
  for (int i = 0; i < rows; ++i) {
    if (stop.Stopped()) {
      return false;
    }
    const double dz = edges[i + 1] - edges[i];
    for (int j = 0; j < kPhi; ++j) {
      const double z = edges[i] + dz * Uniform(rng);
      Vec unused;
      const double power = transport.Trace(Body(z, j + Uniform(rng)), unused);
      if (power > 0) {
        weights[i * kPhi + j] = power * prop.At(z).score;
      }
    }
  }
  // A single missed sliver near a critical angle can otherwise dominate a draw.
  // Dilate the pilot density, not cell masses (rows have unequal widths).
  const auto pilot = weights;
  double total = 0;
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < kPhi; ++j) {
      auto& w = weights[i * kPhi + j];
      for (int r = std::max(0, i - 2); r <= std::min(rows - 1, i + 2); ++r) {
        for (int d = -2; d <= 2; ++d) {
          w = std::max(w, pilot[r * kPhi + (j + d + kPhi) % kPhi] * (.5 / (1 + std::abs(d) + std::abs(i - r))));
        }
      }
      w *= edges[i + 1] - edges[i];
      total += w;
    }
  }
  // A uniform component preserves support even when an entire pilot region missed.
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < kPhi; ++j) {
      auto& w = weights[i * kPhi + j];
      w = total > 0 ? .96 * (w / total) : 0.;
      w += (total > 0 ? .04 : 1.) * (edges[i + 1] - edges[i]) / (2 * kPhi);
    }
  }
  std::discrete_distribution<int> draw(weights.begin(), weights.end());
  const auto probabilities = draw.probabilities();
  const auto& s = prop.sun;
  const bool uniform = density.IsUniform();
  const bool third_row = !density.ReadsAzimuth();
  for (int n = 0; n < count; ++n) {
    if ((n % 512) == 0 && stop.Stopped()) {
      return false;
    }
    const int k = draw(rng), i = k / kPhi;
    const double dz = edges[i + 1] - edges[i], z = edges[i] + Uniform(rng) * dz;
    const Vec u = Body(z, k % kPhi + Uniform(rng));
    Vec sight;
    const double power = transport.Trace(u, sight);
    if (!(power > 0)) {
      continue;
    }
    double ratio;
    const double t = prop.At(z).Draw(rng, ratio);
    const Frame body(u);
    const Vec a = Mix(s.p, s.q, std::cos(t), std::sin(t)), b = Mix(s.p, s.q, -std::sin(t), std::cos(t));
    auto element = [&](int r, int c) { return s.u[r] * u[c] + a[r] * body.p[c] + b[r] * body.q[c]; };
    double rho = 1;
    if (!uniform) {
      AxisDensityValue law;
      if (third_row) {
        law = density.EvaluateThirdRow(element(2, 0), element(2, 1), element(2, 2));
      } else {
        std::array<double, 9> pose{};
        for (int l = 0; l < 9; ++l) {
          pose[l] = element(l / 3, l % 3);
        }
        law = density.Evaluate(pose);
      }
      if (law.Has(AxisDensityFlag::kInvalidPose) || law.Has(AxisDensityFlag::kQuadratureAccuracy) ||
          !std::isfinite(law.value)) {
        return false;
      }
      rho = law.value;
    }
    const double weight =
        power * rho * (dz / (2 * kPhi) / probabilities[k]) / ratio * transport.path.multiplicity / count;
    if (!std::isfinite(weight)) {
      return false;
    }
    if (weight > 0) {
      const Vec tangent = Mix(a, b, Dot(sight, body.p), Dot(sight, body.q));
      samples.push_back({ Unit(Mix(s.u, tangent, Dot(sight, u), 1)), weight });
    }
  }
  return true;
}

// Radial projection of an octahedron. Sign boundaries share vertices, including
// at both poles. Every triangle uses the same piecewise-linear field for fitting,
// validation and drawing. There is no pixel-center approximation to coverage.
class SkyField {
  static constexpr int kN = 192;
  struct Node {
    Vec planar{};
    double mass = 0, area = 0, value = 0;
  };
  struct Triangle {
    int a, b, c;
    double area;
  };
  std::vector<Node> nodes_;
  std::vector<Triangle> triangles_;

  static int Id(int oct, int i, int j) {
    if (!i) {
      oct &= ~1;
    }
    if (!j) {
      oct &= ~2;
    }
    if (i + j == kN) {
      oct &= ~4;
    }
    return (oct * (kN + 1) + i) * (kN + 1) + j;
  }

  void Add(int a, int b, int c) {
    const auto x = Unit(nodes_[a].planar), y = Unit(nodes_[b].planar), z = Unit(nodes_[c].planar);
    const Vec cross = { y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0] };
    const double area = 2 * std::atan2(std::abs(Dot(x, cross)), 1 + Dot(x, y) + Dot(y, z) + Dot(z, x));
    triangles_.push_back({ a, b, c, area });
    for (int v : { a, b, c }) {
      nodes_[v].area += area / 3;
    }
  }

  template <class F>
  static void Visit(Vec d, F emit) {
    const int oct = (d[0] < 0 ? 1 : 0) | (d[1] < 0 ? 2 : 0) | (d[2] < 0 ? 4 : 0);
    const double scale = kN / (std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]));
    const double x = std::abs(d[0]) * scale, y = std::abs(d[1]) * scale;
    int i = static_cast<int>(x), j = static_cast<int>(y);
    if (i + j >= kN) {
      if (j > 0) {
        --j;
      } else {
        --i;
      }
    }
    const double u = x - i, v = y - j;
    if (u + v <= 1 || i + j == kN - 1) {
      emit(Id(oct, i, j), std::max(0., 1 - u - v));
      emit(Id(oct, i + 1, j), u);
      emit(Id(oct, i, j + 1), v);
    } else {
      emit(Id(oct, i + 1, j), 1 - v);
      emit(Id(oct, i, j + 1), 1 - u);
      emit(Id(oct, i + 1, j + 1), u + v - 1);
    }
  }

 public:
  explicit SkyField(const std::vector<FluxSample>& samples) : nodes_(8 * (kN + 1) * (kN + 1)) {
    triangles_.reserve(8 * kN * kN);
    for (int oct = 0; oct < 8; ++oct) {
      for (int i = 0; i <= kN; ++i) {
        for (int j = 0; i + j <= kN; ++j) {
          nodes_[Id(oct, i, j)].planar = { (oct & 1 ? -1. : 1.) * i, (oct & 2 ? -1. : 1.) * j,
                                           (oct & 4 ? -1. : 1.) * (kN - i - j) };
        }
      }
      for (int i = 0; i < kN; ++i) {
        for (int j = 0; i + j < kN; ++j) {
          const int b = Id(oct, i + 1, j), c = Id(oct, i, j + 1);
          Add(Id(oct, i, j), b, c);
          if (i + j + 2 <= kN) {
            Add(b, c, Id(oct, i + 1, j + 1));
          }
        }
      }
    }
    for (const auto& sample : samples) {
      Visit(sample.sky, [&](int i, double w) { nodes_[i].mass += sample.weight * w; });
    }
    // Conservative averaging for ranking alone. Neither validation set is smoothed.
    for (int pass = 0; pass <= 3; ++pass) {
      for (auto& node : nodes_) {
        if (node.area > 0) {
          node.value = node.mass / node.area;
          node.mass = 0;
        }
      }
      if (pass == 3) {
        break;
      }
      for (const auto& t : triangles_) {
        const double share = (nodes_[t.a].value + nodes_[t.b].value + nodes_[t.c].value) * t.area / 9;
        nodes_[t.a].mass += share;
        nodes_[t.b].mass += share;
        nodes_[t.c].mass += share;
      }
    }
  }

  double Score(Vec d) const {
    double result = 0;
    Visit(d, [&](int i, double w) { result += w * nodes_[i].value; });
    return result;
  }

  void Extract(FluxContour& out) const {
    for (const auto& t : triangles_) {
      int n = 0;
      std::array<Vec, 2> ends{};
      auto edge = [&](int i, int j) {
        // Order shared edges identically so adjacent triangles agree bit for bit.
        if (i > j) {
          std::swap(i, j);
        }
        const auto& a = nodes_[i];
        const auto& b = nodes_[j];
        if ((a.value >= out.threshold) != (b.value >= out.threshold)) {
          const double f = (out.threshold - a.value) / (b.value - a.value);
          ends[n++] = Unit(Mix(a.planar, b.planar, 1 - f, f));
        }
      };
      edge(t.a, t.b);
      edge(t.b, t.c);
      edge(t.c, t.a);
      if (n == 2 && ends[0] != ends[1]) {
        out.segments.push_back(ends);
      }
    }
  }
};

double Coverage(const SkyField& field, const std::vector<FluxSample>& samples, double threshold, double total) {
  double kept = 0;
  for (const auto& p : samples) {
    if (field.Score(p.sky) >= threshold) {
      kept += p.weight;
    }
  }
  return kept / total;
}

}  // namespace

FluxContour EstimateFluxContour(const std::vector<FluxMember>& members, double index, const AxisDistribution& law,
                                const AxisPoseDensity& density, const double sun[3], int draws, unsigned sequence,
                                const DiscoveryStop& stop) {
  FluxContour out;
  out.draws = draws;
  if (stop.Stopped()) {
    out.status = FluxStatus::kCancelled;
    return out;
  }
  if (density.HasPinnedAxis()) {
    out.status = FluxStatus::kPinned;
    return out;
  }
  for (const auto& m : members) {
    if (IsRankZeroPath(*m.normals, m.slots->data(), static_cast<int>(m.slots->size()))) {
      out.status = FluxStatus::kPoint;
      return out;
    }
  }
  const Proposal proposal(Unit({ sun[0], sun[1], sun[2] }), law.latitude_dist);
  std::vector<FluxSample> sets[3];
  const int count = static_cast<int>(members.size());
  for (int r = 0; r < 3; ++r) {
    std::seed_seq seed{ sequence, static_cast<unsigned>(r), 0x81ac3701u };
    std::mt19937 rng(seed);
    auto& samples = sets[r];
    samples.reserve(draws);
    for (int j = 0; j < count; ++j) {
      Transport transport(members[j], index);
      if (!SamplePath(transport, proposal, density, draws / count + (j < draws % count), rng, stop, samples)) {
        if (stop.Stopped()) {
          out.status = FluxStatus::kCancelled;
        }
        return out;
      }
    }
    for (const auto& sample : samples) {
      out.power[r] += sample.weight;
    }
    if (out.power[r] > 0) {
      double sum_square = 0;
      for (const auto& sample : samples) {
        const double fraction = sample.weight / out.power[r];
        sum_square += fraction * fraction;
      }
      out.effective[r] = 1 / sum_square;
    }
  }
  const auto bounds = std::minmax_element(out.power, out.power + 3);
  if (*bounds.second == 0) {
    out.status = FluxStatus::kNoPower;
    return out;
  }
  if (!std::isfinite(*bounds.second) || *bounds.first * 1.12 < *bounds.second ||
      *std::min_element(out.effective, out.effective + 3) < 2048) {
    return out;
  }
  const SkyField field(sets[0]);
  std::vector<std::pair<double, double>> ranked;
  ranked.reserve(sets[1].size());
  for (const auto& sample : sets[1]) {
    ranked.emplace_back(field.Score(sample.sky), sample.weight);
  }
  std::sort(ranked.rbegin(), ranked.rend());
  double sum = 0;
  for (const auto& pair : ranked) {
    sum += pair.second;
    if (sum >= .90 * out.power[1]) {
      out.threshold = pair.first;
      break;
    }
  }
  out.fitted = Coverage(field, sets[1], out.threshold, out.power[1]);
  out.checked = Coverage(field, sets[2], out.threshold, out.power[2]);
  if (stop.Stopped()) {
    out.status = FluxStatus::kCancelled;
    return out;
  }
  if (out.threshold > 0 && std::abs(out.fitted - .90) <= .02 && std::abs(out.checked - .90) <= .02) {
    field.Extract(out);
    if (!out.segments.empty()) {
      out.status = FluxStatus::kResolved;
    }
  }
  return out;
}

}  // namespace lumice::analytic
