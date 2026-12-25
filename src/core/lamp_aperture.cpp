#include "core/lamp_aperture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <variant>

#include "config/filter_config.hpp"
#include "core/crystal.hpp"
#include "core/device_filter_desc.hpp"
#include "core/lamp_transmission.hpp"
#include "core/trace_ops.hpp"

namespace lumice {
namespace {
namespace ap = aperture;
using divergent::Vec3;
static_assert(ap::kMaxFaces == kCrystalGeomMaxFaces && ap::kMaxCorners == kCrystalGeomMaxVtxPerFace);

Vec3 ReadVec(const float* p) {
  return { p[0], p[1], p[2] };
}

}  // namespace

bool FillLampFaces(const Crystal& crystal, ap::Face (&faces)[ap::kMaxFaces], float& half_surface) {
  const auto& geom = crystal.CfGeom();
  uint32_t count = 0;
  double surface = 0, open[3] = {};
  std::fill(std::begin(faces), std::end(faces), ap::Face{});
  for (int slot = 0; slot < geom.face_cnt; ++slot) {
    if (!geom.face_present[slot]) {
      continue;
    }
    // The trace numbers polygons in this same order.
    const int corners = geom.face_vtx_cnt[slot];
    if (corners < 3 || count >= crystal.PolygonFaceCount() ||
        crystal.GetFn(static_cast<IdType>(count)) != static_cast<IdType>(geom.face_number[slot])) {
      return false;
    }
    auto& face = faces[count++];
    face.count = static_cast<uint32_t>(corners);
    face.normal = divergent::Unit(ReadVec(geom.face_normal + 3 * slot));
    const auto& n = face.normal;
    face.tangent = n.x == 0 && n.y == 0 ? divergent::Vec3{ 1, 0, 0 } : divergent::Unit({ -n.y, n.x, 0 });
    face.up = divergent::Cross(n, face.tangent);
    const float* first = geom.face_vtx + 3 * slot * kCrystalGeomMaxVtxPerFace;
    for (int i = 0; i < corners; ++i) {
      face.center = ap::AddScaled(face.center, ReadVec(first + 3 * i), 1.0f / static_cast<float>(corners));
    }
    double twice = 0;
    for (int i = 0; i < corners; ++i) {
      const auto a = ReadVec(first + 3 * i), b = ReadVec(first + 3 * ((i + 1) % corners));
      const auto from_center = ap::AddScaled(a, face.center, -1);
      face.corners[i] = { divergent::Dot(from_center, face.tangent), divergent::Dot(from_center, face.up) };
      auto outward = divergent::Unit(divergent::Cross(ap::AddScaled(b, a, -1), n));
      if (divergent::Dot(outward, from_center) < 0) {
        outward = { -outward.x, -outward.y, -outward.z };
      }
      // The corners are good to about 2e-5, so an edge that short may point
      // anywhere. Resting on the whole face, it cannot cut into it.
      float offset = divergent::Dot(outward, a);
      for (int k = 0; k < corners; ++k) {
        offset = std::max(offset, divergent::Dot(outward, ReadVec(first + 3 * k)));
      }
      face.edges[i] = { outward, offset };
      if (i > 0) {
        const auto &p = face.corners[i - 1], &q = face.corners[i], &o = face.corners[0];
        twice += double(p.x - o.x) * (q.y - o.y) - double(p.y - o.y) * (q.x - o.x);
      }
    }
    const double area = 0.5 * std::abs(twice);
    surface += area;
    open[0] += area * n.x;
    open[1] += area * n.y;
    open[2] += area * n.z;
  }
  half_surface = static_cast<float>(0.5 * surface);
  // The faces of a closed solid, each times its outward normal, add up to zero.
  // The solver can drop a face of an irregular pyramid. The trace then runs on
  // through the hole, where these polygons would end it.
  const double hole = std::sqrt(open[0] * open[0] + open[1] * open[1] + open[2] * open[2]);
  return count > 0 && count == crystal.PolygonFaceCount() && half_surface > 0 && hole < 1e-3 * surface;
}

namespace {

uint32_t PackSequence(const Crystal& crystal, const std::vector<IdType>& path) {
  uint32_t word = 0, place = 1;
  for (const auto label : path) {
    uint32_t polygon = 0;
    while (polygon < crystal.PolygonFaceCount() && crystal.GetFn(static_cast<IdType>(polygon)) != label) {
      ++polygon;
    }
    if (polygon == crystal.PolygonFaceCount()) {
      return 0;  // This crystal lacks the face, so nothing can follow the path.
    }
    word += (polygon + 1) * place;
    place *= ap::kRadix;
  }
  return word;
}

struct Box {
  ap::Span u{ 1, 0 }, v{ 1, 0 };
  bool Empty() const { return !(u.lo < u.hi); }
};

void Extend(ap::Span& span, float lo, float hi) {
  span = { std::min(span.lo, lo), std::max(span.hi, hi) };
}

bool InMiddle(uint32_t row_or_column) {
  return row_or_column > 0 && row_or_column + 1 < ap::kGrid;
}

// Bounds of the directions that follow `word` at index `n`, on the unit square.
// Some paths pass within a millionth of the square, so halve the patches that
// may hold one until they outline it.
Box FindDirections(const ap::Plan& plan, uint32_t word, float n) {
  struct Patch {
    float u, v;  // Center.
  };
  constexpr int kStart = 16, kMaxDepth = 9;
  constexpr size_t kEnough = 256;
  float half = 0.5f / kStart;
  std::vector<Patch> patches, kept;
  for (int i = 0; i < kStart * kStart; ++i) {
    patches.push_back(
        { static_cast<float>(2 * (i / kStart) + 1) * half, static_cast<float>(2 * (i % kStart) + 1) * half });
  }
  for (int depth = 0;; ++depth) {
    kept.clear();
    for (const auto& p : patches) {
      const auto center = ap::ToDisk(p.u, p.v);
      float spread = 0;
      for (const float su : { -half, half }) {
        for (const float sv : { -half, half }) {
          const auto corner = ap::ToDisk(p.u + su, p.v + sv);
          spread = std::max(spread, std::hypot(corner.t - center.t, corner.z - center.z));
        }
      }
      const auto beam = ap::Evaluate(plan.faces, word, n, center.t, center.z, spread);
      if (beam.area > 0 && beam.transmission > 0) {
        kept.push_back(p);
      }
    }
    if (kept.size() >= kEnough || depth == kMaxDepth) {
      break;
    }
    half *= 0.5f;
    patches.clear();
    for (const auto& p : kept) {
      for (const float su : { -half, half }) {
        for (const float sv : { -half, half }) {
          patches.push_back({ p.u + su, p.v + sv });
        }
      }
    }
  }
  Box box;
  for (const auto& p : kept) {
    Extend(box.u, p.u - half, p.u + half);
    Extend(box.v, p.v - half, p.v + half);
  }
  return box;
}

// Fill `guide` with the transmitted entry area over the square, before any
// placement at the lamp. Returns its integral, averaged over the indices.
double FillGuide(const ap::Plan& plan, uint32_t word, ap::Guide& guide) {
  std::array<Box, ap::kIndices> boxes;
  for (uint32_t k = 0; k < ap::kIndices; ++k) {
    boxes[k] = FindDirections(plan, word, plan.indices[k]);
  }
  std::array<double, ap::kCells> area{}, table{};
  double total = 0, filled = 0;
  for (uint32_t k = 0; k < ap::kIndices; ++k) {
    // A path can close before the end of the spectrum. Follow it from where it
    // is still open.
    const auto open = std::find_if(boxes.begin(), boxes.end(), [](const Box& box) { return !box.Empty(); });
    const auto& nearest = !boxes[k].Empty() ? boxes[k] : (!boxes[1].Empty() || open == boxes.end() ? boxes[1] : *open);
    guide.u[k] = nearest.Empty() ? ap::Span{ 0, 1 } : nearest.u;
    guide.v[k] = nearest.Empty() ? ap::Span{ 0, 1 } : nearest.v;
    std::array<double, ap::kCells> at_index{};
    double sum = 0;
    for (uint32_t i = 0; i < ap::kCells; ++i) {
      const uint32_t row = i / ap::kGrid, column = i % ap::kGrid;
      const float u = ap::CellEdge(guide.u[k], row), v = ap::CellEdge(guide.v[k], column);
      const float du = ap::CellEdge(guide.u[k], row + 1) - u, dv = ap::CellEdge(guide.v[k], column + 1) - v;
      area[i] += double(du) * dv / ap::kIndices;
      if (InMiddle(row) && InMiddle(column)) {
        const auto disk = ap::ToDisk(u + 0.5f * du, v + 0.5f * dv);
        const auto beam = ap::Evaluate(plan.faces, word, plan.indices[k], disk.t, disk.z);
        at_index[i] = double(du) * dv * disk.jacobian * beam.area * beam.transmission;
        sum += at_index[i];
      }
    }
    for (uint32_t i = 0; sum > 0 && i < ap::kCells; ++i) {
      table[i] += at_index[i] / sum;
    }
    filled += sum > 0 ? 1 : 0;
    total += sum / ap::kIndices;
  }
  // Some draws ignore the table, whose midpoints can miss what a corner of the
  // cell has, and some ignore the bounds. Every cell keeps at least one ticket.
  constexpr double kMiddleShare = 0.1, kSquareShare = 0.02;
  constexpr double kMiddleCells = double(ap::kGrid - 2) * (ap::kGrid - 2);
  constexpr double kTickets = lm_pcg::kUniformCount - ap::kCells;
  double sum = 0;
  for (uint32_t i = 0; i < ap::kCells; ++i) {
    guide.cdf[i] = i + static_cast<uint32_t>(std::llround(kTickets * std::min(1.0, sum)));
    const bool middle = InMiddle(i / ap::kGrid) && InMiddle(i % ap::kGrid);
    const double even = middle ? 1 / kMiddleCells : 0;
    sum += kSquareShare * area[i] + kMiddleShare * even +
           (1 - kSquareShare - kMiddleShare) * (filled > 0 ? table[i] / filled : even);
  }
  guide.cdf[ap::kCells] = lm_pcg::kUniformCount;
  return total;
}

// Share the draws between the sequences by what they pass, and keep a quarter
// of them even: the transmitted area says nothing about the view.
void FillTables(ap::Plan& plan) {
  std::vector<double> mass;
  for (uint32_t i = 0; i < plan.count; ++i) {
    mass.push_back(FillGuide(plan, plan.sequences[i].word, plan.sequences[i].guide));
  }
  const double total = std::accumulate(mass.begin(), mass.end(), 0.0);
  double sum = 0;
  for (uint32_t i = 0; i < plan.count; ++i) {
    const double even = double(i) / plan.count;
    plan.cdf[i] = static_cast<uint32_t>(
        std::llround(lm_pcg::kUniformCount * (total > 0 ? 0.25 * even + 0.75 * sum / total : even)));
    sum += mass[i];
  }
  plan.cdf[plan.count] = lm_pcg::kUniformCount;
}

// Whether two plans differ in their tables at most.
bool SameProblem(const ap::Plan& a, const ap::Plan& b) {
  return std::memcmp(&a, &b, offsetof(ap::Plan, cdf)) == 0 &&
         std::equal(a.sequences, a.sequences + a.count, b.sequences,
                    [](const ap::Sequence& x, const ap::Sequence& y) { return x.word == y.word; });
}

}  // namespace

std::vector<std::vector<IdType>> LampFaceSequences(const Crystal& crystal, const FilterConfig& config,
                                                   const DeviceFilterDesc& filter) {
  std::vector<std::vector<IdType>> paths;
  if (filter.action != FilterConfig::kFilterIn || filter.fn_period != kHexagonalFnPeriod) {
    return paths;
  }
  const auto append = [&](const DeviceFilterDesc& term) {
    if (term.type != kDeviceFilterTypeRaypath || term.canonical_len < 2 || term.canonical_len > ap::kMaxHits) {
      return false;
    }
    const std::vector<IdType> path(term.canonical_bytes, term.canonical_bytes + term.canonical_len);
    // Expanding needs legal labels. Leave malformed ones to the ordinary trace.
    if (!std::all_of(path.begin(), path.end(), [](IdType fn) { return IsLegalFace(CrystalKind::kPyramid, fn); })) {
      return false;
    }
    // Invert the exact descriptor consumed by the emit gate, not a second
    // inference about symmetry from the sampled geometry or orientation.
    const GeometricSymmetry geom{ term.shape_p_step, term.shape_d_mirror_mask, term.shape_b_applicable != 0 };
    const auto orbit = ExpandRaypathByPeriod(path, term.symmetry, term.sigma_a, term.d_applicable != 0,
                                             term.p_applicable ? PRotationSet::Full() : PRotationSet::Identity(),
                                             term.b_applicable != 0, term.fn_period, geom);
    paths.insert(paths.end(), orbit.begin(), orbit.end());
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    return !orbit.empty() && paths.size() <= ap::kMaxSequences;
  };
  bool bounded = false;
  const auto* compound = std::get_if<ComplexFilterParam>(&config.param_);
  if (filter.type == kDeviceFilterTypeRaypath) {
    bounded = append(filter);
  } else if (filter.type == kDeviceFilterTypeComplex && compound != nullptr && !compound->filters_.empty()) {
    bounded = std::all_of(compound->filters_.begin(), compound->filters_.end(), [&](const auto& clause) {
      return std::any_of(clause.begin(), clause.end(), [&](const auto& term) {
        return std::holds_alternative<RaypathFilterParam>(term.second) &&
               append(detail::BuildComplexSubDesc(term.second, crystal, filter));
      });
    });
  }
  if (!bounded) {
    paths.clear();
  }
  return paths;
}

LampAperture MakeLampAperture(const CrystalParam& param, const Crystal& crystal, const FilterConfig& config,
                              const DeviceFilterDesc& filter, const TransmissionPlan& integrated, size_t populations) {
  if (!IsDeterministic(param)) {
    return { nullptr, "requires a fixed crystal shape" };
  }
  const auto paths = LampFaceSequences(crystal, config, filter);
  if (paths.empty()) {
    return { nullptr, "requires a complete raypath of 2-7 hits in every clause" };
  }
  const auto plan = std::make_shared<ap::Plan>();
  // The directions that follow a long path can move by more than their own
  // extent over the visible range.
  constexpr std::array<float, ap::kIndices> kWavelengths{ 780, 550, 380 };
  for (uint32_t k = 0; k < ap::kIndices; ++k) {
    plan->indices[k] = crystal.GetRefractiveIndex(kWavelengths[k]);
  }
  if (!FillLampFaces(crystal, plan->faces, plan->half_surface)) {
    return { nullptr, "unsupported crystal geometry" };
  }
  std::vector<uint32_t> words, owned;
  for (const auto& path : paths) {
    const auto word = PackSequence(crystal, path);
    if (word != 0) {
      const bool own = path.size() <= 3 &&
                       divergent::OwnsExit(integrated.mask, integrated.pyramid_mask, static_cast<uint32_t>(path.size()),
                                           path[0], path[1], path.size() == 3 ? path[2] : 0);
      (own ? owned : words).push_back(word);
    }
  }
  if (words.empty()) {
    words = owned;
  }
  if (words.empty()) {
    return { nullptr, "no face sequence on this crystal" };
  }
  plan->count = static_cast<uint32_t>(words.size());
  for (size_t i = 0; i < words.size(); ++i) {
    plan->sequences[i].word = words[i];
  }
  // The tables take milliseconds and depend on the crystal and the paths alone,
  // so the pool's workers and a moving lamp ask for the same ones. Room for
  // fewer than the layer needs would drop each just before its next use.
  static std::mutex mu;
  static std::vector<std::shared_ptr<const ap::Plan>> kept;  // least recently used first
  std::lock_guard<std::mutex> lock(mu);
  const auto known =
      std::find_if(kept.begin(), kept.end(), [&](const auto& other) { return SameProblem(*other, *plan); });
  if (known != kept.end()) {
    std::rotate(known, known + 1, kept.end());
  } else {
    FillTables(*plan);
    while (kept.size() >= std::max<size_t>(8, populations)) {
      kept.erase(kept.begin());
    }
    kept.push_back(plan);
  }
  return { kept.back(), nullptr };
}

size_t LampApertureBytes(const ap::Plan& plan) {
  return offsetof(ap::Plan, sequences) + plan.count * sizeof(ap::Sequence);
}

}  // namespace lumice
