#include "core/lamp_aperture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include "core/crystal.hpp"
#include "core/device_filter_desc.hpp"
#include "core/lamp_aperture_shared.hpp"
#include "core/trace_ops.hpp"

namespace lumice {
namespace {
namespace dv = divergent;
using lamp_clip::Disk;
using lamp_clip::Entry;
using lamp_clip::Face;
using lamp_clip::Inner;
using lamp_clip::Product;
using lamp_clip::Read;
using lamp_clip::Reflect;
using lamp_clip::Unit;
using lamp_clip::Vector3;
static_assert(kCrystalGeomMaxFaces == lamp_clip::kFaces && kCrystalGeomMaxVtxPerFace == lamp_clip::kVertices);

// Keep all of [0,1]^2. Allocate half of each axis to the witness envelope,
// and at least 1/512 per bin. Dyadic knots give >= 2 uniform tickets per
// cell at 24 bits, even far from a seed or at a different wavelength.
struct SeedBox {
  double u0 = 1, u1 = 0, v0 = 1, v1 = 0;
  void Add(double u, double v) {
    if (u > 0 && u < 1 && v > 0 && v < 1) {
      u0 = std::min(u0, u);
      u1 = std::max(u1, u);
      v0 = std::min(v0, v);
      v1 = std::max(v1, v);
    }
  }
};

void Knots(float* edges, double lo, double hi) {
  constexpr auto grid = dv::kLampGrid;
  static_assert(grid == 32);
  for (uint32_t i = 0; i <= grid; ++i) {
    edges[i] = float(i) / grid;
  }
  if (hi < lo || hi - lo > 0.45) {
    return;
  }
  // Truncate each tail independently. A lobe at the rim can be in
  // either the first or the last eight bins.
  const auto a = std::clamp(std::floor(1024 * lo) - 24, 16., 960.) / 1024;
  const auto b = std::clamp(std::ceil(1024 * hi) + 24, 64., 1008.) / 1024;
  for (int i = 0; i <= 8; ++i) {
    edges[i] = static_cast<float>(a * i / 8);
    edges[grid - i] = static_cast<float>(1 - (1 - b) * i / 8);
  }
  for (int i = 1; i < 16; ++i) {
    edges[8 + i] = static_cast<float>(a + (b - a) * i / 16);
  }
}

template <class Weight>
dv::LampGuide Guide(const SeedBox& box, Weight weight, double& integral) {
  dv::LampGuide result{};
  Knots(result.u_edges, box.u0, box.u1);
  Knots(result.v_edges, box.v0, box.v1);
  std::array<double, dv::kLampCells> sum{}, uniform{};
  double volume = 0;
  double total = 0;
  for (uint32_t i = 0; i < dv::kLampCells; ++i) {
    const auto a = i / dv::kLampGrid, b = i % dv::kLampGrid;
    const double du = result.u_edges[a + 1] - result.u_edges[a];
    const double dv_cell = result.v_edges[b + 1] - result.v_edges[b];
    const double area = du * dv_cell;
    volume += area;
    uniform[i] = volume;
    const double w = area * weight(result.u_edges[a] + du * 0.5, result.v_edges[b] + dv_cell * 0.5);
    if (w > 0 && std::isfinite(w)) {
      total += w;
    }
    sum[i] = total;
  }
  // Reserve 1/32 uniform mass even if a very thin lobe misses all centers.
  for (uint32_t i = 1; i <= dv::kLampCells; ++i) {
    const double u = uniform[i - 1];
    const double mass = total > 0 ? (u + 31 * sum[i - 1] / total) / 32 : u;
    result.cdf[i] = static_cast<uint32_t>(std::round(mass * lm_pcg::kUniformCount));
  }
  integral = total;
  return result;
}

// The guide estimates transmitted aperture, not visibility at the eye.
// Keep a quarter of the member mass uniform, including for a zero estimate.
// For an unguided or single-orbit plan, preserve the old integer partition.
void MemberCdf(const double* weights, uint32_t count, uint32_t* cdf) {
  constexpr auto tickets = lm_pcg::kUniformCount;
  static_assert(kLampUnionCapacity * 4 < tickets);
  double total = 0;
  if (weights) {
    for (uint32_t i = 0; i < count; ++i) {
      total += weights[i];
    }
  }
  cdf[0] = 0;
  double sum = 0;
  for (uint32_t i = 1; i < count; ++i) {
    if (total > 0 && std::isfinite(total)) {
      sum += weights[i - 1];
      cdf[i] = static_cast<uint32_t>(std::round(tickets * (double(i) / count + 3 * (sum / total)) / 4));
    } else {
      cdf[i] = static_cast<uint32_t>((uint64_t(i) * tickets + count - 1) / count);
    }
  }
  cdf[count] = tickets;
}
}  // namespace

uint32_t LampMemberCount(const LampAperture& plan) {
  return plan.member_count;
}

ApertureSample EvaluateAperture(const LampAperture& plan, uint32_t member, double n, double z, double t) {
  return lamp_clip::Evaluate(plan, member, n, z, t);
}

std::shared_ptr<const LampAperture> MakeLampAperture(const Crystal& crystal, const DeviceFilterDesc& filter,
                                                     float index, bool guide, const LampSeeds& seeds,
                                                     const ComplexFilterParam* compound) {
  const auto paths = ExpandLampLiterals(crystal, filter, compound);
  if (paths.empty()) {
    return {};
  }
  const auto& geom = crystal.CfGeom();
  if (geom.face_cnt != 8 && geom.face_cnt != 20) {
    return {};
  }
  auto plan = std::make_shared<LampAperture>();
  plan->guided = guide;
  for (int j = 0; j < geom.face_cnt; ++j) {
    if (!geom.face_present[j]) {
      continue;
    }
    Face face{};
    const int count = geom.face_vtx_cnt[j];
    if (count < 3 || count > kCrystalGeomMaxVtxPerFace) {
      return {};
    }
    face.count = count;
    face.normal = Unit(Read(geom.face_normal + 3 * j));
    const auto n = face.normal;
    face.tangent = n.x == 0 && n.y == 0 ? Vector3{ 1, 0, 0 } : Unit({ -n.y, n.x, 0 });
    face.up = Product(face.normal, face.tangent);
    for (int i = 0; i < count; ++i) {
      auto pos = Read(geom.face_vtx + 3 * (j * kCrystalGeomMaxVtxPerFace + i));
      face.vertices[i] = pos;
      face.center = face.center + pos * (1. / count);
    }
    for (int i = 0; i < count; ++i) {
      auto a = face.vertices[i], b = face.vertices[(i + 1) % count];
      auto outward = Product(b - a, n);
      if (Inner(outward, face.center - a) > 0) {
        outward = outward * (-1);
      }
      face.edges[i] = { outward, Inner(outward, a) };
    }
    plan->half_surface += 0.5 * Entry(face).Area();
    plan->faces[plan->face_count++] = face;
  }
  if (!(plan->half_surface > 0) || plan->face_count != crystal.PolygonFaceCount()) {
    return {};
  }
  std::array<double, kLampUnionCapacity> weights{};
  for (const auto& path : paths) {
    uint64_t word = 0;
    for (size_t i = 0; i < path.size(); ++i) {
      size_t poly = 0;
      while (poly < plan->face_count && crystal.GetFn(static_cast<IdType>(poly)) != path[i]) {
        ++poly;
      }
      if (poly == plan->face_count) {
        word = 0;
        break;
      }
      word |= (uint64_t(poly) + 1) << (i * 8);
    }
    if (!word) {
      continue;  // Missing finite face, so this member has zero area.
    }
    const auto idx = LampMemberCount(*plan);
    if (idx >= kLampUnionCapacity) {
      return {};
    }
    plan->members[idx].literal = word;
    ++plan->member_count;
    if (guide) {
      SeedBox box;
      for (const auto& seed : seeds) {
        const double z = seed[0], t = seed[1];
        box.Add((z + 1) * 0.5, (t / std::sqrt(1 - z * z) + 1) * 0.5);
      }
      plan->members[idx].guide = Guide(
          box,
          [&](double u, double v) {
            auto w = Disk(u, v);
            auto e = EvaluateAperture(*plan, idx, index, w.z, w.t);
            return w.jacobian * e.area * e.transmission;
          },
          weights[idx]);
    }
  }
  if (!plan->member_count) {
    return {};
  }
  MemberCdf(compound && guide ? weights.data() : nullptr, plan->member_count, plan->member_cdf);
  return plan;
}

float SampleAperture(const LampAperture& plan, float index, lm_pcg::PcgStream& stream, float* dir, float* point,
                     uint64_t& literal) {
  return lamp_clip::Sample(plan, index, stream, dir, point, literal);
}

namespace {
dv::LampGuide RegularGuide(const Crystal& crystal, const dv::LampPath& path, float height, float index,
                           const LampSeeds& seeds, double& integral) {
  const auto zr = dv::LampZRange(path, index);
  SeedBox box;
  for (const auto& seed : seeds) {
    const float z = seed[0], t = seed[1];
    const auto tr = dv::LampTRange(path, index, z);
    if (zr.hi > zr.lo && tr.hi > tr.lo) {
      const double u = ((path.z_sign < 0 ? -z : z) - zr.lo) / (zr.hi - zr.lo);
      const double v = (t - tr.lo) / (tr.hi - tr.lo);
      box.Add(u, path.sin_lo + path.sin_hi < 0 ? 1 - v : v);
    }
  }
  return Guide(
      box,
      [&](double u, double v) -> double {
        if (zr.hi <= zr.lo) {
          return 0;
        }
        const float z = static_cast<float>((zr.lo + (zr.hi - zr.lo) * u) * (path.z_sign < 0 ? -1 : 1));
        const auto tr = dv::LampTRange(path, index, z);
        if (tr.hi <= tr.lo) {
          return 0;
        }
        const float t = static_cast<float>(tr.lo + (tr.hi - tr.lo) * (path.sin_lo + path.sin_hi < 0 ? 1 - v : v));
        dv::LampVertex point{};
        const auto area = dv::LampEntryArea(path, height, index, z, t, point);
        if (!(area > 0 && double(z) * z + double(t) * t < 1)) {
          return 0;
        }
        const double n2 = double(index) * index;
        double q = std::sqrt(n2 - double(z) * z - double(t) * t);
        Vector3 d{ -q * path.nx - t * path.ny, -q * path.ny + t * path.nx, z };
        double power = 1 - Reflect(q, n2);
        for (auto word = path.polygons >> 4; word; word >>= 4) {
          const auto normal = Read(crystal.GetPolygonFaceNormal() + 3 * ((word & 15) - 1));
          const double dot = Inner(d, normal);
          if (dot <= 0) {
            return 0;
          }
          const double r = Reflect(dot, n2);
          power *= (word >> 4) ? r : 1 - r;
          d = d - normal * (2 * dot);
        }
        return area * power * (zr.hi - zr.lo) * (tr.hi - tr.lo);
      },
      integral);
}
}  // namespace

divergent::LampGuide MakeLampGuide(const Crystal& crystal, const dv::LampPlan& plan, float index,
                                   const LampSeeds& seeds) {
  double integral = 0;
  return plan.count ? RegularGuide(crystal, plan.paths[0], plan.height, index, seeds, integral) : dv::LampGuide{};
}

void BuildLampGuides(const Crystal& crystal, const dv::LampPlan& plan, float index, const LampSeeds& seeds, bool guided,
                     bool compound, LampGuideSet& out) {
  out.member_cdf[plan.count] = 0;
  out.tables[0].cdf[dv::kLampCells] = 0;
  if (!compound) {
    if (guided) {
      out.tables[0] = MakeLampGuide(crystal, plan, index, seeds);
    }
    return;
  }
  std::array<double, dv::kLampMaxPaths> weights{};
  if (guided) {
    for (uint32_t i = 0; i < plan.count; ++i) {
      out.tables[i] = RegularGuide(crystal, plan.paths[i], plan.height, index, seeds, weights[i]);
    }
  }
  MemberCdf(guided ? weights.data() : nullptr, plan.count, out.member_cdf);
}
}  // namespace lumice
