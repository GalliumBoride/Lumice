#ifndef LUMICE_CORE_LAMP_APERTURE_SHARED_HPP_
#define LUMICE_CORE_LAMP_APERTURE_SHARED_HPP_

#include <cmath>
#include <type_traits>

#include "core/lamp_aperture.hpp"

namespace lumice {
namespace lamp_clip {
namespace dv = divergent;
constexpr int kFaces = 20;
constexpr int kVertices = 12;

// The regular 4-bit encoding uses at most 28 bits. Mark a general
// literal with bit 31. Its one-based compact face IDs are digits in
// base 21, so even the longest 7-hit sequence fits the remaining bits.
constexpr uint32_t kWide = 1u << 31;
constexpr uint32_t kRadix = kFaces + 1;
static_assert(dv::kLampMaxHits == 7 && kRadix == 21 && 1801088541u < kWide);
LM_FN uint32_t Pack(uint64_t bytes) {
  if (bytes == 0) {
    return 0;
  }
  uint32_t value = 0, place = 1;
  while (bytes) {
    value += static_cast<uint32_t>(bytes & 255u) * place;
    place *= kRadix;
    bytes >>= 8;
  }
  return value | kWide;
}
LM_FN uint32_t First(uint32_t value) {
  return (value & kWide) ? ((value & ~kWide) % kRadix) - 1u : dv::LampEntryPolygon(value);
}
LM_FN uint32_t Rest(uint32_t value) {
  return (value & kWide) ? (((value & ~kWide) / kRadix) | kWide) : (value >> 4);
}

// The wide encoding keeps its tag after consuming its final base-21 digit.
LM_FN bool Finished(uint32_t value) {
  return (value & ~kWide) == 0;
}

constexpr double kPi = 3.14159265358979323846;
struct Vector3 {
  double x, y, z;
  LM_FN Vector3 operator+(Vector3 v) const { return { x + v.x, y + v.y, z + v.z }; }
  LM_FN Vector3 operator-(Vector3 v) const { return { x - v.x, y - v.y, z - v.z }; }
  LM_FN Vector3 operator*(double f) const { return { x * f, y * f, z * f }; }
};
LM_FN double Inner(Vector3 a, Vector3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
LM_FN Vector3 Product(Vector3 a, Vector3 b) {
  return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
LM_FN Vector3 Unit(Vector3 v) {
  return v * (1 / ::sqrt(Inner(v, v)));
}
LM_FN Vector3 Read(const float* f) {
  return { f[0], f[1], f[2] };
}
LM_FN void Write(Vector3 v, float* f) {
  f[0] = static_cast<float>(v.x);
  f[1] = static_cast<float>(v.y);
  f[2] = static_cast<float>(v.z);
}
struct Plane {
  Vector3 normal;
  double offset;
};
struct Face {
  Vector3 center, normal, tangent, up;
  int count;
  Vector3 vertices[kVertices];
  Plane edges[kVertices];
};
struct Member {
  uint64_t literal;
  dv::LampGuide guide;
};
struct Point2 {
  double x, y;
};

// Clipping by one line adds at most one corner to a convex polygon.
// Each subsequent hit contributes at most one forward test and one
// half-space per edge of its polygon.
constexpr int kCapacity = kVertices + (dv::kLampMaxHits - 1) * (1 + kVertices);
struct Polygon {
  int count = 0;
  Point2 p[kCapacity];
  LM_FN bool Clip(double b, double x, double y) {
    Point2 tmp[kCapacity];
    int size = 0;
    auto eval = [&](Point2 q) { return b + x * q.x + y * q.y; };
    auto prev = p[count - 1];
    double a = eval(prev);
    for (int j = 0; j < count; ++j) {
      auto next = p[j];
      double c = eval(next);
      if ((a < 0 && c > 0) || (c < 0 && a > 0)) {
        const double fraction = a / (a - c);
        if (size == kCapacity) {
          return false;
        }
        tmp[size++] = { prev.x + fraction * (next.x - prev.x), prev.y + fraction * (next.y - prev.y) };
      }
      if (c <= 0) {
        if (size == kCapacity) {
          return false;
        }
        tmp[size++] = next;
      }
      a = c;
      prev = next;
    }
    if (size < 3) {
      return false;
    }
    count = size;
    for (int j = 0; j < count; ++j) {
      p[j] = tmp[j];
    }
    return true;
  }
  LM_FN double Area() const {
    double twice = 0;
    for (int j = 2; j < count; ++j) {
      twice += (p[j - 1].x - p[0].x) * (p[j].y - p[0].y) - (p[j - 1].y - p[0].y) * (p[j].x - p[0].x);
    }
    return ::fabs(twice) * 0.5;
  }
};
LM_FN Polygon Entry(const Face& face) {
  Polygon poly;
  for (int i = 0; i < face.count; ++i) {
    const auto d = face.vertices[i] - face.center;
    poly.p[poly.count++] = { Inner(d, face.tangent), Inner(d, face.up) };
  }
  return poly;
}

// Scalar power Fresnel for a lossless interface. At critical incidence
// reflection is one. This function only influences the sampling density.
LM_FN double Reflect(double normal, double n2) {
  const double disc = normal * normal - (n2 - 1);
  if (disc <= 0) {
    return 1;
  }
  const double c = ::sqrt(disc);
  const double s = (normal - c) / (normal + c), p = (normal - n2 * c) / (normal + n2 * c);
  return 0.5 * (s * s + p * p);
}

}  // namespace lamp_clip

// One immutable upload for each deterministic shape and filter. No host
// pointers and no allocation or guide construction on the per-ray path.
struct LampAperture {
  lamp_clip::Face faces[lamp_clip::kFaces];
  uint32_t member_cdf[kLampUnionCapacity + 1];
  uint32_t face_count = 0;
  uint32_t member_count = 0;
  double half_surface = 0;
  bool guided = false;
  lamp_clip::Member members[kLampUnionCapacity];
};
static_assert(std::is_trivially_copyable_v<LampAperture> && std::is_standard_layout_v<LampAperture>);

namespace lamp_clip {
LM_FN ApertureSample Evaluate(const LampAperture& plan, uint32_t member, double n, double z, double t) {
  if (member >= plan.member_count || !(n > 1 && z * z + t * t < 1)) {
    return {};
  }
  const auto literal = plan.members[member].literal;
  const Face& entry = plan.faces[(literal & 255) - 1];
  const double q = ::sqrt(n * n - z * z - t * t);
  const auto lateral = entry.tangent * t + entry.up * z;
  auto d = lateral - entry.normal * q;
  double power = 1 - Reflect(q, n * n);
  auto poly = Entry(entry);
  // Contact P(x,y) = origin + x*X + y*Y in entry-face coordinates.
  Vector3 origin = entry.center, X = entry.tangent, Y = entry.up;
  for (auto word = literal >> 8; word; word >>= 8) {
    const Face& target = plan.faces[(word & 255) - 1];
    const auto N = target.normal;
    const double den = Inner(d, N);
    if (!(den > 0)) {
      return {};
    }
    const double time = Inner(target.center - origin, N) / den, tx = -Inner(X, N) / den, ty = -Inner(Y, N) / den;
    if (!poly.Clip(-time, -tx, -ty)) {
      return {};
    }
    origin = origin + d * time;
    X = X + d * tx;
    Y = Y + d * ty;
    for (int j = 0; j < target.count; ++j) {
      const auto& edge = target.edges[j];
      const auto v = edge.normal;
      if (!poly.Clip(Inner(v, origin) - edge.offset, Inner(v, X), Inner(v, Y))) {
        return {};
      }
    }
    double r = Reflect(den, n * n);
    power *= (word >> 8) ? r : 1 - r;
    d = d - N * (2 * den);
  }
  ApertureSample result{};
  result.area = poly.Area();
  if (!(result.area > 0)) {
    return {};
  }
  result.transmission = power;
  result.literal = literal;
  double x = 0, y = 0;
  for (int i = 0; i < poly.count; ++i) {
    x += poly.p[i].x;
    y += poly.p[i].y;
  }
  Write(entry.center + entry.tangent * (x / poly.count) + entry.up * (y / poly.count), result.position);
  Write(lateral - entry.normal * ::sqrt(1 - z * z - t * t), result.direction);
  return result;
}

struct Direction {
  double z, t, jacobian;
};
LM_FN Direction Disk(double u, double v) {
  double z = 2 * u - 1, width = ::sqrt(::fmax(0., 1 - z * z));
  return { z, (2 * v - 1) * width, 4 * width };
}

LM_FN float Sample(const LampAperture& plan, float index, lm_pcg::PcgStream& stream, float* dir, float* point,
                   uint64_t& literal) {
  literal = 0;
  const auto size = plan.member_count;
  // Exact marginal mass for a finite-grid member draw.
  const auto ticket = static_cast<uint32_t>(lm_pcg::pcg_uniform(stream) * lm_pcg::kUniformCount);
  const auto j = dv::LampCdfIndex(plan.member_cdf, size, ticket);
  const double inverse_member = double(lm_pcg::kUniformCount) / double(plan.member_cdf[j + 1] - plan.member_cdf[j]);
  const auto draw = plan.guided ? dv::DrawLampCell(plan.members[j].guide, stream) :
                                  dv::LampDraw{ dv::OpenUniform(stream), dv::OpenUniform(stream), 1 };
  const auto w = Disk(draw.u, draw.v);
  auto e = Evaluate(plan, j, index, w.z, w.t);
  if (!e.literal) {
    return 0;
  }
  literal = e.literal;
  for (int i = 0; i < 3; ++i) {
    point[i] = e.position[i];
    dir[i] = e.direction[i];
  }
  // The normal trace verifies the representative and charges every
  // Fresnel term exactly once, including the last-face transmission.
  return static_cast<float>(e.area * inverse_member * draw.inverse_pdf * w.jacobian / (4 * kPi * plan.half_surface));
}

}  // namespace lamp_clip
}  // namespace lumice
#endif  // LUMICE_CORE_LAMP_APERTURE_SHARED_HPP_
