#ifndef LUMICE_LAMP_APERTURE_SHARED_H_
#define LUMICE_LAMP_APERTURE_SHARED_H_

#include "divergent_shared.h"

// Entry-area sampling of a finite set of face sequences on one convex crystal.
//
// All rays that share an incident direction and a face sequence leave in one
// direction with one Fresnel product. Their entry points fill a convex polygon
// on the entry face. A root therefore draws only the sequence and the
// direction: it is weighted by the exact area of that polygon and enters at one
// interior point, which stands for every point of it. The ordinary trace then
// follows that ray and charges the optics once.
namespace lumice {
namespace aperture {

LM_CONSTANT uint32_t kMaxFaces = 20;    // kCrystalGeomMaxFaces
LM_CONSTANT uint32_t kMaxCorners = 12;  // kCrystalGeomMaxVtxPerFace
LM_CONSTANT uint32_t kMaxHits = 7;      // Longest sequence that fits one word.
LM_CONSTANT uint32_t kMaxSequences = 96;

// One-based compact polygon indices in base kRadix, first hit in the lowest
// digit. Zero is both a rejected proposal and a finished sequence.
LM_CONSTANT uint32_t kRadix = kMaxFaces + 1u;
LM_FN uint32_t FirstPolygon(uint32_t word) {
  return word % kRadix - 1u;  // Zero maps to the unsigned invalid-face sentinel.
}
LM_FN uint32_t RestOfSequence(uint32_t word) {
  return word / kRadix;
}

using divergent::Cross;
using divergent::Dot;
using divergent::Vec3;

struct Point {
  float x, y;
};
struct Edge {
  Vec3 outward;
  float offset;
};
// Corners are relative to the centre, in the (tangent, up) frame.
struct Face {
  Vec3 center, normal, tangent, up;
  uint32_t count;
  Point corners[kMaxCorners];
  Edge edges[kMaxCorners];
};

// Piecewise-constant density over the unit square of ToDisk, for one sequence.
// The square is cut in three along each axis. The middle part spans [lo, hi],
// which holds every direction that follows the sequence, and has all cells but
// the outer two. Its bounds move with the refractive index and are given at the
// indices of the plan.
LM_CONSTANT uint32_t kGrid = 32;
LM_CONSTANT uint32_t kCells = kGrid * kGrid;
LM_CONSTANT uint32_t kIndices = 3;
struct Span {
  float lo, hi;
};
struct Guide {
  Span u[kIndices];
  Span v[kIndices];
  uint32_t cdf[kCells + 1];
};
struct Sequence {
  uint32_t word;
  Guide guide;
};
// Upload only the first `count` sequences.
struct Plan {
  uint32_t count;
  float half_surface;
  float indices[kIndices];  // Refractive, strictly increasing.
  Face faces[kMaxFaces];
  uint32_t cdf[kMaxSequences + 1];  // Marginal over the sequences.
  Sequence sequences[kMaxSequences];
};

LM_FN Span SpanAt(LM_CONSTANT_REF const Plan& plan, LM_CONSTANT_REF const Span* spans, float n) {
  const uint32_t k = n < plan.indices[1] ? 0u : 1u;
  const float s = LM_FMAX(0.0f, LM_FMIN(1.0f, (n - plan.indices[k]) / (plan.indices[k + 1u] - plan.indices[k])));
  return { spans[k].lo + s * (spans[k + 1u].lo - spans[k].lo), spans[k].hi + s * (spans[k + 1u].hi - spans[k].hi) };
}
// Lower edge of cell row or column `i`. i = kGrid closes the last one.
LM_FN float CellEdge(Span span, uint32_t i) {
  if (i == 0u || i == kGrid) {
    return i == 0u ? 0.0f : 1.0f;
  }
  return span.lo + (span.hi - span.lo) * (float(i - 1u) / float(kGrid - 2u));
}

LM_FN Vec3 AddScaled(Vec3 a, Vec3 b, float s) {
  return { a.x + b.x * s, a.y + b.y * s, a.z + b.z * s };
}

// A half-plane adds at most one corner. Each later hit cuts with the plane it
// must move towards and with every edge of its face.
LM_CONSTANT uint32_t kMaxPoints = kMaxCorners + (kMaxHits - 1u) * (1u + kMaxCorners);
struct Polygon {
  uint32_t count;
  Point p[kMaxPoints];
};

// Keep b + x*p.x + y*p.y <= 0. False once nothing with an area is left.
LM_FN bool Clip(LM_THREAD Polygon& poly, float b, float x, float y) {
  uint32_t outside = 0;
  for (uint32_t i = 0; i < poly.count; ++i) {
    outside += b + x * poly.p[i].x + y * poly.p[i].y > 0 ? 1u : 0u;
  }
  if (outside == 0u || outside == poly.count) {
    return outside == 0u;
  }
  Polygon out;
  out.count = 0;
  Point from = poly.p[poly.count - 1u];
  float a = b + x * from.x + y * from.y;
  for (uint32_t i = 0; i < poly.count; ++i) {
    const Point to = poly.p[i];
    const float c = b + x * to.x + y * to.y;
    if ((a < 0 && c > 0) || (a > 0 && c < 0)) {
      const float s = a / (a - c);
      out.p[out.count++] = { from.x + s * (to.x - from.x), from.y + s * (to.y - from.y) };
    }
    if (c <= 0) {
      out.p[out.count++] = to;
    }
    from = to;
    a = c;
  }
  poly.count = out.count;
  for (uint32_t i = 0; i < out.count; ++i) {
    poly.p[i] = out.p[i];
  }
  return out.count >= 3u;
}

// Unpolarized power reflection from inside the ice, `c` = cosine times n.
// It shapes the sampling density only; the trace charges the real optics.
LM_FN float Reflectance(float c, float n2) {
  const float d = c * c - (n2 - 1);
  if (d <= 0) {
    return 1;
  }
  const float r = LM_SQRT(d);
  const float s = (c - r) / (c + r), p = (c - n2 * r) / (c + n2 * r);
  return 0.5f * (s * s + p * p);
}

struct Beam {
  float area;          // Of the entry polygon, on the entry face.
  float transmission;  // Entry, internal reflections and exit.
  Vec3 direction;      // Incident, in air.
  Vec3 point;          // Inside the entry polygon.
};

// (t, z) are the components of the incident direction along the tangent and up
// axes of the entry face, so |cos| dOmega = dt dz. Area zero means no such ray.
// A plan search passes the radius `spread` of a patch around (t, z). Every
// constraint then gives way by about as much as it moves across the patch, so
// area zero says that the whole patch is empty.
LM_FN Beam Evaluate(LM_CONSTANT_REF const Plan& plan, uint32_t word, float n, float t, float z, float spread = 0) {
  Beam beam{};
  const float inside = 1 - z * z - t * t;
  if (word == 0u || !(inside > 0)) {
    return beam;
  }
  const float n2 = n * n;
  LM_CONSTANT_REF const Face& entry = plan.faces[FirstPolygon(word)];
  const float depth = LM_SQRT(n2 - 1 + inside);
  const Vec3 lateral = AddScaled(AddScaled({ 0, 0, 0 }, entry.tangent, t), entry.up, z);
  Vec3 d = AddScaled(lateral, entry.normal, -depth);  // Length n.
  float power = 1 - Reflectance(depth, n2);
  Polygon poly;
  poly.count = entry.count;
  for (uint32_t i = 0; i < entry.count; ++i) {
    poly.p[i] = entry.corners[i];
  }
  // The ray from (x, y) on the entry face is at o + x*ax + y*ay on this one.
  Vec3 o = entry.center, ax = entry.tangent, ay = entry.up;
  float path = 0;
  for (word = RestOfSequence(word); word != 0u; word = RestOfSequence(word)) {
    LM_CONSTANT_REF const Face& face = plan.faces[FirstPolygon(word)];
    const float turn = 2 * spread;  // Of d, whose lateral part turns by `spread`.
    const float cosine = Dot(d, face.normal);
    const float c = LM_FMAX(cosine, spread);
    if (!(cosine > -turn && c > 0)) {
      return beam;
    }
    const float along = Dot(AddScaled(face.center, o, -1), face.normal) / c;
    path += LM_FABS(along);
    const float slack = turn * path * n / c;
    const float dx = -Dot(ax, face.normal) / c, dy = -Dot(ay, face.normal) / c;
    if (!Clip(poly, -along - slack, -dx, -dy)) {
      return beam;
    }
    o = AddScaled(o, d, along);
    ax = AddScaled(ax, d, dx);
    ay = AddScaled(ay, d, dy);
    for (uint32_t i = 0; i < face.count; ++i) {
      LM_CONSTANT_REF const Edge& edge = face.edges[i];
      if (!Clip(poly, Dot(edge.outward, o) - edge.offset - slack, Dot(edge.outward, ax), Dot(edge.outward, ay))) {
        return beam;
      }
    }
    const float r = Reflectance(c + turn, n2);
    power *= RestOfSequence(word) != 0u ? r : 1 - r;
    d = AddScaled(d, face.normal, -2 * c);
  }
  float twice = 0, x = poly.p[0].x, y = poly.p[0].y;
  for (uint32_t i = 1; i < poly.count; ++i) {
    x += poly.p[i].x;
    y += poly.p[i].y;
    twice += (poly.p[i - 1u].x - poly.p[0].x) * (poly.p[i].y - poly.p[0].y) -
             (poly.p[i - 1u].y - poly.p[0].y) * (poly.p[i].x - poly.p[0].x);
  }
  beam.area = 0.5f * LM_FABS(twice);
  beam.transmission = power;
  beam.direction = AddScaled(lateral, entry.normal, -LM_SQRT(inside));
  beam.point =
      AddScaled(AddScaled(entry.center, entry.tangent, x / float(poly.count)), entry.up, y / float(poly.count));
  return beam;
}

// Map the unit square onto the disk t*t + z*z < 1.
struct Disk {
  float t, z, jacobian;
};
LM_FN Disk ToDisk(float u, float v) {
  const float z = 2 * u - 1;
  const float half_chord = LM_SQRT(LM_FMAX(0.0f, (1 - z) * (1 + z)));
  return { (2 * v - 1) * half_chord, z, 4 * half_chord };
}

// The bin holding `ticket`. Every bin a caller builds has a nonzero width.
LM_FN uint32_t FindBin(LM_CONSTANT_REF const uint32_t* cdf, uint32_t size, uint32_t ticket) {
  uint32_t lo = 0, hi = size;
  while (hi - lo > 1u) {
    const uint32_t mid = (lo + hi) / 2;
    if (cdf[mid] <= ticket) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

LM_FN uint32_t DrawTicket(LM_THREAD lm_pcg::PcgStream& stream) {
  return static_cast<uint32_t>(lm_pcg::pcg_uniform(stream) * lm_pcg::kUniformCount);
}

struct Root {
  uint32_t word;  // Zero: a miss, which still counts as one incident ray.
  float factor;
  Vec3 direction;
  Vec3 point;
};

// `factor` is the entry-weight ratio to an ordinary root: a direction uniform
// on the sphere, and an entry point uniform over the area projected along it.
// It divides by the cell sizes and integer widths actually drawn from, so the
// tables may be made for other wavelengths without a bias.
LM_FN Root Sample(LM_CONSTANT_REF const Plan& plan, float n, LM_THREAD lm_pcg::PcgStream& stream) {
  constexpr float kTickets = lm_pcg::kUniformCount;
  const uint32_t j = FindBin(plan.cdf, plan.count, DrawTicket(stream));
  LM_CONSTANT_REF const Guide& guide = plan.sequences[j].guide;
  const uint32_t cell = FindBin(guide.cdf, kCells, DrawTicket(stream));
  const Span us = SpanAt(plan, guide.u, n), vs = SpanAt(plan, guide.v, n);
  const float u0 = CellEdge(us, cell / kGrid), v0 = CellEdge(vs, cell % kGrid);
  const float du = CellEdge(us, cell / kGrid + 1u) - u0, dv = CellEdge(vs, cell % kGrid + 1u) - v0;
  const float u = u0 + du * divergent::OpenUniform(stream);
  const float v = v0 + dv * divergent::OpenUniform(stream);
  const Disk disk = ToDisk(u, v);
  const Beam beam = Evaluate(plan, plan.sequences[j].word, n, disk.t, disk.z);
  if (!(beam.area > 0)) {
    return {};
  }
  const float sequence = kTickets / float(plan.cdf[j + 1u] - plan.cdf[j]);
  const float direction = du * dv * kTickets / float(guide.cdf[cell + 1u] - guide.cdf[cell]);
  return { plan.sequences[j].word, sequence * direction * disk.jacobian * beam.area / (4 * LM_PI_F * plan.half_surface),
           beam.direction, beam.point };
}

}  // namespace aperture
}  // namespace lumice
#endif  // LUMICE_LAMP_APERTURE_SHARED_H_
