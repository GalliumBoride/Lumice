#ifndef LUMICE_LAMP_PATH_SHARED_H_
#define LUMICE_LAMP_PATH_SHARED_H_

#include "divergent_shared.h"

namespace lumice {
namespace divergent {

// One regular prism at pool offset zero. A literal packs one-based polygon
// indices, first hit in the low nibble. Zero denotes a rejected proposal.
LM_CONSTANT uint32_t kLampMaxHits = 7;
LM_CONSTANT uint32_t kLampMaxPaths = 24;
// Unit circumdiameter, checked against the host's double-precision vertices.
LM_CONSTANT float kLampVertexRadius = 0.5f;
LM_CONSTANT float kLampHalfWidth = kLampVertexRadius / 2;
LM_CONSTANT float kLampApothem = 0.4330127018922193f;
LM_CONSTANT float kLampGuard = 0.0001f;
struct LampPath {
  uint32_t polygons;
  uint32_t sides;
  float nx, ny, z_sign, basal_exit, sin_lo, sin_hi;
  uint32_t basal_before[kLampMaxHits - 1];  // Basal reflections preceding each side crossing.
  float bounds[kLampMaxHits - 1][4];        // Lower slope/intercept, upper slope/intercept.
  float exit_x, exit_y;                     // Unfolded basal exit centre relative to the entry plane.
  uint32_t exit_slab;
  uint32_t recipe;  // 0 general, 1 caps only, 2/3 parallel pair (+/- tangential sense).
};
struct LampPlan {
  uint32_t count;
  float height;
  uint32_t integrate_entry;
  LampPath paths[kLampMaxPaths];
};
static_assert(sizeof(LampPath) == 168 && sizeof(LampPlan) == 4044, "Metal inline argument layout");

LM_FN uint32_t LampEntryPolygon(uint32_t literal) {
  return (literal & 15u) - 1u;  // Zero maps to the unsigned invalid-face sentinel.
}

struct LampRange {
  float lo, hi;
};

// Air tangent coordinates (t,z): |u.n| dOmega = dt dz. In ice H=sqrt(n^2-z^2)
// is horizontal optical momentum, t/H=sin(atan(r)). A basal exit needs H<=1;
// the air disk requires z^2+t^2<=1. Return z before applying the first basal
// hit's sign. Bounds are padded outwards; the actual trace decides acceptance.
LM_FN LampRange LampZRange(LM_CONSTANT_REF const LampPath& path, float n) {
  const float s = LM_FMAX(0.0f, LM_FMAX(path.sin_lo, -path.sin_hi));
  if (s >= 1.0f) {
    return {};
  }
  const float hi = LM_SQRT(LM_FMAX(0.0f, (1 - s * s * n * n) / (1 - s * s)));
  const float lo = path.basal_exit ? LM_SQRT(n * n - 1) - kLampGuard : 0;
  return { path.z_sign == 0 ? -hi : lo, hi };
}

LM_FN LampRange LampTRange(LM_CONSTANT_REF const LampPath& path, float n, float z) {
  const float h = LM_SQRT(n * n - z * z);
  const float cap = LM_SQRT(LM_FMAX(0.0f, 1 - z * z));
  return { LM_FMAX(-cap, h * path.sin_lo), LM_FMIN(cap, h * path.sin_hi) };
}

LM_FN LampRange LampYRange(LM_CONSTANT_REF const LampPath& path, float n, float z, float t) {
  const float r = t / LM_SQRT(n * n - z * z - t * t);
  LampRange y{ -kLampHalfWidth, kLampHalfWidth };
  for (uint32_t j = 0; j < path.sides; ++j) {
    LM_CONSTANT_REF const float* b = path.bounds[j];
    y.lo = LM_FMAX(y.lo, b[0] * r + b[1] - kLampGuard);
    y.hi = LM_FMIN(y.hi, b[2] * r + b[3] + kLampGuard);
  }
  return y;
}

LM_FN float DrawLampRange(LampRange range, LM_THREAD lm_pcg::PcgStream& stream) {
  return range.lo + (range.hi - range.lo) * OpenUniform(stream);
}

// In the unfolded prism, h is positive along the vertical direction of
// travel. At inward distance l, h + l*|z|/normal must be in slab k after
// k basal reflections. Intersect those constraints with the entry face.
LM_FN LampRange LampHeightRange(LM_CONSTANT_REF const LampPath& path, float height, float n, float z, float t,
                                float y) {
  const float inv = 1 / LM_SQRT(n * n - z * z - t * t);
  const float r = t * inv;
  const float extent = height * 0.5f;
  LampRange band{ -extent, extent };
  for (uint32_t j = 0; j < path.sides; ++j) {
    // Intersect (-l, y+r*l) with the segment between the two endpoints
    // relative to the entry plane. Skip grazing constraints.
    LM_CONSTANT_REF const float* b = path.bounds[j];
    const float dx = b[2] - b[0], dy = b[3] - b[1];
    const float den = dy + r * dx;
    if (LM_FABS(den) > kLampGuard) {
      const float l = ((b[1] - y) * dx - b[0] * dy) / den;
      const float center = path.basal_before[j] * height - l * LM_FABS(z) * inv;
      band.lo = LM_FMAX(band.lo, center - extent - kLampGuard);
      band.hi = LM_FMIN(band.hi, center + extent + kLampGuard);
    }
  }
  return band;
}

// Proposal only. Keep full support even if the predicted band misses a
// physical hit. Both branches pay the marginal density at the sampled h.
LM_FN float DrawLampHeight(LampRange band, float height, LM_THREAD lm_pcg::PcgStream& stream, LM_THREAD float& h) {
  const LampRange face{ -0.5f * height, 0.5f * height };
  const float width = band.hi - band.lo;
  if (width <= kLampGuard) {
    h = DrawLampRange(face, stream);
    return height;
  }
  constexpr float kFull = 1.0f / 32;
  h = DrawLampRange(lm_pcg::pcg_uniform(stream) < kFull ? face : band, stream);
  const float in_band = h >= band.lo && h <= band.hi ? (1 - kFull) / width : 0;
  return 1 / (kFull / height + in_band);
}

struct LampVertex {
  float y, h;
};

// Four entry corners, at most two new vertices per crossed side and the
// six edges of the final cap. Tinier or ill-conditioned cases use the
// ordinary full-support estimator for the same (path, z, t).
LM_CONSTANT int kLampCorners = 4 + 2 * (kLampMaxHits - 1) + 6;
LM_FN int ClipLampHalfPlane(LM_THREAD const LampVertex* src, int count, LM_THREAD LampVertex* dst, float y, float h,
                            float limit) {
  if (count <= 0) {
    return count;
  }
  int size = 0;
  LampVertex a = src[count - 1];
  float da = y * a.y + h * a.h - limit;
  for (int i = 0; i < count; ++i) {
    const LampVertex b = src[i];
    const float db = y * b.y + h * b.h - limit;
    if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
      if (size == kLampCorners) {
        return -1;
      }
      const float fraction = da / (da - db);
      dst[size++] = { a.y + fraction * (b.y - a.y), a.h + fraction * (b.h - a.h) };
    }
    if (db <= 0) {
      if (size == kLampCorners) {
        return -1;
      }
      dst[size++] = b;
    }
    a = b;
    da = db;
  }
  return size;
}

LM_FN int ClipLampStrip(LM_THREAD LampVertex* polygon, int count, float y, float h, float center, float extent) {
  LampVertex tmp[kLampCorners];
  const int size = ClipLampHalfPlane(polygon, count, tmp, y, h, center + extent);
  return ClipLampHalfPlane(tmp, size, polygon, -y, -h, extent - center);
}

// Exact integral of clamp(c+s*b,0,1/2) on [lo,hi]. The selected
// midpoint lies strictly inside the part with positive width.
LM_FN float LampRamp(float lo, float hi, float c, float s, LM_THREAD float& mid) {
  if (!(hi > lo)) {
    return 0;
  }
  if (s >= 0) {
    mid = (lo + hi) * 0.5f;
    return (hi - lo) * 0.5f;
  }
  const float end = LM_FMIN(hi, -c / s);
  if (!(end > lo)) {
    return 0;
  }
  const float knee = LM_FMAX(lo, LM_FMIN(end, (0.5f - c) / s));
  mid = (lo + end) * 0.5f;
  return (knee - lo) * 0.5f + (end - knee) * (c + s * (end + knee) * 0.5f);
}

LM_FN float LampParallelSpan(float y, float H, float delta, float full) {
  const float s = delta * (0.75f - y);
  return LM_FMAX(0.0f, LM_FMIN(s + H, full) - LM_FMAX(H, s + delta));
}

// Side entry with alternating cap contacts, or two parallel side
// reflections between opposite caps (3-1-5-8-2 and its symmetry orbit).
// An ill-conditioned result goes through the general clipper below.
LM_FN float LampStripArea(LM_CONSTANT_REF const LampPath& path, float H, float n, float z, float t,
                          LM_THREAD LampVertex& point) {
  const float a = kLampApothem;
  z = LM_FABS(z);
  if (path.recipe == 0 || !(z > kLampGuard)) {
    return -1;
  }
  const float q = LM_SQRT(n * n - z * z - t * t);
  if (path.recipe == 1) {
    const float m = a * z / q;
    const float start = path.exit_slab * H, end = start + H;
    float left = 0, right = 0;
    const float x = LampRamp(start, LM_FMIN(end, m), 0.5f, (q / (4 * a) - LM_FABS(t)) / z, left);
    const float y = LampRamp(LM_FMAX(start, m), LM_FMIN(end, 2 * m), 1.0f, -(q / (4 * a) + LM_FABS(t)) / z, right);
    const float b = x > y ? left : right;
    const float half_width = (2 * a - LM_FABS(a - q * b / z)) / (4 * a), shift = t * b / z;
    const float lo = LM_FMAX(-0.25f, -half_width - shift), hi = LM_FMIN(0.25f, half_width - shift);
    point = { (lo + hi) * 0.5f, (path.exit_slab + 0.5f) * H - b };
    return hi - lo > kLampGuard ? x + y : -1;
  }
  // For 1/sqrt(3) < r < 0.90 the two projected side segments
  // intersect in [1-3ar, 1/2-ar]. All y in that interval meet the
  // far edge of the last unfolded hexagon at inward distance 4a.
  const float sign = path.recipe == 2 ? 1.0f : -1.0f;
  const float r = sign * t / q;
  if (!(r > 1 / (4 * a) && r < 0.90f)) {
    return -1;
  }
  const float lo = 1 - 3 * a * r, hi = 0.5f - a * r;
  const float delta = 2 * a * z / (0.5f * q + 2 * a * sign * t), full = 4 * a * z / q;
  if (!(hi - lo > kLampGuard && H - delta > kLampGuard && full - H > kLampGuard)) {
    return -1;
  }
  const float k0 = LM_FMAX(lo, LM_FMIN(hi, 0.75f - (full - H) / delta));
  const float k1 = LM_FMAX(lo, LM_FMIN(hi, 1.75f - H / delta));
  const float p = LM_FMIN(k0, k1), u = LM_FMAX(k0, k1);
  const float y = (lo + hi) * 0.5f, s = delta * (0.75f - y);
  point = { sign * y, 1.5f * H - 0.5f * (LM_FMIN(s + H, full) + LM_FMAX(H, s + delta)) };
  return (p - lo) * LampParallelSpan((lo + p) * 0.5f, H, delta, full) +
         (u - p) * LampParallelSpan((p + u) * 0.5f, H, delta, full) +
         (hi - u) * LampParallelSpan((u + hi) * 0.5f, H, delta, full);
}

// For fixed air tangents the unfolded ray is (-l, y+r*l, h+v*l).
// The requested side crossings fix an interval in y and a set of linear
// strips in (y,h). For a cap exit the last intersection must still lie
// inside the final unfolded hexagon. All constraints are convex, so an
// interior representative follows the same optics as the whole polygon.
// Return the actual face area, without the incidence cosine. A negative
// answer asks the caller to keep its original random entry point.
LM_FN float LampEntryArea(LM_CONSTANT_REF const LampPath& path, float height, float n, float z, float t,
                          LM_THREAD LampVertex& point) {
  const float inv = 1 / LM_SQRT(n * n - z * z - t * t);
  const float exact = LampStripArea(path, height, n, z, t, point);
  if (exact > 5e-6f * height && exact <= 0.5f * height * (1 + kLampGuard)) {
    return exact;
  }
  const float r = t * inv, v = LM_FABS(z) * inv, extent = height * 0.5f;
  float lo = -kLampHalfWidth, hi = kLampHalfWidth;
  for (uint32_t j = 0; j < path.sides; ++j) {
    LM_CONSTANT_REF const float* b = path.bounds[j];
    lo = LM_FMAX(lo, b[0] * r + b[1]);
    hi = LM_FMIN(hi, b[2] * r + b[3]);
  }
  if (hi - lo < kLampGuard) {
    return -1;
  }
  LampVertex poly[kLampCorners] = { { lo, -extent }, { hi, -extent }, { hi, extent }, { lo, extent } };
  int count = 4;
  for (uint32_t j = 0; j < path.sides; ++j) {
    LM_CONSTANT_REF const float* b = path.bounds[j];
    const float dx = b[2] - b[0], dy = b[3] - b[1], den = dy + r * dx;
    if (!(den > kLampGuard)) {
      return -1;
    }
    const float scale = v / den;
    const float center = path.basal_before[j] * height - (b[1] * dx - b[0] * dy) * scale;
    count = ClipLampStrip(poly, count, -dx * scale, 1, center, extent);
    if (count < 3) {
      return -1;
    }
  }
  if (path.basal_exit) {
    if (!(v > kLampGuard)) {
      return -1;
    }
    const float top = (path.exit_slab + 0.5f) * height;
    for (int i = 0; i < 3; ++i) {
      const float nx = i == 0 ? 1.0f : 0.5f;
      const float ny = i == 0 ? 0 : (i == 1 ? 1 : -1) * 2 * kLampApothem;
      const float slope = (nx - r * ny) / v;
      count = ClipLampStrip(poly, count, ny, slope, nx * path.exit_x + ny * path.exit_y + slope * top, kLampApothem);
      if (count < 3) {
        return -1;
      }
    }
  }
  float twice = 0;
  LampVertex mean = poly[0];
  for (int i = 1; i < count; ++i) {
    mean.y += poly[i].y;
    mean.h += poly[i].h;
    const auto a = poly[i - 1], b = poly[i];
    twice += (a.y - poly[0].y) * (b.h - poly[0].h) - (a.h - poly[0].h) * (b.y - poly[0].y);
  }
  if (!(twice > 1e-5f * height && twice <= height * (1 + kLampGuard))) {
    return -1;
  }
  point = { mean.y / count, mean.h / count };
  return 0.5f * twice;
}

struct LampWavelength {
  uint32_t index;
  float correction;
};

LM_FN uint32_t LampCdfIndex(LM_CONSTANT_REF const uint32_t* cdf, uint32_t size, uint32_t ticket) {
  uint32_t first = 0, last = size;
  while (last - first > 1u) {
    const uint32_t mid = (first + last) / 2;
    if (cdf[mid] <= ticket) {
      first = mid;
    } else {
      last = mid;
    }
  }
  return first;
}

// Correct from the realized integer mass to the original uniform pool.
LM_FN LampWavelength SelectLampWavelength(LM_CONSTANT_REF const uint32_t* cdf, uint32_t size, uint32_t ticket) {
  const uint32_t first = LampCdfIndex(cdf, size, ticket);
  const uint32_t width = cdf[first + 1] - cdf[first];
  return { first, float(cdf[size]) / (float(size) * width) };
}

// A table only changes the proposal. Charge the realized integer mass
// even when a cell was rounded, or the wavelength differs from the guide.
LM_CONSTANT uint32_t kLampGrid = 32;
LM_CONSTANT uint32_t kLampCells = kLampGrid * kLampGrid;
struct LampGuide {
  uint32_t cdf[kLampCells + 1];
  float u_edges[kLampGrid + 1];
  float v_edges[kLampGrid + 1];
};
struct LampDraw {
  float u, v, inverse_pdf;
};
// Use open midpoints, including for tiny cells near 1. Every slot count
// divides the RNG ticket count and the half-step is at least one float ulp.
LM_FN float LampCellCoordinate(float edge, float width, LM_THREAD lm_pcg::PcgStream& stream) {
  uint32_t slots = lm_pcg::kUniformCount / (2 * kLampGrid);
  while (float(slots) > width * (lm_pcg::kUniformCount / 2)) {
    slots /= 2;
  }
  const uint32_t j = static_cast<uint32_t>(lm_pcg::pcg_uniform(stream) * slots);
  return edge + width * ((float(j) + 0.5f) / float(slots));
}

LM_FN LampDraw DrawLampCell(LM_CONSTANT_REF const LampGuide& guide, LM_THREAD lm_pcg::PcgStream& stream) {
  const uint32_t ticket = static_cast<uint32_t>(lm_pcg::pcg_uniform(stream) * lm_pcg::kUniformCount);
  uint32_t lo = 0, hi = kLampCells;
  while (hi - lo > 1u) {
    const uint32_t mid = (lo + hi) / 2;
    if (guide.cdf[mid] <= ticket) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const uint32_t i = lo / kLampGrid, j = lo % kLampGrid;
  const float du = guide.u_edges[i + 1] - guide.u_edges[i];
  const float dv = guide.v_edges[j + 1] - guide.v_edges[j];
  const float u = LampCellCoordinate(guide.u_edges[i], du, stream);
  const float v = LampCellCoordinate(guide.v_edges[j], dv, stream);
  const float inv = du * dv * float(lm_pcg::kUniformCount) / float(guide.cdf[lo + 1] - guide.cdf[lo]);
  return { u, v, inv };
}

// Nonempty plan and validated ice index required. A miss consumes this root.
LM_FN float SampleLampPath(LM_CONSTANT_REF const LampPlan& plan, float n, LM_THREAD lm_pcg::PcgStream& stream,
                           LM_THREAD float* d, LM_THREAD float* p, LM_THREAD uint32_t& literal,
                           bool guide_height = false, LM_CONSTANT_REF const LampGuide* guide = nullptr,
                           LM_CONSTANT_REF const uint32_t* member_cdf = nullptr) {
  literal = 0;
  uint32_t pick = 0;
  float member_weight = float(plan.count);
  if (member_cdf) {
    // Distinct orbits can have different entry and angular domains.
    const auto ticket = static_cast<uint32_t>(lm_pcg::pcg_uniform(stream) * lm_pcg::kUniformCount);
    pick = LampCdfIndex(member_cdf, plan.count, ticket);
    member_weight = float(lm_pcg::kUniformCount) / float(member_cdf[pick + 1] - member_cdf[pick]);
    if (guide) {
      guide += pick;
    }
  } else if (guide) {
    const auto ticket = static_cast<uint32_t>(lm_pcg::pcg_uniform(stream) * lm_pcg::kUniformCount);
    pick = (ticket * plan.count) / lm_pcg::kUniformCount;
    const auto lo = (pick * lm_pcg::kUniformCount + plan.count - 1) / plan.count;
    const auto hi = ((pick + 1) * lm_pcg::kUniformCount + plan.count - 1) / plan.count;
    member_weight = float(lm_pcg::kUniformCount) / float(hi - lo);
  } else {
    pick = static_cast<uint32_t>(OpenUniform(stream) * plan.count);
  }
  LM_CONSTANT_REF const LampPath& path = plan.paths[LM_MIN(pick, plan.count - 1u)];
  const auto zr = LampZRange(path, n);
  if (zr.hi <= zr.lo) {
    return 0;
  }
  const LampDraw draw = guide ? DrawLampCell(*guide, stream) : LampDraw{ 0, 0, 1 };
  const float uz = guide ? draw.u : OpenUniform(stream);
  const float z = (zr.lo + (zr.hi - zr.lo) * uz) * (path.z_sign < 0 ? -1.0f : 1.0f);
  const auto tr = LampTRange(path, n, z);
  if (tr.hi <= tr.lo) {
    return 0;
  }
  const float ut = guide ? (path.sin_lo + path.sin_hi < 0 ? 1 - draw.v : draw.v) : OpenUniform(stream);
  const float t = tr.lo + (tr.hi - tr.lo) * ut;
  const auto yr = LampYRange(path, n, z, t);
  if (yr.hi <= yr.lo) {
    return 0;
  }
  float y = DrawLampRange(yr, stream);
  const float x = -LM_SQRT(LM_FMAX(0.0f, 1 - z * z - t * t));
  if (x >= 0) {
    return 0;
  }
  const float a = kLampApothem;
  d[0] = x * path.nx - t * path.ny;
  d[1] = x * path.ny + t * path.nx;
  d[2] = z;
  LampVertex representative{};
  const float area = plan.integrate_entry ? LampEntryArea(path, plan.height, n, z, t, representative) : -1;
  float height_weight = plan.height;
  if (area > 0) {
    y = representative.y;
    p[2] = z < 0 ? -representative.h : representative.h;
  } else if (guide_height) {
    float h;
    height_weight = DrawLampHeight(LampHeightRange(path, plan.height, n, z, t, y), plan.height, stream, h);
    p[2] = z < 0 ? -h : h;
  } else {
    p[2] = plan.height * (OpenUniform(stream) - 0.5f);
  }
  p[0] = a * path.nx - y * path.ny;
  p[1] = a * path.ny + y * path.nx;
  literal = path.polygons;
  // A_proj/(S/2) cancels the projected-area selection denominator. Divide by
  // 4pi*(S/2), multiplying by the inverse joint density of literal,z,t,y,height.
  const float half_surface = 1.5f * (a + plan.height);
  const float weight = member_weight * (zr.hi - zr.lo) * (tr.hi - tr.lo) * draw.inverse_pdf;
  return (area > 0 ? weight * area : weight * (yr.hi - yr.lo) * height_weight) / (4 * LM_PI_F * half_surface);
}

}  // namespace divergent
}  // namespace lumice
#endif  // LUMICE_LAMP_PATH_SHARED_H_
