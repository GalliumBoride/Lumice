// Finite-distance single-scattering geometry. No allocation, STL types or backend state.
// Include metal_stdlib before this header in MSL. All angles are radians, all lengths use
// one common unit; input directions are unit vectors. Observer = 0, propagation L -> p -> 0.
#ifndef LUMICE_DIVERGENT_SHARED_H_
#define LUMICE_DIVERGENT_SHARED_H_

#include "lm_shims.h"
#include "pcg_shared.h"

namespace lumice {
namespace divergent {

struct Vec3 {
  float x, y, z;
};
struct Mat3 {
  float m[9];  // Row-major, body -> world.
};
struct LampPoint {
  Vec3 center;
  Vec3 offset;  // Keep lamp-local offsets separate even when radius < ulp(center).
};
struct Lamp {
  Vec3 center;  // D * e_L, D > radius >= 0. Uniform-volume ball, fixed total intensity.
  float radius;
};
struct Beam {
  int enabled;
  float half_angle;
  float tilt;     // From downward vertical.
  float azimuth;  // Solver-frame tilt: 0 towards -x (observer), +pi/2 towards +y.
};
struct Footprint {
  int enabled;
  float x_min, x_max, y_min, y_max;
};
struct Medium {
  float range;  // Observer-centered radius; <= 0 means unbounded.
  int has_z_min;
  float z_min;
  int has_z_max;
  float z_max;
  float extinction;  // >= 0, inverse length.
  Footprint crystals, snow;
  float snow_z, albedo;
};
struct Event {
  Vec3 u, v;  // Unit body-frame incident and outgoing propagation directions.
  float weight;
};
struct Placement {
  Vec3 sky;
  Vec3 incident;
  Mat3 pose;
  float a, b;
  float light_distance;
  float weight;  // Integrated sky flux, NOT radiance per steradian.
};

enum class Status { kOk, kEmpty, kDegenerate, kInvalid };
enum class Sampler { kToroid, kPose, kUnsupported };
struct OrientationSupport {
  float zenith_width, roll_width;  // Radians; zero = exact atom.
  int azimuth_is_atom;             // Pose closure requires an absolutely continuous azimuth law.
};
struct PoseRoots {
  Status status;
  int count;
  Placement roots[2];
  float azimuth[2];  // Actual azimuth = proposal azimuth + closure rotation; not wrapped.
};

LM_FN Vec3 Add(Vec3 a, Vec3 b) {
  return { a.x + b.x, a.y + b.y, a.z + b.z };
}
LM_FN Vec3 Scale(Vec3 a, float s) {
  return { a.x * s, a.y * s, a.z * s };
}
LM_FN float Dot(Vec3 a, Vec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
LM_FN Vec3 Cross(Vec3 a, Vec3 b) {
  return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
LM_FN float Norm(Vec3 a) {
  const float scale = LM_FMAX(LM_FABS(a.x), LM_FMAX(LM_FABS(a.y), LM_FABS(a.z)));
  if (!(scale > 0.0f)) {
    return 0.0f;
  }
  a = Scale(a, 1.0f / scale);
  return scale * LM_SQRT(Dot(a, a));
}
LM_FN Vec3 Unit(Vec3 a) {
  return Scale(a, 1.0f / Norm(a));
}
LM_FN Vec3 Apply(Mat3 r, Vec3 v) {
  return { r.m[0] * v.x + r.m[1] * v.y + r.m[2] * v.z, r.m[3] * v.x + r.m[4] * v.y + r.m[5] * v.z,
           r.m[6] * v.x + r.m[7] * v.y + r.m[8] * v.z };
}
LM_FN Vec3 RotateZ(Vec3 v, float c, float s) {
  return { c * v.x - s * v.y, s * v.x + c * v.y, v.z };
}
LM_FN Mat3 RotatePoseZ(Mat3 r, float c, float s) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    out.m[i] = c * r.m[i] - s * r.m[i + 3];
    out.m[i + 3] = s * r.m[i] + c * r.m[i + 3];
    out.m[i + 6] = r.m[i + 6];
  }
  return out;
}

// Two-component float arithmetic protects closure geometry and lamp coordinates.
// Requires non-reassociating math, as used by the engine's safe-math Metal build. An explicit
// fused residual preserves products on CPU/CUDA/MSL without requiring device double support.
struct Wide {
  float hi, lo;
};
struct WideVec {
  Wide x, y, z;
};
LM_FN float FusedDifference(float a, float b, float subtrahend) {
#if defined(__METAL_VERSION__)
  return metal::fma(a, b, -subtrahend);
#elif defined(__CUDACC__)
  return fmaf(a, b, -subtrahend);
#else
  return std::fma(a, b, -subtrahend);
#endif
}
LM_FN Wide WideSum(float a, float b) {
  const float s = a + b;
  const float v = s - a;
  return { s, (a - (s - v)) + (b - v) };
}
LM_FN float Value(Wide a) {
  return a.hi + a.lo;
}
LM_FN Wide Negate(Wide a) {
  return { -a.hi, -a.lo };
}
LM_FN Wide WideAdd(Wide a, Wide b) {
  const Wide s = WideSum(a.hi, b.hi);
  return WideSum(s.hi, s.lo + (a.lo + b.lo));
}
LM_FN Wide WideSub(Wide a, Wide b) {
  return WideAdd(a, Negate(b));
}
LM_FN Wide WideMul(Wide a, Wide b) {
  const float p = a.hi * b.hi;
  return WideSum(p, FusedDifference(a.hi, b.hi, p) + a.hi * b.lo + a.lo * b.hi + a.lo * b.lo);
}
LM_FN Wide WideDiv(Wide a, Wide b) {
  const float q = a.hi / b.hi;
  // Only the correction needs the residual. Fuse the cancelling high
  // product directly, then add the low words at the correction scale.
  const float residual = FusedDifference(-q, b.hi, -a.hi) + FusedDifference(-q, b.lo, -a.lo);
  return WideSum(q, residual / b.hi);
}
LM_FN Wide WideSqrt(Wide a) {
  const float root = LM_SQRT(LM_FMAX(0.0f, Value(a)));
  if (!(root > 0.0f)) {
    return { 0, 0 };
  }
  const float residual = FusedDifference(-root, root, -a.hi) + a.lo;
  return WideSum(root, residual / (2.0f * root));
}
LM_FN Wide WideAbs(Wide a) {
  return Value(a) < 0.0f ? Negate(a) : a;
}
LM_FN Wide WideMin(Wide a, Wide b) {
  return Value(WideSub(a, b)) < 0.0f ? a : b;
}
LM_FN Wide WideMax(Wide a, Wide b) {
  return Value(WideSub(a, b)) > 0.0f ? a : b;
}
LM_FN WideVec WideCross(WideVec a, WideVec b) {
  return { WideSub(WideMul(a.y, b.z), WideMul(a.z, b.y)), WideSub(WideMul(a.z, b.x), WideMul(a.x, b.z)),
           WideSub(WideMul(a.x, b.y), WideMul(a.y, b.x)) };
}
LM_FN WideVec WideCross(Vec3 a, Vec3 b) {
  return WideCross(WideVec{ { a.x, 0 }, { a.y, 0 }, { a.z, 0 } }, WideVec{ { b.x, 0 }, { b.y, 0 }, { b.z, 0 } });
}
LM_FN WideVec WideApply(Mat3 r, Vec3 v) {
  WideVec out;
  out.x = WideAdd(WideAdd(WideMul({ r.m[0], 0 }, { v.x, 0 }), WideMul({ r.m[1], 0 }, { v.y, 0 })),
                  WideMul({ r.m[2], 0 }, { v.z, 0 }));
  out.y = WideAdd(WideAdd(WideMul({ r.m[3], 0 }, { v.x, 0 }), WideMul({ r.m[4], 0 }, { v.y, 0 })),
                  WideMul({ r.m[5], 0 }, { v.z, 0 }));
  out.z = WideAdd(WideAdd(WideMul({ r.m[6], 0 }, { v.x, 0 }), WideMul({ r.m[7], 0 }, { v.y, 0 })),
                  WideMul({ r.m[8], 0 }, { v.z, 0 }));
  return out;
}
LM_FN Wide WideDot(WideVec a, WideVec b) {
  return WideAdd(WideAdd(WideMul(a.x, b.x), WideMul(a.y, b.y)), WideMul(a.z, b.z));
}
LM_FN WideVec WideRotateZ(WideVec v, Wide c, Wide s) {
  return { WideSub(WideMul(c, v.x), WideMul(s, v.y)), WideAdd(WideMul(s, v.x), WideMul(c, v.y)), v.z };
}
LM_FN Vec3 Rounded(WideVec v) {
  return { Value(v.x), Value(v.y), Value(v.z) };
}
// The entire closure chain (transform -> normal -> displacement ->
// length) stays compensated until output rounding. Protecting only the fold
// normal cannot recover residuals lost before a positive-root or clipping test.
LM_FN WideVec PoseNormal(Event event, Mat3 pose) {
  // Cross(Ru,Rv) = cofactor(R) Cross(u,v), also for the supplied approximately
  // orthogonal float matrix. Transform the small body normal, not two nearly
  // parallel world directions: even two-float product errors would be amplified
  // by 1/sin(delta) if their O(1) world products were subtracted first.
  const Vec3 x = { pose.m[0], pose.m[3], pose.m[6] };
  const Vec3 y = { pose.m[1], pose.m[4], pose.m[7] };
  const Vec3 z = { pose.m[2], pose.m[5], pose.m[8] };
  const WideVec cx = WideCross(y, z), cy = WideCross(z, x), cz = WideCross(x, y);
  const WideVec body = WideCross(event.u, event.v);
  return { WideDot({ cx.x, cy.x, cz.x }, body), WideDot({ cx.y, cy.y, cz.y }, body),
           WideDot({ cx.z, cy.z, cz.z }, body) };
}
LM_FN Vec3 AccurateCross(Vec3 a, Vec3 b) {
  const WideVec n = WideCross(a, b);
  return { Value(n.x), Value(n.y), Value(n.z) };
}
LM_FN Wide HorizontalNorm(Wide x, Wide y) {
  const float scale = LM_FMAX(LM_FABS(x.hi), LM_FABS(y.hi));
  if (!(scale > 0.0f)) {
    return { 0, 0 };
  }
  x = WideDiv(x, { scale, 0 });
  y = WideDiv(y, { scale, 0 });
  return WideMul(WideSqrt(WideAdd(WideMul(x, x), WideMul(y, y))), { scale, 0 });
}
LM_FN Wide WideNorm(WideVec v) {
  return HorizontalNorm(HorizontalNorm(v.x, v.y), v.z);
}

// Stable even when dot(u,v) rounds to +/-1; collinear events have no unique pose.
LM_FN float Deflection(Event event) {
  return LM_ATAN2(Norm(AccurateCross(event.u, event.v)), Dot(event.u, event.v));
}
// Build right-handed orthonormal frames from primary axes and supplied plane normals.
// Re-project normals through cross products: roundoff in a normal must never turn the
// result into a shear. Toroids supply their analytic plane even for sub-ULP deflections.
LM_FN bool PoseFromPlanes(Vec3 u, Vec3 nb, Vec3 s, Vec3 nw, LM_THREAD Mat3& out) {
  if (!(Norm(u) > 0.0f && Norm(s) > 0.0f && Norm(nb) > 0.0f && Norm(nw) > 0.0f)) {
    return false;
  }
  u = Unit(u);
  s = Unit(s);
  Vec3 cb = Cross(u, Unit(nb));
  Vec3 cw = Cross(s, Unit(nw));
  if (!(Norm(cb) > 0.0f && Norm(cw) > 0.0f)) {
    return false;
  }
  cb = Unit(cb);
  cw = Unit(cw);
  nb = Cross(cb, u);
  nw = Cross(cw, s);
  const float body[9] = { u.x, u.y, u.z, nb.x, nb.y, nb.z, cb.x, cb.y, cb.z };
  const float world[9] = { s.x, s.y, s.z, nw.x, nw.y, nw.z, cw.x, cw.y, cw.z };
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out.m[3 * i + j] = world[i] * body[j] + world[3 + i] * body[3 + j] + world[6 + i] * body[6 + j];
    }
  }
  return true;
}

LM_FN bool ReconstructPose(Vec3 u, Vec3 v, Vec3 s, Vec3 t, LM_THREAD Mat3& out) {
  return PoseFromPlanes(u, AccurateCross(u, v), s, AccurateCross(s, t), out);
}

// Deterministic transverse frame, including either pole. No horizontal-distance division.
LM_FN Vec3 Transverse(Vec3 axis) {
  const Vec3 reference = LM_FABS(axis.z) < 0.75f ? Vec3{ 0.0f, 0.0f, 1.0f } : Vec3{ 1.0f, 0.0f, 0.0f };
  return Unit(Cross(reference, axis));
}
LM_FN Vec3 BeamAxis(Lamp lamp, Beam beam) {
  const float horizontal = Norm({ lamp.center.x, lamp.center.y, 0.0f });
  const float cx = horizontal > 0.0f ? lamp.center.x / horizontal : 1.0f;
  const float sx = horizontal > 0.0f ? lamp.center.y / horizontal : 0.0f;
  const float st = LM_SIN(beam.tilt);
  return RotateZ({ -st * LM_COS(beam.azimuth), st * LM_SIN(beam.azimuth), -LM_COS(beam.tilt) }, cx, sx);
}
LM_FN float SpatialWeight(Lamp lamp, Beam beam, Medium medium, Vec3 sky, Vec3 incident, float a, float b) {
  if (!(a > 0.0f && b > 0.0f)) {
    return 0.0f;
  }
  const float z = b * sky.z;
  if ((medium.range > 0.0f && b > medium.range) || (medium.has_z_min && z < medium.z_min) ||
      (medium.has_z_max && z > medium.z_max)) {
    return 0.0f;
  }
  if (medium.crystals.enabled) {
    const float x = b * sky.x, y = b * sky.y;
    if (x < medium.crystals.x_min || x > medium.crystals.x_max || y < medium.crystals.y_min ||
        y > medium.crystals.y_max) {
      return 0.0f;
    }
  }
  if (medium.snow.enabled) {
    // An upward Lambertian patch. The real source's beam was evaluated on L -> G.
    return z >= medium.snow_z ? LM_FMAX(0.0f, incident.z) * LM_EXP(-medium.extinction * (a + b)) : 0.0f;
  }
  if (beam.enabled && Dot(incident, BeamAxis(lamp, beam)) < LM_COS(beam.half_angle)) {
    return 0.0f;
  }
  return LM_EXP(-medium.extinction * (a + b));
}

// alpha in (0,delta), phi about the eye-lamp axis. Construct s without subtracting two
// nearly equal positions at the lamp: s = -cos(delta-alpha)e + sin(delta-alpha)q.
LM_FN Status ToroidGeometry(Vec3 light_point, Event event, float alpha, float phi, LM_THREAD Placement& out) {
  out = {};
  const float distance = Norm(light_point);
  const float sd = Norm(AccurateCross(event.u, event.v));
  const float delta = Deflection(event);
  if (!(distance > 0.0f && sd > 0.0f && delta < LM_PI_F)) {
    return Status::kDegenerate;
  }
  if (!(alpha > 0.0f && alpha < delta)) {
    return Status::kEmpty;
  }
  const Vec3 axis = Scale(light_point, 1.0f / distance);
  const Vec3 q0 = Transverse(axis);
  const Vec3 q = Add(Scale(q0, LM_COS(phi)), Scale(Cross(axis, q0), LM_SIN(phi)));
  out.sky = Add(Scale(axis, LM_COS(alpha)), Scale(q, LM_SIN(alpha)));
  out.incident = Add(Scale(axis, -LM_COS(delta - alpha)), Scale(q, LM_SIN(delta - alpha)));
  out.light_distance = distance;
  out.a = distance * (LM_SIN(alpha) / sd);
  out.b = distance * (LM_SIN(delta - alpha) / sd);
  return PoseFromPlanes(event.u, AccurateCross(event.u, event.v), out.incident, Cross(axis, q), out.pose) ?
             Status::kOk :
             Status::kDegenerate;
}

// rho is supplied by the caller, evaluated at geometry.pose, relative to normalized Haar
// measure (rho=1 for isotropic orientations). Keep geometry and density evaluation separate
// so neither an STL callback nor a duplicate device orientation law is needed.
LM_FN float ToroidWeight(Lamp lamp, Beam beam, Medium medium, Event event, Placement geometry, float haar_density,
                         float alpha_span) {
  const float sd = Norm(AccurateCross(event.u, event.v));
  const float distance = geometry.light_distance;
  if (!(sd > 0.0f && distance > 0.0f && alpha_span > 0.0f)) {
    return 0.0f;
  }
  return (alpha_span / sd) / distance * event.weight * haar_density *
         SpatialWeight(lamp, beam, medium, geometry.sky, geometry.incident, geometry.a, geometry.b);
}
// Returns the proposal/spatial weight with rho omitted. On kOk the caller MUST multiply
// out.weight by rho(out.pose), relative to normalized Haar measure. The pose does not exist
// until this call returns; a pose-dependent density must not be evaluated on the proposal.
LM_FN Status SampleToroid(Lamp lamp, Beam beam, Medium medium, Vec3 light_point, Event event, float xi_alpha,
                          float xi_phi, LM_THREAD Placement& out) {
  const float delta = Deflection(event);
  if (delta == 0.0f && Dot(event.u, event.v) > 0.0f) {
    // Continuous forward limit: alpha = xi_alpha * delta, delta/sin(delta) -> 1.
    // Both legs lie on the eye-source segment. There is no distinguished
    // scattering plane, but the free rotation about u is still uniform.
    out = {};
    const float distance = Norm(light_point);
    if (!(distance > 0.0f)) {
      return Status::kDegenerate;
    }
    const Vec3 axis = Scale(light_point, 1.0f / distance);
    const Vec3 basis = Transverse(axis);
    const float phi = 2.0f * LM_PI_F * xi_phi;
    const Vec3 normal = Add(Scale(basis, LM_COS(phi)), Scale(Cross(axis, basis), LM_SIN(phi)));
    out.sky = axis;
    out.incident = Scale(axis, -1.0f);
    out.light_distance = distance;
    out.a = distance * xi_alpha;
    out.b = distance * (1.0f - xi_alpha);
    if (!PoseFromPlanes(event.u, Transverse(event.u), out.incident, normal, out.pose)) {
      return Status::kDegenerate;
    }
    out.weight = event.weight / distance * SpatialWeight(lamp, beam, medium, out.sky, out.incident, out.a, out.b);
    return Status::kOk;
  }
  const Status status = ToroidGeometry(light_point, event, delta * xi_alpha, 2.0f * LM_PI_F * xi_phi, out);
  if (status == Status::kOk) {
    out.weight = ToroidWeight(lamp, beam, medium, event, out, 1.0f, delta);
  }
  return status;
}

// Uniform ball for Toroid and independent lamp averaging in a reference integrator.
// Inputs are open-unit variates. exp(log(x)/3) is portable without adding another shim.
LM_FN Vec3 SampleLamp(Lamp lamp, float xi_radius, float xi_z, float xi_phi) {
  const float radius = lamp.radius * LM_EXP(LM_LOG(xi_radius) / 3.0f);
  const float z = 2.0f * xi_z - 1.0f;
  const float h = LM_SQRT(LM_FMAX(0.0f, (1.0f - z) * (1.0f + z)));
  const float phi = 2.0f * LM_PI_F * xi_phi;
  return Add(lamp.center, Scale({ h * LM_COS(phi), h * LM_SIN(phi), z }, radius));
}

// Only the compensated operations vary. In particular the sampled lamp offset,
// phase trigonometry, output rounding and weight arithmetic stay float on every path.
struct CompensatedPoseMath {
  using Real = Wide;
  using Vector = WideVec;
  LM_FN static Real From(float x) { return { x, 0 }; }
  LM_FN static Real Sum(float x, float y) { return WideSum(x, y); }
  LM_FN static Real Add(Real x, Real y) { return WideAdd(x, y); }
  LM_FN static Real Sub(Real x, Real y) { return WideSub(x, y); }
  LM_FN static Real Mul(Real x, Real y) { return WideMul(x, y); }
  LM_FN static Real Div(Real x, Real y) { return WideDiv(x, y); }
  LM_FN static Real Min(Real x, Real y) { return WideMin(x, y); }
  LM_FN static Real Max(Real x, Real y) { return WideMax(x, y); }
  LM_FN static Real Abs(Real x) { return WideAbs(x); }
  LM_FN static Real Neg(Real x) { return Negate(x); }
  LM_FN static Real Sqrt(Real x) { return WideSqrt(x); }
  LM_FN static Real Norm(Vector v) { return WideNorm(v); }
  LM_FN static Real Horizontal(Real x, Real y) { return HorizontalNorm(x, y); }
  LM_FN static float Round(Real x) { return Value(x); }
  LM_FN static Vec3 Round(Vector v) { return Rounded(v); }
  LM_FN static float ScaleOf(Vector v) { return LM_FMAX(LM_FABS(v.x.hi), LM_FABS(v.y.hi)); }
  LM_FN static Vector Apply(Mat3 r, Vec3 v) { return WideApply(r, v); }
  LM_FN static Vector Normal(Event event, Mat3 pose) { return PoseNormal(event, pose); }
  LM_FN static Vector Rotate(Vector v, Real c, Real sn) { return WideRotateZ(v, c, sn); }

  // Only speculative arithmetic can request a retry.
  LM_FN static bool ResolveGap(Real, float) { return true; }
  LM_FN static bool ResolveLengths(Real, Real, float) { return true; }
  LM_FN static bool ResolveChord(Real, Real, Lamp, float) { return true; }
};

// Solve a Rz(phi)s0 + b Rz(phi)t0 = -light_point. Eliminating a,b gives
// A*cos(phi)+B*sin(phi)=-C; intersect that line with the unit circle. Keep the
// fold gap amplitude-|C| compensated until its square root, not 1-|C/amplitude|.
// importance_factor: exactly 0 computes 2/|J|; positive finite values replace it
// for an importance-sampled lamp chord. Negative/NaN/infinite factors are invalid.
template <class Math>
LM_FN PoseRoots ClosePoseGeometryT(LampPoint light_point, Event event, Mat3 pose, float proposal_azimuth,
                                   float importance_factor, bool has_chord_phase, float chord_transverse) {
  using Real = typename Math::Real;
  using Vector = typename Math::Vector;
  PoseRoots out = {};
  out.status = Status::kEmpty;
  const Real dx = Math::Neg(Math::Sum(light_point.center.x, light_point.offset.x));
  const Real dy = Math::Neg(Math::Sum(light_point.center.y, light_point.offset.y));
  const Real dz = Math::Neg(Math::Sum(light_point.center.z, light_point.offset.z));
  const Vector displacement = { dx, dy, dz };
  const float distance = Math::Round(Math::Norm(displacement));
  if (!(distance > 0.0f && importance_factor >= 0.0f && importance_factor <= 3.402823466e38f)) {
    out.status = Status::kInvalid;
    return out;
  }
  const Vector s = Math::Apply(pose, event.u);
  const Vector t = Math::Apply(pose, event.v);
  const Vector normal = Math::Normal(event, pose);
  const float scale = Math::ScaleOf(normal);
  if (!(scale > 0.0f)) {
    out.status = Status::kDegenerate;
    return out;
  }
  const Real aa = Math::Add(Math::Mul(normal.x, dx), Math::Mul(normal.y, dy));
  const Real bb = Math::Sub(Math::Mul(normal.x, dy), Math::Mul(normal.y, dx));
  const Real cc = Math::Mul(normal.z, dz);
  const Real amplitude = Math::Horizontal(aa, bb);
  if (!(Math::Round(amplitude) > 0.0f)) {
    out.status = Status::kDegenerate;
    return out;
  }
  const Real gap = Math::Sub(amplitude, Math::Abs(cc));
  if (!Math::ResolveGap(gap, distance)) {
    out.status = Status::kInvalid;
    return out;
  }
  if (!has_chord_phase && !(Math::Round(gap) > 0.0f)) {
    out.status = Math::Round(gap) == 0.0f ? Status::kDegenerate : Status::kEmpty;
    return out;
  }
  const Real target = Math::Div(Math::Neg(cc), amplitude);
  const Real ca = Math::Div(aa, amplitude);
  const Real sa = Math::Div(bb, amplitude);
  // Use the compensated displacement's phase whenever its gap is resolvable.
  // The retained chord phase only rescues a height rounded onto/outside a fold;
  // using that float phase in the interior would perturb grazing lengths by
  // O(epsilon_float/sin(delta)), despite fully compensated length arithmetic.
  const Real transverse =
      has_chord_phase && !(Math::Round(gap) > 0.0f) ?
          Math::From(chord_transverse) :
          Math::Sqrt(Math::Mul(Math::Div(gap, amplitude), Math::Div(Math::Add(amplitude, Math::Abs(cc)), amplitude)));
  // For N = s x t and (nx, ny) = (N.x, N.y) / scale, project the
  // unrotated displacement a*s + b*t onto z and (ny, -nx, 0).
  // The second RHS is (aa*sin(phi) - bb*cos(phi)) / scale = +/-j.
  // The determinant nx*N.x + ny*N.y stays positive without squaring
  // a tiny deflection, so test both length numerators before rotating.
  const Real nx = Math::Div(normal.x, Math::From(scale));
  const Real ny = Math::Div(normal.y, Math::From(scale));
  const Real det = Math::Add(Math::Mul(nx, normal.x), Math::Mul(ny, normal.y));
  const Real j = Math::Div(Math::Mul(amplitude, transverse), Math::From(scale));
  const Real ac = Math::Mul(dz, Math::Sub(Math::Mul(t.x, ny), Math::Mul(t.y, nx)));
  const Real bc = Math::Mul(dz, Math::Sub(Math::Mul(s.y, nx), Math::Mul(s.x, ny)));
  const Real da = Math::Mul(t.z, j);
  const Real db = Math::Mul(s.z, j);
  for (int k = 0; k < 2; ++k) {
    const Real an = k == 0 ? Math::Sub(ac, da) : Math::Add(ac, da);
    const Real bn = k == 0 ? Math::Add(bc, db) : Math::Sub(bc, db);
    if (!Math::ResolveLengths(an, bn, distance)) {
      out.status = Status::kInvalid;
      return out;
    }
    if (!(Math::Round(an) > 0.0f && Math::Round(bn) > 0.0f)) {
      continue;
    }
    const Real side = k == 0 ? transverse : Math::Neg(transverse);
    Real c = Math::Sub(Math::Mul(ca, target), Math::Mul(sa, side));
    Real sn = Math::Add(Math::Mul(sa, target), Math::Mul(ca, side));
    const Real rotation_norm = Math::Horizontal(c, sn);
    c = Math::Div(c, rotation_norm);
    sn = Math::Div(sn, rotation_norm);
    const Vector rs = Math::Rotate(s, c, sn);
    const Vector rt = Math::Rotate(t, c, sn);
    const Real a = Math::Div(an, det);
    const Real b = Math::Div(bn, det);
    if (!(Math::Round(a) > 0.0f && Math::Round(b) > 0.0f)) {
      continue;
    }
    Placement p = {};
    p.sky = Scale(Math::Round(rt), -1.0f);
    p.incident = Math::Round(rs);
    p.pose = RotatePoseZ(pose, Math::Round(c), Math::Round(sn));
    p.a = Math::Round(a);
    p.b = Math::Round(b);
    p.light_distance = distance;
    p.weight = event.weight *
               (importance_factor > 0.0f ? importance_factor : 2.0f / Math::Round(Math::Mul(amplitude, transverse)));
    out.azimuth[out.count] = proposal_azimuth + LM_ATAN2(Math::Round(sn), Math::Round(c));
    out.roots[out.count++] = p;
  }
  if (out.count > 0) {
    out.status = Status::kOk;
  }
  return out;
}

LM_FN PoseRoots ClosePoseGeometry(LampPoint light_point, Event event, Mat3 pose, float proposal_azimuth,
                                  float importance_factor, bool has_chord_phase, float chord_transverse) {
  return ClosePoseGeometryT<CompensatedPoseMath>(light_point, event, pose, proposal_azimuth, importance_factor,
                                                 has_chord_phase, chord_transverse);
}

// Point-lamp entry. A finite-sphere sample must instead pass the intact LampChord
// to ClosePoseLamp, including its unrounded phase and importance factor.
LM_FN PoseRoots ClosePose(Vec3 point, Event event, Mat3 pose, float proposal_azimuth, float importance_factor) {
  const LampPoint light_point = { point, { 0, 0, 0 } };
  return ClosePoseGeometry(light_point, event, pose, proposal_azimuth, importance_factor, false, 0);
}

// Finish each returned root with its OWN density per radian at roots.azimuth[i].
// Zenith/roll were drawn from their exact target law; no evaluation of a singular
// Haar density is involved when either is frozen. Never evaluate rho at proposal azimuth.
LM_FN float PoseWeight(Lamp lamp, Beam beam, Medium medium, Placement root, float azimuth_density) {
  return root.weight * (2.0f * LM_PI_F * azimuth_density) *
         SpatialWeight(lamp, beam, medium, root.sky, root.incident, root.a, root.b);
}

struct LampChord {
  Status status;
  LampPoint point;   // Split coordinates, consumed together with factor/phase by ClosePoseLamp.
  float factor;      // Replaces 2/|J|, includes normalized uniform-volume ball density.
  float transverse;  // Positive cos(arcsine phase), retained before rounding sampled height.
};

// A chord and its phase/factor belong to the SAME event and proposal pose. Keeping them
// together prevents closure from reclassifying an interior sample as a rounded tangent.
template <class Math>
LM_FN PoseRoots ClosePoseLampT(LampChord chord, Event event, Mat3 pose, float proposal_azimuth) {
  if (chord.status != Status::kOk) {
    PoseRoots out = {};
    out.status = chord.status;
    return out;
  }
  if (!(chord.factor > 0.0f && chord.factor <= 3.402823466e38f && chord.transverse > 0.0f &&
        chord.transverse <= 1.0f)) {
    PoseRoots out = {};
    out.status = Status::kInvalid;
    return out;
  }
  return ClosePoseGeometryT<Math>(chord.point, event, pose, proposal_azimuth, chord.factor, true, chord.transverse);
}

LM_FN PoseRoots ClosePoseLamp(LampChord chord, Event event, Mat3 pose, float proposal_azimuth) {
  return ClosePoseLampT<CompensatedPoseMath>(chord, event, pose, proposal_azimuth);
}

// Horizontal disk density proportional to chord length: cz=xi^(1/3).
// Conditional height density is proportional to 1/|J|, integrated by an arcsine.
template <class Math>
LM_FN LampChord SamplePoseLampT(Lamp lamp, Event event, Mat3 pose, float xi_disk, float xi_phi, float xi_height) {
  using Real = typename Math::Real;
  using Vector = typename Math::Vector;
  LampChord out = {};
  out.status = Status::kEmpty;
  const Vector center = { Math::From(lamp.center.x), Math::From(lamp.center.y), Math::From(lamp.center.z) };
  if (!(lamp.radius > 0.0f && Math::Round(Math::Sub(Math::Norm(center), Math::From(lamp.radius))) > 0.0f)) {
    out.status = Status::kInvalid;
    return out;
  }
  const Vector n = Math::Normal(event, pose);
  if (!(Math::Round(Math::Norm(n)) > 0.0f)) {
    out.status = Status::kDegenerate;
    return out;
  }
  const Real nz = Math::Abs(n.z);
  const Real nh = Math::Horizontal(n.x, n.y);
  const float cz = LM_EXP(LM_LOG(xi_disk) / 3.0f);
  const float rr = lamp.radius * LM_SQRT(LM_FMAX(0.0f, (1.0f - cz) * (1.0f + cz)));
  const float phi = 2.0f * LM_PI_F * xi_phi;
  out.point = { lamp.center, { rr * LM_COS(phi), rr * LM_SIN(phi), 0.0f } };
  const float c = lamp.radius * cz;
  const Real horizontal =
      Math::Horizontal(Math::Sum(lamp.center.x, out.point.offset.x), Math::Sum(lamp.center.y, out.point.offset.y));
  const Real denom = Math::Mul(horizontal, nh);  // Includes sin(delta), unlike normalized normals.
  if (!(c > 0.0f && Math::Round(denom) > 0.0f)) {
    out.status = Status::kDegenerate;
    return out;
  }
  if (!Math::ResolveChord(denom, nz, lamp, c)) {
    out.status = Status::kInvalid;
    return out;
  }
  if (Math::Round(nz) == 0.0f) {
    out.point.offset.z = c * (2.0f * xi_height - 1.0f);
    out.factor = 2.0f / Math::Round(denom);
    out.transverse = 1.0f;
    out.status = Status::kOk;
    return out;
  }
  const Real limit = Math::Div(denom, nz);
  const Real low = Math::Max(Math::Sum(lamp.center.z, -c), Math::Neg(limit));
  const Real high = Math::Min(Math::Sum(lamp.center.z, c), limit);
  const Real span = Math::Sub(high, low);
  if (!(Math::Round(span) > 0.0f)) {
    return out;
  }
  // Compute distance to each fold before dividing by limit. Forming center +/- c,
  // or 1 +/- height/limit, in a single float destroys a sub-ULP supported chord.
  const float lo = Math::Round(Math::Div(low, limit));
  const float hi = Math::Round(Math::Div(high, limit));
  const float dx = Math::Round(Math::Div(span, limit));
  const float cl = LM_SQRT(LM_FMAX(0.0f, Math::Round(Math::Div(Math::Add(limit, low), limit))) *
                           LM_FMAX(0.0f, Math::Round(Math::Div(Math::Sub(limit, low), limit))));
  const float ch = LM_SQRT(LM_FMAX(0.0f, Math::Round(Math::Div(Math::Add(limit, high), limit))) *
                           LM_FMAX(0.0f, Math::Round(Math::Div(Math::Sub(limit, high), limit))));
  const float cs = cl + ch;
  const float cosine_span = cl * ch + lo * hi;
  // Large spans need no angle subtraction cancellation protection. Use their
  // monotone endpoint angles so float endpoint rounding cannot flip atan2's
  // numerator negative near pi. Small spans retain the difference-based form.
  const float angle = cs == 0.0f         ? LM_PI_F :
                      cosine_span < 0.0f ? LM_ATAN2(hi, ch) - LM_ATAN2(lo, cl) :
                                           LM_ATAN2(dx * (cl + lo * (hi + lo) / cs), cosine_span);
  const float ratio = angle / dx;
  const float step = xi_height * angle;
  const float half_sine = LM_SIN(0.5f * step);
  const float sinc = step != 0.0f ? LM_SIN(step) / step : 1.0f;
  // z = low*cos(step) + limit*cl*sin(step), rewritten as low + dz. The
  // cos(step)-1 term is needed even when cos(step) itself rounds to exactly 1.
  const Real shift = Math::Add(Math::Mul(low, Math::From(-2.0f * half_sine * half_sine)),
                               Math::Mul(span, Math::From(cl * xi_height * ratio * sinc)));
  out.point.offset.z = Math::Round(Math::Add(Math::Sub(low, Math::From(lamp.center.z)), shift));
  out.factor = (Math::Round(span) / c) * ratio / Math::Round(denom);
  // Retain cos(theta) from the nearer endpoint, without 1-sin(theta)^2 or a
  // cancellation near the opposite endpoint. It remains positive arbitrarily
  // close to a fold, even if the full sampled height rounds to that fold.
  const float remaining = (1.0f - xi_height) * angle;
  out.transverse =
      xi_height <= 0.5f ? cl * LM_COS(step) - lo * LM_SIN(step) : ch * LM_COS(remaining) + hi * LM_SIN(remaining);
  out.transverse = LM_FMIN(1.0f, out.transverse);  // cos(theta) can overshoot 1 by float rounding only.
  out.status = Status::kOk;
  return out;
}

LM_FN LampChord SamplePoseLamp(Lamp lamp, Event event, Mat3 pose, float xi_disk, float xi_phi, float xi_height) {
  return SamplePoseLampT<CompensatedPoseMath>(lamp, event, pose, xi_disk, xi_phi, xi_height);
}

// Sample a ground element uniformly in area and a source point uniformly in
// the lamp volume. Replace the lamp for this placement only. The ordinary
// solver handles G -> crystal -> eye, including its geometry and extinction.
LM_FN float SnowLight(Lamp source, Beam beam, Medium medium, Vec3 origin, float u, float v, LM_THREAD Lamp& patch) {
  const float dx = medium.snow.x_max - medium.snow.x_min, dy = medium.snow.y_max - medium.snow.y_min;
  patch = { { medium.snow.x_min + u * dx, medium.snow.y_min + v * dy, medium.snow_z }, 0 };
  const Vec3 delta = Add(patch.center, Scale(origin, -1));
  const float distance = Norm(delta);
  if (!(distance > 0 && delta.z < 0)) {
    return 0;
  }
  const Vec3 incoming = Scale(delta, 1 / distance);
  if (beam.enabled && Dot(incoming, BeamAxis(source, beam)) < LM_COS(beam.half_angle)) {
    return 0;
  }
  return medium.albedo * (dx * dy) * (-incoming.z) * LM_EXP(-medium.extinction * distance) /
         (LM_PI_F * distance * distance);
}

// Pose closure divides by a projected scattering-plane normal. Near
// straight transmission it can produce a rare, enormous weight from roundoff
// in two cancelling refractions. Switch proposals before sampling the pose.
// Never discard small deflections, change backscatter, or evaluate a density
// with a singular rotation axis against the full Haar measure.
LM_FN Sampler SelectEventSampler(Sampler primary, OrientationSupport support, Event event) {
  if (primary == Sampler::kPose && support.zenith_width > 0.0f && support.roll_width > 0.0f &&
      !support.azimuth_is_atom && Dot(event.u, event.v) > 0.0f) {
    const Vec3 normal = Cross(event.u, event.v);
    if (Dot(normal, normal) <= 1.0e-10f) {
      return Sampler::kToroid;
    }
  }
  return primary;
}

// Policy, not a change to the target law. Narrow = <=15 degrees on either axis.
// A singular density cannot be routed to a full-dimensional sampler as a fallback.
// Near-overhead pose closure is ill-conditioned: refuse singular laws, otherwise use Toroid.
LM_FN Sampler SelectSampler(Lamp lamp, OrientationSupport support) {
  const bool singular = support.zenith_width == 0.0f || support.roll_width == 0.0f || support.azimuth_is_atom;
  const float distance = Norm(lamp.center);
  if (!(distance > lamp.radius && lamp.radius >= 0.0f && support.zenith_width >= 0.0f && support.roll_width >= 0.0f)) {
    return Sampler::kUnsupported;
  }
  const float horizontal = Norm({ lamp.center.x, lamp.center.y, 0.0f });
  if (horizontal / distance < 0.00174533f) {  // 0.1 degree from either pole.
    return singular ? Sampler::kUnsupported : Sampler::kToroid;
  }
  if (support.azimuth_is_atom) {
    return Sampler::kUnsupported;
  }
  return support.zenith_width <= LM_PI_F / 12.0f || support.roll_width <= LM_PI_F / 12.0f ? Sampler::kPose :
                                                                                            Sampler::kToroid;
}

// The continuum density is evaluated on device; only its latitude normalizer is
// prepared once on the host by AxisPoseDensity's native-coordinate quadrature.
// Distribution tags are the pcg_shared.h wire tags, angles are radians.
struct DensityAxis {
  uint32_t type;
  float center, spread;
  float center_lo, spread_lo;  // Residuals of the degree-to-radian conversion.
};
struct PoseDensity {
  DensityAxis azimuth, latitude, roll;
  float latitude_normalizer;
};
LM_CONSTANT int kReuse = 4;

LM_FN Wide PiWide() {
  return { LM_PI_F, -8.742277657347586e-8f };
}
LM_FN float RawDensity(DensityAxis d, Wide x) {
  const Wide center = { d.center, d.center_lo };
  const Wide spread = { d.spread, d.spread_lo };
  const Wide delta = WideSub(x, center);
  if (d.type == lm_pcg::kDistUniform) {
    const Wide half_width = WideMul(spread, { 0.5f, 0 });
    return Value(WideAdd(delta, half_width)) >= 0.0f && Value(WideSub(delta, half_width)) < 0.0f ? 1.0f / d.spread :
                                                                                                   0.0f;
  }
  if (d.type == lm_pcg::kDistGaussian || d.type == lm_pcg::kDistGaussianLegacy) {
    const float z = Value(delta) / d.spread;
    return LM_EXP(-0.5f * z * z) / (LM_SQRT(2.0f * LM_PI_F) * d.spread);
  }
  if (d.type == lm_pcg::kDistZigzag && Value(x) >= 0.0f) {
    float density = 0.0f;
    for (int sign = -1; sign <= 1; sign += 2) {
      const Wide distance = WideAbs(WideSub(sign < 0 ? Negate(x) : x, center));
      const Wide gap = WideSub(spread, distance);
      if (Value(gap) >= 0.0f) {
        density += 1.0f / (LM_PI_F * LM_SQRT(Value(gap) * Value(WideAdd(spread, distance))));
      }
    }
    return density;
  }
  return 0.0f;
}
LM_FN float WrappedDensityWide(DensityAxis d, Wide x) {
  const Wide turn = WideMul(PiWide(), { 2, 0 });
  if (d.type == lm_pcg::kDistUniform && d.spread == 2.0f * LM_PI_F) {
    return 1.0f / (2.0f * LM_PI_F);
  }
  const Wide delta = WideSub(x, { d.center, d.center_lo });
  const int nearest = int(LM_FLOOR(-Value(delta) / turn.hi + 0.5f));
  if (d.type == lm_pcg::kDistLaplacian) {
    const float distance = LM_FABS(Value(WideAdd(delta, WideMul(turn, { float(nearest), 0 }))));
    return (LM_EXP(-distance / d.spread) + LM_EXP(-(turn.hi - distance) / d.spread)) /
           (2.0f * d.spread * (1.0f - LM_EXP(-turn.hi / d.spread)));
  }
  // At most 360-degree scales. Twelve sigma contains the host image sum's
  // exp(-40) relative tail and is also sufficient for every compact law.
  const int radius = (d.type == lm_pcg::kDistGaussian || d.type == lm_pcg::kDistGaussianLegacy) ?
                         int(12.0f * d.spread / turn.hi) + 2 :
                         4;
  float density = 0.0f;
  for (int i = nearest - radius; i <= nearest + radius; ++i) {
    density += RawDensity(d, WideAdd(x, WideMul(turn, { float(i), 0 })));
  }
  return density;
}
LM_FN float WrappedDensity(DensityAxis d, float x, bool flipped = false) {
  return WrappedDensityWide(d, flipped ? WideSub({ x, 0 }, PiWide()) : Wide{ x, 0 });
}
LM_FN float AngularDensityFactor(DensityAxis d, float x, bool flipped) {
  return 2.0f * LM_PI_F * WrappedDensity(d, x, flipped);
}
LM_FN float DensityAngles(PoseDensity density, float azimuth, float latitude, float roll) {
  float sum = 0.0f;
  for (int sheet = 0; sheet < 2; ++sheet) {
    const bool flip = sheet != 0;
    const float lat =
        WrappedDensityWide(density.latitude, flip ? WideSub(PiWide(), { latitude, 0 }) : Wide{ latitude, 0 });
    const float az = AngularDensityFactor(density.azimuth, azimuth, flip);
    const float r = AngularDensityFactor(density.roll, roll, flip);
    // An absent sheet wins over an unbounded arcsine cusp (0 * infinity).
    if (lat > 0.0f && az > 0.0f && r > 0.0f) {
      sum += lat * az * r;
    }
  }
  const float normalizer =
      density.latitude.type == lm_pcg::kDistGaussianLegacy ? LM_COS(latitude) : density.latitude_normalizer;
  return 2.0f * sum / normalizer;
}
LM_FN float DensityAtPose(PoseDensity density, Mat3 pose) {
  const float latitude = LM_ATAN2(pose.m[8], Norm({ pose.m[6], pose.m[7], 0 }));
  return DensityAngles(density, LM_ATAN2(pose.m[5], pose.m[2]), latitude, LM_ATAN2(-pose.m[7], pose.m[6]));
}

struct DeviceParams {
  uint32_t enabled;
  Lamp lamp;
  Beam beam;
  Medium medium;
  OrientationSupport support;
  PoseDensity density;
  lm_pcg::GenRootKernelParams proposal;
  uint32_t guide_roll;
};
struct DeviceSamples {
  Placement placements[2 * kReuse];
  int count;
};
LM_FN float OpenUniform(LM_THREAD lm_pcg::PcgStream& rng) {
  // PCG has a 24-bit grid; midpoint variates stay strictly inside (0,1).
  return LM_FMIN(lm_pcg::pcg_uniform(rng) + 0.5f / 16777216.0f, 1.0f - 1.0f / 16777216.0f);
}
LM_FN Vec3 UniformIncident(LM_THREAD lm_pcg::PcgStream& rng) {
  const float z = 2.0f * OpenUniform(rng) - 1.0f;
  const float phi = 2.0f * LM_PI_F * OpenUniform(rng);
  const float h = LM_SQRT((1.0f - z) * (1.0f + z));
  return { h * LM_COS(phi), h * LM_SIN(phi), z };
}
#if !defined(__METAL_VERSION__)
// The original closure, its two roots, and the lamp chord law stay unchanged.

// The body-frame vertical is k. A positive combination of incident u and
// outgoing v, normalized, runs over the short arc m joining them. Test the
// full range of k.m, including a stationary point strictly inside the arc.
// tu and tv are the forward unit tangents at u and v, respectively.
LM_FN bool RollArcOverlaps(Vec3 k, Vec3 u, Vec3 v, Vec3 tu, Vec3 tv, float lo, float hi) {
  const float a = Dot(k, u), b = Dot(k, v);
  if (LM_FMAX(a, b) >= lo && LM_FMIN(a, b) <= hi) {
    return true;
  }
  const float da = Dot(k, tu), db = Dot(k, tv);
  // g(s) = a cos(s) + da sin(s). Its extremal magnitude is hypot(a,da).
  const float peak2 = a * a + da * da;
  if (a < lo) {
    return da > 0 && db < 0 && (lo <= 0 || peak2 >= lo * lo);
  }
  return da < 0 && db > 0 && (hi >= 0 || peak2 >= hi * hi);
}

// Reconstruct the original PCG mapping (including the latitude sheet).
LM_FN float RollFromTicket(uint32_t ticket, float center, float width, bool flip) {
  const float unit = float(ticket) * (1.0f / lm_pcg::kUniformCount);
  const float angle = (unit - 0.5f) * width + center;
  return flip ? angle + LM_PI_F : angle;
}

// Call immediately after sample_lat_lon_roll(..., &flip) in the kPose branch.
// A return value of 1 with roll unchanged uses the original uniform draw.
LM_FN float GuideUniformPoseRoll(LM_THREAD const DeviceParams& params, Event event, float lat, bool flip,
                                 LM_THREAD lm_pcg::PcgStream& rng, LM_THREAD float& roll) {
  LM_THREAD const lm_pcg::GenRootKernelParams& gp = params.proposal;
  const float turn = 2.0f * LM_PI_F;
  if (params.medium.snow.enabled || gp.roll_type != lm_pcg::kDistUniform || gp.roll_std_rad != turn ||
      params.density.roll.type != lm_pcg::kDistUniform || params.density.roll.spread != turn ||
      params.density.azimuth.type != lm_pcg::kDistUniform || params.density.azimuth.spread != turn) {
    return 1.0f;
  }
  const Vec3 cross = Cross(event.u, event.v);
  const float sin2 = Dot(cross, cross);
  // Merely disable the proposal for poorly conditioned planes, never reject a ray.
  if (!(sin2 > 1.0e-10f)) {
    return 1.0f;
  }
  const Vec3 normal = Scale(cross, 1.0f / LM_SQRT(sin2));
  const Vec3 tu = Cross(normal, event.u), tv = Cross(normal, event.v);

  // Heights of unit vectors from the entire emitting ball towards the eye.
  // Its angular radius is asin(r/D). Saturate at either pole when included.
  const Vec3 light = params.lamp.center;
  const float d = Norm(light);
  if (!(d > params.lamp.radius && params.lamp.radius >= 0.0f)) {
    return 1.0f;
  }
  const float z = -light.z / d, s = params.lamp.radius / d;
  const float c = LM_SQRT(LM_FMAX(0.0f, (1.0f - s) * (1.0f + s)));
  const float radius_z = s * Norm({ light.x, light.y, 0.0f }) / d;
  const float lo = (z <= -c ? -1.0f : z * c - radius_z) - 2.0e-5f;
  const float hi = (z >= c ? 1.0f : z * c + radius_z) + 2.0e-5f;

  // sample_lat_lon_roll draws the uniform roll LAST. Replay that PCG slot
  // without inverting a rounded float angle. Group tickets by low 21 bits.
  // Each phase has eight equiprobable original angles. The mask must be a
  // function of the phase alone, independent of the original high three bits.
  constexpr uint32_t count = lm_pcg::kUniformCount;
  constexpr uint32_t stride = count / 8u;
  lm_pcg::PcgStream replay = rng;
  --replay.slot;
  const uint32_t phase = uint32_t(lm_pcg::pcg_uniform(replay) * count) & (stride - 1u);
  const float r0 = RollFromTicket(phase, gp.roll_mean_rad, gp.roll_std_rad, flip);
  const float cos_lat = LM_COS(lat);
  Vec3 k = { cos_lat * LM_COS(r0), -cos_lat * LM_SIN(r0), LM_SIN(lat) };
  uint32_t mask = 0, hits = 0;
  for (uint32_t j = 0; j < 8u; ++j) {
    const uint32_t hit = RollArcOverlaps(k, event.u, event.v, tu, tv, lo, hi) ? 1u : 0u;
    mask |= hit << j;
    hits += hit;
    const float x = k.x, y = k.y;
    k.x = (x + y) * 0.7071067811865475f;
    k.y = (y - x) * 0.7071067811865475f;
  }
  if (hits == 0u || hits == 8u) {
    return 1.0f;
  }

  // Reserve 1/8 of the proposal for all eight candidates. Apportion every
  // remaining integer ticket to a hit. A false negative still has support.
  constexpr uint32_t base = stride / 8u, pool = count - 8u * base;
  const uint32_t bonus = pool / hits;
  uint32_t extra = pool - bonus * hits;
  uint32_t ticket = uint32_t(lm_pcg::pcg_uniform(rng) * count);
  for (uint32_t j = 0; j < 8u; ++j) {
    uint32_t mass = base;
    if (mask & (1u << j)) {
      mass += bonus + (extra > 0u ? 1u : 0u);
      if (extra > 0u) {
        --extra;
      }
    }
    if (ticket < mass) {
      roll = RollFromTicket(phase + j * stride, gp.roll_mean_rad, gp.roll_std_rad, flip);
      return float(stride) / float(mass);  // (1/8) / (mass/count).
    }
    ticket -= mass;
  }
  return 1.0f;  // Unreachable: the masses partition [0,count).
}
#endif

// All Space-2 physics, including fold-sheet conditional azimuth density, lives
// here. Backends only filter the event and scatter these placements into planes.
LM_FN DeviceSamples SampleEvent(DeviceParams params, Event event, LM_THREAD lm_pcg::PcgStream& rng,
                                LM_DEVICE const float* theta, LM_DEVICE const float* cdf,
                                LM_DEVICE const float* flip_lut) {
  DeviceSamples samples = {};
  event.weight /= float(kReuse);
  const Sampler primary = SelectSampler(params.lamp, params.support);
  for (int reuse = 0; reuse < kReuse; ++reuse) {
    Lamp lamp = params.lamp;
    Sampler sampler = primary;
    Event sample = event;
    if (params.medium.snow.enabled) {
      const auto origin = SampleLamp(params.lamp, OpenUniform(rng), OpenUniform(rng), OpenUniform(rng));
      sample.weight *=
          SnowLight(params.lamp, params.beam, params.medium, origin, OpenUniform(rng), OpenUniform(rng), lamp);
      if (!(sample.weight > 0)) {
        continue;
      }
      sampler = SelectSampler(lamp, params.support);
    }
    if (SelectEventSampler(sampler, params.support, sample) == Sampler::kToroid) {
      const Vec3 point = SampleLamp(lamp, OpenUniform(rng), OpenUniform(rng), OpenUniform(rng));
      Placement p = {};
      if (SampleToroid(lamp, params.beam, params.medium, point, sample, OpenUniform(rng), OpenUniform(rng), p) ==
          Status::kOk) {
        p.weight *= DensityAtPose(params.density, p.pose);
        if (p.weight > 0.0f) {
          samples.placements[samples.count++] = p;
        }
      }
    } else if (sampler == Sampler::kPose) {
      auto gp = params.proposal;
      gp.az_type = lm_pcg::kDistUniform;
      gp.az_mean_rad = 0.0f;
      gp.az_std_rad = 2.0f * LM_PI_F;
      float az, lat, roll;
      bool flip = false;
      lm_pcg::sample_lat_lon_roll(rng, gp, theta, cdf, flip_lut, az, lat, roll, nullptr, &flip);
#if !defined(__METAL_VERSION__)
      if (params.guide_roll) {
        sample.weight *= GuideUniformPoseRoll(params, sample, lat, flip, rng, roll);
      }
#endif
      Mat3 pose;
      lm_pcg::build_crystal_rotation_9(az, lat, roll, pose.m);
      const PoseRoots roots =
          lamp.radius > 0.0f ?
              ClosePoseLamp(SamplePoseLamp(lamp, sample, pose, OpenUniform(rng), OpenUniform(rng), OpenUniform(rng)),
                            sample, pose, az) :
              ClosePose(lamp.center, sample, pose, az, 0);
      for (int i = 0; i < roots.count; ++i) {
        Placement p = roots.roots[i];
        p.weight = PoseWeight(lamp, params.beam, params.medium, p,
                              WrappedDensity(params.density.azimuth, roots.azimuth[i], flip));
        if (p.weight > 0.0f) {
          samples.placements[samples.count++] = p;
        }
      }
    }
  }
  return samples;
}

}  // namespace divergent
}  // namespace lumice
#endif  // LUMICE_DIVERGENT_SHARED_H_
