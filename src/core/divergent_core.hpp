#ifndef CORE_DIVERGENT_CORE_H_
#define CORE_DIVERGENT_CORE_H_

// Divergent light (a lamp at finite distance): the placement solver, written so that the same text
// compiles for the host (C++17) and for a CUDA kernel (nvcc).  Nothing here allocates, throws or
// touches the standard library beyond <cmath>.  See core/divergent.hpp for the method and for the
// host-side helpers (scene / environment -> Params).
//
// The solver is a template on the real type: the host uses double; the CUDA backend can use float
// (fast on consumer GPUs) or double (see kDivergentDeviceDouble in cuda_trace_backend.cu).

#include <cmath>

#if defined(__CUDACC__)
#define LMDIV_FN __host__ __device__ inline
#else
#define LMDIV_FN inline
#endif

namespace lumice {
namespace divergent {

constexpr int kMaxLampPoints = 16;
constexpr int kMaxOut = 2 * kMaxLampPoints;
constexpr double kNoLimit = 1e30;  // "no height limit" (finite, so it survives any float mode)

template <typename R>
struct BasicParams {
  bool on = false;
  R lamp_d = 0;  // horizontal distance eye -> lamp (> 0)
  R lamp_h = 0;  // height of the lamp above the eye
  R lamp_r = 0;  // lamp radius (uniform ball); 0 = point lamp
  int lamp_k = 4;
  R rmax = 0;  // crystals only within this distance of the eye; 0 = no limit
  R zlo = static_cast<R>(-kNoLimit);  // crystals only in this height range (relative to the eye)
  R zhi = static_cast<R>(kNoLimit);
  R ext = 0;  // extinction per unit length along lamp -> crystal -> eye
  // Lamp azimuth: the picture for a lamp at azimuth A is the azimuth-0 picture turned by A about the
  // vertical, so the solver stays at azimuth 0 and every light point is turned on the way out.
  R az_cos = 1;
  R az_sin = 0;
  // Beam: the lamp shines only into a cone (hard edge).  cone_ax is the unit axis in the solver frame
  // (eye at the origin, lamp at (lamp_d, 0, lamp_h)); a light direction u is lit when u . cone_ax >= cone_cos.
  bool cone_on = false;
  R cone_cos = -1;
  R cone_ax[3] = { 0, 0, -1 };
};

template <typename R, typename S>
LMDIV_FN BasicParams<R> Cast(const BasicParams<S>& p) {
  BasicParams<R> q;
  q.on = p.on;
  q.lamp_d = static_cast<R>(p.lamp_d);
  q.lamp_h = static_cast<R>(p.lamp_h);
  q.lamp_r = static_cast<R>(p.lamp_r);
  q.lamp_k = p.lamp_k;
  q.rmax = static_cast<R>(p.rmax);
  q.zlo = static_cast<R>(p.zlo);
  q.zhi = static_cast<R>(p.zhi);
  q.ext = static_cast<R>(p.ext);
  q.az_cos = static_cast<R>(p.az_cos);
  q.az_sin = static_cast<R>(p.az_sin);
  q.cone_on = p.cone_on;
  q.cone_cos = static_cast<R>(p.cone_cos);
  q.cone_ax[0] = static_cast<R>(p.cone_ax[0]);
  q.cone_ax[1] = static_cast<R>(p.cone_ax[1]);
  q.cone_ax[2] = static_cast<R>(p.cone_ax[2]);
  return q;
}

// ---- scalar helpers (explicit float / double versions: no reliance on overload sets on the device) ----
LMDIV_FN float DSqrt(float x) { return sqrtf(x); }
LMDIV_FN double DSqrt(double x) { return sqrt(x); }
LMDIV_FN float DFabs(float x) { return fabsf(x); }
LMDIV_FN double DFabs(double x) { return fabs(x); }
LMDIV_FN float DAsin(float x) { return asinf(x); }
LMDIV_FN double DAsin(double x) { return asin(x); }
LMDIV_FN float DAtan2(float y, float x) { return atan2f(y, x); }
LMDIV_FN double DAtan2(double y, double x) { return atan2(y, x); }
LMDIV_FN float DSin(float x) { return sinf(x); }
LMDIV_FN double DSin(double x) { return sin(x); }
LMDIV_FN float DCos(float x) { return cosf(x); }
LMDIV_FN double DCos(double x) { return cos(x); }
LMDIV_FN float DExp(float x) { return expf(x); }
LMDIV_FN double DExp(double x) { return exp(x); }
LMDIV_FN float DCbrt(float x) { return cbrtf(x); }
LMDIV_FN double DCbrt(double x) { return cbrt(x); }
template <typename R>
LMDIV_FN R DMin(R a, R b) {
  return a < b ? a : b;
}
template <typename R>
LMDIV_FN R DMax(R a, R b) {
  return a > b ? a : b;
}
// A tolerance that depends on the real type: d for double, f for float.
template <typename R>
LMDIV_FN R Tol(double d, float f) {
  return sizeof(R) == sizeof(double) ? static_cast<R>(d) : static_cast<R>(f);
}

// One lamp point: D = (Dx, Dy, Dz) = eye - lamp point.  Writes every root (propagation direction +
// weight factor) to out_d / out_f (room for 2) and returns their number.  wfac > 0 replaces 2 / |J|
// (finite lamp); `scale` multiplies the factor (1 / number of lamp points).
template <typename R>
LMDIV_FN int PlaceOne(const BasicParams<R>& P, const R* s, const R* t, const R* n,  //
                      R Dx, R Dy, R Dz, R wfac, R scale, float (*out_d)[3], float* out_f) {
  const R Dh2 = Dx * Dx + Dy * Dy;
  if (!(Dh2 > 0)) {
    return 0;
  }
  // Horizontal part of v = a s + b t as an affine function of the remaining unknown x.
  R c0 = 0;
  R c1 = 0;
  R d0 = 0;
  R d1 = 0;
  R al0 = 0;
  R al1 = 0;
  const bool elim_a = DFabs(s[2]) >= DFabs(t[2]);
  if (elim_a) {  // a = al0 + al1 b, x = b
    if (DFabs(s[2]) < Tol<R>(1e-12, 1e-6f)) {
      return 0;
    }
    al0 = Dz / s[2];
    al1 = -t[2] / s[2];
    c0 = al0 * s[0];
    c1 = al1 * s[0] + t[0];
    d0 = al0 * s[1];
    d1 = al1 * s[1] + t[1];
  } else {  // b = al0 + al1 a, x = a
    al0 = Dz / t[2];
    al1 = -s[2] / t[2];
    c0 = al0 * t[0];
    c1 = s[0] + al1 * t[0];
    d0 = al0 * t[1];
    d1 = s[1] + al1 * t[1];
  }
  const R qa = c1 * c1 + d1 * d1;
  const R qb = c0 * c1 + d0 * d1;
  const R qc = c0 * c0 + d0 * d0 - Dh2;
  R roots[2] = { 0, 0 };
  int nr = 0;
  if (qa < Tol<R>(1e-300, 1e-30f)) {
    if (DFabs(qb) > 0) {
      roots[nr++] = -qc / (2 * qb);
    }
  } else {
    const R disc = qb * qb - qa * qc;
    if (disc > 0) {
      const R sq = DSqrt(disc);
      const R q = -(qb + (qb >= 0 ? sq : -sq));
      roots[nr++] = q / qa;
      if (q != 0) {
        roots[nr++] = qc / q;
      }
    }
  }
  int nout = 0;
  for (int k = 0; k < nr; k++) {
    const R x = roots[k];
    const R a = elim_a ? al0 + al1 * x : x;
    const R b = elim_a ? x : al0 + al1 * x;
    if (!(a > 0) || !(b > 0)) {
      continue;
    }
    const R hx = c0 + c1 * x;
    const R hy = d0 + d1 * x;
    const R J = -hy * n[0] + hx * n[1];  // (z x v) . (s x t), v = (hx, hy, Dz)
    if (J == 0) {
      continue;
    }
    // Rotation about z taking (hx, hy) to (Dx, Dy).  hx^2 + hy^2 = Dh2 at a root; dividing by the
    // actual length keeps the rotation exact when rounding (float) leaves the two slightly apart.
    const R h2 = hx * hx + hy * hy;
    if (!(h2 > 0)) {
      continue;
    }
    const R inv = 1 / DSqrt(h2 * Dh2);
    const R cph = (hx * Dx + hy * Dy) * inv;
    const R sph = (hx * Dy - hy * Dx) * inv;
    // Crystal position relative to the eye: P = -b t.
    const R pz = -b * t[2];
    if (pz < P.zlo || pz > P.zhi) {
      continue;
    }
    if (P.rmax > 0 && b > P.rmax) {
      continue;
    }
    if (P.cone_on) {  // light leaves the lamp along Rz(phi) s
      const R ux = cph * s[0] - sph * s[1];
      const R uy = sph * s[0] + cph * s[1];
      if (ux * P.cone_ax[0] + uy * P.cone_ax[1] + s[2] * P.cone_ax[2] < P.cone_cos) {
        continue;
      }
    }
    const R tx = cph * t[0] - sph * t[1];
    const R ty = sph * t[0] + cph * t[1];
    R f = (wfac > 0 ? wfac : 2 / DFabs(J)) * scale;
    if (P.ext > 0) {
      f *= DExp(-P.ext * (a + b));
    }
    out_d[nout][0] = static_cast<float>(P.az_cos * tx - P.az_sin * ty);
    out_d[nout][1] = static_cast<float>(P.az_sin * tx + P.az_cos * ty);
    out_d[nout][2] = static_cast<float>(t[2]);
    out_f[nout] = static_cast<float>(f);
    nout++;
  }
  return nout;
}

// What one exit ray needs before its lamp points are drawn.
template <typename R>
struct Event {
  R s[3];
  R t[3];
  R n[3];  // s x t
  R sinchi = 0;
  R nz = 0;   // n_z / |n|
  R anz = 0;  // |nz|
};

// s0f, t0f: incident and exit directions in the world frame.  Returns
//   -1  undeviated ray (it lands on the lamp itself; the caller keeps it out of the picture),
//    0  nothing can land (beyond the fold for the whole lamp),
//    K  the number of lamp points to draw with PlacePoint (1 for a point lamp).
template <typename R>
LMDIV_FN int Prepare(const BasicParams<R>& P, const float* s0f, const float* t0f, Event<R>* ev) {
  for (int i = 0; i < 3; i++) {
    ev->s[i] = static_cast<R>(s0f[i]);
    ev->t[i] = static_cast<R>(t0f[i]);
  }
  const R* s = ev->s;
  const R* t = ev->t;
  ev->n[0] = s[1] * t[2] - s[2] * t[1];
  ev->n[1] = s[2] * t[0] - s[0] * t[2];
  ev->n[2] = s[0] * t[1] - s[1] * t[0];
  const R sin2 = ev->n[0] * ev->n[0] + ev->n[1] * ev->n[1] + ev->n[2] * ev->n[2];
  if (sin2 < static_cast<R>(1e-10)) {  // float directions: chi < 1e-5 rad counts as undeviated
    return -1;
  }
  ev->sinchi = DSqrt(sin2);
  ev->nz = ev->n[2] / ev->sinchi;
  ev->anz = DFabs(ev->nz);
  if (!(P.lamp_r > 0)) {
    return 1;
  }
  int K = 1;
  if (ev->anz > static_cast<R>(1e-5)) {
    // A lamp point D has a root only if |D_z| < U(D) = D_h sqrt(1 - Nz^2) / |Nz|  (J^2 > 0).  Over the ball,
    // U - |D_z| <= gap + rho sqrt(1 + (U0 / lamp_d)^2), so far enough beyond the fold nothing can land.
    const R ulim0 = P.lamp_d * DSqrt(DMax<R>(0, 1 - ev->nz * ev->nz)) / ev->anz;
    const R gap = ulim0 - DFabs(P.lamp_h);
    const R reach = P.lamp_r * (1 + DFabs(P.lamp_h) / P.lamp_d);
    if (gap < static_cast<R>(-1.0001) * reach) {
      return 0;
    }
    if (P.lamp_k > 1 && gap < 6 * reach) {  // more lamp points only where the fold is within reach
      K = P.lamp_k;
    }
  }
  return K;
}

// One lamp point of the K that Prepare asked for.  u1, u2, u3: independent draws in [0, 1) (not
// used by a point lamp).  Writes up to 2 (direction, weight factor) pairs, the factor already
// divided by K; returns their number.
//
// Finite lamp: (qx, qy) across the ball with density ~ chord length (cz = cbrt(u1) is the half chord
// over the radius), then the height along the chord by the arcsine law that cancels 1 / |cos(beta)|.
template <typename R>
LMDIV_FN int PlacePoint(const BasicParams<R>& P, const Event<R>& ev, int K, R u1, R u2, R u3,  //
                        float (*out_d)[3], float* out_f) {
  const R Dx0 = -P.lamp_d;
  const R Dz0 = -P.lamp_h;
  if (!(P.lamp_r > 0)) {
    return PlaceOne<R>(P, ev.s, ev.t, ev.n, Dx0, 0, Dz0, 0, 1, out_d, out_f);
  }
  const R rho = P.lamp_r;
  const R scale = static_cast<R>(1) / static_cast<R>(K);
  const R cz = DCbrt(u1);
  const R rr = DSqrt(DMax<R>(0, 1 - cz * cz));
  const R ang = static_cast<R>(6.283185307179586) * u2;
  const R qx = rr * DCos(ang);
  const R qy = rr * DSin(ang);
  const R Dx = Dx0 - rho * qx;
  const R Dy = -rho * qy;
  const R c = rho * cz;  // half chord of the lamp ball
  if (ev.anz <= static_cast<R>(1e-5)) {
    return PlaceOne<R>(P, ev.s, ev.t, ev.n, Dx, Dy, Dz0 - c * (2 * u3 - 1), 0, scale, out_d, out_f);
  }
  if (!(c >= Tol<R>(1e-12, 1e-7f) * DMax<R>(rho, 1))) {
    return 0;
  }
  // |Dz| < ulim  <=>  J^2 > 0
  const R ulim = DSqrt((Dx * Dx + Dy * Dy) * DMax<R>(0, 1 - ev.nz * ev.nz)) / ev.anz;
  const R x_lo_raw = (Dz0 - c) / ulim;
  const R x_hi_raw = (Dz0 + c) / ulim;
  const R x_lo = DMax<R>(-1, DMin<R>(1, x_lo_raw));
  const R x_hi = DMax<R>(-1, DMin<R>(1, x_hi_raw));
  // dth = asin(x_hi) - asin(x_lo), from the DIFFERENCE of the arguments rather than by subtracting the
  // two arcsines.  Where the scattering plane is nearly vertical (the lamp's meridian in the sky) ulim is
  // huge and the two arguments are nearly equal: dth ~ 2 c |nz| / D_h, which for a far or small lamp is
  // far below what a float subtraction resolves.  (It used to be cut off at 1e-6 in float, and that left
  // a dark line on the meridian, the wider the farther and the smaller the lamp.)
  //   sin(dth) = x_hi c_lo - x_lo c_hi = dx (c_lo + x_lo (x_hi + x_lo) / (c_lo + c_hi)),  c = sqrt(1 - x^2)
  //   cos(dth) = c_lo c_hi + x_lo x_hi
  const bool whole = (x_lo_raw > -1) && (x_hi_raw < 1);  // the whole chord is on this side of the fold
  const R dx = whole ? 2 * c / ulim : x_hi - x_lo;
  if (!(dx > 0)) {  // the whole chord lies beyond the fold
    return 0;
  }
  const R c_lo = DSqrt(DMax<R>(0, 1 - x_lo * x_lo));
  const R c_hi = DSqrt(DMax<R>(0, 1 - x_hi * x_hi));
  const R csum = c_lo + c_hi;
  R dth = static_cast<R>(3.141592653589793);  // x_lo = -1 and x_hi = 1: the chord spans the whole range
  if (csum > 0) {
    dth = DAtan2(dx * (c_lo + x_lo * (x_hi + x_lo) / csum), c_lo * c_hi + x_lo * x_hi);
  }
  if (!(dth > Tol<R>(1e-300, 1e-30f))) {
    return 0;
  }
  const R Dz = ulim * DSin(DAsin(x_lo) + u3 * dth);
  const R wfac = 2 * dth / (2 * c * ev.sinchi * ev.anz);
  return PlaceOne<R>(P, ev.s, ev.t, ev.n, Dx, Dy, Dz, wfac, scale, out_d, out_f);
}

}  // namespace divergent
}  // namespace lumice

#endif  // CORE_DIVERGENT_CORE_H_
