#ifndef CORE_DIVERGENT_H_
#define CORE_DIVERGENT_H_

// Divergent light (a lamp at finite distance): direct Monte Carlo, no parallel-light database.
//
// Observer at the origin, lamp at L = (lamp_d, 0, lamp_h) (azimuth 0, the same pixel a sun at
// altitude atan(lamp_h / lamp_d), azimuth 0 would have).  D = O - L.
//
// A traced ray gives the incident direction s0 and an exit direction t0 (both in the world frame) for
// one sampled crystal orientation.  If the orientation law does not change under rotation about the
// vertical, then Rz(phi) applied to the whole event is an equally likely event, and the triangle
// lamp - crystal - eye closes when
//
//        a Rz(phi) s0 + b Rz(phi) t0 = D ,   a = |lamp -> crystal| > 0,  b = |crystal -> eye| > 0.
//
// The z row is linear in (a, b), the horizontal rows give one quadratic (0, 1 or 2 roots), phi follows.
// Each root is one light point in the sky, in the direction -Rz(phi) t0, with weight
//
//        w * 2 / |J| ,   J = (z x D) . (s x t) = det d(a s + b t) / d(phi, a, b),
//
// for light directions uniform on the sphere ("diameter": 360).  |J| = D_h sin(chi) |cos(beta)| goes to
// zero on the great circle through the lamp perpendicular to the lamp's vertical circle (the fold): the
// two roots merge there and the weight blows up.  A lamp of finite size removes it in closed form:
// J^2 is quadratic in D_z, so the lamp point's height can be drawn with density ~ 1/|J| (an arcsine law)
// and the weight loses its 1 / |cos(beta)| (1 / sin(chi) stays: the lamp and the anti-lamp point remain heavy-tailed).
//
// Switched on by the scene (scene.light_source.lamp, core LampParam): the lamp sits at the light
// source's altitude and azimuth, at the given straight-line distance.  With the lamp on, the
// simulator draws the light directions uniformly on the sphere by itself, whatever "diameter" says.
// Lengths are in any one unit (metres in the GUI).  Beam: half-angle of the cone the lamp shines
// into (degrees; 180 = all directions), tilt of its axis from straight down, and the direction the
// axis is tilted towards (0 = towards the observer, +90 = to the observer's right).
//
// The solver itself lives in core/divergent_core.hpp (shared with the CUDA backend).

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/divergent_core.hpp"
#include "core/scene_values.hpp"

namespace lumice {
namespace divergent {

using Params = BasicParams<double>;

inline bool Same(const Params& a, const Params& b) {
  return a.on == b.on && a.lamp_d == b.lamp_d && a.lamp_h == b.lamp_h && a.lamp_r == b.lamp_r && a.lamp_k == b.lamp_k &&
         a.rmax == b.rmax && a.zlo == b.zlo && a.zhi == b.zhi && a.ext == b.ext && a.az_cos == b.az_cos &&
         a.az_sin == b.az_sin && a.cone_on == b.cone_on && a.cone_cos == b.cone_cos && a.cone_ax[0] == b.cone_ax[0] &&
         a.cone_ax[1] == b.cone_ax[1] && a.cone_ax[2] == b.cone_ax[2];
}

// Beam cone from its three angles (degrees).  half_angle >= 180 (or <= 0): the lamp shines everywhere.
// tilt: angle of the axis from straight down.  azimuth: the horizontal direction the axis leans to,
// 0 = towards the observer, +90 = to the observer's right, -90 = to the left, as the observer faces
// the lamp.  Solver frame: the observer is at -x from the lamp, and +y is the observer's right in
// the rendered picture (checked by rendering a beam leaning each way).
inline void SetBeam(Params* p, double half_angle, double tilt, double azimuth) {
  constexpr double kDeg = 3.14159265358979323846 / 180.0;
  p->cone_on = half_angle > 0.0 && half_angle < 180.0;
  if (!p->cone_on) {
    return;
  }
  p->cone_cos = std::cos(half_angle * kDeg);
  const double st = std::sin(tilt * kDeg);
  p->cone_ax[0] = -st * std::cos(azimuth * kDeg);
  p->cone_ax[1] = st * std::sin(azimuth * kDeg);
  p->cone_ax[2] = -std::cos(tilt * kDeg);
}

// The direct method needs a horizontal eye -> lamp distance: rotation about the vertical is the knob
// that closes the triangle, and it does nothing for a lamp straight overhead.  A lamp closer to the
// vertical than this is moved out to it (the weights are heavy-tailed long before that).
constexpr double kMaxLampAltitudeDeg = 89.9;

// From the scene: the lamp is seen at the light source's altitude / azimuth, `distance_` away.
inline Params FromConfig(const SunParam& sun) {
  Params p;
  const LampParam& l = sun.lamp_;
  if (!l.on_ || !(l.distance_ > 0.0f)) {
    return p;
  }
  constexpr double kDeg = 3.14159265358979323846 / 180.0;
  const double alt = std::max(-kMaxLampAltitudeDeg, std::min(kMaxLampAltitudeDeg, static_cast<double>(sun.altitude_)));
  p.on = true;
  p.lamp_d = l.distance_ * std::cos(alt * kDeg);
  p.lamp_h = l.distance_ * std::sin(alt * kDeg);
  p.lamp_r = std::max(0.0, static_cast<double>(l.radius_));
  p.lamp_k = std::max(1, std::min(kMaxLampPoints, l.points_));
  p.rmax = std::max(0.0, static_cast<double>(l.range_));
  if (l.has_z_min_) p.zlo = l.z_min_;
  if (l.has_z_max_) p.zhi = l.z_max_;
  p.ext = std::max(0.0, static_cast<double>(l.extinction_));
  p.az_cos = std::cos(sun.azimuth_ * kDeg);
  p.az_sin = std::sin(sun.azimuth_ * kDeg);
  SetBeam(&p, l.beam_half_angle_, l.beam_tilt_, l.beam_azimuth_);
  return p;
}

// Per exit ray.  s0f, t0f: incident and exit directions in the world frame.  uniform(): a draw in [0, 1).
// Writes up to kMaxOut (direction, weight factor) pairs and returns their number; the caller multiplies
// the ray's own weight by the factor.  Returns -1 for an undeviated ray (it lands on the lamp itself).
template <typename Uniform>
inline int Place(const Params& P, const float* s0f, const float* t0f, Uniform&& uniform,  //
                 float (*out_d)[3], float* out_f) {
  Event<double> ev;
  const int K = Prepare<double>(P, s0f, t0f, &ev);
  if (K <= 0) {
    return K;
  }
  int nout = 0;
  for (int k = 0; k < K; k++) {
    double u1 = 0.0;
    double u2 = 0.0;
    double u3 = 0.0;
    if (P.lamp_r > 0.0) {
      u1 = uniform();
      u2 = uniform();
      u3 = uniform();
    }
    nout += PlacePoint<double>(P, ev, K, u1, u2, u3, out_d + nout, out_f + nout);
  }
  return nout;
}

}  // namespace divergent
}  // namespace lumice

#endif  // CORE_DIVERGENT_H_
