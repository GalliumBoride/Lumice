#ifndef LUMICE_CORE_SCENE_VALUES_HPP_
#define LUMICE_CORE_SCENE_VALUES_HPP_

#include <variant>
#include <vector>

#include "core/crystal_param.hpp"
#include "util/illuminant_type.hpp"
namespace lumice {

// Every field carries a default so that a partially filled `SunParam` is a well-defined value
// rather than an uninitialized read. The zeros are the same bytes `SunParam p{}` (the JSON
// decoder's starting point) already produced, so no default changed; what changed is that
// `SunParam s; s.altitude_ = x;` no longer leaves `azimuth_` holding whatever the stack held.
// That shape put a NaN into the annotation layer's sun direction, whose normalizer then fell
// back to the zenith and moved a whole family of circles — intermittently, since it depended
// on the previous frame's residue.
// Divergent light: a lamp at finite distance instead of the sun (core/divergent.hpp).  The lamp is
// seen from the eye at the light source's altitude / azimuth; JSON: scene.light_source.lamp, whose
// presence switches the mode on.  Lengths are in one unit of the user's choice (metres in the GUI).
struct LampParam {
  bool on_ = false;
  float distance_ = 0.0f;    // eye -> lamp, straight line (> 0)
  float radius_ = 0.0f;      // lamp radius (uniform ball); 0 = point lamp
  float range_ = 0.0f;       // crystals only within this distance of the eye; 0 = no limit
  bool has_z_min_ = false;   // crystals only above z_min_ / below z_max_ (height relative to the eye)
  float z_min_ = 0.0f;
  bool has_z_max_ = false;
  float z_max_ = 0.0f;
  float extinction_ = 0.0f;  // per unit length along lamp -> crystal -> eye
  int points_ = 4;           // lamp points per exit ray near the fold when radius_ > 0
  // Beam (degrees): the lamp shines only into a cone of this half-angle; >= 180 = all directions.
  // The axis is tilted beam_tilt_ from straight down, towards beam_azimuth_ (0 = towards the
  // observer, +90 = to the observer's right).  JSON: lamp.beam = {half_angle, tilt, azimuth}.
  float beam_half_angle_ = 180.0f;
  float beam_tilt_ = 0.0f;
  float beam_azimuth_ = 0.0f;
};

struct SunParam {
  float altitude_{};  // Degree
  float azimuth_{};   // Degree
  float diameter_{};  // Degree
  LampParam lamp_{};
};

struct WlParam {
  float wl_;
  float weight_;
};

using SpectrumConfig = std::variant<std::vector<WlParam>, IlluminantType>;

struct LightSourceConfig {
  SunParam param_;
  SpectrumConfig spectrum_;
};


using CrystalParam = std::variant<PrismCrystalParam, PyramidCrystalParam>;

struct CrystalConfig {
  IdType id_;
  CrystalParam param_;
  AxisDistribution axis_;
};


}  // namespace lumice

#endif  // LUMICE_CORE_SCENE_VALUES_HPP_
