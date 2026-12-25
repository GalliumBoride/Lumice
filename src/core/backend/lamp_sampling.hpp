#ifndef LUMICE_CORE_BACKEND_LAMP_SAMPLING_HPP_
#define LUMICE_CORE_BACKEND_LAMP_SAMPLING_HPP_

#include <cmath>
#include <variant>

#include "config/proj_config.hpp"
#include "core/lamp_transmission.hpp"
#include "core/shared/divergent_shared.h"
#include "core/trace_ops.hpp"

namespace lumice {

// One exit per root is noisier and an order of magnitude cheaper on a GPU, for
// any fixed crystal and any orientation. The caller also excludes capture and
// grouped outputs.
inline bool SupportsSingleExit(const SceneConfig& scene, size_t entry, bool beam_enabled, divergent::Sampler sampler) {
  const auto* spectrum = std::get_if<IlluminantType>(&scene.light_source_.spectrum_);
  if (!spectrum || *spectrum != IlluminantType::kD65 || !scene.light_source_.lamp_ || scene.max_hits_ > 8 ||
      beam_enabled || sampler == divergent::Sampler::kUnsupported) {
    return false;
  }
  const auto& setting = scene.ms_.at(0).setting_.at(entry);
  const auto* filter = std::get_if<SimpleFilterParam>(&setting.filter_.param_);
  if (!filter || !std::holds_alternative<NoneFilterParam>(*filter) ||
      setting.filter_.action_ != FilterConfig::kFilterIn) {
    return false;
  }
  const auto& crystal = setting.crystal_;
  return IsDeterministic(crystal.param_);
}

// A prism of free azimuth and roll with a spread tilt.
inline bool IsTurningPrism(const CrystalConfig& crystal, divergent::Sampler sampler) {
  const auto& axis = crystal.axis_;
  return sampler == divergent::Sampler::kPose && std::holds_alternative<PrismCrystalParam>(crystal.param_) &&
         axis.IsAzRotationallySymmetric() && axis.IsRollRotationallySymmetric() &&
         axis.latitude_dist.type == DistributionType::kGaussian && axis.latitude_dist.Std() > 0;
}

// For a backend that integrates the transmission of a sole regular prism only.
inline bool SupportsSingleExit(const SceneConfig& scene, bool beam_enabled, divergent::Sampler sampler) {
  return HasSingleLampEntry(scene) && IsTurningPrism(scene.ms_[0].setting_[0].crystal_, sampler) &&
         SupportsSingleExit(scene, 0, beam_enabled, sampler);
}

// CPU placement is expensive enough to trade exit coverage for more roots per
// second only for horizontal columns. Independent transmission additionally
// validates the realized regular prism and medium before the caller enables it.
inline bool SupportsCpuSingleExit(const SceneConfig& scene, size_t entry, bool beam_enabled,
                                  divergent::Sampler sampler) {
  if (!SupportsSingleExit(scene, entry, beam_enabled, sampler)) {
    return false;
  }
  const auto& crystal = scene.ms_.front().setting_[entry].crystal_;
  if (!IsTurningPrism(crystal, sampler)) {
    return false;
  }
  const auto& tilt = crystal.axis_.latitude_dist;
  const float height = std::abs(std::get<PrismCrystalParam>(crystal.param_).h_.Value());
  return crystal.axis_.azimuth_dist.spread == 360 && crystal.axis_.roll_dist.spread == 360 && tilt.center == 0 &&
         tilt.Std() >= 0.5f && tilt.Std() <= 2.0f && height >= 0.5f && height <= 2.0f;
}

}  // namespace lumice
#endif
