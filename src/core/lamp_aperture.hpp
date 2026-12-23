#ifndef LUMICE_CORE_LAMP_APERTURE_HPP_
#define LUMICE_CORE_LAMP_APERTURE_HPP_

#include <memory>

#include "core/lamp_path_plan.hpp"

namespace lumice {

// Immutable for a deterministic shape and filter. The guide may be reused
// across wavelengths: its distribution never substitutes for actual optics.
struct LampAperture;
// A regular symmetry orbit shares one table. A union uses one per literal
// and a separate marginal for choosing the literal before the direction.
struct LampGuideSet {
  uint32_t member_cdf[divergent::kLampMaxPaths + 1];
  divergent::LampGuide tables[divergent::kLampMaxPaths];
};
void BuildLampGuides(const Crystal& crystal, const divergent::LampPlan& plan, float index, const LampSeeds& seeds,
                     bool guided, bool compound, LampGuideSet& out);

struct ApertureSample {
  uint64_t literal;  // One byte per one-based compact polygon, first hit in low byte.
  double area;
  double transmission;  // Used for proposal construction and diagnostics only.
  float direction[3];
  float position[3];
};

divergent::LampGuide MakeLampGuide(const Crystal& crystal, const divergent::LampPlan& plan, float index,
                                   const LampSeeds& seeds = {});
std::shared_ptr<const LampAperture> MakeLampAperture(const Crystal& crystal, const DeviceFilterDesc& filter,
                                                     float index, bool guide, const LampSeeds& seeds = {},
                                                     const ComplexFilterParam* compound = nullptr);
uint32_t LampMemberCount(const LampAperture& plan);
ApertureSample EvaluateAperture(const LampAperture& plan, uint32_t member, double n, double z, double t);
float SampleAperture(const LampAperture& plan, float index, lm_pcg::PcgStream& stream, float* dir, float* point,
                     uint64_t& literal);

}  // namespace lumice
#endif  // LUMICE_CORE_LAMP_APERTURE_HPP_
