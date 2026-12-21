#ifndef LUMICE_ANALYTIC_PATH_FLUX_HPP_
#define LUMICE_ANALYTIC_PATH_FLUX_HPP_

#include <array>
#include <vector>

#include "analytic/axis_pose_density.hpp"
#include "analytic/discovery.hpp"
#include "analytic/entry_measure.hpp"

namespace lumice::analytic {

struct FluxMember {
  const FaceNormalTable* normals;
  const FacePolygonTable* polygons;
  const std::vector<int>* slots;
  int multiplicity;
};

using FluxDirection = std::array<double, 3>;
struct FluxSample {
  FluxDirection sky;
  double weight;
};
enum class FluxStatus { kResolved, kPinned, kPoint, kNoPower, kUnstable, kCancelled };
struct FluxContour {
  std::vector<std::array<FluxDirection, 2>> segments;
  FluxStatus status = FluxStatus::kUnstable;
  double power[3]{}, effective[3]{};
  double threshold = 0, fitted = 0, checked = 0;
  int draws = 0;
};

// Parameterize SO(3) by a uniform body-frame source and a twist about
// the world source. Proposals only affect variance. Weights include the
// raw entry measure and every Fresnel factor, including partial reflections.
FluxContour EstimateFluxContour(const std::vector<FluxMember>& members, double index, const AxisDistribution& law,
                                const AxisPoseDensity& density, const double sun[3], int draws, unsigned sequence,
                                const DiscoveryStop& stop);

}  // namespace lumice::analytic
#endif  // LUMICE_ANALYTIC_PATH_FLUX_HPP_
