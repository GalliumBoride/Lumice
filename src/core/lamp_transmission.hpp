#ifndef LUMICE_LAMP_TRANSMISSION_HPP_
#define LUMICE_LAMP_TRANSMISSION_HPP_

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "core/random.hpp"

namespace lm_proj {
struct ProjParams;
}
namespace lumice {
class Crystal;
struct SceneConfig;
struct ComplexFilterParam;
struct DeviceFilterDesc;
struct WlEntry;
struct RayAllocationEntryTally;

// Exactly one configured entry, including when counting zero-share entries.
// Its normalized p and q are both one, even on the cold adaptive deal.
bool HasSingleLampEntry(const SceneConfig& scene);

// Select the directed exits that pass `filter` among the eligible LampExitBit
// families. The default tests only the eight straight pairs. Zero for a filter
// that also judges the direction or the crystal. `compound` is the config
// behind a Complex descriptor; without it that filter selects nothing.
uint32_t TransmissionMask(const Crystal& crystal, const DeviceFilterDesc& filter, uint32_t eligible = 255u,
                          const ComplexFilterParam* compound = nullptr);

// One crystal entry of the only layer that a lamp traces: its place in that
// layer, the correction its roots are born with, and the config behind a
// Complex descriptor.
struct LampEntry {
  size_t index = 0;
  double correction = 1;
  const ComplexFilterParam* compound = nullptr;
  // False on Metal, whose trace keeps the PyramidExitBit exits and leaves out
  // the straight ones up to eight hits only.
  bool extended = true;
};

struct ParallelFaces;

struct TransmissionPlan {
  uint32_t mask = 0;  // Of divergent::LampExitBit.
  float height = 0;
  size_t roots = 0;
  size_t attempts = 0;
  size_t equator_attempts = 0;
  size_t entry = 0;
  double correction = 1;
  uint32_t pyramid_mask = 0;  // Of divergent::PyramidExitBit.
  // Null for a regular prism that turns freely, which has its own integral.
  std::shared_ptr<const ParallelFaces> faces;
  explicit operator bool() const { return (mask | pyramid_mask) != 0; }
  size_t TotalAttempts() const { return attempts + equator_attempts; }
};

TransmissionPlan PlanTransmission(const SceneConfig& scene, const Crystal& crystal, const DeviceFilterDesc& filter,
                                  const std::vector<WlEntry>& pool, size_t roots, const LampEntry& entry);
// The same for a scene with one entry and a lamp without a beam, and nothing
// for any other scene, with `extended` false.
TransmissionPlan PlanTransmission(const SceneConfig& scene, const Crystal& crystal, const DeviceFilterDesc& filter,
                                  const std::vector<WlEntry>& pool, size_t roots);

struct TransmissionSample {
  float x, y, z;
  double weight;
  size_t wavelength;
};

// Independent stream per worker Run, advanced even on a fully clipped batch.
std::vector<TransmissionSample> SampleTransmission(const SceneConfig& scene, const TransmissionPlan& plan,
                                                   const std::vector<WlEntry>& pool, uint32_t seed,
                                                   std::optional<RandomNumberGenerator>& stream,
                                                   RayAllocationEntryTally* tally = nullptr);

struct TransmissionStats {
  size_t count = 0;
  double weight = 0;
  double landed = 0;
};

// Shared sparse projection. A CPU worker publishes one immutable batch to
// both consumers. GPU backends publish one per drain window.
struct TransmissionPlanes {
  using Plane = std::unordered_map<int, std::array<double, 3>>;
  Plane image, far_image;
  std::unordered_map<int, double> anchor_y;
  double landed = 0;

  TransmissionStats Project(const std::vector<TransmissionSample>& samples, const std::vector<WlEntry>& pool,
                            const lm_proj::ProjParams& view, bool far_shadow);
  template <typename T>
  static void AddTo(const Plane& plane, T* xyz) {
    for (const auto& [pixel, value] : plane) {
      for (int j = 0; j < 3; ++j)
        xyz[3 * pixel + j] += static_cast<T>(value[j]);
    }
  }
};

class TransmissionWindow {
 public:
  // `tally` belongs to the entry of the plan.
  TransmissionStats Accumulate(const SceneConfig& scene, const TransmissionPlan& plan, const std::vector<WlEntry>& pool,
                               uint32_t seed, const lm_proj::ProjParams& view, bool far_shadow,
                               RayAllocationEntryTally* tally = nullptr);
  void DrainImage(float* xyz, float& landed, std::shared_ptr<const TransmissionPlanes>* transmission = nullptr);
  void DrainFar(float* xyz);
  void DrainAnchor(std::vector<float>& anchor);

 private:
  TransmissionPlanes planes_;
  std::optional<RandomNumberGenerator> stream_;
};
}  // namespace lumice
#endif
