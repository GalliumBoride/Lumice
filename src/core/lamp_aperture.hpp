#ifndef LUMICE_LAMP_APERTURE_HPP_
#define LUMICE_LAMP_APERTURE_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/def.hpp"
#include "core/scene_values.hpp"
#include "core/shared/lamp_aperture_shared.h"

namespace lumice {
class Crystal;
struct DeviceFilterDesc;
struct FilterConfig;
struct TransmissionPlan;

// The polygons of `crystal`, numbered as the trace numbers them, and half of
// its surface. False for a geometry that the entry-area math cannot describe,
// such as faces that do not close.
bool FillLampFaces(const Crystal& crystal, aperture::Face (&faces)[aperture::kMaxFaces], float& half_surface);

// Every face sequence the filter can pass, sorted and without duplicates.
// `filter` is the descriptor built from `config`. Each OR clause of a compound
// filter needs a complete raypath, which bounds what the clause can match. The
// final gate still evaluates the whole filter, so further AND terms only cost
// misses. Empty when some clause is not bounded this way, or the set is too
// large.
std::vector<std::vector<IdType>> LampFaceSequences(const Crystal& crystal, const FilterConfig& config,
                                                   const DeviceFilterDesc& filter);

// First-layer lamp dispatch only: build the entry-area plan of one crystal
// population. The paths that `integrated` owns are left out unless nothing else
// remains. Success returns nullptr; otherwise returns a static diagnostic and
// sets the count to zero (ordinary tracing).
const char* MakeLampAperture(const CrystalParam& param, const Crystal& crystal, const FilterConfig& config,
                             const DeviceFilterDesc& filter, const TransmissionPlan& integrated, aperture::Plan& plan);

// Bytes of `plan` that hold its `count` sequences.
size_t LampApertureBytes(const aperture::Plan& plan);

}  // namespace lumice
#endif  // LUMICE_LAMP_APERTURE_HPP_
