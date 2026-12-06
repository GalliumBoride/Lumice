#include "config/light_config.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "util/logger.hpp"

namespace lumice {

static void LightParamToJson(nlohmann::json& j, const SunParam& p) {
  j["type"] = "sun";
  j["altitude"] = p.altitude_;
  j["azimuth"] = p.azimuth_;
  j["diameter"] = p.diameter_;
  if (p.lamp_.on_) {  // divergent light: the key's presence is the switch
    nlohmann::json jl;
    jl["distance"] = p.lamp_.distance_;
    jl["radius"] = p.lamp_.radius_;
    jl["range"] = p.lamp_.range_;
    if (p.lamp_.has_z_min_) {
      jl["z_min"] = p.lamp_.z_min_;
    }
    if (p.lamp_.has_z_max_) {
      jl["z_max"] = p.lamp_.z_max_;
    }
    jl["extinction"] = p.lamp_.extinction_;
    jl["points"] = p.lamp_.points_;
    if (p.lamp_.beam_half_angle_ < 180.0f) {
      jl["beam"] = { { "half_angle", p.lamp_.beam_half_angle_ },
                     { "tilt", p.lamp_.beam_tilt_ },
                     { "azimuth", p.lamp_.beam_azimuth_ } };
    }
    j["lamp"] = std::move(jl);
  }
}

struct SpectrumToJson {
  nlohmann::json& j_;

  void operator()(const std::vector<WlParam>& wl_params) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& w : wl_params) {
      arr.push_back({ { "wavelength", w.wl_ }, { "weight", w.weight_ } });
    }
    j_["spectrum"] = std::move(arr);
  }

  void operator()(IlluminantType type) {
    nlohmann::json type_json = type;  // uses NLOHMANN_JSON_SERIALIZE_ENUM
    j_["spectrum"] = type_json;
  }
};

void to_json(nlohmann::json& j, const LightSourceConfig& l) {
  std::visit(SpectrumToJson{ j }, l.spectrum_);
  LightParamToJson(j, l.param_);
}

void from_json(const nlohmann::json& j, LightSourceConfig& l) {
  const auto& j_spectrum = j.at("spectrum");
  if (j_spectrum.is_string()) {
    l.spectrum_ = j_spectrum.get<IlluminantType>();
  } else if (j_spectrum.is_array()) {
    std::vector<WlParam> wl_params;
    for (const auto& item : j_spectrum) {
      WlParam w{};
      item.at("wavelength").get_to(w.wl_);
      item.at("weight").get_to(w.weight_);
      wl_params.emplace_back(w);
    }
    l.spectrum_ = std::move(wl_params);
  } else {
    // Rejecting rather than logging: neither branch runs, so `spectrum_` keeps its
    // default-constructed alternative — an EMPTY wavelength table, i.e. a light source that emits
    // nothing. There is no neutral value to fall back on here, so there is nothing to degrade to.
    // Unlike a crystal, a scene has exactly one light source, so no caller adds an id prefix and
    // the field has to name itself.
    throw std::invalid_argument("light_source.spectrum is neither a string nor an array: " + j_spectrum.dump() +
                                ". Write either an illuminant name (e.g. \"D65\") or an array of "
                                "{\"wavelength\": ..., \"weight\": ...} objects.");
  }

  const auto& j_type = j.at("type");
  if (j_type == "sun") {
    SunParam p{};
    j.at("altitude").get_to(p.altitude_);
    if (j.contains("azimuth")) {
      j.at("azimuth").get_to(p.azimuth_);
    }
    if (j.contains("diameter")) {
      j.at("diameter").get_to(p.diameter_);
    }
    if (j.contains("lamp") && j.at("lamp").is_object()) {
      const auto& jl = j.at("lamp");
      p.lamp_.distance_ = jl.value("distance", 0.0f);
      if (!(p.lamp_.distance_ > 0.0f)) {
        throw std::invalid_argument("light_source.lamp.distance must be a positive number (eye to lamp)");
      }
      p.lamp_.on_ = true;
      p.lamp_.radius_ = std::max(0.0f, jl.value("radius", 0.0f));
      p.lamp_.range_ = std::max(0.0f, jl.value("range", 0.0f));
      if (jl.contains("z_min") && jl.at("z_min").is_number()) {
        p.lamp_.has_z_min_ = true;
        jl.at("z_min").get_to(p.lamp_.z_min_);
      }
      if (jl.contains("z_max") && jl.at("z_max").is_number()) {
        p.lamp_.has_z_max_ = true;
        jl.at("z_max").get_to(p.lamp_.z_max_);
      }
      p.lamp_.extinction_ = std::max(0.0f, jl.value("extinction", 0.0f));
      p.lamp_.points_ = jl.value("points", 4);
      if (jl.contains("beam") && jl.at("beam").is_object()) {
        const auto& jb = jl.at("beam");
        p.lamp_.beam_half_angle_ = jb.value("half_angle", 180.0f);
        if (!(p.lamp_.beam_half_angle_ > 0.0f)) {
          throw std::invalid_argument("light_source.lamp.beam.half_angle must be positive (degrees; 180 = all directions)");
        }
        p.lamp_.beam_tilt_ = jb.value("tilt", 0.0f);
        p.lamp_.beam_azimuth_ = jb.value("azimuth", 0.0f);
      }
    }
    l.param_ = p;
  } else {
    LOG_ERROR("Unknown light source type: {}", j_type.get<std::string>());
  }
}

}  // namespace lumice
