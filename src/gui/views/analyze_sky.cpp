#include "gui/components/picture_input.hpp"
#include "gui/views/inspector_drawing.hpp"
#include "gui/viz_palette.hpp"
#include "include/lumice_render.h"

namespace lumice::gui::views {
namespace {
struct SkyProjection {
  const LUMICE_AnnotationView& view;
  comp::CanvasRect rect;
  float sx, sy;
  ImVec2 operator()(const double* sky) const {
    // Analytic sky positions cross into the renderer's propagation-direction contract.
    const float direction[]{ -static_cast<float>(sky[0]), -static_cast<float>(sky[1]), -static_cast<float>(sky[2]) };
    float x = 0, y = 0;
    int valid = 0;
    if (LUMICE_ProjectDirection(&view, direction, &x, &y, &valid) != LUMICE_OK || !valid) {
      return { NAN, NAN };
    }
    return { rect.min.x + x / sx, rect.min.y + y / sy };
  }
  bool Connected(ImVec2 a, ImVec2 b) const {
    if (!Finite(a) || !Finite(b) || std::abs(a.x - b.x) > Width(rect) / 2 || std::abs(a.y - b.y) > Height(rect) / 2) {
      return false;
    }
    // Dual fisheye charts never join across their hemisphere boundary, even at
    // the touching disc rims where the screen-space jump can be arbitrarily small.
    const bool dual = (view.lens_type >= LUMICE_LENS_TYPE_DUAL_FISHEYE_EQUAL_AREA &&
                       view.lens_type <= LUMICE_LENS_TYPE_DUAL_FISHEYE_STEREOGRAPHIC) ||
                      view.lens_type == LUMICE_LENS_TYPE_DUAL_FISHEYE_ORTHOGRAPHIC;
    const float middle = (rect.min.x + rect.max.x) / 2;
    return !dual || (a.x < middle) == (b.x < middle);
  }
};

std::string MemberWord(const InspectorFrame& frame, int member) {
  std::string word;
  for (int face : frame.model.Curves().members[member].faces) {
    word += (word.empty() ? "" : "-") + std::to_string(face);
  }
  return word;
}

// One line in the sky. `label(i)` names the stretch that ends at node i.
template <class Label>
void DrawSkyLine(const std::vector<std::array<double, 3>>& sky, const SkyProjection& project, comp::PickRequest pick,
                 comp::CanvasTooltip& hover, ImU32 color, const Label& label) {
  auto* ink = ImGui::GetWindowDrawList();
  std::vector<ImVec2> strip;
  const auto flush = [&] {
    if (strip.size() >= 2) {
      ink->AddPolyline(strip.data(), static_cast<int>(strip.size()), color, ImDrawFlags_None, UiPx(1.6));
    }
    strip.clear();
  };
  bool collapsed = sky.size() > 1;
  for (size_t i = 0; i < sky.size(); ++i) {
    const auto b = project(sky[i].data());
    if (!strip.empty() && !project.Connected(strip.back(), b)) {
      collapsed = false;
      flush();
    }
    if (!Finite(b)) {
      collapsed = false;
      continue;
    }
    if (!strip.empty()) {
      const auto a = strip.back();
      const float reach = UiPx(5);
      if (pick.hovered && pick.position.x > std::min(a.x, b.x) - reach &&
          pick.position.x < std::max(a.x, b.x) + reach && pick.position.y > std::min(a.y, b.y) - reach &&
          pick.position.y < std::max(a.y, b.y) + reach) {
        hover.Consider(pick.position, a, b, label(i), 0, reach);
      }
      if (std::hypot(a.x - b.x, a.y - b.y) < UiPx(.1)) {
        continue;
      }
      collapsed = false;
    }
    strip.push_back(b);
  }
  if (collapsed && strip.size() == 1) {
    ink->AddCircle(strip.front(), UiPx(3), color, 0, UiPx(1.5));
  }
  flush();
}

void DrawGrazing(const InspectorFrame& frame, const SkyProjection& project, comp::PickRequest pick,
                 comp::CanvasTooltip& hover) {
  for (const auto& line : frame.data.grazing->lines) {
    const auto style = std::find_if(std::begin(kGrazingStyles), std::end(kGrazingStyles),
                                    [&](const auto& s) { return s.kind == line.kind; });
    if (style == std::end(kGrazingStyles) || !frame.display.grazing[style - kGrazingStyles]) {
      continue;
    }
    DrawSkyLine(line.sky, project, pick, hover, style->ink, [&](size_t) {
      return std::string(style->label) + " / " + MemberWord(frame, line.member) + " / step " +
             std::to_string(line.step + 1) + " (F" +
             std::to_string(frame.model.Curves().members[line.member].faces[line.step]) + ") / infinite faces";
    });
  }
}

const LampStyle& StyleOf(const presenter::LampLine& line) {
  return *std::find_if(std::begin(kLampStyles), std::end(kLampStyles) - 1,
                       [&](const auto& s) { return s.kind == line.kind; });
}

void DrawLampOutline(const InspectorFrame& frame, const SkyProjection& project, comp::PickRequest pick,
                     comp::CanvasTooltip& hover) {
  for (const auto& line : frame.data.lamp->lines) {
    const auto& style = StyleOf(line);
    DrawSkyLine(line.sky, project, pick, hover, style.ink, [&](size_t i) {
      char distance[48];
      std::snprintf(distance, sizeof(distance), " / crystal %.3g m from the eye", line.distance[i]);
      return std::string(style.label) + " / " + MemberWord(frame, line.member) +
             (line.step < 0 ? "" :
                              " / step " + std::to_string(line.step + 1) + " (F" + std::to_string(line.face) + ")") +
             distance;
    });
  }
}

void BoundarySide(const presenter::BoundaryPiece& piece, int node, const SkyProjection& project, comp::PickRequest pick,
                  comp::CanvasTooltip& hover) {
  if (node < 0 || node >= static_cast<int>(piece.nodes.size())) {
    return;
  }
  const auto& value = piece.nodes[node];
  if (!value.regular) {
    return;  // Both scalar probes must be reliable; this alone does not certify sky rank.
  }
  const auto origin = project(value.geometry.sky);
  auto image = [&](const double* derivative) {
    const double magnitude = std::hypot(derivative[0], derivative[1], derivative[2]);
    std::array<double, 3> sky{};
    if (!std::isfinite(magnitude) || magnitude < 1e-10) {
      return ImVec2(NAN, NAN);
    }
    for (int j = 0; j < 3; ++j) {
      sky[j] = value.geometry.sky[j] + 0.01 * derivative[j] / magnitude;
    }
    const double norm = std::hypot(sky[0], sky[1], sky[2]);
    for (auto& v : sky) {
      v /= norm;
    }
    return project(sky.data());
  };
  const auto positive = image(value.positive_sky), tangent = image(value.sky_tangent);
  if (!project.Connected(origin, positive) || !project.Connected(origin, tangent)) {
    return;
  }
  const float dx = positive.x - origin.x, dy = positive.y - origin.y;
  const float tx = tangent.x - origin.x, ty = tangent.y - origin.y;
  const float length = std::hypot(dx, dy), speed = std::hypot(tx, ty);
  // Screen-space visibility test only; no inference about a brighter side or physical rank.
  if (length < UiPx(0.5) || speed < UiPx(0.5) || std::abs(dx * ty - dy * tx) < 0.25f * length * speed) {
    return;
  }
  const ImVec2 tip(origin.x + dx / length * UiPx(15), origin.y + dy / length * UiPx(15));
  auto* ink = ImGui::GetWindowDrawList();
  const auto color = piece.arc.kind == LUMICE_ANALYZE_INTERNAL_TIR ? viz::kTirArc : viz::kCorridorWall;
  ink->AddLine(origin, tip, color, UiPx(1));
  const ImVec2 back(tip.x - dx / length * UiPx(4), tip.y - dy / length * UiPx(4));
  ink->AddTriangleFilled(tip, { back.x - dy / length * UiPx(2), back.y + dx / length * UiPx(2) },
                         { back.x + dy / length * UiPx(2), back.y - dx / length * UiPx(2) }, color);
  if (pick.hovered) {
    hover.Consider(pick.position, origin, tip,
                   piece.arc.kind == LUMICE_ANALYZE_INTERNAL_TIR ?
                       "Positive dq -> total reflection (differential sky image, not a brighter side)" :
                       "Positive dq -> geometric opening (differential sky image, not a brighter side)",
                   1, UiPx(5));
  }
}

void BlurEnvelope(const InspectorFrame& frame, int index, const presenter::Curve& curve, const SkyProjection& project) {
  const auto profile = frame.data.profiles.find(index);
  if (!frame.display.blur || profile == frame.data.profiles.end()) {
    return;
  }
  const auto& nodes = profile->second.nodes;
  auto* ink = ImGui::GetWindowDrawList();
  for (const auto& segment : curve.segments) {
    if (segment.kind == 1) {  // A point image has no curve-normal envelope.
      continue;
    }
    ImVec2 previous_upper{}, previous_lower{};
    int previous_index = -2;
    for (int i = segment.start_idx + 1; i <= segment.end_idx; ++i) {
      if (i <= 0 || i >= static_cast<int>(curve.nodes.size()) || i >= static_cast<int>(nodes.size()) ||
          !nodes[i].raw_blur || !presenter::InspectorBlurEnvelopeValid(*nodes[i].raw_blur)) {
        continue;
      }
      const auto& u = curve.nodes[i - 1].sky;
      const auto& v = curve.nodes[i].sky;
      if (!project.Connected(project(u), project(v))) {
        continue;
      }
      // Unit-sphere great-circle normal; the tolerance is dimensionless.
      const double normal[]{ u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0] };
      const double norm = std::hypot(normal[0], std::hypot(normal[1], normal[2]));
      const double sigma = nodes[i].raw_blur->sigma_perp;
      if (norm < 1e-10) {
        continue;
      }
      double upper[3], lower[3];
      for (int j = 0; j < 3; ++j) {
        upper[j] = v[j] * std::cos(sigma) + normal[j] / norm * std::sin(sigma);
        lower[j] = v[j] * std::cos(sigma) - normal[j] / norm * std::sin(sigma);
      }
      auto up = project(upper), down = project(lower);
      if (!project.Connected(up, down)) {
        continue;
      }
      if (previous_index == i - 1) {
        if ((up.x - down.x) * (previous_upper.x - previous_lower.x) +
                (up.y - down.y) * (previous_upper.y - previous_lower.y) <
            0) {
          std::swap(up, down);
        }
        if (project.Connected(up, previous_upper) && project.Connected(down, previous_lower)) {
          ink->AddQuadFilled(previous_upper, up, down, previous_lower, viz::kBlurFill);
          ink->AddLine(previous_upper, up, viz::kBlurBoundary, UiPx(1));
          ink->AddLine(previous_lower, down, viz::kBlurBoundary, UiPx(1));
        }
      }
      previous_upper = up;
      previous_lower = down;
      previous_index = i;
    }
  }
}

std::string SkyLocation(const double* sky) {
  return "altitude " + Number(std::atan2(sky[2], std::hypot(sky[0], sky[1])) * 180 / kInspectorPi) + " deg / azimuth " +
         Number(std::atan2(sky[1], sky[0]) * 180 / kInspectorPi) + " deg";
}

void Chromatic(const InspectorFrame& frame, const SkyProjection& project, comp::PickRequest pick,
               comp::CanvasTooltip& hover) {
  if (!frame.display.chromatic || !CurrentDetails(frame)) {
    return;
  }
  auto* ink = ImGui::GetWindowDrawList();
  for (const auto& shift : frame.data.selected.chromatic) {
    if (!shift.raw || !shift.raw->available) {
      continue;
    }
    const auto red = project(shift.raw->red.node.sky), blue = project(shift.raw->blue.node.sky);
    if (!project.Connected(red, blue)) {
      continue;
    }
    ink->AddLine(red, blue, viz::kDispersionLink, UiPx(1));
    ink->AddCircle(red, UiPx(4), viz::kDispersionRed, 0, UiPx(2));
    ink->AddRect(Plus(blue, ImVec2(-UiPx(4), -UiPx(4))), Plus(blue, ImVec2(UiPx(4), UiPx(4))), viz::kDispersionBlue, 0,
                 0, UiPx(2));
    const std::string label =
        shift.internal_index < 0 ? "Position dispersion" : "TIR turn " + std::to_string(shift.internal_index);
    if (pick.hovered) {
      hover.Consider(pick.position, red, red, label + " / Red endpoint", 2, UiPx(8));
      hover.Consider(pick.position, blue, blue, label + " / Blue endpoint", 2, UiPx(8));
    }
  }
}

std::optional<InspectorEdit> RadialSky(const InspectorFrame& frame, const SkyProjection& project,
                                       comp::PickRequest pick, comp::CanvasTooltip& hover) {
  if (!frame.data.radial || frame.model.EffectiveSkeleton().family != presenter::Skeleton::kRandom) {
    return {};
  }
  const auto& data = *frame.data.radial;
  const auto& s = frame.input.sun;
  std::array<double, 3> up{ -s[2] * s[0], -s[2] * s[1], 1 - s[2] * s[2] };
  double norm = std::hypot(up[0], up[1], up[2]);
  if (norm < 1e-12) {
    up = { 1, 0, 0 };
    norm = 1;
  }
  for (double& v : up) {
    v /= norm;
  }
  const double side[]{ s[1] * up[2] - s[2] * up[1], s[2] * up[0] - s[0] * up[2], s[0] * up[1] - s[1] * up[0] };
  auto sky = [&](double delta, double az) {
    std::array<double, 3> p{};
    for (int j = 0; j < 3; ++j) {
      p[j] = std::cos(delta) * s[j] + std::sin(delta) * (std::cos(az) * up[j] + std::sin(az) * side[j]);
    }
    return p;
  };
  auto* ink = ImGui::GetWindowDrawList();
  double nearest = UiPx(8);
  std::optional<InspectorEdit> hit;
  auto ring = [&](double delta, int feature, ImU32 color, bool dashed, bool star, const std::string& label) {
    if (!std::isfinite(delta)) {
      return;
    }
    auto candidate = ModeEdit(InspectorEdit::Kind::kRadialCursor, feature);
    candidate.vector[0] = delta;
    if (star) {
      const auto p = project(sky(delta, 0).data());
      if (!Finite(p)) {
        return;
      }
      for (int axis = 0; axis < 4; ++axis) {
        const double a = axis * kInspectorPi / 4;
        const ImVec2 offset(UiPx(6) * std::cos(a), UiPx(6) * std::sin(a));
        ink->AddLine(Plus(p, offset), Plus(p, ImVec2(-offset.x, -offset.y)), color, UiPx(1.5));
      }
      if (pick.hovered) {
        hover.Consider(pick.position, p, p, label, 3, UiPx(10));
        const double distance = std::hypot(p.x - pick.position.x, p.y - pick.position.y);
        if (distance <= nearest) {
          nearest = distance;
          hit = candidate;
        }
      }
      return;
    }
    ImVec2 previous{ NAN, NAN };
    for (int i = 0; i <= 360; ++i) {
      const auto p = project(sky(delta, i * 2 * kInspectorPi / 360).data());
      if (project.Connected(previous, p) && (!dashed || (i / 3) % 2 == 0)) {
        ink->AddLine(previous, p, color, UiPx(1.5));
        if (pick.hovered) {
          hover.Consider(pick.position, previous, p, label, 2, UiPx(8));
          const double dx = p.x - previous.x, dy = p.y - previous.y;
          const double length2 = dx * dx + dy * dy;
          const double t =
              length2 > 0 ?
                  std::clamp(((pick.position.x - previous.x) * dx + (pick.position.y - previous.y) * dy) / length2, 0.0,
                             1.0) :
                  0;
          const double distance =
              std::hypot(pick.position.x - previous.x - t * dx, pick.position.y - previous.y - t * dy);
          if (distance < nearest && (feature >= 0 || !hit)) {
            nearest = distance;
            hit = candidate;
          }
        }
      }
      previous = p;
    }
  };
  const auto gaps = presenter::RadialGaps(data);
  for (int i = 0; i < static_cast<int>(data.features.size()); ++i) {
    const auto& f = data.features[i].value;
    if (!presenter::RadialFeatureVisible(f, frame.display.optical_bounds)) {
      continue;
    }
    std::string label =
        presenter::RadialFeatureLabel(data, i) + " / delta=" + Number(f.delta_rad * 180 / kInspectorPi, " deg");
    if (f.has_chromatic_match) {
      label += " / Red=" + Number(f.delta_red_rad * 180 / kInspectorPi) +
               " / Blue=" + Number(f.delta_blue_rad * 180 / kInspectorPi);
    }
    const auto& summary = data.summary;
    const double gap =
        summary.has_corridor_open ?
            std::max({ summary.corridor_min_rad - f.delta_rad, f.delta_rad - summary.corridor_max_rad, 0.0 }) :
            NAN;
    const bool closed = f.kind == 2 && !f.corridor_open;
    if (closed) {
      label += std::string(gap < kInspectorPi / 180 ? " / near grazing" : "") +
               " / gap Delta=" + Number(gap * 180 / kInspectorPi, " deg");
    }
    const auto closed_color = gap < kInspectorPi / 180 ? viz::kArcActive : ImGui::GetColorU32(ImGuiCol_TextDisabled);
    ring(f.delta_rad, i,
         f.kind == 3 ? (f.color == 0 ? viz::kDispersionBlue : viz::kDispersionRed) :
         RadialMode(frame) && i == frame.data.radial_feature ? viz::kArcActive :
         closed                                              ? closed_color :
                                                               viz::kArc,
         closed, f.kind == 0 || f.kind == 1, label);
  }
  const auto& r = data.summary;
  for (int end = 0; end < 2; ++end) {
    const double corridor = end == 0 ? r.corridor_min_rad : r.corridor_max_rad;
    if (r.has_corridor_open && presenter::RadialCoincidentRing(data, corridor) < 0) {
      ring(corridor, -1, viz::kArc, true, false,
           end == 0 ? "Corridor min (finite lattice)" : "Corridor max (finite lattice)");
    }
    if (frame.display.optical_bounds && r.has_optical_domain) {
      const bool grazing = gaps[end] < kInspectorPi / 180;
      ring(end == 0 ? r.optical_min_rad : r.optical_max_rad, -1,
           grazing ? viz::kArcActive : ImGui::GetColorU32(ImGuiCol_TextDisabled), true, false,
           std::string(end == 0 ? "Optical min" : "Optical max") + (grazing ? " / near grazing" : "") +
               " / gap Delta=" + Number(gaps[end] * 180 / kInspectorPi, " deg"));
    }
  }
  if (RadialMode(frame) && frame.data.radial_initialized) {
    // Cursor ink is not another feature hit target; it does not mask catalog selection.
    const auto saved = hit;
    ring(frame.data.radial_delta_rad, -1, viz::kArcActive, false, false, "Live delta ring");
    hit = saved;
    if (frame.data.radial_sky) {
      const auto point = project(frame.data.radial_sky->data());
      if (Finite(point)) {
        ink->AddCircleFilled(point, UiPx(4), viz::kArcActive);
        ink->AddCircle(point, UiPx(6), ImGui::GetColorU32(ImGuiCol_FrameBg), 0, UiPx(2));
      }
    }
  }
  return hit;
}
}  // namespace

void DrawAnalyzeSky(const InspectorFrame& frame, const LUMICE_AnnotationView& view, comp::CanvasRect rect, float sx,
                    float sy, comp::PickRequest pick, InspectorEdits& edits, bool show_arc_curves) {
  const SkyProjection project{ view, rect, sx, sy };
  auto* ink = ImGui::GetWindowDrawList();
  ink->PushClipRect(rect.min, rect.max, true);
  const auto selection = frame.model.Selection().arc;
  comp::CurveCursor cursor;
  if (selection) {
    cursor.selected = comp::NodeHit{ static_cast<uint64_t>(selection->curve), static_cast<size_t>(selection->node) };
  }
  std::optional<comp::NodeHit> hit;
  comp::CanvasTooltip hover;
  comp::CurvePickState candidates;
  const bool grazing = show_arc_curves && frame.display.ShowGrazing() && frame.model.Curves().dimension == 2 &&
                       frame.input.faces.size() >= 2;
  if (grazing && frame.data.grazing) {
    DrawGrazing(frame, project, pick, hover);
  }
  const bool lamp = frame.display.lamp_outline && frame.input.lamp && frame.model.Curves().dimension <= 2 &&
                    frame.input.faces.size() >= 2;
  if (lamp && frame.data.lamp) {
    DrawLampOutline(frame, project, pick, hover);
  }
  if (lamp || (show_arc_curves && (!frame.model.Curves().boundaries.empty() || grazing || frame.input.lamp))) {
    ImVec2 position(rect.min.x + UiPx(8), rect.min.y + UiPx(8));
    const auto text_color = ImGui::GetColorU32(ImGuiCol_Text);
    const auto legend = [&](const char* label, ImU32 color, int pattern) {
      const float y = position.y + ImGui::GetTextLineHeight() / 2;
      if (pattern == 3) {
        ink->AddLine({ position.x, y }, { position.x + UiPx(16), y }, color, UiPx(1.6));
      } else if (pattern == 2) {
        ink->AddQuad({ position.x + UiPx(8), y - UiPx(3) }, { position.x + UiPx(11), y },
                     { position.x + UiPx(8), y + UiPx(3) }, { position.x + UiPx(5), y }, color);
      } else {
        for (int i = 0; i < 3; ++i) {
          const float x = position.x + UiPx(i * 6);
          if (pattern == 1) {
            ink->AddCircleFilled({ x, y }, UiPx(.8), color);
          } else {
            ink->AddLine({ x, y }, { x + UiPx(4), y }, color, UiPx(1.5));
          }
        }
      }
      ink->AddText({ position.x + UiPx(24), position.y }, text_color, label);
      position.y += ImGui::GetTextLineHeight() + ImGui::GetStyle().ItemSpacing.y;
    };
    if (lamp && (!frame.data.lamp || frame.data.lamp->incomplete || frame.data.lamp->lines.empty())) {
      legend(!frame.data.lamp            ? (frame.busy ? "Lamp Outline (pending)" : "Lamp Outline (unavailable)") :
             frame.data.lamp->incomplete ? "Lamp Outline (incomplete)" :
                                           "Lamp Outline (none in this layer and range)",
             viz::kLampFold, 3);
    }
    if (lamp && frame.data.lamp) {
      for (const auto& style : kLampStyles) {
        if (std::any_of(frame.data.lamp->lines.begin(), frame.data.lamp->lines.end(),
                        [&](const auto& line) { return line.kind == style.kind; })) {
          legend(style.label, style.ink, 3);
        }
      }
    }
    if (show_arc_curves && frame.input.lamp) {
      legend("Arc Curves (crystals at the eye)", viz::kArc, 3);
    }
    if (show_arc_curves && frame.model.LayerVisible(presenter::CurveLayer::kTir)) {
      legend("TIR Arcs", viz::kTirArc, 0);
    }
    if (show_arc_curves && frame.display.corridor_walls) {
      legend("Corridor Walls (geometry)", viz::kCorridorWall, 1);
    }
    if (show_arc_curves && frame.display.tir_markers) {
      legend("TIR Markers (onsets)", viz::kArc, 2);
    }
    if (grazing) {
      for (size_t i = 0; i < frame.display.grazing.size(); ++i) {
        if (!frame.display.grazing[i]) {
          continue;
        }
        const auto& style = kGrazingStyles[i];
        std::string label = style.label;
        if (!frame.data.grazing) {
          label += frame.busy ? " (pending)" : " (unavailable)";
        } else if (frame.data.grazing->incomplete) {
          label += " (incomplete)";
        } else if (std::none_of(frame.data.grazing->lines.begin(), frame.data.grazing->lines.end(),
                                [&](const auto& line) { return line.kind == style.kind; })) {
          label += " (none sampled)";
        }
        legend(label.c_str(), style.ink, 3);
      }
    }
  }
  // Walls have no source hits, list entries, step/face labels or independent cursor.
  if (show_arc_curves && frame.display.corridor_walls) {
    for (const auto& trace : frame.model.Curves().boundaries) {
      for (const auto& piece : trace.pieces) {
        if (piece->arc.kind != LUMICE_ANALYZE_CORRIDOR_WALL) {
          continue;
        }
        BoundarySide(*piece, static_cast<int>(piece->nodes.size()) / 2, project, pick, hover);
        for (size_t i = 1; i < piece->nodes.size(); ++i) {
          const auto a = project(piece->nodes[i - 1].geometry.sky), b = project(piece->nodes[i].geometry.sky);
          if (!project.Connected(a, b)) {
            continue;
          }
          const float length = std::hypot(b.x - a.x, b.y - a.y);
          for (float s = 0; s < length; s += UiPx(6)) {
            const float t = s / length;
            ink->AddCircleFilled({ a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t }, UiPx(0.8), viz::kCorridorWall);
          }
          if (pick.hovered) {
            hover.Consider(pick.position, a, b, "Corridor Wall / geometry only; no picking or profile", 0, UiPx(5));
          }
        }
      }
    }
  }
  const auto& curves = frame.model.Curves().curves;
  for (int c = 0; c < static_cast<int>(curves.size()); ++c) {
    const auto& curve = curves[c];
    if (!frame.model.LayerVisible(curve.layer) || !presenter::InspectorCurveSelectable(curve)) {
      continue;
    }
    BlurEnvelope(frame, c, curve, project);
    if (!show_arc_curves) {
      continue;
    }
    std::vector<std::vector<comp::ScreenNode>> storage;
    std::vector<bool> point_images;
    for (const auto& segment : curve.segments) {
      const bool point_image = segment.kind == 1 || curve.layer == presenter::CurveLayer::kFiber;
      storage.emplace_back();
      point_images.push_back(point_image);
      for (int n = std::max(0, segment.start_idx); n <= segment.end_idx && n < static_cast<int>(curve.nodes.size());
           ++n) {
        if (curve.layer == presenter::CurveLayer::kFiber &&
            n != (selection && selection->curve == c ? selection->node : segment.start_idx)) {
          continue;
        }
        const auto point = project(curve.nodes[n].sky);
        if (!Finite(point) || (!storage.back().empty() && !project.Connected(storage.back().back().position, point))) {
          storage.emplace_back();
          point_images.push_back(point_image);
        }
        if (Finite(point)) {
          storage.back().push_back({ point, comp::NodeHit{ static_cast<uint64_t>(c), static_cast<size_t>(n) } });
        }
      }
    }
    std::string label;
    for (int face : frame.model.Curves().members[curve.member_index].faces) {
      label += (label.empty() ? "" : "-") + std::to_string(face);
    }
    label += " / ";
    label += curve.tir ? presenter::InspectorCurveLabel(curve, 0) : presenter::CurveName(curve.kind);
    // Describe the hovered native locus; other loci/members may contain genuine arcs.
    const bool point_only = frame.model.Curves().dimension == 2 && !curve.segments.empty() &&
                            std::all_of(curve.segments.begin(), curve.segments.end(),
                                        [](const auto& segment) { return segment.kind == 1; });
    if (point_only) {
      label += " / This locus: 2D image (point-image singularity only; no 1D fold caustic)";
    }
    std::vector<comp::ScreenRun> runs;
    for (size_t i = 0; i < storage.size(); ++i) {
      runs.push_back({ { storage[i].data(), storage[i].size() }, point_images[i], label });
    }
    std::vector<comp::EventMark> marks;
    for (const auto& mark : curve.events) {
      if (mark.value.kind == LUMICE_ANALYZE_TIR_ONSET && !frame.display.tir_markers) {
        continue;
      }
      marks.push_back({ project(mark.value.sky), 0, comp::EventKind::kDiamond, false,
                        label + " / " + mark.label + " / s=" + Number(mark.value.arclength) + " / " +
                            SkyLocation(mark.value.sky) });
    }
    if (selection && selection->curve == c && frame.display.tir_markers) {
      const auto profile = frame.data.profiles.find(c);
      if (profile != frame.data.profiles.end()) {
        for (const auto& e : profile->second.spectral_events) {
          const auto point = project(e.node.sky);
          const bool active = HighlightedEvent(frame) == &e;
          marks.push_back({ point, SpectralColor(e.wavelength_index, frame.input.wavelength_indices.size()),
                            SpectralGlyph(e.wavelength_index, frame.input.wavelength_indices.size()), active,
                            "TIR onset / " + SpectralLabel(e, frame.input.wavelength_indices.size()), 4 });
          if (active && Finite(point)) {
            ink->AddText(Plus(point, ImVec2(UiPx(14), UiPx(4))), ImGui::GetColorU32(ImGuiCol_Text),
                         SpectralLabel(e, frame.input.wavelength_indices.size()).c_str());
          }
        }
      }
    }
    if (curve.tir && selection && selection->curve == c) {
      BoundarySide(*curve.tir, selection->node, project, pick, hover);
    }
    const comp::CurveInkStyle style{ selection && selection->curve == c ? viz::kArcActive :
                                     curve.tir                          ? viz::kTirArc :
                                                                          viz::kArc,
                                     viz::kArcSelected, curve.tir != nullptr };
    if (auto result = comp::DrawCurveInk(rect, { runs.data(), runs.size() }, { marks.data(), marks.size() }, cursor,
                                         pick, style, &hover, &candidates)) {
      hit = result;
    }
  }
  const auto radial_hit = show_arc_curves ? RadialSky(frame, project, pick, hover) : std::nullopt;
  Chromatic(frame, project, pick, hover);
  // Independent Fiber sky cursor is a diamond + crosshair, never the cone's ring/dot.
  const bool fiber_cursor =
      !selection || (show_arc_curves && curves[selection->curve].layer == presenter::CurveLayer::kFiber);
  if (!RadialMode(frame) && fiber_cursor && frame.model.Selection().sky) {
    const auto point = project(frame.model.Selection().sky->data());
    if (Finite(point)) {
      if (pick.hovered) {
        hover.Consider(pick.position, point, point,
                       "Fiber sky cursor / " + SkyLocation(frame.model.Selection().sky->data()), 2, UiPx(10));
      }
      const float r = UiPx(7);
      const auto color = viz::kArcSelected;
      ink->AddQuad({ point.x, point.y - r }, { point.x + r, point.y }, { point.x, point.y + r },
                   { point.x - r, point.y }, color, UiPx(1.5f));
      ink->AddLine({ point.x - r * 1.5f, point.y }, { point.x + r * 1.5f, point.y }, color);
      ink->AddLine({ point.x, point.y - r * 1.5f }, { point.x, point.y + r * 1.5f }, color);
    }
  }
  ink->PopClipRect();
  if (frame.busy) {
    comp::DrawPictureBusy(rect, pick.hovered, pick.position);
  }
  if (!hover.text.empty()) {
    comp::DrawValueTooltip(hover.text);
  }
  if (pick.admitted) {
    if (radial_hit) {
      edits.push_back(*radial_hit);
    } else if (hit) {
      auto edit = ModeEdit(InspectorEdit::Kind::kArcNode, static_cast<int>(hit->curve));
      edit.node = static_cast<int>(hit->node);
      edits.push_back(edit);
    } else {
      const int x = static_cast<int>((pick.position.x - rect.min.x) * sx);
      const int y = static_cast<int>((pick.position.y - rect.min.y) * sy);
      float direction[3];
      int valid = 0;
      if (LUMICE_UnprojectPixel(&view, x, y, direction, &valid) == LUMICE_OK && valid) {
        auto edit = ModeEdit(InspectorEdit::Kind::kSkyPoint, 0);
        std::transform(direction, direction + 3, edit.vector.begin(), [](float value) { return -value; });
        // Unprojection is float; the analytic sky-point contract requires a unit
        // direction in double precision, not a float-rounded vector cast to double.
        const double norm = std::hypot(edit.vector[0], edit.vector[1], edit.vector[2]);
        if (std::isfinite(norm) && norm > std::numeric_limits<double>::min()) {
          for (auto& value : edit.vector) {
            value /= norm;
          }
          edits.push_back(edit);
        }
      }
    }
  }
}
}  // namespace lumice::gui::views
