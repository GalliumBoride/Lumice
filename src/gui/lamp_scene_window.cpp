#include "gui/lamp_scene_window.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#include "gui/components/picture_input.hpp"
#include "gui/gui_state.hpp"
#include "gui/panels.hpp"
#include "gui/theme.hpp"
#include "gui/tooltip.hpp"
#include "imgui.h"

namespace lumice::gui {

namespace {

constexpr float kPi = 3.14159265358979f;
constexpr float kDeg = kPi / 180.0f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};
V3 operator+(V3 a, V3 b) {
  return { a.x + b.x, a.y + b.y, a.z + b.z };
}
V3 operator-(V3 a, V3 b) {
  return { a.x - b.x, a.y - b.y, a.z - b.z };
}
V3 operator*(V3 a, float s) {
  return { a.x * s, a.y * s, a.z * s };
}
float Dot(V3 a, V3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
V3 Cross(V3 a, V3 b) {
  return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
float Len(V3 a) {
  return std::sqrt(Dot(a, a));
}
V3 Unit(V3 a) {
  const float l = Len(a);
  return l > 0.0f ? a * (1.0f / l) : V3{ 0.0f, 0.0f, 1.0f };
}

// Orbit camera around `target`.  World frame = the solver's: eye at the origin, x towards the lamp
// (horizontally), z up, y to the observer's left.
struct Camera {
  float yaw = -62.0f;    // degrees, where the camera stands (0 = on the lamp's side, looking back)
  float pitch = 18.0f;   // degrees above the horizontal
  float dist = 60.0f;    // metres from the target
  V3 target;
  // derived per frame
  V3 pos;
  V3 fwd;
  V3 right;
  V3 up;
  ImVec2 centre;
  float focal = 1.0f;
  float near_z = 0.1f;

  void Update(ImVec2 canvas_min, ImVec2 canvas_size) {
    const float cy = std::cos(yaw * kDeg);
    const float sy = std::sin(yaw * kDeg);
    const float cp = std::cos(pitch * kDeg);
    const float sp = std::sin(pitch * kDeg);
    const V3 out{ cp * cy, cp * sy, sp };
    pos = target + out * dist;
    fwd = out * -1.0f;
    right = Unit(Cross(fwd, V3{ 0.0f, 0.0f, 1.0f }));
    up = Cross(right, fwd);
    centre = ImVec2(canvas_min.x + canvas_size.x * 0.5f, canvas_min.y + canvas_size.y * 0.5f);
    focal = canvas_size.y * 0.5f / std::tan(17.0f * kDeg);  // 34 degrees of vertical field
    near_z = dist * 0.02f;
  }
  // Camera-space coordinates (x right, y up, z depth).
  V3 ToCam(V3 p) const {
    const V3 v = p - pos;
    return { Dot(v, right), Dot(v, up), Dot(v, fwd) };
  }
  ImVec2 CamToScreen(V3 c) const { return ImVec2(centre.x + c.x / c.z * focal, centre.y - c.y / c.z * focal); }
  bool Project(V3 p, ImVec2* out) const {
    const V3 c = ToCam(p);
    if (c.z < near_z) {
      return false;
    }
    *out = CamToScreen(c);
    return true;
  }
  // Direction of the ray through a screen point.
  V3 Ray(ImVec2 s) const {
    return Unit(fwd + right * ((s.x - centre.x) / focal) + up * ((centre.y - s.y) / focal));
  }
};

struct Painter {
  ImDrawList* dl = nullptr;
  const Camera* cam = nullptr;
  ImVec2 cmin;  // canvas rectangle (labels are kept inside it)
  ImVec2 cmax;

  void Line(V3 a, V3 b, ImU32 col, float thick = 1.0f) const {
    V3 ca = cam->ToCam(a);
    V3 cb = cam->ToCam(b);
    if (ca.z < cam->near_z && cb.z < cam->near_z) {
      return;
    }
    if (ca.z < cam->near_z || cb.z < cam->near_z) {  // clip at the near plane
      const float t = (cam->near_z - ca.z) / (cb.z - ca.z);
      const V3 m{ ca.x + (cb.x - ca.x) * t, ca.y + (cb.y - ca.y) * t, cam->near_z };
      (ca.z < cam->near_z ? ca : cb) = m;
    }
    dl->AddLine(cam->CamToScreen(ca), cam->CamToScreen(cb), col, thick);
  }
  // Horizontal circle of radius r at height z around the vertical through (cx, cy).
  void Circle(float cx, float cy, float z, float r, ImU32 col, float thick = 1.0f, int seg = 72) const {
    for (int i = 0; i < seg; i++) {
      const float a0 = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(seg);
      const float a1 = 2.0f * kPi * static_cast<float>(i + 1) / static_cast<float>(seg);
      Line({ cx + r * std::cos(a0), cy + r * std::sin(a0), z }, { cx + r * std::cos(a1), cy + r * std::sin(a1), z }, col,
           thick);
    }
  }
  void Disc(float z, float r, ImU32 fill, int seg = 48) const {
    std::array<ImVec2, 64> pts{};
    int n = 0;
    for (int i = 0; i < seg && n < 64; i++) {
      const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(seg);
      ImVec2 s;
      if (!cam->Project({ r * std::cos(a), r * std::sin(a), z }, &s)) {
        return;  // partly behind the camera: skip the fill, the outline still shows
      }
      pts[static_cast<size_t>(n++)] = s;
    }
    dl->AddConvexPolyFilled(pts.data(), n, fill);
  }
  void Label(V3 p, const char* text, ImU32 col, ImVec2 offset = ImVec2(8.0f, -8.0f)) const {
    ImVec2 s;
    if (!cam->Project(p, &s)) {
      return;
    }
    const ImVec2 size = ImGui::CalcTextSize(text);
    float x = s.x + offset.x;
    float y = s.y + offset.y;
    if (x + size.x > cmax.x - 4.0f) {
      x = s.x - offset.x - size.x;  // no room on the right: put it on the other side of the point
    }
    x = std::max(cmin.x + 4.0f, std::min(cmax.x - size.x - 4.0f, x));
    y = std::max(cmin.y + 4.0f, std::min(cmax.y - size.y - 4.0f, y));
    dl->AddRectFilled(ImVec2(x - 2.0f, y - 1.0f), ImVec2(x + size.x + 2.0f, y + size.y + 1.0f), IM_COL32(14, 17, 24, 170), 2.0f);
    dl->AddText(ImVec2(x, y), col, text);
  }
  // A horizontal rectangle at height z: translucent sheet with a border (skipped when partly behind the camera).
  void Sheet(float x0, float x1, float y0, float y1, float z, ImU32 fill, ImU32 edge) const {
    const V3 c[4] = { { x0, y0, z }, { x1, y0, z }, { x1, y1, z }, { x0, y1, z } };
    ImVec2 q[4];
    bool all = true;
    for (int i = 0; i < 4; i++) {
      all = cam->Project(c[i], &q[i]) && all;
    }
    if (all) {
      dl->AddConvexPolyFilled(q, 4, fill);
    }
    for (int i = 0; i < 4; i++) {
      Line(c[i], c[(i + 1) % 4], edge);
    }
  }
};

// Closest point to a ray on the vertical line through the origin: returns its height.
float RayToVerticalAxis(V3 ro, V3 rd) {
  // minimise |ro + t rd - (0, 0, z)|: the horizontal part decides t
  const float h2 = rd.x * rd.x + rd.y * rd.y;
  if (h2 < 1e-9f) {
    return ro.z;
  }
  const float t = -(ro.x * rd.x + ro.y * rd.y) / h2;
  return ro.z + t * rd.z;
}

// Where a ray meets the sphere (centre c, radius r): the point nearer to the camera, or — when the
// ray misses — the sphere point closest to the ray.  Returned as a unit direction from c.
V3 RayToSphereDir(V3 ro, V3 rd, V3 c, float r) {
  const V3 oc = ro - c;
  const float b = Dot(oc, rd);
  const float q = Dot(oc, oc) - r * r;
  const float disc = b * b - q;
  const float t = disc > 0.0f ? -b - std::sqrt(disc) : -b;
  return Unit(ro + rd * t - c);
}

V3 BeamAxis(const SunConfig& s) {
  const float tilt = s.BeamTiltUsed() * kDeg;  // aimed at the observer: follows the lamp's altitude
  const float az = s.BeamAzimuthUsed() * kDeg;
  const float st = std::sin(tilt);
  return { -st * std::cos(az), -st * std::sin(az), -std::cos(tilt) };
}

// Two unit vectors perpendicular to `a` and to each other.
void Basis(V3 a, V3* e1, V3* e2) {
  const V3 helper = std::fabs(a.z) < 0.9f ? V3{ 0.0f, 0.0f, 1.0f } : V3{ 1.0f, 0.0f, 0.0f };
  *e1 = Unit(Cross(a, helper));
  *e2 = Cross(a, *e1);
}

enum class Handle { kNone, kLamp, kBeamDir, kBeamWidth, kTop, kBottom, kRange, kOrbit };

Camera g_cam;
bool g_cam_fitted = false;
Handle g_drag = Handle::kNone;
float g_window_scale = 0.0f;

void FitCamera(const SunConfig& s) {
  const float d = std::max(s.lamp_distance, 1.0f);
  const float lx = d * std::cos(s.altitude * kDeg);
  const float lz = d * std::sin(s.altitude * kDeg);
  g_cam.target = { lx * 0.5f, 0.0f, lz * 0.4f - 0.3f * s.lamp_eye_height };
  g_cam.dist = std::max(3.4f * d, 8.0f);
  g_cam.yaw = -68.0f;
  g_cam.pitch = 16.0f;
}

void DrawScene(GuiState& state, ImVec2 canvas_min, ImVec2 canvas_size) {
  SunConfig& s = state.sun;
  ImDrawList* dl = ImGui::GetWindowDrawList();
  const ImVec2 canvas_max(canvas_min.x + canvas_size.x, canvas_min.y + canvas_size.y);
  dl->AddRectFilled(canvas_min, canvas_max, IM_COL32(14, 17, 24, 255), 4.0f);
  dl->PushClipRect(canvas_min, canvas_max, true);

  if (!g_cam_fitted) {
    FitCamera(s);
    g_cam_fitted = true;
  }
  g_cam.Update(canvas_min, canvas_size);
  const Painter pt{ dl, &g_cam, canvas_min, canvas_max };

  const float d = std::max(s.lamp_distance, 0.01f);
  const float alt = s.altitude * kDeg;
  const V3 lamp{ d * std::cos(alt), 0.0f, d * std::sin(alt) };
  const float ground = -s.lamp_eye_height;
  const float range = std::max(s.lamp_range, 0.01f);
  const float z_bot = s.lamp_bottom_on ? s.lamp_bottom + ground : -range;
  const float z_top = s.lamp_top_on ? s.lamp_top + ground : range;
  const float zb = std::max(-range, std::min(range, z_bot));
  const float zt = std::max(-range, std::min(range, z_top));

  const ImU32 col_ground = IM_COL32(90, 100, 115, 150);
  const ImU32 col_grid = IM_COL32(70, 80, 95, 90);
  const ImU32 col_layer = IM_COL32(120, 190, 255, 200);
  const ImU32 col_layer_fill = IM_COL32(90, 160, 255, 26);
  const ImU32 col_lamp = IM_COL32(255, 214, 110, 255);
  const ImU32 col_beam = IM_COL32(255, 214, 110, 110);
  const ImU32 col_eye = IM_COL32(235, 235, 240, 255);
  const ImU32 col_text = IM_COL32(200, 205, 215, 255);
  const ImU32 col_handle = IM_COL32(255, 255, 255, 255);

  // ---- ground: rings around the foot of the observer ----
  const float g_extent = std::max({ 1.5f * d, std::min(range, 4.0f * d), 5.0f });
  float step = 1.0f;  // 1, 2, 5, 10, 20, 50, ... metres between rings
  {
    const float mult[3] = { 2.0f, 2.5f, 2.0f };
    for (int i = 0; g_extent / step > 6.0f && i < 40; i++) {
      step *= mult[i % 3];
    }
  }
  for (float r = step; r <= g_extent * 1.001f; r += step) {
    pt.Circle(0.0f, 0.0f, ground, r, col_grid);
  }
  pt.Line({ -g_extent, 0.0f, ground }, { g_extent, 0.0f, ground }, col_ground);
  pt.Line({ 0.0f, -g_extent, ground }, { 0.0f, g_extent, ground }, col_grid);
  {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.3g m", static_cast<double>(step));
    pt.Label({ step, 0.0f, ground }, buf, IM_COL32(120, 130, 145, 255), ImVec2(2.0f, 2.0f));
  }

  // ---- the air that holds crystals: the ball of radius `range` around the eye, cut by the layer ----
  if (zt > zb) {
    const float rb = std::sqrt(std::max(0.0f, range * range - zb * zb));
    const float rt = std::sqrt(std::max(0.0f, range * range - zt * zt));
    const bool cam_inside = Len(g_cam.pos) < range;
    // Near the eye and the lamp the two cuts are drawn as sheets, so the layer reads as a slab even
    // when the whole range ball is far bigger than the view.
    const float sx0 = -std::min(0.7f * d, rb);
    const float sx1 = std::min(1.7f * d, std::max(rb, rt));
    const float sy = std::min(0.9f * d, std::max(rb, rt));
    if (s.lamp_bottom_on && rb > 0.0f) {
      pt.Sheet(std::max(sx0, -rb), std::min(sx1, rb), -std::min(sy, rb), std::min(sy, rb), zb, col_layer_fill,
               IM_COL32(120, 190, 255, 130));
      pt.Circle(0.0f, 0.0f, zb, rb, col_layer, cam_inside ? 1.0f : 1.5f);
    }
    if (s.lamp_top_on && rt > 0.0f) {
      pt.Sheet(std::max(sx0, -rt), std::min(sx1, rt), -std::min(sy, rt), std::min(sy, rt), zt, col_layer_fill,
               IM_COL32(120, 190, 255, 130));
      pt.Circle(0.0f, 0.0f, zt, rt, col_layer, cam_inside ? 1.0f : 1.5f);
    }
    if (zb < 0.0f && zt > 0.0f) {
      pt.Circle(0.0f, 0.0f, 0.0f, range, IM_COL32(120, 190, 255, 110));  // the ball's equator (eye level)
    }
    if (!cam_inside) {  // from outside: meridians of the range ball, between the two cuts
      const float th0 = std::asin(zb / range);
      const float th1 = std::asin(zt / range);
      for (int m = 0; m < 12; m++) {
        const float az = 2.0f * kPi * static_cast<float>(m) / 12.0f;
        const int seg = 24;
        for (int i = 0; i < seg; i++) {
          const float a0 = th0 + (th1 - th0) * static_cast<float>(i) / static_cast<float>(seg);
          const float a1 = th0 + (th1 - th0) * static_cast<float>(i + 1) / static_cast<float>(seg);
          pt.Line({ range * std::cos(a0) * std::cos(az), range * std::cos(a0) * std::sin(az), range * std::sin(a0) },
                  { range * std::cos(a1) * std::cos(az), range * std::cos(a1) * std::sin(az), range * std::sin(a1) },
                  IM_COL32(120, 190, 255, 60));
        }
      }
    }
  }

  // ---- lamp: pole, ball, beam ----
  if (lamp.z > ground) {
    pt.Line({ lamp.x, 0.0f, ground }, lamp, IM_COL32(150, 150, 150, 200), 2.0f);
  }
  const V3 axis = BeamAxis(s);
  const float arm = std::max(0.3f * d, 0.12f * g_cam.dist);  // length of the direction handle's arm
  if (s.lamp_beam_on) {
    V3 e1;
    V3 e2;
    Basis(axis, &e1, &e2);
    const float half = std::max(0.5f, std::min(179.5f, s.lamp_beam_half_angle)) * kDeg;
    const float ch = std::cos(half);
    const float sh = std::sin(half);
    // A generator is drawn as far as it lights crystals: until it leaves the air that holds them (the
    // layer between Bottom and Top, inside the range ball).  The ground stops nothing - it is only the
    // level the heights are measured from - so the cone is cut by the real Bottom, not by the ground.
    // Where the layer's bottom or top cuts the beam the outline is bright; where the beam runs out at
    // the range it is thin.  A generator that meets no crystals at all is a short faint stub.
    enum class End { kNone, kBottom, kTop, kRange };
    const float free_len = std::max(1.2f * d, 2.0f * arm);
    const int n = 48;
    V3 prev_end;
    End prev_kind = End::kNone;
    for (int i = 0; i <= n; i++) {
      const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(n);
      const V3 g = axis * ch + (e1 * std::cos(a) + e2 * std::sin(a)) * sh;
      float t0 = 0.0f;  // the stretch [t0, t1] of the generator that is inside the crystal air
      float t1 = -1.0f;
      End kind = End::kNone;
      {
        const float b = Dot(lamp, g);
        const float disc = b * b - (Dot(lamp, lamp) - range * range);
        if (disc > 0.0f) {
          const float sq = std::sqrt(disc);
          t0 = std::max(0.0f, -b - sq);
          t1 = -b + sq;
          kind = End::kRange;
        }
      }
      // One side of the layer: h + t * v >= 0, h = signed height of the lamp above that side.
      const auto cut = [&](float h, float v, End which) {
        if (std::fabs(v) < 1e-6f) {
          if (h < 0.0f) {
            t1 = -1.0f;
          }
          return;
        }
        const float tc = -h / v;
        if (v < 0.0f) {
          if (tc < t1) {
            t1 = tc;
            kind = which;
          }
        } else {
          t0 = std::max(t0, tc);
        }
      };
      if (s.lamp_bottom_on) {
        cut(lamp.z - z_bot, g.z, End::kBottom);
      }
      if (s.lamp_top_on) {
        cut(z_top - lamp.z, -g.z, End::kTop);
      }
      const bool lit = t1 > t0;
      if (!lit) {
        kind = End::kNone;
      }
      const V3 end = lamp + g * (lit ? t1 : free_len);
      if (i % 4 == 0) {
        pt.Line(lamp, end, lit ? col_beam : IM_COL32(255, 214, 110, 45));
      }
      if (i > 0 && (kind == End::kNone) == (prev_kind == End::kNone)) {
        const bool on_layer = kind == prev_kind && (kind == End::kBottom || kind == End::kTop);
        pt.Line(prev_end, end, on_layer ? col_lamp : (lit ? col_beam : IM_COL32(255, 214, 110, 45)),
                on_layer ? 2.0f : 1.0f);
      }
      prev_end = end;
      prev_kind = kind;
    }
    pt.Line(lamp, lamp + axis * arm, col_lamp, 2.0f);
  } else {
    for (int i = 0; i < 14; i++) {  // a lamp that shines everywhere: short rays all around
      const float a = 2.0f * kPi * static_cast<float>(i) / 14.0f;
      const float zc = (i % 2 == 0) ? 0.55f : -0.55f;
      const float rc = std::sqrt(1.0f - zc * zc);
      const V3 g{ rc * std::cos(a), rc * std::sin(a), zc };
      pt.Line(lamp + g * (0.25f * arm), lamp + g * (0.6f * arm), col_beam);
    }
  }
  ImVec2 lamp_s;
  const bool lamp_vis = g_cam.Project(lamp, &lamp_s);
  if (lamp_vis) {
    const float r_px = std::max(5.0f, s.lamp_radius * g_cam.focal / std::max(g_cam.ToCam(lamp).z, 1e-3f));
    dl->AddCircleFilled(lamp_s, r_px, col_lamp, 24);
    dl->AddCircle(lamp_s, r_px + 2.0f, col_handle, 24, 1.5f);
  }

  // ---- eye ----
  pt.Line({ 0.0f, 0.0f, ground }, { 0.0f, 0.0f, 0.0f }, col_eye, 2.0f);
  ImVec2 eye_s;
  if (g_cam.Project({ 0.0f, 0.0f, 0.0f }, &eye_s)) {
    dl->AddCircleFilled(eye_s, 4.5f, col_eye, 16);
  }
  pt.Line({ 0.0f, 0.0f, 0.0f }, lamp, IM_COL32(255, 255, 255, 50));  // line of sight to the lamp

  // ---- handles ----
  struct HandleSpot {
    Handle id;
    V3 p;
    ImU32 col;
    bool on;
  };
  V3 he1;
  V3 he2;
  Basis(axis, &he1, &he2);
  const float half_now = s.lamp_beam_half_angle * kDeg;
  const V3 width_dir = axis * std::cos(half_now) + he1 * std::sin(half_now);
  const std::array<HandleSpot, 6> spots = { {
      { Handle::kLamp, lamp, col_lamp, true },
      { Handle::kBeamDir, lamp + axis * arm, col_lamp, s.lamp_beam_on && !s.lamp_beam_aim },
      { Handle::kBeamWidth, lamp + width_dir * (0.7f * arm), IM_COL32(255, 170, 90, 255), s.lamp_beam_on },
      { Handle::kTop, { 0.0f, 0.0f, z_top }, col_layer, s.lamp_top_on },
      { Handle::kBottom, { 0.0f, 0.0f, z_bot }, col_layer, s.lamp_bottom_on },
      { Handle::kRange, { 0.0f, -range, 0.0f }, IM_COL32(150, 220, 255, 255), true },
  } };

  ImGui::SetCursorScreenPos(canvas_min);
  ImGui::InvisibleButton("##lamp_scene_canvas", canvas_size,
                         ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
  const bool hovered = ImGui::IsItemHovered();
  const ImVec2 mouse = ImGui::GetIO().MousePos;

  Handle hot = Handle::kNone;
  float best = 14.0f * 14.0f;
  for (const auto& h : spots) {
    ImVec2 sp;
    if (!h.on || !g_cam.Project(h.p, &sp)) {
      continue;
    }
    if (h.id != Handle::kLamp) {
      dl->AddCircleFilled(sp, 5.0f, h.col, 16);
      dl->AddCircle(sp, 6.5f, IM_COL32(0, 0, 0, 200), 16, 1.0f);
    }
    const float dx = sp.x - mouse.x;
    const float dy = sp.y - mouse.y;
    if (hovered && dx * dx + dy * dy < best) {
      best = dx * dx + dy * dy;
      hot = h.id;
    }
  }
  if (ImGui::IsItemActivated()) {
    g_drag = ImGui::IsMouseDown(ImGuiMouseButton_Left) && hot != Handle::kNone ? hot : Handle::kOrbit;
  }
  if (!ImGui::IsItemActive()) {
    g_drag = Handle::kNone;
  }

  const V3 ro = g_cam.pos;
  const V3 rd = g_cam.Ray(mouse);
  switch (g_drag) {
    case Handle::kLamp: {  // move in the vertical plane through the eye and the lamp (y = 0)
      if (std::fabs(rd.y) > 1e-5f) {
        const float t = -ro.y / rd.y;
        if (t > 0.0f) {
          const float x = std::max(ro.x + t * rd.x, 0.02f);
          const float z = ro.z + t * rd.z;
          s.lamp_distance = std::max(0.05f, std::min(5000.0f, std::sqrt(x * x + z * z)));
          s.altitude = std::max(-89.0f, std::min(89.0f, std::atan2(z, x) / kDeg));
        }
      }
      break;
    }
    case Handle::kBeamDir: {
      const V3 a = RayToSphereDir(ro, rd, lamp, arm);
      s.lamp_beam_tilt = std::acos(std::max(-1.0f, std::min(1.0f, -a.z))) / kDeg;
      if (a.x * a.x + a.y * a.y > 1e-8f) {
        s.lamp_beam_azimuth = std::atan2(-a.y, -a.x) / kDeg;
      }
      break;
    }
    case Handle::kBeamWidth: {
      const V3 a = RayToSphereDir(ro, rd, lamp, 0.7f * arm);
      const float ang = std::acos(std::max(-1.0f, std::min(1.0f, Dot(a, axis)))) / kDeg;
      s.lamp_beam_half_angle = std::max(1.0f, std::min(179.0f, ang));
      break;
    }
    case Handle::kTop:
      s.lamp_top = RayToVerticalAxis(ro, rd) - ground;
      break;
    case Handle::kBottom:
      s.lamp_bottom = RayToVerticalAxis(ro, rd) - ground;
      break;
    case Handle::kRange: {  // on the horizontal plane through the eye
      if (std::fabs(rd.z) > 1e-5f) {
        const float t = -ro.z / rd.z;
        if (t > 0.0f) {
          const float x = ro.x + t * rd.x;
          const float y = ro.y + t * rd.y;
          s.lamp_range = std::max(1.0f, std::min(5000.0f, std::sqrt(x * x + y * y)));
        }
      }
      break;
    }
    case Handle::kOrbit: {
      const ImVec2 dm = ImGui::GetIO().MouseDelta;
      if (ImGui::IsMouseDown(ImGuiMouseButton_Right)) {  // pan
        const float k = g_cam.dist / g_cam.focal;
        g_cam.target = g_cam.target - g_cam.right * (dm.x * k) + g_cam.up * (dm.y * k);
      } else {
        g_cam.yaw -= dm.x * 0.35f;
        g_cam.pitch = std::max(-85.0f, std::min(88.0f, g_cam.pitch + dm.y * 0.35f));
      }
      break;
    }
    default:
      break;
  }
  if (s.lamp_top_on && s.lamp_bottom_on && s.lamp_top < s.lamp_bottom) {  // keep the layer the right way up
    if (g_drag == Handle::kTop) {
      s.lamp_top = s.lamp_bottom;
    } else if (g_drag == Handle::kBottom) {
      s.lamp_bottom = s.lamp_top;
    }
  }
  if (hovered && ImGui::GetIO().MouseWheel != 0.0f) {
    g_cam.dist = std::max(0.5f, std::min(50000.0f, g_cam.dist * std::pow(0.88f, ImGui::GetIO().MouseWheel)));
  }
  if (hot != Handle::kNone || (g_drag != Handle::kNone && g_drag != Handle::kOrbit)) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  }

  // ---- labels ----
  char buf[96];
  std::snprintf(buf, sizeof(buf), "lamp  %.3g m away, %.3g m above the ground", static_cast<double>(d),
                static_cast<double>(lamp.z - ground));
  pt.Label(lamp, buf, col_lamp, ImVec2(12.0f, -18.0f));
  pt.Label({ 0.0f, 0.0f, 0.0f }, "eye", col_eye, ImVec2(8.0f, -6.0f));
  if (s.lamp_top_on) {
    std::snprintf(buf, sizeof(buf), "top  %.3g m", static_cast<double>(s.lamp_top));
    pt.Label({ 0.0f, 0.0f, z_top }, buf, col_layer);
  }
  if (s.lamp_bottom_on) {
    std::snprintf(buf, sizeof(buf), "bottom  %.3g m", static_cast<double>(s.lamp_bottom));
    pt.Label({ 0.0f, 0.0f, z_bot }, buf, col_layer, ImVec2(8.0f, 4.0f));
  }
  std::snprintf(buf, sizeof(buf), "range  %.3g m", static_cast<double>(range));
  pt.Label({ 0.0f, -range, 0.0f }, buf, IM_COL32(150, 220, 255, 255));
  if (s.lamp_beam_on) {
    if (s.lamp_beam_aim) {
      std::snprintf(buf, sizeof(buf), "beam  +/-%.0f deg, at observer", static_cast<double>(s.lamp_beam_half_angle));
    } else {
      std::snprintf(buf, sizeof(buf), "beam  +/-%.0f deg", static_cast<double>(s.lamp_beam_half_angle));
    }
    pt.Label(lamp + axis * arm, buf, col_lamp, ImVec2(10.0f, 2.0f));
  }
  dl->AddText(ImVec2(canvas_min.x + 8.0f, canvas_max.y - ImGui::GetFontSize() - 6.0f), col_text,
              "drag: dots = edit, empty space = orbit, right button = pan, wheel = zoom");
  dl->PopClipRect();
}

}  // namespace

bool& LampSceneWindowOpen() {
  static bool open = false;
  return open;
}

namespace {

// One labelled slider + input row whose tooltip covers the whole row.
void Row(const char* label, float* v, float lo, float hi, const char* fmt, SliderScale scale, const char* tip) {
  ImGui::BeginGroup();
  SliderWithInput(label, v, lo, hi, fmt, scale);
  ImGui::EndGroup();
  if (tip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    SetWrappedTooltip("%s", tip);
  }
}

void Tip(const char* tip) {
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    SetWrappedTooltip("%s", tip);
  }
}

}  // namespace

void RenderLampSceneControls(GuiState& state) {
  SunConfig& s = state.sun;

  ImGui::SeparatorText("Lamp");
  Row("Altitude##lsw_alt", &s.altitude, -89.0f, 89.0f, "%.2f", SliderScale::kLinear,
      "Elevation of the lamp as seen from the eye, degrees (the same number as the Sun panel's Altitude).");
  Row("Distance##lsw_dist", &s.lamp_distance, 1.0f, 2000.0f, "%.3g", SliderScale::kLog,
      "Straight-line distance from the eye to the lamp, metres.");
  Row("Radius##lsw_rad", &s.lamp_radius, 0.0f, 2.0f, "%.2f", SliderScale::kLinear,
      "Radius of the lamp, metres. 0 = point lamp: exact, but a noisy dark band runs through the lamp. A real "
      "lamp size (0.1 - 0.3 m) removes it.");
  Row("Eye height##lsw_eye", &s.lamp_eye_height, 0.0f, 100.0f, "%.3g", SliderScale::kSqrt,
      "Height of the eye above the ground, metres. The ground is only the level the heights below are measured "
      "from; it does not block anything.");

  ImGui::SeparatorText("Beam");
  ImGui::Checkbox("Beam (cone)##lsw_beam_on", &s.lamp_beam_on);
  Tip("Off: the lamp shines in every direction. On: only into a cone (a lamp with a shade, a spotlight); "
      "crystals outside the cone are not lit.");
  ImGui::BeginDisabled(!s.lamp_beam_on);
  Row("Half-angle##lsw_beam_half", &s.lamp_beam_half_angle, 1.0f, 179.0f, "%.1f", SliderScale::kLinear,
      "Angle between the beam's axis and its edge, degrees. 90 = a full half-space.");
  ImGui::Checkbox("Aim at observer##lsw_beam_aim", &s.lamp_beam_aim);
  Tip("The beam's axis points from the lamp straight at the observer (a headlight or a torch shining at you). "
      "It follows the lamp as the lamp moves, so only Half-angle is left to set; Tilt and Direction are not used.");
  ImGui::BeginDisabled(s.lamp_beam_aim);
  Row("Tilt##lsw_beam_tilt", &s.lamp_beam_tilt, 0.0f, 180.0f, "%.1f", SliderScale::kLinear,
      "Angle of the beam's axis from straight down, degrees. 0 = straight down, 90 = horizontal, 180 = straight up.");
  Row("Direction##lsw_beam_az", &s.lamp_beam_azimuth, -180.0f, 180.0f, "%.1f", SliderScale::kLinear,
      "Which way the axis leans when Tilt is not 0, degrees: 0 = towards the observer, 180 = away from the "
      "observer, +90 = to the observer's right, -90 = to the observer's left (the observer facing the lamp).");
  ImGui::EndDisabled();
  // The presets that state a direction switch the aiming off; "Spot 20" only sets the width.
  if (ImGui::SmallButton("Down 90##lsw_p1")) {
    s.lamp_beam_half_angle = 90.0f;
    s.lamp_beam_tilt = 0.0f;
    s.lamp_beam_aim = false;
  }
  ImGui::SameLine();
  if (ImGui::SmallButton("Street 70##lsw_p2")) {
    s.lamp_beam_half_angle = 70.0f;
    s.lamp_beam_tilt = 0.0f;
    s.lamp_beam_aim = false;
  }
  ImGui::SameLine();
  if (ImGui::SmallButton("Spot 20##lsw_p3")) {
    s.lamp_beam_half_angle = 20.0f;
  }
  ImGui::SameLine();
  if (ImGui::SmallButton("Up 90##lsw_p4")) {
    s.lamp_beam_half_angle = 90.0f;
    s.lamp_beam_tilt = 180.0f;
    s.lamp_beam_aim = false;
  }
  ImGui::EndDisabled();

  ImGui::SeparatorText("Crystals");
  Row("Range##lsw_range", &s.lamp_range, 1.0f, 5000.0f, "%.3g", SliderScale::kLog,
      "Crystals fill the air out to this distance from the eye, metres.");
  ImGui::Checkbox("Bottom##lsw_bot_on", &s.lamp_bottom_on);
  Tip("Off: no lower limit (crystals all the way down inside the range).");
  ImGui::BeginDisabled(!s.lamp_bottom_on);
  Row("Bottom at##lsw_bot", &s.lamp_bottom, -200.0f, 200.0f, "%.3g", SliderScale::kLinear,
      "Lowest crystals, metres above the ground. 0 = the ground. Negative = below the observer's ground level (a "
      "valley or slope in front, an observer on a bridge or a roof).");
  ImGui::EndDisabled();
  ImGui::Checkbox("Top##lsw_top_on", &s.lamp_top_on);
  Tip("Off: no upper limit (crystals all the way up inside the range).");
  ImGui::BeginDisabled(!s.lamp_top_on);
  Row("Top at##lsw_top", &s.lamp_top, -200.0f, 1000.0f, "%.3g", SliderScale::kLinear,
      "Highest crystals, metres above the ground: a shallow layer of diamond dust, or fog below the lamp.");
  ImGui::EndDisabled();
  Row("Extinction##lsw_ext", &s.lamp_extinction, 0.0f, 50.0f, "%.3g", SliderScale::kSqrt,
      "How fast the air dims the light, per kilometre of path (lamp to crystal to eye). 0 = clear air. About "
      "4 / visibility in km.");

  // Keep typed values inside what the method can do (the sliders clamp, the input boxes do not).
  s.altitude = std::max(-90.0f, std::min(90.0f, s.altitude));
  s.lamp_distance = std::max(s.lamp_distance, 0.01f);
  s.lamp_radius = std::max(s.lamp_radius, 0.0f);
  s.lamp_range = std::max(s.lamp_range, 0.01f);
  s.lamp_eye_height = std::max(s.lamp_eye_height, 0.0f);
  s.lamp_extinction = std::max(s.lamp_extinction, 0.0f);
  s.lamp_beam_half_angle = std::max(1.0f, std::min(179.0f, s.lamp_beam_half_angle));
  s.lamp_beam_tilt = std::max(0.0f, std::min(180.0f, s.lamp_beam_tilt));
  if (s.lamp_top_on && s.lamp_bottom_on && s.lamp_top < s.lamp_bottom) {
    ImGui::TextWrapped("Top is below Bottom: the layer is empty.");
  }
}

void RenderLampSceneWindow(GuiState& state) {
  bool& open = LampSceneWindowOpen();
  if (!open) {
    return;
  }
  components::PrepareFloatingWindow(ImVec2(UiPx(980), UiPx(620)), g_window_scale);
  if (ImGui::Begin("Lamp scene (3D)", &open, ImGuiWindowFlags_NoCollapse)) {
    if (!state.sun.lamp_on) {
      ImGui::TextWrapped("The lamp is off: this window describes the lamp scene, switch it on to use it.");
      ImGui::SameLine();
      if (ImGui::SmallButton("Switch the lamp on")) {
        state.sun.lamp_on = true;
      }
    }
    const float controls_w = UiPx(330);
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 canvas_size(std::max(avail.x - controls_w - ImGui::GetStyle().ItemSpacing.x, UiPx(200)),
                             std::max(avail.y, UiPx(200)));
    ImGui::BeginChild("##lamp_scene_view", canvas_size, ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoMove);
    DrawScene(state, ImGui::GetCursorScreenPos(), ImGui::GetContentRegionAvail());
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("##lamp_scene_controls", ImVec2(0.0f, 0.0f));
    if (ImGui::SmallButton("Fit view")) {
      g_cam_fitted = false;
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Side")) {
      g_cam_fitted = true;
      FitCamera(state.sun);
      g_cam.yaw = -90.0f;
      g_cam.pitch = 2.0f;
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Top")) {
      g_cam_fitted = true;
      FitCamera(state.sun);
      g_cam.yaw = -90.0f;
      g_cam.pitch = 88.0f;
    }
    RenderLampSceneControls(state);
    ImGui::EndChild();
  }
  ImGui::End();
}

}  // namespace lumice::gui
