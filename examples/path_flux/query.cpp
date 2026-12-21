// Standalone consumer of the public Analyze API. No scene or MC discovery required.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lumice_analyze.h"

namespace {
template <class T, void (*Destroy)(T**)>
struct Release {
  void operator()(T* p) const { Destroy(&p); }
};
using Path = std::unique_ptr<LUMICE_AnalyzePath, Release<LUMICE_AnalyzePath, LUMICE_AnalyzePathDestroy>>;
using Density = std::unique_ptr<LUMICE_AnalyzeDensity, Release<LUMICE_AnalyzeDensity, LUMICE_AnalyzeDensityDestroy>>;
using Result = std::unique_ptr<LUMICE_AnalyzeResult, Release<LUMICE_AnalyzeResult, LUMICE_AnalyzeResultDestroy>>;

void Check(LUMICE_ErrorCode e) {
  if (e != LUMICE_OK) {
    throw std::runtime_error("Analyze error " + std::to_string(static_cast<int>(e)));
  }
}

double Number(const std::string& text, double low, double high) {
  size_t end = 0;
  const double x = std::stod(text, &end);
  if (end != text.size() || !std::isfinite(x) || x < low || x > high) {
    throw std::invalid_argument("Parameter outside range");
  }
  return x;
}

void PrintTriple(const double* d) {
  std::cout << '[' << d[0] << ',' << d[1] << ',' << d[2] << ']';
}

// The manifold fixes the *zenith*, in radians. The density law passed to
// the separate flux query uses latitude, in degrees. Never mix those two.
void PrintBoundaries(const LUMICE_AnalyzePath* path, const double* sun, const LUMICE_AnalyzeManifold& pose,
                     bool grazing) {
  LUMICE_AnalyzeResult* raw = nullptr;
  const auto trace =
      grazing ? LUMICE_AnalyzeTraceGrazingBoundariesControlled : LUMICE_AnalyzeTraceCorridorBoundariesControlled;
  Check(trace(path, sun, &pose, nullptr, nullptr, &raw));
  const Result result(raw);
  LUMICE_AnalyzeBoundaryTrace view{};
  Check(LUMICE_AnalyzeGetBoundaryTrace(raw, &view));
  const auto& c = view.coverage;
  std::cout << "{\"type\":\"" << (grazing ? "optical" : "finite") << "\",\"status\":" << view.status
            << ",\"grid\":" << c.grid_n << ",\"evaluations\":" << c.evaluations
            << ",\"unresolved\":" << c.unresolved_cells << ",\"degenerate\":" << c.degenerate_cells
            << ",\"failed\":" << c.failed_projections << ",\"complete\":" << c.globally_complete << ",\"arcs\":[";
  for (int j = 0; j < view.piece_count; ++j) {
    LUMICE_AnalyzeBoundaryArc arc{};
    Check(LUMICE_AnalyzeGetBoundaryArc(raw, j, &arc));
    if (j) {
      std::cout << ',';
    }
    std::cout << "{\"kind\":" << arc.kind << ",\"face\":" << arc.face << ",\"step\":" << arc.step
              << ",\"branch\":" << arc.branch << ",\"ends\":[" << arc.ends[0] << ',' << arc.ends[1] << "],\"sky\":[";
    double residual = 0.;
    for (int k = 0; k < arc.node_count; ++k) {
      if (k) {
        std::cout << ',';
      }
      const auto& v = arc.nodes[k];
      PrintTriple(v.geometry.sky);
      residual = std::max(residual, std::abs(v.residual));
    }
    std::cout << "],\"max_residual\":" << residual << '}';
  }
  std::cout << "]}";
}

void PrintLines(const LUMICE_AnalyzePath* path, const double* sun, double zenith) {
  const bool polar = zenith == 0 || zenith == 180;
  LUMICE_AnalyzeManifold pose{};
  Check(LUMICE_AnalyzeManifoldFamily(polar ? 1 : 2, 0, &pose));
  const double z = zenith * std::acos(-1.) / 180;
  pose.axes[1] = { 0, z, z, z, 0 };
  std::cout << std::setprecision(16) << "{\"zenith\":" << zenith << ",\"layers\":[";
  // At either pole the two rotations are redundant. Trace the exact
  // one-parameter family instead of using a singular two-dimensional chart.
  if (!polar) {
    PrintBoundaries(path, sun, pose, false);
    std::cout << ',';
    PrintBoundaries(path, sun, pose, true);
    std::cout << ',';
    // For an unfolded slab the outgoing direction is R M R^T applied to
    // the incident direction. If M commutes with every axial rotation,
    // spin cannot change that image. The whole chart has rank <= 1 and
    // has no regular 2D fold locus. Keep the finite-aperture projections.
    LUMICE_AnalyzeDecomposition d{};
    Check(LUMICE_AnalyzePathDecompose(path, &d));
    const auto& m = d.fold_matrix;
    const double commutator = std::max({ std::abs(m[0] - m[4]), std::abs(m[1] + m[3]), std::abs(m[2]),
                                         std::abs(m[5]), std::abs(m[6]), std::abs(m[7]) });
    double mismatch = 0;
    for (int k = 0; k < 3; ++k) {
      mismatch = std::max(mismatch, std::abs(d.entry_normal[k] + d.unfolded_exit_normal[k]));
    }
    if (d.slab && std::max(mismatch, commutator) <= d.cosine_tolerance) {
      std::cout << "{\"type\":\"collapsed\",\"status\":0,\"unresolved\":0,\"failed\":0,\"arcs\":[]}]}\n";
      return;
    }
  }
  LUMICE_AnalyzeResult* raw = nullptr;
  if (polar) {
    Check(LUMICE_AnalyzeTraceFamily1D(path, sun, &pose, nullptr, &raw));
  } else {
    LUMICE_AnalyzeCausticOptions options{};
    Check(LUMICE_AnalyzeTraceDefaults(nullptr, &options));
    options.max_steps_per_branch = 512;
    options.max_curves = 24;
    Check(LUMICE_AnalyzeTraceCausticLocus(path, sun, &pose, &options, &raw));
  }
  const Result result(raw);
  LUMICE_AnalyzeTraceInfo info{};
  Check(LUMICE_AnalyzeGetTraceInfo(raw, &info));
  std::cout << "{\"type\":\"" << (polar ? "polar" : "caustic") << "\",\"status\":" << info.coverage.budget_truncated
            << ",\"unresolved\":" << info.coverage.unresolved_singularities
            << ",\"failed\":" << info.coverage.failed_seeds << ",\"arcs\":[";
  bool first = true;
  for (int j = 0; j < info.curve_count; ++j) {
    LUMICE_AnalyzeCurve curve{};
    Check(LUMICE_AnalyzeGetCurve(raw, j, &curve));
    for (int k = 0; k < curve.segment_count; ++k) {
      const auto& s = curve.segments[k];
      if (!s.corridor_open || s.start_idx < 0 || s.end_idx >= curve.node_count || s.start_idx > s.end_idx) {
        continue;
      }
      if (!first) {
        std::cout << ',';
      }
      first = false;
      std::cout << "{\"kind\":" << (polar ? 6 : 5) << ",\"face\":-1,\"step\":-1,\"branch\":" << j
                << ",\"curve_kind\":" << curve.kind << ",\"point\":" << s.kind << ",\"sky\":[";
      for (int i = s.start_idx; i <= s.end_idx; ++i) {
        if (i > s.start_idx) {
          std::cout << ',';
        }
        PrintTriple(curve.nodes[i].sky);
      }
      std::cout << "]}";
    }
  }
  std::cout << "]}]}\n";
}
}  // namespace

int main(int argc, char** argv) {
  const bool lines = argc > 1 && std::string(argv[argc - 1]) == "--lines";
  if (lines) {
    --argc;
  }
  if (argc != 7 && argc != 13 && argc != 17) {
    std::cerr << "Usage: FluxQuery 3-4-5-1 sun_altitude axis_zenith sigma height refractive_index [d3 ... d8 [U L "
                 "upper_deg lower_deg]] [--lines]\n";
    return 2;
  }
  try {
    std::vector<int> faces;
    std::istringstream input(argv[1]);
    std::string number;
    while (std::getline(input, number, '-')) {
      if (number.empty() || number.size() > 2 || number.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("Expected face labels");
      }
      const int f = std::stoi(number);
      if (!(f >= 1 && f <= 8) && !(argc == 17 && ((f >= 13 && f <= 18) || (f >= 23 && f <= 28)))) {
        throw std::invalid_argument("Unexpected face label for this shape");
      }
      faces.push_back(f);
    }
    if (faces.empty() || faces.size() > LUMICE_ANALYZE_MAX_FACES || std::string(argv[1]).back() == '-') {
      throw std::invalid_argument("Invalid face sequence");
    }
    const double alt = Number(argv[2], -90, 90) * std::acos(-1.) / 180;
    const double zenith = Number(argv[3], 0, 180);
    const float latitude = static_cast<float>(90 - zenith);
    const float sigma = static_cast<float>(Number(argv[4], 0, 180));
    LUMICE_AnalyzeCrystal crystal{};
    crystal.height = Number(argv[5], 1e-5, 1e5);
    for (int i = 0; i < 6; ++i) {
      crystal.face_distance[i] = argc >= 13 ? Number(argv[7 + i], -1.e5, 1.e5) : 1.;
    }
    if (argc == 17) {
      crystal.kind = 1;
      crystal.upper_h = Number(argv[13], 0, 1);
      crystal.lower_h = Number(argv[14], 0, 1);
      crystal.upper_wedge_deg = Number(argv[15], .1, 89.9);
      crystal.lower_wedge_deg = Number(argv[16], .1, 89.9);
    }
    const double index = Number(argv[6], 1.000001, 5);
    const double sun[] = { std::cos(alt), 0, std::sin(alt) };
    const LUMICE_AnalyzeAxisLaw law{ { 1, 0, 360 }, { sigma > 0 ? 2 : 0, latitude, sigma }, { 1, 0, 360 } };
    LUMICE_AnalyzePath* raw_path = nullptr;
    Check(LUMICE_AnalyzePathCreate(&crystal, faces.data(), static_cast<int>(faces.size()), index, &raw_path));
    const Path path(raw_path);
    if (lines) {
      PrintLines(path.get(), sun, zenith);
      return 0;
    }
    const LUMICE_AnalyzeFluxMember member{ path.get(), 1 };
    LUMICE_AnalyzeDensity* raw_density = nullptr;
    Check(LUMICE_AnalyzeDensityCreate(&law, &raw_density));
    const Density density(raw_density);
    LUMICE_AnalyzeResult* raw = nullptr;
    Check(LUMICE_AnalyzePathFluxControlled(&member, 1, density.get(), sun, 131072, 17, nullptr, &raw));
    const Result result(raw);
    LUMICE_AnalyzeFluxContour v{};
    Check(LUMICE_AnalyzeGetFluxContour(result.get(), &v));
    std::cout << std::setprecision(17) << "{\"status\":" << v.status << ",\"fit\":" << v.fitted_fraction
              << ",\"check\":" << v.checked_fraction << ",\"power\":";
    PrintTriple(v.power);
    std::cout << ",\"effective\":";
    PrintTriple(v.effective_samples);
    std::cout << ",\"edges\":[";
    for (int i = 0; i < v.segment_count; ++i) {
      if (i != 0) {
        std::cout << ',';
      }
      std::cout << '[';
      PrintTriple(v.segments[i].a);
      std::cout << ',';
      PrintTriple(v.segments[i].b);
      std::cout << ']';
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
