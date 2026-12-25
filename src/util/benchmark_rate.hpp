#pragma once

#include <cstdint>

namespace lumice {

// The rate estimator `Lumice benchmark` reports as `rays_per_sec` / `rate_basis`: given what the
// poll loop in RunBenchmarkPass (src/main.cpp) observed, decide which basis the numbers support
// and compute the rate on it. The poll loop only collects observations; every decision about
// what those observations are worth is made here, once.
//
// Pulled out of the poll loop so every branch is reachable on purpose. Inside the loop the
// `active_short` branch is reached only when a GPU drain-quantum publish and the IDLE transition
// land one poll apart — a scheduling race hit on a few percent of runs — so the branch that once
// reported ~20x the true rate could only be guarded by repeating whole benchmark runs until the
// race came up. As a pure function the same input is a literal.
//
// Lives in src/util/ because it is a stateless helper over plain numbers with no simulation or
// configuration semantics (the shape AGENTS.md admits there). Times are seconds as doubles, never
// clock types, so a test states them exactly.

// An active window no longer than this is too short to measure anything: neither `steady` nor
// `active_short` is taken at or below it, and the run falls through to `wall_fallback`.
constexpr double kMinActiveSec = 1e-4;

enum class RateBasis {
  kDrainAligned,  // infinite ray_num: rate over N full-size drains (DrainWindowTracker)
  kTooFewDrains,  // infinite ray_num, but the window never closed (or degenerated)
  kSteady,        // finite ray_num: rays after the first observed chunk / time after it
  kActiveShort,   // finite ray_num, counter published exactly once: wall-clock lower bound
  kWallFallback,  // finite ray_num, no usable active window at all: wall-clock lower bound
};

// The strings are the `rate_basis` values of the parsed [BENCHMARK] JSON contract.
constexpr const char* RateBasisName(RateBasis basis) {
  switch (basis) {
    case RateBasis::kDrainAligned:
      return "drain_aligned";
    case RateBasis::kTooFewDrains:
      return "too_few_drains";
    case RateBasis::kSteady:
      return "steady";
    case RateBasis::kActiveShort:
      return "active_short";
    case RateBasis::kWallFallback:
      return "wall_fallback";
  }
  return "wall_fallback";
}

// Follows the live ray counter of an infinite run and picks the measured window: the first full-size
// drain, then the poll by which `windows` times its rays have landed on top.
//
// The counter moves in whole drains. Their size grows for the first few of a run (XyzDrainRamp,
// src/core/xyz_drain_ramp.hpp), so a jump larger than any before it restarts the window there,
// until a second one of the same size has shown that the growth is over. A drain can also come
// early, when the engine runs out of queued batches; counting rays rather than jumps keeps such a
// short one from passing for a full one, and a late poll that merges several from passing for one.
// Both ends are raw counter reads, so the rate is honest either way.
class DrainWindowTracker {
 public:
  explicit DrainWindowTracker(int windows) : windows_(windows) {}

  // Feed every poll. True once, on the poll that closes the window.
  bool Observe(std::uint64_t rays, double now_sec) {
    if (closed_ || rays <= last_rays_) {
      return false;
    }
    const std::uint64_t jump = rays - last_rays_;
    const bool growing = Drains() == 0;
    last_rays_ = rays;
    if (growing && jump > drain_rays_) {
      drain_rays_ = jump;
      first_rays_ = rays;
      first_sec_ = now_sec;
      return false;
    }
    if (Drains() < windows_) {
      return false;
    }
    final_rays_ = rays;
    final_sec_ = now_sec;
    closed_ = true;
    return true;
  }

  bool Closed() const { return closed_; }
  // Full-size drains since the window opened.
  int Drains() const { return drain_rays_ ? static_cast<int>((last_rays_ - first_rays_) / drain_rays_) : 0; }
  double WindowSec() const { return closed_ ? final_sec_ - first_sec_ : 0.0; }
  std::uint64_t FirstRays() const { return first_rays_; }
  std::uint64_t FinalRays() const { return final_rays_; }

 private:
  int windows_;
  bool closed_ = false;
  std::uint64_t drain_rays_ = 0;  // largest jump while they were growing
  std::uint64_t last_rays_ = 0;
  std::uint64_t first_rays_ = 0;
  std::uint64_t final_rays_ = 0;
  double first_sec_ = 0.0;
  double final_sec_ = 0.0;
};

struct RateObservation {
  // Both paths.
  double wall_sec = 0.0;    // run start -> the poll that saw IDLE
  std::uint64_t r_end = 0;  // sim_ray_num at that poll

  // Finite-ray_num path (drain_count_mode == false).
  bool active_started = false;             // some poll saw sim_ray_num > 0
  double active_sec = 0.0;                 // first poll with sim_ray_num > 0 -> the IDLE poll
  std::uint64_t rays_at_active_start = 0;  // sim_ray_num at that first poll

  // Infinite-ray_num path (drain_count_mode == true).
  bool drain_count_mode = false;
  bool window_closed = false;             // DrainWindowTracker::Closed()
  double drain_window_sec = 0.0;          // opening drain poll -> closing drain poll
  std::uint64_t rays_at_first_drain = 0;  // sim_ray_num at the opening drain
  std::uint64_t rays_at_final_drain = 0;  // sim_ray_num at the closing drain
};

struct RateEstimate {
  double rays_per_sec = 0.0;
  RateBasis basis = RateBasis::kWallFallback;
  // Set only on kDrainAligned; zero otherwise (the JSON reports them on the drain path only).
  double window_sec = 0.0;
  std::uint64_t window_rays = 0;
};

inline RateEstimate EstimateBenchmarkRate(const RateObservation& obs) {
  RateEstimate est;
  // Shared by `too_few_drains`, `active_short` and `wall_fallback`: all degrade to a wall-clock
  // lower bound. Computed once so the branches cannot silently diverge if only one is edited.
  const double wall_bounded_rate = obs.wall_sec > 0 ? static_cast<double>(obs.r_end) / obs.wall_sec : 0.0;

  if (obs.drain_count_mode) {
    if (obs.window_closed && obs.drain_window_sec > 0 && obs.rays_at_final_drain > obs.rays_at_first_drain) {
      est.window_sec = obs.drain_window_sec;
      est.window_rays = obs.rays_at_final_drain - obs.rays_at_first_drain;
      est.rays_per_sec = static_cast<double>(est.window_rays) / est.window_sec;
      est.basis = RateBasis::kDrainAligned;
    } else {
      est.rays_per_sec = wall_bounded_rate;
      est.basis = RateBasis::kTooFewDrains;
    }
  } else if (obs.active_sec > kMinActiveSec && obs.r_end > obs.rays_at_active_start) {
    est.rays_per_sec = static_cast<double>(obs.r_end - obs.rays_at_active_start) / obs.active_sec;
    est.basis = RateBasis::kSteady;
  } else if (obs.active_started && obs.active_sec > kMinActiveSec) {
    // Degenerate window: sim_ray_num was observed exactly ONCE (r_end == rays_at_active_start), so
    // there is no interior sample and `active_sec` measures IDLE-detection latency, not trace
    // duration. On a GPU backend this is not hypothetical: sim_ray_num advances in whole drain
    // quanta (kDefaultXyzDrainBatches * dispatch_size = 64 * 32768 = 2,097,152 rays with the Metal
    // default), so a config whose entire ray_num is below one quantum publishes its counter exactly
    // once, at the end — whether that publish shares a poll with the IDLE transition or precedes
    // it by one is a race, which is why the same binary/config/machine alternated between
    // `wall_fallback` and a measured 14-29x phantom rate at ~4% of runs when this branch divided
    // by `active_sec` itself. Use the wall-clock denominator instead — it is a real duration that
    // provably contains the whole trace, so the number is a conservative LOWER bound on the true
    // rate rather than an unbounded upward fantasy. Same formula as `wall_fallback`, but the basis
    // label is deliberately kept distinct: the two say different things (`active_short` = exactly
    // one counter publish observed; `wall_fallback` = no usable active window at all), and merging
    // them would change the rate_basis value set for no gain. See doc/testing/performance-testing.md §C
    // rule 5 for the full derivation (quantum value, 240-run measurement, short-window bias decay
    // curve).
    est.rays_per_sec = wall_bounded_rate;
    est.basis = RateBasis::kActiveShort;
  } else {
    est.rays_per_sec = wall_bounded_rate;
    est.basis = RateBasis::kWallFallback;
  }
  return est;
}

}  // namespace lumice
