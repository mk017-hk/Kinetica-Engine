#pragma once

// C7: temporal smoothing of a finished animation.
//
// Video-based poses shake slightly from frame to frame. These functions take
// out that shake while keeping real fast movement (a kick, a pivot). Each
// track (one bone's rotation, or the hips' path) is fitted with a curve
// that balances two things:
//
//   - staying close to what was measured on each frame, except that a frame
//     far from the curve (a glitch) counts for less, and
//   - not changing speed abruptly (small angular or linear acceleration),
//     except that a large acceleration, as at a kick, is penalised only
//     in proportion and so is mostly kept.
//
// Rotations are smoothed on the rotation group itself (differences are
// rotation logs, never Euler angles), so a bone never takes a shortcut
// through a wrong angle. Real timestamps are used, so uneven frame timing
// and different frame rates give the same result in seconds. Time steps
// much longer than usual, and explicit cuts, split a track into segments
// that are smoothed separately: nothing is ever smoothed across a cut.

#include <Eigen/Geometry>

#include <cstddef>
#include <vector>

namespace hm::signal {

struct MotionSmoothing {
    /// Movement slower than this (Hz) passes almost unchanged; shake faster
    /// than it is removed. Human body motion is mostly below 6 Hz.
    double cutoffHz = 6.0;
    /// A rotation more than this (radians) from the smooth curve is a
    /// glitch and counts for less.
    double outlierRad = 0.07;          // 4 degrees
    /// The same for positions, metres.
    double outlierM = 0.05;
    /// Angular accelerations above this (rad/s^2) are real bursts (a kick)
    /// and are penalised only linearly, so they keep most of their peak.
    double burstRadPerS2 = 60.0;
    /// The same for positions, m/s^2.
    double burstMPerS2 = 18.0;
    /// Robust re-weighting and Gauss-Newton rounds.
    int iterations = 6;
    /// A time step longer than this many times the median starts a new segment.
    double gapFactor = 2.5;
};

struct SmoothingReport {
    std::size_t segments = 0;        ///< pieces smoothed separately
    std::size_t glitches = 0;        ///< frames counted for less on the last round
    double largestChange = 0;        ///< radians or metres
    double medianChange = 0;
};

/// Smooth one rotation track. `times` are seconds, strictly increasing,
/// one per rotation. `confidence` (optional, one per frame, >= 0) scales
/// each frame's pull; a frame with 0 is filled from its neighbours.
/// `cuts` lists frame indices that start a new shot. Throws
/// std::invalid_argument on mismatched sizes, non-increasing times or
/// non-finite input. Output signs follow the input's.
std::vector<Eigen::Quaterniond> smoothRotations(const std::vector<double>& times,
                                                const std::vector<Eigen::Quaterniond>& rotations,
                                                const MotionSmoothing& settings = {},
                                                const std::vector<double>& confidence = {},
                                                const std::vector<std::size_t>& cuts = {},
                                                SmoothingReport* report = nullptr);

/// Smooth one position track (metres), with the same rules.
std::vector<Eigen::Vector3d> smoothPositions(const std::vector<double>& times,
                                             const std::vector<Eigen::Vector3d>& positions,
                                             const MotionSmoothing& settings = {},
                                             const std::vector<double>& confidence = {},
                                             const std::vector<std::size_t>& cuts = {},
                                             SmoothingReport* report = nullptr);

/// Where the track splits: indices that start a segment (always 0 first),
/// from `cuts` and from time steps longer than gapFactor x the median.
std::vector<std::size_t> segmentStarts(const std::vector<double>& times, const std::vector<std::size_t>& cuts,
                                       double gapFactor);

} // namespace hm::signal
