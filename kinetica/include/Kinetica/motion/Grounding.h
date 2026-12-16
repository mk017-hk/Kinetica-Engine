#pragma once

// Grounding for body-only clips: keep the player on the floor unless a real
// jump could have lifted them.
//
// A single moving phone cannot see where the ground is, and GEM-X's height
// can drift: on a fast pan it has lifted a running player a metre off the
// grass for half a second. Physics limits what is possible. A body that
// leaves the ground for T seconds rises at most g·τ(T−τ)/2 at time τ into
// the flight (a thrown ball's arc), which is a few centimetres for a
// running stride. So, frame by frame, the lowest point of the feet may sit
// above the floor only by that arc; anything more is moved back down. An
// airborne spell longer than any real one (`longestFlightS`) is not
// believed at all and is put back on the floor; it is reported, because a
// real long jump (a diving header) would be flattened too.

#include <cstddef>
#include <utility>
#include <vector>

namespace hm::motion {

struct GroundingSettings {
    double gravity = 9.81;          ///< m/s²
    double tolerance = 0.03;        ///< m above the floor still counted as on it
    double longestFlightS = 0.4;    ///< longer airborne spells are not believed
};

struct Grounding {
    /// Per frame, the height change (m, zero or negative) that applies.
    std::vector<double> shift;
    double floor = 0;   ///< m, the feet's height when on the ground
    /// Airborne spells not believed: first and last frame index.
    std::vector<std::pair<std::size_t, std::size_t>> rejected;
};

/// `times` (s, increasing), `lowest` the lowest foot point's height each
/// frame (m), `onGround` frames where contact says a foot is planted (they
/// set the floor: the median of their `lowest`; with none, the overall
/// lowest is used). Throws std::invalid_argument for mismatched or empty
/// input, times that do not increase, or non-finite values.
Grounding groundBody(const std::vector<double>& times, const std::vector<double>& lowest,
                     const std::vector<bool>& onGround, const GroundingSettings& settings = {});

} // namespace hm::motion
