#pragma once

#include "HyperMotion/core/Types.h"
#include "HyperMotion/pitch/Homography.h"
#include "HyperMotion/pitch/PitchModel.h"

#include <array>
#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

namespace hm::pitch {

/// Where a detected person meets the ground, in image pixels.
///
/// A pitch homography is only meaningful for points on the grass, so this is
/// the one pixel of a player that may be mapped to metres. Everything else —
/// head, shoulders, the middle of the bounding box — is above the plane and
/// maps to a position that is wrong by metres, further out the taller the point
/// and the shallower the camera angle.
struct GroundContact {
    Vec2 imagePoint;
    float confidence = 0.0f;

    /// True when the point came from the feet. False means it fell back to the
    /// bottom of the bounding box, which is noisier: a box is drawn around
    /// whatever the detector saw, so it ends at the lowest visible part of the
    /// player, which may be a trailing foot in mid-air.
    bool fromFeet = false;

    bool usable() const { return confidence > 0.0f; }
};

/// How to choose a player's ground point from their pose.
enum class GroundContactMode {
    /// The lower of the two feet in the image. A running player has one foot
    /// planted and one in the air, and the planted one is the lower of the
    /// two, so this tracks the point that is actually on the grass.
    LowerFoot,
    /// Midpoint of both feet. Steadier frame to frame, but during a stride it
    /// sits between a planted foot and an airborne one, which puts it off the
    /// ground by up to half a stride.
    FeetMidpoint,
    /// Bottom centre of the bounding box. Used automatically when the feet are
    /// not confidently visible.
    BoundingBoxBase,
};

/// Find a person's ground contact point.
///
/// `keypoints` are COCO's 17, normalised to [0,1] of the frame as the rest of
/// the pipeline stores them. `bbox` is in pixels. Returns a contact with zero
/// confidence when there is nothing usable.
GroundContact groundContact(const std::array<Keypoint2D, COCO_KEYPOINTS>& keypoints,
                            const BBox& bbox, int frameWidth, int frameHeight,
                            GroundContactMode mode = GroundContactMode::LowerFoot,
                            float minKeypointConfidence = 0.3f);

/// A player's position on the pitch at one instant.
struct PlayerPosition {
    int playerId = -1;
    double timeSeconds = 0.0;

    Vec2 metres;        ///< position on the pitch
    Vec2 imagePoint;    ///< the pixel it came from
    float confidence = 0.0f;

    /// False when the position lands off the playing area. Spectators, staff
    /// and players on an adjacent pitch all get detected; being off the pitch
    /// is the cheapest way to tell they are not in the match.
    bool onPitch = false;

    /// True when the ground point came from the feet rather than the box.
    bool fromFeet = false;
};

/// Map a tracked player's ground contact onto the pitch.
///
/// Returns nothing when the contact is unusable, or when the pixel maps to or
/// behind the horizon, which means it was not on the grass at all.
std::optional<PlayerPosition> toPitch(const GroundContact& contact, const Homography& imageToPitch,
                                      const PitchModel& pitch, int playerId, double timeSeconds,
                                      float onPitchMarginMetres = 2.0f);

/// Keeps each player's recent path in metres and reports how fast they are
/// moving, in metres per second.
///
/// Speed is differentiated over a window rather than between consecutive
/// frames. A single frame pair at 25 fps turns one pixel of jitter at the far
/// touchline into several metres per second, which is why raw frame-to-frame
/// speeds from broadcast footage look like noise.
class PlayerTrackStore {
public:
    struct Sample {
        double timeSeconds = 0.0;
        Vec2 metres;
    };

    struct Config {
        /// How much history to keep per player, in seconds.
        double historySeconds = 5.0;
        /// Window over which speed is measured.
        double speedWindowSeconds = 0.4;
        /// Ignore a new sample that implies a speed above this. No footballer
        /// runs at 15 m/s; a jump that large is a tracking swap or a bad ground
        /// point, not movement.
        float maxPlausibleSpeed = 13.0f;
    };

    // Two constructors rather than one with a `= {}` default: GCC will not
    // accept a brace-initialised default argument whose type is a nested
    // aggregate with default member initialisers.
    PlayerTrackStore();
    explicit PlayerTrackStore(const Config& config);

    /// Record a position. Returns false when it was rejected as implausible,
    /// in which case nothing was stored.
    bool add(const PlayerPosition& position);

    /// Speed in m/s over the configured window, or nothing when there is not
    /// enough history yet.
    std::optional<float> speed(int playerId) const;

    /// Distance covered in metres over the whole stored history.
    std::optional<float> distanceCovered(int playerId) const;

    /// The player's recent path, oldest first, limited to `seconds` of history.
    std::vector<Vec2> trail(int playerId, double seconds) const;

    /// Most recent position, if any.
    std::optional<Sample> latest(int playerId) const;

    /// Every player with history, in no particular order.
    std::vector<int> playerIds() const;

    /// How many samples were rejected as implausible, since construction.
    int rejectedCount() const { return rejected_; }

    /// Forget everything. Call this at a shot cut: identities do not survive
    /// one, so neither should their paths.
    void clear();

    const Config& config() const { return config_; }

private:
    Config config_;
    std::unordered_map<int, std::deque<Sample>> tracks_;
    int rejected_ = 0;

    void prune(std::deque<Sample>& samples) const;
};

} // namespace hm::pitch
