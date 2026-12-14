#pragma once

#include "Kinetica/core/Types.h"
#include "Kinetica/pitch/BodyMotion.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace hm::pitch {

/// One frame of the body standing on the pitch.
struct PlacedFrame {
    int frame = 0;
    /// False when this frame's camera was not calibrated. The body is then
    /// left off the pitch rather than placed with a guessed camera.
    bool placed = false;
    /// Joints in pitch metres, Z up from the grass, in BodyMotion::jointNames
    /// order. Empty when not placed.
    std::vector<Vec3> joints;
    /// How much further from the camera the body is than the model thought,
    /// once its size is corrected. 1 means the model's distance was right.
    double depthCorrection = 1.0;
    /// True when a planted foot fixed the distance on this frame. False when
    /// no foot was planted (mid-stride, in the air) and the correction was
    /// interpolated between the nearest frames that had one.
    bool depthFromContact = false;
    /// How likely each contact joint is planted (BodyMotion::contactJoints).
    std::vector<float> contact;
};

/// The whole clip on the pitch, with the measurements that say how well it
/// fits.
struct PlacedMotion {
    /// The player's true size relative to the body the model estimated.
    double bodyScale = 1.0;
    /// The player's standing height, in metres.
    double standingHeight = 0.0;
    int placedFrames = 0;
    /// Placed frames on which a planted foot fixed the distance.
    int contactFrames = 0;
    std::vector<PlacedFrame> frames;
    /// Horizontal speed of each planted foot joint between consecutive placed
    /// frames on which it is planted in both, in metres per second. A planted
    /// foot does not move, so these numbers are foot sliding, measured.
    std::vector<double> plantedSlideSpeeds;
};

/// Puts a body from the 3D body model (BodyMotion) onto the pitch.
///
/// The model sees one camera, so it cannot know how big the player is and how
/// far away at the same time: a tall player far away and a shorter one closer
/// make the same picture. What it gets right is the direction from the camera
/// to every joint, which is what the pixels measure. The pitch settles the
/// rest, because it is a flat surface at a known place, and a planted foot is
/// on it.
///
/// So the placement works in two steps.
///
///  1. Size, once for the whole clip. On every frame with a planted foot, find
///     the single scale about the camera that puts that foot on the grass;
///     scaling about the camera moves every joint along its own line of sight,
///     so the picture is unchanged. The player's size is the median of those
///     scales, because a person does not change size between frames.
///
///  2. Distance, frame by frame. With the size fixed, slide the body along
///     the line of sight to its hips until the planted foot is on the grass.
///     Frames with no planted foot (running strides, jumps) take their
///     distance correction from the nearest frames either side that had one,
///     which keeps the model's own idea of how high the body is off the
///     ground.
///
/// It refuses, with a reason, when no frame has both a calibrated camera and a
/// planted foot, or when the size it finds would make the player implausibly
/// short or tall, which means a calibration or model failure rather than a
/// real player.
class BodyMotionLifter {
public:
    struct Config {
        /// A contact counts as planted at or above this probability.
        float plantedProbability = 0.5f;
        /// Refuse a result implying a player outside this height range.
        double minStandingHeight = 1.45;
        double maxStandingHeight = 2.15;
    };

    BodyMotionLifter();
    explicit BodyMotionLifter(const Config& config);

    const Config& config() const { return config_; }

    std::optional<PlacedMotion> place(const BodyMotion& motion,
                                      std::string* failureReason = nullptr) const;

private:
    Config config_;
};

/// The body-model joint each of Kinetica's 22 joints is taken from, in
/// Kinetica's joint order (e.g. Kinetica's "Spine" is the body model's
/// "Spine1", and its "LeftUpLeg" is the model's "LeftLeg").
const std::array<const char*, JOINT_COUNT>& bodyModelJointNames();

/// Kinetica's 22 joints for a placed frame. Returns nothing when the frame is
/// not placed or the motion lacks one of the joints.
std::optional<std::array<Vec3, JOINT_COUNT>> kineticaJoints(const BodyMotion& motion,
                                                           const PlacedFrame& frame);

} // namespace hm::pitch
