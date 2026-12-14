#pragma once

#include "HyperMotion/core/Types.h"
#include "HyperMotion/pitch/CameraPose.h"
#include "HyperMotion/pitch/PlayerPositions.h"

#include <array>
#include <optional>
#include <string>

namespace hm::pitch {

/// A player's pose in the world, in metres on the pitch, Z up from the grass.
///
/// This is the first representation in the pipeline that is in real units.
/// Everything before it is pixels, which say nothing about how big a player is
/// or how fast they are moving; everything after it — retargeting onto a game
/// skeleton, measuring stride length, deciding a foot is planted — needs
/// metres and needs the ground to be at a known place.
struct GroundedPose {
    /// Joints in pitch metres, in COCO-17 order. Z is height above the grass,
    /// so a planted foot sits at Z = 0.
    std::array<Keypoint3D, COCO_KEYPOINTS> joints{};

    /// Where on the pitch the player is standing.
    Vec2 groundMetres{};

    /// Distance from the camera to that point, in metres. Accuracy falls off
    /// with this, so it is worth carrying.
    float rangeMetres = 0.0f;

    /// Standing height implied by the lift, in metres, from the lowest joint
    /// to the highest. Not an input — it is recovered from the geometry, which
    /// makes it the single most useful check on whether the lift is sane. A
    /// calibration that is subtly wrong shows up here as a 1.4 m or 2.6 m
    /// footballer long before it shows up anywhere else.
    float heightMetres = 0.0f;

    /// Lowest confidence among the joints the lift actually relied on.
    float confidence = 0.0f;

    /// True when the ground point came from the feet rather than from the foot
    /// of the bounding box.
    bool fromFeet = false;
};

/// Lifts a 2D pose to world metres using a calibrated camera and the fact that
/// players stand on the ground.
///
/// How it works, and what it does and does not recover:
///
/// A pixel does not determine a 3D point; it determines a ray out of the
/// camera. Lifting needs one more constraint per joint, and this class gets it
/// from the one thing about football that is always true: the player is
/// standing on the grass, and the grass is a plane whose position the
/// calibration knows exactly. So the player's ground contact maps through the
/// calibration to an exact (X, Y) on the pitch, and the body is taken to
/// occupy the vertical plane standing on that point and facing the camera.
/// Every joint's ray is intersected with that plane.
///
/// What that gets right: where the player is, to the accuracy of the
/// calibration; how tall they are and how long their limbs are, in true
/// metres, because the plane is at a known distance; and the ground contact,
/// which is exactly on the grass rather than near it.
///
/// What it does not get: depth *within* the body. An arm reaching towards the
/// camera is placed in the body plane rather than in front of it. Recovering
/// that from one view needs a trained lifting model, and this deliberately
/// does not guess at it — a guess would be indistinguishable from a
/// measurement downstream, which is the one thing that must not happen. The
/// result is a pose that is correct in world position and scale and flat in
/// the viewing direction, and it says so.
///
/// There is no mode that runs without a calibration. Without one there is no
/// ground plane, no scale, and nothing to lift against.
class GroundLifter {
public:
    struct Config {
        /// Joints below this confidence are carried through with their
        /// position but marked unreliable; they are never used to decide where
        /// the player is standing.
        float minKeypointConfidence = 0.3f;

        /// How the ground contact point is chosen. The lower foot is the
        /// default because in nearly every frame of football one foot is
        /// planted and the other is not.
        GroundContactMode contactMode = GroundContactMode::LowerFoot;

        /// A lift implying a player outside this height range is refused. Real
        /// footballers run about 1.65 m to 2.05 m; the margin here is for the
        /// pose estimator cutting off a head or missing a foot, not for bad
        /// calibration.
        float minHeightMetres = 1.30f;
        float maxHeightMetres = 2.30f;

        /// Refuse a player further away than this. Beyond it a player is a few
        /// dozen pixels tall and one pixel of pose error is a large fraction of
        /// their height.
        float maxRangeMetres = 110.0f;

        /// Push the lowest joint onto the grass.
        ///
        /// With the default lower-foot contact this is very nearly a no-op,
        /// and that is worth knowing rather than assuming: the contact point
        /// is where that foot's own ray meets the grass, and the body plane is
        /// built to contain it, so that foot already lands at exactly zero.
        /// The setting earns its place when the contact came from the bounding
        /// box instead — a player whose feet the pose estimator lost — because
        /// then the figure can sit centimetres above or below the grass, by a
        /// different amount each frame, which downstream is what foot sliding
        /// looks like.
        bool lockLowestJointToGround = true;
    };

    GroundLifter();
    explicit GroundLifter(const Config& config);

    const Config& config() const { return config_; }

    /// Lift one player. Returns nothing, and says why in `failureReason`, when
    /// the pose cannot be placed on the pitch.
    std::optional<GroundedPose> lift(const std::array<Keypoint2D, COCO_KEYPOINTS>& keypoints,
                                     const BBox& bbox, int frameWidth, int frameHeight,
                                     const CameraPose& camera,
                                     const Homography& imageToPitch,
                                     std::string* failureReason = nullptr) const;

    /// Reproject a lifted pose back to pixels, which is how you check it: a
    /// correct lift lands back on the joints it came from.
    std::array<std::optional<Vec2>, COCO_KEYPOINTS> reproject(const GroundedPose& pose,
                                                              const CameraPose& camera) const;

    /// Largest distance, in pixels, between the original 2D joints and the
    /// lifted pose projected back. The honest accuracy check on a single lift.
    std::optional<float> reprojectionErrorPx(
        const GroundedPose& pose, const std::array<Keypoint2D, COCO_KEYPOINTS>& keypoints,
        int frameWidth, int frameHeight, const CameraPose& camera) const;

private:
    Config config_;
};

} // namespace hm::pitch
