#pragma once

#include "BodyRenderer.h"
#include "PlayerModel.h"
#include "Kinetica/pitch/GroundLifter.h"
#include "Kinetica/pitch/ShotCamera.h"

#include <string>

namespace preview {

struct Player {
    int id;
    hm::pitch::GroundedPose body;
    std::array<hm::Keypoint2D, hm::COCO_KEYPOINTS> pixels;
    std::optional<float> speed;
    float errorPx;
};

/// The followed player's body from the 3D body model, placed on the pitch.
/// When given, it is the focus of every panel.
struct MotionHero {
    SkeletonBody body;     ///< relative to `ground`
    hm::Vec2 ground;       ///< pitch metres, the grass below the hips
    /// Where each joint lands in the full-size frame through the calibrated
    /// camera.
    std::array<cv::Point2d, hm::JOINT_COUNT> pixels{};
    std::optional<cv::Point2d> headTopPixel, leftToePixel, rightToePixel;
    double standingHeight = 0.0;
    std::optional<float> speed;
    /// Whether a planted foot fixed the distance on this frame.
    bool depthFromContact = false;
    /// Planted (still) on this frame: left ankle, left ball of foot, right
    /// ankle, right ball of foot.
    std::array<bool, 4> planted{};
    /// The shot had no calibrated camera: only the body's pose is known.
    /// `ground` and `speed` mean nothing and the overhead view stays empty.
    bool bodyOnly = false;
    std::optional<PosedModel> posed;  ///< same rig output as the measurements
    /// Native playback (--pose native): short marks across chosen bones, in
    /// the same axes as `body`, that turn with the bone's measured twist.
    std::vector<std::pair<hm::Vec3, hm::Vec3>> twistMarks;
    std::string handStatus;
    bool nativePose = false;
    std::string rigLabel;   ///< what drives the player, shown under it; empty: from the rig mode
    /// The ball and training cones found in the video (--ball), marked on it:
    /// a ring round the ball, a triangle over each cone.
    struct Mark {
        bool ball = true;
        cv::Point2d centre;   ///< full-size frame pixels; a cone's base centre
        double width = 0, height = 0;   ///< pixels (a ball's diameter is `width`)
        bool estimated = false;         ///< bridged across a short gap, not seen
    };
    std::vector<Mark> marks;
    std::string ballStatus;   ///< one line under the video, e.g. why the ball is not shown
};

constexpr int width = 1920, height = 1080;

cv::Mat render(const cv::Mat& video, int frame, double fps, const hm::pitch::CameraFrame& camera,
               const hm::pitch::PitchModel& pitch, const std::vector<Player>& players, int focus,
               const MotionHero* motion = nullptr, const PlayerModel* model = nullptr);

} // namespace preview
