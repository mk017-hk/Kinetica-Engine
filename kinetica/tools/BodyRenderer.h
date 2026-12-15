#pragma once

#include "Kinetica/pitch/GroundLifter.h"

#include <opencv2/core.hpp>

#include <array>
#include <optional>

namespace preview {

/// Colours of a player's kit, sampled from the broadcast frame.
struct Kit {
    cv::Vec3b shirt{150, 150, 150};
    cv::Vec3b shorts{120, 120, 120};
    cv::Vec3b socks{110, 110, 110};
    bool sampled = false;   ///< false when the frame gave too little to go on
};

/// Read a player's kit colours off the broadcast frame, from the regions the
/// 2D keypoints outline: shoulders-to-hips for the shirt, hips-to-knees for the
/// shorts, knees-to-ankles for the socks. Grass-coloured pixels are ignored so
/// the turf around a thin player does not tint the result. When a region is
/// unusable its colour stays a neutral grey and `sampled` says so.
Kit sampleKit(const cv::Mat& frame,
              const std::array<hm::Keypoint2D, hm::COCO_KEYPOINTS>& pixels);

/// An orthographic view of the body, in the same axes the skeleton panel uses
/// so the two panels can be read side by side.
struct BodyView {
    cv::Vec3d right{0.88, -0.475, 0.0};          ///< screen +x, in pitch axes
    cv::Vec3d up{0.1625, 0.301, 0.94};           ///< screen -y, in pitch axes
    double pixelsPerMetre = 164.0;
    cv::Point2d origin{252.0, 355.0};            ///< screen position of the local origin
    bool drawGround = true;
};

/// Ray-trace a shaded mannequin over the lifted joints into `panel`.
///
/// Every limb is a rounded segment between two measured joints; a limb is drawn
/// only when both its joints were placed with confidence, exactly the rule the
/// skeleton panel uses, so the body never shows a limb the pose model did not
/// see. The proportions of the segments (how thick a thigh is) are fixed
/// display choices, not measurements, and so is the boot, drawn straight down
/// from the ankle because COCO-17 has no toe point to give its direction.
///
/// The body is drawn in the lifter's own coordinates, relative to where the
/// player stands, so it inherits the lift's limits: positions and heights are
/// in real metres, and depth within the body is not measured.
void renderBody(cv::Mat& panel, const hm::pitch::GroundedPose& body, const Kit& kit,
                const BodyView& view = {});

/// A full skeleton from the 3D body model: Kinetica's 22 joints plus the end
/// points the model also gives (top of the head, tips of the toes), in pitch
/// metres relative to the point on the grass below the hips.
struct SkeletonBody {
    std::array<hm::Vec3, hm::JOINT_COUNT> joints{};
    std::optional<hm::Vec3> headTop, leftToeEnd, rightToeEnd;
};

/// The same shaded mannequin over a full skeleton. Every joint is placed by
/// the body model, so every limb is drawn, and the boots point along the
/// measured foot (ankle to toe) instead of straight down. Limb thickness is
/// still a display choice.
void renderBody(cv::Mat& panel, const SkeletonBody& body, const Kit& kit, const BodyView& view = {});

} // namespace preview
