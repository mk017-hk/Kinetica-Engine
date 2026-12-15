#pragma once

#include "BodyRenderer.h"

#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace preview {

/// Where a character's joints should go, in pitch metres relative to the
/// point on the grass below the player (x along the pitch, y across, z up).
/// Joints the footage did not give are empty; the character then keeps that
/// bone at its rest angle to its parent bone.
struct PoseTargets {
    std::array<std::optional<cv::Vec3d>, hm::JOINT_COUNT> joints{};
    std::optional<cv::Vec3d> headTop, leftToeEnd, rightToeEnd;
    /// Bones to draw. A bone the pose model did not see is left out, the same
    /// rule the capsule body and the skeleton panel follow.
    std::array<bool, hm::JOINT_COUNT> shown{};
};

/// Every joint of the 3D body model, all drawn.
PoseTargets poseTargets(const SkeletonBody& body);

/// The COCO-17 joints of the 2D-only lift. Spine, neck and head positions are
/// not measured there; they follow the line from the hips to the shoulders.
/// The feet keep their rest angle to the shins, because COCO-17 has no toe
/// point. Empty when both shoulders and both hips were not seen, since then
/// there is nothing to hang the body on.
std::optional<PoseTargets> poseTargets(const hm::pitch::GroundedPose& body);

/// A character posed: every vertex in pitch metres relative to the ground
/// point, and which triangles are drawn.
struct PosedModel {
    std::vector<cv::Vec3f> positions, normals;
    std::vector<std::uint8_t> drawn;                   ///< one per triangle
    std::array<cv::Vec3d, hm::JOINT_COUNT> joints{};   ///< where each joint ended up
    /// Where the chains end: top of the head, hands, toes (in that order:
    /// HeadTop, LeftHandEnd, RightHandEnd, LeftToeEnd, RightToeEnd).
    std::array<cv::Vec3d, 5> ends{};
    std::array<bool, hm::JOINT_COUNT> shown{};         ///< as in the targets
};

/// A textured character with Kinetica's 22-joint skeleton, read from a .glb
/// that tools/rig_player_model.py wrote (or any glTF 2.0 binary whose skin
/// names its joints with Kinetica's joint names), drawn in the body panel in
/// place of the capsule mannequin.
///
/// Only the pose comes from the footage. The body shape, face, kit and boots
/// are the model's own, so they are not a measurement of the player.
class PlayerModel {
public:
    /// Throws std::runtime_error, saying why, when the file cannot be used.
    explicit PlayerModel(const std::string& path);
    ~PlayerModel();
    PlayerModel(const PlayerModel&) = delete;
    PlayerModel& operator=(const PlayerModel&) = delete;

    /// Turn every bone to point where the targets say and stretch it to the
    /// measured length, so each joint lands exactly on its target. A bone's
    /// twist (which no joint position gives) is the smallest turn from its
    /// parent's, except that elbows and knees bend about their natural hinge.
    PosedModel pose(const PoseTargets& targets) const;

    /// Draw a posed character over the grass, with the same view, light and
    /// 0.5 m floor grid as the capsule body. Safe to call from any thread.
    void draw(cv::Mat& panel, const PosedModel& posed, const BodyView& view) const;

    /// The skeleton at rest, in the model's own axes: metres, Y up, facing +Z.
    const std::array<cv::Vec3d, hm::JOINT_COUNT>& restJoints() const;
    /// The mesh at rest, in the same axes.
    const std::vector<cv::Vec3f>& restPositions() const;
    double height() const;          ///< sole to top of head at rest, metres
    std::size_t triangleCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace preview
