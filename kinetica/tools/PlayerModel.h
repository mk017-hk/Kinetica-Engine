#pragma once

#include "BodyRenderer.h"
#include "Kinetica/skeleton/RigProfile.h"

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

/// A target skeleton in metres. Joint order and parents are from Types.h.
/// The five optional endpoints are head, left/right hands and left/right toes.
struct RestRig {
    std::array<cv::Vec3d, hm::JOINT_COUNT> joints{};
    std::array<std::optional<cv::Vec3d>, 5> ends{};
};

struct RigPose {
    std::array<cv::Vec3d, hm::JOINT_COUNT> joints{};
    std::array<cv::Matx33d, hm::JOINT_COUNT> rotations{};  ///< model to pitch
    std::array<cv::Vec3d, 5> ends{};  ///< absent endpoints stay at their parent
};

enum class RigMode { Fixed, Constrained };

/// How a vertex follows the joints it is weighted to.
/// Linear: average the joints' transforms (fast, but blended areas such as
/// hips and shoulders pinch and stretch when the joints turn far apart).
/// DualQuaternion: blend the turns themselves (Kavan et al. 2007), which keeps
/// blended areas from collapsing. It needs rigid joint transforms; a vertex
/// that follows a joint with any scale falls back to Linear.
enum class Skinning { Linear, DualQuaternion };

/// Transfer source directions to a different character using rigid transforms.
/// Preserve the source root. No floor snapping or camera-space edits.
RigPose retarget(const RestRig& rig, const PoseTargets& targets, RigMode mode = RigMode::Constrained);

/// A character posed: every vertex in pitch metres relative to the ground
/// point, and which triangles are drawn.
/// A ball or a training cone standing on the floor next to the player.
struct SceneProp {
    enum class Kind { Ball, Cone } kind = Kind::Ball;
    cv::Vec3d at;          ///< ball: centre; cone: centre of its base
    double radius = 0.11;  ///< ball radius, or the cone's base radius
    double height = 0.0;   ///< cone only: base to tip
    cv::Vec3d colour{1, 1, 1};   ///< BGR 0..1, like the panel (cones keep the colour seen in the video)
};

struct PosedModel {
    std::vector<cv::Vec3f> positions, normals;
    std::vector<std::uint8_t> drawn;                   ///< one per triangle
    std::array<cv::Vec3d, hm::JOINT_COUNT> joints{};   ///< where each joint ended up
    /// Where the chains end: top of the head, hands, toes (in that order:
    /// HeadTop, LeftHandEnd, RightHandEnd, LeftToeEnd, RightToeEnd).
    std::array<cv::Vec3d, 5> ends{};
    std::array<bool, hm::JOINT_COUNT> shown{};         ///< as in the targets
    /// Each bone's rotation from the model's rest axes to the posed axes.
    std::array<cv::Matx33d, hm::JOINT_COUNT> rotations{};
    /// Skinning's edge stretch |l / l_rest - 1| before the display mesh is
    /// relaxed: median, 95th percentile, worst.
    std::array<float, 3> stretch{};
    std::array<float, 2> edgeRatio{1.f, 1.f};  ///< minimum and maximum posed/rest lengths
    std::optional<std::array<float, 3>> beforeFit;   ///< uncorrected dual-quaternion strain
    int stretchJoint = -1;   ///< the joint the worst-stretched edge mostly follows
    /// For skin shared between joints (no joint over 90 %) at least 1 cm from
    /// its main bone: distance from that bone posed / at rest. 1 keeps its
    /// thickness, below 1 is pinched. Median, 5th percentile, smallest; all 1
    /// when no such skin exists.
    std::array<float, 3> thickness{1.f, 1.f, 1.f};
    std::vector<cv::Vec3d> detailJoints;  ///< Preview-only helper and phalanx centres.
    /// Every skin joint (the 22 body joints, then the twist and finger bones,
    /// in skinJointNames() order): its rotation from rest axes to posed axes
    /// and where it is. Used by the game export.
    std::vector<cv::Matx33d> skinRotations;
    std::vector<cv::Vec3d> skinPositions;
    Skinning skinning = Skinning::Linear;              ///< how the skin followed the joints
    /// Objects drawn with the player, in the same axes (preview only).
    std::vector<SceneProp> props;
};


/// Two points on the sole of each boot, at rest in the model's own axes: the
/// back of the heel (it follows the Foot joint) and the front of the toe (it
/// follows the ToeBase joint), both at the height of the sole. Used to plant
/// the boots (C6).
struct BootMarkers {
    struct Boot {
        cv::Vec3d heel, toe;
    };
    Boot left, right;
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
    explicit PlayerModel(const std::string& path, RigMode mode = RigMode::Constrained,
                         Skinning skinning = Skinning::Linear);
    RigMode mode() const { return mode_; }
    Skinning skinning() const { return skinning_; }
    ~PlayerModel();
    PlayerModel(const PlayerModel&) = delete;
    PlayerModel& operator=(const PlayerModel&) = delete;

    /// Keep this character's dimensions. Joint positions can differ from the
    /// source, especially at hands and feet. Limb twist is estimated.
    PosedModel pose(const PoseTargets& targets) const;

    /// Pose by rotations alone, bypassing the position fit: each joint's
    /// turn from the model's rest axes to pitch axes, and where the hips go.
    /// Every bone keeps this character's length. Used for native rotations
    /// moved across with hm::skeleton::RotationTransfer (C4).
    PosedModel poseRotations(const std::array<cv::Matx33d, hm::JOINT_COUNT>& rotations, const cv::Vec3d& hips,
                             const std::array<bool, hm::JOINT_COUNT>& shown,
             const std::vector<cv::Matx33d>& detail = {}) const;

    /// The soles of the boots, from the skin weighted to each foot and toe:
    /// the lowest of that skin, then its rearmost and frontmost parts.
    /// Throws std::runtime_error when a boot has no skin of its own.
    BootMarkers bootMarkers() const;

    /// The rest skeleton as a RigProfile, in the model's own axes, with the
    /// end points (head top, hand and toe ends) as the bones' aims.
    hm::skeleton::RigProfile rigProfile(bool includeHands = true) const;

    /// Draw a posed character over the grass, with the same view, light and
    /// 0.5 m floor grid as the capsule body. Safe to call from any thread.
    void draw(cv::Mat& panel, const PosedModel& posed, const BodyView& view) const;

    /// The skeleton at rest, in the model's own axes: metres, Y up, facing +Z.
    const std::array<cv::Vec3d, hm::JOINT_COUNT>& restJoints() const;
    /// The mesh at rest, in the same axes.
    const std::vector<cv::Vec3f>& restPositions() const;
    double height() const;          ///< sole to top of head at rest, metres
    /// Names and parents (index into the same list, -1 for the hips) of every
    /// skin joint, in the order PosedModel::skinRotations uses.
    std::vector<std::string> skinJointNames() const;
    std::vector<int> skinJointParents() const;
    std::size_t triangleCount() const;

private:
    PosedModel skin(const RigPose& pose, const std::array<bool, hm::JOINT_COUNT>& shown,
             const std::vector<cv::Matx33d>& detail = {}) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    RigMode mode_;
    Skinning skinning_;
};

} // namespace preview
