#pragma once

// Rotation transfer between skeletons with different proportions (C4).
//
// A RigProfile describes one skeleton at rest: joint names, parents, where
// each joint sits, how each joint's own axes are oriented (its bind
// orientation), and which point each joint's bone aims at. It is checked
// before use: a tree with parents first, metres, a person-sized height, a
// right-handed rig whose left side really is on its left, and rest
// transforms that survive a round trip through local rotations.
//
// RotationTransfer moves a pose from a source skeleton (GEM-X's SOMA) onto a
// target skeleton (the player model). For each target joint it takes the
// source joint's turn away from its own rest pose and applies it to the
// target joint, after lining the two rest poses up bone by bone. Target
// positions then come from the target's own bone lengths, so a shorter or
// taller character keeps its proportions; links never stretch.
//
// In joint-local terms this is L_target = B_target A D A^-1, with
// D = B_source^-1 L_source the source joint's deviation from its bind,
// A the change of axes from the source joint's frame to the target joint's,
// and B_target the target's (aligned) bind rotation. The code works with
// the equivalent world form, G_target = Delta_source Q M, which needs no
// recursion: Delta_source = W_source B_source^T is the source joint's turn
// from rest in world axes, M takes the target rig's axes onto the source
// rig's axes, and Q is the smallest turn putting the target's rest bone
// along the source's rest bone. G_target turns the target's rest pose
// into the posed one and is exactly what linear blend skinning needs.

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <optional>
#include <string>
#include <vector>

namespace hm::skeleton {

/// The joints that fix a rig's body axes: up from the pelvis to the head,
/// left from the right hip to the left hip, forward along the feet.
struct BodyLandmarks {
    int pelvis = -1, head = -1;
    int leftHip = -1, rightHip = -1;
    int leftFoot = -1, rightFoot = -1, leftToe = -1, rightToe = -1;
};

struct RigProfile {
    std::vector<std::string> names;
    std::vector<int> parents;                          ///< -1 for the root; parents come first
    std::vector<Eigen::Vector3d> restPositions;        ///< metres, in the rig's own axes
    /// Each joint's own axes at rest, in the rig's axes (its bind
    /// orientation). Identity for rigs whose joints carry no orientation.
    std::vector<Eigen::Matrix3d> restOrientations;
    /// The point each joint's bone aims at, at rest: its main child or an
    /// end point such as the top of the head. Empty for a joint with no bone
    /// of its own; it then keeps its rest angle to its parent.
    std::vector<std::optional<Eigen::Vector3d>> restAim;
    BodyLandmarks landmarks;
    /// Optional: the name of the joint or end point each bone aims at, so
    /// two rigs can be linked by meaning (empty when unknown).
    std::vector<std::string> aimNames;

    int index(const std::string& name) const;          ///< -1 when absent

    /// Why this rig cannot be used, or empty. Checks the tree, sizes, finite
    /// values, proper rotations, non-zero bones, metres (1.0 to 2.6 m tall),
    /// handedness (left joints on the left of a right-handed body frame,
    /// toes forward) and that rest transforms survive a local round trip
    /// to 1 micrometre and 1e-9 rad.
    std::string problem() const;

    /// The body's axes in rig coordinates, as columns: forward, left, up.
    /// Right-handed. Requires a rig without problems.
    Eigen::Matrix3d bodyFrame() const;

    /// Pelvis height above the lowest foot or toe joint at rest, metres.
    double pelvisHeight() const;

    /// Each joint's rest rotation relative to its parent's axes.
    std::vector<Eigen::Matrix3d> restLocalRotations() const;
};

/// Why a set of skin weights cannot drive this many joints, or empty:
/// joint indices in range, weights finite and non-negative, and each
/// vertex's weights summing to 1 within 1e-4.
std::string skinWeightProblem(std::size_t jointCount, const std::vector<std::vector<int>>& joints,
                              const std::vector<std::vector<double>>& weights);

/// How one target joint is driven.
struct JointLink {
    int source = -1;          ///< source joint whose rotation it takes, or -1
    /// A twist bone with no source of its own (e.g. a forearm twist bone):
    /// it takes this share of the twist between its parent and `twistOf`.
    int twistOf = -1;
    double twistShare = 0.0;
    /// The source point the source bone aims at, for lining up rest poses.
    /// Defaults to the source joint's own aim.
    std::optional<Eigen::Vector3d> sourceAim;
    /// The source joint the bone aims at, when the source has extra joints
    /// in between (SOMA's two neck joints for one target neck). The posed
    /// bone is then swung, by the smallest turn, onto the posed source
    /// direction, so it points exactly at that joint; its twist is kept.
    /// Also sets the rest aim when sourceAim is empty.
    int sourceAimJoint = -1;
};

class RotationTransfer {
public:
    /// Throws std::invalid_argument naming the problem when either rig or
    /// the links are unusable.
    RotationTransfer(RigProfile source, RigProfile target, std::vector<JointLink> links);

    /// Target world rotations (target rest axes -> posed world axes) from the
    /// source joints' posed world orientations, in any world axes.
    std::vector<Eigen::Matrix3d> transfer(const std::vector<Eigen::Matrix3d>& sourceWorld) const;

    /// Target joint positions by forward kinematics from the root position,
    /// using the target's own rest offsets: every link keeps its length.
    std::vector<Eigen::Vector3d> positions(const std::vector<Eigen::Matrix3d>& world,
                                           const Eigen::Vector3d& root) const;

    /// Joint-local rotations relative to the target's bind orientations,
    /// as an engine would store them: B[p]^T G[p]^T G[j] B[j].
    std::vector<Eigen::Matrix3d> localRotations(const std::vector<Eigen::Matrix3d>& world) const;

    /// Target pelvis height over source pelvis height, both at rest. Scale
    /// the source root's height by this to keep the target's proportions.
    double heightRatio() const { return heightRatio_; }

    /// Target rig axes -> source rig axes.
    const Eigen::Matrix3d& axes() const { return axes_; }
    /// The rest alignment Q of each target joint, in source rig axes.
    const std::vector<Eigen::Matrix3d>& alignment() const { return align_; }
    const RigProfile& source() const { return source_; }
    const RigProfile& target() const { return target_; }

private:
    RigProfile source_, target_;
    std::vector<JointLink> links_;
    std::vector<Eigen::Matrix3d> align_;
    std::vector<Eigen::Vector3d> twistAxis_;   ///< rest axis of each twist bone, target axes
    Eigen::Matrix3d axes_;
    double heightRatio_ = 1.0;
};

} // namespace hm::skeleton
