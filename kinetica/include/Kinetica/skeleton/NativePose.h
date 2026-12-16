#pragma once

// Native SOMA rotations played back without guessing (C3).
//
// GEM-X describes a body with one axis-angle per joint, relative to SOMA's
// T-pose joint orientation O. This module turns those numbers into local and
// world joint transforms exactly as SOMA does, so twist about a bone (which
// joint positions alone cannot show) is kept.
//
// Conventions at this boundary:
//   - metres, radians, column vectors; world_child = world_parent * local_child
//   - quaternions are exchanged as {w, x, y, z}
//   - the public skeleton has a virtual Root (index 0, parent -1) above the
//     77 SOMA joints, so joint i of the motion file is public joint i + 1
//   - absolute local rotation L[j] = O[parent]^T * exp(aa[j]) * O[j]
//   - Hips takes the model's translation as its offset, once; Root stays at
//     the identity

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "Kinetica/skeleton/RigProfile.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace hm::skeleton {

/// The skeleton a native pose is played on: parents, rest orientations O and
/// rest offsets t (each joint's position in its parent's frame for this
/// body's shape). Index 0 is the virtual Root.
struct NativeRest {
    std::vector<int> parents;               ///< parents[0] == -1, parents[j] < j
    std::vector<Eigen::Matrix3d> orient;    ///< O, world orientation at T-pose
    std::vector<Eigen::Vector3d> offsets;   ///< t, metres in the parent's frame

    std::size_t size() const { return parents.size(); }
    /// Empty when usable, otherwise why not: sizes disagree, parents are not
    /// a tree listed parent-first, an orientation is not a proper rotation,
    /// Root is not the identity, or a value is not finite.
    std::string problem() const;
};

/// exp of a rotation vector (axis * angle, radians), with a series for tiny
/// angles so 1e-12 rad stays accurate.
Eigen::Quaterniond quaternionFromRotationVector(const Eigen::Vector3d& v);

std::array<double, 4> toWxyz(const Eigen::Quaterniond& q);
Eigen::Quaterniond fromWxyz(const std::array<double, 4>& wxyz);

/// Absolute local rotations for every public joint (Root first) from one
/// frame's global_orient (3) and body_pose (3 per joint after Hips).
/// Throws std::invalid_argument on the wrong number of values.
std::vector<Eigen::Quaterniond> nativeLocalRotations(const NativeRest& rest,
                                                     const std::array<double, 3>& globalOrient,
                                                     const double* bodyPose, std::size_t bodyPoseCount);

/// World transforms of every public joint. hipsTranslation replaces Hips'
/// rest offset; Root is placed at the identity.
std::vector<Eigen::Isometry3d> forwardKinematics(const NativeRest& rest,
                                                 const std::vector<Eigen::Quaterniond>& local,
                                                 const Eigen::Vector3d& hipsTranslation);

/// SOMA's rest skeleton as a RigProfile, for moving its rotations onto
/// another character (C4). `names` are the public joint names, virtual Root
/// first. Rest positions and orientations come from forward kinematics at
/// the zero pose; each bone aims at its first child with length.
RigProfile nativeRigProfile(const NativeRest& rest, const std::vector<std::string>& names);

/// Flip each joint's quaternion where needed so consecutive frames have a
/// non-negative dot product. q and -q are the same rotation; this only
/// stops interpolation and differences from taking the long way round.
/// frames[t][j]. Returns how many quaternions were flipped.
std::size_t keepQuaternionSignsContinuous(std::vector<std::vector<Eigen::Quaterniond>>& frames);

/// The same sign rule for rotations that arrive one frame at a time, such as
/// a rig posed frame by frame. It starts again whenever the frame numbers
/// are not consecutive or the joint count changes, so a new shot never
/// inherits the previous shot's signs.
class QuaternionTrack {
public:
    /// The frame's quaternions, each flipped to agree with the previous frame.
    std::vector<Eigen::Quaterniond> next(int frame, std::vector<Eigen::Quaterniond> rotations);
    std::size_t flips() const { return flips_; }
    /// Forget the previous frame, e.g. at a camera cut.
    void reset() { last_.reset(); previous_.clear(); }

private:
    std::optional<int> last_;
    std::vector<Eigen::Quaterniond> previous_;
    std::size_t flips_ = 0;
};

/// The signed angle (radians, -pi..pi) of q's rotation about a unit axis:
/// the twist part of a swing-twist split q = swing * twist.
double twistAngle(const Eigen::Quaterniond& q, const Eigen::Vector3d& axis);

/// A rigid motion found by fitting one set of points onto another.
struct RigidFit {
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    double maxResidual = 0.0;   ///< metres, worst point after the fit
};

/// The proper rotation and translation taking `from` onto `to` (Kabsch, no
/// mirroring, no scale). Nothing when there are fewer than three points,
/// sizes differ or the points are collinear.
std::optional<RigidFit> fitRigid(const std::vector<Eigen::Vector3d>& from,
                                 const std::vector<Eigen::Vector3d>& to);

/// Heading of a body about `up`, radians, measured from `reference` towards
/// up x reference. `forward` is the body's facing direction in the same axes.
/// Nothing when forward is (nearly) parallel to up.
std::optional<double> headingAbout(const Eigen::Vector3d& forward, const Eigen::Vector3d& up,
                                   const Eigen::Vector3d& reference);

} // namespace hm::skeleton
