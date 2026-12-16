#pragma once

// Whole-body constraints (C5).
//
// C4 turns each of the character's bones the way the matching GEM-X bone
// turned. Because the character's limbs are not GEM-X's lengths, its hands
// and feet then land a few centimetres from where GEM-X (and the picture)
// put them, and nothing stops a bad frame from bending a knee backwards.
// BodySolver nudges the whole pose at once to fix both, while staying as
// close as it can to the native rotations:
//
//   - pull chosen joints towards 3D targets: GEM-X's joints scaled to the
//     character's size. Feet and toes pull hardest (where a boot meets the
//     grass matters most); hands, elbows, knees and head gently, so a
//     longer or shorter limb is not bent out of shape to match GEM-X's;
//   - optionally pull the same joints towards the 2D points seen in the
//     picture, through the camera, weighted by the detector's confidence;
//   - penalise turning any joint away from its native rotation (stiffer for
//     the spine and collarbones than for the limbs) and moving the pelvis;
//   - keep joints inside anatomical limits: swing and twist in each joint's
//     rest frame, and for knees and elbows signed bend, sideways bend and
//     twist, with a soft range and a much stiffer hard bound;
//   - optionally keep the corrections close to the previous frame's.
//
// The unknowns are the pelvis translation and one small turn per joint,
// in the joint's own rest axes: G'_j = G'_parent (G_parent^T G_j) exp(d_j).
// They are found by damped least squares (Levenberg-Marquardt) with a
// numerical Jacobian. Every step is clamped; a step that is not finite or
// does not lower the total cost is rejected and the last accepted pose kept;
// iterations are capped. Each term is reported before and after.
//
// Units: metres, radians. A weight converts its term to metres: a stiffness
// of 0.05 m/rad means a 1 rad turn costs as much as 5 cm of target error.

#include "Kinetica/skeleton/RigProfile.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace hm::skeleton {

/// Limits for one joint, in degrees. A range is {soft, hard}: inside soft
/// there is no cost; between soft and hard a gentle cost; past hard a steep
/// one. Disabled when kind is None.
struct JointLimit {
    enum class Kind { None, SwingTwist, Hinge };
    Kind kind = Kind::None;
    /// SwingTwist: the most the bone may swing from its rest direction.
    std::array<double, 2> swing{180, 180};
    /// Both kinds: twist about the joint's own bone, symmetric (+/-).
    std::array<double, 2> twist{180, 180};
    /// Hinge (knee, elbow): bend of this bone against its parent's bone,
    /// positive towards bendDirection. {low, high} for soft and hard.
    std::array<double, 2> bendSoft{-180, 180}, bendHard{-180, 180};
    /// Hinge: bend out of the hinge plane, symmetric (+/-).
    std::array<double, 2> sideways{90, 90};
    /// Hinge: rig-axes direction the bone moves towards as it bends from
    /// straight (forward for an elbow, backward for a knee).
    Eigen::Vector3d bendDirection = Eigen::Vector3d::Zero();
};

/// Kinetica's default limits for a rig with Kinetica's 22 joint names, set
/// from anatomy and checked against GEM-X's motion on the test clips. The
/// elbow's sideways bound is loose (45 soft, 65 hard degrees) because the
/// rest roll of an arbitrary rig's upper arm tilts the hinge plane. Joints
/// with other names get none.
std::vector<JointLimit> defaultLimits(const RigProfile& rig);

/// A camera seen from the solver's space: camera point = linear * p + offset,
/// pixel = focal * (x / z, y / z) + principal. `scale` turns metres in camera
/// space back into the solver's metres (e.g. the character's size over the
/// body model's) so pixel errors weigh like 3D errors.
struct SolverCamera {
    Eigen::Matrix3d linear = Eigen::Matrix3d::Identity();
    Eigen::Vector3d offset = Eigen::Vector3d::Zero();
    double focal = 1000;
    Eigen::Vector2d principal = Eigen::Vector2d::Zero();
    double scale = 1.0;
};

/// A point fixed to one bone (given at rest, in the rig's axes) and where it
/// must go, with a weight from 0 to 1.
struct PointTarget {
    int joint = -1;
    Eigen::Vector3d rest = Eigen::Vector3d::Zero();
    Eigen::Vector3d target = Eigen::Vector3d::Zero();
    double weight = 1;
};

/// A 2D point seen in the picture for one joint, with the detector's score.
struct Observation {
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    double score = 0;
};

struct SolverSettings {
    std::vector<double> targetWeight;     ///< per joint, 3D targets; empty = defaults
    std::vector<double> imageWeight;      ///< per joint, 2D observations; empty = defaults
    std::vector<double> stiffness;        ///< per joint, m/rad; empty = defaults
    double pelvisWeight = 2.0;            ///< per metre the pelvis moves
    double softLimitWeight = 0.3;         ///< m/rad past a soft bound
    double hardLimitWeight = 20.0;        ///< m/rad past a hard bound
    /// Target and picture errors grow like a distance up to about this many
    /// metres, then more slowly (pseudo-Huber), so one bad point cannot drag
    /// the body: its pull is at most about this much.
    double robustScale = 0.05;
    double temporalWeight = 0.1;          ///< m/rad of change in a joint's correction from the previous frame
    double temporalPelvisWeight = 2.0;    ///< per metre of change in the pelvis correction
    double minScore = 0.5;                ///< observations below this are ignored
    int maxIterations = 30;
    double maxTurnStep = 0.15;            ///< rad per joint per step
    double maxPelvisStep = 0.03;          ///< m per step
    double contactWeight = 3.0;           ///< planted boot points (C6), times each point's own weight
};

/// Kinetica's defaults for a rig with Kinetica's joint names: targets and
/// image points on ankles and toes (1), wrists (0.3), head, elbows and
/// knees (0.2);
/// stiffness 0.5 m/rad for the pelvis turn and spine (the torso holds
/// still while a limb reaches), 0.3 collarbones, 0.1 neck and head, 0.05
/// for the limbs.
SolverSettings defaultSettings(const RigProfile& rig);

/// One frame to solve. `world` and `root` are C4's pose: each joint's turn
/// from the rig's rest axes, and where the root joint goes.
struct SolveInput {
    std::vector<Eigen::Matrix3d> world;
    Eigen::Vector3d root = Eigen::Vector3d::Zero();
    std::vector<std::optional<Eigen::Vector3d>> targets;       ///< per joint, or empty
    std::optional<SolverCamera> camera;
    std::vector<std::optional<Observation>> observations;      ///< per joint, or empty
    /// Points fixed to a bone that must stay put, such as a planted heel
    /// (C6). Not robust: they are trusted, unlike the targets.
    std::vector<PointTarget> points;
    /// The previous frame's corrections, for continuity. Leave empty at a
    /// cut or after a gap.
    std::optional<std::vector<Eigen::Vector3d>> previousTurns;
    std::optional<Eigen::Vector3d> previousPelvisShift;
};

/// The cost of each term (sum of squared residuals, metres^2).
struct SolverTerms {
    double targets = 0, image = 0, deviation = 0, pelvis = 0, limits = 0, temporal = 0, contact = 0;
    double total() const { return targets + image + deviation + pelvis + limits + temporal + contact; }
};

/// A limit a pose goes past.
struct LimitExcess {
    int joint = -1;
    std::string what;        ///< "swing", "twist", "bend", "sideways"
    double degrees = 0;      ///< the value
    double past = 0;         ///< degrees past the bound
    bool hard = false;       ///< past the hard bound, not only the soft one
};

struct SolveResult {
    std::vector<Eigen::Matrix3d> world;          ///< corrected turns
    Eigen::Vector3d root = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> positions;      ///< joints after the correction
    std::vector<Eigen::Vector3d> turns;          ///< d_j, rad, in each joint's rest axes
    Eigen::Vector3d pelvisShift = Eigen::Vector3d::Zero();
    SolverTerms before, after;
    std::vector<LimitExcess> limitsBefore, limitsAfter;   ///< soft excesses and worse
    int iterations = 0, accepted = 0, rejected = 0;
    std::string stop;                            ///< why the solver stopped
    /// Largest distance any joint moved, metres, and the joint.
    double largestMove = 0;
    int largestMoveJoint = -1;
};

class BodySolver {
public:
    /// Throws std::invalid_argument when the rig has a problem or the
    /// limits or settings do not have one entry per joint.
    BodySolver(RigProfile rig, std::vector<JointLimit> limits, SolverSettings settings);

    /// Solve one frame. Throws std::invalid_argument when the input does not
    /// fit the rig (sizes, proper rotations, finite values).
    SolveResult solve(const SolveInput& input) const;

    /// Joint positions for turns `world` and root position, by the rig's own
    /// rest offsets.
    std::vector<Eigen::Vector3d> positions(const std::vector<Eigen::Matrix3d>& world, const Eigen::Vector3d& root) const;

    /// The limits a pose goes past (soft or hard).
    std::vector<LimitExcess> limitExcess(const std::vector<Eigen::Matrix3d>& world) const;

    const RigProfile& rig() const { return rig_; }
    const SolverSettings& settings() const { return settings_; }

private:
    struct Evaluation;
    Evaluation evaluate(const SolveInput& input, const Eigen::VectorXd& x, bool withLimitList) const;
    std::vector<Eigen::Matrix3d> apply(const SolveInput& input, const Eigen::VectorXd& x) const;

    RigProfile rig_;
    std::vector<JointLimit> limits_;
    SolverSettings settings_;
    std::vector<Eigen::Vector3d> bone_;   ///< each joint's rest bone (aim - joint), rig axes; zero if none
};

} // namespace hm::skeleton
