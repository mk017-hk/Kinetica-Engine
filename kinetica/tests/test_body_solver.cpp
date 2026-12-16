// Tests for BodySolver (C5): whole-body constraints on top of the native
// rotation transfer. The fixture is a Kinetica 22-joint humanoid in glTF
// axes (y up, facing +z, left on +x) with arms in an A-pose.

#include "Kinetica/skeleton/BodySolver.h"
#include "Kinetica/skeleton/NativePose.h"

#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <random>

using namespace hm::skeleton;
using Eigen::Matrix3d;
using Eigen::Vector3d;

namespace {

constexpr double kDeg = M_PI / 180.0;

RigProfile kineticaRig() {
    RigProfile r;
    std::map<std::string, int> at;
    // Body axes (forward, left, up) -> glTF axes.
    Matrix3d axes;
    axes.col(0) = Vector3d(0, 0, 1);
    axes.col(1) = Vector3d(1, 0, 0);
    axes.col(2) = Vector3d(0, 1, 0);
    auto add = [&](const std::string& name, const std::string& parent, Vector3d body, Vector3d aim) {
        at[name] = static_cast<int>(r.names.size());
        r.names.push_back(name);
        r.parents.push_back(parent.empty() ? -1 : at.at(parent));
        r.restPositions.push_back(axes * body);
        r.restAim.emplace_back(axes * aim);
        r.restOrientations.push_back(Matrix3d::Identity());
        r.aimNames.emplace_back();
    };
    const double h = 0.96;
    add("Hips", "", {0, 0, h}, {0, 0, h + 0.1});
    add("Spine", "Hips", {0, 0, h + 0.1}, {0, 0, h + 0.22});
    add("Spine1", "Spine", {0, 0, h + 0.22}, {0, 0, h + 0.34});
    add("Spine2", "Spine1", {0, 0, h + 0.34}, {0, 0, h + 0.5});
    add("Neck", "Spine2", {0, 0, h + 0.5}, {0, 0, h + 0.6});
    add("Head", "Neck", {0, 0, h + 0.6}, {0, 0, h + 0.82});
    for (const char* side : {"Left", "Right"}) {
        const double s = std::string(side) == "Left" ? 1.0 : -1.0;
        const std::string n = side;
        const Vector3d dir = Vector3d(0, s, -1).normalized();   // A-pose, 45 degrees down
        const Vector3d shoulder(0, s * 0.05, h + 0.46), arm(0, s * 0.18, h + 0.46);
        const Vector3d elbow = arm + 0.3 * dir, wrist = elbow + 0.27 * dir;
        add(n + "Shoulder", "Spine2", shoulder, arm);
        add(n + "Arm", n + "Shoulder", arm, elbow);
        add(n + "ForeArm", n + "Arm", elbow, wrist);
        add(n + "Hand", n + "ForeArm", wrist, wrist + 0.08 * dir);
    }
    for (const char* side : {"Left", "Right"}) {
        const double s = std::string(side) == "Left" ? 1.0 : -1.0;
        const std::string n = side;
        const Vector3d hip(0, s * 0.1, h), knee(0, s * 0.1, h - 0.45), ankle(0, s * 0.1, 0.08);
        const Vector3d toe = ankle + Vector3d(0.12, 0, -0.06);
        add(n + "UpLeg", "Hips", hip, knee);
        add(n + "Leg", n + "UpLeg", knee, ankle);
        add(n + "Foot", n + "Leg", ankle, toe);
        add(n + "ToeBase", n + "Foot", toe, toe + Vector3d(0.06, 0, 0));
    }
    r.landmarks = {at["Hips"], at["Head"], at["LeftUpLeg"], at["RightUpLeg"],
                   at["LeftFoot"], at["RightFoot"], at["LeftToeBase"], at["RightToeBase"]};
    return r;
}

BodySolver solver(const RigProfile& rig, SolverSettings s = {}) { return BodySolver(rig, defaultLimits(rig), s); }

/// Every joint at rest: world turns all identity.
SolveInput restInput(const RigProfile& rig) {
    SolveInput in;
    in.world.assign(rig.names.size(), Matrix3d::Identity());
    in.root = rig.restPositions[0];
    return in;
}

/// Turn joint j (and everything below it) by `turn` in rig axes, in place.
void turnJoint(const RigProfile& rig, std::vector<Matrix3d>& world, int j, const Matrix3d& turn) {
    std::vector<bool> below(rig.names.size(), false);
    below[static_cast<std::size_t>(j)] = true;
    for (std::size_t k = 0; k < rig.names.size(); ++k)
        if (rig.parents[k] >= 0 && below[static_cast<std::size_t>(rig.parents[k])]) below[k] = true;
    for (std::size_t k = 0; k < rig.names.size(); ++k)
        if (below[k]) world[k] = turn * world[k];
}

/// Bend a knee or elbow by `degrees` about its hinge axis (positive = the
/// natural way) with the turn centred on the joint.
void bend(const RigProfile& rig, std::vector<Matrix3d>& world, const std::string& joint, double degrees) {
    const int j = rig.index(joint);
    const auto limits = defaultLimits(rig);
    const auto& l = limits[static_cast<std::size_t>(j)];
    const int p = rig.parents[static_cast<std::size_t>(j)];
    const Vector3d u = (*rig.restAim[static_cast<std::size_t>(p)] - rig.restPositions[static_cast<std::size_t>(p)]).normalized();
    const Vector3d axis = world[static_cast<std::size_t>(p)] * u.cross(l.bendDirection).normalized();
    turnJoint(rig, world, j, Eigen::AngleAxisd(degrees * kDeg, axis).toRotationMatrix());
}

std::vector<std::optional<Vector3d>> targetsAt(const BodySolver& s, const SolveInput& in) {
    const auto p = s.positions(in.world, in.root);
    std::vector<std::optional<Vector3d>> t(p.size());
    for (std::size_t j = 0; j < p.size(); ++j) t[j] = p[j];
    return t;
}

double bendOf(const BodySolver& s, const std::vector<Matrix3d>& world, const std::string& joint) {
    const auto& rig = s.rig();
    const int j = rig.index(joint);
    const int p = rig.parents[static_cast<std::size_t>(j)];
    const auto limits = defaultLimits(rig);
    const Vector3d u = (*rig.restAim[static_cast<std::size_t>(p)] - rig.restPositions[static_cast<std::size_t>(p)]).normalized();
    const Vector3d b = (*rig.restAim[static_cast<std::size_t>(j)] - rig.restPositions[static_cast<std::size_t>(j)]).normalized();
    const Vector3d v = world[static_cast<std::size_t>(p)].transpose() * world[static_cast<std::size_t>(j)] * b;
    const Vector3d axis = u.cross(limits[static_cast<std::size_t>(j)].bendDirection).normalized();
    return std::atan2(u.cross(v).dot(axis), u.dot(v)) / kDeg;
}

} // namespace

TEST(BodySolver, PoseThatMeetsItsTargetsIsLeftAlone) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    bend(rig, in.world, "LeftLeg", 40);
    bend(rig, in.world, "RightForeArm", 70);
    in.targets = targetsAt(s, in);
    const auto r = s.solve(in);
    EXPECT_LT(r.largestMove, 1e-6);
    EXPECT_LT(r.after.total(), 1e-12);
    EXPECT_TRUE(r.limitsBefore.empty());
    for (const auto& t : r.turns) EXPECT_LT(t.norm(), 1e-6);
}

TEST(BodySolver, ShorterSourceArmPullsTheWristInByBendingTheElbow) {
    // The source's arm is 4 cm shorter: its wrist target sits 4 cm nearer
    // the shoulder. Shortening a nearly straight arm takes a big elbow turn,
    // so the solver goes most of the way, by bending the elbow the natural
    // way, and leaves the rest of the body alone.
    const auto rig = kineticaRig();
    auto settings = defaultSettings(rig);
    settings.targetWeight[static_cast<std::size_t>(rig.index("LeftHand"))] = 1.0;   // a hand that must reach
    const auto s = solver(rig, settings);
    auto in = restInput(rig);
    bend(rig, in.world, "LeftForeArm", 30);
    in.targets = targetsAt(s, in);
    const int hand = rig.index("LeftHand"), arm = rig.index("LeftArm");
    const Vector3d towards = (*in.targets[static_cast<std::size_t>(arm)] - *in.targets[static_cast<std::size_t>(hand)]).normalized();
    *in.targets[static_cast<std::size_t>(hand)] += 0.04 * towards;
    const auto r = s.solve(in);
    EXPECT_LT((r.positions[static_cast<std::size_t>(hand)] - *in.targets[static_cast<std::size_t>(hand)]).norm(), 0.02);
    EXPECT_GT(bendOf(s, r.world, "LeftForeArm"), 30.0);
    for (const char* other : {"LeftFoot", "RightFoot", "RightHand", "Head"})
        EXPECT_LT((r.positions[static_cast<std::size_t>(rig.index(other))] - *in.targets[static_cast<std::size_t>(rig.index(other))]).norm(),
                  std::string(other).find("Foot") != std::string::npos ? 0.005 : 0.015)
            << other;
    EXPECT_LT(r.after.total(), r.before.total());
    for (const auto& e : r.limitsAfter) ADD_FAILURE() << rig.names[static_cast<std::size_t>(e.joint)] << " " << e.what << " " << e.degrees;
    // With the default, gentler hand weight it goes less far.
    const auto gentle = solver(rig).solve(in);
    EXPECT_GT((gentle.positions[static_cast<std::size_t>(hand)] - *in.targets[static_cast<std::size_t>(hand)]).norm(),
              (r.positions[static_cast<std::size_t>(hand)] - *in.targets[static_cast<std::size_t>(hand)]).norm());
}

TEST(BodySolver, KneeBentBackwardsIsBroughtInsideItsLimit) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    bend(rig, in.world, "LeftLeg", -30);   // hyperextended by 30 degrees
    ASSERT_NEAR(bendOf(s, in.world, "LeftLeg"), -30.0, 1e-6);
    const auto r = s.solve(in);
    bool hardBefore = false;
    for (const auto& e : r.limitsBefore) hardBefore |= e.joint == rig.index("LeftLeg") && e.what == "bend" && e.hard;
    EXPECT_TRUE(hardBefore);
    EXPECT_GT(bendOf(s, r.world, "LeftLeg"), -10.5);   // inside the hard bound
    for (const auto& e : r.limitsAfter) EXPECT_FALSE(e.hard) << rig.names[static_cast<std::size_t>(e.joint)] << " " << e.what;
}

TEST(BodySolver, CrouchWithinLimitsCostsNothing) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    for (const char* knee : {"LeftLeg", "RightLeg"}) bend(rig, in.world, knee, 110);
    in.targets = targetsAt(s, in);
    const auto r = s.solve(in);
    EXPECT_TRUE(r.limitsBefore.empty());
    EXPECT_LT(r.largestMove, 1e-6);
}

TEST(BodySolver, LoweredPelvisBendsBothKneesForwardToKeepFeetPlanted) {
    // A planted pivot: the feet must stay where they are while the pelvis
    // drops 8 cm. The knees can only reach by bending the natural way.
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    for (const char* knee : {"LeftLeg", "RightLeg"}) bend(rig, in.world, knee, 10);
    in.targets = targetsAt(s, in);
    std::vector<std::optional<Vector3d>> feet(rig.names.size());
    for (const char* f : {"LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"})
        feet[static_cast<std::size_t>(rig.index(f))] = in.targets[static_cast<std::size_t>(rig.index(f))];
    in.targets = feet;
    in.root.y() -= 0.08;
    SolverSettings settings;
    settings.pelvisWeight = 20;   // the pelvis height is trusted
    const auto r = solver(rig, settings).solve(in);
    for (const char* f : {"LeftFoot", "RightFoot"})
        EXPECT_LT((r.positions[static_cast<std::size_t>(rig.index(f))] - *feet[static_cast<std::size_t>(rig.index(f))]).norm(), 0.01) << f;
    EXPECT_GT(bendOf(s, r.world, "LeftLeg"), 20.0);
    EXPECT_GT(bendOf(s, r.world, "RightLeg"), 20.0);
    EXPECT_LT(r.pelvisShift.norm(), 0.01);
}

TEST(BodySolver, UnreachableTargetEndsWithAStraightArmNotABackwardOne) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    in.targets.assign(rig.names.size(), std::nullopt);
    const int hand = rig.index("LeftHand");
    in.targets[static_cast<std::size_t>(hand)] = rig.restPositions[static_cast<std::size_t>(hand)] + Vector3d(2.0, 0, 0);
    const auto r = s.solve(in);
    for (const auto& w : r.world) EXPECT_TRUE(w.allFinite());
    EXPECT_LE(r.after.total(), r.before.total());
    EXPECT_GT(bendOf(s, r.world, "LeftForeArm"), -15.5);
    for (const auto& e : r.limitsAfter) EXPECT_FALSE(e.hard) << rig.names[static_cast<std::size_t>(e.joint)] << " " << e.what;
}

TEST(BodySolver, LowScoreAndMissingObservationsChangeNothing) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    bend(rig, in.world, "RightLeg", 50);
    in.targets = targetsAt(s, in);
    *in.targets[static_cast<std::size_t>(rig.index("RightFoot"))] += Vector3d(0.03, 0, 0);
    const auto plain = s.solve(in);
    in.camera = SolverCamera{};
    in.camera->offset = Vector3d(0, -1, 5);
    in.observations.assign(rig.names.size(), std::nullopt);
    in.observations[static_cast<std::size_t>(rig.index("RightFoot"))] = Observation{{900, 100}, 0.2};   // below minScore
    const auto withWeak = s.solve(in);
    for (std::size_t j = 0; j < rig.names.size(); ++j)
        EXPECT_LT((plain.positions[j] - withWeak.positions[j]).norm(), 1e-12);
}

TEST(BodySolver, PicturePointPullsTheWristAcrossTheImage) {
    // A camera 4 m in front of the body looking back at it. The wrist was
    // seen 25 px to one side of where the pose draws it, with no 3D target.
    const auto rig = kineticaRig();
    auto settings = defaultSettings(rig);
    settings.imageWeight[static_cast<std::size_t>(rig.index("RightHand"))] = 1.0;
    const auto s = solver(rig, settings);
    auto in = restInput(rig);
    SolverCamera cam;
    // camera x = -rig x (looking along -z), y = -rig y (image down), z = 4 - rig z.
    cam.linear << -1, 0, 0, 0, -1, 0, 0, 0, -1;
    cam.offset = Vector3d(0, 1.0, 4.0);
    cam.focal = 1500;
    cam.principal = Eigen::Vector2d(960, 540);
    in.camera = cam;
    const int hand = rig.index("RightHand");
    const auto p = s.positions(in.world, in.root);
    const Vector3d q = cam.linear * p[static_cast<std::size_t>(hand)] + cam.offset;
    const Eigen::Vector2d drawn = cam.focal * q.head<2>() / q.z() + cam.principal;
    in.observations.assign(rig.names.size(), std::nullopt);
    in.observations[static_cast<std::size_t>(hand)] = Observation{drawn + Eigen::Vector2d(25, 0), 0.9};
    const auto r = s.solve(in);
    const Vector3d after = cam.linear * r.positions[static_cast<std::size_t>(hand)] + cam.offset;
    const Eigen::Vector2d now = cam.focal * after.head<2>() / after.z() + cam.principal;
    EXPECT_LT((now - (drawn + Eigen::Vector2d(25, 0))).norm(), 0.5 * 25);
    EXPECT_LT(r.after.image, r.before.image);
}

TEST(BodySolver, CorrectionsCarryOverFromThePreviousFrameButNotAcrossACut) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto first = restInput(rig);
    first.targets = targetsAt(s, first);
    const int hand = rig.index("LeftHand");
    *first.targets[static_cast<std::size_t>(hand)] += Vector3d(0.05, 0, 0);
    const auto a = s.solve(first);
    ASSERT_GT(a.largestMove, 0.02);
    auto second = restInput(rig);
    second.targets = targetsAt(s, second);   // nothing to correct in this frame
    second.previousTurns = a.turns;
    second.previousPelvisShift = a.pelvisShift;
    const auto continued = s.solve(second);
    second.previousTurns.reset();
    second.previousPelvisShift.reset();
    const auto afterCut = s.solve(second);
    EXPECT_GT(continued.largestMove, 0.002);   // eased back, not dropped at once
    EXPECT_LT(continued.largestMove, a.largestMove);
    EXPECT_LT(afterCut.largestMove, 1e-6);
}

TEST(BodySolver, NeverEndsWorseThanItStartedOnRandomPoses) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    std::mt19937 rng(11);
    std::normal_distribution<double> n(0.0, 0.35);
    for (int trial = 0; trial < 12; ++trial) {
        auto in = restInput(rig);
        for (std::size_t j = 0; j < rig.names.size(); ++j)
            turnJoint(rig, in.world, static_cast<int>(j), quaternionFromRotationVector(Vector3d(n(rng), n(rng), n(rng))).toRotationMatrix());
        in.targets = targetsAt(s, in);
        for (auto& t : in.targets) *t += Vector3d(n(rng), n(rng), n(rng)) * 0.1;
        const auto r = s.solve(in);
        EXPECT_LE(r.after.total(), r.before.total() + 1e-12);
        EXPECT_EQ(r.accepted + r.rejected > 0, true);
        for (const auto& w : r.world) {
            EXPECT_TRUE(w.allFinite());
            EXPECT_LT((w.transpose() * w - Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-9);
            EXPECT_GT(w.determinant(), 0);
        }
    }
}

TEST(BodySolver, RefusesInputThatDoesNotFitTheRig) {
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    in.world.pop_back();
    EXPECT_THROW(s.solve(in), std::invalid_argument);
    in = restInput(rig);
    in.world[3] = 2.0 * Matrix3d::Identity();
    EXPECT_THROW(s.solve(in), std::invalid_argument);
    in = restInput(rig);
    in.targets.assign(rig.names.size(), std::nullopt);
    in.targets[4] = Vector3d(std::nan(""), 0, 0);
    EXPECT_THROW(s.solve(in), std::invalid_argument);
    in = restInput(rig);
    in.targets.assign(3, std::nullopt);
    EXPECT_THROW(s.solve(in), std::invalid_argument);
    auto limits = defaultLimits(rig);
    limits.pop_back();
    EXPECT_THROW(BodySolver(rig, limits, {}), std::invalid_argument);
}

TEST(BodySolver, PlantedHeelPointIsHeldWhereItLanded) {
    // C6: the heel (a point under the ankle, fixed to the foot bone) must stay
    // 4 cm back from where the pose puts it, while the hips and the other leg
    // keep their targets. The leg bends and the heel goes there.
    const auto rig = kineticaRig();
    const auto s = solver(rig);
    auto in = restInput(rig);
    bend(rig, in.world, "LeftLeg", 20);
    in.targets = targetsAt(s, in);
    const int foot = rig.index("LeftFoot");
    const Vector3d heelRest = rig.restPositions[static_cast<std::size_t>(foot)] + Vector3d(0, -0.07, -0.03);
    const auto start = s.positions(in.world, in.root);
    const Vector3d heelStart = start[static_cast<std::size_t>(foot)] +
                               in.world[static_cast<std::size_t>(foot)] * (heelRest - rig.restPositions[static_cast<std::size_t>(foot)]);
    const Vector3d goal = heelStart + Vector3d(0, 0, -0.04);
    in.points.push_back({foot, heelRest, goal, 1.0});
    // The foot's own targets yield to the plant.
    in.targets[static_cast<std::size_t>(foot)].reset();
    in.targets[static_cast<std::size_t>(rig.index("LeftToeBase"))].reset();
    const auto r = s.solve(in);
    const Vector3d heel = r.positions[static_cast<std::size_t>(foot)] +
                          r.world[static_cast<std::size_t>(foot)] * (heelRest - rig.restPositions[static_cast<std::size_t>(foot)]);
    EXPECT_LT((heel - goal).norm(), 0.006);
    EXPECT_GT(r.before.contact, 100 * r.after.contact);
    EXPECT_LT((r.positions[static_cast<std::size_t>(rig.index("RightFoot"))] - start[static_cast<std::size_t>(rig.index("RightFoot"))]).norm(), 0.01);
    EXPECT_LE(r.after.total(), r.before.total());

    auto bad = in;
    bad.points[0].weight = 1.5;
    EXPECT_THROW(s.solve(bad), std::invalid_argument);
    bad.points[0].weight = 1.0;
    bad.points[0].joint = 99;
    EXPECT_THROW(s.solve(bad), std::invalid_argument);
}
