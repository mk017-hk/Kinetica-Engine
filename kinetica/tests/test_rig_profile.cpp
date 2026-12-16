// Tests for RigProfile and RotationTransfer (C4): moving native rotations
// onto a character with different proportions, rest pose and axes.
//
// The fixtures are small humanoids built in body axes (forward, left, up)
// and then placed in a rig's own axes. The source stands in a T-pose with
// z up, facing +x, with random (non-identity) bind orientations, like SOMA.
// The target is glTF-style: y up, facing +z, identity binds, an A-pose and
// different limb lengths, optionally with a forearm twist bone and fingers.

#include "Kinetica/skeleton/RigProfile.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>

using namespace hm::skeleton;
using Eigen::Matrix3d;
using Eigen::Vector3d;

namespace {

struct Proportions {
    double thigh = 0.45, shin = 0.43, upperArm = 0.30, foreArm = 0.27, armAngleDeg = 0.0;  // 0 = T-pose
    bool twistBone = false, fingers = false, randomBind = false, twoNeckJoints = false;
    Matrix3d axes = Matrix3d::Identity();   ///< columns: forward, left, up in rig axes
    unsigned seed = 1;
};

Matrix3d randomRotation(std::mt19937& rng) {
    std::normal_distribution<double> n;
    Eigen::Quaterniond q(n(rng), n(rng), n(rng), n(rng));
    return q.normalized().toRotationMatrix();
}

RigProfile humanoid(const Proportions& p) {
    RigProfile r;
    std::mt19937 rng(p.seed);
    std::map<std::string, int> at;
    const double ankle = 0.08, h = p.thigh + p.shin + ankle;
    auto add = [&](const std::string& name, const std::string& parent, Vector3d body,
                   std::optional<Vector3d> aim) {
        at[name] = static_cast<int>(r.names.size());
        r.names.push_back(name);
        r.parents.push_back(parent.empty() ? -1 : at.at(parent));
        r.restPositions.push_back(p.axes * body);
        r.restAim.push_back(aim ? std::optional<Vector3d>(p.axes * *aim) : std::nullopt);
        r.restOrientations.push_back(p.randomBind ? randomRotation(rng) : Matrix3d::Identity());
    };
    add("Hips", "", {0, 0, h}, Vector3d(0, 0, h + 0.1));
    add("Spine", "Hips", {0, 0, h + 0.1}, Vector3d(0, 0, h + 0.3));
    add("Chest", "Spine", {0, 0, h + 0.3}, Vector3d(0, 0, h + 0.5));
    if (p.twoNeckJoints) {   // like SOMA: Neck, Neck2, Head
        add("Neck", "Chest", {0, 0, h + 0.5}, Vector3d(0.01, 0, h + 0.55));
        add("Neck2", "Neck", {0.01, 0, h + 0.55}, Vector3d(0, 0, h + 0.6));
        add("Head", "Neck2", {0, 0, h + 0.6}, Vector3d(0, 0, h + 0.82));
    } else {
        add("Neck", "Chest", {0, 0, h + 0.5}, Vector3d(0, 0, h + 0.6));
        add("Head", "Neck", {0, 0, h + 0.6}, Vector3d(0, 0, h + 0.82));
    }
    for (const char* side : {"Left", "Right"}) {
        const double s = std::string(side) == "Left" ? 1.0 : -1.0;
        const std::string n = side;
        const double a = p.armAngleDeg * M_PI / 180.0;
        const Vector3d dir(0, s * std::cos(a), -std::sin(a));
        const Vector3d shoulder(0, s * 0.05, h + 0.45), arm(0, s * 0.18, h + 0.45);
        const Vector3d elbow = arm + p.upperArm * dir, wrist = elbow + p.foreArm * dir;
        add(n + "Shoulder", "Chest", shoulder, arm);
        add(n + "Arm", n + "Shoulder", arm, elbow);
        add(n + "ForeArm", n + "Arm", elbow, wrist);
        std::string handParent = n + "ForeArm";
        if (p.twistBone) {
            add(n + "ForeArmTwist", n + "ForeArm", elbow + 0.5 * p.foreArm * dir, std::nullopt);
            handParent = n + "ForeArmTwist";
        }
        add(n + "Hand", handParent, wrist, wrist + 0.08 * dir);
        if (p.fingers) {
            add(n + "Index1", n + "Hand", wrist + 0.08 * dir, wrist + 0.12 * dir);
            add(n + "Index2", n + "Index1", wrist + 0.12 * dir, wrist + 0.15 * dir);
        }
        const Vector3d hip(0, s * 0.1, h), knee(0, s * 0.1, h - p.thigh), foot(0, s * 0.1, ankle);
        const Vector3d toe = foot + Vector3d(0.12, s * 0.01, -0.06);
        add(n + "UpLeg", "Hips", hip, knee);
        add(n + "Leg", n + "UpLeg", knee, foot);
        add(n + "Foot", n + "Leg", foot, toe);
        add(n + "Toe", n + "Foot", toe, toe + Vector3d(0.06, 0, 0));
    }
    r.landmarks = {at["Hips"], at["Head"], at["LeftUpLeg"], at["RightUpLeg"],
                   at["LeftFoot"], at["RightFoot"], at["LeftToe"], at["RightToe"]};
    return r;
}

/// glTF axes: forward +z, left +x, up +y.
Matrix3d gltfAxes() {
    Matrix3d f;
    f.col(0) = Vector3d(0, 0, 1);
    f.col(1) = Vector3d(1, 0, 0);
    f.col(2) = Vector3d(0, 1, 0);
    return f;
}

Proportions sourceShape() {
    Proportions p;
    p.randomBind = true;
    p.fingers = true;
    return p;
}

Proportions targetShape() {
    Proportions p;
    p.thigh = 0.50, p.shin = 0.47, p.upperArm = 0.33, p.foreArm = 0.25, p.armAngleDeg = 45.0;
    p.axes = gltfAxes();
    p.seed = 7;
    return p;
}

std::vector<JointLink> linksByName(const RigProfile& source, const RigProfile& target) {
    std::vector<JointLink> links(target.names.size());
    for (std::size_t j = 0; j < target.names.size(); ++j) {
        links[j].source = source.index(target.names[j]);
        if (target.names[j].find("ForeArmTwist") != std::string::npos) {
            links[j].twistOf = target.index(target.names[j].substr(0, target.names[j].find("ForeArmTwist")) + "Hand");
            links[j].twistShare = 0.5;
        }
    }
    return links;
}

/// A posed source: world orientations from bind-relative deviations D,
/// all turned by a camera rotation, plus joint positions.
struct SourcePose {
    std::vector<Matrix3d> world;
    std::vector<Vector3d> positions;
};

SourcePose poseSource(const RigProfile& r, const std::map<std::string, Matrix3d>& deviations,
                      const Matrix3d& camera = Matrix3d::Identity()) {
    const auto local = r.restLocalRotations();
    SourcePose out;
    out.world.resize(r.names.size());
    out.positions.resize(r.names.size());
    for (std::size_t j = 0; j < r.names.size(); ++j) {
        const auto it = deviations.find(r.names[j]);
        const Matrix3d l = local[j] * (it == deviations.end() ? Matrix3d::Identity() : it->second);
        const int p = r.parents[j];
        if (p < 0) {
            out.world[j] = camera * l;
            out.positions[j] = camera * r.restPositions[j];
        } else {
            const auto ps = static_cast<std::size_t>(p);
            out.world[j] = out.world[ps] * l;
            out.positions[j] = out.positions[ps] + out.world[ps] * r.restOrientations[ps].transpose() *
                                                       (r.restPositions[j] - r.restPositions[ps]);
        }
    }
    return out;
}

/// A deviation turning joint `name` by `degrees` about a direction given in
/// the joint's own rest world axes (so tests can say "about the bone").
Matrix3d turnAbout(const RigProfile& r, const std::string& name, const Vector3d& worldAxis, double degrees) {
    const Matrix3d b = r.restOrientations[static_cast<std::size_t>(r.index(name))];
    return Eigen::AngleAxisd(degrees * M_PI / 180.0, (b.transpose() * worldAxis).normalized()).toRotationMatrix();
}

Vector3d restBone(const RigProfile& r, const std::string& name) {
    const auto j = static_cast<std::size_t>(r.index(name));
    return (*r.restAim[j] - r.restPositions[j]).normalized();
}

Vector3d sourceBone(const RigProfile& r, const SourcePose& s, const std::string& name) {
    const auto j = static_cast<std::size_t>(r.index(name));
    return (s.world[j] * r.restOrientations[j].transpose() * (*r.restAim[j] - r.restPositions[j])).normalized();
}

Vector3d targetBone(const RigProfile& r, const std::vector<Matrix3d>& g, const std::string& name) {
    const auto j = static_cast<std::size_t>(r.index(name));
    return (g[j] * (*r.restAim[j] - r.restPositions[j])).normalized();
}

double twistDeg(const Matrix3d& relative, const Vector3d& axis) {
    const Eigen::Quaterniond q(relative);
    double a = 2.0 * std::atan2(q.vec().dot(axis.normalized()), q.w());
    if (a > M_PI) a -= 2 * M_PI;
    if (a <= -M_PI) a += 2 * M_PI;
    return a * 180.0 / M_PI;
}

const std::vector<std::string> kBones = {"Hips", "Spine", "Chest", "Neck", "Head",
                                         "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                                         "RightShoulder", "RightArm", "RightForeArm", "RightHand",
                                         "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToe",
                                         "RightUpLeg", "RightLeg", "RightFoot", "RightToe"};

std::map<std::string, Matrix3d> busyPose(const RigProfile& s) {
    const Vector3d up = s.bodyFrame().col(2), left = s.bodyFrame().col(1), fwd = s.bodyFrame().col(0);
    return {{"Hips", turnAbout(s, "Hips", up, 70)},
            {"Spine", turnAbout(s, "Spine", fwd, 10)},
            {"LeftArm", turnAbout(s, "LeftArm", fwd, -60) * turnAbout(s, "LeftArm", up, 25)},
            {"LeftForeArm", turnAbout(s, "LeftForeArm", up, 80)},
            {"RightArm", turnAbout(s, "RightArm", left, 35)},
            {"RightHand", turnAbout(s, "RightHand", left, 30)},
            {"LeftUpLeg", turnAbout(s, "LeftUpLeg", left, -50)},
            {"LeftLeg", turnAbout(s, "LeftLeg", left, 70)},
            {"RightFoot", turnAbout(s, "RightFoot", up, 20)},
            {"Head", turnAbout(s, "Head", left, 25)}};
}

} // namespace

TEST(RigProfile, FixturesAreValid) {
    for (const auto& p : {sourceShape(), targetShape()}) {
        const auto rig = humanoid(p);
        EXPECT_EQ(rig.problem(), "");
        const Matrix3d f = rig.bodyFrame();
        EXPECT_NEAR((f - p.axes).cwiseAbs().maxCoeff(), 0.0, 1e-12);
        EXPECT_NEAR(f.determinant(), 1.0, 1e-12);
    }
    EXPECT_NEAR(humanoid(sourceShape()).pelvisHeight(), 0.45 + 0.43 + 0.08 - 0.02, 1e-12);
}

TEST(RigProfile, RefusesBrokenHierarchiesUnitsAndMirrors) {
    auto rig = humanoid(targetShape());
    rig.parents[3] = 5;                                    // a parent after its child
    EXPECT_NE(rig.problem().find("comes before its parent"), std::string::npos);
    rig = humanoid(targetShape());
    rig.parents[2] = -1;                                   // two roots
    EXPECT_NE(rig.problem().find("exactly one root"), std::string::npos);
    rig = humanoid(targetShape());
    for (auto& p : rig.restPositions) p *= 100.0;          // centimetres
    for (auto& a : rig.restAim) if (a) *a *= 100.0;
    EXPECT_NE(rig.problem().find("must be a person in metres"), std::string::npos);
    rig = humanoid(targetShape());
    for (auto& p : rig.restPositions) p.x() = -p.x();      // mirrored: left on -x in glTF axes
    for (auto& a : rig.restAim) if (a) a->x() = -a->x();
    EXPECT_NE(rig.problem().find("mirrored"), std::string::npos);
    rig = humanoid(targetShape());
    rig.restOrientations[4] = Eigen::Vector3d(1, 1, -1).asDiagonal();
    EXPECT_NE(rig.problem().find("not a rotation"), std::string::npos);
    rig = humanoid(targetShape());
    rig.restAim[2] = rig.restPositions[2];
    EXPECT_NE(rig.problem().find("no length"), std::string::npos);
    rig = humanoid(targetShape());
    rig.names[5] = rig.names[4];
    EXPECT_NE(rig.problem().find("repeated"), std::string::npos);
    rig = humanoid(targetShape());
    rig.landmarks.leftToe = -1;
    EXPECT_NE(rig.problem().find("landmark"), std::string::npos);
}

TEST(RigProfile, RestRoundTripWithNonIdentityBinds) {
    const auto rig = humanoid(sourceShape());
    const auto local = rig.restLocalRotations();
    // Rebuild every joint's rest orientation from its parent's.
    for (std::size_t j = 1; j < rig.names.size(); ++j) {
        const auto p = static_cast<std::size_t>(rig.parents[j]);
        EXPECT_NEAR((rig.restOrientations[p] * local[j] - rig.restOrientations[j]).cwiseAbs().maxCoeff(), 0.0, 1e-12);
    }
    const auto posed = poseSource(rig, {});
    for (std::size_t j = 0; j < rig.names.size(); ++j)
        EXPECT_LT((posed.positions[j] - rig.restPositions[j]).norm(), 1e-12) << rig.names[j];
}

TEST(RigProfile, SkinWeightChecks) {
    EXPECT_EQ(skinWeightProblem(3, {{0, 1}, {2}}, {{0.25, 0.75}, {1.0}}), "");
    EXPECT_NE(skinWeightProblem(3, {{0, 3}}, {{0.5, 0.5}}).find("does not have"), std::string::npos);
    EXPECT_NE(skinWeightProblem(3, {{0, 1}}, {{0.5, 0.6}}).find("sum to"), std::string::npos);
    EXPECT_NE(skinWeightProblem(3, {{0, 1}}, {{1.5, -0.5}}).find("negative"), std::string::npos);
    EXPECT_NE(skinWeightProblem(3, {{0}}, {}).find("different vertices"), std::string::npos);
}

TEST(RotationTransfer, BoneDirectionsFollowTheSourceAcrossProportionsBindsAndAxes) {
    const auto source = humanoid(sourceShape());
    for (bool twist : {false, true}) {
        auto shape = targetShape();
        shape.twistBone = twist;
        shape.randomBind = twist;   // also a target with non-identity binds
        const auto target = humanoid(shape);
        const RotationTransfer t(source, target, linksByName(source, target));
        const Matrix3d camera = Eigen::AngleAxisd(2.1, Vector3d(0.3, -0.8, 0.5).normalized()).toRotationMatrix();
        const auto posed = poseSource(source, busyPose(source), camera);
        const auto g = t.transfer(posed.world);
        for (const auto& bone : kBones)
            EXPECT_LT((targetBone(target, g, bone) - sourceBone(source, posed, bone)).norm(), 1e-9) << bone;
        // Links keep the target's own lengths to 1 micrometre.
        const auto p = t.positions(g, Vector3d(0.4, -1.0, 2.0));
        for (std::size_t j = 1; j < target.names.size(); ++j) {
            const auto ps = static_cast<std::size_t>(target.parents[j]);
            EXPECT_NEAR((p[j] - p[ps]).norm(), (target.restPositions[j] - target.restPositions[ps]).norm(), 1e-6)
                << target.names[j];
        }
        EXPECT_LT((p[0] - Vector3d(0.4, -1.0, 2.0)).norm(), 1e-12);
    }
}

TEST(RotationTransfer, TwoBodyProportionsGetTheSamePoseAndTheirOwnHeight) {
    const auto source = humanoid(sourceShape());
    auto tall = targetShape(), short_ = targetShape();
    short_.thigh = 0.36, short_.shin = 0.35, short_.upperArm = 0.26;
    const auto a = humanoid(tall), b = humanoid(short_);
    const RotationTransfer ta(source, a, linksByName(source, a)), tb(source, b, linksByName(source, b));
    const auto posed = poseSource(source, busyPose(source));
    const auto ga = ta.transfer(posed.world), gb = tb.transfer(posed.world);
    for (const auto& bone : kBones)
        EXPECT_LT((targetBone(a, ga, bone) - targetBone(b, gb, bone)).norm(), 1e-9) << bone;
    EXPECT_NEAR(ta.heightRatio(), (0.50 + 0.47 + 0.06) / (0.45 + 0.43 + 0.06), 1e-12);
    EXPECT_NEAR(tb.heightRatio(), (0.36 + 0.35 + 0.06) / (0.45 + 0.43 + 0.06), 1e-12);
}

TEST(RotationTransfer, RestPoseStaysNeutralEvenFromAnAPoseBind) {
    // Source at rest (T-pose): the A-pose target is lifted into a T-pose with
    // no twist; feet and head stay neutral. Transferred rotations already end
    // in the source's axes; G M^T is the rest alignment alone.
    const auto source = humanoid(sourceShape());
    const auto target = humanoid(targetShape());
    const RotationTransfer t(source, target, linksByName(source, target));
    const auto g = t.transfer(poseSource(source, {}).world);
    const Matrix3d m = t.axes();
    for (const auto& bone : kBones)
        EXPECT_LT((targetBone(target, g, bone) - restBone(source, bone)).norm(), 1e-9) << bone;
    for (const char* bone : {"Hips", "Spine", "Neck", "Head", "LeftFoot", "RightFoot", "LeftToe", "LeftUpLeg", "LeftLeg"})
        EXPECT_NEAR(Eigen::AngleAxisd(Matrix3d(g[static_cast<std::size_t>(target.index(bone))] * m.transpose())).angle(), 0.0, 1e-9) << bone;
    // The A-pose arm needs about 45 degrees to reach the T-pose, all swing.
    const auto arm = static_cast<std::size_t>(target.index("LeftArm"));
    const Matrix3d q = g[arm] * m.transpose();   // the rest alignment, in source axes
    EXPECT_NEAR(Eigen::AngleAxisd(q).angle() * 180 / M_PI, 45.0, 1e-6);
    EXPECT_NEAR(twistDeg(q, restBone(source, "LeftArm")), 0.0, 1e-6);
}

TEST(RotationTransfer, WristPronationIsKeptAsTwist) {
    const auto source = humanoid(sourceShape());
    const auto target = humanoid(targetShape());
    const RotationTransfer t(source, target, linksByName(source, target));
    for (double degrees : {90.0, -120.0, 179.0}) {
        const Vector3d along = restBone(source, "LeftForeArm");
        const auto posed = poseSource(source, {{"LeftForeArm", turnAbout(source, "LeftForeArm", along, degrees)}});
        const auto g = t.transfer(posed.world);
        const auto rest = t.transfer(poseSource(source, {}).world);
        const auto arm = static_cast<std::size_t>(target.index("LeftArm"));
        const auto fore = static_cast<std::size_t>(target.index("LeftForeArm"));
        const Matrix3d relative = (rest[arm].transpose() * rest[fore]).transpose() * (g[arm].transpose() * g[fore]);
        EXPECT_NEAR(twistDeg(relative, *target.restAim[fore] - target.restPositions[fore]), degrees, 1e-6);
        // The other arm is untouched.
        const auto right = static_cast<std::size_t>(target.index("RightForeArm"));
        EXPECT_LT((g[right] - rest[right]).cwiseAbs().maxCoeff(), 1e-12);
    }
}

TEST(RotationTransfer, ExtraTwistBoneTakesItsShareOfTheHandTwist) {
    const auto source = humanoid(sourceShape());
    auto shape = targetShape();
    shape.twistBone = true;
    const auto target = humanoid(shape);
    const RotationTransfer t(source, target, linksByName(source, target));
    const Vector3d along = restBone(source, "LeftHand");
    const auto g = t.transfer(poseSource(source, {{"LeftHand", turnAbout(source, "LeftHand", along, 80)}}).world);
    const auto fore = static_cast<std::size_t>(target.index("LeftForeArm"));
    const auto twist = static_cast<std::size_t>(target.index("LeftForeArmTwist"));
    const auto hand = static_cast<std::size_t>(target.index("LeftHand"));
    const Vector3d axis = target.restPositions[hand] - target.restPositions[twist];
    EXPECT_NEAR(twistDeg(g[fore].transpose() * g[twist], axis), 40.0, 1e-6);
    EXPECT_NEAR(twistDeg(g[fore].transpose() * g[hand], axis), 80.0, 1e-6);
}

TEST(RotationTransfer, MissingFingersKeepTheirRestAngleAndExtraSourceJointsAreIgnored) {
    auto withFingers = targetShape();
    withFingers.fingers = true;
    auto noFingers = sourceShape();
    noFingers.fingers = false;
    const auto source = humanoid(noFingers);
    const auto target = humanoid(withFingers);
    const RotationTransfer t(source, target, linksByName(source, target));
    const auto g = t.transfer(poseSource(source, busyPose(source)).world);
    for (const char* finger : {"LeftIndex1", "LeftIndex2", "RightIndex1"})
        EXPECT_LT((g[static_cast<std::size_t>(target.index(finger))] - g[static_cast<std::size_t>(target.index(
                                                                          std::string(finger).rfind("Left", 0) == 0 ? "LeftHand" : "RightHand"))])
                      .cwiseAbs()
                      .maxCoeff(),
                  1e-12);
    // The reverse: a source with fingers, a target without them.
    const auto bigSource = humanoid(sourceShape());
    const auto plain = humanoid(targetShape());
    EXPECT_NO_THROW(RotationTransfer(bigSource, plain, linksByName(bigSource, plain)));
}

TEST(RotationTransfer, ForwardHeadAndTurnedFootFollowWithoutTwist) {
    const auto source = humanoid(sourceShape());
    const auto target = humanoid(targetShape());
    const RotationTransfer t(source, target, linksByName(source, target));
    const Vector3d left = source.bodyFrame().col(1), up = source.bodyFrame().col(2);
    const auto posed = poseSource(source, {{"Head", turnAbout(source, "Head", left, 30)},
                                           {"LeftFoot", turnAbout(source, "LeftFoot", up, 25)}});
    const auto g = t.transfer(posed.world);
    for (const char* bone : {"Head", "LeftFoot"})
        EXPECT_LT((targetBone(target, g, bone) - sourceBone(source, posed, bone)).norm(), 1e-9) << bone;
    // Head pitched 30 degrees forward, measured on the target.
    const Vector3d headT = targetBone(target, g, "Head");
    EXPECT_NEAR(std::acos(headT.dot(up)) * 180 / M_PI, 30.0, 1e-6);
    EXPECT_GT(headT.dot(source.bodyFrame().col(0)), 0.0);   // forward, not back
}

TEST(RotationTransfer, MatchesTheLocalFormula) {
    // L_target = B_target A D A^-1, with B_target the aligned target bind and
    // A the change of axes from the source joint frame to the target's.
    const auto source = humanoid(sourceShape());
    auto shape = targetShape();
    shape.randomBind = true;
    const auto target = humanoid(shape);
    const auto links = linksByName(source, target);
    const RotationTransfer t(source, target, links);
    const auto posed = poseSource(source, busyPose(source));
    const auto local = t.localRotations(t.transfer(posed.world));
    const auto sourceLocal = [&](std::size_t s) {
        const int p = source.parents[s];
        return p < 0 ? posed.world[s] : Matrix3d(posed.world[static_cast<std::size_t>(p)].transpose() * posed.world[s]);
    };
    const auto bindLocal = source.restLocalRotations();
    const Matrix3d m = t.axes();
    const auto& q = t.alignment();
    int checked = 0;
    for (std::size_t j = 1; j < target.names.size(); ++j) {
        const int s = links[j].source;
        const int sp = source.parents[static_cast<std::size_t>(s)];
        const auto p = static_cast<std::size_t>(target.parents[j]);
        if (source.index(target.names[p]) != sp) continue;   // same parent on both sides
        const auto ss = static_cast<std::size_t>(s);
        const Matrix3d d = bindLocal[ss].transpose() * sourceLocal(ss);
        const Matrix3d a = target.restOrientations[j].transpose() * m.transpose() * q[j].transpose() * source.restOrientations[ss];
        const Matrix3d bTarget = target.restOrientations[p].transpose() * m.transpose() * q[p].transpose() * q[j] * m *
                                 target.restOrientations[j];
        EXPECT_LT((local[j] - bTarget * a * d * a.transpose()).cwiseAbs().maxCoeff(), 1e-9) << target.names[j];
        ++checked;
    }
    EXPECT_EQ(checked, 20);   // every joint but the root, which has no parent
}

TEST(RotationTransfer, ABoneSpanningExtraSourceJointsPointsAtTheRightJoint) {
    // SOMA has two neck joints; the player model one. Bending the second one
    // moves the head, so the target neck must aim at the posed head.
    auto shape = sourceShape();
    shape.twoNeckJoints = true;
    const auto source = humanoid(shape);
    const auto target = humanoid(targetShape());
    auto links = linksByName(source, target);
    const Vector3d left = source.bodyFrame().col(1);
    const auto posed = poseSource(source, {{"Neck", turnAbout(source, "Neck", left, 15)},
                                           {"Neck2", turnAbout(source, "Neck2", left, 30)}});
    const auto neck = static_cast<std::size_t>(target.index("Neck"));
    const auto sNeck = static_cast<std::size_t>(source.index("Neck")), sHead = static_cast<std::size_t>(source.index("Head"));
    const Vector3d want = (posed.positions[sHead] - posed.positions[sNeck]).normalized();
    const auto offBy = [&](const RotationTransfer& t) {
        const auto g = t.transfer(posed.world);
        return std::acos(std::clamp(targetBone(target, g, "Neck").dot(want), -1.0, 1.0)) * 180 / M_PI;
    };
    links[neck].sourceAim = source.restPositions[sHead];
    EXPECT_GT(offBy(RotationTransfer(source, target, links)), 5.0);   // the second neck bend is lost
    links[neck].sourceAim.reset();
    links[neck].sourceAimJoint = static_cast<int>(sHead);
    const RotationTransfer t(source, target, links);
    EXPECT_LT(offBy(t), 1e-7);
    // The correcting swing adds no twist: both bends are sideways, so the
    // neck's twist about its own bone stays zero.
    const auto g = t.transfer(posed.world);
    const auto rest = t.transfer(poseSource(source, {}).world);
    EXPECT_NEAR(twistDeg(rest[neck].transpose() * g[neck], *target.restAim[neck] - target.restPositions[neck]), 0.0, 1e-6);
    // Other bones are untouched by the correction.
    for (const char* bone : {"LeftArm", "RightLeg", "Spine"})
        EXPECT_LT((targetBone(target, g, bone) - sourceBone(source, posed, bone)).norm(), 1e-9) << bone;
}

TEST(RotationTransfer, RefusesUnusableLinks) {
    const auto source = humanoid(sourceShape());
    auto target = humanoid(targetShape());
    auto links = linksByName(source, target);
    links.pop_back();
    EXPECT_THROW(RotationTransfer(source, target, links), std::invalid_argument);
    links = linksByName(source, target);
    links[0].source = -1;
    EXPECT_THROW(RotationTransfer(source, target, links), std::invalid_argument);
    links = linksByName(source, target);
    links[3].source = 999;
    EXPECT_THROW(RotationTransfer(source, target, links), std::invalid_argument);
    links = linksByName(source, target);
    links[3] = JointLink{-1, 1, 0.5, std::nullopt};   // twist toward an earlier joint
    EXPECT_THROW(RotationTransfer(source, target, links), std::invalid_argument);
    target.parents[2] = 9;
    EXPECT_THROW(RotationTransfer(source, target, linksByName(source, target)), std::invalid_argument);
    const RotationTransfer t(source, humanoid(targetShape()), linksByName(source, humanoid(targetShape())));
    EXPECT_THROW(t.transfer({}), std::invalid_argument);
}
