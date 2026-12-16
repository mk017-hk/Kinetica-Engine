// Tests for native SOMA rotation playback (C3): the exponential map, the
// T-pose joint orientation, forward kinematics, sign continuity and twist.
// The skeleton is SOMA-77's real hierarchy with a deliberately non-identity
// bind pose and made-up bone offsets, so nothing passes by coincidence.

#include <gtest/gtest.h>

#include "Kinetica/pitch/BodyMotion.h"
#include "Kinetica/skeleton/NativePose.h"

#include <cmath>
#include <random>

using namespace hm::skeleton;

namespace {

NativeRest somaRest(unsigned seed = 7) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> n(0.0, 1.0);
    NativeRest rest;
    rest.parents.push_back(-1);
    for (int p : hm::pitch::somaJointParents()) rest.parents.push_back(p + 1);
    for (std::size_t j = 0; j < rest.parents.size(); ++j) {
        Eigen::Quaterniond q(n(rng), n(rng), n(rng), n(rng));
        rest.orient.push_back(j == 0 ? Eigen::Matrix3d::Identity() : q.normalized().toRotationMatrix());
        rest.offsets.emplace_back(0.1 * n(rng), 0.1 * n(rng), 0.1 * n(rng));
    }
    return rest;
}

int publicIndex(const std::string& name) {
    const auto& names = hm::pitch::somaJointNames();
    for (std::size_t i = 0; i < names.size(); ++i)
        if (names[i] == name) return static_cast<int>(i) + 1;
    return -1;
}

struct Pose {
    std::array<double, 3> global{};
    std::vector<double> body = std::vector<double>(228, 0.0);
    Eigen::Vector3d transl = Eigen::Vector3d(0.0, 0.0, 5.0);
    void set(int publicJoint, const Eigen::Vector3d& aa) {
        if (publicJoint == 1) {
            global = {aa.x(), aa.y(), aa.z()};
            return;
        }
        for (int k = 0; k < 3; ++k) body[3 * (publicJoint - 2) + k] = aa[k];
    }
};

std::vector<Eigen::Isometry3d> play(const NativeRest& rest, const Pose& pose) {
    return forwardKinematics(rest, nativeLocalRotations(rest, pose.global, pose.body.data(), pose.body.size()),
                             pose.transl);
}

double angleBetween(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
    return Eigen::AngleAxisd(a.transpose() * b).angle();
}

} // namespace

TEST(NativePose, ExponentialMapIsExactAndStableNearZero) {
    EXPECT_TRUE(quaternionFromRotationVector(Eigen::Vector3d::Zero()).isApprox(Eigen::Quaterniond::Identity()));
    for (double a : {1e-12, 3e-7, 9.9e-5, 1.01e-4, 0.5, 2.0, M_PI - 1e-9}) {
        const Eigen::Vector3d axis = Eigen::Vector3d(1.0, -2.0, 0.5).normalized();
        const auto q = quaternionFromRotationVector(axis * a);
        const Eigen::AngleAxisd expected(a, axis);
        EXPECT_LT(angleBetween(q.toRotationMatrix(), expected.toRotationMatrix()), 1e-12) << a;
        EXPECT_NEAR(q.norm(), 1.0, 1e-15);
    }
}

TEST(NativePose, WxyzLayoutRoundTrips) {
    const Eigen::Quaterniond q(0.1, -0.7, 0.3, 0.632455532);
    const auto wxyz = toWxyz(q.normalized());
    EXPECT_EQ(wxyz[0], q.normalized().w());
    EXPECT_EQ(wxyz[1], q.normalized().x());
    EXPECT_TRUE(fromWxyz(wxyz).isApprox(q.normalized()));
}

TEST(NativePose, ZeroPoseIsTheNonIdentityBindPose) {
    const auto rest = somaRest();
    ASSERT_EQ(rest.problem(), "");
    const auto world = play(rest, Pose{});
    for (std::size_t j = 0; j < rest.size(); ++j)
        EXPECT_LT(angleBetween(world[j].linear(), rest.orient[j]), 1e-12) << j;
    EXPECT_LT((world[1].translation() - Eigen::Vector3d(0, 0, 5)).norm(), 1e-15);
    // Bone vectors are the rest offsets carried by the parent's frame.
    const int hand = publicIndex("LeftHand"), fore = publicIndex("LeftForeArm");
    EXPECT_LT((world[hand].translation() - world[fore].translation() - rest.orient[fore] * rest.offsets[hand]).norm(),
              1e-12);
}

TEST(NativePose, PelvisTranslationIsAppliedOnce) {
    const auto rest = somaRest();
    Pose a, b;
    b.transl += Eigen::Vector3d(1.0, -2.0, 3.0);
    const auto wa = play(rest, a), wb = play(rest, b);
    for (std::size_t j = 1; j < rest.size(); ++j)
        EXPECT_LT((wb[j].translation() - wa[j].translation() - Eigen::Vector3d(1, -2, 3)).norm(), 1e-12) << j;
}

TEST(NativePose, PureForearmTwistKeepsTheWristButTurnsTheHand) {
    const auto rest = somaRest();
    const int hand = publicIndex("LeftHand"), fore = publicIndex("LeftForeArm");
    const Eigen::Vector3d bone = (rest.orient[fore] * rest.offsets[hand]).normalized();
    Pose twisted;
    twisted.set(fore, 1.1 * bone);   // axis-angles live in the T-pose world frame
    const auto a = play(rest, Pose{}), b = play(rest, twisted);
    EXPECT_LT((b[hand].translation() - a[hand].translation()).norm(), 1e-12);
    EXPECT_NEAR(angleBetween(a[hand].linear(), b[hand].linear()), 1.1, 1e-12);
    const Eigen::Quaterniond change(b[fore].linear() * a[fore].linear().transpose());
    EXPECT_NEAR(twistAngle(change, bone), 1.1, 1e-12);
    // Fingers hanging off the hand move: twist is not lost.
    const int finger = publicIndex("LeftHandIndex1");
    EXPECT_GT((b[finger].translation() - a[finger].translation()).norm(), 1e-3);
}

TEST(NativePose, OppositeQuaternionSignsAreTheSameRotation) {
    const Eigen::Quaterniond q = quaternionFromRotationVector(Eigen::Vector3d(0.3, -1.0, 2.0));
    Eigen::Quaterniond minus = q;
    minus.coeffs() = -q.coeffs();
    EXPECT_LT(angleBetween(q.toRotationMatrix(), minus.toRotationMatrix()), 1e-15);
    const Eigen::Vector3d axis(0.0, 0.0, 1.0);
    EXPECT_NEAR(twistAngle(q, axis), twistAngle(minus, axis), 1e-12);
}

TEST(NativePose, SignContinuityAcrossHalfATurn) {
    // A joint spinning steadily past 180 degrees: the raw exponential map
    // jumps to the other hemisphere, continuity keeps every step short.
    std::vector<std::vector<Eigen::Quaterniond>> frames;
    for (int t = 0; t <= 40; ++t) {
        const double angle = -M_PI + 0.2 + 0.15 * t;            // crosses +/-pi
        double wrapped = std::remainder(angle, 2.0 * M_PI);
        auto q = quaternionFromRotationVector(Eigen::Vector3d(0, 0, wrapped));
        if (t % 3 == 0) q.coeffs() = -q.coeffs();                // arbitrary input signs
        frames.push_back({q});
    }
    const std::size_t flips = keepQuaternionSignsContinuous(frames);
    EXPECT_GT(flips, 0u);
    for (std::size_t t = 1; t < frames.size(); ++t) {
        EXPECT_GE(frames[t][0].dot(frames[t - 1][0]), 0.0) << t;
        EXPECT_NEAR(frames[t][0].angularDistance(frames[t - 1][0]), 0.15, 1e-9) << t;
    }
}

TEST(NativePose, FrameByFrameMatricesExportWithContinuousSigns) {
    // As the preview exports them: a rotation matrix per frame, turned into a
    // quaternion on its own (either sign), spinning a full turn past 180 degrees.
    QuaternionTrack track;
    std::vector<Eigen::Quaterniond> out;
    int raw_negative = 0;
    Eigen::Quaterniond raw_previous;
    for (int t = 0; t <= 72; ++t) {
        const Eigen::Matrix3d m = Eigen::AngleAxisd(0.1 * t, Eigen::Vector3d(0.3, -0.5, 0.8).normalized()).toRotationMatrix();
        Eigen::Quaterniond q(m);
        if (t % 4 == 1) q.coeffs() = -q.coeffs();
        if (t && q.dot(raw_previous) < 0) ++raw_negative;
        raw_previous = q;
        const auto aligned = track.next(1000 + t, {q, Eigen::Quaterniond(m)});
        ASSERT_EQ(aligned.size(), 2u);
        EXPECT_NEAR(aligned[0].angularDistance(q), 0.0, 1e-12) << "same rotation";
        out.push_back(aligned[0]);
    }
    EXPECT_GT(raw_negative, 0);
    EXPECT_GT(track.flips(), 0u);
    for (std::size_t t = 1; t < out.size(); ++t) {
        EXPECT_GE(out[t].dot(out[t - 1]), 0.0) << t;
        EXPECT_NEAR(out[t].angularDistance(out[t - 1]), 0.1, 1e-9) << t;
    }
    // A gap in frame numbers or a reset starts again: nothing is flipped.
    QuaternionTrack gap;
    const Eigen::Quaterniond a(Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitZ()));
    Eigen::Quaterniond b = a;
    b.coeffs() = -b.coeffs();
    gap.next(5, {a});
    EXPECT_EQ(gap.next(7, {b})[0].w(), b.w());
    gap.reset();
    EXPECT_EQ(gap.next(8, {a})[0].w(), a.w());
    EXPECT_EQ(gap.flips(), 0u);
}

TEST(NativePose, LeftAndRightAreIndependent) {
    const auto rest = somaRest();
    Pose pose;
    pose.set(publicIndex("LeftArm"), Eigen::Vector3d(0.0, 0.0, 0.9));
    const auto a = play(rest, Pose{}), b = play(rest, pose);
    for (const char* name : {"RightArm", "RightForeArm", "RightHand", "LeftLeg", "RightFoot", "Head"}) {
        const int j = publicIndex(name);
        EXPECT_LT((b[j].translation() - a[j].translation()).norm(), 1e-12) << name;
        EXPECT_LT(angleBetween(a[j].linear(), b[j].linear()), 1e-12) << name;
    }
    EXPECT_GT((b[publicIndex("LeftHand")].translation() - a[publicIndex("LeftHand")].translation()).norm(), 1e-3);
}

TEST(NativePose, RefusesBrokenSkeletons) {
    auto rest = somaRest();
    rest.parents[5] = 9;                                  // a parent listed after its child
    EXPECT_NE(rest.problem().find("tree"), std::string::npos);
    rest = somaRest();
    rest.parents[0] = 0;
    EXPECT_NE(rest.problem().find("tree"), std::string::npos);
    rest = somaRest();
    rest.orient[4] *= -1.0;                               // a mirror
    EXPECT_NE(rest.problem().find("proper rotation"), std::string::npos);
    rest = somaRest();
    rest.orient[0] = rest.orient[3];
    EXPECT_NE(rest.problem().find("Root"), std::string::npos);
    rest = somaRest();
    rest.offsets.pop_back();
    EXPECT_NE(rest.problem().find("offsets"), std::string::npos);
    rest = somaRest();
    rest.offsets[3].x() = std::nan("");
    EXPECT_NE(rest.problem().find("not finite"), std::string::npos);
    rest = somaRest();
    std::vector<double> shortPose(225, 0.0);
    EXPECT_THROW(nativeLocalRotations(rest, {0, 0, 0}, shortPose.data(), shortPose.size()), std::invalid_argument);
}

TEST(NativePose, RigidFitRecoversARotationAndRefusesDegenerateInput) {
    const Eigen::Matrix3d r = quaternionFromRotationVector(Eigen::Vector3d(0.2, 1.4, -0.3)).toRotationMatrix();
    const Eigen::Vector3d t(0.5, -1.0, 2.0);
    std::vector<Eigen::Vector3d> from, to;
    for (int i = 0; i < 6; ++i) {
        from.emplace_back(std::sin(i), std::cos(2 * i), 0.3 * i);
        to.push_back(r * from.back() + t);
    }
    const auto fit = fitRigid(from, to);
    ASSERT_TRUE(fit.has_value());
    EXPECT_LT(angleBetween(fit->rotation, r), 1e-10);
    EXPECT_LT((fit->translation - t).norm(), 1e-10);
    EXPECT_LT(fit->maxResidual, 1e-10);
    // A mirror image cannot be fitted by a rotation: the residual says so.
    std::vector<Eigen::Vector3d> mirrored;
    for (const auto& p : to) mirrored.emplace_back(-p.x(), p.y(), p.z());
    EXPECT_GT(fitRigid(from, mirrored)->maxResidual, 0.1);
    std::vector<Eigen::Vector3d> line = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2}};
    EXPECT_FALSE(fitRigid(line, line).has_value());
    EXPECT_FALSE(fitRigid(from, line).has_value());
}

TEST(NativePose, HeadingIsSignedAboutUp) {
    const Eigen::Vector3d up(0, 0, 1), ahead(1, 0, 0);
    EXPECT_NEAR(*headingAbout(Eigen::Vector3d(0, 1, 0.3), up, ahead), M_PI / 2, 1e-12);
    EXPECT_NEAR(*headingAbout(Eigen::Vector3d(-1, -1e-9, 0), up, ahead), -M_PI, 1e-8);
    EXPECT_FALSE(headingAbout(Eigen::Vector3d(0, 0, 2), up, ahead).has_value());
}
