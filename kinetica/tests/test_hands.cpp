#include "../tools/HandFit.h"
#include "../tools/PlayerModel.h"
#include <gtest/gtest.h>
#include <filesystem>

namespace {
using namespace preview::hands;

std::string playerPath() {
    auto root = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    return (root / "assets/player_model/player_rigged.glb").string();
}

TEST(HandFit, AnatomicalAxesRoundTripAndLimitsMirror) {
    for (int sign : {1, -1}) {
        Wrist w({.04 * sign, -.3, .06}, sign);
        Params q{1.6, .9, -2.};
        limit(q);
        const auto measured = w.decompose(w.rotation(q));
        EXPECT_NEAR(measured[0] / rad, 75, 1e-8);
        EXPECT_NEAR(measured[1] / rad, 20, 1e-8);
        EXPECT_NEAR(measured[2] / rad, -85, 1e-8);
        q = {-.25, -1., .6};
        limit(q);
        EXPECT_NEAR(w.decompose(w.rotation(q))[1] / rad, -35, 1e-8);
    }
}

TEST(HandFit, OnlyLeftIndexCurlsTowardPalmAndSegmentLengthsStayFixed) {
    preview::PlayerModel model(playerPath(), preview::RigMode::Constrained,
                               preview::Skinning::DualQuaternion);
    const auto rig = model.rigProfile();
    ASSERT_EQ(rig.names.size(), 54u);
    EXPECT_EQ(model.rigProfile(false).names.size(), 22u);
    int finger = rig.index("LeftHandIndex1");
    ASSERT_EQ(finger, 26);
    std::array<cv::Matx33d, 22> body;
    body.fill(cv::Matx33d::eye());
    std::array<bool, 22> shown;
    shown.fill(true);
    std::vector<cv::Matx33d> detail(32, cv::Matx33d::eye());
    const auto before = model.poseRotations(body, model.restJoints()[0], shown, detail);
    for (int k = 4; k <= 6; ++k)
        detail[k] = cv::Matx33d(0, 1, 0, -1, 0, 0, 0, 0, 1);
    const auto after = model.poseRotations(body, model.restJoints()[0], shown, detail);
    EXPECT_LT(after.detailJoints[6][0], before.detailJoints[6][0] - .02);
    for (int i = 0; i < 32; ++i) {
        if (i != 5 && i != 6)
            EXPECT_EQ(before.detailJoints[i], after.detailJoints[i]);
        else
            EXPECT_NEAR(cv::norm(after.detailJoints[i] - after.detailJoints[i - 1]),
                        cv::norm(before.detailJoints[i] - before.detailJoints[i - 1]), 1e-7);
    }
    detail.pop_back();
    EXPECT_THROW(model.poseRotations(body, model.restJoints()[0], shown, detail), std::invalid_argument);
}

TEST(HandFit, InvisibleHandKeepsItsParentTurnAndRollUsesTheForearm) {
    preview::PlayerModel model(playerPath());
    auto rig = model.rigProfile();
    std::vector<hm::skeleton::JointLink> links(54);
    for (int i = 0; i < 54; ++i)
        links[i].source = i;
    hm::skeleton::RotationTransfer transfer(rig, rig, links);
    hm::pitch::BodyMotionFrame frame;
    hm::skeleton::SolverCamera camera;
    State state;
    auto rotations = rig.restOrientations;
    EXPECT_THROW(fit(0, transfer, rotations, rotations, {0, 0, 2}, frame, camera, state, true), std::invalid_argument);
    frame.native.emplace();
    frame.native->observationsPx.resize(77);
    Wrist w(rig.restPositions[9] - rig.restPositions[8], 1);
    rotations[9] = turn(w.axis, 50 * rad);
    for (int i = 23; i < 38; ++i)
        rotations[i] = rotations[9];
    auto result = fit(0, transfer, rotations, rotations, {0, 0, 2}, frame, camera, state, true);
    EXPECT_FALSE(result.tracked);
    EXPECT_NEAR(Eigen::AngleAxisd(result.pose.twist).angle() / rad, 32, 1e-6);
    for (auto& bone : result.pose.bones)
        EXPECT_LT((bone - result.pose.wrist).norm(), 1e-6);
    state.correction.fill(.5);
    frame.frame += 2;
    auto repeat = fit(0, transfer, rotations, rotations, {0, 0, 2}, frame, camera, state, true);
    EXPECT_LT((repeat.pose.wrist - result.pose.wrist).norm(), 1e-6);
}
TEST(HandFit, PictureFitNeedsSizeAndConfidenceAndLowersError) {
    preview::PlayerModel model(playerPath());
    auto rig = model.rigProfile();
    std::vector<hm::skeleton::JointLink> links(54);
    for (int i = 0; i < 54; ++i)
        links[i].source = i;
    hm::skeleton::RotationTransfer transfer(rig, rig, links);
    hm::pitch::BodyMotionFrame frame;
    frame.native.emplace();
    auto& obs = frame.native->observationsPx;
    obs.resize(77);
    hm::skeleton::SolverCamera cam;
    const V centre(0, 0, 2);
    State state;
    auto rotations = rig.restOrientations;
    auto run = [&](bool enabled) {
        ++frame.frame;
        return fit(0, transfer, rotations, rotations, centre, frame, cam, state, enabled);
    };
    const auto neutral = run(false);
    obs[14] = {0, 0, 1};
    for (int d = 0; d < 5; ++d)
        for (int k = 0; k < 4; ++k) {
            const auto& p = neutral.projected[4 * d + k];
            obs[15 + 5 * d + k] = {p.x() + 12, p.y(), .95};
        }
    auto disabled = run(false);
    EXPECT_FALSE(disabled.tracked);
    EXPECT_NEAR(disabled.before, disabled.after, 1e-8);
    auto tracked = run(true);
    EXPECT_TRUE(tracked.tracked);
    EXPECT_LT(tracked.after, tracked.before);
    obs[14][2] = .1;
    const auto lost = run(true);
    EXPECT_FALSE(lost.tracked);
    EXPECT_GT(lost.blend, 0.);
    EXPECT_LT(lost.blend, tracked.blend);
    obs[14][2] = 1;
    cam.focal = 100.;
    EXPECT_FALSE(run(true).tracked);
}
} // namespace
