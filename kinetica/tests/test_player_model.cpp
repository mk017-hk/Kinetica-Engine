// The preview's player model loader refuses files it cannot use, with a reason.
#include "../tools/PlayerModel.h"
#include "../tools/SurfaceConstraints.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

namespace {

std::string writeFile(const std::string& name, const std::string& bytes) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path, std::ios::binary) << bytes;
    return path.string();
}

std::string refusal(const std::string& path) {
    try {
        preview::PlayerModel model(path);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

std::string glb(const std::string& json) {
    std::string body = json;
    while (body.size() % 4) body += ' ';
    std::string out = "glTF";
    auto u32 = [&](std::uint32_t v) { out.append(reinterpret_cast<const char*>(&v), 4); };
    u32(2);
    u32(static_cast<std::uint32_t>(12 + 8 + body.size()));
    u32(static_cast<std::uint32_t>(body.size()));
    out += "JSON";
    return out + body;
}

} // namespace

TEST(PlayerModel, RefusesMissingFile) {
    EXPECT_NE(refusal("/nonexistent/model.glb").find("cannot be opened"), std::string::npos);
}

TEST(PlayerModel, RefusesNonGlb) {
    EXPECT_NE(refusal(writeFile("kinetica_not_glb.glb", "hello, not a model")).find("not a glTF binary"),
              std::string::npos);
}

TEST(PlayerModel, RefusesModelWithoutSkeleton) {
    const auto path = writeFile("kinetica_no_skin.glb", glb(R"({"asset":{"version":"2.0"},"nodes":[]})"));
    EXPECT_NE(refusal(path).find("rig_player_model.py"), std::string::npos);
}

TEST(PlayerModel, RefusesSkeletonWithoutKineticaNames) {
    const auto path = writeFile("kinetica_bad_names.glb",
                                glb(R"({"asset":{"version":"2.0"},"nodes":[{"name":"pelvis"}],"skins":[{"joints":[0]}]})"));
    EXPECT_NE(refusal(path).find("no joint named Hips"), std::string::npos);
}

namespace {
using V = cv::Vec3d;
using preview::retarget;

// Deliberately different proportions, with a curved spine and a slight A stance.
// No restricted GLB or recording is required to exercise the rotation transfer.
preview::RestRig standing(double width, double leg, double arm) {
    preview::RestRig rig;
    auto& p = rig.joints;
    p[0] = V(0, 2 * leg + .16, 0);
    p[1] = p[0] + V(0, .09, -.04);
    p[2] = p[1] + V(0, .1, .02);
    p[3] = p[2] + V(0, .11, -.01);
    p[4] = p[3] + V(0, .24, .03);
    p[5] = p[4] + V(0, .14, .01);
    rig.ends[0] = p[5] + V(0, .15, 0);
    for (int side = 0; side < 2; ++side) {
        const int a = 6 + 4 * side, l = a + 8;
        const double sign = side ? -1 : 1;
        p[a] = p[3] + V(.03 * sign, .18, 0);
        p[a + 1] = p[a] + V(width * sign, 0, 0);
        p[a + 2] = p[a + 1] + V(.06 * sign, -arm, 0);
        p[a + 3] = p[a + 2] + V(.06 * sign, -arm, 0);
        p[l] = p[0] + V(width * .6 * sign, -.08, 0);
        p[l + 1] = p[l] + V(0, -leg, 0);
        p[l + 2] = p[l + 1] + V(0, -leg, 0);
        p[l + 3] = p[l + 2] + V(0, -.055, .16);
        rig.ends[3 + side] = p[l + 3] + V(0, 0, .07);
    }
    return rig;
}

preview::PoseTargets source() {
    const auto rig = standing(.17, .43, .28);
    preview::PoseTargets t;
    for (int i = 0; i < hm::JOINT_COUNT; ++i) t.joints[i] = rig.joints[i];
    t.headTop = rig.ends[0];
    t.leftToeEnd = rig.ends[3];
    t.rightToeEnd = rig.ends[4];
    t.shown.fill(true);
    return t;
}

void checkRigid(const preview::RestRig& rig, const preview::RigPose& pose) {
    for (int i = 0; i < hm::JOINT_COUNT; ++i) {
        const auto& r = pose.rotations[i];
        EXPECT_NEAR(cv::determinant(r), 1, 1e-9);
        EXPECT_LT(cv::norm(r.t() * r - cv::Matx33d::eye()), 1e-9);
        const int parent = hm::JOINT_PARENT[i];
        if (parent < 0) continue;
        const V local = rig.joints[i] - rig.joints[parent];
        const V bone = pose.joints[i] - pose.joints[parent];
        EXPECT_NEAR(cv::norm(local), cv::norm(bone), 1e-9) << i;
        EXPECT_LT(cv::norm(bone - pose.rotations[parent] * local), 1e-9) << i;
    }
}
} // namespace

TEST(PlayerModel, NeutralPoseReproducesCurvedRestSkeleton) {
    const auto rig = standing(.17, .43, .28);
    const auto pose = retarget(rig, source());
    checkRigid(rig, pose);
    for (int i = 0; i < hm::JOINT_COUNT; ++i)
        EXPECT_LT(cv::norm(pose.joints[i] - rig.joints[i]), 1e-9);
}

TEST(PlayerModel, DifferentBuildsKeepTheirOwnBonesAndTheSameKickDirection) {
    auto t = source();
    t.joints[15] = *t.joints[14] + V(.02, -.43, .35);
    t.joints[16] = *t.joints[15] + V(0, -.29, .1);
    t.joints[17] = *t.joints[16] + V(0, 0, .09);
    t.leftToeEnd = *t.joints[17] + V(0, -.02, .3);
    for (const auto& rig : {standing(.14, .35, .23), standing(.24, .52, .35)}) {
        const auto pose = retarget(rig, t, preview::RigMode::Fixed);
        checkRigid(rig, pose);
        EXPECT_EQ(pose.joints[0], *t.joints[0]);
        for (int j : {8, 9, 15, 16, 17}) {
            const V a = pose.joints[j] - pose.joints[j - 1];
            const V b = *t.joints[j] - *t.joints[j - 1];
            EXPECT_NEAR(a.dot(b) / (cv::norm(a) * cv::norm(b)), 1, 1e-9);
        }
        EXPECT_NEAR(cv::norm(pose.ends[3] - pose.joints[17]), .07, 1e-9);
    }
}

TEST(PlayerModel, AnUnreachableHandDoesNotResizeTheBody) {
    const auto rig = standing(.18, .44, .29);
    auto t = source();
    const auto before = retarget(rig, t);
    t.joints[9] = *t.joints[8] + (*t.joints[9] - *t.joints[8]) * 10;
    const auto after = retarget(rig, t);
    checkRigid(rig, after);
    for (int i = 0; i < hm::JOINT_COUNT; ++i)
        EXPECT_LT(cv::norm(before.joints[i] - after.joints[i]), 1e-9);
}

TEST(PlayerModel, PartialTorsoKeepsMissingLimbsRelativeToTheParent) {
    const auto rig = standing(.18, .48, .29);
    auto t = source();
    for (int i : {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 17}) t.joints[i].reset();
    const auto pose = retarget(rig, t);
    checkRigid(rig, pose);
    EXPECT_LT(cv::norm(pose.rotations[8] - pose.rotations[7]), 1e-9);
    EXPECT_LT(cv::norm(pose.rotations[16] - pose.rotations[15]), 1e-9);
}

TEST(PlayerModel, RejectsInvalidGeometryAndNonFiniteInput) {
    auto rig = standing(.17, .43, .28);
    auto t = source();
    t.headTop = V(NAN, 0, 0);
    EXPECT_THROW(retarget(rig, t), std::invalid_argument);
    t = source();
    t.joints[14] = t.joints[18];
    EXPECT_THROW(retarget(rig, t), std::invalid_argument);
    rig.joints[9] = rig.joints[8];
    EXPECT_THROW(retarget(rig, source()), std::invalid_argument);
}

TEST(PlayerModel, SurfaceCorrectionProtectsSeamsAndLeavesRigidMotionAlone) {
    struct Face { int v[3]; };
    const std::vector<cv::Vec3f> rest{{0, 0, 0}, {.04f, 0, 0}, {0, .04f, 0}, {.04f, 0, 0}};
    preview::SurfaceConstraints surface;
    surface.prepare(rest, std::vector<Face>{{0, 1, 2}, {0, 2, 3}});
    auto moved = rest;
    for (auto& v : moved) v += cv::Vec3f(.3f, .7f, .1f);
    const auto before = moved;
    surface.relax(moved);
    EXPECT_EQ(moved, before);
    moved[1][0] += .08f;
    moved[3] = moved[1];
    surface.relax(moved);
    EXPECT_EQ(moved[1], moved[3]);
    EXPECT_LT(cv::norm(moved[1] - moved[0]), .051);
    moved.clear();
    EXPECT_THROW(surface.relax(moved), std::invalid_argument);
}

namespace {
double degreesBetween(V a, V b) {
    return std::acos(std::clamp(a.dot(b) / (cv::norm(a) * cv::norm(b)), -1., 1.)) * 180 / CV_PI;
}
} // namespace

TEST(PlayerModel, LimitsFoldedLimbsEvenWhenEndCoincidesWithOrigin) {
    auto t = source();
    for (int start : {7, 11, 14, 18}) t.joints[start + 2] = t.joints[start];
    const auto rig = standing(.17, .43, .28);
    const auto pose = retarget(rig, t);
    checkRigid(rig, pose);
    const auto& p = pose.joints;
    for (int i : {7, 11, 14, 18}) {
        EXPECT_NEAR(degreesBetween(p[i + 1] - p[i], p[i + 2] - p[i + 1]), i < 14 ? 150 : 155, 1.e-6);
    }
}

TEST(PlayerModel, CorrectsBackwardsKneeAndPreservesRoot) {
    auto t = source();
    t.joints[15] = *t.joints[14] + V(0, -.36, -.2);
    t.joints[16] = *t.joints[14] + V(0, -.72, 0);
    const auto rig = standing(.17, .43, .28);
    const auto pose = retarget(rig, t);
    checkRigid(rig, pose);
    EXPECT_EQ(pose.joints[0], *t.joints[0]);
    EXPECT_GT(pose.joints[15][2], pose.joints[14][2]);
}

TEST(PlayerModel, BoundsHeadAndBootSwingInParentSpace) {
    auto t = source();
    t.joints[5] = *t.joints[4] + V(.05, -.16, 0);
    t.headTop = *t.joints[5] + V(0, -.16, .02);
    t.joints[17] = *t.joints[16] + V(.02, 0, -.16);
    t.leftToeEnd = *t.joints[17] + V(0, -.2, 0);
    const auto rig = standing(.17, .43, .28);
    const auto pose = retarget(rig, t);
    checkRigid(rig, pose);
    for (int j : {4, 5, 16, 17}) {
        const V offset = (j == 5 ? *rig.ends[0] : j == 17 ? *rig.ends[3] : rig.joints[j + 1]) - rig.joints[j];
        EXPECT_LE(degreesBetween(pose.rotations[j - 1] * offset, pose.rotations[j] * offset),
                  (j == 16 ? 55 : j == 17 ? 45 : 40) + 1.e-6);
    }
}

TEST(PlayerModel, ImprovesReachOnDifferentBuildsWithoutChangingBoneLengths) {
    auto t = source();
    t.joints[15] = *t.joints[14] + V(0, -.32, .25);
    t.joints[16] = *t.joints[14] + V(0, -.64, 0);
    for (const auto& rig : {standing(.14, .35, .23), standing(.24, .52, .35)}) {
        const auto fixed = retarget(rig, t, preview::RigMode::Fixed);
        const auto pose = retarget(rig, t);
        checkRigid(rig, pose);
        EXPECT_LT(cv::norm(pose.joints[16] - *t.joints[16]), cv::norm(fixed.joints[16] - *t.joints[16]));
    }
}
