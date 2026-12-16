// The preview's player model loader refuses files it cannot use, with a reason.
#include "../tools/PlayerModel.h"
#include "../tools/RotationSkin.h"
#include "../tools/SurfaceConstraints.h"

#include <gtest/gtest.h>

#include <tuple>

#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>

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

// ---------------------------------------------------------------------------
// Posing by rotations (C4): a tiny skinned character written as a real .glb.

namespace {

/// Kinetica's 22 joints and the five end points, glTF axes (y up, facing +z,
/// left on +x), arms in an A-pose.
std::vector<std::pair<std::string, cv::Vec3d>> tinySkeleton() {
    const double s = std::sqrt(0.5);
    std::vector<std::pair<std::string, cv::Vec3d>> j = {
        {"Hips", {0, 0.96, 0}}, {"Spine", {0, 1.06, 0}}, {"Spine1", {0, 1.2, 0}}, {"Spine2", {0, 1.36, 0}},
        {"Neck", {0, 1.5, 0}}, {"Head", {0, 1.6, 0}}};
    for (const double side : {1.0, -1.0}) {
        const std::string n = side > 0 ? "Left" : "Right";
        const cv::Vec3d arm(side * 0.18, 1.45, 0), dir(side * s, -s, 0);
        j.push_back({n + "Shoulder", {side * 0.05, 1.45, 0}});
        j.push_back({n + "Arm", arm});
        j.push_back({n + "ForeArm", arm + 0.30 * dir});
        j.push_back({n + "Hand", arm + 0.57 * dir});
    }
    for (const double side : {1.0, -1.0}) {
        const std::string n = side > 0 ? "Left" : "Right";
        j.push_back({n + "UpLeg", {side * 0.1, 0.96, 0}});
        j.push_back({n + "Leg", {side * 0.1, 0.51, 0}});
        j.push_back({n + "Foot", {side * 0.1, 0.08, 0}});
        j.push_back({n + "ToeBase", {side * 0.1, 0.02, 0.12}});
    }
    j.push_back({"HeadTop", {0, 1.8, 0}});
    j.push_back({"LeftHandEnd", cv::Vec3d(0.18, 1.45, 0) + 0.65 * cv::Vec3d(s, -s, 0)});
    j.push_back({"RightHandEnd", cv::Vec3d(-0.18, 1.45, 0) + 0.65 * cv::Vec3d(-s, -s, 0)});
    j.push_back({"LeftToeEnd", {0.1, 0.02, 0.18}});
    j.push_back({"RightToeEnd", {-0.1, 0.02, 0.18}});
    return j;
}

/// A .glb with one small triangle around each joint, skinned fully to it.
/// With blendForearm, the left forearm's triangle follows the forearm and the
/// upper arm half each, like skin at an elbow.
std::string tinyCharacter(bool blendForearm = false) {
    const auto joints = tinySkeleton();
    std::string bin;
    auto f32 = [&](double v) { const float f = static_cast<float>(v); bin.append(reinterpret_cast<const char*>(&f), 4); };
    // Inverse bind matrices (column-major), 22 joints.
    for (int k = 0; k < 22; ++k) {
        const auto& p = joints[static_cast<std::size_t>(k)].second;
        for (double v : {1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -p[0], -p[1], -p[2], 1.}) f32(v);
    }
    const std::size_t positionsAt = bin.size();
    for (int k = 0; k < 22; ++k) {
        const auto& p = joints[static_cast<std::size_t>(k)].second;
        for (const cv::Vec3d d : {cv::Vec3d(0.03, 0, 0), cv::Vec3d(0, 0.03, 0.01), cv::Vec3d(0, 0, 0.03)})
            for (int a = 0; a < 3; ++a) f32(p[a] + d[a]);
    }
    const std::size_t jointsAt = bin.size();
    const int blended = blendForearm ? 8 : -1;   // LeftForeArm, shared with LeftArm (7)
    for (int k = 0; k < 22; ++k)
        for (int v = 0; v < 3; ++v)
            bin += k == blended ? std::string{8, 7, 0, 0} : std::string{static_cast<char>(k), 0, 0, 0};
    const std::size_t weightsAt = bin.size();
    for (int k = 0; k < 22; ++k)
        for (int v = 0; v < 3; ++v) {
            if (k == blended) f32(0.5), f32(0.5), f32(0), f32(0);
            else f32(1), f32(0), f32(0), f32(0);
        }
    nlohmann::json doc = {{"asset", {{"version", "2.0"}}}};
    auto& nodes = doc["nodes"] = nlohmann::json::array();
    std::vector<int> skin;
    for (std::size_t k = 0; k < joints.size(); ++k) {
        const auto& [name, p] = joints[k];
        nodes.push_back({{"name", name}, {"translation", {p[0], p[1], p[2]}}});
        if (k < 22) skin.push_back(static_cast<int>(k));
    }
    nodes.push_back({{"name", "body"}, {"mesh", 0}, {"skin", 0}});
    doc["skins"] = {{{"joints", skin}, {"inverseBindMatrices", 0}}};
    doc["buffers"] = {{{"byteLength", bin.size()}}};
    doc["bufferViews"] = {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", positionsAt}},
                          {{"buffer", 0}, {"byteOffset", positionsAt}, {"byteLength", jointsAt - positionsAt}},
                          {{"buffer", 0}, {"byteOffset", jointsAt}, {"byteLength", weightsAt - jointsAt}},
                          {{"buffer", 0}, {"byteOffset", weightsAt}, {"byteLength", bin.size() - weightsAt}}};
    doc["accessors"] = {{{"bufferView", 0}, {"componentType", 5126}, {"count", 22}, {"type", "MAT4"}},
                        {{"bufferView", 1}, {"componentType", 5126}, {"count", 66}, {"type", "VEC3"}},
                        {{"bufferView", 2}, {"componentType", 5121}, {"count", 66}, {"type", "VEC4"}},
                        {{"bufferView", 3}, {"componentType", 5126}, {"count", 66}, {"type", "VEC4"}}};
    doc["meshes"] = {{{"primitives", {{{"attributes", {{"POSITION", 1}, {"JOINTS_0", 2}, {"WEIGHTS_0", 3}}}}}}}};
    std::string json = doc.dump();
    while (json.size() % 4) json += ' ';
    while (bin.size() % 4) bin += '\0';
    std::string out = "glTF";
    auto u32 = [&](std::uint32_t v) { out.append(reinterpret_cast<const char*>(&v), 4); };
    u32(2);
    u32(static_cast<std::uint32_t>(12 + 8 + json.size() + 8 + bin.size()));
    u32(static_cast<std::uint32_t>(json.size()));
    out += "JSON" + json;
    u32(static_cast<std::uint32_t>(bin.size()));
    out += std::string("BIN\0", 4) + bin;
    return writeFile(blendForearm ? "kinetica_tiny_character_elbow.glb" : "kinetica_tiny_character.glb", out);
}

cv::Matx33d turn(const cv::Vec3d& axis, double degrees) {
    cv::Mat r;
    cv::Rodrigues(cv::Mat(axis / cv::norm(axis) * (degrees * CV_PI / 180.0)), r);
    return cv::Matx33d(r);
}

} // namespace

TEST(PlayerModelRotations, RigProfileIsValidAndNamesEachBonesAim) {
    const preview::PlayerModel model(tinyCharacter());
    const auto rig = model.rigProfile();
    EXPECT_EQ(rig.problem(), "");
    EXPECT_EQ(rig.aimNames[static_cast<std::size_t>(rig.index("Head"))], "HeadTop");
    EXPECT_EQ(rig.aimNames[static_cast<std::size_t>(rig.index("LeftHand"))], "LeftHandEnd");
    EXPECT_EQ(rig.aimNames[static_cast<std::size_t>(rig.index("LeftArm"))], "LeftForeArm");
    // glTF axes: forward +z, left +x, up +y.
    const Eigen::Matrix3d f = rig.bodyFrame();
    EXPECT_NEAR(f(2, 0), 1.0, 1e-12);
    EXPECT_NEAR(f(0, 1), 1.0, 1e-12);
    EXPECT_NEAR(f(1, 2), 1.0, 1e-12);
}

TEST(PlayerModelRotations, IdentityIsTheRestPoseAndARigidTurnMovesEverythingRigidly) {
    const preview::PlayerModel model(tinyCharacter());
    std::array<bool, hm::JOINT_COUNT> shown;
    shown.fill(true);
    std::array<cv::Matx33d, hm::JOINT_COUNT> g;
    g.fill(cv::Matx33d::eye());
    const cv::Vec3d hipsRest = model.restJoints()[0];
    const auto rest = model.poseRotations(g, hipsRest, shown);
    for (std::size_t v = 0; v < rest.positions.size(); ++v)
        EXPECT_LT(cv::norm(cv::Vec3d(rest.positions[v]) - cv::Vec3d(model.restPositions()[v])), 1e-6);
    EXPECT_LT(rest.stretch[2], 1e-6f);

    const cv::Matx33d r = turn({0.2, 1.0, -0.3}, 75);
    g.fill(r);
    const cv::Vec3d hips(1.5, -2.0, 0.9);
    const auto posed = model.poseRotations(g, hips, shown);
    for (std::size_t v = 0; v < posed.positions.size(); ++v) {
        const cv::Vec3d want = r * (cv::Vec3d(model.restPositions()[v]) - hipsRest) + hips;
        EXPECT_LT(cv::norm(cv::Vec3d(posed.positions[v]) - want), 1e-5);
    }
    for (int j = 1; j < hm::JOINT_COUNT; ++j) {
        const auto p = static_cast<std::size_t>(hm::JOINT_PARENT[j]);
        EXPECT_NEAR(cv::norm(posed.joints[static_cast<std::size_t>(j)] - posed.joints[p]),
                    cv::norm(model.restJoints()[static_cast<std::size_t>(j)] - model.restJoints()[p]), 1e-9);
    }
}

TEST(PlayerModelRotations, ForearmTwistTurnsOnlyItsOwnSkinAndLeavesTheWristInPlace) {
    const preview::PlayerModel model(tinyCharacter());
    std::array<bool, hm::JOINT_COUNT> shown;
    shown.fill(true);
    std::array<cv::Matx33d, hm::JOINT_COUNT> g;
    g.fill(cv::Matx33d::eye());
    const auto& J = model.restJoints();
    const int fore = 8, hand = 9;   // LeftForeArm, LeftHand
    g[fore] = turn(J[hand] - J[fore], 90);
    const auto posed = model.poseRotations(g, J[0], shown);
    EXPECT_LT(cv::norm(posed.joints[hand] - J[hand]), 1e-12);   // the wrist does not move
    // The forearm's triangle (vertices 24..26) turned about the bone; the hand's did not.
    double moved = 0;
    for (std::size_t v = 24; v < 27; ++v)
        moved = std::max(moved, cv::norm(cv::Vec3d(posed.positions[v]) - cv::Vec3d(model.restPositions()[v])));
    EXPECT_GT(moved, 0.01);
    for (std::size_t v = 27; v < 30; ++v)
        EXPECT_LT(cv::norm(cv::Vec3d(posed.positions[v]) - cv::Vec3d(model.restPositions()[v])), 1e-6);
}

TEST(PlayerModelRotations, RefusesMatricesThatAreNotRotations) {
    const preview::PlayerModel model(tinyCharacter());
    std::array<bool, hm::JOINT_COUNT> shown;
    shown.fill(true);
    std::array<cv::Matx33d, hm::JOINT_COUNT> g;
    g.fill(cv::Matx33d::eye());
    g[5] = cv::Matx33d(1, 0, 0, 0, 1, 0, 0, 0, -1);   // a mirror
    EXPECT_THROW(model.poseRotations(g, model.restJoints()[0], shown), std::invalid_argument);
    g[5] = cv::Matx33d::eye() * 1.1;
    EXPECT_THROW(model.poseRotations(g, model.restJoints()[0], shown), std::invalid_argument);
    g[5] = cv::Matx33d::eye();
    EXPECT_THROW(model.poseRotations(g, {0, std::nan(""), 0}, shown), std::invalid_argument);
}

namespace {

/// Distance from p to the line through a along d.
double fromLine(const cv::Vec3d& p, const cv::Vec3d& a, const cv::Vec3d& d) {
    const cv::Vec3d u = d / cv::norm(d);
    const cv::Vec3d off = p - a;
    return cv::norm(off - u * off.dot(u));
}

} // namespace

TEST(PlayerModelSkinning, DualQuaternionMatchesLinearForSkinOnOneJoint) {
    const preview::PlayerModel linear(tinyCharacter()), dq(tinyCharacter(), preview::RigMode::Constrained,
                                                            preview::Skinning::DualQuaternion);
    EXPECT_EQ(dq.skinning(), preview::Skinning::DualQuaternion);
    std::array<bool, hm::JOINT_COUNT> shown;
    shown.fill(true);
    std::array<cv::Matx33d, hm::JOINT_COUNT> g;
    for (int j = 0; j < hm::JOINT_COUNT; ++j) g[static_cast<std::size_t>(j)] = turn({std::sin(j), 1.0, std::cos(3.0 * j)}, 17.0 * j - 150);
    const cv::Vec3d hips(0.4, 0.9, -1.2);
    const auto a = linear.poseRotations(g, hips, shown), b = dq.poseRotations(g, hips, shown);
    ASSERT_EQ(a.positions.size(), b.positions.size());
    for (std::size_t v = 0; v < a.positions.size(); ++v) {
        EXPECT_LT(cv::norm(cv::Vec3d(a.positions[v]) - cv::Vec3d(b.positions[v])), 1e-5);
        EXPECT_LT(cv::norm(cv::Vec3d(a.normals[v]) - cv::Vec3d(b.normals[v])), 1e-5);
    }
}

TEST(PlayerModelSkinning, HalfTwistedElbowKeepsItsThicknessWithDualQuaternions) {
    // Twist the forearm half a turn about its own bone. Skin shared half and
    // half with the upper arm should end up a quarter turn round, the same
    // distance from the bone. Averaging the two transforms (linear) instead
    // collapses it onto the bone: the "candy wrapper".
    const std::string path = tinyCharacter(true);
    const preview::PlayerModel linear(path), dq(path, preview::RigMode::Constrained, preview::Skinning::DualQuaternion);
    std::array<bool, hm::JOINT_COUNT> shown;
    shown.fill(true);
    std::array<cv::Matx33d, hm::JOINT_COUNT> g;
    g.fill(cv::Matx33d::eye());
    const auto& J = dq.restJoints();
    const cv::Vec3d axis = J[9] - J[8];
    g[8] = turn(axis, 180);
    const auto a = linear.poseRotations(g, J[0], shown), b = dq.poseRotations(g, J[0], shown);
    EXPECT_LT(a.thickness[2], 0.01f);    // the measure sees the collapse
    EXPECT_GT(b.thickness[2], 0.999f);
    EXPECT_EQ(a.skinning, preview::Skinning::Linear);
    EXPECT_EQ(b.skinning, preview::Skinning::DualQuaternion);
    for (std::size_t v = 24; v < 27; ++v) {
        const double rest = fromLine(cv::Vec3d(dq.restPositions()[v]), J[8], axis);
        ASSERT_GT(rest, 0.005);
        EXPECT_LT(fromLine(cv::Vec3d(a.positions[v]), J[8], axis), 1e-6);
        EXPECT_NEAR(fromLine(cv::Vec3d(b.positions[v]), J[8], axis), rest, 1e-6);
        const cv::Vec3d quarter = turn(axis, 90) * (cv::Vec3d(dq.restPositions()[v]) - J[8]) + J[8];
        const cv::Vec3d otherQuarter = turn(axis, -90) * (cv::Vec3d(dq.restPositions()[v]) - J[8]) + J[8];
        EXPECT_LT(std::min(cv::norm(cv::Vec3d(b.positions[v]) - quarter), cv::norm(cv::Vec3d(b.positions[v]) - otherQuarter)), 1e-5);
    }
}

TEST(PlayerModelSkinning, OppositeSignedTurnsBlendTheShortWayRound) {
    // Upper arm +10 degrees about the forearm's axis, forearm -160 about it:
    // 170 degrees apart the short way, so skin shared half and half belongs at
    // -75 degrees. Their quaternions come out with opposite signs, so a blend
    // that does not line the signs up goes the long way round, to +105.
    const std::string path = tinyCharacter(true);
    const preview::PlayerModel dq(path, preview::RigMode::Constrained, preview::Skinning::DualQuaternion);
    std::array<bool, hm::JOINT_COUNT> shown;
    shown.fill(true);
    std::array<cv::Matx33d, hm::JOINT_COUNT> g;
    g.fill(cv::Matx33d::eye());
    const auto& J = dq.restJoints();
    const cv::Vec3d axis = J[9] - J[8];
    g[7] = turn(axis, 10);
    g[8] = turn(axis, -160);
    const auto posed = dq.poseRotations(g, J[0], shown);
    for (std::size_t v = 24; v < 27; ++v) {
        const cv::Vec3d elbow = posed.joints[8];   // both bones turn about a line through it
        const cv::Vec3d want = turn(axis, -75) * (cv::Vec3d(dq.restPositions()[v]) - J[8]) + elbow;
        EXPECT_LT(cv::norm(cv::Vec3d(posed.positions[v]) - want), 1e-5);
    }
}

TEST(PlayerModelSkinning, FittedKitPreservesRigidMotionAndLimitsSeamStrain) {
    struct Face { int v[3]; };
    std::vector<cv::Vec3f> rest{{0,0,0}, {.03f,0,0}, {0,.03f,0}, {0,0,0}};
    preview::SurfaceConstraints surface;
    surface.prepare(rest, std::vector<Face>{{0,1,2}, {3,2,1}});
    surface.orderForSkinning();
    preview::RotationSkin skin;
    skin.prepare(surface, .09);
    struct QuarterTurn {
        cv::Vec3d turn(const cv::Vec3d& p) const { return {-p[1], p[0], p[2]}; }
    };
    std::vector<QuarterTurn> turns(4);
    auto posed = rest;
    for (auto& p : posed) p = cv::Vec3f(-p[1]+1, p[0]+2, p[2]);
    auto rigid = posed;
    skin.pose(surface, rest, turns, posed);
    surface.constrain(posed, {});
    for (int i = 0; i < 4; ++i) EXPECT_LT(cv::norm(posed[i]-rigid[i]), 1e-5);
    posed[1][1] += .03f;
    std::array<float, 2> ratios;
    surface.stretch(posed, nullptr, &ratios);
    EXPECT_NEAR(ratios[1], 2, 1e-4);
    skin.pose(surface, rest, turns, posed);
    EXPECT_LT(surface.stretch(posed)[2], .1f);
    posed[1][1] += .02f;
    surface.constrain(posed, {});
    EXPECT_LT(surface.stretch(posed)[2], .02f);
    EXPECT_EQ(posed[0], posed[3]);
    turns.pop_back();
    EXPECT_THROW(skin.pose(surface, rest, turns, posed), std::invalid_argument);
}

TEST(PlayerModelSkinning, FittedPlayerUsesItsOwnSkinSolver) {
    const auto path = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "assets/player_model/player_rigged.glb";
    ASSERT_TRUE(std::filesystem::exists(path));
    preview::PlayerModel player(path.string(), preview::RigMode::Constrained, preview::Skinning::DualQuaternion);
    std::array<cv::Matx33d, hm::JOINT_COUNT> rotations;
    rotations.fill(cv::Matx33d::eye());
    std::array<bool, hm::JOINT_COUNT> shown;
    shown.fill(true);
    const auto pose = player.poseRotations(rotations, player.restJoints()[0], shown);
    ASSERT_TRUE(pose.beforeFit.has_value());
    EXPECT_LT(pose.stretch[1], .001);
    EXPECT_NEAR(pose.edgeRatio[1], 1., .005);
}

TEST(PlayerModelBoots, SoleMarkersSitUnderEachBootFromHeelToToe) {
    const auto path = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "assets/player_model/player_rigged.glb";
    ASSERT_TRUE(std::filesystem::exists(path));
    const preview::PlayerModel player(path.string());
    const auto boots = player.bootMarkers();
    const auto& j = player.restJoints();
    // Model axes: y up, facing +z, left on +x.
    for (const auto& [boot, foot, toe, side] :
         {std::tuple{boots.left, 16, 17, 1.0}, std::tuple{boots.right, 20, 21, -1.0}}) {
        EXPECT_LT(boot.heel[2], j[foot][2]);        // heel behind the ankle
        EXPECT_GT(boot.toe[2], j[toe][2]);          // toe in front of the ball
        EXPECT_GT(boot.toe[2] - boot.heel[2], .2);  // a boot is about 25-30 cm long
        EXPECT_LT(boot.toe[2] - boot.heel[2], .36);
        EXPECT_NEAR(boot.heel[1], boot.toe[1], .006);   // both on the sole (the body leans a little from y)
        EXPECT_LT(boot.heel[1], j[foot][1] - .04);
        EXPECT_GT(side * boot.heel[0], 0.0);
        EXPECT_GT(side * boot.toe[0], 0.0);
    }
    EXPECT_THROW(preview::PlayerModel(tinyCharacter()).bootMarkers(), std::runtime_error);   // one tiny triangle per foot
}

// The ball and cones (--ball) are drawn by the same renderer as the player:
// shaded in their own colours, hidden behind whatever is nearer the viewer.
namespace {
cv::Point projected(const preview::BodyView& v, const V& p) {
    const V r = cv::normalize(v.right), u = cv::normalize(v.up);
    return {cvRound(v.origin.x + v.pixelsPerMetre * p.dot(r)), cvRound(v.origin.y - v.pixelsPerMetre * p.dot(u))};
}
cv::Mat drawProps(const preview::PlayerModel& model, std::vector<preview::SceneProp> props) {
    cv::Mat panel(460, 312, CV_8UC3, cv::Scalar(36, 28, 22));
    preview::PosedModel posed;   // no body: only the floor and the props
    posed.props = std::move(props);
    preview::BodyView view;
    view.origin = {156, 300};
    model.draw(panel, posed, view);
    return panel;
}
} // namespace

TEST(PlayerModelProps, BallAndConeAreDrawnInTheirOwnColoursAndOccludeEachOther) {
    const preview::PlayerModel model(tinyCharacter());
    preview::BodyView view;
    view.origin = {156, 300};
    preview::SceneProp ball;
    ball.at = V(0, 0, 0.11);
    preview::SceneProp cone;
    cone.kind = preview::SceneProp::Kind::Cone;
    cone.radius = 0.12, cone.height = 0.1;
    cone.colour = V(0.0, 0.4, 1.0);   // orange (BGR)
    cone.at = V(0.8, 0.6, 0);

    const cv::Mat empty = drawProps(model, {});
    const cv::Mat both = drawProps(model, {ball, cone});
    const cv::Point b = projected(view, ball.at), c = projected(view, cone.at + V(0, 0, 0.04));
    // The ball is white or black panels, never the floor; the cone is orange.
    const cv::Vec3b ballPx = both.at<cv::Vec3b>(b), conePx = both.at<cv::Vec3b>(c);
    double brightest = 0, floorBrightest = 0;   // white panels round the centre; the floor has none
    for (int dy = -6; dy <= 6; ++dy)
        for (int dx = -6; dx <= 6; ++dx) {
            const cv::Vec3b p = both.at<cv::Vec3b>(b + cv::Point(dx, dy)), q = empty.at<cv::Vec3b>(b + cv::Point(dx, dy));
            brightest = std::max(brightest, (p[0] + p[1] + p[2]) / 3.0);
            floorBrightest = std::max(floorBrightest, (q[0] + q[1] + q[2]) / 3.0);
        }
    EXPECT_GT(brightest, 150.0);
    EXPECT_LT(floorBrightest, 110.0);
    EXPECT_LT(std::abs(int(ballPx[0]) - int(ballPx[2])), 25);   // grey: no hue
    EXPECT_GT(int(conePx[2]), int(conePx[0]) + 60);              // red over blue: the cone's own colour
    // Far from both, nothing changes (apart from soft shadows near them).
    EXPECT_EQ(both.at<cv::Vec3b>(20, 20), empty.at<cv::Vec3b>(20, 20));

    // A cone right in front of the ball (towards the viewer) hides its centre.
    const V towards = -cv::normalize(cv::normalize(view.up).cross(cv::normalize(view.right)));
    preview::SceneProp shield = cone;
    shield.radius = 0.3, shield.height = 0.5;
    shield.at = ball.at + towards * 0.6;
    shield.at[2] = 0;
    const cv::Mat hidden = drawProps(model, {ball, shield});
    const cv::Vec3b front = hidden.at<cv::Vec3b>(b);
    EXPECT_GT(int(front[2]), int(front[0]) + 60) << "the ball shows through the cone in front of it";
}
