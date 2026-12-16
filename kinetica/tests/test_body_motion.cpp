// Tests for BodyMotion (reading the 3D body model's output) and
// BodyMotionLifter (putting that body on the pitch).
//
// The lifter is tested the same way as GroundLifter: a player whose every
// joint is at a known place in metres, a camera whose parameters are known
// exactly, and a body model that sees the player wrongly in the ways a real
// one does — too small and too close, or right in size but wrong in distance
// by a different amount every frame. The lifter gets only what the model
// would give it, and must hand back the metres we started from.

#include <gtest/gtest.h>

#include "Kinetica/pitch/BodyMotion.h"
#include "Kinetica/pitch/BodyMotionLifter.h"
#include "Kinetica/pitch/CameraPose.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <string>
#include <vector>

using namespace hm;
using namespace hm::pitch;

namespace {

CameraPose broadcastCamera() {
    CameraPose p;
    p.x = 0.0f;
    p.y = -45.0f;
    p.z = 13.0f;
    p.pan = 0.2f;
    p.tilt = std::atan2(13.0f, 50.0f);
    p.roll = 0.01f;
    p.focalPx = 3400.0f;
    p.principalX = 960.0f;
    p.principalY = 540.0f;
    return p;
}

MotionCamera motionCamera(const CameraPose& pose) {
    MotionCamera c;
    c.calibrated = true;
    c.focalPx = pose.focalPx;
    c.principalX = pose.principalX;
    c.principalY = pose.principalY;
    c.centre = {pose.x, pose.y, pose.z};
    c.worldToCamera = *worldToCameraRotation(pose);
    return c;
}

/// A footballer standing on the left foot with the right leg swinging
/// through, as offsets across and along the pitch and heights, in metres.
struct BodyJoint {
    const char* name;
    double across, along, height;
};
const std::vector<BodyJoint> kBody = {
    {"Hips", 0.0, 0.0, 1.00},          {"Spine1", 0.0, 0.0, 1.10},
    {"Spine2", 0.0, 0.0, 1.22},        {"Chest", 0.0, 0.0, 1.36},
    {"Neck1", 0.0, 0.0, 1.52},         {"Head", 0.0, 0.0, 1.66},
    {"LeftShoulder", -0.06, 0.0, 1.46}, {"LeftArm", -0.19, 0.0, 1.44},
    {"LeftForeArm", -0.22, 0.05, 1.16}, {"LeftHand", -0.22, 0.15, 0.94},
    {"RightShoulder", 0.06, 0.0, 1.46}, {"RightArm", 0.19, 0.0, 1.44},
    {"RightForeArm", 0.22, -0.05, 1.16}, {"RightHand", 0.22, -0.12, 0.94},
    {"LeftLeg", -0.10, 0.0, 0.95},     {"LeftShin", -0.11, 0.02, 0.52},
    {"LeftFoot", -0.11, 0.0, 0.09},    {"LeftToeBase", -0.11, 0.14, 0.03},
    {"RightLeg", 0.10, 0.0, 0.95},     {"RightShin", 0.11, -0.15, 0.55},
    {"RightFoot", 0.12, -0.32, 0.22},  {"RightToeBase", 0.12, -0.42, 0.18},
};
constexpr double kTrueHeight = 1.85;
constexpr double kAnkleAboveSole = 0.09;
constexpr double kToeAboveSole = 0.03;

using Point = std::array<double, 3>;

/// The true body on frame t: planted on the left foot at (10, 5), the upper
/// body leaning a little further forward every frame, and `lift` metres off
/// the ground.
std::vector<Point> trueBody(int t, double lift = 0.0) {
    std::vector<Point> out;
    for (const auto& j : kBody) {
        const bool upper = j.height > 0.6 && std::string(j.name) != "LeftShin";
        out.push_back({10.0 + j.across, 5.0 + j.along + (upper ? 0.02 * t : 0.0), j.height + lift});
    }
    return out;
}

Point toCamera(const MotionCamera& c, const Point& x) {
    const auto& m = c.worldToCamera;
    const double d[3] = {x[0] - c.centre[0], x[1] - c.centre[1], x[2] - c.centre[2]};
    return {m[0] * d[0] + m[1] * d[1] + m[2] * d[2], m[3] * d[0] + m[4] * d[1] + m[5] * d[2],
            m[6] * d[0] + m[7] * d[1] + m[8] * d[2]};
}

/// What a body model reports for the true body: everything `smaller` times
/// too small and too close, and the hips a further `depthError` too far.
std::vector<Point> modelView(const MotionCamera& c, const std::vector<Point>& body, double smaller,
                             double depthError = 0.0) {
    const Point hips = toCamera(c, body[0]);
    std::vector<Point> out;
    for (const auto& x : body) {
        const Point p = toCamera(c, x);
        Point q;
        for (int i = 0; i < 3; ++i) q[i] = ((1.0 + depthError) * hips[i] + (p[i] - hips[i])) / smaller;
        out.push_back(q);
    }
    return out;
}

BodyMotion emptyMotion(double smaller) {
    BodyMotion m;
    m.fps = 25.0;
    m.width = 1920;
    m.height = 1080;
    for (const auto& j : kBody) m.jointNames.emplace_back(j.name);
    m.contactJoints = {"LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase", "LeftHand", "RightHand"};
    m.restStandingHeight = kTrueHeight / smaller;
    m.restHeightAboveSole = {{"LeftFoot", kAnkleAboveSole / smaller},
                             {"LeftToeBase", kToeAboveSole / smaller},
                             {"RightFoot", kAnkleAboveSole / smaller},
                             {"RightToeBase", kToeAboveSole / smaller}};
    return m;
}

void addFrame(BodyMotion& m, int t, const MotionCamera& camera, const std::vector<Point>& joints,
              bool leftPlanted) {
    BodyMotionFrame f;
    f.frame = 1000 + t;
    f.box = BBox{900.0f, 400.0f, 60.0f, 160.0f, 1.0f};
    f.camera = camera;
    f.jointsCamera = joints;
    const float p = leftPlanted ? 0.95f : 0.02f;
    f.contact = {p, p, 0.02f, 0.02f, 0.0f, 0.0f};
    m.frames.push_back(f);
}

double distance(const Vec3& a, const Point& b) {
    return std::sqrt((a.x - b[0]) * (a.x - b[0]) + (a.y - b[1]) * (a.y - b[1]) +
                     (a.z - b[2]) * (a.z - b[2]));
}

} // namespace

TEST(BodyMotionLifter, PlacesAPlayerTheModelThoughtWasSmallerAndCloser) {
    // The commonest error: the model's player is too small, and so too close
    // to make the same picture. Only the grass can tell.
    const double smaller = 1.12;
    const auto camera = motionCamera(broadcastCamera());
    auto motion = emptyMotion(smaller);
    for (int t = 0; t < 5; ++t) addFrame(motion, t, camera, modelView(camera, trueBody(t), smaller), true);

    std::string why;
    const auto placed = BodyMotionLifter().place(motion, &why);
    ASSERT_TRUE(placed.has_value()) << why;
    EXPECT_NEAR(placed->bodyScale, smaller, 1e-6);
    EXPECT_NEAR(placed->standingHeight, kTrueHeight, 1e-6);
    EXPECT_EQ(placed->placedFrames, 5);
    EXPECT_EQ(placed->contactFrames, 5);
    for (int t = 0; t < 5; ++t) {
        const auto& frame = placed->frames[static_cast<std::size_t>(t)];
        ASSERT_TRUE(frame.placed);
        EXPECT_NEAR(frame.depthCorrection, 1.0, 1e-6);
        const auto truth = trueBody(t);
        for (std::size_t j = 0; j < truth.size(); ++j) {
            EXPECT_LT(distance(frame.joints[j], truth[j]), 2e-4) << kBody[j].name << " frame " << t;
            // Every joint still lands on the pixel the model saw it at.
            const auto seen = projectThrough(camera, truth[j]);
            const auto got = projectThrough(camera, {frame.joints[j].x, frame.joints[j].y, frame.joints[j].z});
            ASSERT_TRUE(seen && got);
            EXPECT_NEAR(got->x, seen->x, 0.02);
            EXPECT_NEAR(got->y, seen->y, 0.02);
        }
    }
    // The planted foot does not move, and the measurement says so.
    ASSERT_EQ(placed->plantedSlideSpeeds.size(), 8u);  // 2 foot joints x 4 frame pairs
    for (double speed : placed->plantedSlideSpeeds) EXPECT_LT(speed, 0.01);
}

TEST(BodyMotionLifter, FixesTheModelsDistanceWithoutChangingTheBodysSize) {
    // The model has the size right on average but misjudges the distance by a
    // different amount on every frame. Scaling each frame on its own would
    // make the player grow and shrink; the lifter must keep one size and move
    // the body along its line of sight instead.
    const double smaller = 1.08;
    const double errors[] = {0.03, -0.02, 0.0, 0.01, -0.01};
    const auto camera = motionCamera(broadcastCamera());
    auto motion = emptyMotion(smaller);
    for (int t = 0; t < 5; ++t)
        addFrame(motion, t, camera, modelView(camera, trueBody(t), smaller, errors[t]), true);

    std::string why;
    const auto placed = BodyMotionLifter().place(motion, &why);
    ASSERT_TRUE(placed.has_value()) << why;
    EXPECT_NEAR(placed->bodyScale, smaller, 1e-6);
    for (int t = 0; t < 5; ++t) {
        const auto& frame = placed->frames[static_cast<std::size_t>(t)];
        EXPECT_NEAR(frame.depthCorrection, 1.0 / (1.0 + errors[t]), 1e-6);
        const auto truth = trueBody(t);
        for (std::size_t j = 0; j < truth.size(); ++j)
            EXPECT_LT(distance(frame.joints[j], truth[j]), 2e-4) << kBody[j].name << " frame " << t;
    }
}

TEST(BodyMotionLifter, KeepsAJumpOffTheGround) {
    // In the air no foot is planted, so nothing on those frames says where the
    // grass is. The lifter must not pull the body down to it: it carries the
    // distance correction across from the frames either side.
    const double smaller = 1.1;
    const auto camera = motionCamera(broadcastCamera());
    auto motion = emptyMotion(smaller);
    for (int t = 0; t < 9; ++t) {
        const bool inAir = t >= 3 && t <= 5;
        addFrame(motion, t, camera, modelView(camera, trueBody(t, inAir ? 0.4 : 0.0), smaller), !inAir);
    }
    std::string why;
    const auto placed = BodyMotionLifter().place(motion, &why);
    ASSERT_TRUE(placed.has_value()) << why;
    EXPECT_EQ(placed->contactFrames, 6);
    const auto& top = placed->frames[4];
    ASSERT_TRUE(top.placed);
    EXPECT_FALSE(top.depthFromContact);
    const auto truth = trueBody(4, 0.4);
    for (std::size_t j = 0; j < truth.size(); ++j)
        EXPECT_LT(distance(top.joints[j], truth[j]), 2e-4) << kBody[j].name;
    EXPECT_NEAR(top.joints[0].z, 1.40, 2e-4);  // hips 40 cm higher than standing
}

TEST(BodyMotionLifter, LeavesFramesWithoutACalibratedCameraOffThePitch) {
    const double smaller = 1.1;
    const auto camera = motionCamera(broadcastCamera());
    auto motion = emptyMotion(smaller);
    for (int t = 0; t < 5; ++t) addFrame(motion, t, camera, modelView(camera, trueBody(t), smaller), true);
    motion.frames[2].camera.calibrated = false;

    std::string why;
    const auto placed = BodyMotionLifter().place(motion, &why);
    ASSERT_TRUE(placed.has_value()) << why;
    EXPECT_EQ(placed->placedFrames, 4);
    EXPECT_FALSE(placed->frames[2].placed);
    EXPECT_TRUE(placed->frames[2].joints.empty());
    EXPECT_FALSE(kineticaJoints(motion, placed->frames[2]).has_value());
    // Sliding is only measured between frames that are both on the pitch.
    EXPECT_EQ(placed->plantedSlideSpeeds.size(), 4u);  // pairs 0-1 and 3-4, two joints each
}

TEST(BodyMotionLifter, RefusesWhenNoFootIsEverPlanted) {
    const auto camera = motionCamera(broadcastCamera());
    auto motion = emptyMotion(1.1);
    for (int t = 0; t < 3; ++t) addFrame(motion, t, camera, modelView(camera, trueBody(t), 1.1), false);
    std::string why;
    EXPECT_FALSE(BodyMotionLifter().place(motion, &why).has_value());
    EXPECT_NE(why.find("planted foot"), std::string::npos) << why;
}

TEST(BodyMotionLifter, RefusesASizeNoFootballerHas) {
    // A model body that would have to be 2.3 m tall to touch the grass means
    // something upstream is wrong; it must not become an animation.
    const double smaller = 1.1;
    const auto camera = motionCamera(broadcastCamera());
    auto motion = emptyMotion(smaller);
    motion.restStandingHeight = 2.3 / smaller;
    for (int t = 0; t < 3; ++t) addFrame(motion, t, camera, modelView(camera, trueBody(t), smaller), true);
    std::string why;
    EXPECT_FALSE(BodyMotionLifter().place(motion, &why).has_value());
    EXPECT_NE(why.find("2.30 m tall"), std::string::npos) << why;
}

TEST(BodyMotionLifter, MapsTheBodyModelsJointsOntoKineticasSkeleton) {
    const auto camera = motionCamera(broadcastCamera());
    auto motion = emptyMotion(1.0);
    addFrame(motion, 0, camera, modelView(camera, trueBody(0), 1.0), true);
    const auto placed = BodyMotionLifter().place(motion);
    ASSERT_TRUE(placed.has_value());
    const auto joints = kineticaJoints(motion, placed->frames[0]);
    ASSERT_TRUE(joints.has_value());
    const auto& f = placed->frames[0];
    // Kinetica's Spine is the model's Spine1; its LeftUpLeg (the hip joint)
    // is the model's LeftLeg; its LeftLeg (the knee) is the model's LeftShin.
    const auto at = [&](const char* name) { return f.joints[static_cast<std::size_t>(motion.jointIndex(name))]; };
    EXPECT_EQ((*joints)[static_cast<int>(Joint::Spine)].z, at("Spine1").z);
    EXPECT_EQ((*joints)[static_cast<int>(Joint::LeftUpLeg)].z, at("LeftLeg").z);
    EXPECT_EQ((*joints)[static_cast<int>(Joint::LeftLeg)].z, at("LeftShin").z);
    EXPECT_EQ((*joints)[static_cast<int>(Joint::RightToeBase)].y, at("RightToeBase").y);
}

TEST(BodyMotionCamera, ProjectsExactlyLikeTheCalibratedCamera) {
    const auto pose = broadcastCamera();
    const auto camera = motionCamera(pose);
    for (const Vec3 world : {Vec3{10.0f, 5.0f, 1.0f}, Vec3{-30.0f, 20.0f, 0.0f}}) {
        const auto expected = projectPoint(pose, world);
        const auto got = projectThrough(camera, {world.x, world.y, world.z});
        ASSERT_TRUE(expected && got);
        EXPECT_NEAR(got->x, expected->x, 1e-3);
        EXPECT_NEAR(got->y, expected->y, 1e-3);
    }
    EXPECT_FALSE(projectThrough(camera, {0.0, -80.0, 2.0}).has_value());  // behind the camera
}

// ---------------------------------------------------------------------------
// Reading the file tools/kinetica_gemx.py writes

namespace {

nlohmann::json validFile() {
    using nlohmann::json;
    const auto camera = motionCamera(broadcastCamera());
    json file = {{"schema", BODY_MOTION_SCHEMA},
                 {"video", {{"file", "clip.mp4"}, {"fps", 25.0}, {"width", 1920}, {"height", 1080}}},
                 {"joint_names", json::array()},
                 {"contact_joints", {"LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase", "LeftHand", "RightHand"}},
                 {"rest_standing_height_m", 1.8},
                 {"rest_height_above_sole_m", {{"LeftFoot", 0.09}, {"LeftToeBase", 0.03}}},
                 {"frames", json::array()}};
    for (const auto& j : kBody) file["joint_names"].push_back(j.name);
    for (int t = 0; t < 2; ++t) {
        json joints = json::array();
        for (const auto& p : modelView(camera, trueBody(t), 1.0)) joints.push_back({p[0], p[1], p[2]});
        file["frames"].push_back({{"frame", 500 + t},
                                  {"box_px", {900.0, 400.0, 960.0, 560.0}},
                                  {"box_source", t == 0 ? "detected" : "interpolated"},
                                  {"camera",
                                   {{"calibrated", t == 0},
                                    {"focal_px", camera.focalPx},
                                    {"principal_px", {camera.principalX, camera.principalY}},
                                    {"xyz_m", camera.centre},
                                    {"world_to_camera", camera.worldToCamera}}},
                                  {"contact_prob", {0.9, 0.8, 0.1, 0.1, 0.0, 0.0}},
                                  {"joints_cam_m", joints}});
    }
    return file;
}

} // namespace

TEST(BodyMotionFile, ReadsWhatTheGemxStageWrites) {
    std::string why;
    const auto motion = parseBodyMotion(validFile().dump(), &why);
    ASSERT_TRUE(motion.has_value()) << why;
    EXPECT_EQ(motion->fps, 25.0);
    EXPECT_EQ(motion->jointNames.size(), kBody.size());
    EXPECT_EQ(motion->jointIndex("LeftToeBase"), 17);
    EXPECT_EQ(motion->jointIndex("NoSuchJoint"), -1);
    EXPECT_EQ(motion->heightAboveSole("LeftFoot").value_or(-1.0), 0.09);
    EXPECT_FALSE(motion->heightAboveSole("RightFoot").has_value());
    ASSERT_EQ(motion->frames.size(), 2u);
    EXPECT_EQ(motion->frames[0].frame, 500);
    EXPECT_TRUE(motion->frames[0].boxDetected);
    EXPECT_FALSE(motion->frames[1].boxDetected);
    EXPECT_TRUE(motion->frames[0].camera.calibrated);
    EXPECT_FALSE(motion->frames[1].camera.calibrated);
    EXPECT_FLOAT_EQ(motion->frames[0].box.width, 60.0f);
    EXPECT_FLOAT_EQ(motion->frames[0].contact[1], 0.8f);
}

namespace {

// A body-only file: no pitch camera anywhere, upright joints on every frame.
nlohmann::json bodyOnlyFile() {
    auto file = validFile();
    file["body_only"] = true;
    for (auto& f : file["frames"]) {
        f["camera"]["calibrated"] = false;
        nlohmann::json upright = nlohmann::json::array();
        for (std::size_t j = 0; j < kBody.size(); ++j) upright.push_back({0.0, 0.0, 0.1 * double(j)});
        f["joints_upright_m"] = upright;
    }
    return file;
}

} // namespace

TEST(BodyMotionFile, ReadsABodyOnlyFile) {
    std::string why;
    const auto motion = parseBodyMotion(bodyOnlyFile().dump(), &why);
    ASSERT_TRUE(motion.has_value()) << why;
    EXPECT_TRUE(motion->bodyOnly);
    ASSERT_EQ(motion->frames.size(), 2u);
    ASSERT_EQ(motion->frames[1].jointsUpright.size(), kBody.size());
    EXPECT_DOUBLE_EQ(motion->frames[1].jointsUpright[3][2], 0.3);
}

TEST(BodyMotionFile, ANormalFileIsNotBodyOnly) {
    std::string why;
    const auto motion = parseBodyMotion(validFile().dump(), &why);
    ASSERT_TRUE(motion.has_value()) << why;
    EXPECT_FALSE(motion->bodyOnly);
}

TEST(BodyMotionFile, RefusesABodyOnlyFileThatClaimsAPitchCamera) {
    auto file = bodyOnlyFile();
    file["frames"][0]["camera"]["calibrated"] = true;
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("calibrated camera in a body-only file"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesABodyOnlyFileWithoutUprightJoints) {
    auto file = bodyOnlyFile();
    file["frames"][1].erase("joints_upright_m");
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("no upright joints"), std::string::npos) << why;

    file = bodyOnlyFile();
    file["frames"][0]["joints_upright_m"].erase(0);
    why.clear();
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("no upright joints"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesAnotherFormat) {
    auto file = validFile();
    file["schema"] = "kinetica.body_motion/2";
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("schema"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesAFrameWithTheWrongNumberOfJoints) {
    auto file = validFile();
    file["frames"][1]["joints_cam_m"].erase(0);
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("joints, expected"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesACameraThatIsNotARotation) {
    auto file = validFile();
    for (auto& v : file["frames"][0]["camera"]["world_to_camera"]) v = v.get<double>() * 2.0;
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("not a rotation"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesAJointBehindTheCamera) {
    auto file = validFile();
    file["frames"][0]["joints_cam_m"][3][2] = -1.0;
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("behind the camera"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesFramesOutOfOrder) {
    auto file = validFile();
    file["frames"][1]["frame"] = 500;
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    EXPECT_NE(why.find("out of order"), std::string::npos) << why;
}

TEST(BodyMotionFile, SaysWhichFileIsMissing) {
    std::string why;
    EXPECT_FALSE(loadBodyMotion("/no/such/motion.json", &why).has_value());
    EXPECT_NE(why.find("/no/such/motion.json"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesTimeGoingBackwardsEvenWhenFrameIdsIncrease) {
    auto file = validFile();
    file["frames"][0]["pts_ms"] = 20000.0;
    file["frames"][1]["pts_ms"] = 19960.0;
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why));
    EXPECT_NE(why.find("timestamp"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesAnUnknownBoxSourceInsteadOfCallingItInterpolated) {
    auto file = validFile();
    file["frames"][0]["box_source"] = "unknown";
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why));
    EXPECT_NE(why.find("box_source"), std::string::npos) << why;
}

TEST(BodyMotionFile, RefusesMirroredCamera) {
    auto file = validFile();
    auto& r = file["frames"][0]["camera"]["world_to_camera"];
    for (int i = 0; i < 3; ++i) r[i] = -r[i].get<double>();
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why));
    EXPECT_NE(why.find("mirrors"), std::string::npos) << why;
}

TEST(BodyMotionFile, KeepsDecoderTimeAndRejectsPartialTiming) {
    auto file = validFile();
    ASSERT_FALSE(parseBodyMotion(file.dump())->frames[0].ptsMs);
    file["frames"][0]["pts_ms"] = 20000.0;
    EXPECT_FALSE(parseBodyMotion(file.dump()));
    file["frames"][1]["pts_ms"] = 20040.25;
    auto motion = parseBodyMotion(file.dump());
    ASSERT_TRUE(motion);
    EXPECT_EQ(motion->frames[1].ptsMs, 20040.25);
    file["frames"][1]["frame"] = 501.25;
    EXPECT_FALSE(parseBodyMotion(file.dump()));
}

// ---------------------------------------------------------------------------
// GEM-X's native SOMA parameters (C3): kept exactly, or refused.

namespace {

// Two frames of the SOMA-77 layout with native parameters on both.
nlohmann::json nativeFile() {
    using nlohmann::json;
    const auto& names = somaJointNames();
    json file = {{"schema", BODY_MOTION_SCHEMA},
                 {"video", {{"file", "clip.mp4"}, {"fps", 25.0}, {"width", 1920}, {"height", 1080}}},
                 {"joint_names", names},
                 {"joint_parents", somaJointParents()},
                 {"contact_joints", {"LeftFoot", "RightFoot"}},
                 {"rest_standing_height_m", 1.7},
                 {"rest_height_above_sole_m", json::object()},
                 {"frames", json::array()}};
    for (int t = 0; t < 2; ++t) {
        json joints = json::array(), observations = json::array();
        for (std::size_t j = 0; j < names.size(); ++j) {
            joints.push_back({0.01 * double(j), -0.02 * double(j), 9.0 + 0.001 * double(j)});
            observations.push_back({900.0 + double(j), 500.0 + double(t), 0.75});
        }
        json pose = json::array();
        for (std::size_t i = 0; i < NativeSomaSample::kBodyPose; ++i) pose.push_back(0.001 * double(i) - 0.1 * t);
        file["frames"].push_back({{"frame", 2073 + t},
                                  {"pts_ms", 82920.0 + 40.0 * t},
                                  {"box_px", {659.0, 213.0, 987.0, 966.0}},
                                  {"box_source", "detected"},
                                  {"camera",
                                   {{"calibrated", false},
                                    {"focal_px", 2202.9},
                                    {"principal_px", {960.0, 540.0}},
                                    {"xyz_m", {0.0, 0.0, 0.0}},
                                    {"world_to_camera", {1, 0, 0, 0, 1, 0, 0, 0, 1}}}},
                                  {"contact_prob", {0.9, 0.1}},
                                  {"joints_cam_m", joints},
                                  {"observations_px_score", observations},
                                  {"soma_incam",
                                   {{"global_orient", {3.1, 0.05 * t, -0.02}},
                                    {"body_pose", pose},
                                    {"transl", {0.1, 0.2, 9.0}},
                                    {"identity_coeffs", std::vector<double>(NativeSomaSample::kIdentity, 0.25)},
                                    {"scale_params", std::vector<double>(NativeSomaSample::kScale, 1.0)}}}});
    }
    return file;
}

std::string refusal(const nlohmann::json& file) {
    std::string why;
    EXPECT_FALSE(parseBodyMotion(file.dump(), &why).has_value());
    return why;
}

} // namespace

TEST(NativeSoma, LayoutMatchesTheSoma77SkeletonGemxReports) {
    const auto& names = somaJointNames();
    const auto& parents = somaJointParents();
    ASSERT_EQ(names.size(), 77u);
    ASSERT_EQ(parents.size(), 77u);
    EXPECT_EQ(names[0], "Hips");
    EXPECT_EQ(parents[0], -1);
    EXPECT_EQ(names[6], "Head");
    EXPECT_EQ(names[parents[names.size() - 1]], "RightToeBase");
    // body_pose holds one axis-angle per joint after Hips.
    EXPECT_EQ(NativeSomaSample::kBodyPose, 3 * (names.size() - 1));
    for (std::size_t j = 1; j < parents.size(); ++j) EXPECT_LT(parents[j], static_cast<int>(j));
}

TEST(NativeSoma, KeepsEveryNativeValueExactly) {
    std::string why;
    const auto motion = parseBodyMotion(nativeFile().dump(), &why);
    ASSERT_TRUE(motion.has_value()) << why;
    EXPECT_TRUE(motion->hasNative);
    EXPECT_EQ(motion->jointParents, somaJointParents());
    const auto& s = motion->frames[1].native;
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->globalOrient[1], 0.05);
    EXPECT_EQ(s->bodyPose[227], 0.001 * 227 - 0.1);
    EXPECT_EQ(s->transl[2], 9.0);
    EXPECT_EQ(s->identityCoeffs[127], 0.25);
    EXPECT_EQ(s->scaleParams[56], 1.0);
    ASSERT_EQ(s->observationsPx.size(), 77u);
    EXPECT_EQ(s->observationsPx[76][0], 976.0);
    EXPECT_EQ(s->observationsPx[0][2], 0.75);
}

TEST(NativeSoma, OlderPositionOnlyFilesStillReadWithoutNative) {
    std::string why;
    const auto motion = parseBodyMotion(validFile().dump(), &why);
    ASSERT_TRUE(motion.has_value()) << why;
    EXPECT_FALSE(motion->hasNative);
    EXPECT_TRUE(motion->jointParents.empty());
    EXPECT_FALSE(motion->frames[0].native.has_value());

    auto file = nativeFile();
    for (auto& f : file["frames"]) {
        f.erase("soma_incam");
        f.erase("observations_px_score");
    }
    const auto positions = parseBodyMotion(file.dump(), &why);
    ASSERT_TRUE(positions.has_value()) << why;
    EXPECT_FALSE(positions->hasNative);
}

TEST(NativeSoma, RefusesAPartialNativeSequence) {
    auto file = nativeFile();
    file["frames"][1].erase("soma_incam");
    EXPECT_NE(refusal(file).find("some frames but not others"), std::string::npos);
    file = nativeFile();
    file["frames"][0].erase("observations_px_score");
    EXPECT_NE(refusal(file).find("some frames but not others"), std::string::npos);
}

TEST(NativeSoma, RefusesWrongCountsAndNonFiniteValues) {
    auto file = nativeFile();
    file["frames"][0]["soma_incam"]["body_pose"].erase(0);
    EXPECT_NE(refusal(file).find("body_pose has 227 values, expected 228"), std::string::npos);
    file = nativeFile();
    file["frames"][1]["soma_incam"]["scale_params"].push_back(1.0);
    EXPECT_NE(refusal(file).find("scale_params"), std::string::npos);
    file = nativeFile();
    file["frames"][1]["soma_incam"]["identity_coeffs"][3] = "x";
    EXPECT_NE(refusal(file).find("not a number"), std::string::npos);
    file = nativeFile();
    file["frames"][0]["observations_px_score"].erase(5);
    EXPECT_NE(refusal(file).find("one row per SOMA joint"), std::string::npos);
    file = nativeFile();
    file["frames"][0]["observations_px_score"][5][2] = -0.1;
    EXPECT_NE(refusal(file).find("negative observation score"), std::string::npos);
    file = nativeFile();
    file["frames"][0]["soma_incam"]["transl"][2] = -1.0;
    EXPECT_NE(refusal(file).find("behind the camera"), std::string::npos);
    // JSON cannot hold NaN; a huge exponent is the nearest a file can get.
    const std::string text = nativeFile().dump();
    std::string bad = text;
    const auto at = bad.find("\"global_orient\":[3.1");
    ASSERT_NE(at, std::string::npos);
    bad.replace(at + 17, 3, "1e999");
    std::string why;
    EXPECT_FALSE(parseBodyMotion(bad, &why).has_value());
}

TEST(NativeSoma, RefusesAnotherJointOrderOrParents) {
    auto file = nativeFile();
    std::swap(file["joint_names"][1], file["joint_names"][2]);
    EXPECT_NE(refusal(file).find("SOMA-77 joints in GEM-X order"), std::string::npos);
    file = nativeFile();
    file["joint_parents"][9] = 5;
    EXPECT_NE(refusal(file).find("SOMA-77 joint_parents"), std::string::npos);
    file = nativeFile();
    file.erase("joint_parents");
    EXPECT_NE(refusal(file).find("SOMA-77 joint_parents"), std::string::npos);
}

TEST(NativeSoma, RefusesParentsThatAreNotATree) {
    auto file = nativeFile();
    file["joint_parents"][4] = 10;  // a parent listed after its child
    EXPECT_NE(refusal(file).find("not a tree"), std::string::npos);
    file = nativeFile();
    file["joint_parents"][0] = 0;
    EXPECT_NE(refusal(file).find("not a tree"), std::string::npos);
    file = nativeFile();
    file["joint_parents"].erase(0);
    EXPECT_NE(refusal(file).find("joint_parents has 76 entries"), std::string::npos);
}

TEST(NativeSoma, RefusesNativeParametersWithoutTimestamps) {
    auto file = nativeFile();
    for (auto& f : file["frames"]) f.erase("pts_ms");
    EXPECT_NE(refusal(file).find("decoder timestamps"), std::string::npos);
}

namespace {

// A native file with SOMA's rest skeleton and levelling, as the writer saves them.
nlohmann::json nativeFileWithRest() {
    auto file = nativeFile();
    const std::size_t n = somaJointNames().size() + 1;
    nlohmann::json names = nlohmann::json::array({"Root"});
    for (const auto& name : somaJointNames()) names.push_back(name);
    nlohmann::json parents = nlohmann::json::array({0});
    for (int p : somaJointParents()) parents.push_back(p + 1);
    nlohmann::json orient = nlohmann::json::array(), offsets = nlohmann::json::array();
    for (std::size_t j = 0; j < n; ++j) {
        // A quarter turn about x for every joint but Root: not the identity.
        orient.push_back(j == 0 ? nlohmann::json{1, 0, 0, 0, 1, 0, 0, 0, 1} : nlohmann::json{1, 0, 0, 0, 0, -1, 0, 1, 0});
        offsets.push_back({0.0, 0.01 * double(j), 0.0});
    }
    file["soma_rest"] = {{"public_joint_names", names}, {"public_parents", parents},
                         {"joint_orient", orient}, {"rest_offsets_m", offsets}};
    file["body_only"] = true;
    for (auto& f : file["frames"]) {
        // Upright x = camera z (away), y = -camera x (left), z = -camera y (up).
        const nlohmann::json rotation = {0, 0, 1, -1, 0, 0, 0, -1, 0};
        const nlohmann::json offset = {-9.0, 0.0, 0.0};
        nlohmann::json upright = nlohmann::json::array();
        for (const auto& c : f["joints_cam_m"])
            upright.push_back({c[2].get<double>() - 9.0, -c[0].get<double>(), -c[1].get<double>()});
        f["joints_upright_m"] = upright;
        f["upright_from_camera"] = {{"rotation", rotation}, {"offset_m", offset}};
    }
    return file;
}

} // namespace

TEST(NativeSoma, ReadsTheRestSkeletonAndLevelling) {
    std::string why;
    const auto motion = parseBodyMotion(nativeFileWithRest().dump(), &why);
    ASSERT_TRUE(motion.has_value()) << why;
    ASSERT_TRUE(motion->somaRest.has_value());
    EXPECT_EQ(motion->somaRest->parents.size(), 78u);
    EXPECT_EQ(motion->somaRest->parents[0], -1);
    EXPECT_EQ(motion->somaRest->orient[5][5], -1.0);
    EXPECT_EQ(motion->somaRest->offsets[77][1], 0.77);
    ASSERT_TRUE(motion->frames[1].uprightFromCamera.has_value());
    EXPECT_EQ(motion->frames[1].uprightFromCamera->offset[0], -9.0);
    // Native files written before the rest skeleton was saved still read.
    auto older = nativeFileWithRest();
    older.erase("soma_rest");
    const auto old = parseBodyMotion(older.dump(), &why);
    ASSERT_TRUE(old.has_value()) << why;
    EXPECT_FALSE(old->somaRest.has_value());
}

TEST(NativeSoma, RefusesARestSkeletonThatIsNotSoma77) {
    auto file = nativeFileWithRest();
    file["soma_rest"]["joint_orient"][3] = {1, 0, 0, 0, 1, 0, 0, 0, -1};
    EXPECT_NE(refusal(file).find("mirror"), std::string::npos);
    file = nativeFileWithRest();
    file["soma_rest"]["public_parents"][9] = 2;
    EXPECT_NE(refusal(file).find("parents are not SOMA-77's"), std::string::npos);
    file = nativeFileWithRest();
    file["soma_rest"]["rest_offsets_m"].erase(4);
    EXPECT_NE(refusal(file).find("one orientation and one offset"), std::string::npos);
    file = nativeFileWithRest();
    std::swap(file["soma_rest"]["public_joint_names"][3], file["soma_rest"]["public_joint_names"][4]);
    EXPECT_NE(refusal(file).find("not SOMA-77"), std::string::npos);
    file = nativeFileWithRest();
    for (auto& f : file["frames"]) {
        f.erase("soma_incam");
        f.erase("observations_px_score");
    }
    EXPECT_NE(refusal(file).find("soma_rest without native"), std::string::npos);
}

TEST(NativeSoma, RefusesLevellingThatDoesNotMatchTheUprightJoints) {
    auto file = nativeFileWithRest();
    file["frames"][1]["upright_from_camera"]["offset_m"][2] = 0.01;
    EXPECT_NE(refusal(file).find("levelling does not turn"), std::string::npos);
    file = nativeFileWithRest();
    file["frames"][0]["upright_from_camera"]["rotation"] = {0, 0, 1, 1, 0, 0, 0, -1, 0};  // determinant -1
    EXPECT_NE(refusal(file).find("levelling rotation is a mirror"), std::string::npos);
}

TEST(NativeSoma, LevellingToleranceIsStraightLineDistance) {
    // 0.08 mm on both x and y: no single coordinate reaches the 0.1 mm limit,
    // but the joint is 0.113 mm away, so it is refused. 0.07 mm each (0.099 mm) passes.
    const auto shifted = [](double each) {
        auto file = nativeFileWithRest();
        auto& offset = file["frames"][1]["upright_from_camera"]["offset_m"];
        offset[0] = offset[0].get<double>() + each;
        offset[1] = offset[1].get<double>() + each;
        return file;
    };
    EXPECT_NE(refusal(shifted(0.8e-4)).find("levelling does not turn"), std::string::npos);
    std::string why;
    EXPECT_TRUE(parseBodyMotion(shifted(0.7e-4).dump(), &why).has_value()) << why;
}
