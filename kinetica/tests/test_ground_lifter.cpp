// Tests for GroundLifter.
//
// The lift is checked the only way that proves anything: build a player whose
// every joint is at a known place in metres, photograph them with a camera
// whose parameters are known exactly, hand the lifter nothing but the pixels,
// and compare what comes back against the metres we started from.
//
// A lift that fabricates depth passes no test of this shape, which is the
// point. The one it replaced produced a flat copy of the 2D pose scaled by a
// constant, and would have missed the true positions by metres.

#include <gtest/gtest.h>

#include "Kinetica/pitch/CameraPose.h"
#include "Kinetica/pitch/GroundLifter.h"
#include "Kinetica/pitch/PitchModel.h"

#include <cmath>

using namespace hm;
using namespace hm::pitch;

namespace {

constexpr int kW = 1920;
constexpr int kH = 1080;

CameraPose broadcastCamera() {
    CameraPose p;
    p.x = 0.0f;
    p.y = -48.0f;
    p.z = 15.0f;
    p.pan = 0.0f;
    p.tilt = std::atan2(15.0f, 48.0f);
    p.roll = 0.0f;
    p.focalPx = 2600.0f;
    p.principalX = kW / 2.0f;
    p.principalY = kH / 2.0f;
    return p;
}

/// A standing footballer, as heights above the grass and sideways offsets from
/// the midline, in metres, in COCO-17 order.
struct Joint {
    float lateral;
    float height;
};

const std::array<Joint, COCO_KEYPOINTS> kStandingPlayer = {{
    {0.00f, 1.70f},   // 0  nose
    {-0.03f, 1.73f},  // 1  left eye
    {0.03f, 1.73f},   // 2  right eye
    {-0.08f, 1.72f},  // 3  left ear
    {0.08f, 1.72f},   // 4  right ear
    {-0.20f, 1.48f},  // 5  left shoulder
    {0.20f, 1.48f},   // 6  right shoulder
    {-0.25f, 1.20f},  // 7  left elbow
    {0.25f, 1.20f},   // 8  right elbow
    {-0.28f, 0.95f},  // 9  left wrist
    {0.28f, 0.95f},   // 10 right wrist
    {-0.15f, 0.95f},  // 11 left hip
    {0.15f, 0.95f},   // 12 right hip
    {-0.12f, 0.48f},  // 13 left knee
    {0.12f, 0.48f},   // 14 right knee
    {-0.10f, 0.00f},  // 15 left ankle
    {0.10f, 0.00f},   // 16 right ankle
}};

/// Place that player on the pitch, facing the camera, and give back the true
/// world positions of every joint.
std::array<Vec3, COCO_KEYPOINTS> placePlayer(const Vec2& standing, const CameraPose& camera) {
    // The body plane is vertical through the standing point and square to the
    // camera, so its sideways axis is horizontal and perpendicular to the line
    // of sight.
    const float dx = standing.x - camera.x;
    const float dy = standing.y - camera.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    const Vec2 lateralAxis{-dy / len, dx / len};

    std::array<Vec3, COCO_KEYPOINTS> out{};
    for (std::size_t k = 0; k < COCO_KEYPOINTS; ++k) {
        out[k] = Vec3{standing.x + lateralAxis.x * kStandingPlayer[k].lateral,
                      standing.y + lateralAxis.y * kStandingPlayer[k].lateral,
                      kStandingPlayer[k].height};
    }
    return out;
}

/// Photograph those world points: the 2D pose the detector would have given,
/// normalised to the frame as the rest of the pipeline expects.
std::optional<std::array<Keypoint2D, COCO_KEYPOINTS>> photograph(
    const std::array<Vec3, COCO_KEYPOINTS>& world, const CameraPose& camera,
    float confidence = 0.9f) {
    std::array<Keypoint2D, COCO_KEYPOINTS> out{};
    for (std::size_t k = 0; k < COCO_KEYPOINTS; ++k) {
        const auto p = projectPoint(camera, world[k]);
        if (!p) return std::nullopt;
        out[k].position = Vec2{p->x / static_cast<float>(kW), p->y / static_cast<float>(kH)};
        out[k].confidence = confidence;
    }
    return out;
}

/// The bounding box those joints imply, in pixels, as a detector would report.
BBox boxAround(const std::array<Keypoint2D, COCO_KEYPOINTS>& kps) {
    float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
    for (const auto& k : kps) {
        minX = std::min(minX, k.position.x * kW);
        maxX = std::max(maxX, k.position.x * kW);
        minY = std::min(minY, k.position.y * kH);
        maxY = std::max(maxY, k.position.y * kH);
    }
    BBox b;
    b.x = minX;
    b.y = minY;
    b.width = maxX - minX;
    b.height = maxY - minY;
    b.confidence = 0.9f;
    return b;
}

float distance(const Vec3& a, const Vec3& b) {
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

// ===========================================================================
// Camera rays and projection, which the lift is built on
// ===========================================================================

TEST(CameraRays, AProjectedPointLiesOnTheRayThroughItsPixel) {
    const CameraPose cam = broadcastCamera();
    const Vec3 world{12.0f, 8.0f, 1.8f};

    const auto pixel = projectPoint(cam, world);
    ASSERT_TRUE(pixel.has_value());

    const auto ray = rayThroughPixel(cam, *pixel);
    ASSERT_TRUE(ray.has_value());

    // The point must sit on the ray at its own range.
    const float range = distance(world, ray->origin);
    const Vec3 along{ray->origin.x + ray->direction.x * range,
                     ray->origin.y + ray->direction.y * range,
                     ray->origin.z + ray->direction.z * range};
    EXPECT_LT(distance(along, world), 0.001f);
}

TEST(CameraRays, TheRayThroughAGroundPixelAgreesWithTheHomography) {
    const CameraPose cam = broadcastCamera();
    const auto toPitch = imageToPitch(cam);
    ASSERT_TRUE(toPitch.has_value());

    const Vec2 pixel{900.0f, 820.0f};
    const auto viaHomography = toPitch->map(pixel);
    ASSERT_TRUE(viaHomography.has_value());

    const auto ray = rayThroughPixel(cam, pixel);
    ASSERT_TRUE(ray.has_value());
    ASSERT_LT(ray->direction.z, -1e-6f) << "a pixel below the horizon must look downwards";

    // Walk the ray down to the grass.
    const float t = -ray->origin.z / ray->direction.z;
    const Vec2 viaRay{ray->origin.x + ray->direction.x * t, ray->origin.y + ray->direction.y * t};

    EXPECT_NEAR(viaRay.x, viaHomography->x, 0.01f);
    EXPECT_NEAR(viaRay.y, viaHomography->y, 0.01f);
}

TEST(CameraRays, ThePublishedRotationProjectsExactlyLikeTheCamera) {
    // Other tools receive the camera as this matrix, so it must be the same
    // camera: a rolled, panned view to make any transposition visible.
    CameraPose cam = broadcastCamera();
    cam.pan = 0.31f;
    cam.roll = 0.04f;
    const auto R = worldToCameraRotation(cam);
    ASSERT_TRUE(R.has_value());

    for (const Vec3 world : {Vec3{12.0f, 8.0f, 1.8f}, Vec3{-20.0f, 25.0f, 0.0f}}) {
        const double d[3] = {world.x - cam.x, world.y - cam.y, world.z - cam.z};
        double c[3];
        for (int r = 0; r < 3; ++r)
            c[r] = (*R)[r * 3] * d[0] + (*R)[r * 3 + 1] * d[1] + (*R)[r * 3 + 2] * d[2];
        const auto pixel = projectPoint(cam, world);
        ASSERT_TRUE(pixel.has_value());
        EXPECT_NEAR(cam.principalX + cam.focalPx * c[0] / c[2], pixel->x, 1e-3);
        EXPECT_NEAR(cam.principalY + cam.focalPx * c[1] / c[2], pixel->y, 1e-3);
    }

    // A proper rotation: orthonormal rows and no mirror (determinant +1).
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double dot = 0;
            for (int k = 0; k < 3; ++k) dot += (*R)[a * 3 + k] * (*R)[b * 3 + k];
            EXPECT_NEAR(dot, a == b ? 1.0 : 0.0, 1e-9);
        }
    const auto& m = *R;
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
    EXPECT_NEAR(det, 1.0, 1e-9);
}

TEST(CameraRays, APointBehindTheCameraHasNoImage) {
    const CameraPose cam = broadcastCamera();
    // The camera is at y = -48 looking towards +y, so this is behind it.
    EXPECT_FALSE(projectPoint(cam, Vec3{0.0f, -70.0f, 2.0f}).has_value());
}

TEST(CameraRays, ADegenerateCameraHasNoRays) {
    CameraPose cam = broadcastCamera();
    cam.focalPx = 0.0f;
    EXPECT_FALSE(rayThroughPixel(cam, Vec2{100.0f, 100.0f}).has_value());
    EXPECT_FALSE(projectPoint(cam, Vec3{0.0f, 0.0f, 0.0f}).has_value());

    cam = broadcastCamera();
    cam.pan = std::nanf("");
    EXPECT_FALSE(rayThroughPixel(cam, Vec2{100.0f, 100.0f}).has_value());
}

// ===========================================================================
// The lift itself
// ===========================================================================

class Lifting : public ::testing::Test {
protected:
    CameraPose camera_ = broadcastCamera();
    GroundLifter lifter_;
    Homography toPitch_;

    void SetUp() override {
        const auto h = imageToPitch(camera_);
        ASSERT_TRUE(h.has_value());
        toPitch_ = *h;
    }

    std::optional<GroundedPose> liftPlayerAt(const Vec2& standing, std::string* why = nullptr) {
        const auto world = placePlayer(standing, camera_);
        const auto seen = photograph(world, camera_);
        if (!seen) return std::nullopt;
        return lifter_.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_, why);
    }
};

TEST_F(Lifting, RecoversEveryJointInMetresFromPixelsAlone) {
    const Vec2 standing{14.0f, -6.0f};
    const auto world = placePlayer(standing, camera_);
    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    std::string why;
    const auto lifted = lifter_.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_, &why);
    ASSERT_TRUE(lifted.has_value()) << why;

    // Every joint, in metres, against the metres we built the player from.
    float worst = 0.0f;
    for (std::size_t k = 0; k < COCO_KEYPOINTS; ++k) {
        ASSERT_GT(lifted->joints[k].confidence, 0.0f) << "joint " << k << " was not placed";
        worst = std::max(worst, distance(lifted->joints[k].position, world[k]));
    }
    EXPECT_LT(worst, 0.03f) << "worst joint is " << worst << " m from where it really was";
}

TEST_F(Lifting, PutsThePlayerWhereTheyAreStandingOnThePitch) {
    const Vec2 standing{-22.0f, 11.0f};
    const auto lifted = liftPlayerAt(standing);
    ASSERT_TRUE(lifted.has_value());

    EXPECT_NEAR(lifted->groundMetres.x, standing.x, 0.15f);
    EXPECT_NEAR(lifted->groundMetres.y, standing.y, 0.15f);
}

TEST_F(Lifting, RecoversTheHeightOfThePlayerRatherThanAssumingIt) {
    // The player we built is 1.73 m from grass to eye. Nothing tells the
    // lifter that; it comes out of the camera geometry.
    const auto lifted = liftPlayerAt(Vec2{0.0f, 0.0f});
    ASSERT_TRUE(lifted.has_value());
    EXPECT_NEAR(lifted->heightMetres, 1.73f, 0.04f);
}

TEST_F(Lifting, TheHeightIsTheSameWhereverThePlayerStands) {
    // The whole point of lifting against a calibrated ground plane: a player
    // 20 m away and a player 70 m away are the same size in metres, however
    // different they are in pixels.
    float nearHeight = 0.0f, farHeight = 0.0f;

    const auto nearPlayer = liftPlayerAt(Vec2{0.0f, -28.0f});
    ASSERT_TRUE(nearPlayer.has_value());
    nearHeight = nearPlayer->heightMetres;

    const auto farPlayer = liftPlayerAt(Vec2{0.0f, 30.0f});
    ASSERT_TRUE(farPlayer.has_value());
    farHeight = farPlayer->heightMetres;

    EXPECT_GT(farPlayer->rangeMetres, nearPlayer->rangeMetres + 30.0f)
        << "the test needs the two players to be at genuinely different ranges";
    EXPECT_NEAR(nearHeight, farHeight, 0.06f);
}

TEST_F(Lifting, PlantedFeetSitExactlyOnTheGrass) {
    const auto lifted = liftPlayerAt(Vec2{8.0f, 4.0f});
    ASSERT_TRUE(lifted.has_value());

    float lowest = 1e9f;
    for (const auto& j : lifted->joints) {
        if (j.confidence > 0.0f) lowest = std::min(lowest, j.position.z);
    }
    EXPECT_NEAR(lowest, 0.0f, 1e-4f) << "the lowest joint must be on the ground, not near it";
}

TEST_F(Lifting, AnAnkleAboveTheSoleIsStillPutOnTheGround) {
    // Real ankle keypoints sit a few centimetres above the boot. Left alone
    // that offset makes the figure float, and makes it float by a different
    // amount each frame, which is what foot sliding is.
    Vec2 standing{5.0f, 0.0f};
    auto world = placePlayer(standing, camera_);
    for (std::size_t k = 0; k < COCO_KEYPOINTS; ++k) world[k].z += 0.07f;

    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    const auto lifted = lifter_.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_);
    ASSERT_TRUE(lifted.has_value());

    float lowest = 1e9f;
    for (const auto& j : lifted->joints) {
        if (j.confidence > 0.0f) lowest = std::min(lowest, j.position.z);
    }
    EXPECT_NEAR(lowest, 0.0f, 1e-4f);

    // Locking must move the figure, not reshape it.
    EXPECT_NEAR(lifted->heightMetres, 1.73f, 0.04f);
}

TEST_F(Lifting, ALiftedPoseProjectsBackOntoThePixelsItCameFrom) {
    const Vec2 standing{-10.0f, 15.0f};
    const auto world = placePlayer(standing, camera_);
    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    const auto lifted = lifter_.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_);
    ASSERT_TRUE(lifted.has_value());

    const auto error = lifter_.reprojectionErrorPx(*lifted, *seen, kW, kH, camera_);
    ASSERT_TRUE(error.has_value());
    EXPECT_LT(*error, 2.0f) << "worst joint reprojects " << *error << " px away";
}

// ---------------------------------------------------------------------------
// What it does not recover, stated as a test so nobody mistakes it for depth
// ---------------------------------------------------------------------------

TEST_F(Lifting, DepthWithinTheBodyIsNotRecoveredAndIsNotInvented) {
    // Reach one arm a metre towards the camera. From a single view that
    // movement is almost invisible, and the lift places the wrist in the body
    // plane rather than in front of it. The test records that honestly: the
    // wrist is wrong by about the amount it was moved, and crucially it is
    // wrong in the depth direction only — the lift has not scrambled anything
    // else to accommodate it.
    const Vec2 standing{0.0f, 0.0f};
    auto world = placePlayer(standing, camera_);

    const float dx = standing.x - camera_.x;
    const float dy = standing.y - camera_.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    const Vec2 towardsCamera{-dx / len, -dy / len};

    const Vec3 trueWrist{world[9].x + towardsCamera.x * 1.0f, world[9].y + towardsCamera.y * 1.0f,
                         world[9].z};
    world[9] = trueWrist;

    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());
    const auto lifted = lifter_.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_);
    ASSERT_TRUE(lifted.has_value());

    const Vec3 got = lifted->joints[9].position;

    // It landed in the body plane, which is a metre behind where the wrist is.
    const float depthError =
        std::abs((got.x - trueWrist.x) * (-towardsCamera.x) +
                 (got.y - trueWrist.y) * (-towardsCamera.y));
    EXPECT_GT(depthError, 0.5f) << "this test is meaningless if the arm was not actually moved";

    // Every other joint is still where it belongs.
    for (std::size_t k = 0; k < COCO_KEYPOINTS; ++k) {
        if (k == 9) continue;
        EXPECT_LT(distance(lifted->joints[k].position, world[k]), 0.05f)
            << "joint " << k << " moved because of an unrelated arm";
    }
}

// ---------------------------------------------------------------------------
// Refusals. Every one of these would otherwise be fabricated data.
// ---------------------------------------------------------------------------

TEST_F(Lifting, ARidiculousHeightIsRefusedRatherThanReturned) {
    // The arithmetic will happily produce a three-metre footballer if the
    // camera is wrong, and a three-metre footballer must not reach the
    // animation stage looking like data. Build one directly, so it is the
    // height check being tested and not some other refusal getting there
    // first.
    const Vec2 standing{10.0f, 0.0f};
    auto world = placePlayer(standing, camera_);
    for (auto& joint : world) joint.z *= 1.8f;   // a 3.1 m player

    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    std::string why;
    const auto lifted = lifter_.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_, &why);
    EXPECT_FALSE(lifted.has_value());
    EXPECT_NE(std::string::npos, why.find("tall")) << why;
}

TEST_F(Lifting, AWrongCalibrationIsCaughtByTheHeightItImplies) {
    // The same check doing its real job. The pixels are of an ordinary player;
    // the camera handed to the lifter is not the one that took them.
    CameraPose wrong = camera_;
    wrong.focalPx *= 0.45f;
    wrong.z *= 1.6f;

    const auto world = placePlayer(Vec2{10.0f, 0.0f}, camera_);
    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    const auto wrongToPitch = imageToPitch(wrong);
    ASSERT_TRUE(wrongToPitch.has_value());

    std::string why;
    const auto lifted = lifter_.lift(*seen, boxAround(*seen), kW, kH, wrong, *wrongToPitch, &why);
    EXPECT_FALSE(lifted.has_value()) << "a camera this wrong must not yield a pose";
    EXPECT_FALSE(why.empty());
}

TEST_F(Lifting, APlayerWithNoUsableFeetOrBoxIsRefused) {
    const auto world = placePlayer(Vec2{0.0f, 0.0f}, camera_);
    auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());
    for (auto& k : *seen) k.confidence = 0.0f;

    BBox empty;
    empty.confidence = 0.0f;

    std::string why;
    EXPECT_FALSE(lifter_.lift(*seen, empty, kW, kH, camera_, toPitch_, &why).has_value());
    EXPECT_FALSE(why.empty());
}

TEST_F(Lifting, AnUncalibratedCameraIsRefused) {
    const auto world = placePlayer(Vec2{0.0f, 0.0f}, camera_);
    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    CameraPose broken = camera_;
    broken.focalPx = 0.0f;

    std::string why;
    EXPECT_FALSE(lifter_.lift(*seen, boxAround(*seen), kW, kH, broken, toPitch_, &why).has_value());
    EXPECT_FALSE(why.empty());

    EXPECT_FALSE(
        lifter_.lift(*seen, boxAround(*seen), 0, 0, camera_, toPitch_, &why).has_value());
    EXPECT_FALSE(why.empty());
}

TEST_F(Lifting, APlayerBeyondTheUsefulRangeIsRefused) {
    GroundLifter::Config cfg;
    cfg.maxRangeMetres = 30.0f;
    const GroundLifter shortSighted(cfg);

    const auto world = placePlayer(Vec2{0.0f, 25.0f}, camera_);
    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    std::string why;
    EXPECT_FALSE(
        shortSighted.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_, &why).has_value());
    EXPECT_NE(std::string::npos, why.find("far")) << why;
}

TEST_F(Lifting, APoseAboveTheHorizonIsRefused) {
    std::array<Keypoint2D, COCO_KEYPOINTS> floating{};
    for (auto& k : floating) {
        k.position = Vec2{0.5f, 0.02f};   // near the top of the frame, above the grass
        k.confidence = 0.9f;
    }
    BBox b;
    b.x = 900.0f;
    b.y = 10.0f;
    b.width = 40.0f;
    b.height = 60.0f;
    b.confidence = 0.9f;

    std::string why;
    EXPECT_FALSE(lifter_.lift(floating, b, kW, kH, camera_, toPitch_, &why).has_value());
    EXPECT_FALSE(why.empty());
}

TEST_F(Lifting, ConfigIsCarriedAndReported) {
    GroundLifter::Config cfg;
    cfg.minKeypointConfidence = 0.55f;
    cfg.maxRangeMetres = 70.0f;
    cfg.lockLowestJointToGround = false;
    const GroundLifter l(cfg);
    EXPECT_FLOAT_EQ(l.config().minKeypointConfidence, 0.55f);
    EXPECT_FLOAT_EQ(l.config().maxRangeMetres, 70.0f);
    EXPECT_FALSE(l.config().lockLowestJointToGround);
}

// Ground locking is only load-bearing when the contact did not come from a
// foot. With the lower-foot contact the geometry already guarantees the
// result: the standing point is where that foot's ray meets the grass, and the
// body plane contains it, so the foot lands on zero whether locking is on or
// not. Where it matters is a player whose feet the pose estimator lost, when
// the contact falls back to the foot of the bounding box — which is a guess,
// and leaves the figure floating by whatever that guess was out by.
TEST_F(Lifting, LockingIsWhatPutsABoxBasedFigureOnTheGrass) {
    GroundLifter::Config locked;
    locked.contactMode = GroundContactMode::BoundingBoxBase;
    GroundLifter::Config loose = locked;
    loose.lockLowestJointToGround = false;

    const auto world = placePlayer(Vec2{5.0f, 0.0f}, camera_);
    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    // A box that overshoots the feet, as a real detector's box does.
    BBox box = boxAround(*seen);
    box.height += 18.0f;

    auto lowestOf = [](const GroundedPose& p) {
        float lowest = 1e9f;
        for (const auto& j : p.joints) {
            if (j.confidence > 0.0f) lowest = std::min(lowest, j.position.z);
        }
        return lowest;
    };

    const auto drifting = GroundLifter(loose).lift(*seen, box, kW, kH, camera_, toPitch_);
    ASSERT_TRUE(drifting.has_value());
    EXPECT_GT(std::abs(lowestOf(*drifting)), 0.02f)
        << "this test is meaningless unless the box actually leaves the figure off the ground";

    const auto planted = GroundLifter(locked).lift(*seen, box, kW, kH, camera_, toPitch_);
    ASSERT_TRUE(planted.has_value());
    EXPECT_NEAR(lowestOf(*planted), 0.0f, 1e-4f);

    // And it moved the figure without reshaping it.
    EXPECT_NEAR(planted->heightMetres, drifting->heightMetres, 1e-3f);
}

TEST_F(Lifting, TheLowerFootContactAlreadyPutsThatFootOnTheGrass) {
    GroundLifter::Config cfg;
    cfg.lockLowestJointToGround = false;
    const GroundLifter loose(cfg);

    auto world = placePlayer(Vec2{5.0f, 0.0f}, camera_);
    for (std::size_t k = 0; k < COCO_KEYPOINTS; ++k) world[k].z += 0.07f;

    const auto seen = photograph(world, camera_);
    ASSERT_TRUE(seen.has_value());

    const auto lifted = loose.lift(*seen, boxAround(*seen), kW, kH, camera_, toPitch_);
    ASSERT_TRUE(lifted.has_value());

    float lowest = 1e9f;
    for (const auto& j : lifted->joints) {
        if (j.confidence > 0.0f) lowest = std::min(lowest, j.position.z);
    }
    EXPECT_NEAR(lowest, 0.0f, 1e-3f)
        << "the foot the contact came from should land on the grass by construction";
}
