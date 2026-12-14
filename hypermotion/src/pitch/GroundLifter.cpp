#include "HyperMotion/pitch/GroundLifter.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hm::pitch {

namespace {

void say(std::string* out, const char* what) {
    if (out) *out = what;
}

Vec3 sub(const Vec3& a, const Vec3& b) {
    return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

bool finite(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

GroundLifter::GroundLifter() = default;

GroundLifter::GroundLifter(const Config& config) : config_(config) {}

std::optional<GroundedPose> GroundLifter::lift(
    const std::array<Keypoint2D, COCO_KEYPOINTS>& keypoints, const BBox& bbox, int frameWidth,
    int frameHeight, const CameraPose& camera, const Homography& imageToPitch,
    std::string* failureReason) const {

    if (failureReason) failureReason->clear();

    if (frameWidth <= 0 || frameHeight <= 0) {
        say(failureReason, "the frame has no size");
        return std::nullopt;
    }
    if (!camera.isFinite() || !(camera.focalPx > 0.0f)) {
        say(failureReason, "the camera is not a usable calibration");
        return std::nullopt;
    }
    if (!imageToPitch.isValid()) {
        say(failureReason, "the image-to-pitch mapping is not usable");
        return std::nullopt;
    }

    // Where is this player standing? Everything else hangs off this one point,
    // so it uses the dedicated routine rather than a guess from the box.
    const GroundContact contact =
        groundContact(keypoints, bbox, frameWidth, frameHeight, config_.contactMode,
                      config_.minKeypointConfidence);
    if (!contact.usable()) {
        say(failureReason, "no usable ground contact: the feet and the box are both unreliable");
        return std::nullopt;
    }

    const auto ground = imageToPitch.map(contact.imagePoint);
    if (!ground || !std::isfinite(ground->x) || !std::isfinite(ground->y)) {
        say(failureReason, "the player's feet map above the horizon, so they are not on the grass");
        return std::nullopt;
    }

    const Vec3 standing{ground->x, ground->y, 0.0f};
    const Vec3 eye{camera.x, camera.y, camera.z};

    // The body plane: vertical, standing on the contact point, square to the
    // camera. Its normal is the horizontal direction from camera to player,
    // which is what "square to the camera" means for a figure standing up.
    const float dx = standing.x - eye.x;
    const float dy = standing.y - eye.y;
    const float horizontalRange = std::sqrt(dx * dx + dy * dy);
    if (!(horizontalRange > 1e-3f)) {
        say(failureReason, "the player is directly beneath the camera");
        return std::nullopt;
    }
    const Vec3 normal{dx / horizontalRange, dy / horizontalRange, 0.0f};

    const float range = std::sqrt(horizontalRange * horizontalRange + camera.z * camera.z);
    if (!(range <= config_.maxRangeMetres)) {
        say(failureReason, "the player is too far from the camera to lift reliably");
        return std::nullopt;
    }

    GroundedPose out;
    out.groundMetres = Vec2{standing.x, standing.y};
    out.rangeMetres = range;
    out.fromFeet = contact.fromFeet;

    // Distance from the camera to the body plane, measured along the normal.
    const float planeOffset = dot(normal, sub(standing, eye));

    float lowest = std::numeric_limits<float>::max();
    float highest = -std::numeric_limits<float>::max();
    float worstConfidence = 1.0f;
    int placed = 0;

    for (int k = 0; k < COCO_KEYPOINTS; ++k) {
        const Keypoint2D& kp = keypoints[static_cast<std::size_t>(k)];
        Keypoint3D& joint = out.joints[static_cast<std::size_t>(k)];
        joint.confidence = 0.0f;

        if (!std::isfinite(kp.position.x) || !std::isfinite(kp.position.y)) continue;
        if (!(kp.confidence > 0.0f)) continue;

        // Keypoints are normalised to the frame; the camera works in pixels.
        const Vec2 pixel{kp.position.x * static_cast<float>(frameWidth),
                         kp.position.y * static_cast<float>(frameHeight)};

        const auto ray = rayThroughPixel(camera, pixel);
        if (!ray) continue;

        // Intersect the ray with the body plane. A ray parallel to the plane,
        // or one pointing away from it, has no usable intersection — that is a
        // joint the camera cannot place, not a joint to invent.
        const float denominator = dot(normal, ray->direction);
        if (std::abs(denominator) < 1e-6f) continue;

        const float t = planeOffset / denominator;
        if (!(t > 0.0f) || !std::isfinite(t)) continue;

        const Vec3 world{eye.x + ray->direction.x * t, eye.y + ray->direction.y * t,
                         eye.z + ray->direction.z * t};
        if (!finite(world)) continue;

        joint.position = world;
        joint.confidence = kp.confidence;
        ++placed;

        if (kp.confidence >= config_.minKeypointConfidence) {
            lowest = std::min(lowest, world.z);
            highest = std::max(highest, world.z);
            worstConfidence = std::min(worstConfidence, kp.confidence);
        }
    }

    if (placed < 4 || !(highest > lowest)) {
        say(failureReason, "too few joints could be placed on the ground plane");
        return std::nullopt;
    }

    // Sit the figure on the grass. The contact point is already exact, but the
    // lowest joint is an ankle, which is a few centimetres above the sole of
    // the boot; leaving that offset in makes the whole figure float or sink,
    // and makes it do so by a different amount each frame, which downstream is
    // exactly what foot sliding looks like.
    if (config_.lockLowestJointToGround && std::isfinite(lowest)) {
        for (auto& joint : out.joints) {
            if (joint.confidence > 0.0f) joint.position.z -= lowest;
        }
        highest -= lowest;
        lowest = 0.0f;
    }

    out.heightMetres = highest - lowest;
    out.confidence = worstConfidence;

    // The sanity check that catches a bad calibration. Everything above is
    // arithmetic that will happily produce a four-metre footballer if the
    // camera is wrong, and a four-metre footballer must not reach the
    // animation stage looking like data.
    if (!(out.heightMetres >= config_.minHeightMetres) ||
        !(out.heightMetres <= config_.maxHeightMetres)) {
        if (failureReason) {
            *failureReason = "the lift implies a player " + std::to_string(out.heightMetres) +
                             " m tall, so the calibration or the pose is wrong";
        }
        return std::nullopt;
    }

    return out;
}

std::array<std::optional<Vec2>, COCO_KEYPOINTS> GroundLifter::reproject(
    const GroundedPose& pose, const CameraPose& camera) const {
    std::array<std::optional<Vec2>, COCO_KEYPOINTS> out{};
    for (int k = 0; k < COCO_KEYPOINTS; ++k) {
        const auto& joint = pose.joints[static_cast<std::size_t>(k)];
        if (!(joint.confidence > 0.0f)) continue;
        out[static_cast<std::size_t>(k)] = projectPoint(camera, joint.position);
    }
    return out;
}

std::optional<float> GroundLifter::reprojectionErrorPx(
    const GroundedPose& pose, const std::array<Keypoint2D, COCO_KEYPOINTS>& keypoints,
    int frameWidth, int frameHeight, const CameraPose& camera) const {

    if (frameWidth <= 0 || frameHeight <= 0) return std::nullopt;

    const auto projected = reproject(pose, camera);

    float worst = 0.0f;
    int compared = 0;

    for (int k = 0; k < COCO_KEYPOINTS; ++k) {
        const auto& p = projected[static_cast<std::size_t>(k)];
        const Keypoint2D& kp = keypoints[static_cast<std::size_t>(k)];
        if (!p) continue;
        if (!(kp.confidence >= config_.minKeypointConfidence)) continue;

        const float ex = p->x - kp.position.x * static_cast<float>(frameWidth);
        const float ey = p->y - kp.position.y * static_cast<float>(frameHeight);
        worst = std::max(worst, std::sqrt(ex * ex + ey * ey));
        ++compared;
    }

    if (compared == 0) return std::nullopt;
    return worst;
}

} // namespace hm::pitch
