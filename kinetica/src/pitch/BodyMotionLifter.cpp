#include "Kinetica/pitch/BodyMotionLifter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace hm::pitch {

namespace {

using V3 = std::array<double, 3>;

/// A camera-axes vector turned into pitch axes (the transpose of the
/// world-to-camera rotation).
V3 toPitchAxes(const MotionCamera& camera, const V3& p) {
    const auto& m = camera.worldToCamera;
    return {m[0] * p[0] + m[3] * p[1] + m[6] * p[2], m[1] * p[0] + m[4] * p[1] + m[7] * p[2],
            m[2] * p[0] + m[5] * p[1] + m[8] * p[2]};
}

/// A contact joint that touches the ground when planted, and how far above
/// the sole it sits on the model's body.
struct FootContact {
    std::size_t slot = 0;  ///< position in the contact probabilities
    int joint = -1;
    double restHeight = 0.0;
};

double median(std::vector<double> values) {
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2 == 1) return *middle;
    return 0.5 * (*middle + *std::max_element(values.begin(), middle));
}

bool refuse(std::string* reason, const std::string& why) {
    if (reason) *reason = why;
    return false;
}

} // namespace

BodyMotionLifter::BodyMotionLifter() = default;

BodyMotionLifter::BodyMotionLifter(const Config& config) : config_(config) {}

std::optional<PlacedMotion> BodyMotionLifter::place(const BodyMotion& motion,
                                                    std::string* failureReason) const {
    if (motion.bodyOnly) {
        refuse(failureReason, "Body-only motion cannot be placed on a pitch");
        return std::nullopt;
    }
    const int hips = motion.jointIndex("Hips");
    if (hips < 0) {
        refuse(failureReason, "the motion has no Hips joint");
        return std::nullopt;
    }
    std::vector<FootContact> feet;
    for (std::size_t slot = 0; slot < motion.contactJoints.size(); ++slot)
        if (const auto height = motion.heightAboveSole(motion.contactJoints[slot]))
            feet.push_back({slot, motion.jointIndex(motion.contactJoints[slot]), *height});
    if (feet.empty()) {
        refuse(failureReason, "the motion says nothing about planted feet");
        return std::nullopt;
    }

    const std::size_t count = motion.frames.size();
    // Each joint as a vector from the camera, in pitch axes, at the model's size.
    std::vector<std::vector<V3>> rays(count);
    // Foot contacts planted on each frame, by probability.
    std::vector<std::vector<std::pair<const FootContact*, double>>> planted(count);
    std::vector<double> scales;
    for (std::size_t t = 0; t < count; ++t) {
        const auto& frame = motion.frames[t];
        if (!frame.camera.calibrated) continue;
        for (const auto& p : frame.jointsCamera) rays[t].push_back(toPitchAxes(frame.camera, p));
        for (const auto& foot : feet)
            if (frame.contact[foot.slot] >= config_.plantedProbability)
                planted[t].emplace_back(&foot, frame.contact[foot.slot]);
        if (planted[t].empty()) continue;
        // Scale about the camera putting the planted feet at their height
        // above the grass: Cz + s * ray_z = s * rest height, in least squares.
        const double cz = frame.camera.centre[2];
        double num = 0.0, den = 0.0;
        for (const auto& [foot, weight] : planted[t]) {
            const double a = rays[t][static_cast<std::size_t>(foot->joint)][2] - foot->restHeight;
            num -= weight * cz * a;
            den += weight * a * a;
        }
        const double s = num / den;
        if (den > 0.0 && std::isfinite(s) && s > 0.0) scales.push_back(s);
    }
    if (scales.empty()) {
        refuse(failureReason, "no frame has both a calibrated camera and a planted foot, so "
                              "nothing fixes the player's size and distance");
        return std::nullopt;
    }

    PlacedMotion placed;
    placed.bodyScale = median(scales);
    placed.standingHeight = placed.bodyScale * motion.restStandingHeight;
    if (placed.standingHeight < config_.minStandingHeight ||
        placed.standingHeight > config_.maxStandingHeight) {
        char why[200];
        std::snprintf(why, sizeof why,
                      "placing the feet on the grass makes the player %.2f m tall, outside "
                      "%.2f-%.2f m; the calibration or the body model is wrong here",
                      placed.standingHeight, config_.minStandingHeight, config_.maxStandingHeight);
        refuse(failureReason, why);
        return std::nullopt;
    }
    const double size = placed.bodyScale;

    // Distance correction on frames with a planted foot. With the size fixed,
    // the hips move along their own line of sight by a factor `depth`:
    // joint = C + depth * hips + size * (joint - hips).
    std::vector<double> correction(count, 0.0);
    std::vector<bool> fromContact(count, false);
    for (std::size_t t = 0; t < count; ++t) {
        if (planted[t].empty()) continue;
        const auto& camera = motion.frames[t].camera;
        const V3& hip = rays[t][static_cast<std::size_t>(hips)];
        if (!(hip[2] < -1e-6)) continue;  // the hips must be below the camera
        double num = 0.0, den = 0.0;
        for (const auto& [foot, weight] : planted[t]) {
            const double a = rays[t][static_cast<std::size_t>(foot->joint)][2];
            num += weight * (size * foot->restHeight - camera.centre[2] - size * (a - hip[2]));
            den += weight;
        }
        const double depth = num / (den * hip[2]);
        if (!std::isfinite(depth) || depth <= 0.0) continue;
        correction[t] = depth / size;
        fromContact[t] = true;
    }

    placed.frames.resize(count);
    for (std::size_t t = 0; t < count; ++t) {
        const auto& source = motion.frames[t];
        auto& out = placed.frames[t];
        out.frame = source.frame;
        out.contact = source.contact;
        if (!source.camera.calibrated) continue;
        double k = correction[t];
        if (!fromContact[t]) {
            // Interpolate between the nearest frames that had a planted foot.
            std::ptrdiff_t before = static_cast<std::ptrdiff_t>(t) - 1;
            while (before >= 0 && !fromContact[static_cast<std::size_t>(before)]) --before;
            std::size_t after = t + 1;
            while (after < count && !fromContact[after]) ++after;
            if (before >= 0 && after < count) {
                const auto b = static_cast<std::size_t>(before);
                const double f0 = motion.frames[b].frame, f1 = motion.frames[after].frame;
                const double w = (source.frame - f0) / (f1 - f0);
                k = (1.0 - w) * correction[b] + w * correction[after];
            } else if (before >= 0) {
                k = correction[static_cast<std::size_t>(before)];
            } else if (after < count) {
                k = correction[after];
            } else {
                continue;
            }
        }
        out.placed = true;
        out.depthCorrection = k;
        out.depthFromContact = fromContact[t];
        const auto& c = source.camera.centre;
        const V3& hip = rays[t][static_cast<std::size_t>(hips)];
        const double depth = k * size;
        out.joints.reserve(rays[t].size());
        for (const auto& ray : rays[t]) {
            V3 p;
            for (int i = 0; i < 3; ++i) p[i] = c[i] + depth * hip[i] + size * (ray[i] - hip[i]);
            out.joints.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]),
                                    static_cast<float>(p[2]));
        }
        ++placed.placedFrames;
        placed.contactFrames += fromContact[t] ? 1 : 0;
    }

    for (std::size_t t = 1; t < count; ++t) {
        const auto& a = placed.frames[t - 1];
        const auto& b = placed.frames[t];
        if (!a.placed || !b.placed || b.frame != a.frame + 1) continue;
        for (const auto& foot : feet) {
            if (a.contact[foot.slot] < config_.plantedProbability ||
                b.contact[foot.slot] < config_.plantedProbability)
                continue;
            const auto j = static_cast<std::size_t>(foot.joint);
            const double dx = b.joints[j].x - a.joints[j].x;
            const double dy = b.joints[j].y - a.joints[j].y;
            placed.plantedSlideSpeeds.push_back(std::hypot(dx, dy) * motion.fps);
        }
    }
    return placed;
}

const std::array<const char*, JOINT_COUNT>& bodyModelJointNames() {
    static const std::array<const char*, JOINT_COUNT> names = {
        "Hips",          "Spine1",       "Spine2",       "Chest",         "Neck1",
        "Head",          "LeftShoulder", "LeftArm",      "LeftForeArm",   "LeftHand",
        "RightShoulder", "RightArm",     "RightForeArm", "RightHand",     "LeftLeg",
        "LeftShin",      "LeftFoot",     "LeftToeBase",  "RightLeg",      "RightShin",
        "RightFoot",     "RightToeBase"};
    return names;
}

std::optional<std::array<Vec3, JOINT_COUNT>> kineticaJoints(const BodyMotion& motion,
                                                           const PlacedFrame& frame) {
    if (!frame.placed) return std::nullopt;
    std::array<Vec3, JOINT_COUNT> out{};
    for (int j = 0; j < JOINT_COUNT; ++j) {
        const int index = motion.jointIndex(bodyModelJointNames()[static_cast<std::size_t>(j)]);
        if (index < 0 || static_cast<std::size_t>(index) >= frame.joints.size()) return std::nullopt;
        out[static_cast<std::size_t>(j)] = frame.joints[static_cast<std::size_t>(index)];
    }
    return out;
}

} // namespace hm::pitch
