#include "Kinetica/pitch/CameraPose.h"

#include <Eigen/Dense>

#include <cmath>
#include <iomanip>
#include <sstream>

namespace hm::pitch {

namespace {

bool finite(float v) {
    return std::isfinite(v);
}

/// Rotation taking world axes to camera axes (x right, y down, z forward).
///
/// Built as pan about the world up axis, then tilt down, then roll about the
/// viewing direction. Composing in that order is what makes `pan` and `tilt`
/// mean what a camera operator means by them.
Eigen::Matrix3d rotation(const CameraPose& pose) {
    const double pan = pose.pan;
    const double tilt = pose.tilt;
    const double roll = pose.roll;

    // Viewing direction at pan/tilt: pan 0 looks along +Y, positive tilt looks
    // down (-Z).
    const Eigen::Vector3d forward(std::sin(pan) * std::cos(tilt), std::cos(pan) * std::cos(tilt),
                                  -std::sin(tilt));

    const Eigen::Vector3d worldUp(0.0, 0.0, 1.0);
    Eigen::Vector3d right = forward.cross(worldUp);
    if (right.norm() < 1e-9) return Eigen::Matrix3d::Zero();   // looking straight down
    right.normalize();
    Eigen::Vector3d down = forward.cross(right).normalized();

    if (std::abs(roll) > 1e-12) {
        const double c = std::cos(roll), s = std::sin(roll);
        const Eigen::Vector3d r2 = right * c + down * s;
        const Eigen::Vector3d d2 = down * c - right * s;
        right = r2;
        down = d2;
    }

    Eigen::Matrix3d R;
    R.row(0) = right;
    R.row(1) = down;
    R.row(2) = forward;
    return R;
}

std::optional<Homography> buildPitchToImage(const CameraPose& pose) {
    if (!pose.isFinite()) return std::nullopt;
    if (!(pose.focalPx > 0.0f)) return std::nullopt;

    const Eigen::Matrix3d R = rotation(pose);
    if (R.isZero(0.0)) return std::nullopt;

    const Eigen::Vector3d c(pose.x, pose.y, pose.z);
    const Eigen::Vector3d t = -R * c;

    Eigen::Matrix3d K;
    K << pose.focalPx, 0.0, pose.principalX, 0.0, pose.focalPx, pose.principalY, 0.0, 0.0, 1.0;

    // Points on the grass have Z = 0, so the third column of R drops out.
    Eigen::Matrix3d Rt;
    Rt.col(0) = R.col(0);
    Rt.col(1) = R.col(1);
    Rt.col(2) = t;

    const Eigen::Matrix3d H = K * Rt;
    if (!H.allFinite()) return std::nullopt;

    const double det = H.determinant();
    if (!std::isfinite(det) || std::abs(det) < 1e-12) return std::nullopt;

    return Homography({H(0, 0), H(0, 1), H(0, 2), H(1, 0), H(1, 1), H(1, 2), H(2, 0), H(2, 1),
                       H(2, 2)});
}

} // namespace

bool CameraPose::isFinite() const {
    return finite(x) && finite(y) && finite(z) && finite(pan) && finite(tilt) && finite(roll) &&
           finite(focalPx) && finite(principalX) && finite(principalY);
}

std::string CameraPose::describe() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1);
    os << "camera at (" << x << ", " << y << ", " << z << ") m, pan "
       << (pan * 180.0f / 3.14159265f) << " deg, tilt " << (tilt * 180.0f / 3.14159265f)
       << " deg";
    if (std::abs(roll) > 1e-4f) os << ", roll " << (roll * 180.0f / 3.14159265f) << " deg";
    os << ", f " << std::setprecision(0) << focalPx << " px";
    return os.str();
}

bool CameraBounds::contains(const CameraPose& pose, float pitchHalfWidth) const {
    if (!pose.isFinite()) return false;

    if (pose.z < minHeight || pose.z > maxHeight) return false;
    if (std::abs(pose.x) > maxAlongPitch) return false;

    // The camera must be outside a touchline, on one side or the other.
    const float offset = std::abs(pose.y) - pitchHalfWidth;
    if (offset < minTouchlineOffset || offset > maxTouchlineOffset) return false;

    if (pose.tilt < minTiltRadians || pose.tilt > maxTiltRadians) return false;

    // The camera must be pointed somewhere near the playing area. pan 0 looks
    // along +Y, so the pan that looks at the centre mark from (x, y) is
    // atan2(-x, -y); compare against that, wrapped to [-pi, pi].
    const float panToCentre = std::atan2(-pose.x, -pose.y);
    float offCentre = pose.pan - panToCentre;
    const float twoPi = 2.0f * 3.14159265358979323846f;
    while (offCentre > twoPi * 0.5f) offCentre -= twoPi;
    while (offCentre < -twoPi * 0.5f) offCentre += twoPi;
    if (std::abs(offCentre) > maxPanOffCentreRadians) return false;

    if (std::abs(pose.roll) > maxRollRadians) return false;
    if (pose.focalPx < minFocalPx || pose.focalPx > maxFocalPx) return false;

    return true;
}

std::optional<Homography> pitchToImage(const CameraPose& pose) {
    return buildPitchToImage(pose);
}

std::optional<Homography> imageToPitch(const CameraPose& pose) {
    const auto forward = buildPitchToImage(pose);
    if (!forward) return std::nullopt;
    return forward->inverse();
}

std::optional<float> horizonY(const CameraPose& pose, float imageX) {
    const auto H = buildPitchToImage(pose);
    if (!H) return std::nullopt;

    // The horizon is the image of the ground plane's line at infinity. For the
    // homography H mapping (X, Y, 1) to the image, a point at infinity in
    // direction (dx, dy) maps to H * (dx, dy, 0); the horizon is the line
    // through the images of two such directions.
    const auto& m = H->matrix();
    const Eigen::Vector3d p1(m[0] * 1.0 + m[1] * 0.0, m[3] * 1.0 + m[4] * 0.0,
                             m[6] * 1.0 + m[7] * 0.0);
    const Eigen::Vector3d p2(m[0] * 0.0 + m[1] * 1.0, m[3] * 0.0 + m[4] * 1.0,
                             m[6] * 0.0 + m[7] * 1.0);

    const Eigen::Vector3d line = p1.cross(p2);   // a*x + b*y + c = 0
    if (!line.allFinite()) return std::nullopt;
    if (std::abs(line(1)) < 1e-9) return std::nullopt;   // vertical horizon

    const double y = -(line(0) * static_cast<double>(imageX) + line(2)) / line(1);
    if (!std::isfinite(y)) return std::nullopt;
    return static_cast<float>(y);
}

std::optional<CameraRay> rayThroughPixel(const CameraPose& pose, const Vec2& imagePoint) {
    if (!pose.isFinite()) return std::nullopt;
    if (!(pose.focalPx > 0.0f)) return std::nullopt;
    if (!std::isfinite(imagePoint.x) || !std::isfinite(imagePoint.y)) return std::nullopt;

    const Eigen::Matrix3d R = rotation(pose);
    if (R.isZero(0.0)) return std::nullopt;

    // Undo the intrinsics: a pixel becomes a direction in camera axes, where
    // x is right, y is down and z is forward along the lens.
    const Eigen::Vector3d dirCamera((static_cast<double>(imagePoint.x) - pose.principalX) /
                                        pose.focalPx,
                                    (static_cast<double>(imagePoint.y) - pose.principalY) /
                                        pose.focalPx,
                                    1.0);

    // R takes world axes to camera axes, so its transpose brings the direction
    // back out into the world.
    Eigen::Vector3d dirWorld = R.transpose() * dirCamera;
    const double norm = dirWorld.norm();
    if (!(norm > 1e-12) || !dirWorld.allFinite()) return std::nullopt;
    dirWorld /= norm;

    CameraRay ray;
    ray.origin = Vec3{pose.x, pose.y, pose.z};
    ray.direction = Vec3{static_cast<float>(dirWorld(0)), static_cast<float>(dirWorld(1)),
                         static_cast<float>(dirWorld(2))};
    return ray;
}

std::optional<Vec2> projectPoint(const CameraPose& pose, const Vec3& world) {
    if (!pose.isFinite()) return std::nullopt;
    if (!(pose.focalPx > 0.0f)) return std::nullopt;
    if (!std::isfinite(world.x) || !std::isfinite(world.y) || !std::isfinite(world.z)) {
        return std::nullopt;
    }

    const Eigen::Matrix3d R = rotation(pose);
    if (R.isZero(0.0)) return std::nullopt;

    const Eigen::Vector3d c(pose.x, pose.y, pose.z);
    const Eigen::Vector3d p(world.x, world.y, world.z);
    const Eigen::Vector3d inCamera = R * (p - c);

    // Behind the lens, or exactly in its plane, has no image.
    if (!(inCamera(2) > 1e-6)) return std::nullopt;

    const double u = pose.principalX + pose.focalPx * inCamera(0) / inCamera(2);
    const double v = pose.principalY + pose.focalPx * inCamera(1) / inCamera(2);
    if (!std::isfinite(u) || !std::isfinite(v)) return std::nullopt;

    return Vec2{static_cast<float>(u), static_cast<float>(v)};
}

std::optional<std::array<double, 9>> worldToCameraRotation(const CameraPose& pose) {
    if (!pose.isFinite()) return std::nullopt;
    const Eigen::Matrix3d R = rotation(pose);
    if (R.isZero(0.0)) return std::nullopt;
    std::array<double, 9> out{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out[r * 3 + c] = R(r, c);
    return out;
}

} // namespace hm::pitch
