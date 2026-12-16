#include "Kinetica/skeleton/NativePose.h"

#include <Eigen/SVD>

#include <algorithm>

#include <cmath>
#include <stdexcept>

namespace hm::skeleton {

std::string NativeRest::problem() const {
    const std::size_t n = parents.size();
    if (n < 2) return "the native skeleton needs Root and at least one joint";
    if (orient.size() != n || offsets.size() != n)
        return "the native skeleton has " + std::to_string(n) + " parents but " +
               std::to_string(orient.size()) + " orientations and " + std::to_string(offsets.size()) +
               " offsets";
    for (std::size_t j = 0; j < n; ++j) {
        const int p = parents[j];
        if (j == 0 ? p != -1 : (p < 0 || p >= static_cast<int>(j)))
            return "native parents are not a tree listed parent-first at joint " + std::to_string(j);
        if (!orient[j].allFinite() || !offsets[j].allFinite())
            return "native rest value at joint " + std::to_string(j) + " is not finite";
        const Eigen::Matrix3d& r = orient[j];
        if ((r * r.transpose() - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-5 ||
            r.determinant() < 0.0)
            return "native rest orientation at joint " + std::to_string(j) + " is not a proper rotation";
    }
    if ((orient[0] - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-6)
        return "the virtual Root's rest orientation is not the identity";
    return {};
}

Eigen::Quaterniond quaternionFromRotationVector(const Eigen::Vector3d& v) {
    const double angle = v.norm();
    double s, c;
    if (angle < 1e-4) {
        // sin(a/2)/a and cos(a/2) by their series: exact to double precision here.
        const double a2 = angle * angle;
        s = 0.5 - a2 / 48.0;
        c = 1.0 - a2 / 8.0;
    } else {
        s = std::sin(0.5 * angle) / angle;
        c = std::cos(0.5 * angle);
    }
    Eigen::Quaterniond q(c, s * v.x(), s * v.y(), s * v.z());
    q.normalize();
    return q;
}

std::array<double, 4> toWxyz(const Eigen::Quaterniond& q) { return {q.w(), q.x(), q.y(), q.z()}; }

Eigen::Quaterniond fromWxyz(const std::array<double, 4>& q) { return {q[0], q[1], q[2], q[3]}; }

std::vector<Eigen::Quaterniond> nativeLocalRotations(const NativeRest& rest,
                                                     const std::array<double, 3>& globalOrient,
                                                     const double* bodyPose, std::size_t bodyPoseCount) {
    const std::size_t n = rest.size();
    if (n < 2 || bodyPoseCount != 3 * (n - 2))
        throw std::invalid_argument("body_pose has " + std::to_string(bodyPoseCount) + " values; this skeleton needs " +
                                    std::to_string(n < 2 ? 0 : 3 * (n - 2)));
    std::vector<Eigen::Quaterniond> local(n);
    local[0] = Eigen::Quaterniond::Identity();
    for (std::size_t j = 1; j < n; ++j) {
        const Eigen::Vector3d aa = j == 1 ? Eigen::Vector3d(globalOrient[0], globalOrient[1], globalOrient[2])
                                          : Eigen::Vector3d(bodyPose[3 * (j - 2)], bodyPose[3 * (j - 2) + 1],
                                                            bodyPose[3 * (j - 2) + 2]);
        const Eigen::Matrix3d relative = quaternionFromRotationVector(aa).toRotationMatrix();
        const Eigen::Matrix3d absolute =
            rest.orient[static_cast<std::size_t>(rest.parents[j])].transpose() * relative * rest.orient[j];
        local[j] = Eigen::Quaterniond(absolute).normalized();
    }
    return local;
}

std::vector<Eigen::Isometry3d> forwardKinematics(const NativeRest& rest,
                                                 const std::vector<Eigen::Quaterniond>& local,
                                                 const Eigen::Vector3d& hipsTranslation) {
    const std::size_t n = rest.size();
    if (local.size() != n) throw std::invalid_argument("one local rotation per public joint is needed");
    std::vector<Eigen::Isometry3d> world(n, Eigen::Isometry3d::Identity());
    world[0].linear() = local[0].toRotationMatrix();
    for (std::size_t j = 1; j < n; ++j) {
        Eigen::Isometry3d l = Eigen::Isometry3d::Identity();
        l.linear() = local[j].toRotationMatrix();
        l.translation() = j == 1 ? hipsTranslation : rest.offsets[j];
        world[j] = world[static_cast<std::size_t>(rest.parents[j])] * l;
    }
    return world;
}

std::size_t keepQuaternionSignsContinuous(std::vector<std::vector<Eigen::Quaterniond>>& frames) {
    std::size_t flips = 0;
    for (std::size_t t = 1; t < frames.size(); ++t) {
        if (frames[t].size() != frames[t - 1].size())
            throw std::invalid_argument("every frame needs the same joints");
        for (std::size_t j = 0; j < frames[t].size(); ++j)
            if (frames[t][j].dot(frames[t - 1][j]) < 0.0) {
                frames[t][j].coeffs() = -frames[t][j].coeffs();
                ++flips;
            }
    }
    return flips;
}

std::vector<Eigen::Quaterniond> QuaternionTrack::next(int frame, std::vector<Eigen::Quaterniond> rotations) {
    if (last_ && *last_ + 1 == frame && previous_.size() == rotations.size()) {
        for (std::size_t j = 0; j < rotations.size(); ++j)
            if (rotations[j].dot(previous_[j]) < 0.0) {
                rotations[j].coeffs() = -rotations[j].coeffs();
                ++flips_;
            }
    }
    last_ = frame;
    previous_ = rotations;
    return rotations;
}

double twistAngle(const Eigen::Quaterniond& q, const Eigen::Vector3d& axis) {
    const Eigen::Vector3d a = axis.normalized();
    const double along = q.vec().dot(a);
    double angle = 2.0 * std::atan2(along, q.w());   // (-2pi, 2pi]; q and -q differ by 2pi
    if (angle > M_PI) angle -= 2.0 * M_PI;
    if (angle <= -M_PI) angle += 2.0 * M_PI;
    return angle;
}

std::optional<RigidFit> fitRigid(const std::vector<Eigen::Vector3d>& from,
                                 const std::vector<Eigen::Vector3d>& to) {
    if (from.size() != to.size() || from.size() < 3) return std::nullopt;
    Eigen::Vector3d a = Eigen::Vector3d::Zero(), b = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < from.size(); ++i) {
        a += from[i];
        b += to[i];
    }
    a /= static_cast<double>(from.size());
    b /= static_cast<double>(to.size());
    Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
    for (std::size_t i = 0; i < from.size(); ++i) h += (from[i] - a) * (to[i] - b).transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(h, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (svd.singularValues()[1] < 1e-12) return std::nullopt;
    Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
    d(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0.0 ? -1.0 : 1.0;
    RigidFit fit;
    fit.rotation = svd.matrixV() * d * svd.matrixU().transpose();
    fit.translation = b - fit.rotation * a;
    for (std::size_t i = 0; i < from.size(); ++i)
        fit.maxResidual = std::max(fit.maxResidual, (fit.rotation * from[i] + fit.translation - to[i]).norm());
    return fit;
}

std::optional<double> headingAbout(const Eigen::Vector3d& forward, const Eigen::Vector3d& up,
                                   const Eigen::Vector3d& reference) {
    const Eigen::Vector3d u = up.normalized();
    const Eigen::Vector3d f = forward - u * forward.dot(u);
    const Eigen::Vector3d r = reference - u * reference.dot(u);
    if (f.norm() < 1e-9 || r.norm() < 1e-9) return std::nullopt;
    const Eigen::Vector3d side = u.cross(r.normalized());
    return std::atan2(f.dot(side), f.dot(r.normalized()));
}

} // namespace hm::skeleton

namespace hm::skeleton {

RigProfile nativeRigProfile(const NativeRest& rest, const std::vector<std::string>& names) {
    if (const auto why = rest.problem(); !why.empty()) throw std::invalid_argument("Native skeleton: " + why);
    const std::size_t n = rest.parents.size();
    if (names.size() != n) throw std::invalid_argument("Need one name per native joint");
    const std::vector<double> zero(3 * (n - 2), 0.0);
    const auto local = nativeLocalRotations(rest, {0.0, 0.0, 0.0}, zero.data(), zero.size());
    const auto world = forwardKinematics(rest, local, Eigen::Vector3d::Zero());
    RigProfile r;
    r.names = names;
    r.parents = rest.parents;
    for (std::size_t j = 0; j < n; ++j) {
        r.restPositions.push_back(world[j].translation());
        r.restOrientations.push_back(world[j].linear());
    }
    r.restAim.assign(n, std::nullopt);
    r.aimNames.assign(n, std::string());
    for (std::size_t j = n; j-- > 1;) {   // last child first, so the first child wins
        const auto p = static_cast<std::size_t>(rest.parents[j]);
        if ((r.restPositions[j] - r.restPositions[p]).norm() >= 1e-4) {
            r.restAim[p] = r.restPositions[j];
            r.aimNames[p] = names[j];
        }
    }
    const auto at = [&](const char* name) {
        const auto it = std::find(names.begin(), names.end(), name);
        if (it == names.end()) throw std::invalid_argument(std::string("Native skeleton has no ") + name);
        return static_cast<int>(it - names.begin());
    };
    r.landmarks = {at("Hips"), at("Head"), at("LeftLeg"), at("RightLeg"),
                   at("LeftFoot"), at("RightFoot"), at("LeftToeBase"), at("RightToeBase")};
    return r;
}

} // namespace hm::skeleton
