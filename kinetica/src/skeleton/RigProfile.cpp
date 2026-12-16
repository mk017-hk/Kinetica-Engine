#include "Kinetica/skeleton/RigProfile.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hm::skeleton {

namespace {

bool finite(const Eigen::Vector3d& v) { return v.allFinite(); }

bool properRotation(const Eigen::Matrix3d& r) {
    return r.allFinite() && (r.transpose() * r - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() < 1e-6 &&
           r.determinant() > 0.0;
}

/// The smallest rotation taking direction a onto direction b.
Eigen::Matrix3d swing(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return Eigen::Quaterniond::FromTwoVectors(a, b).toRotationMatrix();
}

double twistAbout(const Eigen::Matrix3d& r, const Eigen::Vector3d& axis) {
    const Eigen::Quaterniond q(r);
    double angle = 2.0 * std::atan2(q.vec().dot(axis), q.w());
    if (angle > M_PI) angle -= 2.0 * M_PI;
    if (angle <= -M_PI) angle += 2.0 * M_PI;
    return angle;
}

} // namespace

int RigProfile::index(const std::string& name) const {
    const auto it = std::find(names.begin(), names.end(), name);
    return it == names.end() ? -1 : static_cast<int>(it - names.begin());
}

std::string RigProfile::problem() const {
    const std::size_t n = names.size();
    if (n == 0) return "the rig has no joints";
    if (parents.size() != n || restPositions.size() != n || restOrientations.size() != n || restAim.size() != n ||
        (!aimNames.empty() && aimNames.size() != n))
        return "the rig's joint lists have different lengths";
    int roots = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const int p = parents[j];
        if (p < -1 || p >= static_cast<int>(j))
            return "joint " + names[j] + " comes before its parent (or has an invalid parent)";
        if (p == -1) ++roots;
        if (!finite(restPositions[j])) return "joint " + names[j] + " has a non-finite rest position";
        if (!properRotation(restOrientations[j]))
            return "joint " + names[j] + "'s rest orientation is not a rotation (mirrored, scaled or skewed)";
        if (restAim[j] && (!finite(*restAim[j]) || (*restAim[j] - restPositions[j]).norm() < 1e-4))
            return "joint " + names[j] + "'s bone has no length";
    }
    if (roots != 1) return "the rig must have exactly one root joint";
    if (std::find(names.begin(), names.end(), std::string()) != names.end()) return "a joint has no name";
    for (std::size_t j = 0; j < n; ++j)
        if (std::count(names.begin(), names.end(), names[j]) != 1) return "joint name " + names[j] + " is repeated";
    const auto& l = landmarks;
    for (int i : {l.pelvis, l.head, l.leftHip, l.rightHip, l.leftFoot, l.rightFoot, l.leftToe, l.rightToe})
        if (i < 0 || i >= static_cast<int>(n)) return "the rig is missing a body landmark (pelvis, head, hips, feet or toes)";

    // Units and handedness, from the body's own axes.
    const Eigen::Vector3d upRaw = restPositions[l.head] - restPositions[l.pelvis];
    const Eigen::Vector3d leftRaw = restPositions[l.leftHip] - restPositions[l.rightHip];
    if (upRaw.norm() < 1e-6 || leftRaw.norm() < 1e-6) return "the rig's head, pelvis or hips coincide";
    const Eigen::Vector3d up = upRaw.normalized();
    const Eigen::Vector3d side = leftRaw - up * leftRaw.dot(up);
    if (side.norm() < 1e-6) return "the rig's hips are stacked vertically";
    const Eigen::Vector3d left = side.normalized(), forward = left.cross(up);
    for (const auto [foot, toe] : {std::pair{l.leftFoot, l.leftToe}, std::pair{l.rightFoot, l.rightToe}})
        if (!((restPositions[toe] - restPositions[foot]).dot(forward) > 0.0))
            return "the toes point backwards: left and right are swapped or the rig is mirrored";
    double low = std::numeric_limits<double>::max(), high = std::numeric_limits<double>::lowest();
    for (int i : {l.leftFoot, l.rightFoot, l.leftToe, l.rightToe}) low = std::min(low, restPositions[i].dot(up));
    for (std::size_t j = 0; j < n; ++j) {
        high = std::max(high, restPositions[j].dot(up));
        if (restAim[j]) high = std::max(high, restAim[j]->dot(up));
    }
    const double height = high - low;
    if (!(height >= 1.0 && height <= 2.6))
        return "the rig is " + std::to_string(height) + " units tall; it must be a person in metres (1.0 to 2.6)";

    // Rest round trip: local rotations and offsets rebuild the rest pose.
    const auto local = restLocalRotations();
    std::vector<Eigen::Matrix3d> world(n);
    std::vector<Eigen::Vector3d> where(n);
    for (std::size_t j = 0; j < n; ++j) {
        const int p = parents[j];
        if (p < 0) {
            world[j] = local[j];
            where[j] = restPositions[j];
        } else {
            const auto ps = static_cast<std::size_t>(p);
            const Eigen::Vector3d offset = restOrientations[ps].transpose() * (restPositions[j] - restPositions[ps]);
            world[j] = world[ps] * local[j];
            where[j] = where[ps] + world[ps] * offset;
        }
        if ((where[j] - restPositions[j]).norm() > 1e-6 ||
            Eigen::AngleAxisd(world[j].transpose() * restOrientations[j]).angle() > 1e-9)
            return "joint " + names[j] + "'s rest pose does not survive a round trip through local rotations";
    }
    return {};
}

Eigen::Matrix3d RigProfile::bodyFrame() const {
    const auto& l = landmarks;
    const Eigen::Vector3d up = (restPositions[l.head] - restPositions[l.pelvis]).normalized();
    const Eigen::Vector3d raw = restPositions[l.leftHip] - restPositions[l.rightHip];
    const Eigen::Vector3d left = (raw - up * raw.dot(up)).normalized();
    Eigen::Matrix3d f;
    f.col(0) = left.cross(up);
    f.col(1) = left;
    f.col(2) = up;
    return f;
}

double RigProfile::pelvisHeight() const {
    const auto& l = landmarks;
    const Eigen::Vector3d up = bodyFrame().col(2);
    double low = std::numeric_limits<double>::max();
    for (int i : {l.leftFoot, l.rightFoot, l.leftToe, l.rightToe}) low = std::min(low, restPositions[i].dot(up));
    return restPositions[l.pelvis].dot(up) - low;
}

std::vector<Eigen::Matrix3d> RigProfile::restLocalRotations() const {
    std::vector<Eigen::Matrix3d> local(names.size());
    for (std::size_t j = 0; j < names.size(); ++j) {
        const int p = parents[j];
        local[j] = p < 0 ? restOrientations[j]
                         : Eigen::Matrix3d(restOrientations[static_cast<std::size_t>(p)].transpose() * restOrientations[j]);
    }
    return local;
}

std::string skinWeightProblem(std::size_t jointCount, const std::vector<std::vector<int>>& joints,
                              const std::vector<std::vector<double>>& weights) {
    if (joints.size() != weights.size()) return "skin joints and weights cover different vertices";
    for (std::size_t v = 0; v < joints.size(); ++v) {
        if (joints[v].size() != weights[v].size()) return "vertex " + std::to_string(v) + " has mismatched influences";
        double total = 0;
        for (std::size_t k = 0; k < joints[v].size(); ++k) {
            const double w = weights[v][k];
            if (!std::isfinite(w) || w < 0) return "vertex " + std::to_string(v) + " has a negative or non-finite weight";
            if (w > 0 && (joints[v][k] < 0 || static_cast<std::size_t>(joints[v][k]) >= jointCount))
                return "vertex " + std::to_string(v) + " follows a joint the rig does not have";
            total += w;
        }
        if (std::abs(total - 1.0) > 1e-4)
            return "vertex " + std::to_string(v) + "'s weights sum to " + std::to_string(total) + ", not 1";
    }
    return {};
}

RotationTransfer::RotationTransfer(RigProfile source, RigProfile target, std::vector<JointLink> links)
    : source_(std::move(source)), target_(std::move(target)), links_(std::move(links)) {
    if (const auto why = source_.problem(); !why.empty()) throw std::invalid_argument("Source rig: " + why);
    if (const auto why = target_.problem(); !why.empty()) throw std::invalid_argument("Target rig: " + why);
    const std::size_t n = target_.names.size();
    if (links_.size() != n) throw std::invalid_argument("Need one link per target joint");
    const int sourceCount = static_cast<int>(source_.names.size());
    for (std::size_t j = 0; j < n; ++j) {
        const auto& link = links_[j];
        if (link.source < -1 || link.source >= sourceCount)
            throw std::invalid_argument("Target joint " + target_.names[j] + " links to a source joint that does not exist");
        if (link.twistOf >= 0) {
            if (link.source >= 0 || target_.parents[j] < 0 || link.twistOf <= static_cast<int>(j) ||
                link.twistOf >= static_cast<int>(n) || links_[static_cast<std::size_t>(link.twistOf)].source < 0 ||
                !(link.twistShare >= 0.0 && link.twistShare <= 1.0))
                throw std::invalid_argument("Twist bone " + target_.names[j] +
                                            " needs a parent, a later driven joint and a share from 0 to 1");
        }
    }
    if (links_[0].source < 0) throw std::invalid_argument("The target root must follow a source joint");

    axes_ = source_.bodyFrame() * target_.bodyFrame().transpose();
    align_.assign(n, Eigen::Matrix3d::Identity());
    twistAxis_.assign(n, Eigen::Vector3d::Zero());
    for (std::size_t j = 0; j < n; ++j) {
        const int p = target_.parents[j];
        const Eigen::Matrix3d inherited = p < 0 ? Eigen::Matrix3d::Identity() : align_[static_cast<std::size_t>(p)];
        const auto& link = links_[j];
        align_[j] = inherited;
        if (link.source >= 0 && target_.restAim[j]) {
            const auto s = static_cast<std::size_t>(link.source);
            if (link.sourceAimJoint >= sourceCount || link.sourceAimJoint == link.source)
                throw std::invalid_argument("Target joint " + target_.names[j] + " aims at an unusable source joint");
            const auto aim = link.sourceAim ? link.sourceAim
                             : link.sourceAimJoint >= 0
                                 ? std::optional<Eigen::Vector3d>(source_.restPositions[static_cast<std::size_t>(link.sourceAimJoint)])
                                 : source_.restAim[s];
            if (aim) {
                const Eigen::Vector3d dT = axes_ * (*target_.restAim[j] - target_.restPositions[j]);
                const Eigen::Vector3d dS = *aim - source_.restPositions[s];
                if (dS.norm() < 1e-6) throw std::invalid_argument("Source bone for " + target_.names[j] + " has no length");
                align_[j] = swing(dT.normalized(), dS.normalized());
            }
        }
        if (link.twistOf >= 0) {
            const Eigen::Vector3d d = target_.restPositions[static_cast<std::size_t>(link.twistOf)] - target_.restPositions[j];
            if (d.norm() < 1e-6) throw std::invalid_argument("Twist bone " + target_.names[j] + " has no direction");
            twistAxis_[j] = d.normalized();
        }
    }
    heightRatio_ = target_.pelvisHeight() / source_.pelvisHeight();
    if (!(heightRatio_ > 0.0) || !std::isfinite(heightRatio_)) throw std::invalid_argument("A rig's pelvis is not above its feet");
}

std::vector<Eigen::Matrix3d> RotationTransfer::transfer(const std::vector<Eigen::Matrix3d>& sourceWorld) const {
    if (sourceWorld.size() != source_.names.size()) throw std::invalid_argument("Need one world rotation per source joint");
    const std::size_t n = target_.names.size();
    std::vector<Eigen::Matrix3d> g(n, Eigen::Matrix3d::Identity());
    for (std::size_t j = 0; j < n; ++j) {
        const int s = links_[j].source;
        if (s < 0) continue;
        const auto ss = static_cast<std::size_t>(s);
        if (!sourceWorld[ss].allFinite()) throw std::invalid_argument("Non-finite source rotation at " + source_.names[ss]);
        const Eigen::Matrix3d delta = sourceWorld[ss] * source_.restOrientations[ss].transpose();
        g[j] = delta * align_[j] * axes_;
    }
    // Bones spanning extra source joints: swing onto the posed source direction.
    bool spanning = false;
    for (const auto& link : links_) spanning |= link.sourceAimJoint >= 0;
    if (spanning) {
        const std::size_t m = source_.names.size();
        std::vector<Eigen::Vector3d> at(m, Eigen::Vector3d::Zero());
        for (std::size_t s = 0; s < m; ++s) {
            const int p = source_.parents[s];
            if (p < 0) continue;
            const auto ps = static_cast<std::size_t>(p);
            at[s] = at[ps] + sourceWorld[ps] * source_.restOrientations[ps].transpose() *
                                 (source_.restPositions[s] - source_.restPositions[ps]);
        }
        for (std::size_t j = 0; j < n; ++j) {
            const auto& link = links_[j];
            if (link.source < 0 || link.sourceAimJoint < 0 || !target_.restAim[j]) continue;
            const Eigen::Vector3d want = at[static_cast<std::size_t>(link.sourceAimJoint)] - at[static_cast<std::size_t>(link.source)];
            const Eigen::Vector3d have = g[j] * (*target_.restAim[j] - target_.restPositions[j]);
            if (want.norm() < 1e-9) continue;
            g[j] = swing(have.normalized(), want.normalized()) * g[j];
        }
    }
    for (std::size_t j = 1; j < n; ++j) {
        if (links_[j].source >= 0) continue;
        const auto p = static_cast<std::size_t>(target_.parents[j]);
        g[j] = g[p];
        if (links_[j].twistOf >= 0) {
            const Eigen::Matrix3d relative = g[p].transpose() * g[static_cast<std::size_t>(links_[j].twistOf)];
            const double twist = twistAbout(relative, twistAxis_[j]);
            g[j] = g[p] * Eigen::AngleAxisd(links_[j].twistShare * twist, twistAxis_[j]).toRotationMatrix();
        }
    }
    return g;
}

std::vector<Eigen::Vector3d> RotationTransfer::positions(const std::vector<Eigen::Matrix3d>& world,
                                                         const Eigen::Vector3d& root) const {
    const std::size_t n = target_.names.size();
    if (world.size() != n) throw std::invalid_argument("Need one world rotation per target joint");
    std::vector<Eigen::Vector3d> p(n);
    for (std::size_t j = 0; j < n; ++j) {
        const int parent = target_.parents[j];
        if (parent < 0) {
            p[j] = root;
            continue;
        }
        const auto ps = static_cast<std::size_t>(parent);
        p[j] = p[ps] + world[ps] * (target_.restPositions[j] - target_.restPositions[ps]);
    }
    return p;
}

std::vector<Eigen::Matrix3d> RotationTransfer::localRotations(const std::vector<Eigen::Matrix3d>& world) const {
    const std::size_t n = target_.names.size();
    if (world.size() != n) throw std::invalid_argument("Need one world rotation per target joint");
    std::vector<Eigen::Matrix3d> local(n);
    for (std::size_t j = 0; j < n; ++j) {
        const Eigen::Matrix3d mine = world[j] * target_.restOrientations[j];
        const int p = target_.parents[j];
        if (p < 0) {
            local[j] = mine;
        } else {
            const auto ps = static_cast<std::size_t>(p);
            local[j] = (world[ps] * target_.restOrientations[ps]).transpose() * mine;
        }
    }
    return local;
}

} // namespace hm::skeleton
