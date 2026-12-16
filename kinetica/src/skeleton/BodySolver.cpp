#include "Kinetica/skeleton/BodySolver.h"

#include "Kinetica/skeleton/NativePose.h"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace hm::skeleton {

namespace {

constexpr double kDeg = M_PI / 180.0;

Eigen::Matrix3d expMap(const Eigen::Vector3d& v) { return quaternionFromRotationVector(v).toRotationMatrix(); }

bool proper(const Eigen::Matrix3d& r) {
    return r.allFinite() && (r.transpose() * r - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() < 1e-6 &&
           r.determinant() > 0;
}

/// Scale for an error vector of length d so its squared length becomes the
/// pseudo-Huber cost 2 c^2 (sqrt(1 + (d/c)^2) - 1): like d^2 when small,
/// like 2 c d when large.
double robust(double d, double c) {
    if (d < 1e-12) return 1.0;
    return std::sqrt(2.0 * c * c * (std::sqrt(1.0 + (d / c) * (d / c)) - 1.0)) / d;
}

/// Radians past [lo, hi] (0 inside).
double past(double value, double lo, double hi) { return std::max(0.0, value - hi) + std::max(0.0, lo - value); }

JointLimit swingTwist(double swingSoft, double swingHard, double twistSoft, double twistHard) {
    JointLimit l;
    l.kind = JointLimit::Kind::SwingTwist;
    l.swing = {swingSoft, swingHard};
    l.twist = {twistSoft, twistHard};
    return l;
}

JointLimit hinge(const Eigen::Vector3d& towards, std::array<double, 2> soft, std::array<double, 2> hard,
                 std::array<double, 2> sideways, std::array<double, 2> twist) {
    JointLimit l;
    l.kind = JointLimit::Kind::Hinge;
    l.bendDirection = towards;
    l.bendSoft = soft;
    l.bendHard = hard;
    l.sideways = sideways;
    l.twist = twist;
    return l;
}

} // namespace

std::vector<JointLimit> defaultLimits(const RigProfile& rig) {
    const Eigen::Matrix3d body = rig.bodyFrame();
    const Eigen::Vector3d forward = body.col(0);
    std::vector<JointLimit> limits(rig.names.size());
    for (std::size_t j = 0; j < rig.names.size(); ++j) {
        const std::string& n = rig.names[j];
        const auto side = [&](const char* name) { return n == std::string("Left") + name || n == std::string("Right") + name; };
        if (n == "Spine" || n == "Spine1" || n == "Spine2") limits[j] = swingTwist(35, 50, 25, 40);
        else if (n == "Neck" || n == "Head") limits[j] = swingTwist(45, 60, 50, 70);
        else if (side("Shoulder")) limits[j] = swingTwist(25, 35, 20, 30);
        else if (side("Arm")) limits[j] = swingTwist(180, 180, 70, 100);
        // Sideways is loose at the elbow: how the upper arm is rolled at rest
        // (palms in, back or down) is not known for an arbitrary rig, and it
        // tilts the hinge plane. GEM-X's elbows on the test clips sit 18 to 33
        // degrees off a plane through the forward direction on most frames.
        else if (side("ForeArm")) limits[j] = hinge(forward, {-5, 145}, {-15, 160}, {45, 65}, {60, 90});
        else if (side("Hand")) limits[j] = swingTwist(60, 80, 25, 40);
        else if (side("UpLeg")) limits[j] = swingTwist(110, 140, 35, 50);
        else if (side("Leg")) limits[j] = hinge(-forward, {-3, 140}, {-10, 155}, {12, 20}, {25, 40});
        else if (side("Foot")) limits[j] = swingTwist(45, 60, 30, 45);
        else if (side("ToeBase")) limits[j] = swingTwist(45, 60, 30, 45);
    }
    return limits;
}

SolverSettings defaultSettings(const RigProfile& rig) {
    SolverSettings s;
    const std::size_t n = rig.names.size();
    s.targetWeight.assign(n, 0.0);
    s.imageWeight.assign(n, 0.0);
    s.stiffness.assign(n, 0.05);
    for (std::size_t j = 0; j < n; ++j) {
        const std::string& name = rig.names[j];
        const auto side = [&](const char* part) { return name == std::string("Left") + part || name == std::string("Right") + part; };
        double w = 0;
        if (side("Foot") || side("ToeBase")) w = 1.0;
        else if (side("Hand")) w = 0.3;
        else if (name == "Head" || side("ForeArm") || side("Leg")) w = 0.2;
        s.targetWeight[j] = s.imageWeight[j] = w;
        if (rig.parents[j] < 0) s.stiffness[j] = 0.5;
        else if (name == "Spine" || name == "Spine1" || name == "Spine2") s.stiffness[j] = 0.5;
        else if (side("Shoulder")) s.stiffness[j] = 0.3;
        else if (name == "Neck" || name == "Head") s.stiffness[j] = 0.1;
    }
    return s;
}

BodySolver::BodySolver(RigProfile rig, std::vector<JointLimit> limits, SolverSettings settings)
    : rig_(std::move(rig)), limits_(std::move(limits)), settings_(std::move(settings)) {
    if (const auto why = rig_.problem(); !why.empty()) throw std::invalid_argument("Body solver rig: " + why);
    const std::size_t n = rig_.names.size();
    const auto defaults = defaultSettings(rig_);
    if (settings_.targetWeight.empty()) settings_.targetWeight = defaults.targetWeight;
    if (settings_.imageWeight.empty()) settings_.imageWeight = defaults.imageWeight;
    if (settings_.stiffness.empty()) settings_.stiffness = defaults.stiffness;
    if (limits_.size() != n || settings_.targetWeight.size() != n || settings_.imageWeight.size() != n ||
        settings_.stiffness.size() != n)
        throw std::invalid_argument("Body solver: limits and weights need one entry per joint");
    for (std::size_t j = 0; j < n; ++j)
        if (!(settings_.stiffness[j] > 0) || settings_.targetWeight[j] < 0 || settings_.imageWeight[j] < 0)
            throw std::invalid_argument("Body solver: stiffness must be positive and weights non-negative");
    if (!(settings_.maxIterations > 0) || !(settings_.maxTurnStep > 0) || !(settings_.maxPelvisStep > 0) ||
        !(settings_.robustScale > 0) || !(settings_.contactWeight >= 0))
        throw std::invalid_argument("Body solver: iterations and step limits must be positive");
    bone_.assign(n, Eigen::Vector3d::Zero());
    for (std::size_t j = 0; j < n; ++j)
        if (rig_.restAim[j]) bone_[j] = *rig_.restAim[j] - rig_.restPositions[j];
    for (std::size_t j = 0; j < n; ++j) {
        const auto& l = limits_[j];
        if (l.kind == JointLimit::Kind::None) continue;
        if (bone_[j].norm() < 1e-9) throw std::invalid_argument("Body solver: " + rig_.names[j] + " has a limit but no bone");
        if (l.kind == JointLimit::Kind::Hinge) {
            const int p = rig_.parents[j];
            if (p < 0 || bone_[static_cast<std::size_t>(p)].norm() < 1e-9)
                throw std::invalid_argument("Body solver: hinge " + rig_.names[j] + " needs a parent bone");
            if (bone_[static_cast<std::size_t>(p)].normalized().cross(l.bendDirection).norm() < 0.1)
                throw std::invalid_argument("Body solver: hinge " + rig_.names[j] + " bends along its parent bone");
        }
    }
}

std::vector<Eigen::Vector3d> BodySolver::positions(const std::vector<Eigen::Matrix3d>& world,
                                                   const Eigen::Vector3d& root) const {
    std::vector<Eigen::Vector3d> p(rig_.names.size());
    for (std::size_t j = 0; j < p.size(); ++j) {
        const int parent = rig_.parents[j];
        p[j] = parent < 0 ? root
                          : Eigen::Vector3d(p[static_cast<std::size_t>(parent)] +
                                            world[static_cast<std::size_t>(parent)] *
                                                (rig_.restPositions[j] - rig_.restPositions[static_cast<std::size_t>(parent)]));
    }
    return p;
}

std::vector<Eigen::Matrix3d> BodySolver::apply(const SolveInput& in, const Eigen::VectorXd& x) const {
    const std::size_t n = rig_.names.size();
    std::vector<Eigen::Matrix3d> out(n);
    for (std::size_t j = 0; j < n; ++j) {
        const Eigen::Matrix3d turn = expMap(x.segment<3>(3 + 3 * static_cast<Eigen::Index>(j)));
        const int p = rig_.parents[j];
        if (p < 0) {
            out[j] = in.world[j] * turn;
        } else {
            const auto ps = static_cast<std::size_t>(p);
            out[j] = out[ps] * (in.world[ps].transpose() * in.world[j]) * turn;
        }
    }
    return out;
}

struct BodySolver::Evaluation {
    Eigen::VectorXd residual;
    SolverTerms terms;
    std::vector<LimitExcess> excess;
};

BodySolver::Evaluation BodySolver::evaluate(const SolveInput& in, const Eigen::VectorXd& x, bool withLimitList) const {
    const std::size_t n = rig_.names.size();
    const auto world = apply(in, x);
    const Eigen::Vector3d shift = x.head<3>();
    const auto pos = positions(world, in.root + shift);
    std::vector<double> r;
    r.reserve(8 * n + 16);
    Evaluation e;
    const auto add = [&](double v, double& term) {
        r.push_back(v);
        term += v * v;
    };
    const double c = settings_.robustScale;
    for (std::size_t j = 0; j < n; ++j)
        if (j < in.targets.size() && in.targets[j] && settings_.targetWeight[j] > 0) {
            const Eigen::Vector3d d = settings_.targetWeight[j] * (pos[j] - *in.targets[j]);
            const double k = robust(d.norm(), c);
            for (int a = 0; a < 3; ++a) add(k * d[a], e.terms.targets);
        }
    if (in.camera) {
        const auto& cam = *in.camera;
        for (std::size_t j = 0; j < n; ++j) {
            if (j >= in.observations.size() || !in.observations[j] || settings_.imageWeight[j] <= 0) continue;
            const auto& o = *in.observations[j];
            if (!(o.score >= settings_.minScore)) continue;
            const Eigen::Vector3d q = cam.linear * pos[j] + cam.offset;
            const double w = settings_.imageWeight[j] * o.score;
            // A point behind the camera has no picture; keep the slots so the
            // residual vector keeps its layout, at no cost.
            Eigen::Vector2d d = Eigen::Vector2d::Zero();
            if (q.z() > 1e-3)
                for (int a = 0; a < 2; ++a)
                    d[a] = w * cam.scale * (cam.focal * q[a] / q.z() + cam.principal[a] - o.pixel[a]) * q.z() / cam.focal;
            const double k = robust(d.norm(), c);
            for (int a = 0; a < 2; ++a) add(k * d[a], e.terms.image);
        }
    }
    for (const auto& pt : in.points) {
        const auto j = static_cast<std::size_t>(pt.joint);
        const Eigen::Vector3d p = pos[j] + world[j] * (pt.rest - rig_.restPositions[j]);
        const Eigen::Vector3d d = settings_.contactWeight * pt.weight * (p - pt.target);
        for (int a = 0; a < 3; ++a) add(d[a], e.terms.contact);
    }
    for (std::size_t j = 0; j < n; ++j)
        for (int a = 0; a < 3; ++a)
            add(settings_.stiffness[j] * x[3 + 3 * static_cast<Eigen::Index>(j) + a], e.terms.deviation);
    for (int a = 0; a < 3; ++a) add(settings_.pelvisWeight * shift[a], e.terms.pelvis);
    for (std::size_t j = 0; j < n; ++j) {
        const auto& lim = limits_[j];
        const int p = rig_.parents[j];
        if (lim.kind == JointLimit::Kind::None || p < 0) continue;
        const auto ps = static_cast<std::size_t>(p);
        const Eigen::Matrix3d local = world[ps].transpose() * world[j];
        const Eigen::Vector3d bone = bone_[j].normalized();
        const Eigen::Vector3d posed = local * bone;
        const double twist = twistAngle(Eigen::Quaterniond(local).normalized(), bone);
        const auto limit = [&](const char* what, double value, double softLo, double softHi, double hardLo, double hardHi) {
            const double s = past(value, softLo * kDeg, softHi * kDeg), h = past(value, hardLo * kDeg, hardHi * kDeg);
            add(settings_.softLimitWeight * s, e.terms.limits);
            add(settings_.hardLimitWeight * h, e.terms.limits);
            if (withLimitList && s > 1e-9)
                e.excess.push_back({static_cast<int>(j), what, value / kDeg, (h > 0 ? h : s) / kDeg, h > 0});
        };
        if (lim.kind == JointLimit::Kind::SwingTwist) {
            const double swing = std::acos(std::clamp(posed.dot(bone), -1.0, 1.0));
            limit("swing", swing, -lim.swing[0], lim.swing[0], -lim.swing[1], lim.swing[1]);
        } else {
            const Eigen::Vector3d u = bone_[ps].normalized();
            const Eigen::Vector3d axis = u.cross(lim.bendDirection).normalized();
            const double bend = std::atan2(u.cross(posed).dot(axis), u.dot(posed));
            const double side = std::asin(std::clamp(posed.dot(axis), -1.0, 1.0));
            limit("bend", bend, lim.bendSoft[0], lim.bendSoft[1], lim.bendHard[0], lim.bendHard[1]);
            limit("sideways", side, -lim.sideways[0], lim.sideways[0], -lim.sideways[1], lim.sideways[1]);
        }
        limit("twist", twist, -lim.twist[0], lim.twist[0], -lim.twist[1], lim.twist[1]);
    }
    if (in.previousTurns) {
        for (std::size_t j = 0; j < n; ++j)
            for (int a = 0; a < 3; ++a)
                add(settings_.temporalWeight * (x[3 + 3 * static_cast<Eigen::Index>(j) + a] - (*in.previousTurns)[j][a]),
                    e.terms.temporal);
    }
    if (in.previousPelvisShift)
        for (int a = 0; a < 3; ++a) add(settings_.temporalPelvisWeight * (shift[a] - (*in.previousPelvisShift)[a]), e.terms.temporal);
    e.residual = Eigen::Map<Eigen::VectorXd>(r.data(), static_cast<Eigen::Index>(r.size()));
    return e;
}

std::vector<LimitExcess> BodySolver::limitExcess(const std::vector<Eigen::Matrix3d>& world) const {
    SolveInput in;
    in.world = world;
    return evaluate(in, Eigen::VectorXd::Zero(3 + 3 * static_cast<Eigen::Index>(rig_.names.size())), true).excess;
}

SolveResult BodySolver::solve(const SolveInput& in) const {
    const std::size_t n = rig_.names.size();
    if (in.world.size() != n) throw std::invalid_argument("Body solver: one rotation per joint is needed");
    for (const auto& w : in.world)
        if (!proper(w)) throw std::invalid_argument("Body solver: rotations must be proper and finite");
    if (!in.root.allFinite()) throw std::invalid_argument("Body solver: non-finite root");
    if (!in.targets.empty() && in.targets.size() != n) throw std::invalid_argument("Body solver: targets need one entry per joint");
    if (!in.observations.empty() && in.observations.size() != n)
        throw std::invalid_argument("Body solver: observations need one entry per joint");
    for (const auto& t : in.targets)
        if (t && !t->allFinite()) throw std::invalid_argument("Body solver: non-finite target");
    for (const auto& o : in.observations)
        if (o && (!o->pixel.allFinite() || !std::isfinite(o->score))) throw std::invalid_argument("Body solver: non-finite observation");
    if (in.camera && (!(in.camera->focal > 0) || !in.camera->linear.allFinite() || !in.camera->offset.allFinite() ||
                      !(in.camera->scale > 0)))
        throw std::invalid_argument("Body solver: unusable camera");
    for (const auto& pt : in.points)
        if (pt.joint < 0 || static_cast<std::size_t>(pt.joint) >= n || !pt.rest.allFinite() || !pt.target.allFinite() ||
            !(pt.weight >= 0 && pt.weight <= 1))
            throw std::invalid_argument("Body solver: unusable point target");
    if (in.previousTurns && in.previousTurns->size() != n)
        throw std::invalid_argument("Body solver: previous corrections need one entry per joint");

    const Eigen::Index dim = 3 + 3 * static_cast<Eigen::Index>(n);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(dim);
    auto current = evaluate(in, x, true);
    SolveResult out;
    out.before = current.terms;
    out.limitsBefore = current.excess;
    double cost = current.residual.squaredNorm();
    double lambda = 1e-3;
    out.stop = "iteration cap";
    for (int it = 0; it < settings_.maxIterations; ++it) {
        ++out.iterations;
        const Eigen::Index m = current.residual.size();
        Eigen::MatrixXd J(m, dim);
        const double h = 1e-6;
        for (Eigen::Index k = 0; k < dim; ++k) {
            Eigen::VectorXd xh = x;
            xh[k] += h;
            J.col(k) = (evaluate(in, xh, false).residual - current.residual) / h;
        }
        const Eigen::MatrixXd A = J.transpose() * J;
        const Eigen::VectorXd g = J.transpose() * current.residual;
        if (g.cwiseAbs().maxCoeff() < 1e-12) {
            out.stop = "converged";
            break;
        }
        bool improved = false;
        for (int attempt = 0; attempt < 8 && !improved; ++attempt) {
            Eigen::MatrixXd damped = A;
            damped.diagonal() += lambda * (A.diagonal().array() + 1e-9).matrix();
            Eigen::VectorXd step = -damped.ldlt().solve(g);
            if (!step.allFinite()) {
                ++out.rejected;
                lambda *= 4;
                continue;
            }
            // Clamp: no joint turns, and the pelvis does not move, further
            // than a set amount in one step.
            const double pelvis = step.head<3>().norm();
            if (pelvis > settings_.maxPelvisStep) step.head<3>() *= settings_.maxPelvisStep / pelvis;
            for (std::size_t j = 0; j < n; ++j) {
                auto s = step.segment<3>(3 + 3 * static_cast<Eigen::Index>(j));
                const double turn = s.norm();
                if (turn > settings_.maxTurnStep) s *= settings_.maxTurnStep / turn;
            }
            const Eigen::VectorXd trial = x + step;
            auto next = evaluate(in, trial, false);
            const double nextCost = next.residual.squaredNorm();
            if (next.residual.allFinite() && std::isfinite(nextCost) && nextCost < cost) {
                const double gain = cost - nextCost;
                x = trial;
                current = std::move(next);
                cost = nextCost;
                lambda = std::max(lambda / 3, 1e-9);
                ++out.accepted;
                improved = true;
                if (gain < 1e-12 + 1e-9 * cost) out.stop = "converged";
            } else {
                ++out.rejected;
                lambda *= 4;
            }
        }
        if (!improved) {
            out.stop = "no step lowers the cost";
            break;
        }
        if (out.stop == "converged") break;
    }
    const auto final = evaluate(in, x, true);
    out.after = final.terms;
    out.limitsAfter = final.excess;
    out.world = apply(in, x);
    out.pelvisShift = x.head<3>();
    out.root = in.root + out.pelvisShift;
    out.positions = positions(out.world, out.root);
    out.turns.resize(n);
    for (std::size_t j = 0; j < n; ++j) out.turns[j] = x.segment<3>(3 + 3 * static_cast<Eigen::Index>(j));
    const auto start = positions(in.world, in.root);
    for (std::size_t j = 0; j < n; ++j) {
        const double d = (out.positions[j] - start[j]).norm();
        if (d > out.largestMove) {
            out.largestMove = d;
            out.largestMoveJoint = static_cast<int>(j);
        }
    }
    return out;
}

} // namespace hm::skeleton
