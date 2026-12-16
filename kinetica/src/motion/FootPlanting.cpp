#include "Kinetica/motion/FootPlanting.h"

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace hm::motion {

const char* toString(FootState state) {
    switch (state) {
    case FootState::Airborne: return "airborne";
    case FootState::Landing: return "landing";
    case FootState::Stance: return "stance";
    case FootState::ToePivot: return "toe_pivot";
    case FootState::Release: return "release";
    }
    return "unknown";
}

namespace {

std::string format(const char* pattern, double a, double b = 0) {
    char text[160];
    std::snprintf(text, sizeof text, pattern, a, b);
    return text;
}

bool finite(const FootObservation& o) {
    return o.heel.allFinite() && o.toe.allFinite() && std::isfinite(o.heelProb) && std::isfinite(o.toeProb) &&
           std::isfinite(o.floor) && std::isfinite(o.swingSpeed);
}

bool startsShot(const std::vector<bool>& breaks, std::size_t t) { return t == 0 || (t < breaks.size() && breaks[t]); }

} // namespace

std::vector<std::array<FootPhase, 2>> trackFootContact(const std::vector<std::array<FootObservation, 2>>& frames,
                                                       const std::vector<bool>& breaks, const ContactSettings& s) {
    if (!breaks.empty() && breaks.size() != frames.size())
        throw std::invalid_argument("Foot contact: one break flag per frame is needed");
    if (!(s.offProb <= s.onProb) || !(s.maxHeight <= s.releaseHeight) || s.fadeFrames < 0 || s.fadeInFrames < 0 || !(s.unlockSpeed > 0))
        throw std::invalid_argument("Foot contact: inconsistent settings");
    std::vector<std::array<FootPhase, 2>> out(frames.size());
    const double fade = s.fadeFrames + 1.0, fadeIn = s.fadeInFrames + 1.0;
    for (int f = 0; f < 2; ++f) {
        bool in = false;
        int held = 0, releaseLeft = 0;
        for (std::size_t t = 0; t < frames.size(); ++t) {
            const auto& o = frames[t][static_cast<std::size_t>(f)];
            if (!finite(o)) throw std::invalid_argument("Foot contact: non-finite observation");
            auto& phase = out[t][static_cast<std::size_t>(f)];
            if (startsShot(breaks, t)) {
                if (in || releaseLeft) phase.why = "new shot";
                in = false;
                releaseLeft = 0;
            }
            const double heelHeight = o.heel.z() - o.floor, toeHeight = o.toe.z() - o.floor;
            const double height = std::min(heelHeight, toeHeight);
            const double p = std::max(o.heelProb, o.toeProb);
            const bool was = in;
            bool kicked = false;
            if (!in) {
                if (p >= s.onProb && height <= s.maxHeight && o.swingSpeed < s.unlockSpeed) {
                    in = true;
                    held = 0;
                    releaseLeft = 0;
                    phase.why = format("down: contact %.2f, sole %.3f m up", p, height);
                }
            } else if (o.swingSpeed >= s.unlockSpeed) {
                in = false;
                kicked = true;
                phase.why = format("unlocked: swinging at %.1f m/s", o.swingSpeed);
            } else if (p < s.offProb) {
                in = false;
                phase.why = format("lifting: contact %.2f", p);
            } else if (height > s.releaseHeight) {
                in = false;
                phase.why = format("lifting: sole %.3f m up", height);
            }
            if (in) {
                const double blend = held < s.fadeInFrames ? (held + 1) / fadeIn : 1.0;
                const bool heelDown = o.heelProb >= s.heelProb && heelHeight <= s.maxHeight;
                // The first frame down (and any fade-in) is the landing.
                phase.state = held < std::max(1, s.fadeInFrames) ? FootState::Landing
                              : heelDown                           ? FootState::Stance
                                                                   : FootState::ToePivot;
                phase.toeWeight = blend;
                phase.heelWeight = heelDown ? blend : 0.0;
                ++held;
                continue;
            }
            if (was && !kicked) releaseLeft = s.fadeFrames;
            if (releaseLeft > 0 && !kicked && toeHeight <= s.maxHeight) {
                phase.state = FootState::Release;
                phase.toeWeight = releaseLeft / fade;
                --releaseLeft;
            } else {
                releaseLeft = 0;
                phase.state = FootState::Airborne;
            }
        }
    }
    return out;
}

namespace {

/// Normal equations built one sparse row at a time.
struct LeastSquares {
    Eigen::MatrixXd normal;
    Eigen::VectorXd rhs;
    explicit LeastSquares(Eigen::Index n) : normal(Eigen::MatrixXd::Zero(n, n)), rhs(Eigen::VectorXd::Zero(n)) {}
    void row(const std::vector<std::pair<Eigen::Index, double>>& a, double b, double weight) {
        if (!(weight > 0)) return;
        for (const auto& [i, x] : a) {
            rhs[i] += weight * x * b;
            for (const auto& [k, y] : a) normal(i, k) += weight * x * y;
        }
    }
    Eigen::VectorXd solve() const {
        Eigen::LDLT<Eigen::MatrixXd> ldlt(normal);
        Eigen::VectorXd x = ldlt.solve(rhs);
        if (ldlt.info() != Eigen::Success || !x.allFinite())
            throw std::runtime_error("Foot planting: the least-squares system could not be solved");
        return x;
    }
};

} // namespace

FootPlan planFootAnchors(const std::vector<Eigen::Vector3d>& roots,
                         const std::vector<std::array<FootObservation, 2>>& frames,
                         const std::vector<std::array<FootPhase, 2>>& phases, const std::vector<bool>& breaks,
                         const PlantSettings& s) {
    const std::size_t n = roots.size();
    if (frames.size() != n || phases.size() != n || (!breaks.empty() && breaks.size() != n))
        throw std::invalid_argument("Foot planting: roots, observations, phases and breaks must match");
    if (!(s.prior > 0) || !(s.verticalPrior > 0) || s.flight < 0 || s.accel < 0 || s.verticalAccel < 0 ||
        !(s.fading > 0 && s.fading <= 1) || !(s.fadeReach > 0)) throw std::invalid_argument("Foot planting: inconsistent settings");
    for (std::size_t t = 0; t < n; ++t) {
        if (!roots[t].allFinite()) throw std::invalid_argument("Foot planting: non-finite root");
        for (const auto& o : frames[t])
            if (!finite(o)) throw std::invalid_argument("Foot planting: non-finite observation");
        for (const auto& p : phases[t])
            if (!(p.heelWeight >= 0 && p.heelWeight <= 1 && p.toeWeight >= 0 && p.toeWeight <= 1))
                throw std::invalid_argument("Foot planting: weights must lie in [0, 1]");
    }
    FootPlan plan;
    plan.offset.assign(n, Eigen::Vector3d::Zero());
    plan.anchorOf.assign(n, {{{-1, -1}, {-1, -1}}});
    const auto weight = [&](std::size_t t, int foot, bool heel) {
        const auto& p = phases[t][static_cast<std::size_t>(foot)];
        return heel ? p.heelWeight : p.toeWeight;
    };
    const auto marker = [&](std::size_t t, int foot, bool heel) -> const Eigen::Vector3d& {
        const auto& o = frames[t][static_cast<std::size_t>(foot)];
        return heel ? o.heel : o.toe;
    };
    std::size_t begin = 0;
    while (begin < n) {
        std::size_t end = begin + 1;
        while (end < n && !startsShot(breaks, end)) ++end;
        // Anchors of this shot: one per contiguous run of a held point.
        const std::size_t firstAnchor = plan.anchors.size();
        for (int foot = 0; foot < 2; ++foot)
            for (const bool heel : {true, false})
                for (std::size_t t = begin; t < end; ++t) {
                    if (weight(t, foot, heel) <= 0) continue;
                    Anchor a{foot, heel, static_cast<int>(t), static_cast<int>(t), {}};
                    while (t + 1 < end && weight(t + 1, foot, heel) > 0) ++t;
                    a.last = static_cast<int>(t);
                    for (auto k = static_cast<std::size_t>(a.first); k <= t; ++k)
                        plan.anchorOf[k][static_cast<std::size_t>(foot)][heel ? 0 : 1] = static_cast<int>(plan.anchors.size());
                    plan.anchors.push_back(a);
                }
        const auto frameCount = static_cast<Eigen::Index>(end - begin);
        const auto anchorCount = static_cast<Eigen::Index>(plan.anchors.size() - firstAnchor);
        const auto o = [&](std::size_t t) { return static_cast<Eigen::Index>(t - begin); };
        // Support at each frame, for the flight smoothness weight.
        const auto free = [&](std::size_t t) {
            double held = 0;
            for (int foot = 0; foot < 2; ++foot) held += std::max(weight(t, foot, true), weight(t, foot, false));
            return std::clamp(1.0 - held, 0.0, 1.0);
        };
        for (int axis = 0; axis < 3; ++axis) {
            // Offsets per frame, plus one free anchor per held point unless
            // the anchors sit on the floor (height, calibrated pitch).
            const bool vertical = axis == 2;
            const bool freeAnchors = !vertical || !s.anchorToFloor;
            LeastSquares ls(frameCount + (freeAnchors ? anchorCount : 0));
            for (std::size_t t = begin; t < end; ++t)
                for (int foot = 0; foot < 2; ++foot)
                    for (const bool heel : {true, false}) {
                        // Only fully held points move the body; a point fading
                        // in or out (landing, lift-off) is still moving, so it
                        // only places its anchor. The legs reach it in C5.
                        const double held = weight(t, foot, heel);
                        if (held <= 0) continue;
                        const double w = held >= 1 ? 1.0 : s.fading * held;
                        const double m = marker(t, foot, heel)[axis];
                        if (freeAnchors) {
                            const int a = plan.anchorOf[t][static_cast<std::size_t>(foot)][heel ? 0 : 1];
                            ls.row({{o(t), 1.0}, {frameCount + (a - static_cast<Eigen::Index>(firstAnchor)), -1.0}}, -m, w);
                        } else {
                            ls.row({{o(t), 1.0}}, frames[t][static_cast<std::size_t>(foot)].floor - m, w);
                        }
                    }
            for (std::size_t t = begin; t < end; ++t) ls.row({{o(t), 1.0}}, 0.0, vertical ? s.verticalPrior : s.prior);
            for (std::size_t t = begin + 1; t + 1 < end; ++t) {
                const std::vector<std::pair<Eigen::Index, double>> second{{o(t - 1), 1.0}, {o(t), -2.0}, {o(t + 1), 1.0}};
                if (!vertical) {
                    const double raw = roots[t - 1][axis] - 2 * roots[t][axis] + roots[t + 1][axis];
                    ls.row(second, -raw, s.flight * free(t));
                }
                ls.row(second, 0.0, vertical ? s.verticalAccel : s.accel);
            }
            const Eigen::VectorXd x = ls.solve();
            for (std::size_t t = begin; t < end; ++t) plan.offset[t][axis] = x[o(t)];
            for (Eigen::Index k = 0; k < anchorCount; ++k) {
                auto& a = plan.anchors[firstAnchor + static_cast<std::size_t>(k)];
                a.at[axis] = freeAnchors ? x[frameCount + k]
                                         : frames[static_cast<std::size_t>(a.first)][static_cast<std::size_t>(a.foot)].floor;
            }
        }
        begin = end;
    }
    plan.weight.assign(n, {{{0, 0}, {0, 0}}});
    std::vector<bool> letGo(plan.anchors.size(), false);   // once let go, a fading point stays free
    for (std::size_t t = 0; t < n; ++t)
        for (int foot = 0; foot < 2; ++foot)
            for (int k = 0; k < 2; ++k) {
                int& a = plan.anchorOf[t][static_cast<std::size_t>(foot)][static_cast<std::size_t>(k)];
                if (a < 0) continue;
                const double w = weight(t, foot, k == 0);
                const Eigen::Vector3d moved = marker(t, foot, k == 0) + plan.offset[t];
                const auto i = static_cast<std::size_t>(a);
                if (w < 1 && (letGo[i] || (moved - plan.anchors[i].at).norm() > s.fadeReach)) {
                    letGo[i] = true;
                    a = -1;
                    continue;
                }
                plan.weight[t][static_cast<std::size_t>(foot)][static_cast<std::size_t>(k)] = w;
            }
    return plan;
}

Eigen::Vector3d centreOfMass(const std::vector<Eigen::Vector3d>& j, const Eigen::Vector3d& headTop,
                             const Eigen::Vector3d& leftHandEnd, const Eigen::Vector3d& rightHandEnd,
                             const Eigen::Vector3d& leftToeEnd, const Eigen::Vector3d& rightToeEnd) {
    if (j.size() != 22) throw std::invalid_argument("Centre of mass: Kinetica's 22 joints are needed");
    // de Leva (1996), table 4, men: mass fraction and centre position from the
    // proximal end. Trunk: neck base to the middle of the hips. Head: top of
    // the head to the neck base. Hands: the wrist-to-knuckle centre lies about
    // a third of the way to the rig's hand end; feet: ankle to toe tip.
    const auto at = [](const Eigen::Vector3d& a, const Eigen::Vector3d& b, double f) { return Eigen::Vector3d(a + f * (b - a)); };
    const Eigen::Vector3d midHips = 0.5 * (j[14] + j[18]);
    struct Part {
        double mass;
        Eigen::Vector3d centre;
    };
    const Part parts[] = {
        {0.0694, at(headTop, j[4], 0.5976)}, {0.4346, at(j[4], midHips, 0.4486)},
        {0.0271, at(j[7], j[8], 0.5772)},    {0.0162, at(j[8], j[9], 0.4574)},
        {0.0061, at(j[9], leftHandEnd, 0.36)}, {0.0271, at(j[11], j[12], 0.5772)},
        {0.0162, at(j[12], j[13], 0.4574)},  {0.0061, at(j[13], rightHandEnd, 0.36)},
        {0.1416, at(j[14], j[15], 0.4095)},  {0.0433, at(j[15], j[16], 0.4459)},
        {0.0137, at(j[16], leftToeEnd, 0.4415)}, {0.1416, at(j[18], j[19], 0.4095)},
        {0.0433, at(j[19], j[20], 0.4459)},  {0.0137, at(j[20], rightToeEnd, 0.4415)},
    };
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    double mass = 0;
    for (const auto& p : parts) {
        sum += p.mass * p.centre;
        mass += p.mass;
    }
    return sum / mass;
}

std::optional<double> outsideSupport(const Eigen::Vector3d& point, const std::vector<Eigen::Vector3d>& support) {
    if (support.empty()) return std::nullopt;
    std::vector<Eigen::Vector2d> pts;
    for (const auto& s : support) pts.emplace_back(s.x(), s.y());
    std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y()); });
    const auto cross = [](const Eigen::Vector2d& o, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
        return (a - o).x() * (b - o).y() - (a - o).y() * (b - o).x();
    };
    std::vector<Eigen::Vector2d> hull;
    for (int pass = 0; pass < 2; ++pass) {
        const std::size_t start = hull.size();
        for (const auto& p : pts) {
            while (hull.size() >= start + 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 1e-12) hull.pop_back();
            hull.push_back(p);
        }
        hull.pop_back();
        std::reverse(pts.begin(), pts.end());
    }
    if (hull.empty()) hull.push_back(pts.front());
    const Eigen::Vector2d q(point.x(), point.y());
    const auto segment = [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
        const Eigen::Vector2d d = b - a;
        const double len = d.squaredNorm();
        const double u = len > 0 ? std::clamp((q - a).dot(d) / len, 0.0, 1.0) : 0.0;
        return (a + u * d - q).norm();
    };
    if (hull.size() >= 3) {
        bool inside = true;
        for (std::size_t i = 0; i < hull.size(); ++i)
            if (cross(hull[i], hull[(i + 1) % hull.size()], q) < 0) inside = false;
        if (inside) return 0.0;
    }
    double best = (hull.front() - q).norm();
    for (std::size_t i = 0; i + 1 < hull.size() || (hull.size() >= 3 && i < hull.size()); ++i)
        best = std::min(best, segment(hull[i], hull[(i + 1) % hull.size()]));
    return best;
}

} // namespace hm::motion
