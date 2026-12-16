#pragma once
#include "Kinetica/skeleton/RigProfile.h"
#include "Kinetica/skeleton/BodySolver.h"
#include "Kinetica/pitch/BodyMotion.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>

namespace preview::hands {
using M = Eigen::Matrix3d;
using V = Eigen::Vector3d;
using Pixel = Eigen::Vector2d;
constexpr double rad = 0.017453292519943295;
using Params = std::array<double, 23>; // flexion, radial deviation, roll, then spread + 3 bends per digit
inline M turn(const V& axis, double angle) { return Eigen::AngleAxisd(angle, axis).toRotationMatrix(); }

// The forearm axis is the line through elbow and wrist. Radial points
// toward the thumb. Positive flexion closes toward the palm on both sides.
struct Wrist {
    V axis, radial, palm;
    int sign;
    Wrist(V direction, int side) : axis(direction.normalized()), sign(side) {
        radial = (V::UnitZ() - axis * axis.z()).normalized();
        palm = sign * axis.cross(radial);
    }
    M rotation(const Params& q) const {
        return turn(axis, q[2]) * turn(axis.cross(radial), q[1]) * turn(axis.cross(palm), q[0]);
    }
    Params decompose(const M& rel) const {
        const V moved = rel * radial;
        const double roll = std::atan2(axis.dot(radial.cross(moved)), radial.dot(moved));
        const V aim = turn(axis, -roll) * rel * axis;
        return {std::asin(std::clamp(aim.dot(palm), -1., 1.)), std::atan2(aim.dot(radial), aim.dot(axis)), roll};
    }
};
inline void limit(Params& q) {
    // Conservative animation ranges, in degrees. Roll belongs to the forearm.
    q[0] = std::clamp(q[0], -65 * rad, 75 * rad);
    q[1] = std::clamp(q[1], -35 * rad, 20 * rad);
    q[2] = std::clamp(q[2], -85 * rad, 85 * rad);
    for (int i = 3; i < 23; i += 4) {
        double spread = (i == 3 ? 40 : (i == 7 || i == 19 ? 17 : 10)) * rad;
        q[i] = std::clamp(q[i], -spread, spread);
        q[i + 1] = std::clamp(q[i + 1], -12 * rad, (i == 3 ? 50 : 85) * rad);
        q[i + 2] = std::clamp(q[i + 2], 0., (i == 3 ? 65 : 105) * rad);
        q[i + 3] = std::clamp(q[i + 3], 0., 75 * rad);
    }
}

struct State {
    int last = -2;
    Params correction{};
    double blend = 0;
};
struct Pose {
    M wrist, twist;
    std::array<M, 15> bones;
    std::array<V, 20> points;
};
struct Result {
    Pose pose;
    Params native, angles;
    bool tracked = false;
    int count = 0;
    double span = 0, blend = 0, before = 0, after = 0;
    std::array<Pixel, 20> baseline, projected;
};

inline Result fit(int side, const hm::skeleton::RotationTransfer& transfer, const std::vector<M>& native,
                  const std::vector<M>& body, const V& centre, const hm::pitch::BodyMotionFrame& frame,
                  const hm::skeleton::SolverCamera& cam, State& state, bool useImage) {
    const auto& rig = transfer.target();
    const int hand = side ? 13 : 9, first = 22 + 16 * side, source = side ? 42 : 14;
    if (rig.names.size() != 54 || native.size() != 54 || body.size() < 22)
        throw std::invalid_argument("Hand fitting needs the complete player finger rig");
    if (!frame.native || frame.native->observationsPx.size() != 77)
        throw std::invalid_argument("Hand fitting needs saved GEM-X native77 observations");
    const auto& rest = rig.restPositions;
    const Wrist w(rest[hand] - rest[hand - 1], side ? -1 : 1);
    const auto& obs = frame.native->observationsPx;
    const auto pixel = [&](int j) { return Pixel(obs[j][0], obs[j][1]); };
    Result out;
    // C4 aims at Middle1, a short offset inside the palm. Undo its
    // bind alignment before measuring wrist angles. The neutral palm
    // points along the forearm (SOMA wrist to Middle2).
    const M neutral = Eigen::Quaterniond::FromTwoVectors(rest[first + 7] - rest[hand], w.axis).toRotationMatrix();
    auto palmFrame = [&](int j) -> M {
        return native[j] * transfer.alignment()[j].transpose() * transfer.alignment()[hand - 1] * neutral;
    };
    const M measured = palmFrame(hand);
    const M corrected = body[hand] * native[hand].transpose() * measured;
    out.native = w.decompose(native[hand - 1].transpose() * measured * neutral.transpose());
    Params prior = w.decompose(body[hand - 1].transpose() * corrected * neutral.transpose());
    // C5 has its own conservative twist limit. Use native forearm roll
    // independently of its wrist swing and distribute it over the helper.
    prior[2] = out.native[2];
    const auto project = [&](const V& p) -> Pixel {
        V c = cam.linear * p + cam.offset;
        if (!(c.z() > 1e-4)) throw std::runtime_error("Hand behind motion camera");
        return cam.principal + cam.focal * c.head<2>() / c.z();
    };
    const Pixel wristPx = project(centre);
    const double scale = cam.focal * .175 / (cam.linear * centre + cam.offset).z() / cam.scale;
    std::array<Pixel, 20> target;
    std::array<double, 20> score{};
    std::array<V, 5> flex, spread;
    int supported = 0;
    for (int d = 0; d < 5; ++d) {
        const int j = first + 1 + 3 * d;
        const V dir = (rest[j + 1] - rest[j]).normalized();
        const V inward = d == 0 ? -w.radial : w.palm;
        flex[d] = dir.cross(inward).normalized();
        spread[d] = dir.cross(flex[d]).normalized();
        int good = 0;
        for (int k = 0; k < 4; ++k) {
            const int i = 4 * d + k, s = source + (d == 0 ? 1 : 1 + 5 * d) + k;
            target[i] = pixel(s);
            double dist = (target[i] - pixel(source)).norm();
            if (obs[s][2] >= .55 && dist < 1.65 * scale && obs[source][2] >= .55) {
                score[i] = std::min(1., obs[s][2]);
                out.span = std::max(out.span, dist);
                ++out.count;
                ++good;
            }
        }
        if (good >= 3) ++supported;
        // Read bend in the original palm frame, independent of C5's body correction.
        for (int k = 0; k < 3; ++k) {
            const M relative = (k ? palmFrame(j + k - 1) : measured).transpose() * palmFrame(j + k);
            const Eigen::AngleAxisd aa(relative);
            prior[4 + 4 * d + k] = aa.axis().dot(flex[d]) * aa.angle();
            if (!k) prior[3 + 4 * d] = aa.axis().dot(spread[d]) * aa.angle();
        }
    }
    limit(prior);
    auto evaluate = [&](const Params& q) {
        Pose p;
        p.wrist = body[hand - 1] * w.rotation(q) * neutral;
        p.twist = body[hand - 1] * turn(w.axis, .64 * q[2]);
        for (int d = 0; d < 5; ++d) {
            int j = first + 1 + 3 * d;
            p.points[4 * d] = centre + p.wrist * (rest[j] - rest[hand]);
            M r = p.wrist * turn(spread[d], q[3 + 4 * d]);
            for (int k = 0; k < 3; ++k) {
                r = r * turn(flex[d], q[4 + 4 * d + k]);
                p.bones[3 * d + k] = r;
                p.points[4 * d + k + 1] = p.points[4 * d + k] + r * (*rig.restAim[j + k] - rest[j + k]);
            }
        }
        return p;
    };
    if (state.last + 1 != frame.frame) state = State{};
    state.last = frame.frame;
    out.tracked = useImage && supported >= 3 && out.count >= 12 && scale >= 42 && out.span >= 35 &&
                  (wristPx - pixel(source)).norm() < .85 * scale;
    // Fit wrist-relative picture points so a misplaced root cannot force
    // the hand into a fist. Bound the effect of an isolated bad landmark.
    const Pixel shift = wristPx - pixel(source);
    const auto cost = [&](const Params& q) {
        auto pose = evaluate(q);
        double loss = 0;
        for (int i = 0; i < 20; ++i)
            if (score[i] > 0) {
                const Pixel now = project(pose.points[i]);
                const double err = (now - target[i] - .8 * shift).norm() / scale;
                loss += score[i] * err * err / (1. + err * err / .36);
                // Foreshortening and a different hand size can place an observed
                // tip beyond reach. Match the projected finger direction too.
                if (i % 4 && score[i - 1] > 0) {
                    const Pixel desired = target[i] - target[i - 1];
                    const Pixel actual = now - project(pose.points[i - 1]);
                    if (desired.norm() > .055 * scale && actual.norm() > .01 * scale) {
                        const double cosine = actual.normalized().dot(desired.normalized());
                        loss += .018 * std::min(score[i], score[i - 1]) * (1 - cosine);
                    }
                }
            }
        for (int i = 0; i < 23; ++i) {
            const double change = q[i] - prior[i];
            loss += (i < 3 ? .022 : .003) * change * change;
        }
        return loss;
    };
    Params fitted = prior;
    if (out.tracked) {
        double best = cost(fitted);
        auto warm = prior;
        for (int k = 0; k < 23; ++k)
            warm[k] += state.correction[k];
        limit(warm);
        if (cost(warm) < best) {
            fitted = warm;
            best = cost(warm);
        }
        for (double step : {.42, .28, .18, .12, .08, .05, .03, .015}) {
            for (int k = 0; k < 23; ++k) {
                Params base = fitted;
                for (double delta : {step, -step}) {
                    Params trial = base;
                    trial[k] += delta;
                    limit(trial);
                    const double value = cost(trial);
                    if (value < best) {
                        fitted = trial;
                        best = value;
                    }
                }
            }
        }
    }
    const double gain = out.tracked ? .60 : .32;
    state.blend += gain * ((out.tracked ? 1. : 0.) - state.blend);
    out.blend = state.blend;
    for (int k = 0; k < 23; ++k) {
        state.correction[k] += gain * (fitted[k] - prior[k] - state.correction[k]);
        out.angles[k] = prior[k] + state.correction[k];
    }
    limit(out.angles);
    out.pose = evaluate(out.angles);
    // Baseline uses the same rig and wrist constraints without fitting image points.
    const auto base = evaluate(prior);
    for (int d = 0; d < 5; ++d) {

        for (int k = 0; k < 4; ++k) {
            int i = 4 * d + k;
            out.baseline[i] = project(base.points[i]);
            out.projected[i] = project(out.pose.points[i]);
            if (score[i] > 0) {
                out.before += (out.baseline[i] - target[i]).norm();
                out.after += (out.projected[i] - target[i]).norm();
            }
        }
    }
    return out;
}
} // namespace preview::hands
