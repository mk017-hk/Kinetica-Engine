// C7: temporal smoothing of rotations and positions.
#include "Kinetica/signal/MotionSmoother.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

using hm::signal::MotionSmoothing;
using hm::signal::SmoothingReport;
using hm::signal::smoothPositions;
using hm::signal::smoothRotations;
using Q = Eigen::Quaterniond;
using V = Eigen::Vector3d;

namespace {

constexpr double kPi = 3.14159265358979323846;

Q turn(double angle, const V& axis) { return Q(Eigen::AngleAxisd(angle, axis.normalized())); }

double angleBetween(const Q& a, const Q& b) { return 2 * std::acos(std::min(1.0, std::abs(a.dot(b)))); }

std::vector<double> clock(int n, double fps, double start = 0) {
    std::vector<double> t;
    for (int i = 0; i < n; ++i) t.push_back(start + i / fps);
    return t;
}

/// A knee-like swing: two gentle bends a second, about a tilted axis.
Q swing(double t) { return turn(0.6 + 0.5 * std::sin(2 * kPi * 1.2 * t), V(1, 0.2, 0.1)) * turn(0.3, V(0, 0, 1)); }

Q jitter(const Q& q, std::mt19937& rng, double sigma) {
    std::normal_distribution<double> n(0, sigma);
    const V r(n(rng), n(rng), n(rng));
    return r.norm() < 1e-12 ? q : q * Q(Eigen::AngleAxisd(r.norm(), r.normalized()));
}

/// Angular speed between frames, rad/s.
std::vector<double> speeds(const std::vector<Q>& q, const std::vector<double>& t) {
    std::vector<double> s;
    for (std::size_t i = 1; i < q.size(); ++i) s.push_back(angleBetween(q[i - 1], q[i]) / (t[i] - t[i - 1]));
    return s;
}

/// Median jerk (third difference of the per-frame turn), radians per frame^3:
/// what the eye sees as shake.
double jerk(const std::vector<Q>& q) {
    std::vector<V> w;
    for (std::size_t i = 1; i < q.size(); ++i) {
        const Eigen::AngleAxisd a(q[i - 1].conjugate() * q[i]);
        w.push_back(a.axis() * (a.angle() > kPi ? a.angle() - 2 * kPi : a.angle()));
    }
    std::vector<double> j;
    for (std::size_t i = 2; i < w.size(); ++i) j.push_back((w[i] - 2 * w[i - 1] + w[i - 2]).norm());
    std::nth_element(j.begin(), j.begin() + static_cast<std::ptrdiff_t>(j.size() / 2), j.end());
    return j[j.size() / 2];
}

double jerk(const std::vector<V>& p) {
    std::vector<double> j;
    for (std::size_t i = 3; i < p.size(); ++i) j.push_back((p[i] - 3 * p[i - 1] + 3 * p[i - 2] - p[i - 3]).norm());
    std::nth_element(j.begin(), j.begin() + static_cast<std::ptrdiff_t>(j.size() / 2), j.end());
    return j[j.size() / 2];
}

} // namespace

TEST(MotionSmoother, RemovesShakeAndStaysCloserToTheTrueMotion) {
    std::mt19937 rng(7);
    const auto t = clock(150, 30);
    std::vector<Q> truth, seen;
    for (double s : t) {
        truth.push_back(swing(s));
        seen.push_back(jitter(truth.back(), rng, 0.02));   // about 2 degrees of shake
    }
    SmoothingReport report;
    const auto out = smoothRotations(t, seen, {}, {}, {}, &report);
    double before = 0, after = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        before += angleBetween(seen[i], truth[i]);
        after += angleBetween(out[i], truth[i]);
    }
    // Shake faster than the cutoff goes; the part of the noise slower than
    // 6 Hz cannot be told from movement, so the error drops by about a third.
    EXPECT_LT(after, 0.75 * before);
    EXPECT_LT(jerk(out), jerk(seen) / 4);
    EXPECT_EQ(report.segments, 1u);
    EXPECT_LT(report.largestChange, 0.15);
}

TEST(MotionSmoother, AConstantSpinIsLeftExactlyAsItIs) {
    // 24 degrees a frame (720 deg/s): no change in speed, so nothing to smooth.
    const auto t = clock(60, 30);
    std::vector<Q> spin;
    for (double s : t) spin.push_back(turn(4 * kPi * s, V(0.3, 1, 0.2)) * turn(0.4, V(1, 0, 0)));
    const auto out = smoothRotations(t, spin);
    for (std::size_t i = 0; i < t.size(); ++i) EXPECT_LT(angleBetween(out[i], spin[i]), 1e-6) << i;
}

TEST(MotionSmoother, AKickKeepsMostOfItsPeakSpeedAtTheSameFrame) {
    // The lower leg whips through 100 degrees in about 0.13 s, then holds.
    std::mt19937 rng(3);
    const auto t = clock(60, 30);
    std::vector<Q> seen;
    for (double s : t) {
        const double u = std::clamp((s - 1.0) / 0.13, 0.0, 1.0);
        const double angle = 1.75 * (u * u * (3 - 2 * u));
        seen.push_back(jitter(turn(angle, V(1, 0, 0)), rng, 0.01));
    }
    const auto out = smoothRotations(t, seen);
    const auto a = speeds(seen, t), b = speeds(out, t);
    const auto peakA = std::max_element(a.begin(), a.end()), peakB = std::max_element(b.begin(), b.end());
    EXPECT_EQ(peakA - a.begin(), peakB - b.begin());
    EXPECT_GT(*peakB, 0.85 * *peakA);
    // Before and after the kick the leg is where it was.
    EXPECT_LT(angleBetween(out.front(), Q::Identity()), 0.03);
    EXPECT_LT(angleBetween(out.back(), turn(1.75, V(1, 0, 0))), 0.03);
}

TEST(MotionSmoother, AGlitchFrameIsPulledBackWithoutDisturbingItsNeighbours) {
    const auto t = clock(60, 30);
    std::vector<Q> truth, seen;
    for (double s : t) truth.push_back(swing(s));
    seen = truth;
    seen[30] = truth[30] * turn(0.7, V(0, 1, 0));   // 40 degrees off for one frame
    SmoothingReport report;
    const auto out = smoothRotations(t, seen, {}, {}, {}, &report);
    EXPECT_LT(angleBetween(out[30], truth[30]), 0.06);
    EXPECT_LT(angleBetween(out[26], truth[26]), 0.02);
    EXPECT_LT(angleBetween(out[34], truth[34]), 0.02);
    EXPECT_GE(report.glitches, 1u);
}

TEST(MotionSmoother, NeverSmoothsAcrossACutOrALongGap) {
    const auto t = clock(40, 30);
    std::vector<Q> seen;
    for (std::size_t i = 0; i < t.size(); ++i) seen.push_back(i < 20 ? Q::Identity() : turn(1.5, V(0, 0, 1)));
    SmoothingReport report;
    const auto cut = smoothRotations(t, seen, {}, {}, {20}, &report);
    EXPECT_EQ(report.segments, 2u);
    for (std::size_t i = 0; i < t.size(); ++i) EXPECT_LT(angleBetween(cut[i], seen[i]), 1e-6) << i;
    // Without the cut the jump is smoothed (proves the cut mattered).
    const auto joined = smoothRotations(t, seen);
    EXPECT_GT(angleBetween(joined[19], seen[19]), 0.05);
    // A long pause in the timestamps splits it too.
    auto gap = t;
    for (std::size_t i = 20; i < gap.size(); ++i) gap[i] += 1.0;
    const auto split = smoothRotations(gap, seen, {}, {}, {}, &report);
    EXPECT_EQ(report.segments, 2u);
    EXPECT_LT(angleBetween(split[19], seen[19]), 1e-6);
}

TEST(MotionSmoother, GivesTheSameMotionAtDifferentFrameRatesAndUnevenTiming) {
    std::mt19937 rng(11);
    auto smoothAt = [&](double fps, bool uneven) {
        auto t = clock(static_cast<int>(3 * fps), fps);
        if (uneven)
            for (std::size_t i = 1; i + 1 < t.size(); i += 5) t[i] += 0.3 / fps;   // dropped-frame style timing
        std::vector<Q> seen;
        for (double s : t) seen.push_back(jitter(swing(s), rng, 0.015));
        const auto out = smoothRotations(t, seen);
        double worst = 0;
        for (std::size_t i = 5; i + 5 < t.size(); ++i) worst = std::max(worst, angleBetween(out[i], swing(t[i])));
        return worst;
    };
    EXPECT_LT(smoothAt(25, false), 0.035);
    EXPECT_LT(smoothAt(30, true), 0.035);
    EXPECT_LT(smoothAt(60, false), 0.035);
}

TEST(MotionSmoother, FillsFramesWithNoConfidenceAndKeepsInputSigns) {
    const auto t = clock(30, 30);
    std::vector<Q> seen;
    std::vector<double> confidence(t.size(), 1.0);
    for (std::size_t i = 0; i < t.size(); ++i) {
        seen.push_back(swing(t[i]));
        if (i % 2) seen.back().coeffs() *= -1;   // either sign is the same rotation
    }
    for (std::size_t i = 10; i < 14; ++i) {
        confidence[i] = 0;
        seen[i] = turn(2.0, V(0, 1, 0));   // garbage where nothing was seen
    }
    const auto out = smoothRotations(t, seen, {}, confidence);
    for (std::size_t i = 10; i < 14; ++i) EXPECT_LT(angleBetween(out[i], swing(t[i])), 0.03) << i;
    for (std::size_t i = 0; i < t.size(); ++i) EXPECT_GE(out[i].coeffs().dot(seen[i].coeffs()), 0) << i;
}

TEST(MotionSmoother, PositionsKeepSteadyTravelAndLoseShake) {
    std::mt19937 rng(5);
    std::normal_distribution<double> n(0, 0.01);
    const auto t = clock(90, 30);
    std::vector<V> line, seen, truth;
    for (double s : t) {
        line.emplace_back(4.0 * s, 1.0 - 0.5 * s, 0.95);   // a steady jog
        truth.emplace_back(4.0 * s, 0.2 * std::sin(2 * kPi * s), 0.95 + 0.03 * std::sin(2 * kPi * 2.5 * s));
        seen.push_back(truth.back() + V(n(rng), n(rng), n(rng)));
    }
    const auto same = smoothPositions(t, line);
    for (std::size_t i = 0; i < t.size(); ++i) EXPECT_LT((same[i] - line[i]).norm(), 1e-9);
    const auto out = smoothPositions(t, seen);
    double before = 0, after = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        before += (seen[i] - truth[i]).norm();
        after += (out[i] - truth[i]).norm();
    }
    EXPECT_LT(after, 0.75 * before);
    EXPECT_LT(jerk(out), jerk(seen) / 4);
}

TEST(MotionSmoother, RefusesBadInput) {
    const auto t = clock(5, 30);
    std::vector<Q> q(5, Q::Identity());
    EXPECT_THROW(smoothRotations(clock(4, 30), q), std::invalid_argument);
    auto backwards = t;
    backwards[3] = backwards[2];
    EXPECT_THROW(smoothRotations(backwards, q), std::invalid_argument);
    auto bad = q;
    bad[2].coeffs() << NAN, 0, 0, 1;
    EXPECT_THROW(smoothRotations(t, bad), std::invalid_argument);
    EXPECT_THROW(smoothRotations(t, q, {}, {1, 1, -1, 1, 1}), std::invalid_argument);
    MotionSmoothing zero;
    zero.cutoffHz = 0;
    EXPECT_THROW(smoothRotations(t, q, zero), std::invalid_argument);
    EXPECT_THROW(smoothPositions(t, std::vector<V>(5, V(0, 0, NAN))), std::invalid_argument);
}
