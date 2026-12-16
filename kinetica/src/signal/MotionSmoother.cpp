#include "Kinetica/signal/MotionSmoother.h"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace hm::signal {
namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

constexpr double kPi = 3.14159265358979323846;

/// Rotation vector of q (shortest way round).
Vec3 logOf(Eigen::Quaterniond q) {
    if (q.w() < 0) q.coeffs() = -q.coeffs();
    const Vec3 v = q.vec();
    const double s = v.norm();
    if (s < 1e-12) return 2.0 * v;
    return v * (2.0 * std::atan2(s, q.w()) / s);
}

Eigen::Quaterniond expOf(const Vec3& r) {
    const double a = r.norm();
    if (a < 1e-12) return Eigen::Quaterniond(1, 0.5 * r.x(), 0.5 * r.y(), 0.5 * r.z()).normalized();
    return Eigen::Quaterniond(Eigen::AngleAxisd(a, r / a));
}

/// Bursts: full weight up to k, then in proportion (linear penalty).
double huber(double x, double k) { return x <= k ? 1.0 : k / x; }

/// Glitches: full weight up to k, then fading with the square, so a frame
/// ten times further off than k barely pulls at all.
double fading(double x, double k) { return x <= k ? 1.0 : (k / x) * (k / x); }

/// How each kind of track measures, steps and moves. Rotations: differences
/// are logs of relative turns in the earlier frame's axes. Positions: plain
/// vectors.
struct RotationSpace {
    using T = Eigen::Quaterniond;
    static Vec3 minus(const T& a, const T& b) { return logOf(b.conjugate() * a); }   // a "minus" b, in b's axes
    static T plus(const T& a, const Vec3& d) { return (a * expOf(d)).normalized(); }
    /// The step from a to b and how a change at a shows up in it.
    static Mat3 carry(const Vec3& step) { return expOf(-step).toRotationMatrix(); }
    static T between(const T& a, const T& b, double u) { return a.slerp(u, b); }
};

struct PositionSpace {
    using T = Vec3;
    static Vec3 minus(const T& a, const T& b) { return a - b; }
    static T plus(const T& a, const Vec3& d) { return a + d; }
    static Mat3 carry(const Vec3&) { return Mat3::Identity(); }
    static T between(const T& a, const T& b, double u) { return a + u * (b - a); }
};

void check(const std::vector<double>& times, std::size_t n, const std::vector<double>& confidence) {
    if (times.size() != n) throw std::invalid_argument("Smoothing: one time per frame is needed");
    if (!confidence.empty() && confidence.size() != n)
        throw std::invalid_argument("Smoothing: one confidence per frame is needed");
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(times[i])) throw std::invalid_argument("Smoothing: non-finite time");
        if (i && !(times[i] > times[i - 1])) throw std::invalid_argument("Smoothing: times must increase");
        if (!confidence.empty() && !(confidence[i] >= 0 && std::isfinite(confidence[i])))
            throw std::invalid_argument("Smoothing: confidence must be finite and not negative");
    }
}

/// Smooth frames [first, last) of `track` in place against `observed`.
template <class Space>
void solveSegment(const std::vector<double>& times, const std::vector<typename Space::T>& observed,
                  std::vector<typename Space::T>& track, const std::vector<double>& confidence, std::size_t first,
                  std::size_t last, double outlier, double burst, const MotionSmoothing& s, std::size_t& glitches) {
    const std::size_t n = last - first;
    if (n < 3) return;
    std::vector<double> dt(n - 1), h(n - 2), wd(n);
    for (std::size_t i = 0; i + 1 < n; ++i) dt[i] = times[first + i + 1] - times[first + i];
    for (std::size_t i = 0; i + 2 < n; ++i) h[i] = 0.5 * (dt[i] + dt[i + 1]);
    for (std::size_t i = 0; i < n; ++i) {
        const double span = i == 0 ? 0.5 * dt[0] : i + 1 == n ? 0.5 * dt[n - 2] : h[i - 1];
        wd[i] = span * (confidence.empty() ? 1.0 : confidence[first + i]);
    }
    // Frames with no pull: start them between their observed neighbours.
    {
        std::size_t prev = n;
        for (std::size_t i = 0; i < n; ++i) {
            if (wd[i] <= 0) continue;
            if (prev == n) {
                for (std::size_t k = 0; k < i; ++k) track[first + k] = observed[first + i];
            } else {
                for (std::size_t k = prev + 1; k < i; ++k)
                    track[first + k] = Space::between(observed[first + prev], observed[first + i],
                                                      (times[first + k] - times[first + prev]) /
                                                          (times[first + i] - times[first + prev]));
            }
            prev = i;
        }
        if (prev == n) return;   // nothing observed: leave as is
        for (std::size_t k = prev + 1; k < n; ++k) track[first + k] = observed[first + prev];
    }
    const double omega = 2 * kPi * s.cutoffHz;
    const double lambda = 1.0 / (omega * omega * omega * omega);
    using Triplet = Eigen::Triplet<double>;
    // Rounds: a plain smoothing first; then glitches are found and count
    // less (with every change of speed still penalised fully, so a glitch
    // cannot pass as a burst); only then is it decided, once, which
    // accelerations are real bursts (a kick keeps its acceleration through
    // all this, a glitch has gone), and the last rounds protect those.
    constexpr int settle = 1;
    std::vector<double> burstWeight(n > 2 ? n - 2 : 0, 1.0);
    for (int round = 0; round <= settle + s.iterations; ++round) {
        const bool plain = round == 0;
        std::vector<Vec3> e(n), v(n - 1);
        std::vector<Mat3> carry(n - 1);
        for (std::size_t i = 0; i < n; ++i) e[i] = Space::minus(track[first + i], observed[first + i]);
        for (std::size_t i = 0; i + 1 < n; ++i) {
            v[i] = Space::minus(track[first + i + 1], track[first + i]);
            carry[i] = Space::carry(v[i]);
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(3 * static_cast<Eigen::Index>(n));
        std::vector<Triplet> hessian;
        hessian.reserve(n * 9 * 10);
        auto addBlock = [&](std::size_t a, std::size_t b, const Mat3& m) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    if (m(r, c) != 0) hessian.emplace_back(static_cast<int>(3 * a) + r, static_cast<int>(3 * b) + c, m(r, c));
        };
        glitches = 0;
        // Pull towards each frame's measurement.
        if (round == settle)
            for (std::size_t i = 1; i + 1 < n; ++i) {
                const Vec3 a = (v[i] / dt[i] - v[i - 1] / dt[i - 1]) / h[i - 1];
                burstWeight[i - 1] = huber(a.norm(), burst);
            }
        for (std::size_t i = 0; i < n; ++i) {
            if (wd[i] <= 0) continue;
            const double robust = plain ? 1.0 : fading(e[i].norm(), outlier);
            if (robust < 1) ++glitches;
            const double w = wd[i] * robust;
            addBlock(i, i, w * Mat3::Identity());
            g.segment<3>(static_cast<Eigen::Index>(3 * i)) += w * e[i];
        }
        // Small changes in speed. a_i = (v_i/dt_i - v_{i-1}/dt_{i-1}) / h_i,
        // with v_i changing by d_{i+1} - carry_i d_i.
        for (std::size_t i = 1; i + 1 < n; ++i) {
            const double c = 1.0 / h[i - 1];
            const Vec3 a = c * (v[i] / dt[i] - v[i - 1] / dt[i - 1]);
            const double w = lambda * h[i - 1] * burstWeight[i - 1];
            const std::size_t idx[3] = {i + 1, i, i - 1};
            const Mat3 J[3] = {c / dt[i] * Mat3::Identity(), c * (-carry[i] / dt[i] - Mat3::Identity() / dt[i - 1]),
                               c * carry[i - 1] / dt[i - 1]};
            for (int p = 0; p < 3; ++p) {
                g.segment<3>(static_cast<Eigen::Index>(3 * idx[p])) += w * J[p].transpose() * a;
                for (int q = 0; q < 3; ++q) addBlock(idx[p], idx[q], w * J[p].transpose() * J[q]);
            }
        }
        // A tiny pull everywhere keeps the system solvable on unobserved runs.
        for (std::size_t i = 0; i < n; ++i) addBlock(i, i, 1e-12 * Mat3::Identity());
        Eigen::SparseMatrix<double> H(3 * static_cast<Eigen::Index>(n), 3 * static_cast<Eigen::Index>(n));
        H.setFromTriplets(hessian.begin(), hessian.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(H);
        if (solver.info() != Eigen::Success) throw std::runtime_error("Smoothing: the system could not be factorised");
        const Eigen::VectorXd d = solver.solve(-g);
        if (solver.info() != Eigen::Success || !d.allFinite()) throw std::runtime_error("Smoothing: the solve failed");
        for (std::size_t i = 0; i < n; ++i)
            track[first + i] = Space::plus(track[first + i], d.segment<3>(static_cast<Eigen::Index>(3 * i)));
        if (round > settle && d.lpNorm<Eigen::Infinity>() < 1e-9) break;
    }
}

template <class Space>
std::vector<typename Space::T> smoothTrack(const std::vector<double>& times, const std::vector<typename Space::T>& observed,
                                           double outlier, double burst, const MotionSmoothing& s,
                                           const std::vector<double>& confidence, const std::vector<std::size_t>& cuts,
                                           SmoothingReport* report) {
    check(times, observed.size(), confidence);
    if (!(s.cutoffHz > 0) || !(outlier > 0) || !(burst > 0) || s.iterations < 1 || !(s.gapFactor > 1))
        throw std::invalid_argument("Smoothing: settings must be positive");
    auto track = observed;
    const auto starts = segmentStarts(times, cuts, s.gapFactor);
    std::size_t glitches = 0, total = 0;
    for (std::size_t k = 0; k < starts.size(); ++k) {
        const std::size_t first = starts[k], last = k + 1 < starts.size() ? starts[k + 1] : observed.size();
        std::size_t g = 0;
        solveSegment<Space>(times, observed, track, confidence, first, last, outlier, burst, s, g);
        total += g;
    }
    if (report) {
        report->segments = starts.size();
        report->glitches = total;
        std::vector<double> change;
        for (std::size_t i = 0; i < observed.size(); ++i) change.push_back(Space::minus(track[i], observed[i]).norm());
        report->largestChange = change.empty() ? 0 : *std::max_element(change.begin(), change.end());
        if (!change.empty()) {
            std::nth_element(change.begin(), change.begin() + static_cast<std::ptrdiff_t>(change.size() / 2), change.end());
            report->medianChange = change[change.size() / 2];
        }
    }
    return track;
}

} // namespace

std::vector<std::size_t> segmentStarts(const std::vector<double>& times, const std::vector<std::size_t>& cuts,
                                       double gapFactor) {
    std::vector<std::size_t> starts{0};
    if (times.size() < 2) return starts;
    std::vector<double> steps;
    for (std::size_t i = 1; i < times.size(); ++i) steps.push_back(times[i] - times[i - 1]);
    auto sorted = steps;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2), sorted.end());
    const double median = sorted[sorted.size() / 2];
    for (std::size_t i = 1; i < times.size(); ++i)
        if (steps[i - 1] > gapFactor * median) starts.push_back(i);
    for (std::size_t c : cuts)
        if (c > 0 && c < times.size()) starts.push_back(c);
    std::sort(starts.begin(), starts.end());
    starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
    return starts;
}

std::vector<Eigen::Quaterniond> smoothRotations(const std::vector<double>& times,
                                                const std::vector<Eigen::Quaterniond>& rotations,
                                                const MotionSmoothing& settings, const std::vector<double>& confidence,
                                                const std::vector<std::size_t>& cuts, SmoothingReport* report) {
    std::vector<Eigen::Quaterniond> unit;
    unit.reserve(rotations.size());
    for (const auto& q : rotations) {
        if (!q.coeffs().allFinite() || q.norm() < 1e-9) throw std::invalid_argument("Smoothing: invalid rotation");
        unit.push_back(q.normalized());
    }
    auto out = smoothTrack<RotationSpace>(times, unit, settings.outlierRad, settings.burstRadPerS2, settings, confidence,
                                          cuts, report);
    for (std::size_t i = 0; i < out.size(); ++i)
        if (out[i].coeffs().dot(unit[i].coeffs()) < 0) out[i].coeffs() = -out[i].coeffs();
    return out;
}

std::vector<Eigen::Vector3d> smoothPositions(const std::vector<double>& times, const std::vector<Eigen::Vector3d>& positions,
                                             const MotionSmoothing& settings, const std::vector<double>& confidence,
                                             const std::vector<std::size_t>& cuts, SmoothingReport* report) {
    for (const auto& p : positions)
        if (!p.allFinite()) throw std::invalid_argument("Smoothing: non-finite position");
    return smoothTrack<PositionSpace>(times, positions, settings.outlierM, settings.burstMPerS2, settings, confidence,
                                      cuts, report);
}

} // namespace hm::signal
