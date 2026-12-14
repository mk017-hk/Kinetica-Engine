#include "LineCorrespondences.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <random>

namespace hm::pitch::detail {
namespace {
using V = cv::Vec3d;

// All homogeneous image coordinates here are relative to the principal point.
// H = K [R_x R_y t]. After removing K the first two columns must be
// perpendicular and equally long. Solve both equations for f^2 in least
// squares so even a vanishing point at infinity (straight-on pan) works.
struct Solutions {
    cv::Size size;
    const CalibratorConfig& config;
    std::vector<CameraPose> cameras;

    void add(V x, V y, V t, bool midfield = false) {
        if (!(t[2] > 0)) return;
        const double a = 2 * x[2] * y[2], b = x[2] * x[2] - y[2] * y[2];
        const double c = 2 * x.dot(y) - a, d = x.dot(x) - y.dot(y) - b;
        const double denom = a * a + b * b;
        if (!(denom > 1e-20)) return;
        const double f2 = -(a * c + b * d) / denom;
        if (!(f2 > 0)) return;
        const double f = std::sqrt(f2);
        if (f < config.bounds.minFocalPx || f > config.bounds.maxFocalPx) return;
        x[2] *= f;
        y[2] *= f;
        t[2] *= f;
        const double nx = cv::norm(x), ny = cv::norm(y);
        if (nx < 1e-8 || std::abs(nx - ny) > 0.08 * nx || std::abs(x.dot(y)) > 0.08 * nx * ny)
            return;
        t *= 2 / (nx + ny);
        // The main camera is often in the halfway plane. For a short
        // noisy chord also try its normal as the X axis. This is a second
        // hypothesis only, judged against the same evidence as any other.
        if (midfield) emit(cv::normalize(t.cross(y)), y, t, f);
        emit(x * (1 / nx), y, t, f);
    }

    void emit(V x, V y, V t, double f) {
        const V z = cv::normalize(x.cross(y));
        y = z.cross(x);

        CameraPose p;
        p.x = static_cast<float>(-x.dot(t));
        p.y = static_cast<float>(-y.dot(t));
        p.z = static_cast<float>(-z.dot(t));
        p.pan = static_cast<float>(std::atan2(x[2], y[2]));
        p.tilt = static_cast<float>(std::asin(std::clamp(-z[2], -1., 1.)));
        p.roll = static_cast<float>(std::atan2(-z[0], -z[1]));
        p.focalPx = static_cast<float>(f);
        p.principalX = size.width * 0.5f;
        p.principalY = size.height * 0.5f;
        // Choose the near-side representative of the half-turn symmetry.
        if (p.y < 0 && config.bounds.contains(p, config.pitch.halfWidth())) cameras.push_back(p);
    }
};

struct Line {
    V l;
    double length;
};

struct Pair {
    V first, second, vanishing;
};

// Consensus is tested per pair, not once per frame. An arc fragment or a
// stray edge cannot force every other line into the wrong family.
std::vector<Pair> families(const std::vector<Line>& lines, int axis, cv::Size frame) {
    std::vector<Pair> result;
    for (size_t i = 0; i < lines.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            V a = lines[i].l, b = lines[j].l;
            if (std::abs(a[axis]) < 0.24 || std::abs(b[axis]) < 0.24) continue;
            const V vp = a.cross(b);
            if (std::abs(vp[0]) <= 0.5 * frame.width * std::abs(vp[2]) &&
                std::abs(vp[1]) <= 0.5 * frame.height * std::abs(vp[2]))
                continue;
            // The across-pitch vanishing point is above the frame centre.
            if (axis == 0 && vp[1] * vp[2] >= 0) continue;
            const double delta = a[2] / a[axis] - b[2] / b[axis];
            if (std::abs(delta) < 0.035 * frame.height) continue;
            if ((axis == 0) != (delta > 0)) std::swap(a, b);
            result.push_back({a, b, vp});
        }
    }
    return result;
}

void solveLines(const std::vector<Line>& lines, Solutions& out) {
    const auto& p = out.config.pitch;
    const double end = p.halfLength(), side = p.halfWidth();
    const double box = p.penaltyAreaWidth() / 2, goal = p.goalAreaWidth() / 2;
    const std::array<double, 7> xs{-end, -end + p.goalAreaDepth,   -end + p.penaltyAreaDepth,
                                   0,    end - p.penaltyAreaDepth, end - p.goalAreaDepth,
                                   end};
    const std::array<double, 6> ys{-side, -box, -goal, goal, box, side};
    const auto across = families(lines, 0, out.size);
    const auto along = families(lines, 1, out.size);
    for (const auto& u : across) {
        for (const auto& v : along) {
            // Map the unit square onto the four infinite lines. Its origin
            // is their lower-left intersection. Its two directions are the
            // vanishing points, scaled to meet the opposite sides at 1.
            V origin = u.first.cross(v.first);
            const double dx = u.second.dot(v.vanishing);
            const double dy = v.second.dot(u.vanishing);
            if (std::abs(origin[2]) < 0.15 || std::abs(dx) < 1e-6 || std::abs(dy) < 1e-6) continue;
            origin *= 1 / origin[2];
            const V ex = v.vanishing * (-u.second.dot(origin) / dx);
            const V ey = u.vanishing * (-v.second.dot(origin) / dy);
            if (ey[2] <= 0 || ex[2] <= -1 || (origin + ex)[2] + ey[2] <= 0) continue;
            for (size_t i = 0; i < xs.size(); ++i) {
                for (size_t j = 0; j < i; ++j) {
                    const V x = ex * (1 / (xs[i] - xs[j]));
                    for (size_t k = 0; k < ys.size(); ++k) {
                        for (size_t m = 0; m < k; ++m) {
                            const V y = ey * (1 / (ys[k] - ys[m]));
                            out.add(x, y, origin - x * xs[j] - y * ys[m]);
                        }
                    }
                }
            }
        }
    }
}

// At midfield the two boxes may both be off screen. The halfway line and
// centre circle still give correspondences. Fit an ellipse only to propose
// seeds. As for four lines, the acceptance score uses the verified segments.
struct Ellipse {
    cv::Point2f centre;
    cv::Point2f u, v;
    double a, b;

    explicit Ellipse(const cv::RotatedRect& e)
        : centre(e.center), a(e.size.width / 2), b(e.size.height / 2) {
        const double angle = e.angle * CV_PI / 180;
        u = {static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle))};
        v = {-u.y, u.x};
    }

    double error(cv::Point2f p) const {
        const cv::Point2f q = p - centre;
        const double x = u.dot(q) / a, y = v.dot(q) / b;
        // First-order distance to the conic in pixels.
        return std::abs(x * x + y * y - 1) /
               (2 * std::sqrt(x * x / (a * a) + y * y / (b * b) + 1e-16));
    }
};

void solveCentre(const LineDetectionResult& detected, const std::vector<Line>& lines,
                 Solutions& out) {
    const double height = out.size.height;
    const auto& mask = detected.markingMask;
    const double scale = height / mask.rows;
    for (const Line& line : lines) {
        if (line.length < 0.40 * height || std::abs(line.l[0]) < 0.85) continue;
        std::vector<cv::Point2f> pixels;
        for (int row = 0; row < mask.rows; ++row) {
            const auto* data = mask.ptr<uchar>(row);
            for (int col = 0; col < mask.cols; ++col) {
                if (!data[col]) continue;
                const V point(col * scale - out.size.width * 0.5, row * scale - height * 0.5, 1);
                bool straight = false;
                for (const auto& s : lines) {
                    if (s.length > 0.35 * height && std::abs(point.dot(s.l)) < 6 * scale) {
                        straight = true;
                        break;
                    }
                }
                if (!straight) pixels.emplace_back(point[0], point[1]);
            }
        }
        if (pixels.size() < 100) continue;
        std::mt19937 rng(42);
        std::optional<Ellipse> best;
        size_t bestSupport = 0;
        std::vector<cv::Point2f> sample(5);
        const size_t step = std::max<size_t>(1, pixels.size() / 800);
        for (int trial = 0; trial < 600; ++trial) {
            for (auto& p : sample)
                p = pixels[rng() % pixels.size()];
            const Ellipse e(cv::fitEllipse(sample));
            if (!(e.a > 0.04 * height && e.b > 0.16 * height && e.b < 1.3 * height &&
                  e.a < e.b * 0.7 && std::abs(e.u.x) < 0.5))
                continue;
            if (std::abs(line.l.dot(V(e.centre.x, e.centre.y, 1))) > e.b * 0.28) continue;
            size_t support = 0;
            for (size_t i = 0; i < pixels.size(); i += step)
                if (e.error(pixels[i]) < 4 * scale) ++support;
            if (support > bestSupport) {
                best = e;
                bestSupport = support;
            }
        }
        if (!best || bestSupport * step < pixels.size() / 8) continue;
        for (double tolerance : {5., 4., 3., 2.5}) {
            std::vector<cv::Point2f> inliers;
            for (auto p : pixels)
                if (best->error(p) < tolerance * scale) inliers.push_back(p);
            if (inliers.size() < 20) break;
            best = Ellipse(cv::fitEllipse(inliers));
        }
        const auto& e = *best;
        // Transform the observed ellipse to the unit circle. In that frame
        // the halfway line is a chord (a,b,c), a^2+b^2=1. Its pole gives
        // the X vanishing point. The chord endpoints correspond to (0,+/-r).
        const cv::Matx33d B(e.u.x * e.a, e.v.x * e.b, e.centre.x, e.u.y * e.a, e.v.y * e.b,
                            e.centre.y, 0, 0, 1);
        V l = B.t() * line.l;
        l *= (line.l[0] > 0 ? 1 : -1) / std::hypot(l[0], l[1]);
        if (!(std::abs(l[2]) < 0.35)) continue;
        const double s = std::sqrt(1 - l[2] * l[2]);
        const V x = B * V(l[0], l[1], -l[2]) * (1 / s);
        const V y = B * V(l[1], -l[0], 0);
        const V t = B * V(-l[0] * l[2], -l[1] * l[2], 1) * (1 / s);
        // One freedom remains: perspective along the chord. These changes
        // preserve the circle and both endpoints exactly. Recover the lens
        // for each plausible depth ratio and let all other markings vote.
        for (int i = 10; i <= 68; ++i) {
            const double q = i * 0.005;
            out.add(x * std::sqrt(1 - q * q), y + t * q,
                    (t + y * q) * out.config.pitch.centreCircleRadius, true);
        }
    }
}

} // namespace

std::vector<CameraPose> correspondenceCameras(const LineDetectionResult& lines, cv::Size frame,
                                              const CalibratorConfig& config) {
    Solutions out{frame, config, {}};
    std::vector<Line> straight;
    auto pixel = [&](Vec2 p) { return V(p.x - frame.width * 0.5, p.y - frame.height * 0.5, 1); };
    for (const auto& segment : lines.segments) {
        const double length = segment.length();
        if (length < 0.075 * frame.height) continue;
        const V l = pixel(segment.a).cross(pixel(segment.b)) * (1 / length);
        straight.push_back({l, length});
        if (straight.size() == 12) break;
    }
    solveLines(straight, out);
    solveCentre(lines, straight, out);
    return out.cameras;
}

} // namespace hm::pitch::detail
