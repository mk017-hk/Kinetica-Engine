#include "Kinetica/pitch/ShotCamera.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace hm::pitch {

namespace {

using Point = cv::Point2f;
struct Track {
    cv::Vec3d ray;
    Point observed;
};

cv::Matx33d rotation(const CameraPose& pose) {
    const auto values = worldToCameraRotation(pose).value();
    return cv::Matx33d(values.data());
}

cv::Point2d project(const CameraPose& pose, const cv::Matx33d& r, const Track& track) {
    const auto v = r * track.ray;
    return {pose.principalX + pose.focalPx * v[0] / v[2],
            pose.principalY + pose.focalPx * v[1] / v[2]};
}

// The central camera pivots on a tripod. With a fixed centre the same
// background ray must rotate into the next image, regardless of depth.
std::optional<CameraPose> advance(const CameraPose& prev, const cv::Mat& a, const cv::Mat& b,
                                  const cv::Mat& mask, const cv::Mat& nextMask, CameraFrame& out) {
    std::vector<Point> points, next, back;
    const int stride = std::max(16, a.rows / 14);
    for (int y = stride; y < a.rows - stride / 2; y += stride)
        for (int x = stride; x < a.cols - stride / 2; x += stride)
            if (mask.at<uchar>(y, x)) points.emplace_back(x, y);
    if (points.size() < 20) return {};
    std::vector<uchar> good, reverse;
    std::vector<float> err;
    const cv::TermCriteria stop(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.01);
    cv::calcOpticalFlowPyrLK(a, b, points, next, good, err, {31, 31}, 3, stop, 0, 1.e-5);
    cv::calcOpticalFlowPyrLK(b, a, next, back, reverse, cv::noArray(), {31, 31}, 3, stop, 0, 1.e-5);
    std::vector<Track> tracks;
    auto inverse = rotation(prev).t();
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Point q = next[i];
        if (!good[i] || !reverse[i] || err[i] > 12 || cv::norm(points[i] - back[i]) > 0.8 ||
            !cv::Rect(0, 0, b.cols, b.rows).contains(cv::Point(q)) || !nextMask.at<uchar>(cv::Point(q))) continue;
        const auto p = points[i];
        tracks.push_back({inverse * cv::Vec3d((p.x - prev.principalX) / prev.focalPx,
                                               (p.y - prev.principalY) / prev.focalPx, 1), q});
    }
    if (tracks.size() < 16 || tracks.size() * 4 < points.size()) return {};

    CameraPose pose = prev;
    for (int step = 0; step < 6; ++step) {
        const auto r = rotation(pose);
        // Linearise the four unknowns in pixel-sized steps.
        std::array<CameraPose, 4> trials{pose, pose, pose, pose};
        trials[0].pan += 1 / pose.focalPx;
        trials[1].tilt += 1 / pose.focalPx;
        trials[2].roll += 1.0f / a.cols;
        trials[3].focalPx += 1;
        cv::Matx33d bases[4];
        for (int j = 0; j < 4; ++j) bases[j] = rotation(trials[j]);
        cv::Matx44d normal = cv::Matx44d::zeros();
        cv::Vec4d rhs(0, 0, 0, 0);
        for (const auto& t : tracks) {
            const auto p = project(pose, r, t);
            const auto residual = cv::Point2d(t.observed) - p;
            const double weight = 1.0 / (1 + residual.dot(residual) / (step < 2 ? 100.0 : 1.0));
            cv::Matx<double, 2, 4> jac;
            for (int j = 0; j < 4; ++j) {
                auto d = project(trials[j], bases[j], t) - p;
                jac(0, j) = d.x;
                jac(1, j) = d.y;
            }
            normal += weight * (jac.t() * jac);
            rhs += weight * (jac.t() * cv::Vec2d(residual.x, residual.y));
        }
        cv::Vec4d update;
        if (!cv::solve(normal, rhs, update, cv::DECOMP_CHOLESKY)) return {};
        pose.pan += update[0] / pose.focalPx;
        pose.tilt += update[1] / pose.focalPx;
        pose.roll += update[2] / a.cols;
        pose.focalPx += update[3];
        if (!pose.isFinite() || std::abs(pose.pan - prev.pan) > 0.07 ||
            std::abs(pose.tilt - prev.tilt) > 0.07 || std::abs(pose.roll - prev.roll) > 0.02 ||
            std::abs(pose.focalPx / prev.focalPx - 1) > 0.10) return {};
    }
    std::vector<Point> support;
    const auto r = rotation(pose);
    double error = 0;
    for (const auto& t : tracks) {
        const double d = cv::norm(project(pose, r, t) - cv::Point2d(t.observed));
        if (d <= 1.5) {
            support.push_back(t.observed);
            error += d;
        }
    }
    const auto rect = cv::boundingRect(support);
    if (support.size() < 16 || support.size() * 2 < tracks.size() ||
        rect.width < a.cols * 0.45 || rect.height < a.rows * 0.30) return {};
    out.flowInliers = static_cast<int>(support.size());
    out.flowErrorPx = error / support.size();
    return pose;
}

// A free homography can follow the touchline well while the physical
// camera still misses it. Before fixing the tripod for the shot, fit all
// seven camera parameters jointly to the detected segment samples. Only
// the distance normal to a painted line is observable along that line.
std::optional<CameraPose> alignTripod(const PitchModel& pitch, const LineDetectionResult& lines,
                                      const CameraPose& seed, const CameraBounds& bounds) {
    std::vector<PitchSegment> edges = pitch.segments();
    for (const auto& arc : pitch.arcs()) {
        const int n = std::max(8, int(std::ceil(arc.sweep() * arc.radius / 0.35f)));
        for (int i = 0; i < n; ++i)
            edges.push_back({arc.at(float(i) / n), arc.at(float(i + 1) / n)});
    }
    const std::array<float CameraPose::*, 7> fields{
        &CameraPose::x, &CameraPose::y, &CameraPose::z, &CameraPose::pan,
        &CameraPose::tilt, &CameraPose::roll, &CameraPose::focalPx};
    // Regularise weak directions, especially distance versus zoom.
    const std::array<float, 7> scale{1, 6, 2, .03f, .03f, .01f, seed.focalPx * .14f};
    auto pose = seed;
    for (int pass = 0; pass < 10; ++pass) {
        const auto h = pitchToImage(pose);
        if (!h) return {};
        const auto inv = h->inverse();
        if (!inv) return {};
        std::vector<PitchSegment> projected;
        for (const auto& edge : edges) {
            auto a = h->map(edge.a), b = h->map(edge.b);
            if (a && b && (*b - *a).length() > .01f) projected.push_back({*a, *b});
        }
        std::array<Homography, 7> trials;
        constexpr float delta = 0.001f;
        cv::Matx<double, 7, 7> normal = cv::Matx<double, 7, 7>::eye() * 25;
        cv::Vec<double, 7> rhs;
        for (int j = 0; j < 7; ++j) {
            auto trial = pose;
            trial.*fields[j] += delta * scale[j];
            const auto next = pitchToImage(trial);
            if (!next) return {};
            trials[j] = *next;
            rhs[j] = 25 * (seed.*fields[j] - pose.*fields[j]) / scale[j];
        }
        int matched = 0;
        for (const auto& segment : lines.segments) {
            const int count = std::max(1, int(segment.length() / 8));
            for (int i = 0; i < count; ++i) {
                const Vec2 p = segment.a + (segment.b - segment.a) * ((i + .5f) / count);
                float best = 32 * 32;
                Vec2 nearest, axis;
                for (const auto& line : projected) {
                    const Vec2 u = line.b - line.a;
                    const float t = std::clamp((p - line.a).dot(u) / u.dot(u), 0.f, 1.f);
                    const Vec2 q = line.at(t);
                    const float d = (p - q).dot(p - q);
                    if (d < best) {
                        best = d;
                        nearest = q;
                        axis = Vec2{-u.y, u.x}.normalized();
                    }
                }
                if (best >= 32 * 32) continue;
                const auto world = inv->map(nearest);
                if (!world) continue;
                const double residual = axis.dot(p - nearest);
                const double weight = 1 / (1 + best / (pass < 3 ? 225.0 : 16.0));
                cv::Vec<double, 7> jac;
                for (int j = 0; j < 7; ++j) {
                    const auto q = trials[j].map(*world);
                    if (!q) return {};
                    jac[j] = axis.dot(*q - nearest) / delta;
                }
                normal += weight * (jac * jac.t());
                rhs += weight * residual * jac;
                ++matched;
            }
        }
        cv::Vec<double, 7> update;
        if (matched < 30 || !cv::solve(normal, rhs, update, cv::DECOMP_CHOLESKY)) return {};
        for (int j = 0; j < 7; ++j)
            pose.*fields[j] += static_cast<float>(update[j]) * scale[j];
        if (!bounds.contains(pose, pitch.dimensions().halfWidth())) return {};
        if (cv::norm(update) < .001) break;
    }
    return pose;
}

} // namespace

CameraFrame ShotCamera::update(const cv::Mat& frame) {
    CameraFrame out;
    if (frame.empty()) {
        previousCamera_.reset();
        previousThumbnail_.release();
        gap_ = 0;
        out.fit.failureReason = "empty video frame";
        return out;
    }

    cv::Mat thumbnail;
    cv::resize(frame, thumbnail, {96, 54}, 0, 0, cv::INTER_AREA);
    if (!previousThumbnail_.empty()) {
        // A large change across the whole image is a hard cut. Similar
        // green wide shots can slip through, so also check the fit below.
        const double change = cv::norm(previousThumbnail_, thumbnail, cv::NORM_L1) /
                              (thumbnail.total() * thumbnail.channels());
        out.cut = frame.size() != previousSize_ || change > 22;
    }
    previousThumbnail_ = thumbnail;
    previousSize_ = frame.size();

    const auto lines = detector_.detect(frame);
    std::optional<CameraPose> predicted;
    if (useGrass_ && lines.pitchVisible) {
        cv::Mat grey, hsv, grass;
        cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);
        cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv, cv::Scalar(25, 30, 25), cv::Scalar(95, 255, 255), grass);
        cv::erode(grass, grass, cv::getStructuringElement(cv::MORPH_RECT, {25, 25}));
        if (!out.cut && previousCamera_)
            predicted = advance(*previousCamera_, previousGrey_, grey, previousGrass_, grass, out);
        previousGrey_ = grey;
        previousGrass_ = grass;
    }
    if (predicted) {
        const auto fit = calibrator_.trackTripod(lines, frame.size(), *predicted);
        if (fit.ok && !fit.hitBounds) {
            out.fit = fit;
            out.continued = gap_ == 0;
            out.flowAge = gap_;
            previousCamera_ = fit.pose;
            gap_ = 0;
            return out;
        }
        // Keep a short private search prior only. Never expose a pose,
        // carry a player ID or compute speed until markings agree again.
        if (!fit.ok && !fit.hitBounds && gap_ < 8) {
            out.fit = fit;
            previousCamera_ = predicted;
            out.flowAge = ++gap_;
            return out;
        }
    }
    out.flowInliers = 0;
    out.flowErrorPx = 0;
    if (!out.cut && previousCamera_ && !gap_ && lines.pitchVisible) {
        out.fit = calibrator_.track(lines, frame.size(), *previousCamera_);
        const auto& p = out.fit.pose;
        const auto& last = *previousCamera_;
        out.continued = out.fit.ok && !out.fit.hitBounds && std::abs(p.pan - last.pan) < 0.07 &&
                        std::abs(p.tilt - last.tilt) < 0.07 &&
                        std::abs(p.focalPx / last.focalPx - 1) < 0.10 &&
                        std::hypot(p.x - last.x, p.y - last.y) < 2.0;
    }
    gap_ = 0;
    if (!out.continued) out.fit = calibrator_.calibrate(lines, frame.size());
    if (useGrass_ && !out.continued && out.fit.ok) {
        const auto pose = alignTripod(pitch(), lines, out.fit.pose, calibrator_.config().bounds);
        if (pose) {
            const auto refined = calibrator_.evaluate(lines, frame.size(), *pose);
            if (refined && refined->ok && !refined->hitBounds &&
                refined->cameraCost < out.fit.cameraCost)
                out.fit = *refined;
        }
    }
    previousCamera_.reset();
    if (out.fit.ok && lines.pitchVisible) previousCamera_ = out.fit.pose;
    return out;
}

} // namespace hm::pitch
