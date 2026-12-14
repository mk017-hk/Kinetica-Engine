#include "Kinetica/pitch/ShotCamera.h"
#include <opencv2/imgproc.hpp>

namespace hm::pitch {

CameraFrame ShotCamera::update(const cv::Mat& frame) {
    CameraFrame out;
    if (frame.empty()) {
        previousCamera_.reset();
        previousThumbnail_.release();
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
    if (!out.cut && previousCamera_ && lines.pitchVisible) {
        out.fit = calibrator_.track(lines, frame.size(), *previousCamera_);
        const auto& p = out.fit.pose;
        const auto& last = *previousCamera_;
        out.continued = out.fit.ok && !out.fit.hitBounds && std::abs(p.pan - last.pan) < 0.07 &&
                        std::abs(p.tilt - last.tilt) < 0.07 &&
                        std::abs(p.focalPx / last.focalPx - 1) < 0.10 &&
                        std::hypot(p.x - last.x, p.y - last.y) < 2.0;
    }
    if (!out.continued) out.fit = calibrator_.calibrate(lines, frame.size());
    previousCamera_.reset();
    if (out.fit.ok) previousCamera_ = out.fit.pose;
    return out;
}

} // namespace hm::pitch
