#pragma once

#include "Kinetica/pitch/PitchCalibrator.h"

namespace hm::pitch {

struct CameraFrame {
    CalibrationResult fit;
    bool cut = false;
    // Only a successful continuation may inherit identities or velocities.
    bool continued = false;
    // Forward-backward grass matches that agree with the tripod model.
    // Error is mean inlier residual in source pixels, not absolute accuracy.
    int flowInliers = 0;
    double flowErrorPx = 0;
    // Consecutive rejected frames since the last verified fit. On
    // reacquisition this counts the gap just crossed. No IDs cross it.
    int flowAge = 0;
};

/// One instance per clip. Every frame must pass the full marking checks.
class ShotCamera {
public:
    explicit ShotCamera(const CalibratorConfig& config = {}, bool useGrass = true)
        : calibrator_(config), useGrass_(useGrass) {}
    CameraFrame update(const cv::Mat& frame);
    const PitchModel& pitch() const { return calibrator_.pitch(); }

private:
    PitchLineDetector detector_;
    PitchCalibrator calibrator_;
    cv::Mat previousThumbnail_, previousGrey_, previousGrass_;
    bool useGrass_;
    int gap_ = 0;
    cv::Size previousSize_;
    std::optional<CameraPose> previousCamera_;
};

} // namespace hm::pitch
