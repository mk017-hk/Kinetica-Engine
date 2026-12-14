#pragma once

#include "Kinetica/pitch/PitchCalibrator.h"

namespace hm::pitch {

struct CameraFrame {
    CalibrationResult fit;
    bool cut = false;
    // Only a successful continuation may inherit identities or velocities.
    bool continued = false;
};

/// One instance per clip. Every frame must pass the full marking checks.
class ShotCamera {
public:
    explicit ShotCamera(const CalibratorConfig& config = {}) : calibrator_(config) {}
    CameraFrame update(const cv::Mat& frame);
    const PitchModel& pitch() const { return calibrator_.pitch(); }

private:
    PitchLineDetector detector_;
    PitchCalibrator calibrator_;
    cv::Mat previousThumbnail_;
    cv::Size previousSize_;
    std::optional<CameraPose> previousCamera_;
};

} // namespace hm::pitch
