#pragma once

#include "Kinetica/pitch/PitchCalibrator.h"

namespace hm::pitch::detail {

// Physical hypotheses only. The caller scores them against ALL markings.
std::vector<CameraPose> correspondenceCameras(const LineDetectionResult& lines, cv::Size frame,
                                               const CalibratorConfig& config);

} // namespace hm::pitch::detail
