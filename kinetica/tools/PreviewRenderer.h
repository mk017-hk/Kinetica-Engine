#pragma once

#include "Kinetica/pitch/GroundLifter.h"
#include "Kinetica/pitch/ShotCamera.h"

namespace preview {

struct Player {
    int id;
    hm::pitch::GroundedPose body;
    std::array<hm::Keypoint2D, hm::COCO_KEYPOINTS> pixels;
    std::optional<float> speed;
    float errorPx;
};

constexpr int width = 1920, height = 1080;

cv::Mat render(const cv::Mat& video, int frame, double fps, const hm::pitch::CameraFrame& camera,
               const hm::pitch::PitchModel& pitch, const std::vector<Player>& players, int focus);

} // namespace preview
