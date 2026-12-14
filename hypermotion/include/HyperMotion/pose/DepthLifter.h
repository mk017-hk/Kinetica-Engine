#pragma once

#include "HyperMotion/core/Types.h"
#include <memory>
#include <string>
#include <vector>
#include <array>

namespace hm::pose {

struct DepthLifterConfig {
    std::string modelPath;

    /// Kept so older config files still load, but it no longer does anything.
    ///
    /// It used to switch on a "geometric fallback" that ran when no model was
    /// present. That fallback did not lift anything: it returned a flat copy
    /// of the 2D pose, scaled by the torso length, with a depth that was a
    /// constant plus a straight multiple of the joint's height in the image.
    /// It could not have recovered depth, because nothing in it looked at
    /// anything that carries depth. Downstream there was no way to tell its
    /// output from a measurement, which is the one property fabricated data
    /// must never have, so it is gone. Without a model this class now refuses.
    ///
    /// For single-camera football, hm::pitch::GroundLifter is the real answer:
    /// it lifts against the calibrated ground plane, which is a measurement.
    bool useGeometricFallback = false;

    float defaultSubjectHeight = 175.0f; // cm
};

class DepthLifter {
public:
    explicit DepthLifter(const DepthLifterConfig& config = {});
    ~DepthLifter();

    DepthLifter(const DepthLifter&) = delete;
    DepthLifter& operator=(const DepthLifter&) = delete;
    DepthLifter(DepthLifter&&) noexcept;
    DepthLifter& operator=(DepthLifter&&) noexcept;

    bool initialize();
    bool isInitialized() const;
    bool hasModel() const;

    std::array<Keypoint3D, COCO_KEYPOINTS> lift(
        const std::array<Keypoint2D, COCO_KEYPOINTS>& keypoints2D,
        const BBox& bbox);

    std::vector<std::array<Keypoint3D, COCO_KEYPOINTS>> liftBatch(
        const std::vector<std::array<Keypoint2D, COCO_KEYPOINTS>>& keypoints2DList,
        const std::vector<BBox>& bboxes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::pose
