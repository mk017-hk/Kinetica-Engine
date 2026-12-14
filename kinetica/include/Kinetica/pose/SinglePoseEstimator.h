#pragma once

#include "Kinetica/core/Types.h"
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>
#include <memory>
#include <array>

namespace hm::pose {

/// How the pose model encodes its predictions.
enum class PoseOutputFormat {
    Auto,     ///< Infer from the number/shape of output tensors.
    Heatmap,  ///< One tensor [1, K, H, W]; argmax + sub-pixel refinement (HRNet).
    SimCC     ///< Two tensors simcc_x [1,K,W*r] and simcc_y [1,K,H*r] (RTMPose).
};

struct SinglePoseEstimatorConfig {
    std::string modelPath;
    int inputWidth = 192;
    int inputHeight = 256;
    float confidenceThreshold = 0.3f;
    float bboxPadding = 0.2f;
    bool useFlipTest = true;
    bool useTensorRT = false;
    std::string tensorrtCachePath;

    /// Output encoding. Auto-detected when left as Auto.
    PoseOutputFormat outputFormat = PoseOutputFormat::Auto;

    /// SimCC coordinate upsampling factor. RTMPose uses 2.0, giving
    /// simcc_x width = inputWidth * 2 and simcc_y width = inputHeight * 2.
    /// Verified against the tensor shape at load time.
    float simccSplitRatio = 2.0f;

    /// ONNX Runtime intra-op threads. 0 lets ORT decide, -1 uses half the
    /// hardware concurrency, a positive value pins it exactly.
    int intraOpThreads = -1;
    /// Concurrent CPU session calls, one per player, with ordered outputs.
    bool parallelMoveNet = false;
};

class SinglePoseEstimator {
public:
    explicit SinglePoseEstimator(const SinglePoseEstimatorConfig& config);
    ~SinglePoseEstimator();

    SinglePoseEstimator(const SinglePoseEstimator&) = delete;
    SinglePoseEstimator& operator=(const SinglePoseEstimator&) = delete;
    SinglePoseEstimator(SinglePoseEstimator&&) noexcept;
    SinglePoseEstimator& operator=(SinglePoseEstimator&&) noexcept;

    bool initialize();
    bool isInitialized() const;
    bool usingCuda() const;

    std::array<Keypoint2D, COCO_KEYPOINTS> estimate(const cv::Mat& frame, const BBox& bbox);

    std::vector<std::array<Keypoint2D, COCO_KEYPOINTS>> estimateBatch(
        const cv::Mat& frame, const std::vector<BBox>& bboxes);

    // COCO keypoint flip pairs for flip-test augmentation
    static constexpr std::array<std::pair<int,int>, 8> kFlipPairs = {{
        {1, 2}, {3, 4}, {5, 6}, {7, 8},
        {9, 10}, {11, 12}, {13, 14}, {15, 16}
    }};

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::pose
