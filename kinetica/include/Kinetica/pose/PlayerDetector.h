#pragma once

#include "Kinetica/core/Types.h"
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>

namespace hm::pose {

/// Output tensor layout of the detection model.
/// Different detector families encode their predictions differently, so the
/// decoder has to be told (or infer) which one it is looking at.
enum class DetectorFormat {
    Auto,        ///< Infer from the output tensor shape at first inference.
    YOLOv8,      ///< [1, 4+nc, ndet] or [1, ndet, 4+nc]; no objectness score.
    YOLOX,       ///< [1, ndet, 5+nc]; grid/stride encoded, has objectness.
    MMDeployDets ///< Two outputs: dets [1,N,5] + labels [1,N]; NMS pre-applied.
};

struct PlayerDetectorConfig {
    std::string modelPath;
    float confidenceThreshold = 0.5f;
    float nmsIouThreshold = 0.45f;
    int inputWidth = 640;
    int inputHeight = 640;
    int maxDetections = 30;
    bool useTensorRT = false;
    std::string tensorrtCachePath;

    /// Output layout of the model. Auto-detected when left as Auto.
    DetectorFormat format = DetectorFormat::Auto;

    // --- Preprocessing -----------------------------------------------------
    // These must match how the model was trained. YOLOv8 wants RGB scaled to
    // [0,1]; YOLOX wants raw BGR in [0,255]. Getting this wrong produces
    // plausible-looking but badly wrong boxes, so the defaults are explicit.

    /// Multiplier applied to pixel values. 1/255 for YOLOv8, 1.0 for YOLOX.
    float inputScale = 1.0f / 255.0f;

    /// Swap blue and red channels. true for YOLOv8 (RGB), false for YOLOX (BGR).
    bool swapRB = true;

    /// Preserve aspect ratio and pad, rather than stretching to the input size.
    /// YOLOX requires this; stretching shifts every box.
    bool letterbox = false;

    /// Fill value used for letterbox padding (114 is the YOLOX convention).
    float padValue = 114.0f;

    /// Strides of the YOLOX detection heads, used to rebuild the anchor grid.
    std::vector<int> yoloxStrides = {8, 16, 32};

    /// ONNX Runtime intra-op threads. 0 lets ORT decide, -1 uses half the
    /// hardware concurrency, a positive value pins it exactly.
    int intraOpThreads = -1;

    /// Class index mapping from the model's output classes to our internal
    /// 3-class system (player=0, referee=1, goalkeeper=2).
    /// If empty, the detector auto-detects: for 80-class COCO models it maps
    /// class 0 ("person") → player; for 3-class models it uses identity mapping.
    /// Format: cocoClassID → internalClassID (-1 = ignore that class).
    std::unordered_map<int, int> classMapping;
};

class PlayerDetector {
public:
    explicit PlayerDetector(const PlayerDetectorConfig& config);
    ~PlayerDetector();

    PlayerDetector(const PlayerDetector&) = delete;
    PlayerDetector& operator=(const PlayerDetector&) = delete;
    PlayerDetector(PlayerDetector&&) noexcept;
    PlayerDetector& operator=(PlayerDetector&&) noexcept;

    bool initialize();
    bool isInitialized() const;
    bool usingCuda() const;

    std::vector<Detection> detect(const cv::Mat& frame);
    std::vector<std::vector<Detection>> detectBatch(const std::vector<cv::Mat>& frames);

    void setConfidenceThreshold(float threshold);
    void setNmsIouThreshold(float threshold);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::pose
