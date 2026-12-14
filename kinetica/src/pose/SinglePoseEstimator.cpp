#include "Kinetica/pose/SinglePoseEstimator.h"
#include "Kinetica/core/Logger.h"

#ifdef HM_HAS_ONNXRUNTIME
#include "Kinetica/ml/OnnxInference.h"
#endif

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hm::pose {

static constexpr const char* TAG = "SinglePoseEstimator";

// ImageNet normalization constants
static constexpr float IMAGENET_MEAN[] = {0.485f, 0.456f, 0.406f};
static constexpr float IMAGENET_STD[] = {0.229f, 0.224f, 0.225f};

struct SinglePoseEstimator::Impl {
    SinglePoseEstimatorConfig config;
    cv::dnn::Net net;
    bool initialized = false;

    /// Output encoding, resolved on the first inference and then cached.
    PoseOutputFormat resolvedFormat = PoseOutputFormat::Auto;

    /// Cached so the names are not looked up on every single crop.
    std::vector<std::string> outputNames;

#ifdef HM_HAS_ONNXRUNTIME
    /// ONNX Runtime is preferred over OpenCV's DNN importer: it supports the
    /// full ONNX operator set (OpenCV 4.6 cannot parse RTMPose's 3-input Clip)
    /// and offers CoreML/CUDA execution providers.
    ml::OnnxInference onnx;
    bool useOrt = false;
    bool moveNet = false;

    // MoveNet SinglePose consumes integer RGB pixels, channels last. Its
    // coordinates are relative to the crop in (row, column) order.
    std::array<Keypoint2D, COCO_KEYPOINTS> runMoveNet(
        const cv::Mat& crop, float sx, float sy, float ox, float oy, cv::Size frame) {
        cv::Mat rgb, pixels;
        cv::cvtColor(crop, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(pixels, CV_32S);
        const std::array<int64_t, 4> shape{1, crop.rows, crop.cols, 3};
        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(
            onnx.memoryInfo(), pixels.ptr<int32_t>(), pixels.total() * 3,
            shape.data(), shape.size()));
        auto outputs = onnx.run(inputs);
        if (outputs.size() != 1 ||
            outputs[0].GetTensorTypeAndShapeInfo().GetShape() !=
                std::vector<int64_t>{1, 1, COCO_KEYPOINTS, 3} ||
            outputs[0].GetTensorTypeAndShapeInfo().GetElementType() !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("Expected MoveNet SinglePose output [1,1,17,3]");

        std::array<Keypoint2D, COCO_KEYPOINTS> joints{};
        const float* data = outputs[0].GetTensorData<float>();
        for (auto& joint : joints) {
            joint.position = {(ox + data[1] * crop.cols * sx) / frame.width,
                              (oy + data[0] * crop.rows * sy) / frame.height};
            joint.confidence = data[2];
            data += 3;
        }
        return joints;
    }
#endif

    cv::Mat cropAndResize(const cv::Mat& frame, const BBox& bbox,
                          float& scaleX, float& scaleY,
                          float& offsetX, float& offsetY) {
        // Apply padding
        float pad = config.bboxPadding;
        float bx = bbox.x - bbox.width * pad;
        float by = bbox.y - bbox.height * pad;
        float bw = bbox.width * (1.0f + 2.0f * pad);
        float bh = bbox.height * (1.0f + 2.0f * pad);

        // Adjust aspect ratio to match input (width:height = 192:256 = 3:4)
        float targetAspect = static_cast<float>(config.inputWidth) / config.inputHeight;
        float currentAspect = bw / std::max(bh, 1.0f);

        if (currentAspect > targetAspect) {
            // Too wide, increase height
            float newH = bw / targetAspect;
            by -= (newH - bh) * 0.5f;
            bh = newH;
        } else {
            // Too tall, increase width
            float newW = bh * targetAspect;
            bx -= (newW - bw) * 0.5f;
            bw = newW;
        }

        // Clamp to frame bounds
        int x1 = std::max(0, static_cast<int>(bx));
        int y1 = std::max(0, static_cast<int>(by));
        int x2 = std::min(frame.cols, static_cast<int>(bx + bw));
        int y2 = std::min(frame.rows, static_cast<int>(by + bh));

        if (x2 <= x1 || y2 <= y1) {
            return cv::Mat();
        }

        cv::Mat crop = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));

        scaleX = static_cast<float>(x2 - x1) / config.inputWidth;
        scaleY = static_cast<float>(y2 - y1) / config.inputHeight;
        offsetX = static_cast<float>(x1);
        offsetY = static_cast<float>(y1);

        cv::Mat resized;
        cv::resize(crop, resized, cv::Size(config.inputWidth, config.inputHeight));
        return resized;
    }

    cv::Mat normalizeImage(const cv::Mat& img) {
        cv::Mat floatImg;
        img.convertTo(floatImg, CV_32F, 1.0 / 255.0);

        std::vector<cv::Mat> channels;
        cv::split(floatImg, channels);

        // BGR to RGB order for ImageNet normalization
        // OpenCV loads as BGR, so channels[0]=B, [1]=G, [2]=R
        channels[0] = (channels[0] - IMAGENET_MEAN[2]) / IMAGENET_STD[2]; // B channel
        channels[1] = (channels[1] - IMAGENET_MEAN[1]) / IMAGENET_STD[1]; // G channel
        channels[2] = (channels[2] - IMAGENET_MEAN[0]) / IMAGENET_STD[0]; // R channel

        cv::Mat normalized;
        cv::merge(channels, normalized);
        return normalized;
    }

    // Sub-pixel refinement via quadratic peak fitting on heatmap
    Vec2 refinePeak(const cv::Mat& heatmap, int px, int py) {
        float dx = 0.0f, dy = 0.0f;

        if (px > 0 && px < heatmap.cols - 1) {
            float left = heatmap.at<float>(py, px - 1);
            float right = heatmap.at<float>(py, px + 1);
            float center = heatmap.at<float>(py, px);
            float denom = 2.0f * center - left - right;
            if (std::abs(denom) > 1e-6f) {
                dx = (left - right) / (2.0f * denom);
                dx = std::clamp(dx, -0.5f, 0.5f);
            }
        }

        if (py > 0 && py < heatmap.rows - 1) {
            float top = heatmap.at<float>(py - 1, px);
            float bottom = heatmap.at<float>(py + 1, px);
            float center = heatmap.at<float>(py, px);
            float denom = 2.0f * center - top - bottom;
            if (std::abs(denom) > 1e-6f) {
                dy = (top - bottom) / (2.0f * denom);
                dy = std::clamp(dy, -0.5f, 0.5f);
            }
        }

        return {static_cast<float>(px) + dx, static_cast<float>(py) + dy};
    }

    std::array<Keypoint2D, COCO_KEYPOINTS> extractKeypoints(
        const cv::Mat& heatmaps, float scaleX, float scaleY,
        float offsetX, float offsetY, int frameWidth, int frameHeight) {

        std::array<Keypoint2D, COCO_KEYPOINTS> keypoints{};
        int hmWidth = heatmaps.size[3];
        int hmHeight = heatmaps.size[2];

        float hmScaleX = static_cast<float>(config.inputWidth) / hmWidth;
        float hmScaleY = static_cast<float>(config.inputHeight) / hmHeight;

        for (int k = 0; k < COCO_KEYPOINTS; ++k) {
            // Extract single heatmap for keypoint k
            cv::Mat hm(hmHeight, hmWidth, CV_32F);
            for (int y = 0; y < hmHeight; ++y) {
                for (int x = 0; x < hmWidth; ++x) {
                    hm.at<float>(y, x) = heatmaps.ptr<float>(0, k, y)[x];
                }
            }

            // Find peak
            double minVal, maxVal;
            cv::Point minLoc, maxLoc;
            cv::minMaxLoc(hm, &minVal, &maxVal, &minLoc, &maxLoc);

            // Sub-pixel refinement
            Vec2 refined = refinePeak(hm, maxLoc.x, maxLoc.y);

            // Map back to original frame coordinates
            float px = (refined.x * hmScaleX) * scaleX + offsetX;
            float py = (refined.y * hmScaleY) * scaleY + offsetY;

            keypoints[k].position.x = px / frameWidth;
            keypoints[k].position.y = py / frameHeight;
            keypoints[k].confidence = static_cast<float>(maxVal);
        }

        return keypoints;
    }

    /// Decode RTMPose's SimCC output. Instead of a 2D heatmap per joint, SimCC
    /// predicts two independent 1D distributions — one along x, one along y —
    /// each sampled at `splitRatio` times the input resolution. The joint
    /// position is the argmax of each, divided by that ratio to get back to
    /// input-image pixels.
    std::array<Keypoint2D, COCO_KEYPOINTS> extractKeypointsSimCC(
        const float* px_, int numJointsIn, int binsX,
        const float* py_, int binsY,
        float scaleX, float scaleY, float offsetX, float offsetY,
        int frameWidth, int frameHeight) {

        std::array<Keypoint2D, COCO_KEYPOINTS> keypoints{};

        const int numJoints = std::min(numJointsIn, static_cast<int>(COCO_KEYPOINTS));

        // Derive the ratio from the tensors themselves so a mismatched config
        // value cannot silently scale every joint.
        const float ratioX = static_cast<float>(binsX) / config.inputWidth;
        const float ratioY = static_cast<float>(binsY) / config.inputHeight;

        for (int k = 0; k < numJoints; ++k) {
            const float* rowX = px_ + static_cast<size_t>(k) * binsX;
            const float* rowY = py_ + static_cast<size_t>(k) * binsY;

            int   bestX = 0;   float maxX = rowX[0];
            for (int i = 1; i < binsX; ++i) if (rowX[i] > maxX) { maxX = rowX[i]; bestX = i; }

            int   bestY = 0;   float maxY = rowY[0];
            for (int i = 1; i < binsY; ++i) if (rowY[i] > maxY) { maxY = rowY[i]; bestY = i; }

            // Input-space pixel coordinates.
            const float xInput = static_cast<float>(bestX) / ratioX;
            const float yInput = static_cast<float>(bestY) / ratioY;

            // Back to the original frame via the crop transform.
            const float fx = xInput * scaleX + offsetX;
            const float fy = yInput * scaleY + offsetY;

            keypoints[k].position.x = fx / frameWidth;
            keypoints[k].position.y = fy / frameHeight;
            // MMPose takes the weaker of the two axis responses as the score.
            keypoints[k].confidence = std::min(maxX, maxY);
        }

        return keypoints;
    }

#ifdef HM_HAS_ONNXRUNTIME
    /// Run the model through ONNX Runtime and decode whichever output
    /// encoding it uses.
    std::array<Keypoint2D, COCO_KEYPOINTS> runOrt(
        const cv::Mat& blob, float scaleX, float scaleY,
        float offsetX, float offsetY, int frameWidth, int frameHeight) {

        std::array<int64_t, 4> shape = {1, 3, config.inputHeight, config.inputWidth};

        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(
            onnx.memoryInfo(),
            const_cast<float*>(blob.ptr<float>()),
            static_cast<size_t>(blob.total()),
            shape.data(), shape.size()));

        std::vector<Ort::Value> outputs;
        try {
            outputs = onnx.run(inputs);
        } catch (const Ort::Exception& e) {
            HM_LOG_ERROR(TAG, std::string("ONNX Runtime inference failed: ") + e.what());
            return {};
        }
        if (outputs.empty()) return {};

        // Resolve the output encoding once.
        if (resolvedFormat == PoseOutputFormat::Auto) {
            resolvedFormat = (config.outputFormat == PoseOutputFormat::Auto)
                ? (outputs.size() >= 2 ? PoseOutputFormat::SimCC : PoseOutputFormat::Heatmap)
                : config.outputFormat;
            HM_LOG_INFO(TAG, std::string("Output format: ") +
                        (resolvedFormat == PoseOutputFormat::SimCC ? "SimCC (RTMPose-style)"
                                                                   : "heatmap (HRNet-style)"));
        }

        if (resolvedFormat == PoseOutputFormat::SimCC) {
            if (outputs.size() < 2) {
                HM_LOG_ERROR(TAG, "SimCC selected but model produced one output");
                return {};
            }
            auto d0 = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
            auto d1 = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
            if (d0.size() < 3 || d1.size() < 3) return {};

            const float* p0 = outputs[0].GetTensorData<float>();
            const float* p1 = outputs[1].GetTensorData<float>();

            // Identify which tensor is x and which is y by bin count:
            // x has inputWidth*ratio bins, y has inputHeight*ratio.
            // inputHeight > inputWidth for a 256x192 crop, so y has more bins.
            const bool firstIsX = d0[2] <= d1[2];
            const float* sx = firstIsX ? p0 : p1;
            const float* sy = firstIsX ? p1 : p0;
            const int binsX  = static_cast<int>(firstIsX ? d0[2] : d1[2]);
            const int binsY  = static_cast<int>(firstIsX ? d1[2] : d0[2]);
            const int joints = static_cast<int>(firstIsX ? d0[1] : d1[1]);

            return extractKeypointsSimCC(sx, joints, binsX, sy, binsY,
                                         scaleX, scaleY, offsetX, offsetY,
                                         frameWidth, frameHeight);
        }

        // Heatmap: [1, K, H, W]. Wrap the contiguous output in a cv::Mat
        // header so the existing sub-pixel decoder can be reused unchanged.
        auto hs = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (hs.size() != 4 || hs[1] < COCO_KEYPOINTS) {
            HM_LOG_ERROR(TAG, "Unexpected heatmap rank from ONNX Runtime");
            return {};
        }
        int dims[4] = {static_cast<int>(hs[0]), static_cast<int>(hs[1]),
                       static_cast<int>(hs[2]), static_cast<int>(hs[3])};
        cv::Mat heatmaps(4, dims, CV_32F,
                         const_cast<float*>(outputs[0].GetTensorData<float>()));

        return extractKeypoints(heatmaps, scaleX, scaleY, offsetX, offsetY,
                                frameWidth, frameHeight);
    }
#endif

    std::array<Keypoint2D, COCO_KEYPOINTS> flipKeypoints(
        const std::array<Keypoint2D, COCO_KEYPOINTS>& kps) {
        auto flipped = kps;
        for (auto& kp : flipped) {
            kp.position.x = 1.0f - kp.position.x;
        }
        // Swap left-right pairs
        for (const auto& [l, r] : SinglePoseEstimator::kFlipPairs) {
            std::swap(flipped[l], flipped[r]);
        }
        return flipped;
    }

    std::array<Keypoint2D, COCO_KEYPOINTS> averageKeypoints(
        const std::array<Keypoint2D, COCO_KEYPOINTS>& a,
        const std::array<Keypoint2D, COCO_KEYPOINTS>& b) {
        std::array<Keypoint2D, COCO_KEYPOINTS> result;
        for (int k = 0; k < COCO_KEYPOINTS; ++k) {
            result[k].position.x = (a[k].position.x + b[k].position.x) * 0.5f;
            result[k].position.y = (a[k].position.y + b[k].position.y) * 0.5f;
            result[k].confidence = (a[k].confidence + b[k].confidence) * 0.5f;
        }
        return result;
    }
};

SinglePoseEstimator::SinglePoseEstimator(const SinglePoseEstimatorConfig& config)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = config;
}

SinglePoseEstimator::~SinglePoseEstimator() = default;
SinglePoseEstimator::SinglePoseEstimator(SinglePoseEstimator&&) noexcept = default;
SinglePoseEstimator& SinglePoseEstimator::operator=(SinglePoseEstimator&&) noexcept = default;

bool SinglePoseEstimator::initialize() {
    try {
        if (impl_->config.modelPath.empty()) {
            HM_LOG_ERROR(TAG, "Model path is empty");
            return false;
        }

#ifdef HM_HAS_ONNXRUNTIME
        // Try ONNX Runtime first. It handles operators OpenCV's importer
        // rejects, so a model that fails here may still load there.
        impl_->onnx.setIntraOpThreads(impl_->config.intraOpThreads);
        if (impl_->onnx.load(impl_->config.modelPath, /*useGPU=*/true)) {
            const auto shape = impl_->onnx.inputShape();
            impl_->moveNet = shape == std::vector<int64_t>{1, 256, 256, 3};
            if (impl_->moveNet) {
                impl_->config.inputHeight = impl_->config.inputWidth = 256;
                HM_LOG_INFO(TAG, "Using MoveNet SinglePose (RGB, int32)");
            } else if (shape.size() != 4 || shape[1] != 3) {
                HM_LOG_ERROR(TAG, "Unrecognised pose model input dimensions");
                return false;
            }
            impl_->useOrt = true;
            impl_->initialized = true;
            HM_LOG_INFO(TAG, "Initialized pose estimator via ONNX Runtime (" +
                             impl_->onnx.activeProvider() + "): " +
                             impl_->config.modelPath);
            return true;
        }
        HM_LOG_WARN(TAG, "ONNX Runtime could not load the pose model; "
                         "falling back to OpenCV DNN");
#endif

        impl_->net = cv::dnn::readNetFromONNX(impl_->config.modelPath);
        if (impl_->net.empty()) {
            HM_LOG_ERROR(TAG, "Failed to load model: " + impl_->config.modelPath);
            return false;
        }

        impl_->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        impl_->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

#ifdef HM_USE_CUDA
        try {
            impl_->net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
            impl_->net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
            HM_LOG_INFO(TAG, "Using CUDA backend for pose estimation");
        } catch (...) {
            impl_->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            impl_->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            HM_LOG_WARN(TAG, "CUDA not available, falling back to CPU");
        }
#endif

        impl_->outputNames = impl_->net.getUnconnectedOutLayersNames();
        impl_->initialized = true;
        HM_LOG_INFO(TAG, "Initialized pose estimator (" +
                         std::to_string(impl_->outputNames.size()) +
                         " output tensor(s)): " + impl_->config.modelPath);
        return true;

    } catch (const cv::Exception& e) {
        HM_LOG_ERROR(TAG, std::string("OpenCV error: ") + e.what());
        return false;
    }
}

bool SinglePoseEstimator::usingCuda() const {
#ifdef HM_HAS_ONNXRUNTIME
    return impl_->useOrt && impl_->onnx.activeProvider() == "CUDA";
#else
    return false;
#endif
}

bool SinglePoseEstimator::isInitialized() const {
    return impl_->initialized;
}

std::array<Keypoint2D, COCO_KEYPOINTS> SinglePoseEstimator::estimate(
    const cv::Mat& frame, const BBox& bbox) {

    if (!impl_->initialized || frame.empty()) {
        return {};
    }

    float scaleX, scaleY, offsetX, offsetY;
    cv::Mat cropped = impl_->cropAndResize(frame, bbox, scaleX, scaleY, offsetX, offsetY);

    if (cropped.empty()) return {};

#ifdef HM_HAS_ONNXRUNTIME
    if (impl_->moveNet)
        return impl_->runMoveNet(cropped, scaleX, scaleY, offsetX, offsetY, frame.size());
#endif

    cv::Mat normalized = impl_->normalizeImage(cropped);
    cv::Mat blob = cv::dnn::blobFromImage(normalized, 1.0, cv::Size(), cv::Scalar(), false, false);

#ifdef HM_HAS_ONNXRUNTIME
    if (impl_->useOrt) {
        return impl_->runOrt(blob, scaleX, scaleY, offsetX, offsetY,
                             frame.cols, frame.rows);
    }
#endif

    impl_->net.setInput(blob);

    std::vector<cv::Mat> outputs;
    impl_->net.forward(outputs, impl_->outputNames);
    if (outputs.empty()) return {};

    // Resolve the output encoding once, and say which one was chosen.
    if (impl_->resolvedFormat == PoseOutputFormat::Auto) {
        impl_->resolvedFormat =
            (impl_->config.outputFormat == PoseOutputFormat::Auto)
                ? (outputs.size() >= 2 ? PoseOutputFormat::SimCC : PoseOutputFormat::Heatmap)
                : impl_->config.outputFormat;
        HM_LOG_INFO(TAG, std::string("Output format: ") +
                    (impl_->resolvedFormat == PoseOutputFormat::SimCC ? "SimCC (RTMPose-style)"
                                                                      : "heatmap (HRNet-style)"));
    }

    if (impl_->resolvedFormat == PoseOutputFormat::SimCC) {
        if (outputs.size() < 2) {
            HM_LOG_ERROR(TAG, "SimCC selected but model produced one output");
            return {};
        }
        // Order the two tensors by bin count rather than trusting the
        // exporter's output order: x has inputWidth*ratio bins, y has
        // inputHeight*ratio, and inputHeight > inputWidth for a 256x192 crop.
        const bool firstIsX = outputs[0].size[2] <= outputs[1].size[2];
        const cv::Mat& sx = firstIsX ? outputs[0] : outputs[1];
        const cv::Mat& sy = firstIsX ? outputs[1] : outputs[0];

        return impl_->extractKeypointsSimCC(
            sx.ptr<float>(0), sx.size[1], sx.size[2],
            sy.ptr<float>(0), sy.size[2],
            scaleX, scaleY, offsetX, offsetY,
            frame.cols, frame.rows);
    }

    cv::Mat heatmaps = outputs[0];
    if (heatmaps.dims != 4 || heatmaps.size[1] < COCO_KEYPOINTS)
        throw std::runtime_error("Invalid pose heatmap. MoveNet requires ONNX Runtime.");

    auto keypoints = impl_->extractKeypoints(heatmaps, scaleX, scaleY,
                                              offsetX, offsetY,
                                              frame.cols, frame.rows);

    // Flip test augmentation (heatmap models only — SimCC needs a different
    // flip correction, so it is skipped rather than applied incorrectly).
    if (impl_->config.useFlipTest) {
        cv::Mat flippedCrop;
        cv::flip(cropped, flippedCrop, 1); // horizontal flip

        cv::Mat flippedNorm = impl_->normalizeImage(flippedCrop);
        cv::Mat flippedBlob = cv::dnn::blobFromImage(flippedNorm, 1.0, cv::Size(), cv::Scalar(), false, false);

        impl_->net.setInput(flippedBlob);
        cv::Mat flippedHeatmaps = impl_->net.forward();

        auto flippedKps = impl_->extractKeypoints(flippedHeatmaps, scaleX, scaleY,
                                                    offsetX, offsetY,
                                                    frame.cols, frame.rows);
        flippedKps = impl_->flipKeypoints(flippedKps);
        keypoints = impl_->averageKeypoints(keypoints, flippedKps);
    }

    return keypoints;
}

std::vector<std::array<Keypoint2D, COCO_KEYPOINTS>> SinglePoseEstimator::estimateBatch(
    const cv::Mat& frame, const std::vector<BBox>& bboxes) {

    std::vector<std::array<Keypoint2D, COCO_KEYPOINTS>> results;
#ifdef HM_HAS_ONNXRUNTIME
    // MoveNet has no shared input/output buffers. Only the CPU ORT session
    // supports this path. Keep mutable DNN and device backends serial.
    if (impl_->config.parallelMoveNet && impl_->moveNet && impl_->onnx.activeProvider() == "CPU" &&
        bboxes.size() > 1) {
        results.resize(bboxes.size());
        cv::parallel_for_(cv::Range(0, static_cast<int>(bboxes.size())), [&](const cv::Range& range) {
            for (int i = range.start; i < range.end; ++i)
                results[i] = estimate(frame, bboxes[i]);
        });
        return results;
    }
#endif
    results.reserve(bboxes.size());
    for (const auto& bbox : bboxes) {
        results.push_back(estimate(frame, bbox));
    }
    return results;
}

} // namespace hm::pose
