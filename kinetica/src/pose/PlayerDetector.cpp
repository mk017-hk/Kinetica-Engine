#include "Kinetica/pose/PlayerDetector.h"
#include "Kinetica/core/Logger.h"

#ifdef HM_HAS_ONNXRUNTIME
#include "Kinetica/ml/OnnxInference.h"
#endif

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace hm::pose {

static constexpr const char* TAG = "PlayerDetector";

// Internal class labels
static constexpr int INTERNAL_NUM_CLASSES = 3;
static constexpr const char* INTERNAL_CLASS_NAMES[] = {"player", "referee", "goalkeeper"};

struct PlayerDetector::Impl {
    PlayerDetectorConfig config;
    cv::dnn::Net net;
    bool initialized = false;

    // Number of classes in the loaded model's output (detected at runtime)
    int modelNumClasses = 0;

    // Resolved class mapping: modelClassID → internalClassID (-1 = ignore)
    std::vector<int> resolvedMapping;

    // Output layout, resolved on the first inference and then cached.
    DetectorFormat resolvedFormat = DetectorFormat::Auto;

    // Latch so a grid mismatch is reported once rather than every frame.
    bool gridMismatchLogged = false;

#ifdef HM_HAS_ONNXRUNTIME
    /// Preferred backend: faster than OpenCV's DNN module on CPU and the
    /// route to CoreML on Apple Silicon.
    ml::OnnxInference onnx;
    bool useOrt = false;
#endif

    /// Geometry of the letterbox transform, needed to map boxes back to the
    /// original frame. When `stretched` is true the image was scaled
    /// independently on each axis instead.
    struct InputTransform {
        bool stretched = true;
        float scale = 1.0f;   // uniform scale applied in letterbox mode
        float scaleX = 1.0f;  // per-axis scale used in stretch mode
        float scaleY = 1.0f;
    };

    cv::Mat preprocess(const cv::Mat& frame, InputTransform& tf) {
        cv::Mat input;

        if (config.letterbox) {
            // Preserve aspect ratio, pad the remainder. YOLOX places the image
            // at the top-left and pads right/bottom, so there is no offset to
            // subtract when mapping back — only a single scale factor.
            const float r = std::min(
                static_cast<float>(config.inputWidth)  / frame.cols,
                static_cast<float>(config.inputHeight) / frame.rows);

            const int nw = std::max(1, static_cast<int>(std::round(frame.cols * r)));
            const int nh = std::max(1, static_cast<int>(std::round(frame.rows * r)));

            cv::Mat resized;
            cv::resize(frame, resized, cv::Size(nw, nh));

            input = cv::Mat(config.inputHeight, config.inputWidth, frame.type(),
                            cv::Scalar::all(config.padValue));
            resized.copyTo(input(cv::Rect(0, 0, nw, nh)));

            tf.stretched = false;
            tf.scale = r;
        } else {
            cv::resize(frame, input, cv::Size(config.inputWidth, config.inputHeight));

            tf.stretched = true;
            tf.scaleX = static_cast<float>(frame.cols) / config.inputWidth;
            tf.scaleY = static_cast<float>(frame.rows) / config.inputHeight;
        }

        cv::Mat blob;
        cv::dnn::blobFromImage(input, blob, config.inputScale, cv::Size(),
                               cv::Scalar(0, 0, 0), config.swapRB, false, CV_32F);
        return blob;
    }

    /// Map a model-space coordinate back onto the original frame.
    float toOrigX(float x, const InputTransform& tf) const {
        return tf.stretched ? x * tf.scaleX : x / tf.scale;
    }
    float toOrigY(float y, const InputTransform& tf) const {
        return tf.stretched ? y * tf.scaleY : y / tf.scale;
    }

    /// Infer the output layout when the caller left `format` as Auto.
    DetectorFormat inferFormat(const std::vector<cv::Mat>& outputs) const {
        if (outputs.size() >= 2) return DetectorFormat::MMDeployDets;
        const cv::Mat& o = outputs[0];
        if (o.dims != 3) return DetectorFormat::YOLOv8;

        const int d1 = o.size[1], d2 = o.size[2];
        // YOLOv8 exports are channels-first: [1, 4+nc, ndet], so d1 < d2.
        // An anchors-first tensor [1, ndet, k] with k >= 6 carries an
        // objectness column, which is the YOLOX convention.
        if (d1 > d2 && d2 >= 6) return DetectorFormat::YOLOX;
        return DetectorFormat::YOLOv8;
    }

    void buildClassMapping(int numClasses) {
        modelNumClasses = numClasses;
        resolvedMapping.assign(numClasses, -1); // default: ignore all

        if (!config.classMapping.empty()) {
            // Use explicit mapping from config
            for (const auto& [modelClass, internalClass] : config.classMapping) {
                if (modelClass >= 0 && modelClass < numClasses &&
                    internalClass >= -1 && internalClass < INTERNAL_NUM_CLASSES) {
                    resolvedMapping[modelClass] = internalClass;
                }
            }
            HM_LOG_INFO(TAG, "Using custom class mapping (" +
                        std::to_string(config.classMapping.size()) + " entries)");
        } else if (numClasses == INTERNAL_NUM_CLASSES) {
            // 3-class model: identity mapping (player, referee, goalkeeper)
            for (int i = 0; i < INTERNAL_NUM_CLASSES; ++i) {
                resolvedMapping[i] = i;
            }
            HM_LOG_INFO(TAG, "3-class model detected — using identity mapping");
        } else if (numClasses == 80 || numClasses == 91) {
            // COCO model: map "person" (class 0) → player (internal 0)
            resolvedMapping[0] = 0;
            HM_LOG_INFO(TAG, std::to_string(numClasses) +
                        "-class COCO model detected — mapping 'person' (0) → 'player'");
        } else {
            // Unknown model: map class 0 → player as best-effort fallback
            resolvedMapping[0] = 0;
            HM_LOG_WARN(TAG, "Unknown " + std::to_string(numClasses) +
                        "-class model — mapping class 0 → 'player'");
        }
    }

    struct RawDetection {
        BBox bbox;
        float confidence;
        int internalClassID;
    };

    /// Decode a YOLOv8-style tensor: [1, 4+nc, ndet] or [1, ndet, 4+nc].
    /// Box values are already in input-image pixels; there is no objectness.
    void decodeYOLOv8(const cv::Mat& output, const InputTransform& tf,
                      std::array<std::vector<RawDetection>, INTERNAL_NUM_CLASSES>& out) {
        const int rows = output.size[1];
        const int cols = output.size[2];

        cv::Mat data;
        int numClasses;
        if (cols > rows) {
            numClasses = rows - 4;
            cv::Mat reshaped = output.reshape(1, rows);
            cv::transpose(reshaped, data);
        } else {
            numClasses = cols - 4;
            data = output.reshape(1, rows);
        }
        if (numClasses <= 0) return;
        if (numClasses != modelNumClasses) buildClassMapping(numClasses);

        for (int i = 0; i < data.rows; ++i) {
            const float* row = data.ptr<float>(i);

            int bestClass = 0;
            float bestScore = row[4];
            for (int c = 1; c < numClasses; ++c) {
                if (row[4 + c] > bestScore) { bestScore = row[4 + c]; bestClass = c; }
            }
            if (bestScore < config.confidenceThreshold) continue;

            const int internalClass =
                (bestClass < static_cast<int>(resolvedMapping.size()))
                    ? resolvedMapping[bestClass] : -1;
            if (internalClass < 0) continue;

            addDetection(out, internalClass, bestScore,
                         row[0], row[1], row[2], row[3], tf);
        }
    }

    /// Decode a YOLOX tensor: [1, ndet, 5+nc], grid/stride encoded.
    /// x,y are offsets within their grid cell and w,h are log-scale, both
    /// relative to the stride of the head that produced them. Confidence is
    /// objectness multiplied by the best class score.
    void decodeYOLOX(const cv::Mat& output, const InputTransform& tf,
                     std::array<std::vector<RawDetection>, INTERNAL_NUM_CLASSES>& out) {
        const int numAnchors = output.size[1];
        const int stride1 = output.size[2];
        const int numClasses = stride1 - 5;
        if (numClasses <= 0) return;
        if (numClasses != modelNumClasses) buildClassMapping(numClasses);

        // Rebuild the anchor grid and verify it matches the tensor, otherwise
        // every box would be silently misplaced.
        struct GridCell { int gx, gy, stride; };
        std::vector<GridCell> grid;
        grid.reserve(numAnchors);
        for (int s : config.yoloxStrides) {
            if (s <= 0) continue;
            const int gh = config.inputHeight / s;
            const int gw = config.inputWidth  / s;
            for (int y = 0; y < gh; ++y)
                for (int x = 0; x < gw; ++x)
                    grid.push_back({x, y, s});
        }

        if (static_cast<int>(grid.size()) != numAnchors) {
            if (!gridMismatchLogged) {
                HM_LOG_ERROR(TAG, "YOLOX anchor grid mismatch: model has " +
                    std::to_string(numAnchors) + " anchors, strides imply " +
                    std::to_string(grid.size()) +
                    ". Check inputWidth/inputHeight and yoloxStrides.");
                gridMismatchLogged = true;
            }
            return;
        }

        const float* base = output.ptr<float>(0);
        for (int i = 0; i < numAnchors; ++i) {
            const float* row = base + static_cast<size_t>(i) * stride1;

            const float objectness = row[4];
            if (objectness < config.confidenceThreshold * 0.1f) continue; // cheap reject

            int bestClass = 0;
            float bestClassScore = row[5];
            for (int c = 1; c < numClasses; ++c) {
                if (row[5 + c] > bestClassScore) { bestClassScore = row[5 + c]; bestClass = c; }
            }

            const float score = objectness * bestClassScore;
            if (score < config.confidenceThreshold) continue;

            const int internalClass =
                (bestClass < static_cast<int>(resolvedMapping.size()))
                    ? resolvedMapping[bestClass] : -1;
            if (internalClass < 0) continue;

            const GridCell& g = grid[i];
            const float cx = (row[0] + g.gx) * g.stride;
            const float cy = (row[1] + g.gy) * g.stride;
            const float w  = std::exp(row[2]) * g.stride;
            const float h  = std::exp(row[3]) * g.stride;

            addDetection(out, internalClass, score, cx, cy, w, h, tf);
        }
    }

    /// Decode MMDeploy's two-tensor output: dets [1,N,5] (x1,y1,x2,y2,score)
    /// plus labels [1,N]. NMS has already been applied inside the graph.
    void decodeMMDeploy(const std::vector<cv::Mat>& outputs, const InputTransform& tf,
                        std::array<std::vector<RawDetection>, INTERNAL_NUM_CLASSES>& out) {
        // The exporter does not guarantee output order, so identify the
        // tensors by shape rather than by index.
        const cv::Mat* dets = nullptr;
        const cv::Mat* labels = nullptr;
        for (const auto& o : outputs) {
            if (o.dims == 3 && o.size[2] == 5) dets = &o;
            else if (o.dims == 2) labels = &o;
        }
        if (!dets) return;

        const int n = dets->size[1];
        if (modelNumClasses == 0) buildClassMapping(INTERNAL_NUM_CLASSES);

        for (int i = 0; i < n; ++i) {
            const float* d = dets->ptr<float>(0) + static_cast<size_t>(i) * 5;
            const float score = d[4];
            if (score < config.confidenceThreshold) continue;

            int modelClass = 0;
            if (labels) {
                // Labels may be int64 or float depending on the exporter.
                if (labels->type() == CV_32S)      modelClass = labels->at<int>(0, i);
                else if (labels->type() == CV_32F) modelClass = static_cast<int>(labels->at<float>(0, i));
            }

            const int internalClass =
                (modelClass < static_cast<int>(resolvedMapping.size()))
                    ? resolvedMapping[modelClass] : -1;
            if (internalClass < 0) continue;

            RawDetection det;
            det.bbox.x      = toOrigX(d[0], tf);
            det.bbox.y      = toOrigY(d[1], tf);
            det.bbox.width  = toOrigX(d[2], tf) - det.bbox.x;
            det.bbox.height = toOrigY(d[3], tf) - det.bbox.y;
            det.bbox.confidence = score;
            det.confidence  = score;
            det.internalClassID = internalClass;
            out[internalClass].push_back(det);
        }
    }

    /// Convert a centre/size box in model space into an original-frame
    /// detection and file it under its internal class.
    void addDetection(std::array<std::vector<RawDetection>, INTERNAL_NUM_CLASSES>& out,
                      int internalClass, float score,
                      float cx, float cy, float w, float h,
                      const InputTransform& tf) {
        RawDetection det;
        const float x1 = cx - w * 0.5f;
        const float y1 = cy - h * 0.5f;
        det.bbox.x      = toOrigX(x1, tf);
        det.bbox.y      = toOrigY(y1, tf);
        det.bbox.width  = toOrigX(x1 + w, tf) - det.bbox.x;
        det.bbox.height = toOrigY(y1 + h, tf) - det.bbox.y;
        det.bbox.confidence = score;
        det.confidence = score;
        det.internalClassID = internalClass;
        out[internalClass].push_back(det);
    }

    std::vector<Detection> postprocess(const std::vector<cv::Mat>& outputs,
                                       const InputTransform& tf) {
        std::vector<Detection> detections;
        if (outputs.empty()) return detections;

        // Resolve the output layout once, then say so in the log. A silently
        // wrong guess here yields boxes that look reasonable but are not.
        if (resolvedFormat == DetectorFormat::Auto) {
            resolvedFormat = (config.format == DetectorFormat::Auto)
                             ? inferFormat(outputs) : config.format;
            const char* names[] = {"Auto", "YOLOv8", "YOLOX", "MMDeployDets"};
            HM_LOG_INFO(TAG, std::string("Output format: ") +
                        names[static_cast<int>(resolvedFormat)] +
                        (config.format == DetectorFormat::Auto ? " (auto-detected)" : " (configured)"));
        }

        std::array<std::vector<RawDetection>, INTERNAL_NUM_CLASSES> perClassDetections;

        switch (resolvedFormat) {
            case DetectorFormat::YOLOX:        decodeYOLOX(outputs[0], tf, perClassDetections); break;
            case DetectorFormat::MMDeployDets: decodeMMDeploy(outputs, tf, perClassDetections); break;
            default:                           decodeYOLOv8(outputs[0], tf, perClassDetections); break;
        }

        // MMDeploy models have already had NMS applied inside the graph, but
        // running it again is harmless and keeps one code path.

        // Per-class NMS
        for (int c = 0; c < INTERNAL_NUM_CLASSES; ++c) {
            auto& dets = perClassDetections[c];
            if (dets.empty()) continue;

            std::sort(dets.begin(), dets.end(),
                      [](const RawDetection& a, const RawDetection& b) {
                          return a.confidence > b.confidence;
                      });

            std::vector<bool> suppressed(dets.size(), false);
            for (size_t i = 0; i < dets.size(); ++i) {
                if (suppressed[i]) continue;

                Detection det;
                det.bbox = dets[i].bbox;
                det.confidence = dets[i].confidence;
                det.classID = dets[i].internalClassID;
                det.classLabel = INTERNAL_CLASS_NAMES[c];
                detections.push_back(det);

                if (static_cast<int>(detections.size()) >= config.maxDetections)
                    break;

                for (size_t j = i + 1; j < dets.size(); ++j) {
                    if (suppressed[j]) continue;
                    if (dets[i].bbox.iou(dets[j].bbox) > config.nmsIouThreshold) {
                        suppressed[j] = true;
                    }
                }
            }

            if (static_cast<int>(detections.size()) >= config.maxDetections)
                break;
        }

        // Limit total
        if (static_cast<int>(detections.size()) > config.maxDetections) {
            std::sort(detections.begin(), detections.end(),
                      [](const Detection& a, const Detection& b) {
                          return a.confidence > b.confidence;
                      });
            detections.resize(config.maxDetections);
        }

        return detections;
    }
};

PlayerDetector::PlayerDetector(const PlayerDetectorConfig& config)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = config;
}

PlayerDetector::~PlayerDetector() = default;
PlayerDetector::PlayerDetector(PlayerDetector&&) noexcept = default;
PlayerDetector& PlayerDetector::operator=(PlayerDetector&&) noexcept = default;

bool PlayerDetector::initialize() {
    try {
        if (impl_->config.modelPath.empty()) {
            HM_LOG_ERROR(TAG, "Model path is empty");
            return false;
        }

#ifdef HM_HAS_ONNXRUNTIME
        // Try ONNX Runtime first: broader operator support and faster on CPU.
        impl_->onnx.setIntraOpThreads(impl_->config.intraOpThreads);
        if (impl_->onnx.load(impl_->config.modelPath, /*useGPU=*/true)) {
            impl_->useOrt = true;
            impl_->initialized = true;

            // Adopt the model's own input resolution. YOLOX-tiny is exported
            // at 416x416 while -s and -m are 640x640; feeding the wrong size
            // yields zero detections with no error, so trust the model over
            // the config and say when they disagree.
            const auto shape = impl_->onnx.inputShape(0);
            if (shape.size() == 4 && shape[2] > 0 && shape[3] > 0) {
                const int mh = static_cast<int>(shape[2]);
                const int mw = static_cast<int>(shape[3]);
                if (mh != impl_->config.inputHeight || mw != impl_->config.inputWidth) {
                    HM_LOG_WARN(TAG, "Model expects " + std::to_string(mw) + "x" +
                        std::to_string(mh) + " input but config requested " +
                        std::to_string(impl_->config.inputWidth) + "x" +
                        std::to_string(impl_->config.inputHeight) +
                        " — using the model's size");
                    impl_->config.inputWidth  = mw;
                    impl_->config.inputHeight = mh;
                }
            }

            HM_LOG_INFO(TAG, "Initialized detector via ONNX Runtime (" +
                             impl_->onnx.activeProvider() + "), input " +
                             std::to_string(impl_->config.inputWidth) + "x" +
                             std::to_string(impl_->config.inputHeight) + ": " +
                             impl_->config.modelPath);
            return true;
        }
        HM_LOG_WARN(TAG, "ONNX Runtime could not load the detector; "
                         "falling back to OpenCV DNN");
#endif

        impl_->net = cv::dnn::readNetFromONNX(impl_->config.modelPath);

        if (impl_->net.empty()) {
            HM_LOG_ERROR(TAG, "Failed to load model from: " + impl_->config.modelPath);
            return false;
        }

        // Prefer CUDA backend if available
        impl_->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        impl_->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

#ifdef HM_USE_CUDA
        try {
            impl_->net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
            impl_->net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
            HM_LOG_INFO(TAG, "Using CUDA backend for detection");
        } catch (...) {
            impl_->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            impl_->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            HM_LOG_WARN(TAG, "CUDA not available, falling back to CPU");
        }
#endif

        impl_->initialized = true;
        HM_LOG_INFO(TAG, "Initialized with model: " + impl_->config.modelPath);
        return true;

    } catch (const cv::Exception& e) {
        HM_LOG_ERROR(TAG, std::string("OpenCV error: ") + e.what());
        return false;
    }
}

bool PlayerDetector::usingCuda() const {
#ifdef HM_HAS_ONNXRUNTIME
    return impl_->useOrt && impl_->onnx.activeProvider() == "CUDA";
#else
    return false;
#endif
}

bool PlayerDetector::isInitialized() const {
    return impl_->initialized;
}

std::vector<Detection> PlayerDetector::detect(const cv::Mat& frame) {
    if (!impl_->initialized) {
        HM_LOG_ERROR(TAG, "Not initialized");
        return {};
    }

    if (frame.empty()) {
        HM_LOG_WARN(TAG, "Empty frame");
        return {};
    }

    Impl::InputTransform tf;
    cv::Mat blob = impl_->preprocess(frame, tf);

#ifdef HM_HAS_ONNXRUNTIME
    if (impl_->useOrt) {
        std::array<int64_t, 4> shape = {
            1, 3, impl_->config.inputHeight, impl_->config.inputWidth};

        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(
            impl_->onnx.memoryInfo(),
            const_cast<float*>(blob.ptr<float>()),
            static_cast<size_t>(blob.total()),
            shape.data(), shape.size()));

        // An inference failure is different from a valid empty scene.
        auto ortOut = impl_->onnx.run(inputs);
        if (ortOut.empty()) throw std::runtime_error("Detector produced no output tensors");

        // Wrap each output in a cv::Mat header so the decoders are shared
        // between backends. `ortOut` must outlive these views.
        std::vector<cv::Mat> views;
        views.reserve(ortOut.size());
        for (auto& v : ortOut) {
            auto info = v.GetTensorTypeAndShapeInfo();
            auto s = info.GetShape();
            std::vector<int> dims(s.begin(), s.end());
            if (dims.empty()) continue;

            const auto elemType = info.GetElementType();
            if (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                // Labels come back as int64; narrow to int32 for the decoder.
                const int64_t* src = v.GetTensorData<int64_t>();
                cv::Mat m(static_cast<int>(dims.size()), dims.data(), CV_32S);
                const size_t n = info.GetElementCount();
                std::transform(src, src + n, m.ptr<int>(),
                               [](int64_t x) { return static_cast<int>(x); });
                views.push_back(std::move(m));
            } else {
                views.emplace_back(static_cast<int>(dims.size()), dims.data(), CV_32F,
                                   const_cast<float*>(v.GetTensorData<float>()));
            }
        }
        return impl_->postprocess(views, tf);
    }
#endif

    impl_->net.setInput(blob);

    std::vector<cv::Mat> outputs;
    impl_->net.forward(outputs, impl_->net.getUnconnectedOutLayersNames());

    if (outputs.empty()) throw std::runtime_error("Detector produced no output tensors");

    return impl_->postprocess(outputs, tf);
}

std::vector<std::vector<Detection>> PlayerDetector::detectBatch(
    const std::vector<cv::Mat>& frames) {
    std::vector<std::vector<Detection>> results;
    results.reserve(frames.size());
    for (const auto& frame : frames) {
        results.push_back(detect(frame));
    }
    return results;
}

void PlayerDetector::setConfidenceThreshold(float threshold) {
    impl_->config.confidenceThreshold = threshold;
}

void PlayerDetector::setNmsIouThreshold(float threshold) {
    impl_->config.nmsIouThreshold = threshold;
}

} // namespace hm::pose
