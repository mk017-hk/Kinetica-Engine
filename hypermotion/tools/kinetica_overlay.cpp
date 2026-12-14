// kinetica_overlay — run player detection + 2D pose on a video and write an
// annotated copy with skeletons, bounding boxes and persistent player IDs.
//
// This is the Milestone 2 evidence tool: it proves the detection and pose
// stages work on real footage, and reports the throughput actually achieved.
//
// It deliberately has no fallback path. If a model is missing or fails to
// load, it stops with an error rather than producing an empty overlay.

#include "HyperMotion/core/Logger.h"
#include "HyperMotion/core/Types.h"
#include "HyperMotion/pose/PlayerDetector.h"
#include "HyperMotion/pose/SinglePoseEstimator.h"
#include "HyperMotion/tracking/MultiPlayerTracker.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <thread>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// COCO-17 skeleton edges, grouped so each limb can be coloured separately.
struct Edge { int a, b; int group; };
const std::vector<Edge> kSkeleton = {
    {5, 6, 0}, {5, 11, 0}, {6, 12, 0}, {11, 12, 0},   // torso
    {5, 7, 1}, {7, 9, 1},                              // left arm
    {6, 8, 2}, {8, 10, 2},                             // right arm
    {11, 13, 3}, {13, 15, 3},                          // left leg
    {12, 14, 4}, {14, 16, 4},                          // right leg
    {0, 1, 5}, {0, 2, 5}, {1, 3, 5}, {2, 4, 5},        // head
};

const cv::Scalar kGroupColour[6] = {
    {255, 200,  80},  // torso  - blue-ish (BGR)
    { 80, 220, 255},  // L arm  - yellow
    { 80, 160, 255},  // R arm  - orange
    {140, 255, 140},  // L leg  - green
    {200, 140, 255},  // R leg  - pink
    {255, 255, 255},  // head   - white
};

/// Stable, well-separated colour per player ID.
cv::Scalar idColour(int id) {
    if (id < 0) return {180, 180, 180};
    const double golden = 0.61803398875;
    int hue = static_cast<int>(std::fmod(id * golden, 1.0) * 180.0);
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 220, 255)), bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    cv::Vec3b c = bgr.at<cv::Vec3b>(0, 0);
    return {static_cast<double>(c[0]), static_cast<double>(c[1]), static_cast<double>(c[2])};
}

struct Args {
    std::string input;
    std::string output = "overlay.mp4";
    std::string detectorModel;
    std::string poseModel;
    float  confidence   = 0.35f;
    int    maxFrames    = 0;        // 0 = all
    int    stride       = 1;        // process every Nth frame
    int    startFrame   = 0;        // skip this many frames first
    std::string csvPath;            // per-sample stats for segment picking
    bool   writeVideo   = true;
    int    detSize      = 640;
    int    maxDetections = 30;
    bool   drawPose     = true;
    bool   letterbox    = true;
    bool   yolox        = true;     // YOLOX preprocessing conventions
    int    threads      = 0;        // 0 = let ONNX Runtime decide
    bool   showHelp     = false;
};

void printUsage() {
    std::cout <<
R"(kinetica_overlay — detection + 2D pose overlay on real video

Usage:
  kinetica_overlay <input-video> [output-video] --detector <m.onnx> --pose <m.onnx> [options]

Required:
  --detector <path>     Person/player detection model (.onnx)
  --pose <path>         2D pose model (.onnx), heatmap or SimCC output

Options:
  --conf <float>        Detection confidence threshold (default 0.35)
  --max-frames <n>      Stop after n PROCESSED frames (default: whole video)
  --stride <n>          Only process every nth frame; others are skipped
                        cheaply without decoding. Use for surveying long
                        footage (e.g. --stride 150 = one sample per 5s @30fps)
  --start <n>           Skip n frames before starting
  --csv <path>          Write per-sample stats (frame,time,detections,tracked)
  --no-video            Do not write an output video (survey mode)
  --det-size <n>        Detector input square size (default 640)
  --max-det <n>         Max detections kept per frame (default 30)
  --no-pose             Detection and tracking only, skip pose
  --threads <n>         ONNX Runtime intra-op threads (default: all cores)
  --yolov8              Use YOLOv8 preprocessing (RGB, 1/255, stretched)
                        instead of the YOLOX default (BGR, 0-255, letterboxed)
  -h, --help            Show this help

Both models are required. There is no synthetic fallback: if a model is
missing the tool exits with an error.
)";
}

bool parseArgs(int argc, char** argv, Args& a) {
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << what << " requires a value\n";
                return {};
            }
            return argv[++i];
        };
        if (s == "-h" || s == "--help")      { a.showHelp = true; return true; }
        else if (s == "--detector")          { a.detectorModel = next("--detector"); }
        else if (s == "--pose")              { a.poseModel = next("--pose"); }
        else if (s == "--conf")              { a.confidence = std::stof(next("--conf")); }
        else if (s == "--max-frames")        { a.maxFrames = std::stoi(next("--max-frames")); }
        else if (s == "--stride")            { a.stride = std::max(1, std::stoi(next("--stride"))); }
        else if (s == "--start")             { a.startFrame = std::stoi(next("--start")); }
        else if (s == "--csv")               { a.csvPath = next("--csv"); }
        else if (s == "--no-video")          { a.writeVideo = false; }
        else if (s == "--det-size")          { a.detSize = std::stoi(next("--det-size")); }
        else if (s == "--max-det")           { a.maxDetections = std::stoi(next("--max-det")); }
        else if (s == "--no-pose")           { a.drawPose = false; }
        else if (s == "--threads")           { a.threads = std::stoi(next("--threads")); }
        else if (s == "--yolov8")            { a.yolox = false; a.letterbox = false; }
        else if (!s.empty() && s[0] == '-')  { std::cerr << "Unknown option: " << s << "\n"; return false; }
        else                                  { positional.push_back(s); }
    }
    if (!positional.empty()) a.input = positional[0];
    if (positional.size() > 1) a.output = positional[1];
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parseArgs(argc, argv, args)) return 1;
    if (args.threads == 0) {
        // Default to every core; ONNX Runtime's own default is conservative.
        args.threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    }
    if (args.showHelp || argc == 1) { printUsage(); return args.showHelp ? 0 : 1; }

    // ---- Validate inputs up front, with specific errors -------------------
    if (args.input.empty()) {
        std::cerr << "Error: no input video given.\n";
        return 1;
    }
    if (!std::filesystem::exists(args.input)) {
        std::cerr << "Error: input video not found: " << args.input << "\n";
        return 1;
    }
    if (args.detectorModel.empty() || args.poseModel.empty()) {
        std::cerr << "Error: both --detector and --pose are required.\n"
                  << "       There is no heuristic substitute for detection or pose.\n"
                  << "       Run tools/download_models.py to fetch them.\n";
        return 1;
    }
    for (const auto& [label, path] : {std::pair{"detector", args.detectorModel},
                                      std::pair{"pose", args.poseModel}}) {
        if (!std::filesystem::exists(path)) {
            std::cerr << "Error: " << label << " model not found: " << path << "\n";
            return 1;
        }
    }

    // ---- Open the video ---------------------------------------------------
    cv::VideoCapture cap(args.input);
    if (!cap.isOpened()) {
        std::cerr << "Error: could not open video: " << args.input << "\n";
        return 1;
    }

    const int    width   = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int    height  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double       fpsIn   = cap.get(cv::CAP_PROP_FPS);
    if (fpsIn <= 0.0 || fpsIn > 1000.0) fpsIn = 30.0;
    const int    nFrames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    std::cout << "=== Kinetica Overlay ===\n"
              << "  Input    : " << args.input << "\n"
              << "  Video    : " << width << "x" << height << " @ " << fpsIn
              << " fps, " << nFrames << " frames\n"
              << "  Detector : " << args.detectorModel << "\n"
              << "  Pose     : " << (args.drawPose ? args.poseModel : std::string("(disabled)")) << "\n"
              << "  Output   : " << args.output << "\n\n";

    // ---- Build the models -------------------------------------------------
    hm::pose::PlayerDetectorConfig dcfg;
    dcfg.modelPath           = args.detectorModel;
    dcfg.confidenceThreshold = args.confidence;
    dcfg.inputWidth = dcfg.inputHeight = args.detSize;
    dcfg.maxDetections       = args.maxDetections;
    dcfg.intraOpThreads      = args.threads;
    if (args.yolox) {
        // YOLOX: raw BGR in [0,255], aspect-preserving letterbox with 114 pad.
        dcfg.format      = hm::pose::DetectorFormat::Auto;
        dcfg.inputScale  = 1.0f;
        dcfg.swapRB      = false;
        dcfg.letterbox   = true;
    } else {
        dcfg.format      = hm::pose::DetectorFormat::YOLOv8;
        dcfg.inputScale  = 1.0f / 255.0f;
        dcfg.swapRB      = true;
        dcfg.letterbox   = false;
    }

    hm::pose::PlayerDetector detector(dcfg);
    if (!detector.initialize()) {
        std::cerr << "Error: detector failed to initialise.\n";
        return 1;
    }

    hm::pose::SinglePoseEstimatorConfig pcfg;
    pcfg.modelPath   = args.poseModel;
    pcfg.inputWidth  = 192;
    pcfg.inputHeight = 256;
    // RTMPose's top-down crop expands the box by 1.25x overall, i.e. 0.125
    // on each side.
    pcfg.bboxPadding = 0.125f;
    pcfg.useFlipTest = false;   // doubles cost; not needed for this evidence run
    pcfg.intraOpThreads = args.threads;

    hm::pose::SinglePoseEstimator poseEstimator(pcfg);
    if (args.drawPose && !poseEstimator.initialize()) {
        std::cerr << "Error: pose estimator failed to initialise.\n";
        return 1;
    }

    hm::tracking::MultiPlayerTracker tracker;

    // ---- Open the writer --------------------------------------------------
    cv::VideoWriter writer;
    if (args.writeVideo) {
        // When striding, the output plays back at the sampled rate so the
        // result stays in sync with real time.
        const double outFps = std::max(1.0, fpsIn / args.stride);
        writer.open(args.output, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                    outFps, cv::Size(width, height));
        if (!writer.isOpened()) {
            std::cerr << "Error: could not open output video for writing: "
                      << args.output << "\n";
            return 1;
        }
    }

    std::ofstream csv;
    if (!args.csvPath.empty()) {
        csv.open(args.csvPath);
        if (!csv) {
            std::cerr << "Error: could not open CSV for writing: " << args.csvPath << "\n";
            return 1;
        }
        csv << "frame,seconds,detections,tracked\n";
    }

    // Seek past the lead-in without decoding it fully.
    for (int i = 0; i < args.startFrame; ++i) {
        if (!cap.grab()) break;
    }

    // ---- Main loop --------------------------------------------------------
    double detMs = 0.0, poseMs = 0.0, trackMs = 0.0, drawMs = 0.0, ioMs = 0.0;
    long   totalDetections = 0, totalPoses = 0;
    int    frameIdx = 0;      // samples actually processed
    int    srcIdx   = 0;      // frames read from the source
    int    maxConcurrent = 0;

    const auto wallStart = Clock::now();
    cv::Mat frame;

    while (true) {
        auto t = Clock::now();

        // Only fully decode the frames we are going to use. grab() advances
        // the demuxer without the colour conversion and copy that read()
        // performs, which is most of the per-frame cost at 1080p.
        if (args.stride > 1 && (srcIdx % args.stride) != 0) {
            if (!cap.grab()) break;
            ioMs += msSince(t);
            ++srcIdx;
            continue;
        }

        if (!cap.read(frame) || frame.empty()) break;
        ioMs += msSince(t);

        const int sourceFrame = args.startFrame + srcIdx;
        ++srcIdx;

        if (args.maxFrames > 0 && frameIdx >= args.maxFrames) break;

        // Detection
        t = Clock::now();
        auto detections = detector.detect(frame);
        detMs += msSince(t);

        // Keep players only (class 0); referees/goalkeepers are mapped
        // separately by the detector when the model supports it.
        std::vector<hm::Detection> players;
        players.reserve(detections.size());
        for (const auto& d : detections) {
            if (d.classID == 0) players.push_back(d);
        }
        totalDetections += static_cast<long>(players.size());
        maxConcurrent = std::max(maxConcurrent, static_cast<int>(players.size()));

        // Pose
        std::vector<std::array<hm::Keypoint2D, hm::COCO_KEYPOINTS>> poses;
        if (args.drawPose && !players.empty()) {
            t = Clock::now();
            std::vector<hm::BBox> boxes;
            boxes.reserve(players.size());
            for (const auto& p : players) boxes.push_back(p.bbox);
            poses = poseEstimator.estimateBatch(frame, boxes);
            poseMs += msSince(t);
            totalPoses += static_cast<long>(poses.size());
        } else {
            poses.resize(players.size());
        }

        // Tracking → persistent IDs
        t = Clock::now();
        auto tracked = tracker.processFrame(players, poses, frameIdx,
                                            sourceFrame / fpsIn);
        trackMs += msSince(t);

        // Draw
        t = Clock::now();
        for (const auto& tp : tracked.players) {
            const auto& box = tp.detection.bbox;
            const cv::Scalar colour = idColour(tp.persistentID);

            cv::rectangle(frame,
                          cv::Rect(cv::Point(static_cast<int>(box.x), static_cast<int>(box.y)),
                                   cv::Size(static_cast<int>(box.width),
                                            static_cast<int>(box.height))),
                          colour, 2);

            // ID label with a filled backing box so it stays readable.
            const std::string label = "P" + std::to_string(tp.persistentID);
            int baseline = 0;
            cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
            cv::Point org(static_cast<int>(box.x), static_cast<int>(box.y) - 4);
            cv::rectangle(frame,
                          cv::Rect(org + cv::Point(0, baseline - ts.height - 2),
                                   cv::Size(ts.width + 6, ts.height + 6)),
                          colour, cv::FILLED);
            cv::putText(frame, label, org + cv::Point(3, 0),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);

            if (!args.drawPose) continue;

            // Skeleton. Keypoints are normalised to [0,1] of the frame.
            const auto& kps = tp.detection.keypoints2D;
            auto pt = [&](int i) {
                return cv::Point(static_cast<int>(kps[i].position.x * width),
                                 static_cast<int>(kps[i].position.y * height));
            };
            constexpr float kKpThreshold = 0.3f;

            for (const auto& e : kSkeleton) {
                if (kps[e.a].confidence < kKpThreshold ||
                    kps[e.b].confidence < kKpThreshold) continue;
                cv::line(frame, pt(e.a), pt(e.b), kGroupColour[e.group], 2, cv::LINE_AA);
            }
            for (int k = 0; k < hm::COCO_KEYPOINTS; ++k) {
                if (kps[k].confidence < kKpThreshold) continue;
                cv::circle(frame, pt(k), 3, cv::Scalar(30, 30, 30), cv::FILLED, cv::LINE_AA);
                cv::circle(frame, pt(k), 2, colour, cv::FILLED, cv::LINE_AA);
            }
        }

        // HUD
        {
            std::ostringstream hud;
            hud << "frame " << sourceFrame
                << "   players " << tracked.players.size()
                << "   ids " << tracker.totalPlayersTracked();
            cv::rectangle(frame, cv::Rect(0, 0, width, 28), cv::Scalar(0, 0, 0), cv::FILLED);
            cv::putText(frame, hud.str(), cv::Point(8, 19),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
        drawMs += msSince(t);

        if (csv) {
            csv << sourceFrame << ',' << (sourceFrame / fpsIn) << ','
                << players.size() << ',' << tracked.players.size() << '\n';
            csv.flush();   // a long survey must survive being interrupted
        }

        t = Clock::now();
        if (args.writeVideo) writer.write(frame);
        ioMs += msSince(t);

        ++frameIdx;
        if (frameIdx % 30 == 0) {
            std::cout << "\r  processed " << frameIdx << " frames..." << std::flush;
        }
    }

    const double wallMs = msSince(wallStart);
    if (args.writeVideo) writer.release();
    if (csv) { csv.flush(); csv.close(); }
    cap.release();

    if (frameIdx == 0) {
        std::cerr << "\nError: no frames were read from " << args.input << "\n";
        return 1;
    }

    // ---- Report -----------------------------------------------------------
    auto per = [&](double total) { return total / frameIdx; };
    std::cout << "\r" << std::string(40, ' ') << "\r";
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "\n  Samples processed     : " << frameIdx << "\n"
              << "  Player detections     : " << totalDetections
              << "  (avg " << std::setprecision(2)
              << (static_cast<double>(totalDetections) / frameIdx) << "/frame, max "
              << maxConcurrent << ")\n" << std::setprecision(1)
              << "  Poses estimated       : " << totalPoses << "\n"
              << "  Distinct player IDs   : " << tracker.totalPlayersTracked() << "\n\n"
              << "  Per-frame timing (ms):\n"
              << "    video decode/encode : " << per(ioMs)    << "\n"
              << "    detection           : " << per(detMs)   << "\n"
              << "    pose                : " << per(poseMs)  << "\n"
              << "    tracking            : " << per(trackMs) << "\n"
              << "    drawing             : " << per(drawMs)  << "\n"
              << "    ------------------- \n"
              << "    total               : " << per(wallMs)  << "\n\n"
              << std::setprecision(2)
              << "  THROUGHPUT            : " << (frameIdx / (wallMs / 1000.0)) << " FPS"
              << "   (" << (wallMs / 1000.0) << " s wall)\n";

    if (totalPoses > 0) {
        std::cout << "  Pose cost per player  : "
                  << (poseMs / static_cast<double>(totalPoses)) << " ms\n";
    }
    if (args.writeVideo) {
        std::cout << "\n  Overlay written to: " << args.output << "\n";
    }
    if (!args.csvPath.empty()) {
        std::cout << "  Per-frame CSV     : " << args.csvPath << "\n";
    }

    if (totalDetections == 0) {
        std::cerr << "\nWarning: zero players detected across the whole clip.\n"
                  << "         Check that the detector preprocessing matches the model\n"
                  << "         (--yolov8 switches conventions) and lower --conf.\n";
        return 2;
    }
    return 0;
}
