// kinetica_pitch — find the pitch markings in a frame or a clip, and report
// what the calibrator has to work with.
//
// Milestone 4 evidence tool. It does not invent a camera: when a frame has no
// usable view of a pitch it says so and moves on.

#include "HyperMotion/pitch/PitchCalibrator.h"
#include "HyperMotion/pitch/PitchLineDetector.h"
#include "HyperMotion/pitch/PitchModel.h"
#include "HyperMotion/core/Logger.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::vector<std::string> inputs;
    std::string outDir = "pitch_out";
    int maxFrames = 0;
    int stride = 1;
    double startSeconds = 0.0;
    int workingHeight = 720;
    bool quiet = false;
    bool calibrate = false;
};

void usage() {
    std::cout <<
        "kinetica_pitch — detect pitch markings in frames or a clip\n\n"
        "Usage:\n"
        "  kinetica_pitch <image|video> [more images...] [options]\n\n"
        "Options:\n"
        "  --out <dir>         Where to write the annotated images (default pitch_out)\n"
        "  --max-frames <n>    Stop after n processed frames (video input)\n"
        "  --stride <n>        Process every nth frame (video input)\n"
        "  --start <seconds>   Seek before reading (video input)\n"
        "  --height <px>       Detector working height, 0 for native (default 720)\n"
        "  --calibrate         Also fit the broadcast camera and draw the pitch model\n"
        "  --quiet             Only print the summary\n";
}

double msSince(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

bool looksLikeVideo(const std::string& path) {
    const std::string ext = std::filesystem::path(path).extension().string();
    std::string lower;
    for (char c : ext) lower += static_cast<char>(std::tolower(c));
    return lower == ".mp4" || lower == ".mov" || lower == ".mkv" || lower == ".avi" ||
           lower == ".ts" || lower == ".m4v" || lower == ".webm";
}

} // namespace

int main(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << flag << " needs a value\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (s == "-h" || s == "--help") { usage(); return 0; }
        else if (s == "--out")        { args.outDir = next("--out"); }
        else if (s == "--max-frames") { args.maxFrames = std::stoi(next("--max-frames")); }
        else if (s == "--stride")     { args.stride = std::max(1, std::stoi(next("--stride"))); }
        else if (s == "--start")      { args.startSeconds = std::stod(next("--start")); }
        else if (s == "--height")     { args.workingHeight = std::stoi(next("--height")); }
        else if (s == "--calibrate")  { args.calibrate = true; }
        else if (s == "--quiet")      { args.quiet = true; }
        else if (!s.empty() && s[0] == '-') {
            std::cerr << "Error: unknown option " << s << "\n";
            return 2;
        } else {
            args.inputs.push_back(s);
        }
    }

    if (args.inputs.empty()) {
        usage();
        return 2;
    }

    for (const auto& in : args.inputs) {
        if (!std::filesystem::exists(in)) {
            std::cerr << "Error: no such file: " << in << "\n";
            return 1;
        }
    }

    std::error_code ec;
    std::filesystem::create_directories(args.outDir, ec);
    if (ec) {
        std::cerr << "Error: could not create " << args.outDir << ": " << ec.message() << "\n";
        return 1;
    }

    hm::pitch::LineDetectorConfig cfg;
    cfg.workingHeight = args.workingHeight;
    const hm::pitch::PitchLineDetector detector(cfg);
    const hm::pitch::PitchCalibrator calibrator;

    int processed = 0, accepted = 0, calibrated = 0;
    double totalMs = 0.0, calibMs = 0.0;
    double errorSum = 0.0;

    auto handle = [&](const cv::Mat& frame, const std::string& label) {
        const auto t = Clock::now();
        const auto result = detector.detect(frame);
        const double ms = msSince(t);
        totalMs += ms;
        ++processed;
        if (result.pitchVisible) ++accepted;

        hm::pitch::CalibrationResult calib;
        if (args.calibrate) {
            const auto ct = Clock::now();
            calib = calibrator.calibrate(result, frame.size());
            calibMs += msSince(ct);
            if (calib.ok) {
                ++calibrated;
                errorSum += calib.meanErrorPx;
            }
        }

        const std::string path = args.outDir + "/" + label + ".jpg";
        if (args.calibrate) {
            cv::imwrite(path, calibrator.visualise(frame, calib));
        } else {
            cv::imwrite(path, hm::pitch::PitchLineDetector::visualise(frame, result));
        }

        if (!args.quiet) {
            std::cout << std::left << std::setw(22) << label << "  "
                      << (result.pitchVisible ? "OK      " : "rejected")
                      << "  grass " << std::right << std::setw(3)
                      << static_cast<int>(result.grassFraction * 100.0f) << "%"
                      << "  markings " << std::fixed << std::setprecision(2) << std::setw(5)
                      << (result.markingFraction * 100.0f) << "%"
                      << "  segments " << std::setw(3) << result.segments.size()
                      << "  " << std::setprecision(1) << std::setw(6) << ms << " ms";
            if (!result.pitchVisible) std::cout << "   (" << result.rejectReason << ")";
            if (args.calibrate) {
                if (calib.ok) {
                    std::cout << "\n      calibrated: err " << std::setprecision(2)
                              << calib.meanErrorPx << " px, coverage "
                              << static_cast<int>(calib.coverage * 100.0f) << "%, "
                              << calib.pose.describe();
                } else if (result.pitchVisible) {
                    std::cout << "\n      not calibrated: " << calib.failureReason;
                }
            }
            std::cout << "\n";
        }
    };

    for (const auto& in : args.inputs) {
        if (!looksLikeVideo(in)) {
            const cv::Mat frame = cv::imread(in, cv::IMREAD_COLOR);
            if (frame.empty()) {
                std::cerr << "Error: could not read image " << in << "\n";
                return 1;
            }
            handle(frame, std::filesystem::path(in).stem().string());
            continue;
        }

        cv::VideoCapture cap(in);
        if (!cap.isOpened()) {
            std::cerr << "Error: could not open video " << in << "\n";
            return 1;
        }
        const double fps = cap.get(cv::CAP_PROP_FPS) > 1.0 ? cap.get(cv::CAP_PROP_FPS) : 25.0;
        if (args.startSeconds > 0.0) {
            cap.set(cv::CAP_PROP_POS_FRAMES, std::floor(args.startSeconds * fps));
        }

        const std::string stem = std::filesystem::path(in).stem().string();
        cv::Mat frame;
        int index = 0;
        while (true) {
            if (args.stride > 1 && (index % args.stride) != 0) {
                if (!cap.grab()) break;
                ++index;
                continue;
            }
            if (!cap.read(frame) || frame.empty()) break;

            const double seconds = args.startSeconds + index / fps;
            std::ostringstream label;
            label << stem << "_" << std::setfill('0') << std::setw(6)
                  << static_cast<long>(seconds * 1000.0) << "ms";
            handle(frame, label.str());

            ++index;
            if (args.maxFrames > 0 && processed >= args.maxFrames) break;
        }
        cap.release();
        if (args.maxFrames > 0 && processed >= args.maxFrames) break;
    }

    if (processed == 0) {
        std::cerr << "Error: no frames were processed\n";
        return 1;
    }

    std::cout << "\n  Frames processed : " << processed << "\n"
              << "  Pitch visible    : " << accepted << "  ("
              << std::fixed << std::setprecision(1)
              << (100.0 * accepted / processed) << "%)\n"
              << "  Detection time   : " << std::setprecision(1) << (totalMs / processed)
              << " ms/frame\n"
              << "  Images written to: " << args.outDir << "\n";

    if (args.calibrate) {
        std::cout << "  Calibrated       : " << calibrated << "  ("
                  << (100.0 * calibrated / processed) << "% of frames)\n"
                  << "  Calibration time : " << (calibMs / processed) << " ms/frame\n";
        if (calibrated > 0) {
            std::cout << "  Mean fit error   : " << std::setprecision(2)
                      << (errorSum / calibrated) << " px\n";
        }
    }
    return 0;
}
