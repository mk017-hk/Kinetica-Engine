// A measurement preview only. Identities are local to a continuous solve.
#include "PreviewRenderer.h"
#include "Kinetica/pose/PlayerDetector.h"
#include "Kinetica/pose/PoseTracker.h"
#include "Kinetica/pose/SinglePoseEstimator.h"

#include <nlohmann/json.hpp>
#include <opencv2/videoio.hpp>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <stdexcept>

namespace {
using namespace hm;
using namespace hm::pitch;
using json = nlohmann::json;

struct Args {
    std::filesystem::path input, output, models = "models";
    int start = 0, count = 0, focus = -1;
};

Args parse(int argc, char** argv) {
    Args args;
    if (argc < 3) throw std::invalid_argument("Specify the video and a new output directory");
    args.input = argv[1];
    args.output = argv[2];
    for (int i = 3; i < argc; i += 2) {
        std::string flag = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + flag);
        std::string value = argv[i + 1];
        if (flag == "--models")
            args.models = value;
        else {
            size_t n;
            int number = std::stoi(value, &n);
            if (number < 0 || n != value.size())
                throw std::invalid_argument("Bad value for " + flag);
            if (flag == "--start")
                args.start = number;
            else if (flag == "--frames" && number > 0)
                args.count = number;
            else if (flag == "--focus")
                args.focus = number;
            else
                throw std::invalid_argument("Invalid option or value for " + flag);
        }
    }
    return args;
}

std::string modelFile(const Args& args, const char* file) {
    auto path = args.models / file;
    if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("Missing " + path.string() + ". Run tools/download_models.py");
    return path.string();
}

json describe(const preview::Player& player) {
    const auto& p = player.body;
    json joints = json::array();
    for (const auto& j : p.joints) {
        if (j.confidence < 0.3f)
            joints.push_back(nullptr);
        else
            joints.push_back({j.position.x, j.position.y, j.position.z, j.confidence});
    }
    return {{"id", player.id},
            {"x_m", p.groundMetres.x},
            {"y_m", p.groundMetres.y},
            {"speed_m_s", player.speed ? json(*player.speed) : json(nullptr)},
            {"span_m", p.heightMetres},
            {"from_feet", p.fromFeet},
            {"max_reprojection_px", player.errorPx},
            {"coco17_xyz_m_score", joints}};
}

int run(const Args& args) {
#ifndef HM_HAS_ONNXRUNTIME
    throw std::runtime_error("MoveNet requires an ONNX Runtime build. Set ONNXRUNTIME_ROOT.");
#endif
    pose::PlayerDetectorConfig dc;
    dc.modelPath = modelFile(args, "yolox_s_coco.onnx");
    dc.format = pose::DetectorFormat::YOLOX;
    dc.inputScale = 1;
    dc.swapRB = false;
    dc.letterbox = true;
    dc.confidenceThreshold = 0.35f;
    dc.intraOpThreads = 1;
    pose::SinglePoseEstimatorConfig pc;
    pc.modelPath = modelFile(args, "movenet_thunder.onnx");
    pc.bboxPadding = 0.125f;
    pc.intraOpThreads = 1;
    pose::PlayerDetector detector(dc);
    pose::SinglePoseEstimator estimator(pc);
    if (!detector.initialize() || !estimator.initialize())
        throw std::runtime_error(
            "Could not initialise the registered models. Verify their checksums.");

    cv::VideoCapture input(args.input.string());
    if (!input.isOpened()) throw std::runtime_error("Could not open input video");
    const double fps = input.get(cv::CAP_PROP_FPS);
    if (!(fps > 0 && std::isfinite(fps))) throw std::runtime_error("No valid video frame rate");
    if (args.start && !input.set(cv::CAP_PROP_POS_FRAMES, args.start))
        throw std::runtime_error("Could not seek to requested frame");

    if (args.start && std::abs(input.get(cv::CAP_PROP_POS_FRAMES) - args.start) > 0.5)
        throw std::runtime_error("Video decoder did not reach the requested start frame");

    std::filesystem::create_directories(args.output);
    auto mp4 = args.output / "preview.mp4", measurements = args.output / "frames.jsonl";
    if (std::filesystem::exists(mp4) || std::filesystem::exists(measurements))
        throw std::runtime_error("Output already exists. Choose a fresh directory.");
    cv::VideoWriter video(mp4.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                          {preview::width, preview::height});
    if (!video.isOpened()) throw std::runtime_error("No MP4 video writer available");
    std::ofstream log;
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log.open(measurements);
    ShotCamera camera;
    GroundLifter lifter;
    PlayerTrackStore history;
    pose::PoseTrackerConfig tc;
    tc.minHitsToConfirm = 1;
    tc.lostTimeout = 3;
    tc.iouWeight = 0.8f;
    tc.oksWeight = 0.2f;
    tc.reidWeight = 0;
    pose::PoseTracker tracker(tc);
    int frames = 0, solved = 0, populated = 0, poses = 0, cuts = 0, segment = 0;
    int focus = -1;
    cv::Mat frame;
    while ((!args.count || frames < args.count) && input.read(frame)) {
        const int index = args.start + frames;
        const auto view = camera.update(frame);
        const auto& fit = view.fit;
        cuts += view.cut;
        if (!view.continued) {
            history.clear();
            tracker.reset();
            focus = -1;
            if (fit.ok) ++segment;
        }

        json record{{"frame", index},       {"time_s", index / fps},
                    {"cut", view.cut},      {"continued", view.continued},
                    {"calibrated", fit.ok}, {"players", json::array()}};
        std::vector<preview::Player> players;
        if (!fit.ok) {
            record["reason"] = fit.failureReason;
        } else {
            ++solved;
            record["segment"] = segment;
            record["markings_explained"] = fit.markingsExplained;
            record["marking_error_px"] = fit.markingErrorPx;
            record["model_error_px"] = fit.meanErrorPx;
            record["image_to_pitch"] = fit.imageToPitch.matrix();
            const auto& p = fit.pose;
            record["camera"] = {{"xyz_m", {p.x, p.y, p.z}},
                                {"pan_tilt_roll_rad", {p.pan, p.tilt, p.roll}},
                                {"focal_px", p.focalPx},
                                {"principal_px", {p.principalX, p.principalY}}};
            const auto detections = detector.detect(frame);
            std::vector<Detection> candidates;
            std::vector<BBox> boxes;
            for (const auto& d : detections) {
                const auto& b = d.bbox;
                const auto foot = fit.imageToPitch.map({b.centerX(), b.y + b.height});
                if (!foot || !camera.pitch().containsPoint(*foot, 2)) continue;
                boxes.push_back(b);
                candidates.push_back(d);
            }
            record["detections"] = detections.size();
            record["candidates"] = candidates.size();
            tracker.update(candidates, estimator.estimateBatch(frame, boxes));
            for (const auto& t : tracker.getConfirmedTracklets()) {
                std::string why;
                auto pose = lifter.lift(t.lastPose, t.lastDetection.bbox, frame.cols, frame.rows, p,
                                        fit.imageToPitch, &why);
                if (!pose) {
                    record["rejections"].push_back(why);
                    continue;
                }
                const auto error =
                    lifter.reprojectionErrorPx(*pose, t.lastPose, frame.cols, frame.rows, p);
                // GroundLifter grounds the lowest confident joint. Reject
                // crouches or bad poses where that joint is not an ankle.
                const auto grounded = [&](int ankle) {
                    const auto& j = pose->joints[ankle];
                    return j.confidence >= 0.3f && std::abs(j.position.z) < 1e-4f;
                };
                if (!camera.pitch().containsPoint(pose->groundMetres) || !pose->fromFeet ||
                    !(grounded(15) || grounded(16)) ||
                    !error || *error > 6) {
                    record["rejections"].push_back(
                        "off pitch, unreliable feet or reprojection over 6 px");
                    continue;
                }
                PlayerPosition sample;
                sample.playerId = t.id;
                sample.timeSeconds = index / fps;
                sample.metres = pose->groundMetres;
                std::optional<float> speed;
                if (history.add(sample)) speed = history.speed(t.id);
                players.push_back({t.id, *pose, t.lastPose, speed, *error});
                record["players"].push_back(describe(players.back()));
            }

            // Keep the same subject while measured. No extrapolation through gaps.
            if (args.focus >= 0)
                focus = args.focus;
            else if (!players.empty() &&
                     std::none_of(players.begin(), players.end(),
                                  [focus](const auto& x) { return x.id == focus; })) {
                auto quality = [](const auto& x) {
                    float sum = 0;
                    for (const auto& j : x.body.joints)
                        sum += j.confidence;
                    return sum / x.body.rangeMetres;
                };
                focus = std::max_element(
                            players.begin(), players.end(),
                            [&](const auto& a, const auto& b) { return quality(a) < quality(b); })
                            ->id;
            }
            if (players.empty()) record["reason"] = "no reliable on-pitch poses";
        }
        const bool focused = std::any_of(players.begin(), players.end(),
                                         [focus](const auto& x) { return x.id == focus; });
        record["focus"] = focused ? json(focus) : json(nullptr);
        log << record.dump() << '\n';
        video.write(preview::render(frame, index, fps, view, camera.pitch(), players, focus));
        ++frames;
        populated += !players.empty();
        poses += static_cast<int>(players.size());
    }
    log.close();
    video.release();
    std::cout << frames << " frames, " << cuts << " cuts, " << solved << " calibrated, "
              << populated << " with poses, " << poses << " total lifts\n";
    if (!frames || (args.count && frames < args.count))
        throw std::runtime_error("Input ended before the requested frames were decoded");
    if (!poses) throw std::runtime_error("No accepted lifts. See frames.jsonl for refusals.");
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 1 || std::string(argv[1]) == "--help") {
        std::cout << "kinetica_preview VIDEO OUTPUT_DIR [--models DIR] [--start FRAME] "
                     "[--frames COUNT] [--focus LOCAL_ID]\n";
        return argc == 1 ? 2 : 0;
    }
    return run(parse(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "Preview failed: " << e.what() << '\n';
    return 1;
}
