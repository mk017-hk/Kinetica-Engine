// A measurement preview only. Identities are local to a continuous solve.
#include "PreviewRenderer.h"
#include "Kinetica/pitch/BodyMotion.h"
#include "Kinetica/pitch/BodyMotionLifter.h"
#include "Kinetica/pose/PlayerDetector.h"
#include "Kinetica/pose/PoseTracker.h"
#include "Kinetica/pose/SinglePoseEstimator.h"

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>

namespace {
using namespace hm;
using namespace hm::pitch;
using json = nlohmann::json;

struct Args {
    std::filesystem::path input, output, models = "models", motion, playerModel;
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
        else if (flag == "--motion")
            args.motion = value;
        else if (flag == "--player-model")
            args.playerModel = value;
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

json box(const BBox& b) { return {b.x, b.y, b.x + b.width, b.y + b.height}; }

/// Where each frame's time goes. Printed at the end of every run, so a slow
/// stage is visible and a speed-up can be measured rather than assumed.
struct StageTimes {
    using Clock = std::chrono::steady_clock;
    std::vector<std::pair<std::string, double>> totalsMs;   // in first-seen order

    static double since(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    void addMs(std::string_view stage, double ms) {
        for (auto& [name, total] : totalsMs)
            if (name == stage) {
                total += ms;
                return;
            }
        totalsMs.emplace_back(std::string(stage), ms);
    }
    void add(std::string_view stage, Clock::time_point start) { addMs(stage, since(start)); }

    /// Each stage's own time, then the real time per frame. Stages that run
    /// at the same time add up to more than the real time.
    std::string summary(int frames, double wallMs) const {
        if (frames <= 0) return {};
        char text[80];
        std::string out = "Time per frame:";
        for (const auto& [name, total] : totalsMs) {
            std::snprintf(text, sizeof text, " %s %.0f ms,", name.c_str(), total / frames);
            out += text;
        }
        std::snprintf(text, sizeof text, " in all %.0f ms (%.2f frames/s; some stages overlap)",
                      wallMs / frames, wallMs > 0 ? 1000.0 * frames / wallMs : 0.0);
        return out + text;
    }
};

/// A 32x18 grey thumbnail as hex, row by row. Tools that decode the video
/// again compare a run of these with their own decode, so a seek that lands on
/// a neighbouring frame is caught instead of silently pairing poses with the
/// wrong pixels. (Different video libraries convert colour slightly
/// differently, so the comparison allows for brightness and contrast.)
std::string fingerprint(const cv::Mat& frame) {
    constexpr int kWidth = 32, kHeight = 18;
    cv::Mat grey, small;
    cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);
    cv::resize(grey, small, {kWidth, kHeight}, 0, 0, cv::INTER_AREA);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x) {
            const auto v = small.at<unsigned char>(y, x);
            out += hex[v >> 4];
            out += hex[v & 15];
        }
    return out;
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

/// The followed player's 3D body (from tools/kinetica_gemx.py), placed on the
/// pitch, frame by frame.
struct Motion {
    BodyMotion source;
    PlacedMotion placed;
    std::map<int, std::size_t> byFrame;
    // How closely this run's calibration reproduces the cameras the body was
    // computed with. They come from the same code on the same frames, so any
    // real difference means the motion belongs to another run.
    double rotationDiff = 0, centreDiff = 0, focalDiff = 0;
    std::vector<double> shiftsPx;   // placed joints vs the model's own picture
};

double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(q * (v.size() - 1) + 0.5)];
}

/// A body-only motion: the pose alone, drawn over its own frames. Nothing is
/// detected, calibrated or placed here, so no pitch position or speed exists.
int runBodyOnly(const Args& args, const BodyMotion& motion, const preview::PlayerModel* model) {
    for (const char* name : {"HeadEnd", "LeftToeEnd", "RightToeEnd"})
        if (motion.jointIndex(name) < 0)
            throw std::runtime_error(std::string("The body motion has no ") + name + " joint");
    std::array<std::size_t, JOINT_COUNT> at{};
    for (int j = 0; j < JOINT_COUNT; ++j) {
        const int index = motion.jointIndex(bodyModelJointNames()[static_cast<std::size_t>(j)]);
        if (index < 0) throw std::runtime_error("The body motion lacks one of Kinetica's joints");
        at[static_cast<std::size_t>(j)] = static_cast<std::size_t>(index);
    }
    const int first = motion.frames.front().frame, last = motion.frames.back().frame;
    if (args.start || args.count || args.focus >= 0)
        throw std::runtime_error("A body-only motion plays its own frames; leave out --start, --frames and --focus");
    cv::VideoCapture input(args.input.string());
    if (!input.isOpened()) throw std::runtime_error("Could not open input video");
    const double fps = input.get(cv::CAP_PROP_FPS);
    if (std::abs(fps - motion.fps) > 1e-3 || static_cast<int>(input.get(cv::CAP_PROP_FRAME_WIDTH)) != motion.width ||
        static_cast<int>(input.get(cv::CAP_PROP_FRAME_HEIGHT)) != motion.height)
        throw std::runtime_error("The video's size or frame rate differs from the one the body motion was made from");
    if (first && (!input.set(cv::CAP_PROP_POS_FRAMES, first) || std::abs(input.get(cv::CAP_PROP_POS_FRAMES) - first) > 0.5))
        throw std::runtime_error("Video decoder did not reach the motion's first frame");
    std::filesystem::create_directories(args.output);
    const auto mp4 = args.output / "preview.mp4", measurements = args.output / "frames.jsonl";
    if (std::filesystem::exists(mp4) || std::filesystem::exists(measurements))
        throw std::runtime_error("Output already exists. Choose a fresh directory.");
    cv::VideoWriter video(mp4.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                          {preview::width, preview::height});
    if (!video.isOpened()) throw std::runtime_error("No MP4 video writer available");
    std::ofstream log;
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log.open(measurements);
    std::cout << "Body-only motion: frames " << first << "-" << last
              << ". No pitch camera, so no position, speed or foot-slide check.\n";
    const ShotCamera noCamera;
    const CameraFrame view{};
    cv::Mat frame;
    std::size_t next = 0;
    for (int index = first; index <= last; ++index) {
        if (!input.read(frame)) throw std::runtime_error("Input ended before the motion's last frame");
        const auto& source = motion.frames[next];
        if (source.frame != index) throw std::runtime_error("The body motion skips frame " + std::to_string(index));
        ++next;
        preview::MotionHero h;
        h.bodyOnly = true;
        h.standingHeight = motion.restStandingHeight;
        // x points away from the broadcast camera, so the 3D views look from its side.
        const auto body = [&](std::size_t i) {
            const auto& p = source.jointsUpright[i];
            return Vec3(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
        };
        const auto pixel = [&](std::size_t i) {
            const auto& p = source.jointsCamera[i];
            return cv::Point2d(source.camera.focalPx * p[0] / p[2] + source.camera.principalX,
                               source.camera.focalPx * p[1] / p[2] + source.camera.principalY);
        };
        json joints = json::array();
        for (int j = 0; j < JOINT_COUNT; ++j) {
            const auto js = static_cast<std::size_t>(j);
            h.body.joints[js] = body(at[js]);
            h.pixels[js] = pixel(at[js]);
            joints.push_back({h.body.joints[js].x, h.body.joints[js].y, h.body.joints[js].z});
        }
        const auto extra = [&](const char* name) { return static_cast<std::size_t>(motion.jointIndex(name)); };
        h.body.headTop = body(extra("HeadEnd"));
        h.body.leftToeEnd = body(extra("LeftToeEnd"));
        h.body.rightToeEnd = body(extra("RightToeEnd"));
        h.headTopPixel = pixel(extra("HeadEnd"));
        h.leftToePixel = pixel(extra("LeftToeEnd"));
        h.rightToePixel = pixel(extra("RightToeEnd"));
        const char* feet[4] = {"LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"};
        for (int k = 0; k < 4; ++k)
            for (std::size_t c = 0; c < motion.contactJoints.size(); ++c)
                if (motion.contactJoints[c] == feet[k] && source.contact[c] >= 0.5f) h.planted[static_cast<std::size_t>(k)] = true;
        log << json{{"frame", index}, {"time_s", index / fps}, {"calibrated", false}, {"body_only", true},
                    {"box_px", box(source.box)}, {"joints_body_m", joints}}.dump() << '\n';
        video.write(preview::render(frame, index, fps, view, noCamera.pitch(), {}, -1, &h, model));
    }
    std::cout << (last - first + 1) << " frames drawn, body only\n";
    return 0;
}

Motion loadMotion(const std::filesystem::path& path) {
    Motion m;
    std::string why;
    auto source = loadBodyMotion(path, &why);
    if (!source) throw std::runtime_error(why);
    if (source->bodyOnly) throw std::runtime_error("internal: body-only motion reached the pitch path");
    auto placed = BodyMotionLifter().place(*source, &why);
    if (!placed) throw std::runtime_error("Cannot place the body on the pitch: " + why);
    m.source = std::move(*source);
    m.placed = std::move(*placed);
    for (std::size_t i = 0; i < m.source.frames.size(); ++i) m.byFrame[m.source.frames[i].frame] = i;
    for (const char* name : {"HeadEnd", "LeftToeEnd", "RightToeEnd"})
        if (m.source.jointIndex(name) < 0)
            throw std::runtime_error(std::string("The body motion has no ") + name + " joint");
    return m;
}

/// Check this run's camera against the one the body was computed with.
void compareCamera(Motion& m, const BodyMotionFrame& f, const CalibrationResult& fit, int index) {
    if (f.camera.calibrated != fit.ok)
        throw std::runtime_error("Frame " + std::to_string(index) + " is " +
                                 (fit.ok ? "" : "not ") +
                                 "calibrated here but was the other way when the body motion was "
                                 "made. Use the frames.jsonl from the same video and range.");
    if (!fit.ok) return;
    const auto R = worldToCameraRotation(fit.pose);
    if (!R) throw std::runtime_error("Degenerate camera at frame " + std::to_string(index));
    for (int i = 0; i < 9; ++i)
        m.rotationDiff = std::max(m.rotationDiff, std::abs((*R)[i] - f.camera.worldToCamera[i]));
    const double c[3] = {fit.pose.x, fit.pose.y, fit.pose.z};
    for (int i = 0; i < 3; ++i) m.centreDiff = std::max(m.centreDiff, std::abs(c[i] - f.camera.centre[i]));
    m.focalDiff = std::max(m.focalDiff, std::abs(fit.pose.focalPx - f.camera.focalPx));
    if (m.rotationDiff > 1e-4 || m.centreDiff > 1e-3 || m.focalDiff > 0.05)
        throw std::runtime_error("The camera at frame " + std::to_string(index) +
                                 " differs from the one the body motion was made with.");
}

int run(const Args& args) {
#ifndef HM_HAS_ONNXRUNTIME
    throw std::runtime_error("MoveNet requires an ONNX Runtime build. Set ONNXRUNTIME_ROOT.");
#endif
    // Load the player model first, so a bad file stops the run before any work.
    std::unique_ptr<preview::PlayerModel> playerModel;
    if (!args.playerModel.empty()) {
        playerModel = std::make_unique<preview::PlayerModel>(args.playerModel.string());
        std::cout << "Player model: " << args.playerModel.string() << ", " << playerModel->triangleCount()
                  << " triangles, " << playerModel->height() << " m tall at rest\n";
    }
    if (!args.motion.empty()) {
        std::string why;
        const auto source = loadBodyMotion(args.motion, &why);
        if (!source) throw std::runtime_error(why);
        if (source->bodyOnly) return runBodyOnly(args, *source, playerModel.get());
    }
    pose::PlayerDetectorConfig dc;
    dc.modelPath = modelFile(args, "yolox_s_coco.onnx");
    dc.format = pose::DetectorFormat::YOLOX;
    dc.inputScale = 1;
    dc.swapRB = false;
    dc.letterbox = true;
    dc.confidenceThreshold = 0.35f;
    // 0 lets ONNX Runtime use one thread per CPU core. On the registered match
    // this gives bit-identical measurements to a single thread, 2x faster.
    dc.intraOpThreads = 0;
    pose::SinglePoseEstimatorConfig pc;
    pc.modelPath = modelFile(args, "movenet_thunder.onnx");
    pc.bboxPadding = 0.125f;
    pc.intraOpThreads = 0;
    pose::PlayerDetector detector(dc);
    pose::SinglePoseEstimator estimator(pc);
    if (!detector.initialize() || !estimator.initialize())
        throw std::runtime_error(
            "Could not initialise the registered models. Verify their checksums.");

    std::optional<Motion> motion;
    Args range = args;
    if (!args.motion.empty()) {
        motion = loadMotion(args.motion);
        const int first = motion->source.frames.front().frame, last = motion->source.frames.back().frame;
        if (!args.start && !args.count) {
            range.start = first;
            range.count = last - first + 1;
        }
        if (first < range.start || (range.count && last >= range.start + range.count))
            throw std::runtime_error("The body motion covers frames " + std::to_string(first) + "-" +
                                     std::to_string(last) + ", outside the requested range");
        std::cout << "Body motion: " << motion->placed.placedFrames << " of "
                  << motion->source.frames.size() << " frames on the pitch, "
                  << motion->placed.contactFrames << " fixed by a planted foot; player "
                  << motion->placed.standingHeight << " m tall (model's body x "
                  << motion->placed.bodyScale << ")\n";
    }

    cv::VideoCapture input(args.input.string());
    if (!input.isOpened()) throw std::runtime_error("Could not open input video");
    const double fps = input.get(cv::CAP_PROP_FPS);
    if (!(fps > 0 && std::isfinite(fps))) throw std::runtime_error("No valid video frame rate");
    if (range.start && !input.set(cv::CAP_PROP_POS_FRAMES, range.start))
        throw std::runtime_error("Could not seek to requested frame");

    if (range.start && std::abs(input.get(cv::CAP_PROP_POS_FRAMES) - range.start) > 0.5)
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
    StageTimes times, drawTimes;   // drawTimes is written only by the drawing task
    const auto started = StageTimes::Clock::now();
    const auto readFrame = [&] {
        const auto t0 = StageTimes::Clock::now();
        const bool ok = input.read(frame);
        times.add("read", t0);
        return ok;
    };
    const PitchModel& pitchModel = camera.pitch();
    // The previous frame's drawing and encoding, which run in the background
    // while the next frame is measured. One at a time, so frames stay in order.
    std::future<void> drawing;
    while ((!range.count || frames < range.count) && readFrame()) {
        const int index = range.start + frames;
        auto t0 = StageTimes::Clock::now();
        const auto view = camera.update(frame);
        times.add("camera", t0);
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
        // The decoder's own timestamp for the frame it returned. Another tool
        // that seeks to `frame` must land on this same timestamp.
        record["pts_ms"] = input.get(cv::CAP_PROP_POS_MSEC);
        record["fingerprint"] = fingerprint(frame);
        // Every person box, calibrated or not: a stage that follows one player
        // needs the box on every frame, even where the camera is unknown.
        t0 = StageTimes::Clock::now();
        const auto detections = detector.detect(frame);
        times.add("people", t0);
        record["people_px"] = json::array();
        for (const auto& d : detections) {
            auto b = box(d.bbox);
            b.push_back(d.confidence);
            record["people_px"].push_back(b);
        }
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
            if (const auto R = worldToCameraRotation(p))
                record["camera"]["world_to_camera"] = *R;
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
            t0 = StageTimes::Clock::now();
            const auto estimated = estimator.estimateBatch(frame, boxes);
            times.add("joints", t0);
            t0 = StageTimes::Clock::now();
            tracker.update(candidates, estimated);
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
                record["players"].back()["box_px"] = box(t.lastDetection.bbox);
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
            times.add("place", t0);
            if (players.empty()) record["reason"] = "no reliable on-pitch poses";
        }
        const bool focused = std::any_of(players.begin(), players.end(),
                                         [focus](const auto& x) { return x.id == focus; });
        record["focus"] = focused ? json(focus) : json(nullptr);

        std::optional<preview::MotionHero> hero;
        if (motion && motion->byFrame.count(index)) {
            const std::size_t at = motion->byFrame.at(index);
            const auto& source = motion->source.frames[at];
            const auto& placed = motion->placed.frames[at];
            compareCamera(*motion, source, fit, index);
            json m{{"placed", placed.placed}, {"box_px", box(source.box)}};
            if (const auto joints = kineticaJoints(motion->source, placed)) {
                preview::MotionHero h;
                const auto& hips = (*joints)[0];
                h.ground = Vec2(hips.x, hips.y);
                const auto local = [&](const Vec3& v) { return Vec3(v.x - hips.x, v.y - hips.y, v.z); };
                const auto pixel = [&](const Vec3& v) {
                    const auto p = projectThrough(source.camera, {v.x, v.y, v.z});
                    if (!p) throw std::runtime_error("A joint is behind the camera at frame " + std::to_string(index));
                    return cv::Point2d(p->x, p->y);
                };
                const auto extra = [&](const char* name) {
                    return placed.joints[static_cast<std::size_t>(motion->source.jointIndex(name))];
                };
                for (int j = 0; j < JOINT_COUNT; ++j) {
                    h.body.joints[j] = local((*joints)[j]);
                    h.pixels[j] = pixel((*joints)[j]);
                }
                h.body.headTop = local(extra("HeadEnd"));
                h.body.leftToeEnd = local(extra("LeftToeEnd"));
                h.body.rightToeEnd = local(extra("RightToeEnd"));
                h.headTopPixel = pixel(extra("HeadEnd"));
                h.leftToePixel = pixel(extra("LeftToeEnd"));
                h.rightToePixel = pixel(extra("RightToeEnd"));
                h.standingHeight = motion->placed.standingHeight;
                h.depthFromContact = placed.depthFromContact;
                const char* feet[4] = {"LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"};
                json planted = json::array();
                for (int k = 0; k < 4; ++k)
                    for (std::size_t c = 0; c < motion->source.contactJoints.size(); ++c)
                        if (motion->source.contactJoints[c] == feet[k] && placed.contact[c] >= 0.5f) {
                            h.planted[k] = true;
                            planted.push_back(feet[k]);
                        }
                if (at > 0 && motion->placed.frames[at - 1].placed &&
                    motion->placed.frames[at - 1].frame == index - 1) {
                    const auto& before = motion->placed.frames[at - 1].joints[static_cast<std::size_t>(
                        motion->source.jointIndex("Hips"))];
                    h.speed = static_cast<float>(std::hypot(hips.x - before.x, hips.y - before.y) * fps);
                }
                // How far each placed joint moved in the picture from where the
                // body model drew it: the cost of fixing its size and distance.
                double shift = 0;
                for (int j = 0; j < JOINT_COUNT; ++j) {
                    const auto& q = source.jointsCamera[static_cast<std::size_t>(
                        motion->source.jointIndex(bodyModelJointNames()[j]))];
                    const double u = source.camera.focalPx * q[0] / q[2] + source.camera.principalX;
                    const double v = source.camera.focalPx * q[1] / q[2] + source.camera.principalY;
                    shift = std::max(shift, std::hypot(h.pixels[j].x - u, h.pixels[j].y - v));
                }
                motion->shiftsPx.push_back(shift);
                m["hips_m"] = {hips.x, hips.y, hips.z};
                m["standing_height_m"] = h.standingHeight;
                m["depth_correction"] = placed.depthCorrection;
                m["depth_from_contact"] = placed.depthFromContact;
                m["planted"] = planted;
                m["speed_m_s"] = h.speed ? json(*h.speed) : json(nullptr);
                m["max_shift_from_model_px"] = shift;
                json skeleton = json::array();
                for (const auto& v : *joints) skeleton.push_back({v.x, v.y, v.z});
                m["kinetica22_xyz_m"] = skeleton;
                hero = h;
                // The followed player is drawn from the 3D body; leave out the
                // same player's 2D-only lift so it is not drawn twice.
                const BBox followed = source.box;
                std::erase_if(players, [&](const preview::Player& p) {
                    for (auto& r : record["players"])
                        if (r["id"] == p.id) {
                            const auto& b = r["box_px"];
                            const BBox local{b[0], b[1], b[2].get<float>() - b[0].get<float>(),
                                             b[3].get<float>() - b[1].get<float>()};
                            if (local.iou(followed) > 0.3f) {
                                r["followed"] = true;
                                return true;
                            }
                        }
                    return false;
                });
            }
            record["motion"] = m;
        }
        log << record.dump() << '\n';
        // Drawing and encoding need nothing from the next frame, so they run in
        // the background while it is measured. The task gets its own copies.
        if (drawing.valid()) drawing.get();
        drawing = std::async(std::launch::async, [&video, &drawTimes, &pitchModel, fps, index,
                                                  image = frame.clone(), view, players, focus,
                                                  hero, model = playerModel.get()] {
            auto start = StageTimes::Clock::now();
            const cv::Mat canvas = preview::render(image, index, fps, view, pitchModel, players,
                                                   focus, hero ? &*hero : nullptr, model);
            drawTimes.add("draw", start);
            start = StageTimes::Clock::now();
            video.write(canvas);
            drawTimes.add("encode", start);
        });
        ++frames;
        populated += !players.empty();
        poses += static_cast<int>(players.size());
    }
    if (drawing.valid()) drawing.get();
    log.close();
    video.release();
    for (const auto& [name, total] : drawTimes.totalsMs) times.addMs(name, total);
    std::cout << frames << " frames, " << cuts << " cuts, " << solved << " calibrated, "
              << populated << " with poses, " << poses << " total lifts\n"
              << times.summary(frames, StageTimes::since(started)) << '\n';
    if (motion) {
        const auto& slide = motion->placed.plantedSlideSpeeds;
        std::cout << "Body motion: cameras agree with the motion's to " << motion->rotationDiff
                  << " (rotation), " << motion->centreDiff << " m, " << motion->focalDiff
                  << " px focal\n"
                  << "  placed joints vs the model's own picture: median "
                  << quantile(motion->shiftsPx, 0.5) << " px, worst " << quantile(motion->shiftsPx, 1.0)
                  << " px (largest joint per frame)\n"
                  << "  planted-foot slide: median " << quantile(slide, 0.5) << " m/s, p95 "
                  << quantile(slide, 0.95) << " m/s over " << slide.size() << " samples\n";
    }
    if (!frames || (range.count && frames < range.count))
        throw std::runtime_error("Input ended before the requested frames were decoded");
    if (!poses) throw std::runtime_error("No accepted lifts. See frames.jsonl for refusals.");
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 1 || std::string(argv[1]) == "--help") {
        std::cout << "kinetica_preview VIDEO OUTPUT_DIR [--models DIR] [--start FRAME] "
                     "[--frames COUNT] [--focus LOCAL_ID] [--motion MOTION_JSON]\n"
                     "                 [--player-model RIGGED_GLB]   (from tools/rig_player_model.py)\n";
        return argc == 1 ? 2 : 0;
    }
    return run(parse(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "Preview failed: " << e.what() << '\n';
    return 1;
}
