// A measurement preview only. Identities are local to a continuous solve.
#include "PreviewRenderer.h"
#include "HandFit.h"
#include "Kinetica/signal/MotionSmoother.h"
#include "Kinetica/export/GltfAnimation.h"
#include "Kinetica/pitch/BodyMotion.h"
#include "Kinetica/pitch/BodyMotionLifter.h"
#include "Kinetica/pose/PlayerDetector.h"
#include "Kinetica/pose/PoseTracker.h"
#include "Kinetica/pose/SinglePoseEstimator.h"
#include "Kinetica/skeleton/BodySolver.h"
#include "Kinetica/motion/FootPlanting.h"
#include "Kinetica/motion/Grounding.h"
#include "Kinetica/skeleton/NativePose.h"

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <map>
#include <future>
#include <thread>
#include <chrono>
#include <memory>
#include <stdexcept>

namespace {
using namespace hm;
using namespace hm::pitch;
using json = nlohmann::json;

struct Args {
    std::filesystem::path input, output, models = "models", motion, reuse, playerModel;
    std::filesystem::path ball;   ///< --ball FILE: ball and cones from tools/kinetica_ball.py
    preview::RigMode rig = preview::RigMode::Constrained;
    preview::Skinning skinning = preview::Skinning::DualQuaternion;  ///< --skinning dq|linear
    int start = 0, count = 0, focus = -1;
    int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 8);
    bool render = true, requireCuda = false, useGrass = true, bodyInput = false;
    bool nativePose = false;   ///< --pose native: play GEM-X's own rotations
    bool meshViews = false;    ///< --mesh-views on: the posed character from four sides
    bool handImage = true;
    bool solve = false;        ///< --solve on: whole-body constraints on the native pose (C5)
    bool plant = false;        ///< --plant on: hold planted boots where they land (C6)
    bool smooth = false;       ///< --smooth on: take the shake out of the finished motion (C7)
    bool ground = false;       ///< --ground on: keep a body-only player on the floor unless a real jump lifts them
    std::filesystem::path exportGlb;   ///< --export FILE.glb: the player model with this clip as a game animation
    bool exportMotion = false;         ///< --export-root motion: the root joint carries the travel; in-place otherwise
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
        if (flag == "--device" && (value == "auto" || value == "cuda"))
            args.requireCuda = value == "cuda";
        else if (flag == "--measure" && value == "body")
            args.bodyInput = true;
        else if (flag == "--video" && (value == "on" || value == "off"))
            args.render = value == "on";
        else if (flag == "--camera" && (value == "grass" || value == "lines"))
            args.useGrass = value == "grass";
        else if (flag == "--models")
            args.models = value;
        else if (flag == "--reuse")
            args.reuse = value;
        else if (flag == "--motion")
            args.motion = value;
        else if (flag == "--skinning" && (value == "linear" || value == "dq"))
            args.skinning = value == "dq" ? preview::Skinning::DualQuaternion : preview::Skinning::Linear;
        else if (flag == "--rig" && (value == "c1" || value == "c2"))
            args.rig = value == "c1" ? preview::RigMode::Fixed : preview::RigMode::Constrained;
        else if (flag == "--pose" && (value == "native" || value == "positions"))
            args.nativePose = value == "native";
        else if (flag == "--player-model")
            args.playerModel = value;
        else if (flag == "--ball")
            args.ball = value;
        else if (flag == "--hand-image" && (value=="on" || value=="off"))
            args.handImage=value=="on";
        else if (flag == "--mesh-views" && (value == "on" || value == "off"))
            args.meshViews = value == "on";
        else if (flag == "--solve" && (value == "on" || value == "off"))
            args.solve = value == "on";
        else if (flag == "--plant" && (value == "on" || value == "off"))
            args.plant = value == "on";
        else if (flag == "--smooth" && (value == "on" || value == "off"))
            args.smooth = value == "on";
        else if (flag == "--ground" && (value == "on" || value == "off"))
            args.ground = value == "on";
        else if (flag == "--export")
            args.exportGlb = value;
        else if (flag == "--export-root" && (value == "in-place" || value == "motion"))
            args.exportMotion = value == "motion";
        else {
            size_t n;
            int number = std::stoi(value, &n);
            if (number < 0 || n != value.size())
                throw std::invalid_argument("Bad value for " + flag);
            if (flag == "--workers" && number > 0 && number <= 32)
                args.workers = number;
            else if (flag == "--start")
                args.start = number;
            else if (flag == "--frames" && number > 0)
                args.count = number;
            else if (flag == "--focus")
                args.focus = number;
            else
                throw std::invalid_argument("Invalid option or value for " + flag);
        }
    }
    if (args.bodyInput && (args.render || !args.motion.empty() || !args.reuse.empty()))
        throw std::invalid_argument("--measure body needs --video off and a fresh detection pass");
    if (args.solve && (!args.nativePose || args.playerModel.empty()))
        throw std::invalid_argument("--solve on works on native rotations on the player: add --pose native and --player-model");
    if (args.plant && !args.solve)
        throw std::invalid_argument("--plant on holds the boots through the whole-body solve: add --solve on");
    if (args.ground && (!args.nativePose || args.playerModel.empty()))
        throw std::invalid_argument("--ground on corrects native rotations on the player: add --pose native and --player-model");
    if (args.smooth && !args.solve)
        throw std::invalid_argument("--smooth on smooths the whole-body solve: add --solve on");
    if (!args.exportGlb.empty() && !args.plant)
        throw std::invalid_argument("--export needs the floor the planted boots give: add --solve on --plant on "
                                    "(and --smooth on for clean motion)");
    if (!args.exportGlb.empty() && args.exportGlb.extension() != ".glb")
        throw std::invalid_argument("--export writes a binary glTF: give a file name ending in .glb");
    if (!args.exportGlb.empty() && std::filesystem::exists(args.exportGlb))
        throw std::invalid_argument("--export file already exists. Choose a new name.");
    if (!args.ball.empty() && (args.motion.empty() || args.playerModel.empty() || !args.nativePose))
        throw std::invalid_argument("--ball places the ball beside the player model: add --motion, --pose native and --player-model");
    return args;
}

std::string modelFile(const Args& args, const char* file) {
    auto path = args.models / file;
    if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("Missing " + path.string() + ". Run tools/download_models.py");
    return path.string();
}

json box(const BBox& b) { return {b.x, b.y, b.x + b.width, b.y + b.height}; }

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
    json pixels = json::array();
    for (const auto& j : player.pixels)
        pixels.push_back({j.position.x, j.position.y, j.confidence});
    return {{"id", player.id},
            {"coco17_xy_score", pixels},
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
    json document;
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
void logPosed(const preview::MotionHero& h, const std::string& rig, json& record, int frame,
              hm::skeleton::QuaternionTrack& signs) {
    record["rig"] = rig;
    record["rig_stretch"] = {{"median", h.posed->stretch[0]}, {"p95", h.posed->stretch[1]}, {"max", h.posed->stretch[2]},
                             {"worst_joint", h.posed->stretchJoint >= 0 ? JOINT_NAMES[h.posed->stretchJoint] : ""}};
    record["rig_edge_ratio"] = {{"min", h.posed->edgeRatio[0]}, {"max", h.posed->edgeRatio[1]}};
    if (h.posed->beforeFit) {
        const auto& raw = *h.posed->beforeFit;
        record["rig_stretch_before_fit"] = {{"median", raw[0]}, {"p95", raw[1]}, {"max", raw[2]}};
    }
    record["rig_thickness"] = {{"median", h.posed->thickness[0]}, {"p5", h.posed->thickness[1]}, {"min", h.posed->thickness[2]}};
    record["rig_skinning"] = h.posed->skinning == preview::Skinning::DualQuaternion ? "dq" : "linear";
    auto& joints = record["rig_local_m"] = json::array();
    for (const auto& p : h.posed->joints) joints.push_back({p[0], p[1], p[2]});
    // Each bone's rotation from the model's rest axes, {w, x, y, z}, so the
    // rig's estimated twist can be compared with native rotations. Signs
    // agree with the previous frame so interpolating them never spins.
    std::vector<Eigen::Quaterniond> quaternions;
    for (const auto& r : h.posed->rotations) {
        Eigen::Matrix3d m;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) m(a, b) = r(a, b);
        quaternions.push_back(Eigen::Quaterniond(m).normalized());
    }
    auto& rotations = record["rig_rotations_wxyz"] = json::array();
    for (const auto& q : signs.next(frame, std::move(quaternions))) {
        const auto w = hm::skeleton::toWxyz(q);
        rotations.push_back({w[0], w[1], w[2], w[3]});
    }
}

void posePlayer(preview::MotionHero& h, const preview::PlayerModel& model, json& record,
                int frame, hm::skeleton::QuaternionTrack& signs) {
    h.posed = model.pose(preview::poseTargets(h.body));
    logPosed(h, model.mode() == preview::RigMode::Fixed ? "c1" : "c2", record, frame, signs);
}

/// GEM-X's own rotations played on SOMA's skeleton, checked against the
/// joints the file saved, and turned into the same upright axes.
struct NativePlayback {
    hm::skeleton::NativeRest rest;
    std::vector<std::vector<Eigen::Quaterniond>> local;     ///< [frame][public joint], signs continuous
    std::vector<std::vector<Eigen::Vector3d>> camera;       ///< [frame][public joint], camera metres
    std::vector<std::vector<Eigen::Matrix3d>> cameraRotation;
    std::vector<std::vector<Eigen::Vector3d>> upright;      ///< [frame][public joint]
    std::vector<std::vector<Eigen::Matrix3d>> uprightRotation;
    std::vector<std::vector<Eigen::Quaterniond>> uprightQuaternion;   ///< signs continuous
    std::vector<Eigen::Matrix3d> levelling;                 ///< [frame] camera -> upright axes
    std::vector<double> checkMm;                            ///< worst joint vs joints_cam_m
    std::vector<double> levellingMm;                        ///< worst residual of the levelling
    std::size_t signFlips = 0;
    bool levellingRecovered = false;                        ///< older file: fitted, not saved
    /// Bones that get a twist mark, with the local axis drawn across them.
    std::vector<std::pair<int, int>> marks;                 ///< public joint, axis column
};

/// With `level` (body-only clips), also turn the pose upright with the saved
/// levelling. Calibrated clips go onto the pitch with the camera instead.
NativePlayback nativePlayback(const BodyMotion& motion, bool level = true) {
    if (!motion.hasNative)
        throw std::runtime_error("--pose native needs GEM-X's native rotations, which this motion file lacks. "
                                 "Regenerate it with tools/kinetica_gemx.py, or play it with --pose positions");
    if (!motion.somaRest)
        throw std::runtime_error("--pose native needs SOMA's rest skeleton (soma_rest), which files written "
                                 "before it was saved lack. Regenerate with tools/kinetica_gemx.py");
    NativePlayback n;
    const auto& r = *motion.somaRest;
    n.rest.parents = r.parents;
    for (std::size_t j = 0; j < r.parents.size(); ++j) {
        Eigen::Matrix3d o;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) o(a, b) = r.orient[j][static_cast<std::size_t>(a * 3 + b)];
        n.rest.orient.push_back(o);
        n.rest.offsets.emplace_back(r.offsets[j][0], r.offsets[j][1], r.offsets[j][2]);
    }
    if (const auto why = n.rest.problem(); !why.empty()) throw std::runtime_error("Native skeleton: " + why);
    for (const auto& f : motion.frames) {
        const auto& s = *f.native;
        n.local.push_back(hm::skeleton::nativeLocalRotations(n.rest, s.globalOrient, s.bodyPose.data(), s.bodyPose.size()));
    }
    n.signFlips = hm::skeleton::keepQuaternionSignsContinuous(n.local);
    for (std::size_t t = 0; t < motion.frames.size(); ++t) {
        const auto& f = motion.frames[t];
        const auto& s = *f.native;
        const auto world = hm::skeleton::forwardKinematics(n.rest, n.local[t], {s.transl[0], s.transl[1], s.transl[2]});
        double worst = 0;
        std::vector<Eigen::Vector3d> camera, saved, upright;
        for (std::size_t j = 0; j < f.jointsCamera.size(); ++j) {
            const auto& q = f.jointsCamera[j];
            camera.push_back(world[j + 1].translation());
            saved.emplace_back(q[0], q[1], q[2]);
            worst = std::max(worst, (camera.back() - saved.back()).norm());
            if (!level) continue;
            if (j >= f.jointsUpright.size()) throw std::runtime_error("A body-only frame lacks its upright joints");
            const auto& u = f.jointsUpright[j];
            upright.emplace_back(u[0], u[1], u[2]);
        }
        if (!(worst <= 1e-3))
            throw std::runtime_error("Native rotations disagree with the saved joints by " + std::to_string(worst * 1000) +
                                     " mm at frame " + std::to_string(f.frame) + " (limit 1 mm)");
        n.checkMm.push_back(worst * 1000);
        std::vector<Eigen::Vector3d> cameraPositions;
        std::vector<Eigen::Matrix3d> cameraRotations;
        for (const auto& w : world) {
            cameraPositions.push_back(w.translation());
            cameraRotations.push_back(w.linear());
        }
        n.camera.push_back(std::move(cameraPositions));
        n.cameraRotation.push_back(std::move(cameraRotations));
        if (!level) continue;
        Eigen::Matrix3d levelling;
        Eigen::Vector3d offset;
        if (f.uprightFromCamera) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) levelling(a, b) = f.uprightFromCamera->rotation[static_cast<std::size_t>(a * 3 + b)];
                offset[a] = f.uprightFromCamera->offset[static_cast<std::size_t>(a)];
            }
        } else {
            // Older files: recover the levelling as the rigid motion between
            // the two saved copies of the same joints, and check it.
            const auto fit = hm::skeleton::fitRigid(saved, upright);
            if (!fit) throw std::runtime_error("Cannot recover the levelling at frame " + std::to_string(f.frame));
            levelling = fit->rotation;
            offset = fit->translation;
            n.levellingRecovered = true;
        }
        double residual = 0;
        for (std::size_t j = 0; j < saved.size(); ++j)
            residual = std::max(residual, (levelling * saved[j] + offset - upright[j]).norm());
        if (!(residual <= 1e-3))
            throw std::runtime_error("The levelling does not match the upright joints at frame " + std::to_string(f.frame) +
                                     " (" + std::to_string(residual * 1000) + " mm)");
        n.levellingMm.push_back(residual * 1000);
        n.levelling.push_back(levelling);
        std::vector<Eigen::Vector3d> up(world.size());
        std::vector<Eigen::Matrix3d> rot(world.size());
        for (std::size_t j = 0; j < world.size(); ++j) {
            up[j] = levelling * world[j].translation() + offset;
            rot[j] = levelling * world[j].linear();
        }
        std::vector<Eigen::Quaterniond> quaternions;
        for (const auto& r : rot) quaternions.push_back(Eigen::Quaterniond(r).normalized());
        n.upright.push_back(std::move(up));
        n.uprightRotation.push_back(std::move(rot));
        n.uprightQuaternion.push_back(std::move(quaternions));
    }
    // Converting each matrix on its own picks either sign; make them agree.
    n.signFlips += hm::skeleton::keepQuaternionSignsContinuous(n.uprightQuaternion);
    // Mark the axis most across each bone at rest, so the mark shows twist.
    const auto& names = somaJointNames();
    const auto publicOf = [&](const char* name) {
        for (std::size_t i = 0; i < names.size(); ++i)
            if (names[i] == name) return static_cast<int>(i) + 1;
        throw std::runtime_error(std::string("SOMA has no ") + name);
    };
    const std::pair<const char*, const char*> bones[] = {
        {"LeftArm", "LeftForeArm"}, {"RightArm", "RightForeArm"}, {"LeftForeArm", "LeftHand"},
        {"RightForeArm", "RightHand"}, {"LeftShin", "LeftFoot"}, {"RightShin", "RightFoot"},
        {"LeftFoot", "LeftToeBase"}, {"RightFoot", "RightToeBase"}, {"Head", "HeadEnd"}};
    for (const auto& [joint, child] : bones) {
        const Eigen::Vector3d along = n.rest.offsets[static_cast<std::size_t>(publicOf(child))].cwiseAbs();
        int column = 0;
        along.minCoeff(&column);
        n.marks.emplace_back(publicOf(joint), column);
    }
    return n;
}

/// GEM-X's rotations moved onto the player model's own skeleton (C4):
/// each Kinetica joint follows the SOMA joint the body lifter reads it from,
/// with rest bones lined up by what they aim at.
hm::skeleton::RotationTransfer nativeTransfer(const NativePlayback& n, const preview::PlayerModel& model) {
    std::vector<std::string> names{"Root"};
    names.insert(names.end(), somaJointNames().begin(), somaJointNames().end());
    auto source = hm::skeleton::nativeRigProfile(n.rest, names);
    auto target = model.rigProfile();
    std::map<std::string, std::string> sourceOf{{"HeadTop", "HeadEnd"},
                                                {"LeftHandEnd", "LeftHandMiddle1"},
                                                {"RightHandEnd", "RightHandMiddle1"},
                                                {"LeftToeEnd", "LeftToeEnd"},
                                                {"RightToeEnd", "RightToeEnd"}};
    for (int j = 0; j < JOINT_COUNT; ++j) sourceOf[JOINT_NAMES[j]] = bodyModelJointNames()[static_cast<std::size_t>(j)];
    const auto sourceIndex = [&](const std::string& targetName) {
        const int s = source.index(sourceOf.at(targetName));
        if (s < 0) throw std::runtime_error("SOMA has no joint for " + targetName);
        return s;
    };
    std::vector<hm::skeleton::JointLink> links(target.names.size());
    for (std::size_t j = 0; j < target.names.size(); ++j) {
        if (j >= JOINT_COUNT) {
            const auto& name = target.names[j];
            if (name.ends_with("Twist")) continue; // assigned after the wrist limit
            auto sourceName = name;
            if (name.find("Thumb") == std::string::npos) ++sourceName.back();
            links[j].source = source.index(sourceName);
            if (links[j].source < 0) throw std::runtime_error("Missing SOMA finger " + sourceName);
            links[j].sourceAimJoint = links[j].source + 1;
            continue;
        }
        links[j].source = sourceIndex(target.names[j]);
        // Aim each bone at the SOMA joint its own aim follows, so a bone that
        // spans SOMA's extra joints (one neck for SOMA's two) still points there.
        if (!target.aimNames[j].empty()) links[j].sourceAimJoint = sourceIndex(target.aimNames[j]);
    }
    return hm::skeleton::RotationTransfer(std::move(source), std::move(target), std::move(links));
}

/// Native rotations on the pitch (calibrated clips). The body lifter places
/// each joint at centre + depth * hips ray + size * (ray - hips ray), where
/// ray is the joint turned from camera into pitch axes, so every bone turns
/// by the same camera-to-pitch rotation and keeps its direction. Positions
/// rebuilt that way must match the placed joints to 1 mm.
struct PitchNative {
    NativePlayback playback;
    hm::skeleton::RotationTransfer transfer;
    std::vector<std::vector<Eigen::Vector3d>> position;   ///< [motion frame][public joint], pitch m; empty if unplaced
    std::vector<std::vector<Eigen::Matrix3d>> rotation;   ///< [motion frame][public joint], pitch axes
    std::vector<Eigen::Matrix3d> toPitch;                 ///< [motion frame] camera -> pitch axes
    std::vector<double> placedMm;                         ///< worst rebuilt joint vs placed, per frame (-1 unplaced)
    double worstSavedMm = 0, worstPlacedMm = 0;
    int placedFrames = 0;
};

PitchNative pitchNative(const Motion& motion, const preview::PlayerModel& model) {
    auto playback = nativePlayback(motion.source, false);
    auto transfer = nativeTransfer(playback, model);
    PitchNative n{std::move(playback), std::move(transfer), {}, {}, {}, {}, 0, 0, 0};
    n.worstSavedMm = *std::max_element(n.playback.checkMm.begin(), n.playback.checkMm.end());
    const int hips = motion.source.jointIndex("Hips");
    if (hips < 0) throw std::runtime_error("The body motion has no Hips joint");
    const auto h = static_cast<std::size_t>(hips) + 1;   // public index: virtual Root first
    const double size = motion.placed.bodyScale;
    for (std::size_t t = 0; t < motion.source.frames.size(); ++t) {
        const auto& f = motion.source.frames[t];
        const auto& placed = motion.placed.frames.at(t);
        n.position.emplace_back();
        n.rotation.emplace_back();
        n.placedMm.push_back(-1);
        n.toPitch.push_back(Eigen::Matrix3d::Identity());
        if (!placed.placed) continue;
        Eigen::Matrix3d toPitch;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) toPitch(b, a) = f.camera.worldToCamera[static_cast<std::size_t>(a * 3 + b)];
        n.toPitch.back() = toPitch;
        const auto& cam = n.playback.camera[t];
        const auto& ph = placed.joints.at(static_cast<std::size_t>(hips));
        const Eigen::Vector3d hipsPitch(ph.x, ph.y, ph.z);
        double worst = 0;
        for (std::size_t j = 0; j < cam.size(); ++j) {
            const Eigen::Vector3d p = hipsPitch + size * (toPitch * (cam[j] - cam[h]));
            if (j > 0) {
                const auto& q = placed.joints.at(j - 1);
                worst = std::max(worst, (p - Eigen::Vector3d(q.x, q.y, q.z)).norm());
            }
            n.position[t].push_back(p);
            n.rotation[t].push_back(toPitch * n.playback.cameraRotation[t][j]);
        }
        if (!(worst <= 1e-3))
            throw std::runtime_error("Native rotations do not match the placed joints at frame " + std::to_string(f.frame) +
                                     " (" + std::to_string(worst * 1000) + " mm, limit 1 mm)");
        n.placedMm[t] = worst * 1000;
        n.worstPlacedMm = std::max(n.worstPlacedMm, worst * 1000);
        ++n.placedFrames;
    }
    return n;
}

/// Whole-body constraints on the native pose (C5), frame by frame. The
/// targets are GEM-X's own joints scaled about the ground below the hips to
/// the character's size, the same way C4 places the hips; the picture
/// points are the 2D keypoints GEM-X itself was fitted to (so an error
/// against them is model self-fit, not an independent check).
struct BodyFit {
    hm::skeleton::BodySolver solver;
    std::array<std::size_t, JOINT_COUNT> soma{};   ///< SOMA joint index of each Kinetica joint
    std::optional<int> lastFrame;
    std::vector<Eigen::Vector3d> lastTurns;
    Eigen::Vector3d lastShift = Eigen::Vector3d::Zero();
    void reset() { lastFrame.reset(); }
};

BodyFit bodyFit(const BodyMotion& motion, const preview::PlayerModel& model) {
    auto rig = model.rigProfile(false);
    auto limits = hm::skeleton::defaultLimits(rig);
    BodyFit fit{hm::skeleton::BodySolver(rig, std::move(limits), hm::skeleton::defaultSettings(rig)), {}, {}, {}, {}};
    for (int j = 0; j < JOINT_COUNT; ++j) {
        const int s = motion.jointIndex(bodyModelJointNames()[static_cast<std::size_t>(j)]);
        if (s < 0) throw std::runtime_error("The body motion lacks one of Kinetica's joints");
        fit.soma[static_cast<std::size_t>(j)] = static_cast<std::size_t>(s);
    }
    return fit;
}

/// `world` and `hips`: the C4 pose in the solver's axes. `camera`: GEM-X's
/// joints in camera metres (public order, virtual Root first). `toCamera`
/// turns the solver's axes into camera axes; `ratio` is the character's
/// size over GEM-X's.
struct BodySolve {
    hm::skeleton::SolveInput input;
    hm::skeleton::SolveResult result;
};

BodySolve solveBody(BodyFit& fit, int frame, const std::vector<Eigen::Matrix3d>& world,
                                    const Eigen::Vector3d& hips, const std::vector<Eigen::Vector3d>& camera,
                                    const Eigen::Matrix3d& toCamera, double ratio, const BodyMotionFrame& f,
                                    const std::vector<hm::skeleton::PointTarget>& points = {}) {
    hm::skeleton::SolveInput in;
    in.world.assign(world.begin(),world.begin()+JOINT_COUNT);
    in.root = hips;
    in.targets.resize(JOINT_COUNT);
    in.observations.resize(JOINT_COUNT);
    const Eigen::Vector3d& cameraHips = camera[1];
    for (int j = 0; j < JOINT_COUNT; ++j) {
        const auto s = fit.soma[static_cast<std::size_t>(j)];
        in.targets[static_cast<std::size_t>(j)] = hips + ratio * (toCamera.transpose() * (camera[s + 1] - cameraHips));
        if (f.native && s < f.native->observationsPx.size()) {
            const auto& o = f.native->observationsPx[s];
            in.observations[static_cast<std::size_t>(j)] = hm::skeleton::Observation{{o[0], o[1]}, o[2]};
        }
    }
    // A planted boot (C6) is held by its sole points. A fully held point
    // replaces GEM-X's target for its joint (heel: Foot, toe: ToeBase); a
    // point fading in or out is blended with GEM-X's target instead, so a
    // lifting foot keeps GEM-X's shape and cannot twist about the toe.
    in.points = points;
    for (const auto& pt : points)
        if (pt.weight >= 1) in.targets[static_cast<std::size_t>(pt.joint)].reset();
    hm::skeleton::SolverCamera cam;
    cam.linear = toCamera / ratio;
    cam.offset = cameraHips - toCamera * hips / ratio;
    cam.focal = f.camera.focalPx;
    cam.principal = Eigen::Vector2d(f.camera.principalX, f.camera.principalY);
    cam.scale = ratio;
    in.camera = cam;
    if (fit.lastFrame && *fit.lastFrame == frame - 1) {
        in.previousTurns = fit.lastTurns;
        in.previousPelvisShift = fit.lastShift;
    }
    auto r = fit.solver.solve(in);
    fit.lastFrame = frame;
    fit.lastTurns = r.turns;
    fit.lastShift = r.pelvisShift;
    return {std::move(in), std::move(r)};
}

/// The C5 record for one frame: what each term cost before and after, how
/// far the pose moved and why the solver stopped.
json bodyFitRecord(const BodyFit& fit, const BodySolve& solved) {
    const auto& r = solved.result;
    const auto& in = solved.input;
    const auto terms = [](const hm::skeleton::SolverTerms& t) {
        return json{{"targets", t.targets}, {"image", t.image},       {"deviation", t.deviation},
                    {"pelvis", t.pelvis},   {"limits", t.limits},     {"temporal", t.temporal},
                    {"contact", t.contact}, {"total", t.total()}};
    };
    const auto& names = fit.solver.rig().names;
    const auto excess = [&](const std::vector<hm::skeleton::LimitExcess>& list) {
        json out = json::array();
        for (const auto& e : list)
            out.push_back({{"joint", names[static_cast<std::size_t>(e.joint)]}, {"what", e.what}, {"degrees", e.degrees},
                           {"past_deg", e.past}, {"hard", e.hard}});
        return out;
    };
    json turns = json::array();
    for (const auto& t : r.turns) turns.push_back(t.norm() * 180.0 / M_PI);
    // Per joint: distance to its 3D target (cm) and to its picture point
    // (px, only where the keypoint score reaches the solver's minimum),
    // before and after.
    const auto before = fit.solver.positions(in.world, in.root);
    const auto pixel = [&](const Eigen::Vector3d& p) -> std::optional<Eigen::Vector2d> {
        const Eigen::Vector3d q = in.camera->linear * p + in.camera->offset;
        if (q.z() <= 1e-3) return std::nullopt;
        return Eigen::Vector2d(in.camera->focal * q.head<2>() / q.z() + in.camera->principal);
    };
    json target = json::object(), image = json::object();
    for (std::size_t j = 0; j < names.size(); ++j) {
        if (in.targets[j])
            target[names[j]] = {(before[j] - *in.targets[j]).norm() * 100, (r.positions[j] - *in.targets[j]).norm() * 100};
        const auto& o = in.observations[j];
        if (o && o->score >= fit.solver.settings().minScore) {
            const auto a = pixel(before[j]), b = pixel(r.positions[j]);
            if (a && b) image[names[j]] = {(*a - o->pixel).norm(), (*b - o->pixel).norm()};
        }
    }
    return {{"stop", r.stop},
            {"iterations", r.iterations},
            {"accepted", r.accepted},
            {"rejected", r.rejected},
            {"cost_before", terms(r.before)},
            {"cost_after", terms(r.after)},
            {"limits_before", excess(r.limitsBefore)},
            {"limits_after", excess(r.limitsAfter)},
            {"turn_deg", std::move(turns)},
            {"pelvis_shift_m", {r.pelvisShift.x(), r.pelvisShift.y(), r.pelvisShift.z()}},
            {"largest_move_m", r.largestMove},
            {"largest_move_joint", r.largestMoveJoint >= 0 ? names[static_cast<std::size_t>(r.largestMoveJoint)] : ""},
            {"target_cm_before_after", std::move(target)},
            {"image_px_before_after", std::move(image)}};
}

/// Foot planting (C6). A first pass over the whole motion places the boot
/// soles from the C4 pose, decides each foot's contact state and solves the
/// anchors and root offsets (hm::motion::planFootAnchors); playback then adds
/// each frame's offset to the root and hands the anchors to the C5 solve as
/// point targets. Positions are in the solver's world axes: the upright
/// frame for body-only clips, pitch metres for calibrated ones.
struct Planting {
    std::array<int, 2> foot{}, toe{};                 ///< rig joints the heel and toe follow
    std::array<Eigen::Vector3d, 2> heelRest, toeRest; ///< sole points at rest, rig axes
    std::vector<std::array<hm::motion::FootObservation, 2>> obs;
    std::vector<std::array<hm::motion::FootPhase, 2>> phases;
    std::vector<bool> breaks;
    std::vector<Eigen::Vector3d> roots;
    std::vector<int> frames;                          ///< source frame number of each entry
    hm::motion::FootPlan plan;
    double fps = 25;
    /// Body-only clips have no pitch and no world path (the joints are
    /// centred on the hips every frame) and only an estimated floor: a foot
    /// is judged against the lower sole of the frame, anchors keep the height
    /// they land at, and the root change becomes the path the steps imply.
    bool bodyOnly = false;
};

Planting planting(const preview::PlayerModel& model, double fps, bool bodyOnly) {
    Planting p;
    p.bodyOnly = bodyOnly;
    const auto rig = model.rigProfile();
    const auto boots = model.bootMarkers();
    const auto eig = [](const cv::Vec3d& v) { return Eigen::Vector3d(v[0], v[1], v[2]); };
    p.foot = {rig.index("LeftFoot"), rig.index("RightFoot")};
    p.toe = {rig.index("LeftToeBase"), rig.index("RightToeBase")};
    p.heelRest = {eig(boots.left.heel), eig(boots.right.heel)};
    p.toeRest = {eig(boots.left.toe), eig(boots.right.toe)};
    p.fps = fps;
    return p;
}

/// The heel and toe sole points of both boots for a pose (solver axes).
std::array<std::array<Eigen::Vector3d, 2>, 2> soles(const Planting& p, const hm::skeleton::RigProfile& rig,
                                                    const std::vector<Eigen::Vector3d>& positions,
                                                    const std::vector<Eigen::Matrix3d>& world) {
    std::array<std::array<Eigen::Vector3d, 2>, 2> out;
    for (std::size_t f = 0; f < 2; ++f) {
        const auto a = static_cast<std::size_t>(p.foot[f]), b = static_cast<std::size_t>(p.toe[f]);
        out[f][0] = positions[a] + world[a] * (p.heelRest[f] - rig.restPositions[a]);
        out[f][1] = positions[b] + world[b] * (p.toeRest[f] - rig.restPositions[b]);
    }
    return out;
}

/// GEM-X's contact probability for one contact joint; the file must have it.
double contactOf(const BodyMotion& motion, const std::vector<float>& contact, const char* name) {
    for (std::size_t c = 0; c < motion.contactJoints.size() && c < contact.size(); ++c)
        if (motion.contactJoints[c] == name) return contact[c];
    throw std::runtime_error(std::string("--plant on needs GEM-X's contact probability for ") + name);
}

/// Add one frame of the C4 pose: world turns, root and contact chances.
void addPlantFrame(Planting& p, const hm::skeleton::RotationTransfer& transfer, const std::vector<Eigen::Matrix3d>& g,
                   const Eigen::Vector3d& root, const BodyMotion& motion, const std::vector<float>& contact, int frame,
                   bool startsShot) {
    const auto positions = transfer.positions(g, root);
    const auto s = soles(p, transfer.target(), positions, g);
    std::array<hm::motion::FootObservation, 2> o;
    const char* heel[2] = {"LeftFoot", "RightFoot"};
    const char* toe[2] = {"LeftToeBase", "RightToeBase"};
    const bool first = startsShot || p.obs.empty();
    const double lowest = std::min({s[0][0].z(), s[0][1].z(), s[1][0].z(), s[1][1].z()});
    for (std::size_t f = 0; f < 2; ++f) {
        o[f].heel = s[f][0];
        o[f].toe = s[f][1];
        o[f].heelProb = contactOf(motion, contact, heel[f]);
        o[f].toeProb = contactOf(motion, contact, toe[f]);
        o[f].floor = p.bodyOnly ? lowest : 0.0;
        if (!first) {
            // Swing speed relative to the pelvis: from the pose alone, so
            // camera noise does not reach it.
            const auto& q = p.obs.back()[f];
            const Eigen::Vector3d& r0 = p.roots.back();
            const double heelSpeed = ((s[f][0] - root) - (q.heel - r0)).norm() * p.fps;
            const double toeSpeed = ((s[f][1] - root) - (q.toe - r0)).norm() * p.fps;
            o[f].swingSpeed = std::max(heelSpeed, toeSpeed);
        }
    }
    p.obs.push_back(o);
    p.roots.push_back(root);
    p.breaks.push_back(first);
    p.frames.push_back(frame);
}

void finishPlanting(Planting& p) {
    p.phases = hm::motion::trackFootContact(p.obs, p.breaks);
    hm::motion::PlantSettings settings;
    if (p.bodyOnly) {
        settings.anchorToFloor = false;
        settings.prior = 1e-4;   // no world path to stay near: the steps make one
    }
    p.plan = hm::motion::planFootAnchors(p.roots, p.obs, p.phases, p.breaks, settings);
    int held = 0;
    for (const auto& f : p.plan.weight)
        for (const auto& foot : f) held += foot[0] > 0 || foot[1] > 0;
    double worst = 0;
    for (const auto& o : p.plan.offset) worst = std::max(worst, o.norm());
    std::cout << "Foot planting (C6): " << p.plan.anchors.size() << " anchors over " << p.obs.size()
              << " frames, " << held << " foot-frames held; largest root change " << worst * 100 << " cm\n";
}

/// The anchors held at entry t as point targets, shifted into the solver's
/// axes by `toSolver` (subtracted).
std::vector<hm::skeleton::PointTarget> plantTargets(const Planting& p, std::size_t t, const Eigen::Vector3d& toSolver) {
    std::vector<hm::skeleton::PointTarget> out;
    for (std::size_t f = 0; f < 2; ++f)
        for (int k = 0; k < 2; ++k) {
            const int a = p.plan.anchorOf[t][f][static_cast<std::size_t>(k)];
            const double w = p.plan.weight[t][f][static_cast<std::size_t>(k)];
            if (a < 0 || w <= 0) continue;
            out.push_back({k == 0 ? p.foot[f] : p.toe[f], k == 0 ? p.heelRest[f] : p.toeRest[f],
                           p.plan.anchors[static_cast<std::size_t>(a)].at - toSolver, w});
        }
    return out;
}

/// The C6 record for one frame. `toWorld` turns solver positions into the
/// world (added).
json plantRecord(const Planting& p, std::size_t t, const hm::skeleton::RigProfile& rig, const hm::skeleton::SolveResult& r,
                 const Eigen::Vector3d& toWorld) {
    const auto v = [](const Eigen::Vector3d& x) { return json{x.x(), x.y(), x.z()}; };
    const auto after = soles(p, rig, r.positions, r.world);
    const char* side[2] = {"left", "right"};
    json state = json::array(), heelW = json::array(), toeW = json::array(), why = json::array();
    json before = json::object(), solved = json::object(), anchors = json::object();
    std::vector<Eigen::Vector3d> support;
    for (std::size_t f = 0; f < 2; ++f) {
        const auto& ph = p.phases[t][f];
        state.push_back(hm::motion::toString(ph.state));
        heelW.push_back(p.plan.weight[t][f][0]);
        toeW.push_back(p.plan.weight[t][f][1]);
        why.push_back(ph.why);
        const Eigen::Vector3d heel = after[f][0] + toWorld, toe = after[f][1] + toWorld;
        before[side[f]] = {{"heel", v(p.obs[t][f].heel)}, {"toe", v(p.obs[t][f].toe)}};
        solved[side[f]] = {{"heel", v(heel)}, {"toe", v(toe)}};
        for (int k = 0; k < 2; ++k) {
            const int a = p.plan.anchorOf[t][f][static_cast<std::size_t>(k)];
            anchors[std::string(side[f]) + (k == 0 ? "_heel" : "_toe")] =
                a >= 0 ? v(p.plan.anchors[static_cast<std::size_t>(a)].at) : json(nullptr);
        }
        if (p.plan.weight[t][f][0] >= 0.5) support.push_back(heel);
        if (p.plan.weight[t][f][1] >= 0.5) support.push_back(toe);
    }
    const auto end = [&](const char* joint) {
        const auto j = static_cast<std::size_t>(rig.index(joint));
        return Eigen::Vector3d(r.positions[j] + r.world[j] * (*rig.restAim[j] - rig.restPositions[j]));
    };
    const Eigen::Vector3d com = hm::motion::centreOfMass(r.positions, end("Head"), end("LeftHand"), end("RightHand"),
                                                         end("LeftToeBase"), end("RightToeBase")) + toWorld;
    const auto outside = hm::motion::outsideSupport(com, support);
    return {{"state", std::move(state)},
            {"heel_weight", std::move(heelW)},
            {"toe_weight", std::move(toeW)},
            {"why", std::move(why)},
            {"root_change_m", v(p.plan.offset[t])},
            {"anchors_m", std::move(anchors)},
            {"soles_before_m", std::move(before)},
            {"soles_after_m", std::move(solved)},
            {"centre_of_mass_m", v(com)},
            {"com_outside_support_m", outside ? json(*outside) : json(nullptr)}};
}

std::array<cv::Matx33d, JOINT_COUNT> toCv(const std::vector<Eigen::Matrix3d>& g) {
    std::array<cv::Matx33d, JOINT_COUNT> out;
    for (int j = 0; j < JOINT_COUNT; ++j)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) out[static_cast<std::size_t>(j)](a, b) = g[static_cast<std::size_t>(j)](a, b);
    return out;
}

using HandStates = std::array<preview::hands::State, 2>;
preview::PosedModel poseNative(const preview::PlayerModel& model, const hm::skeleton::RotationTransfer& transfer,
                               const std::vector<Eigen::Matrix3d>& native, const std::vector<Eigen::Matrix3d>& body,
                               const Eigen::Vector3d& root, const BodyMotionFrame& frame,
                               const hm::skeleton::SolverCamera& cam, HandStates& states, bool useImage, json& record,
                               preview::MotionHero& hero) {
    auto rotations = toCv(body);
    std::array<bool, JOINT_COUNT> shown;
    shown.fill(true);
    std::vector<cv::Matx33d> detail;
    if (native.size() > JOINT_COUNT) {
        const auto& rig = transfer.target();
        std::vector<Eigen::Vector3d> at{root};
        for (int i = 1; i < JOINT_COUNT; ++i) {
            const int p = rig.parents[i];
            at.push_back(at[p] + body[p] * (rig.restPositions[i] - rig.restPositions[p]));
        }
        auto mat = [](const Eigen::Matrix3d& v) {
            cv::Matx33d out;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    out(i, j) = v(i, j);
            return out;
        };
        for (int side : {0, 1}) {
            const int j = side ? 13 : 9;
            const auto started = std::chrono::steady_clock::now();
            auto result = preview::hands::fit(side, transfer, native, body, at[j], frame, cam, states[side], useImage);
            rotations[j] = mat(result.pose.wrist);
            detail.push_back(mat(result.pose.twist));
            for (const auto& r : result.pose.bones)
                detail.push_back(mat(r));
            auto& h = record["hands"][side ? "right" : "left"];
            h["fit_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            h["mode"] = result.tracked ? "tracked" : "estimated";
            hero.handStatus += std::string(side ? " R " : "L ") + (result.tracked ? "tracked" : "estimated");
            h["blend"] = result.blend;
            h["span_px"] = result.span;
            h["valid"] = result.count;
            h["angle_deg"] = json::array();
            for (double angle : result.angles)
                h["angle_deg"].push_back(angle / preview::hands::rad);
            if (result.count) {
                h["before_px"] = result.before / result.count;
                h["after_px"] = result.after / result.count;
            }
            for (int k = 0; k < 3; ++k) {
                h["native_deg"].push_back(result.native[k] / preview::hands::rad);
                h["wrist_deg"].push_back(result.angles[k] / preview::hands::rad);
            }
            for (int i = 0; i < 20; ++i) {
                const auto& p = result.pose.points[i];
                const auto& a = result.baseline[i];
                const auto& b = result.projected[i];
                h["joints_m"].push_back({p.x(), p.y(), p.z()});
                h["before_xy"].push_back({a.x(), a.y()});
                h["after_xy"].push_back({b.x(), b.y()});
            }
        }
    }
    return model.poseRotations(rotations, {root.x(), root.y(), root.z()}, shown, detail);
}

hm::skeleton::SolverCamera handCamera(const Eigen::Matrix3d& toCamera, double scale, const Eigen::Vector3d& cameraHips,
                                      const Eigen::Vector3d& root, const MotionCamera& camera) {
    hm::skeleton::SolverCamera c;
    c.linear = toCamera / scale;
    c.offset = cameraHips - c.linear * root;
    c.focal = camera.focalPx;
    c.principal = {camera.principalX, camera.principalY};
    c.scale = scale;
    return c;
}

/// The posed character turned about the vertical in quarter turns, 2 x 2.
cv::Mat meshViews(const preview::PlayerModel& model, const preview::PosedModel& posed, int frame, const std::string& rig,
                  double pixelsPerMetre = 0) {
    cv::Mat grid(2 * 460, 2 * 312, CV_8UC3, cv::Scalar(36, 28, 22));
    preview::BodyView base;
    if (pixelsPerMetre > 0) base.pixelsPerMetre = pixelsPerMetre;
    for (int k = 0; k < 4; ++k) {
        const double a = k * CV_PI / 2;
        const cv::Matx33d turn(std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1);
        preview::BodyView v = base;
        v.right = turn * base.right;
        v.up = turn * base.up;
        // Centre each view on the hips.
        const cv::Vec3d hips = posed.joints[0];
        v.origin = cv::Point2d(156.0 - v.pixelsPerMetre * hips.dot(v.right), 215.0 + v.pixelsPerMetre * hips.dot(v.up));
        cv::Mat cell = grid(cv::Rect((k % 2) * 312, (k / 2) * 460, 312, 460));
        model.draw(cell, posed, v);
        cv::putText(cell, "turned " + std::to_string(90 * k) + " deg", {12, 28}, cv::FONT_HERSHEY_SIMPLEX, .55,
                    cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
    }
    cv::putText(grid, rig + "   frame " + std::to_string(frame), {12, 2 * 460 - 14}, cv::FONT_HERSHEY_SIMPLEX, .6,
                cv::Scalar(120, 220, 255), 1, cv::LINE_AA);
    return grid;
}

// Diagnostic close-ups. Both model panels use the actual posed mesh.
cv::Mat handViews(const preview::PlayerModel& model, const preview::PosedModel& pose, const cv::Mat& image,
                  const BodyMotionFrame& src, const json& record, const Eigen::Matrix3d& a) {
    cv::Mat grid(660, 960, CV_8UC3, cv::Scalar(29, 25, 20));
    const auto& camera = src.camera;
    const auto& obs = src.native->observationsPx;

    for (int side : {0, 1}) {
        int hand = side ? 13 : 9, source = side ? 42 : 14;
        const auto& data = record.at("hands").at(side ? "right" : "left");
        const auto& xy = obs[source];
        const auto& pixel = data.at("after_xy").at(8);
        const double z = src.jointsCamera[source][2];
        const double width = std::max(32., camera.focalPx * .40 / z);
        const cv::Point2f centre(float(.5 * (xy[0] + pixel[0].get<double>())),
                                 float(.35 * xy[1] + .65 * pixel[1].get<double>()));
        const double s = 320. / width;
        const cv::Matx23d crop(s, 0, 160 - s * centre.x, 0, s, 140 - s * centre.y);
        cv::Mat part = grid(cv::Rect(0, side * 330 + 40, 320, 288));
        cv::warpAffine(image, part, crop, part.size());
        const cv::Vec3d wrist = pose.joints[hand];
        const auto target = .5 * (wrist + pose.detailJoints[side * 16 + 7]);
        for (int k = 0; k < 2; ++k) {
            preview::BodyView v;
            v.drawGround = false;
            v.pixelsPerMetre = 860;
            if (k == 0) {
                v.right = {a(0, 0), a(1, 0), a(2, 0)};
                v.up = {-a(0, 1), -a(1, 1), -a(2, 1)};
            } else {
                v.right = pose.rotations[hand] * cv::Vec3d(0, 0, side ? -1 : 1);
                v.up = pose.rotations[hand] * cv::Vec3d(0, -1, 0);
            }
            v.origin = {160 - v.pixelsPerMetre * target.dot(v.right), 144 + v.pixelsPerMetre * target.dot(v.up)};
            cv::Mat cell = grid(cv::Rect(320 * (k + 1), side * 330 + 40, 320, 288));
            model.draw(cell, pose, v);
        }
        const auto label = [&](int x, const std::string& name) {
            cv::putText(grid, name, {x + 10, side * 330 + 26}, cv::FONT_HERSHEY_SIMPLEX, .53, {196, 231, 223}, 1,
                        cv::LINE_AA);
        };
        label(0, std::string(side ? "RIGHT" : "LEFT") + "   /   video   " + std::to_string(src.frame));
        label(320, "3D   /   " + data.at("mode").get<std::string>());
        label(640, "3D   /   wrist view");
    }
    return grid;
}

/// The ball and cones found by tools/kinetica_ball.py, in the motion file's
/// upright frame (hips above the origin, floor at z = 0).
struct BallTrack {
    json document;
    std::vector<json> frames;   ///< one per motion frame
    double radius = 0.11;
    double extent = 0;          ///< furthest ball or cone from the hips, metres
};

BallTrack loadBall(const std::filesystem::path& path, const BodyMotion& motion) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open the ball file " + path.string());
    BallTrack b;
    b.document = json::parse(in);
    if (b.document.value("schema", "") != "kinetica.ball/1")
        throw std::runtime_error(path.string() + " is not a kinetica.ball/1 file from tools/kinetica_ball.py");
    b.radius = b.document.at("radius_m").get<double>();
    const auto& frames = b.document.at("frames");
    if (frames.size() != motion.frames.size())
        throw std::runtime_error("The ball file has " + std::to_string(frames.size()) + " frames; the motion has " +
                                 std::to_string(motion.frames.size()) + ". Make it from the same motion file.");
    for (std::size_t t = 0; t < frames.size(); ++t) {
        if (frames[t].at("frame").get<int>() != motion.frames[t].frame)
            throw std::runtime_error("The ball file's frames do not match the motion's");
        b.frames.push_back(frames[t]);
    }
    auto reach = [&](const json& p) {
        if (p.is_array()) b.extent = std::max(b.extent, std::hypot(p[0].get<double>(), p[1].get<double>()));
    };
    for (const auto& f : b.frames)
        if (f.contains("upright_m")) reach(f["upright_m"]);
    for (const auto& c : b.document.at("cones"))
        for (const auto& p : c.at("base_upright_m")) reach(p);
    return b;
}

/// Foot lock after smoothing (C7): how firmly joints return to the smoothed
/// pose, and how firmly each frame's correction follows the last.
constexpr double kLockStiffness = 0.3, kLockTemporalWeight = 0.5;

/// The posed player, frame by frame, for the game export.
struct ExportFrames {
    std::vector<double> times;                         ///< seconds from the first frame
    std::vector<int> frames;                           ///< source frame numbers
    std::vector<std::vector<cv::Matx33d>> rotations;   ///< [frame][skin joint], rest axes to pitch axes
    std::vector<std::vector<cv::Vec3d>> positions;     ///< [frame][skin joint], pitch metres (Z up)
};

/// Write the player model with this clip added as a glTF animation.
///
/// Axes: the pitch frame is Z up; glTF is Y up, metres, right-handed, and
/// the model faces +Z at rest. One fixed basis C maps pitch (x, y, z) to glTF
/// (x, z, -y), then a turn about the vertical makes the hips face +Z on the
/// first frame. The floor under the player comes from the planted boots
/// (C6): the median height of every held heel and toe point, subtracted so
/// planted soles sit on y = 0. The first frame's hips are over the origin.
///
/// A "root" joint is inserted above the hips on the floor. In-place (the
/// default) it stays at the origin. With --export-root motion it carries the
/// hips' path over the ground; for a body-only clip that is only the travel
/// the planted feet imply, not measured ground travel, because how the
/// phone camera moved is not known.
void exportAnimation(const Args& args, const preview::PlayerModel& model, const Planting& plant, const ExportFrames& in) {
    const std::size_t n = in.times.size();
    if (n < 2) throw std::runtime_error("--export needs at least two frames");
    // The ground is flat: one floor height for the clip, the median height
    // of every held boot point (heel or toe, weight 1). Per-frame heights
    // would make the whole body bob by the anchors' few-centimetre spread.
    std::vector<double> held;
    for (std::size_t t = 0; t < n; ++t)
        for (int f = 0; f < 2; ++f)
            for (int k = 0; k < 2; ++k) {
                const int a = plant.plan.anchorOf[t][f][k];
                if (a >= 0 && plant.plan.weight[t][f][k] >= 1.0 - 1e-9)
                    held.push_back(plant.plan.anchors[static_cast<std::size_t>(a)].at.z());
            }
    if (held.empty()) throw std::runtime_error("--export: no boot is ever planted, so the floor is unknown");
    std::sort(held.begin(), held.end());
    const double floorHeight = held[held.size() / 2];
    // How flat that ground really is: the middle 80 % of held heights. GEM-X
    // can drift in height over a shot (seen on broadcast footage); the
    // export keeps that drift rather than hide it, and says so.
    const double floorSpread = held[held.size() * 9 / 10] - held[held.size() / 10];
    const std::vector<double> floorZ(n, floorHeight);
    auto eigen = [](const cv::Matx33d& m) {
        Eigen::Matrix3d e;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) e(a, b) = m(a, b);
        return e;
    };
    Eigen::Matrix3d C;
    C << 1, 0, 0, 0, 0, 1, 0, -1, 0;
    const Eigen::Vector3d forward = C * eigen(in.rotations[0][0]) * Eigen::Vector3d::UnitZ();
    const double yaw = std::atan2(forward.x(), forward.z());
    const Eigen::Matrix3d M = Eigen::AngleAxisd(-yaw, Eigen::Vector3d::UnitY()).toRotationMatrix() * C;
    const cv::Vec3d& hips0 = in.positions[0][0];
    auto place = [&](const cv::Vec3d& p, std::size_t t) {
        return Eigen::Vector3d(M * Eigen::Vector3d(p[0] - hips0[0], p[1] - hips0[1], p[2] - floorZ[t]));
    };

    const auto names = model.skinJointNames();
    const auto parents = model.skinJointParents();
    const auto file = hm::xport::readGltfSkeleton(args.playerModel.string());
    std::map<std::string, std::size_t> inFile;
    for (std::size_t k = 0; k < file.names.size(); ++k) inFile[file.names[k]] = k;
    if (file.names.size() != names.size())
        throw std::runtime_error("--export: the model file's skin has a different joint list from the loaded rig");
    for (std::size_t j = 0; j < names.size(); ++j) {
        if (!inFile.count(names[j])) throw std::runtime_error("--export: the model file has no joint " + names[j]);
        if (in.rotations.front().size() != names.size())
            throw std::runtime_error("--export: the posed model is missing joints");
    }

    hm::xport::GltfClip clip;
    clip.name = args.exportGlb.stem().string();
    clip.times = in.times;
    std::vector<hm::xport::GltfNodeTrack> tracks(names.size());
    hm::xport::GltfNodeTrack root{"root", {}, {}};
    double worstBone = 0;   // a joint's offset from its parent versus the file's rest offset
    for (std::size_t t = 0; t < n; ++t) {
        const Eigen::Vector3d hips = place(in.positions[t][0], t);
        const Eigen::Vector3d rootAt = args.exportMotion ? Eigen::Vector3d(hips.x(), 0, hips.z()) : Eigen::Vector3d::Zero();
        root.rotation.push_back(Eigen::Quaterniond::Identity());
        root.translation.push_back(rootAt);
        for (std::size_t j = 0; j < names.size(); ++j) {
            auto& track = tracks[j];
            track.node = names[j];
            const Eigen::Matrix3d R = eigen(in.rotations[t][j]);
            const int up = parents[j];
            if (up < 0) {
                track.rotation.emplace_back(M * R);
                track.translation.push_back(hips - rootAt);
                continue;
            }
            const Eigen::Matrix3d Rp = eigen(in.rotations[t][static_cast<std::size_t>(up)]);
            track.rotation.emplace_back(Rp.transpose() * R);
            const cv::Vec3d d = in.positions[t][j] - in.positions[t][static_cast<std::size_t>(up)];
            const Eigen::Vector3d local = Rp.transpose() * Eigen::Vector3d(d[0], d[1], d[2]);
            worstBone = std::max(worstBone, (local - file.translation[inFile[names[j]]]).norm());
        }
    }
    if (worstBone > 0.002)
        throw std::runtime_error("--export: a bone's posed length or direction differs from the model file by " +
                                 std::to_string(worstBone * 1000) + " mm; the rig and file disagree");
    tracks.push_back(std::move(root));
    clip.tracks = std::move(tracks);
    json basis = json::array();
    for (int r = 0; r < 3; ++r) basis.push_back({M(r, 0), M(r, 1), M(r, 2)});
    clip.extrasJson = json{{"generator", "Kinetica kinetica_preview --export"},
                           {"root_mode", args.exportMotion ? "motion" : "in-place"},
                           {"root_note", args.exportMotion
                                             ? "Root travel is what the planted feet imply on a body-only clip, "
                                               "not measured ground travel (the camera's own movement is unknown)."
                                             : "In place: the root joint stays at the origin."},
                           {"basis_pitch_to_gltf", basis},
                           {"yaw_deg", yaw * 180 / CV_PI},
                           {"origin_pitch_m", {hips0[0], hips0[1]}},
                           {"floor_pitch_m", floorZ},
                           {"floor_spread_m", floorSpread},
                           {"source_frames", in.frames},
                           {"bone_check_mm", worstBone * 1000}}
                          .dump();
    hm::xport::GltfExportOptions options;
    options.rootJoint = "root";
    if (args.exportGlb.has_parent_path()) std::filesystem::create_directories(args.exportGlb.parent_path());
    hm::xport::writeAnimatedGlb(args.playerModel.string(), args.exportGlb.string(), {clip}, options);
    std::cout << "Game export: " << args.exportGlb.string() << " (" << n << " keys, " << in.times.back()
              << " s, " << names.size() << " joints + root, root " << (args.exportMotion ? "motion" : "in place")
              << "; bones match the file within " << worstBone * 1000 << " mm)\n";
    std::cout << "Floor: planted boots vary " << floorSpread * 100 << " cm in height (middle 80 %)"
              << (floorSpread > 0.05 ? ". WARNING: the ground is not flat in this motion, so feet will dip below "
                                       "or float above the floor at times"
                                     : "")
              << "\n";
}

int runBodyOnly(const Args& args, const BodyMotion& motion, const json& sourceFile, const preview::PlayerModel* model) {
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
    if (!args.reuse.empty() || args.requireCuda) throw std::runtime_error("Body-only playback does not run detection. Omit --reuse and --device cuda.");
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
    cv::VideoWriter video;
    if (args.render && !video.open(mp4.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                                   {preview::width, preview::height}))
        throw std::runtime_error("No MP4 video writer available");
    std::ofstream log;
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log.open(measurements);
    std::cout << "Body-only motion: frames " << first << "-" << last
              << ". No pitch camera, so no position, speed or foot-slide check.\n";
    std::optional<NativePlayback> native;
    if (args.nativePose) {
        native = nativePlayback(motion);
        std::cout << "Native rotations: worst " << *std::max_element(native->checkMm.begin(), native->checkMm.end())
                  << " mm from the saved joints over " << native->checkMm.size() << " frames; "
                  << native->signFlips << " quaternion signs made continuous; levelling "
                  << (native->levellingRecovered ? "recovered by rigid fit" : "as saved") << ", worst "
                  << *std::max_element(native->levellingMm.begin(), native->levellingMm.end()) << " mm\n";
    }
    hm::skeleton::QuaternionTrack rigSigns;
    std::optional<hm::skeleton::RotationTransfer> transfer;
    if (native && model) {
        transfer = nativeTransfer(*native, *model);
        std::cout << "Native rotations drive the player model (C4): pelvis height ratio "
                  << transfer->heightRatio() << "\n";
    }
    HandStates hands;
    std::optional<BodyFit> fit;
    if (args.solve) {
        if (!transfer) throw std::runtime_error("--solve on needs --pose native and --player-model");
        fit = bodyFit(motion, *model);
        std::cout << "Whole-body constraints (C5) on; picture points are GEM-X's own keypoints\n";
    }
    // Grounding: GEM-X's height can drift on a moving phone; keep the feet
    // on the floor unless a real jump lifts them (see motion/Grounding.h).
    std::vector<double> ground(motion.frames.size(), 0.0);
    if (args.ground) {
        if (!transfer) throw std::runtime_error("--ground on needs --pose native and --player-model");
        std::vector<std::size_t> feet;
        for (const char* name : {"LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd"}) {
            const int index = motion.jointIndex(name);
            if (index < 0) throw std::runtime_error(std::string("--ground on: the body motion has no ") + name);
            feet.push_back(static_cast<std::size_t>(index));
        }
        std::vector<double> times, lowest;
        std::vector<bool> onGround;
        for (std::size_t t = 0; t < motion.frames.size(); ++t) {
            const auto& source = motion.frames[t];
            times.push_back(source.ptsMs ? *source.ptsMs / 1000.0 : source.frame / fps);
            double low = std::numeric_limits<double>::infinity();
            for (std::size_t k : feet) low = std::min(low, native->upright[t][k].z());
            lowest.push_back(low);
            bool planted = false;
            for (std::size_t c = 0; c < motion.contactJoints.size() && c < source.contact.size(); ++c)
                if (motion.contactJoints[c].find("Hand") == std::string::npos && source.contact[c] >= 0.5f) planted = true;
            onGround.push_back(planted);
        }
        const auto g = hm::motion::groundBody(times, lowest, onGround);
        ground = g.shift;
        double worst = 0;
        std::size_t moved = 0;
        for (double s : ground) {
            worst = std::min(worst, s);
            moved += s < 0;
        }
        std::cout << "Grounding: floor " << g.floor * 100 << " cm; " << moved << " of " << ground.size()
                  << " frames lowered, most " << -worst * 100 << " cm";
        for (const auto& [a, b] : g.rejected)
            std::cout << "; frames " << motion.frames[a].frame << "-" << motion.frames[b].frame
                      << " airborne too long to be real, put back on the floor";
        std::cout << "\n";
    }
    // Where the rig's root goes on frame t: GEM-X's hips, scaled to this
    // character's leg length, grounded.
    auto nativeRoot = [&](std::size_t t) {
        const auto& hips = native->upright[t][1];
        return Eigen::Vector3d(hips.x(), hips.y(), (hips.z() + ground[t]) * transfer->heightRatio());
    };
    std::optional<Planting> plant;
    if (args.plant) {
        plant = planting(*model, fps, true);
        for (std::size_t t = 0; t < motion.frames.size(); ++t) {
            std::vector<Eigen::Matrix3d> world(native->uprightRotation[t].begin(), native->uprightRotation[t].end());
            addPlantFrame(*plant, *transfer, transfer->transfer(world), nativeRoot(t), motion,
                          motion.frames[t].contact, motion.frames[t].frame, t == 0);
        }
        finishPlanting(*plant);
    }
    // C7: solve every frame first, then smooth each bone's turn and the
    // hips' path over the whole shot, then draw. The planted-feet record is
    // rebuilt from the smoothed pose, so contact is checked after filtering.
    std::vector<BodySolve> solvedFrames;
    std::vector<json> fitRecords;
    std::vector<std::array<double, 3>> smoothChange;   // per frame: largest bone turn (deg), hips move (m), foot-lock move (m)
    if (args.smooth) {
        std::vector<double> times;
        for (std::size_t t = 0; t < motion.frames.size(); ++t) {
            const auto& source = motion.frames[t];
            std::vector<Eigen::Matrix3d> world(native->uprightRotation[t].begin(), native->uprightRotation[t].end());
            const auto g = transfer->transfer(world);
            const auto& hips = native->upright[t][1];
            Eigen::Vector3d root = nativeRoot(t);
            if (plant) root += plant->plan.offset[t];
            solvedFrames.push_back(solveBody(*fit, source.frame, g, root, native->camera[t], native->levelling[t].transpose(),
                                             transfer->heightRatio(), source,
                                             plant ? plantTargets(*plant, t, Eigen::Vector3d::Zero())
                                                   : std::vector<hm::skeleton::PointTarget>{}));
            fitRecords.push_back(bodyFitRecord(*fit, solvedFrames.back()));
            times.push_back(source.ptsMs ? *source.ptsMs / 1000.0 : source.frame / fps);
        }
        const std::size_t bones = solvedFrames.front().result.world.size();
        hm::signal::MotionSmoothing settings;
        std::vector<double> turned(solvedFrames.size(), 0.0);
        double worstTurn = 0;
        for (std::size_t j = 0; j < bones; ++j) {
            std::vector<Eigen::Quaterniond> track;
            for (const auto& f : solvedFrames) {
                if (f.result.world.size() != bones) throw std::runtime_error("C7: the solved body changed size");
                track.emplace_back(f.result.world[j]);
            }
            const auto smooth = hm::signal::smoothRotations(times, track, settings);
            for (std::size_t t = 0; t < smooth.size(); ++t) {
                const double deg = track[t].angularDistance(smooth[t]) * 180 / CV_PI;
                turned[t] = std::max(turned[t], deg);
                worstTurn = std::max(worstTurn, deg);
                solvedFrames[t].result.world[j] = smooth[t].toRotationMatrix();
            }
        }
        std::vector<Eigen::Vector3d> path;
        for (const auto& f : solvedFrames) path.push_back(f.result.root);
        const auto smoothPath = hm::signal::smoothPositions(times, path, settings);
        double worstMove = 0;
        for (std::size_t t = 0; t < solvedFrames.size(); ++t) {
            auto& r = solvedFrames[t].result;
            const double moved = (smoothPath[t] - r.root).norm();
            worstMove = std::max(worstMove, moved);
            r.root = smoothPath[t];
            r.positions = fit->solver.positions(r.world, r.root);
            smoothChange.push_back({turned[t], moved, 0.0});
        }
        std::cout << "Smoothing (C7) on: " << bones << " bones and the hips over " << times.size()
                  << " frames; largest change " << worstTurn << " deg, hips " << worstMove * 100 << " cm\n";
        // Foot lock: smoothing nudges planted boots off their anchors (small
        // turns add up down the leg). Put them back with the same solver,
        // trusting only the anchors: no picture points or GEM-X targets, the
        // smoothed pose as the pose to stay near, the pelvis held firmly so
        // the legs bend instead, and each frame's correction kept close to
        // the last so it eases in and out with the contact.
        if (plant) {
            auto settings = hm::skeleton::defaultSettings(fit->solver.rig());
            std::fill(settings.targetWeight.begin(), settings.targetWeight.end(), 0.0);
            std::fill(settings.imageWeight.begin(), settings.imageWeight.end(), 0.0);
            settings.pelvisWeight = 20.0;
            // Each joint is pulled back to the smoothed pose (stiffness at
            // least 0.3 m/rad) about as hard as it is held to last frame's
            // correction (0.5 m/rad), so a correction fades within about 8
            // frames once the boot lifts. With the solver's limb default
            // (0.05) against 1.0 it barely faded (0.25 % a frame) and a
            // corrected leg stayed bent for the rest of the shot.
            for (auto& s : settings.stiffness) s = std::max(s, kLockStiffness);
            settings.temporalWeight = kLockTemporalWeight;
            settings.temporalPelvisWeight = 20.0;
            settings.contactWeight = 10.0;
            const hm::skeleton::BodySolver lock(fit->solver.rig(), hm::skeleton::defaultLimits(fit->solver.rig()), settings);
            std::optional<hm::skeleton::SolveResult> last;
            double worstLock = 0;
            for (std::size_t t = 0; t < solvedFrames.size(); ++t) {
                auto& r = solvedFrames[t].result;
                hm::skeleton::SolveInput in;
                in.world.assign(r.world.begin(), r.world.begin() + JOINT_COUNT);
                in.root = r.root;
                in.targets.resize(JOINT_COUNT);
                in.observations.resize(JOINT_COUNT);
                in.points = plantTargets(*plant, t, Eigen::Vector3d::Zero());
                if (in.points.empty() && !last) continue;   // nothing held and nothing to ease out of
                if (last) {
                    in.previousTurns = last->turns;
                    in.previousPelvisShift = last->pelvisShift;
                }
                auto locked = lock.solve(in);
                double moved = 0;
                for (std::size_t j = 0; j < r.positions.size(); ++j)
                    moved = std::max(moved, (locked.positions[j] - r.positions[j]).norm());
                worstLock = std::max(worstLock, moved);
                smoothChange[t][2] = moved;
                for (std::size_t j = 0; j < static_cast<std::size_t>(JOINT_COUNT); ++j) r.world[j] = locked.world[j];
                r.root = locked.root;
                r.positions = locked.positions;
                // Once the boots are free and the correction has faded, stop.
                const bool faded = std::all_of(locked.turns.begin(), locked.turns.end(),
                                               [](const Eigen::Vector3d& d) { return d.norm() < 1e-4; });
                if (in.points.empty() && faded) last.reset();
                else last = std::move(locked);
            }
            std::cout << "Foot lock after smoothing: largest joint move " << worstLock * 100 << " cm\n";
        }
    }
    ExportFrames exported;
    double exportStart = 0;
    std::optional<BallTrack> ball;
    double viewScale = 0;   // mesh views: zoomed out to keep the ball and cones in frame
    if (!args.ball.empty()) {
        if (!transfer) throw std::runtime_error("--ball needs --pose native and --player-model");
        ball = loadBall(args.ball, motion);
        const double reach = std::min(2.2, ball->extent * transfer->heightRatio() + 0.3);
        viewScale = std::clamp(150.0 / std::max(reach, 0.95), 80.0, preview::BodyView{}.pixelsPerMetre);
        std::cout << "Ball file: " << ball->document.at("cones").size() << " cones; furthest prop "
                  << ball->extent << " m from the hips\n";
    }
    cv::VideoWriter views, handVideo;
    if (args.meshViews) {
        if (!model) throw std::runtime_error("--mesh-views needs --player-model");
        if (transfer && transfer->target().names.size()>JOINT_COUNT &&
            !handVideo.open((args.output / "hand_views.mp4").string(), cv::VideoWriter::fourcc('m','p','4','v'), fps,{960,660}))
            throw std::runtime_error("Cannot open hand views");
        if (!views.open((args.output / "mesh_views.mp4").string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                        {2 * 312, 2 * 460}))
            throw std::runtime_error("No MP4 video writer available for mesh_views.mp4");
    }
    const ShotCamera noCamera;
    const CameraFrame view{};
    cv::Mat frame;
    std::size_t next = 0;
    for (int index = first; index <= last; ++index) {
        if (!input.read(frame)) throw std::runtime_error("Input ended before the motion's last frame");
        const auto& source = motion.frames[next];
        const auto& sample = sourceFile.at("frames").at(next);
        if ((sample.contains("fingerprint") && sample.at("fingerprint") != fingerprint(frame)) ||
            (source.ptsMs && std::abs(*source.ptsMs - input.get(cv::CAP_PROP_POS_MSEC)) > 0.5))
            throw std::runtime_error("Body-only video mismatch at frame " + std::to_string(index));
        if (source.frame != index) throw std::runtime_error("The body motion skips frame " + std::to_string(index));
        ++next;
        preview::MotionHero h;
        h.bodyOnly = true;
        h.standingHeight = motion.restStandingHeight;
        // x points away from the broadcast camera, so the 3D views look from its side.
        const std::size_t t = next - 1;
        const auto body = [&](std::size_t i) {
            if (native) {
                const auto& p = native->upright[t][i + 1];
                return Vec3(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()));
            }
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
        json record{{"frame", index}, {"time_s", index / fps}, {"calibrated", false}, {"body_only", true},
                    {"box_px", box(source.box)}, {"joints_body_m", joints}};
        if (args.ground) record["grounding"] = {{"shift_m", ground[t]}};
        if (native) {
            h.nativePose = true;
            h.rigLabel = args.smooth ? (plant ? "Native + planted feet + smoothed (C7)" : "Native + whole body + smoothed (C7)")
                         : plant     ? "Native + planted feet (C6)"
                         : fit       ? "Native + whole body (C5)"
                                     : "";
            for (const auto& [joint, column] : native->marks) {
                const auto& p = native->upright[t][static_cast<std::size_t>(joint)];
                const Eigen::Vector3d e = p + 0.09 * native->uprightRotation[t][static_cast<std::size_t>(joint)].col(column);
                h.twistMarks.emplace_back(Vec3(float(p.x()), float(p.y()), float(p.z())),
                                          Vec3(float(e.x()), float(e.y()), float(e.z())));
            }
            json local = json::array(), world = json::array(), positions = json::array();
            for (std::size_t j = 0; j < native->local[t].size(); ++j) {
                const auto q = hm::skeleton::toWxyz(native->local[t][j]);
                local.push_back({q[0], q[1], q[2], q[3]});
                const auto w = hm::skeleton::toWxyz(native->uprightQuaternion[t][j]);
                world.push_back({w[0], w[1], w[2], w[3]});
                const auto& p = native->upright[t][j];
                positions.push_back({p.x(), p.y(), p.z()});
            }
            record["native"] = {{"joints", "SOMA public skeleton, virtual Root first"},
                                {"local_wxyz", std::move(local)},
                                {"upright_wxyz", std::move(world)},
                                {"upright_m", std::move(positions)},
                                {"check_vs_saved_mm", native->checkMm[t]},
                                {"levelling", native->levellingRecovered ? "recovered" : "saved"}};
        }
        if (transfer) {
            // C4: the player model takes GEM-X's rotations directly; the
            // hips rise or drop with the character's own leg length.
            std::vector<Eigen::Matrix3d> world(native->uprightRotation[t].begin(), native->uprightRotation[t].end());
            const auto g = transfer->transfer(world);
            const auto& hips = native->upright[t][1];
            Eigen::Vector3d root = nativeRoot(t);
            if (plant) root += plant->plan.offset[t];
            if (fit) {
                const auto solved = args.smooth ? solvedFrames[t]
                                                : solveBody(*fit, index, g, root, native->camera[t],
                                                            native->levelling[t].transpose(), transfer->heightRatio(), source,
                                                            plant ? plantTargets(*plant, t, Eigen::Vector3d::Zero())
                                                                  : std::vector<hm::skeleton::PointTarget>{});
                const auto& r = solved.result;
                h.posed = poseNative(*model, *transfer, g, r.world, r.root, source, *solved.input.camera, hands,
                                     args.handImage, record, h);
                record["c5"] = args.smooth ? fitRecords[t] : bodyFitRecord(*fit, solved);
                if (plant) record["c6"] = plantRecord(*plant, t, fit->solver.rig(), r, Eigen::Vector3d::Zero());
                if (args.smooth)
                    record["c7"] = {{"largest_turn_deg", smoothChange[t][0]}, {"hips_move_m", smoothChange[t][1]},
                                    {"foot_lock_move_m", smoothChange[t][2]},
                                    {"cutoff_hz", hm::signal::MotionSmoothing{}.cutoffHz}};
            } else {
                h.posed = poseNative(*model, *transfer, g, g, root, source,
                                     handCamera(native->levelling[t].transpose(), transfer->heightRatio(),
                                                native->camera[t][1], root, source.camera),
                                     hands, args.handImage, record, h);
            }
            if (ball) {
                // Upright metres to the player model's: positions round the
                // hips scale with the model's leg length (so a ball at the
                // boot stays at the boot); heights stand on the model's floor.
                const double ratio = transfer->heightRatio();
                const double floorZ = root.z() - ratio * hips.z();
                auto toRender = [&](const json& p) {
                    return cv::Vec3d(root.x() + ratio * (p[0].get<double>() - hips.x()),
                                     root.y() + ratio * (p[1].get<double>() - hips.y()), floorZ + p[2].get<double>());
                };
                const json& bf = ball->frames[t];
                json out{{"state", bf.at("state")}};
                if (bf.contains("upright_m")) {
                    preview::SceneProp prop;
                    prop.kind = preview::SceneProp::Kind::Ball;
                    prop.at = toRender(bf["upright_m"]);
                    prop.at[2] = std::max(prop.at[2], floorZ + ball->radius);
                    prop.radius = ball->radius;
                    h.posed->props.push_back(prop);
                    out["upright_m"] = bf["upright_m"];
                    out["render_m"] = {prop.at[0], prop.at[1], prop.at[2]};
                    if (bf.contains("method")) out["method"] = bf["method"];
                }
                if (bf.contains("px")) {
                    const auto& px = bf["px"];
                    h.marks.push_back({true, {px[0].get<double>(), px[1].get<double>()}, px[2].get<double>(), 0,
                                       bf.at("state") == "bridged"});
                }
                json cones = json::array();
                for (const auto& c : ball->document.at("cones")) {
                    const auto& p = c.at("base_upright_m").at(t);
                    if (p.is_array()) {
                        preview::SceneProp prop;
                        prop.kind = preview::SceneProp::Kind::Cone;
                        prop.at = toRender(p);
                        prop.at[2] = floorZ;
                        prop.radius = c.at("radius_m").get<double>();
                        prop.height = c.at("height_m").get<double>();
                        const auto& rgb = c.at("colour_rgb");
                        prop.colour = {rgb[2].get<double>(), rgb[1].get<double>(), rgb[0].get<double>()};
                        h.posed->props.push_back(prop);
                        cones.push_back({prop.at[0], prop.at[1], prop.at[2]});
                    } else {
                        cones.push_back(nullptr);
                    }
                    if (c.contains("px") && c["px"].at(t).is_array()) {
                        const auto& q = c["px"][t];
                        h.marks.push_back({false, {q[0].get<double>(), q[1].get<double>()}, q[2].get<double>(),
                                           q[3].get<double>(), false});
                    }
                }
                out["cones_render_m"] = std::move(cones);
                record["ball"] = std::move(out);
                const std::string state = bf.at("state");
                h.ballStatus = state == "seen"      ? "Ball: seen (YOLOX), placed on the grass"
                               : state == "bridged" ? "Ball: hidden for a moment, filled in between sightings"
                                                    : "Ball: not seen near the player on this frame (not drawn)";
                if (state == "seen" && bf.value("method", "") == "size") h.ballStatus = "Ball: seen (YOLOX), off the ground";
            }
            logPosed(h, args.smooth ? "native_c7" : plant ? "native_c6" : fit ? "native_c5" : "native", record, index, rigSigns);
            if (!args.exportGlb.empty()) {
                const double seconds = source.ptsMs ? *source.ptsMs / 1000.0 : source.frame / fps;
                if (exported.times.empty()) exportStart = seconds;
                exported.times.push_back(seconds - exportStart);
                exported.frames.push_back(source.frame);
                exported.rotations.push_back(h.posed->skinRotations);
                exported.positions.push_back(h.posed->skinPositions);
            }
        } else if (model) {
            posePlayer(h, *model, record, index, rigSigns);
        }
        if (handVideo.isOpened())
            handVideo.write(handViews(*model, *h.posed, frame, source, record, native->levelling[t]));
        if (views.isOpened())
            views.write(meshViews(*model, *h.posed, index,
                                  !h.handStatus.empty() ? h.handStatus
                                  : args.smooth         ? "Native + smoothed (C7)"
                                  : plant               ? "Native + planted feet (C6)"
                                  : fit                 ? "Native + whole body (C5)"
                                  : transfer            ? "Native rotations (C4)"
                                                        : "C2 joint limits",
                                  viewScale));
        log << record.dump() << '\n';
        if (args.render) video.write(preview::render(frame, index, fps, view, noCamera.pitch(), {}, -1, &h, model));
    }
    std::cout << (last - first + 1) << " frames processed, body only\n";
    if (!args.exportGlb.empty()) exportAnimation(args, *model, *plant, exported);
    return 0;
}

Motion placeMotion(BodyMotion source, json document) {
    Motion m;
    std::string why;
    m.document = std::move(document);
    auto placed = BodyMotionLifter().place(source, &why);
    if (!placed) throw std::runtime_error("Cannot place the body on the pitch: " + why);
    m.source = std::move(source);
    m.placed = std::move(*placed);
    for (std::size_t i = 0; i < m.source.frames.size(); ++i) m.byFrame[m.source.frames[i].frame] = i;
    for (const char* name : {"HeadEnd", "LeftToeEnd", "RightToeEnd"})
        if (m.source.jointIndex(name) < 0)
            throw std::runtime_error(std::string("The body motion has no ") + name + " joint");
    return m;
}

/// Preserve the complete model result independently of the 22-joint view.
/// The input may predate timestamps, rotation channels or image observations.
void writeMotionRecord(Motion& motion, const std::filesystem::path& output) {
    if (std::filesystem::exists(output)) throw std::runtime_error("Motion record already exists");
    json frames = json::array();
    for (std::size_t i = 0; i < motion.source.frames.size(); ++i) {
        const auto& in = motion.source.frames[i];
        const auto& placed = motion.placed.frames.at(i);
        json row{{"frame", in.frame},
                 {"camera_source", in.camera.calibrated ? "calibrated" : "interpolated"},
                 {"pts_ms", in.ptsMs ? json(*in.ptsMs) : json(nullptr)},
                 {"placement", nullptr}};
        if (placed.placed) {
            json points = json::array(), shifts = json::array();
            for (std::size_t j = 0; j < in.jointsCamera.size(); ++j) {
                const auto& p = placed.joints.at(j);
                const auto& q = in.jointsCamera[j];
                const auto& cam = in.camera;
                const auto uv = projectThrough(cam, {p.x, p.y, p.z});
                if (!uv) throw std::runtime_error("Placed joint behind the camera");
                const double du = uv->x - (cam.principalX + cam.focalPx * q[0] / q[2]);
                const double dv = uv->y - (cam.principalY + cam.focalPx * q[1] / q[2]);
                points.push_back({p.x, p.y, p.z});
                shifts.push_back(std::hypot(du, dv));
            }
            row["placement"] = {{"joints_pitch_m", std::move(points)},
                                {"shift_from_model_px", std::move(shifts)},
                                {"depth_correction", placed.depthCorrection},
                                {"depth_from_contact", placed.depthFromContact}};
        }
        frames.push_back(std::move(row));
    }
    json record{{"schema", "kinetica.motion_record/1"},
                {"source", std::move(motion.document)},
                {"camera_axes", {"right", "down", "away"}},
                {"pitch_axes", {"length", "width", "up"}},
                {"body_scale", motion.placed.bodyScale},
                {"standing_height_m", motion.placed.standingHeight},
                {"frames", std::move(frames)}};
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(output);
    stream << record << '\n';
    stream.close();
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

// A replay consumes the measurements from the first pass, never a rendered
// motion log. Check the decoder and the source clip before using any row.
json replay(std::ifstream& input, const cv::Mat& frame, int index, double fps, double pts,
            CameraFrame& view, std::vector<preview::Player>& players, int& focus) {
    std::string line;
    json r;
    do {
        if (!std::getline(input, line))
            throw std::runtime_error("Measurements ended before frame " + std::to_string(index));
        r = json::parse(line);
    } while (r.at("frame").get<int>() < index);
    if (r.at("frame") != index || r.contains("motion") ||
        r.value("preview_schema", 0) != 1 || r.at("width") != frame.cols ||
        r.at("height") != frame.rows || r.at("fps") != fps ||
        r.at("pts_ms") != pts || r.at("fingerprint") != fingerprint(frame))
        throw std::runtime_error("Incompatible first-pass measurements at frame " +
                                 std::to_string(index));
    view.cut = r.at("cut");
    view.continued = r.at("continued");
    if (r.contains("grass_flow")) {
        const auto& flow = r.at("grass_flow");
        view.flowInliers = flow.at("inliers");
        view.flowErrorPx = flow.at("mean_error_px");
        view.flowAge = flow.at("gap_frames");
    }
    auto& fit = view.fit;
    fit.ok = r.at("calibrated");
    if (fit.ok) {
        const auto& c = r.at("camera");
        const auto& xyz = c.at("xyz_m");
        const auto& a = c.at("pan_tilt_roll_rad");
        const auto& q = c.at("principal_px");
        fit.pose = {xyz.at(0), xyz.at(1), xyz.at(2), a.at(0), a.at(1), a.at(2),
                    c.at("focal_px"), q.at(0), q.at(1)};
        fit.markingsExplained = r.at("markings_explained");
        fit.pitchToImage = Homography(r.at("pitch_to_image").get<std::array<double, 9>>());
        if (!fit.pose.isFinite() || !fit.pitchToImage.isValid())
            throw std::runtime_error("Invalid saved camera");
    }
    for (const auto& v : r.at("players")) {
        preview::Player player{};
        player.id = v.at("id");
        auto& body = player.body;
        body.groundMetres = {v.at("x_m"), v.at("y_m")};
        body.heightMetres = v.at("span_m");
        body.fromFeet = v.at("from_feet");
        if (!v.at("speed_m_s").is_null()) player.speed = v.at("speed_m_s").get<float>();
        player.errorPx = v.at("max_reprojection_px");
        for (int j = 0; j < COCO_KEYPOINTS; ++j) {
            const auto& uv = v.at("coco17_xy_score").at(j);
            player.pixels[j] = {{uv.at(0), uv.at(1)}, uv.at(2)};
            const auto& pt = v.at("coco17_xyz_m_score").at(j);
            if (!pt.is_null())
                body.joints[j] = {{pt.at(0), pt.at(1), pt.at(2)}, pt.at(3)};
        }
        players.push_back(player);
    }
    focus = r.at("focus").is_null() ? -1 : r.at("focus").get<int>();
    return r;
}

int run(const Args& args) {
    const auto started = std::chrono::steady_clock::now();
    cv::setNumThreads(args.workers);
    // Load the player model first, so a bad file stops the run before any work.
    std::unique_ptr<preview::PlayerModel> playerModel;
    if (!args.playerModel.empty()) {
        playerModel = std::make_unique<preview::PlayerModel>(args.playerModel.string(), args.rig, args.skinning);
        std::cout << "Player model: " << args.playerModel.string() << ", " << playerModel->triangleCount()
                  << " triangles, " << playerModel->height() << " m tall at rest\n";
    }
    std::optional<Motion> motion;
    std::optional<PitchNative> native;
    HandStates hands;
    std::optional<BodyFit> pitchFit;
    std::optional<Planting> plant;
    std::map<std::size_t, std::size_t> plantAt;   ///< motion frame -> planting entry
    if (args.nativePose && args.motion.empty()) throw std::runtime_error("--pose native needs --motion");
    if (!args.motion.empty()) {
        std::string why;
        json sourceFile;
        auto source = loadBodyMotion(args.motion, &why, &sourceFile);
        if (!source) throw std::runtime_error(why);
        if (source->bodyOnly) return runBodyOnly(args, *source, sourceFile, playerModel.get());
        if (args.smooth)
            throw std::runtime_error("--smooth on works on body-only clips so far; pitch (calibrated) clips are not smoothed yet");
        if (args.ground)
            throw std::runtime_error("--ground on is for body-only clips; a pitch clip stands on the calibrated grass");
        if (!args.exportGlb.empty())
            throw std::runtime_error("--export works on body-only clips so far; pitch (calibrated) clips are not exported yet");
        motion = placeMotion(std::move(*source), std::move(sourceFile));
        if (args.nativePose) {
            if (!playerModel)
                throw std::runtime_error("--pose native on a calibrated clip needs --player-model to show the rotations");
            native = pitchNative(*motion, *playerModel);
            std::cout << "Native rotations on the pitch: worst " << native->worstSavedMm << " mm from the saved joints, "
                      << native->worstPlacedMm << " mm from the placed joints, over " << native->placedFrames
                      << " placed frames; pelvis height ratio " << native->transfer.heightRatio() << "\n";
            if (args.solve) {
                pitchFit = bodyFit(motion->source, *playerModel);
                std::cout << "Whole-body constraints (C5) on; picture points are GEM-X's own keypoints\n";
            }
            if (args.plant) {
                // Plan over the placed frames; a gap or an unplaced frame starts a new shot.
                plant = planting(*playerModel, motion->source.fps, false);
                std::optional<int> previous;
                for (std::size_t at = 0; at < motion->source.frames.size(); ++at) {
                    const auto& placed = motion->placed.frames[at];
                    const auto joints = placed.placed ? kineticaJoints(motion->source, placed) : std::nullopt;
                    if (!joints) {
                        previous.reset();
                        continue;
                    }
                    const auto& hips = (*joints)[0];
                    const int frame = motion->source.frames[at].frame;
                    plantAt[at] = plant->obs.size();
                    addPlantFrame(*plant, native->transfer, native->transfer.transfer(native->rotation[at]),
                                  Eigen::Vector3d(hips.x, hips.y,
                                                  hips.z * native->transfer.heightRatio() / motion->placed.bodyScale),
                                  motion->source, placed.contact, frame, !previous || *previous != frame - 1);
                    previous = frame;
                }
                finishPlanting(*plant);
            }
        }
    }
#ifndef HM_HAS_ONNXRUNTIME
    throw std::runtime_error("MoveNet requires an ONNX Runtime build. Set ONNXRUNTIME_ROOT.");
#endif
    pose::PlayerDetectorConfig dc;
    if (args.reuse.empty()) dc.modelPath = modelFile(args, "yolox_s_coco.onnx");
    dc.format = pose::DetectorFormat::YOLOX;
    dc.inputScale = 1;
    dc.swapRB = false;
    dc.letterbox = true;
    dc.confidenceThreshold = 0.35f;
    dc.intraOpThreads = 1;
    pose::SinglePoseEstimatorConfig pc;
    if (args.reuse.empty()) pc.modelPath = modelFile(args, "movenet_thunder.onnx");
    pc.bboxPadding = 0.125f;
    pc.intraOpThreads = 1;
    pc.parallelMoveNet = args.workers > 1;
    pose::PlayerDetector detector(dc);
    pose::SinglePoseEstimator estimator(pc);
    std::ifstream previous;
    if (!args.reuse.empty()) {
        previous.open(args.reuse);
        if (!previous) throw std::runtime_error("Cannot open first-pass measurements");
    } else if (!detector.initialize() || !estimator.initialize())
        throw std::runtime_error(
            "Could not initialise the registered models. Verify their checksums.");

    if (args.requireCuda && (!detector.usingCuda() || !estimator.usingCuda()))
        throw std::runtime_error("--device cuda requires CUDA ONNX Runtime for both models and is incompatible with --reuse");

    Args range = args;
    if (motion) {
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
    if (std::filesystem::exists(mp4) || std::filesystem::exists(measurements) ||
        (motion && std::filesystem::exists(args.output / "motion_record.json")))
        throw std::runtime_error("Output already exists. Choose a fresh directory.");
    cv::VideoWriter pitchViews;
    if (args.meshViews && playerModel && motion &&
        !pitchViews.open((args.output / "mesh_views.mp4").string(),cv::VideoWriter::fourcc('m','p','4','v'),fps,{624,920}))
        throw std::runtime_error("Cannot open pitch mesh views");
    cv::VideoWriter video;
    if (args.render && !video.open(mp4.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                          cv::Size(preview::width, preview::height)))
        throw std::runtime_error("No MP4 video writer available");
    std::ofstream log;
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log.open(measurements);
    ShotCamera camera({}, args.useGrass);
    GroundLifter lifter;
    PlayerTrackStore history;
    pose::PoseTrackerConfig tc;
    tc.minHitsToConfirm = 1;
    tc.lostTimeout = 3;
    tc.iouWeight = 0.8f;
    tc.oksWeight = 0.2f;
    tc.reidWeight = 0;
    pose::PoseTracker tracker(tc);
    int detectedFrames = 0;
    int frames = 0, solved = 0, populated = 0, poses = 0, cuts = 0, segment = 0;
    int focus = -1;
    hm::skeleton::QuaternionTrack rigSigns;
    hm::skeleton::QuaternionTrack nativeSigns;   ///< native pitch rotations, continuous like the rig's
    cv::Mat frame;
    while ((!range.count || frames < range.count) && input.read(frame)) {
        const int index = range.start + frames;
        CameraFrame view;
        const auto& fit = view.fit;
        std::vector<preview::Player> players;
        json record;
        if (!args.reuse.empty()) {
            record = replay(previous, frame, index, fps, input.get(cv::CAP_PROP_POS_MSEC),
                            view, players, focus);
            if (args.focus >= 0) focus = args.focus;
        } else {
            // The detector reads the same immutable frame as the camera. Join it
            // before advancing the decoder. Tracking always runs in frame order.
            auto detected = std::async(args.workers > 1 ? std::launch::async : std::launch::deferred,
                                       [&] { return detector.detect(frame); });
            view = camera.update(frame);
            if (!view.continued) {
                history.clear();
                tracker.reset();
                focus = -1;
                if (fit.ok) ++segment;
            }

            record = {{"preview_schema", 1}, {"fps", fps}, {"width", frame.cols}, {"height", frame.rows},
                      {"frame", index},       {"time_s", index / fps},
                        {"cut", view.cut},      {"continued", view.continued},
                        {"calibrated", fit.ok}, {"players", json::array()}};
            record["camera_source"] = !fit.ok ? "refused" : view.flowInliers ? "grass_tracked"
                                       : view.continued ? "line_tracked" : "direct";
            if (view.flowInliers) {
                record["grass_flow"] = {{"inliers", view.flowInliers}, {"mean_error_px", view.flowErrorPx},
                                        {"gap_frames", view.flowAge}};
            }
            // The decoder's own timestamp for the frame it returned. Another tool
            // that seeks to `frame` must land on this same timestamp.
            record["pts_ms"] = input.get(cv::CAP_PROP_POS_MSEC);
            record["fingerprint"] = fingerprint(frame);
            // Every person box, calibrated or not: a stage that follows one player
            // needs the box on every frame, even where the camera is unknown.
            const auto detections = detected.get();
            if (!detections.empty()) ++detectedFrames;
            record["people_px"] = json::array();
            for (const auto& d : detections) {
                auto b = box(d.bbox);
                b.push_back(d.confidence);
                record["people_px"].push_back(b);
            }
            if (!fit.ok) {
                record["reason"] = fit.failureReason;
            } else {
                record["pitch_to_image"] = fit.pitchToImage.matrix();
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
                if (players.empty()) record["reason"] = "no reliable on-pitch poses";
            }
        }
        cuts += view.cut;
        solved += fit.ok;
        const bool focused = std::any_of(players.begin(), players.end(),
                                         [focus](const auto& x) { return x.id == focus; });
        record["focus"] = focused ? json(focus) : json(nullptr);

        std::optional<preview::MotionHero> hero;
        if (motion && motion->byFrame.count(index)) {
            const std::size_t at = motion->byFrame.at(index);
            const auto& source = motion->source.frames[at];
            const auto& placed = motion->placed.frames[at];
            if (source.ptsMs && std::abs(*source.ptsMs - record.at("pts_ms").get<double>()) > 0.5)
                throw std::runtime_error("Motion timestamp differs at frame " + std::to_string(index));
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
                if (playerModel) {
                    if (view.cut) {
                        rigSigns.reset(), nativeSigns.reset();
                        if (pitchFit) pitchFit->reset();
                        hands={};
                    }
                    if (native) {
                        // Native rotations on the pitch, moved onto the model's
                        // own skeleton (C4); the hips rise or drop with its legs.
                        const auto& rot = native->rotation[at];
                        const auto g = native->transfer.transfer(rot);
                        double hipsHeight = hips.z * native->transfer.heightRatio() / motion->placed.bodyScale;
                        // C6: the root change moves the body on the pitch; the
                        // solver works relative to the (moved) hips.
                        const auto planted = plant ? plantAt.find(at) : plantAt.end();
                        Eigen::Vector3d toSolver(hips.x, hips.y, 0);
                        if (planted != plantAt.end()) {
                            const Eigen::Vector3d& off = plant->plan.offset[planted->second];
                            toSolver += Eigen::Vector3d(off.x(), off.y(), 0);
                            hipsHeight += off.z();
                            h.ground = Vec2(static_cast<float>(toSolver.x()), static_cast<float>(toSolver.y()));
                            if (view.cut && !plant->breaks[planted->second]) m["c6_cut_inside_plan"] = true;
                        }
                        if (pitchFit) {
                            const auto solved = solveBody(*pitchFit, index, g, Eigen::Vector3d(0, 0, hipsHeight),
                                                          native->playback.camera[at], native->toPitch[at].transpose(),
                                                          native->transfer.heightRatio(), source,
                                                          planted != plantAt.end()
                                                              ? plantTargets(*plant, planted->second, toSolver)
                                                              : std::vector<hm::skeleton::PointTarget>{});
                            const auto& r = solved.result;
                            h.posed = poseNative(*playerModel, native->transfer, g, r.world, r.root, source,
                                                 *solved.input.camera, hands, args.handImage, m, h);
                            m["c5"] = bodyFitRecord(*pitchFit, solved);
                            if (planted != plantAt.end())
                                m["c6"] = plantRecord(*plant, planted->second, pitchFit->solver.rig(), r, toSolver);
                        } else {
                            h.posed = poseNative(
                                *playerModel, native->transfer, g, g, {0, 0, hipsHeight}, source,
                                handCamera(native->toPitch[at].transpose(), native->transfer.heightRatio(),
                                           native->playback.camera[at][1], {0, 0, hipsHeight}, source.camera),
                                hands, args.handImage, m, h);
                        }
                        h.nativePose = true;
                        h.rigLabel = planted != plantAt.end() ? "Native + planted feet (C6)"
                                     : pitchFit              ? "Native + whole body (C5)"
                                                             : "";
                        for (const auto& [joint, column] : native->playback.marks) {
                            const auto& p = native->position[at][static_cast<std::size_t>(joint)];
                            const Eigen::Vector3d e = p + 0.09 * rot[static_cast<std::size_t>(joint)].col(column);
                            h.twistMarks.emplace_back(local(Vec3(float(p.x()), float(p.y()), float(p.z()))),
                                                      local(Vec3(float(e.x()), float(e.y()), float(e.z()))));
                        }
                        std::vector<Eigen::Quaterniond> turns;
                        for (const auto& r : rot) turns.push_back(Eigen::Quaterniond(r).normalized());
                        turns = nativeSigns.next(index, std::move(turns));
                        json localRot = json::array(), world = json::array(), positions = json::array();
                        for (std::size_t j = 0; j < rot.size(); ++j) {
                            const auto q = hm::skeleton::toWxyz(native->playback.local[at][j]);
                            localRot.push_back({q[0], q[1], q[2], q[3]});
                            const auto w = hm::skeleton::toWxyz(turns[j]);
                            world.push_back({w[0], w[1], w[2], w[3]});
                            const auto& p = native->position[at][j];
                            positions.push_back({p.x(), p.y(), p.z()});
                        }
                        m["native"] = {{"joints", "SOMA public skeleton, virtual Root first"},
                                       {"local_wxyz", std::move(localRot)},
                                       {"pitch_wxyz", std::move(world)},
                                       {"pitch_m", std::move(positions)},
                                       {"check_vs_saved_mm", native->playback.checkMm[at]},
                                       {"check_vs_placed_mm", native->placedMm[at]}};
                        logPosed(h, plant ? "native_c6" : pitchFit ? "native_c5" : "native", m, index, rigSigns);
                    } else {
                        posePlayer(h, *playerModel, m, index, rigSigns);
                    }
                }
                if (pitchViews.isOpened() && h.posed)
                    pitchViews.write(meshViews(*playerModel,*h.posed,index,h.handStatus.empty()?"Placed":h.handStatus));
                hero = std::move(h);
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
        if (args.render) video.write(preview::render(frame, index, fps, view, camera.pitch(), players, focus,
                                    hero ? &*hero : nullptr, playerModel.get()));
        ++frames;
        populated += !players.empty();
        poses += static_cast<int>(players.size());
    }
    log.close();
    video.release();
    std::cout << frames << " frames, " << cuts << " cuts, " << solved << " calibrated, "
              << populated << " with poses, " << poses << " total lifts\n";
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
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    std::cout << "Preview took " << elapsed << " s (" << frames / elapsed
              << " frames/s, workers=" << args.workers << ")\n";
    if (!frames || (range.count && frames < range.count))
        throw std::runtime_error("Input ended before the requested frames were decoded");
    if (args.bodyInput) {
        if (!detectedFrames) throw std::runtime_error("No player detections for body reconstruction");
        std::cout << detectedFrames << " frames with person boxes for GEM-X\n";
        return 0;
    }
    if (!poses) throw std::runtime_error("No accepted lifts. See frames.jsonl for refusals.");
    if (motion) writeMotionRecord(*motion, args.output / "motion_record.json");
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 1 || std::string(argv[1]) == "--help") {
        std::cout << "kinetica_preview --place-only MOTION_JSON OUTPUT_JSON\n"
                     "kinetica_preview VIDEO OUTPUT_DIR [--models DIR] [--start FRAME] "
                     "[--camera grass|lines] [--device auto|cuda] [--reuse FRAMES_JSONL] [--workers 1..32] [--video on|off] [--measure body] [--frames COUNT] [--focus LOCAL_ID] [--motion MOTION_JSON] [--player-model RIGGED_GLB] [--rig c1|c2] [--pose positions|native] [--skinning dq|linear] [--mesh-views on|off] [--hand-image on|off]\n";
        return argc == 1 ? 2 : 0;
    }
    if (std::string(argv[1]) == "--place-only") {
        if (argc != 4) throw std::invalid_argument("Expected --place-only MOTION_JSON OUTPUT_JSON");
        json document;
        std::string why;
        auto source = loadBodyMotion(argv[2], &why, &document);
        if (!source) throw std::runtime_error(why);
        auto motion = placeMotion(std::move(*source), std::move(document));
        writeMotionRecord(motion, argv[3]);
        std::cout << motion.source.frames.size() << " frames, " << motion.source.jointNames.size()
                  << " source joints, " << motion.placed.placedFrames << " frames placed\n";
        return 0;
    }
    return run(parse(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "Preview failed: " << e.what() << '\n';
    return 1;
}
