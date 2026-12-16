#include "AppResult.h"

#include <cstdio>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace hm::app {

const std::array<const char*, kBodyJoints> kBodyJointNames{
    "Hips",         "Spine",     "Spine1",       "Spine2",    "Neck",      "Head",     "LeftShoulder", "LeftArm",
    "LeftForeArm",  "LeftHand",  "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg",
    "LeftFoot",     "LeftToeBase", "RightUpLeg", "RightLeg",  "RightFoot", "RightToeBase"};
const std::array<int, kBodyJoints> kBodyJointParents{-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20};

namespace {

std::string readAll(const fs::path& p) {
    std::ifstream in(p);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

bool starts(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

} // namespace

bool Result::planted(std::size_t k, int side) const {
    if (k >= frames.size()) return false;
    const auto& s = frames[k].foot[static_cast<std::size_t>(side)];
    return s == "stance" || s == "toe_pivot";
}

std::optional<Result> Result::load(const fs::path& dirIn, std::string* why) {
    try {
        return loadOrThrow(dirIn, why);
    } catch (const std::exception& e) {
        if (why) *why = std::string("could not read ") + dirIn.string() + ": " + e.what();
        return std::nullopt;
    }
}

std::optional<Result> Result::loadOrThrow(const fs::path& dirIn, std::string* why) {
    auto refuse = [&](const std::string& w) -> std::optional<Result> {
        if (why) *why = w;
        return std::nullopt;
    };
    if (!fs::is_directory(dirIn)) return refuse("not a folder: " + dirIn.string());
    Result r;
    r.dir = fs::absolute(dirIn);
    r.clip = r.dir / "clip.mp4";
    r.anim = r.dir / "animation";
    for (const auto& e : fs::directory_iterator(r.dir))
        if (e.path().extension() == ".glb") r.glb = e.path();
    if (r.glb.empty()) return refuse("no game file (.glb) in " + r.dir.string());
    if (!fs::exists(r.anim / "frames.jsonl")) return refuse("no animation/frames.jsonl in " + r.dir.string());
    r.video = r.glb.stem().string();

    // The animation, frame by frame.
    std::ifstream rows(r.anim / "frames.jsonl");
    std::string line;
    while (std::getline(rows, line)) {
        const json j = json::parse(line);
        if (!j.contains("rig_local_m")) continue;
        ResultFrame f;
        f.frame = j.at("frame").get<int>();
        f.time = j.value("time_s", 0.0);
        const auto& p = j.at("rig_local_m");
        const auto& q = j.at("rig_rotations_wxyz");
        if (p.size() != kBodyJoints || q.size() != kBodyJoints) return refuse("frame " + std::to_string(f.frame) + " has no 22-joint body");
        for (int k = 0; k < kBodyJoints; ++k) {
            for (int a = 0; a < 3; ++a) f.joints[k][a] = p[k][a].get<double>();
            for (int a = 0; a < 4; ++a) f.rotations[k][a] = q[k][a].get<double>();
        }
        if (j.contains("c6") && j["c6"].contains("state"))
            for (int s = 0; s < 2; ++s) f.foot[s] = j["c6"]["state"][s].get<std::string>();
        if (j.contains("grounding")) f.groundShiftM = j["grounding"].value("shift_m", 0.0);
        if (j.contains("box_px") && j["box_px"].size() == 4)
            for (int a = 0; a < 4; ++a) f.box[a] = j["box_px"][a].get<double>();
        r.frames.push_back(std::move(f));
    }
    if (r.frames.empty()) return refuse("the animation has no frames");

    // What GEM-X ran with.
    if (fs::exists(r.dir / "motion.json")) {
        std::ifstream in(r.dir / "motion.json");
        const json m = json::parse(in);
        r.model = m.value("model", json::object());
        r.restHeightM = m.value("rest_standing_height_m", 0.0);
        if (m.contains("diagnostics")) r.fitPxMedian = m["diagnostics"].value("reprojection_px_median", 0.0);
        if (m.contains("video")) {
            r.fps = m["video"].value("fps", 30.0);
            r.clipWidth = m["video"].value("width", 0);
            r.clipHeight = m["video"].value("height", 0);
        }
    }

    // Stage logs.
    for (const char* name : {"people.log", "gemx.log", "animation.log", "check.log"}) {
        const fs::path p = r.dir / name;
        if (!fs::exists(p)) continue;
        r.logs.push_back(std::string("== ") + name);
        std::ifstream in(p);
        while (std::getline(in, line)) r.logs.push_back(line);
    }
    {
        std::ifstream in(r.dir / "animation.log");
        while (std::getline(in, line)) {
            if (starts(line, "Grounding:")) {
                r.grounding = line;
                int a = 0, b = 0;
                const auto at = line.find("frames ", line.rfind(';'));
                if (at != std::string::npos && std::sscanf(line.c_str() + at, "frames %d-%d", &a, &b) == 2)
                    r.airborne = std::array<int, 2>{a, b};
            } else if (starts(line, "Foot planting")) r.planting = line;
            else if (starts(line, "Smoothing")) r.smoothing = line;
            else if (starts(line, "Foot lock")) r.footLock = line;
            else if (starts(line, "Floor:")) r.floor = line;
            else if (starts(line, "Game export:")) r.exportLine = line;
        }
    }
    const std::string check = readAll(r.dir / "check.log");
    const auto a = check.find('{'), b = check.rfind('}');
    if (a != std::string::npos && b != std::string::npos && b > a) {
        r.check = json::parse(check.substr(a, b - a + 1), nullptr, false);
        if (r.check.is_discarded()) r.check = json();
        r.checkPassed = check.find("OK:") != std::string::npos;
        if (r.check.is_object()) r.rootMode = r.check.value("root_mode", "");
    }
    return r;
}

} // namespace hm::app
