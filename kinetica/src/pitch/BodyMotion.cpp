#include "Kinetica/pitch/BodyMotion.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace hm::pitch {

using json = nlohmann::json;

namespace {

struct Invalid {
    std::string why;
};

[[noreturn]] void fail(const std::string& why) {
    throw Invalid{why};
}

double number(const json& value, const char* what) {
    if (!value.is_number()) fail(std::string(what) + " is not a number");
    const double v = value.get<double>();
    if (!std::isfinite(v)) fail(std::string(what) + " is not finite");
    return v;
}

std::array<double, 3> triple(const json& value, const char* what) {
    if (!value.is_array() || value.size() != 3) fail(std::string(what) + " is not 3 numbers");
    return {number(value[0], what), number(value[1], what), number(value[2], what)};
}

MotionCamera readCamera(const json& c, int frame) {
    const std::string where = "frame " + std::to_string(frame) + " camera";
    MotionCamera camera;
    camera.calibrated = c.at("calibrated").get<bool>();
    camera.focalPx = number(c.at("focal_px"), "focal length");
    if (camera.focalPx <= 0.0) fail(where + " has no focal length");
    const auto& principal = c.at("principal_px");
    if (!principal.is_array() || principal.size() != 2) fail(where + " principal point is not 2 numbers");
    camera.principalX = number(principal[0], "principal point");
    camera.principalY = number(principal[1], "principal point");
    camera.centre = triple(c.at("xyz_m"), "camera centre");
    const auto& r = c.at("world_to_camera");
    if (!r.is_array() || r.size() != 9) fail(where + " rotation is not 9 numbers");
    for (int i = 0; i < 9; ++i) camera.worldToCamera[i] = number(r[i], "camera rotation");
    // A rotation has orthonormal rows and does not mirror the picture.
    const auto& m = camera.worldToCamera;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            const double d = m[a * 3] * m[b * 3] + m[a * 3 + 1] * m[b * 3 + 1] + m[a * 3 + 2] * m[b * 3 + 2];
            if (std::abs(d - (a == b ? 1.0 : 0.0)) > 1e-4) fail(where + " is not a rotation");
        }
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (det < 0.0) fail(where + " mirrors the picture");
    return camera;
}

BodyMotion read(const json& root) {
    if (!root.is_object() || root.value("schema", std::string{}) != BODY_MOTION_SCHEMA)
        fail(std::string("not a body-motion file (expected schema ") + BODY_MOTION_SCHEMA + ")");
    BodyMotion motion;
    const auto& video = root.at("video");
    motion.fps = number(video.at("fps"), "video fps");
    motion.width = video.at("width").get<int>();
    motion.height = video.at("height").get<int>();
    motion.bodyOnly = root.value("body_only", false);
    if (motion.fps <= 0.0 || motion.width <= 0 || motion.height <= 0) fail("video size or rate is missing");

    motion.jointNames = root.at("joint_names").get<std::vector<std::string>>();
    if (motion.jointNames.empty()) fail("no joints");
    if (std::set<std::string>(motion.jointNames.begin(), motion.jointNames.end()).size() !=
        motion.jointNames.size())
        fail("a joint name appears twice");
    motion.contactJoints = root.at("contact_joints").get<std::vector<std::string>>();
    for (const auto& name : motion.contactJoints)
        if (motion.jointIndex(name) < 0) fail("contact joint " + name + " is not a joint");

    motion.restStandingHeight = number(root.at("rest_standing_height_m"), "standing height");
    if (motion.restStandingHeight <= 0.0) fail("standing height is not positive");
    for (const auto& [name, value] : root.at("rest_height_above_sole_m").items()) {
        if (motion.jointIndex(name) < 0) fail("rest height given for unknown joint " + name);
        motion.restHeightAboveSole.emplace_back(name, number(value, "rest height above sole"));
    }

    const auto& frames = root.at("frames");
    if (!frames.is_array() || frames.empty()) fail("no frames");
    const bool timed = frames.front().contains("pts_ms");
    for (const auto& f : frames) {
        BodyMotionFrame frame;
        const auto& id = f.at("frame");
        if (!id.is_number_integer() || id < 0 || id > std::numeric_limits<int>::max())
            fail("invalid source frame index");
        frame.frame = id.get<int>();
        if (!motion.frames.empty() && frame.frame <= motion.frames.back().frame)
            fail("frames are out of order at frame " + std::to_string(frame.frame));
        const std::string where = "frame " + std::to_string(frame.frame);
        if (timed != f.contains("pts_ms")) fail(where + " inconsistent timestamp coverage");
        if (timed) {
            frame.ptsMs = number(f.at("pts_ms"), "timestamp");
            if (!motion.frames.empty() && *frame.ptsMs <= *motion.frames.back().ptsMs)
                fail(where + " timestamp did not increase");
        }
        const auto& box = f.at("box_px");
        if (!box.is_array() || box.size() != 4) fail(where + " box is not 4 numbers");
        const double x0 = number(box[0], "box"), y0 = number(box[1], "box");
        const double x1 = number(box[2], "box"), y1 = number(box[3], "box");
        if (x1 <= x0 || y1 <= y0) fail(where + " box is empty");
        frame.box = BBox{static_cast<float>(x0), static_cast<float>(y0), static_cast<float>(x1 - x0),
                         static_cast<float>(y1 - y0), 1.0f};
        const auto& source = f.at("box_source");
        if (source != "detected" && source != "interpolated")
            fail(where + " has unknown box_source");
        frame.boxDetected = source == "detected";
        frame.camera = readCamera(f.at("camera"), frame.frame);

        const auto& joints = f.at("joints_cam_m");
        if (!joints.is_array() || joints.size() != motion.jointNames.size())
            fail(where + " has " + std::to_string(joints.size()) + " joints, expected " +
                 std::to_string(motion.jointNames.size()));
        frame.jointsCamera.reserve(joints.size());
        for (const auto& j : joints) {
            const auto p = triple(j, "joint");
            if (p[2] <= 0.0) fail(where + " has a joint behind the camera");
            frame.jointsCamera.push_back(p);
        }
        if (motion.bodyOnly) {
            if (frame.camera.calibrated) fail(where + " claims a calibrated camera in a body-only file");
            if (!f.contains("joints_upright_m") || f["joints_upright_m"].size() != motion.jointNames.size())
                fail(where + " has no upright joints, which a body-only file needs");
            for (const auto& j : f["joints_upright_m"]) frame.jointsUpright.push_back(triple(j, "upright joint"));
        }
        const auto& contact = f.at("contact_prob");
        if (!contact.is_array() || contact.size() != motion.contactJoints.size())
            fail(where + " contact list has the wrong length");
        for (const auto& c : contact) {
            const double p = number(c, "contact probability");
            if (p < 0.0 || p > 1.0) fail(where + " contact probability is outside 0..1");
            frame.contact.push_back(static_cast<float>(p));
        }
        motion.frames.push_back(std::move(frame));
    }
    return motion;
}

} // namespace

std::optional<Vec2> projectThrough(const MotionCamera& camera, const std::array<double, 3>& world) {
    const auto& m = camera.worldToCamera;
    const double dx = world[0] - camera.centre[0];
    const double dy = world[1] - camera.centre[1];
    const double dz = world[2] - camera.centre[2];
    const double x = m[0] * dx + m[1] * dy + m[2] * dz;
    const double y = m[3] * dx + m[4] * dy + m[5] * dz;
    const double z = m[6] * dx + m[7] * dy + m[8] * dz;
    if (!(z > 1e-6)) return std::nullopt;
    return Vec2{static_cast<float>(camera.focalPx * x / z + camera.principalX),
                static_cast<float>(camera.focalPx * y / z + camera.principalY)};
}

int BodyMotion::jointIndex(std::string_view name) const {
    for (std::size_t i = 0; i < jointNames.size(); ++i)
        if (jointNames[i] == name) return static_cast<int>(i);
    return -1;
}

std::optional<double> BodyMotion::heightAboveSole(std::string_view joint) const {
    for (const auto& [name, value] : restHeightAboveSole)
        if (name == joint) return value;
    return std::nullopt;
}

static std::optional<BodyMotion> decode(const std::string& text, std::string* error, json* document) {
    try {
        auto root = json::parse(text);
        auto motion = read(root);
        if (document) *document = std::move(root);
        return motion;
    } catch (const Invalid& invalid) {
        if (error) *error = invalid.why;
    } catch (const json::exception& e) {
        if (error) *error = std::string("malformed body-motion file: ") + e.what();
    }
    return std::nullopt;
}

std::optional<BodyMotion> parseBodyMotion(const std::string& text, std::string* error) {
    return decode(text, error, nullptr);
}

std::optional<BodyMotion> loadBodyMotion(const std::filesystem::path& path, std::string* error,
                                         json* document) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "cannot open " + path.string();
        return std::nullopt;
    }
    std::ostringstream text;
    text << in.rdbuf();
    auto motion = decode(text.str(), error, document);
    if (!motion && error) *error = path.string() + ": " + *error;
    return motion;
}

} // namespace hm::pitch
