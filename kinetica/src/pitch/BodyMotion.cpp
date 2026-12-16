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

template <std::size_t N>
std::array<double, N> fixed(const json& value, const std::string& what) {
    if (!value.is_array() || value.size() != N)
        fail(what + " has " + std::to_string(value.is_array() ? value.size() : 0) + " values, expected " +
             std::to_string(N));
    std::array<double, N> out{};
    for (std::size_t i = 0; i < N; ++i) out[i] = number(value[i], what.c_str());
    return out;
}

NativeSomaSample readNative(const json& f, const std::string& where) {
    NativeSomaSample s;
    const auto& p = f.at("soma_incam");
    if (!p.is_object()) fail(where + " soma_incam is not an object");
    s.globalOrient = fixed<3>(p.at("global_orient"), where + " global_orient");
    s.bodyPose = fixed<NativeSomaSample::kBodyPose>(p.at("body_pose"), where + " body_pose");
    s.transl = fixed<3>(p.at("transl"), where + " transl");
    s.identityCoeffs = fixed<NativeSomaSample::kIdentity>(p.at("identity_coeffs"), where + " identity_coeffs");
    s.scaleParams = fixed<NativeSomaSample::kScale>(p.at("scale_params"), where + " scale_params");
    if (s.transl[2] <= 0.0) fail(where + " native hips are behind the camera");
    const auto& obs = f.at("observations_px_score");
    if (!obs.is_array() || obs.size() != somaJointNames().size())
        fail(where + " observations_px_score is not one row per SOMA joint");
    s.observationsPx.reserve(obs.size());
    for (const auto& o : obs) {
        const auto v = triple(o, "observation");
        if (v[2] < 0.0) fail(where + " has a negative observation score");
        s.observationsPx.push_back(v);
    }
    return s;
}

std::array<double, 9> rotation9(const json& value, const std::string& what) {
    const auto m = fixed<9>(value, what);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            const double d = m[a * 3] * m[b * 3] + m[a * 3 + 1] * m[b * 3 + 1] + m[a * 3 + 2] * m[b * 3 + 2];
            if (std::abs(d - (a == b ? 1.0 : 0.0)) > 1e-5) fail(what + " is not a rotation");
        }
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (det < 0.0) fail(what + " is a mirror, not a rotation");
    return m;
}

SomaRest readSomaRest(const json& r) {
    SomaRest rest;
    if (r.at("public_joint_names").get<std::vector<std::string>>().front() != "Root")
        fail("soma_rest must start with the virtual Root");
    std::vector<std::string> names = r.at("public_joint_names").get<std::vector<std::string>>();
    names.erase(names.begin());
    if (names != somaJointNames()) fail("soma_rest joints are not SOMA-77 in GEM-X order");
    rest.parents = r.at("public_parents").get<std::vector<int>>();
    const std::size_t n = somaJointNames().size() + 1;
    if (rest.parents.size() != n) fail("soma_rest parents have the wrong length");
    // Root is its own parent in SOMA's list; Kinetica writes -1 at the boundary.
    if (rest.parents[0] != 0 && rest.parents[0] != -1) fail("soma_rest Root has a parent");
    rest.parents[0] = -1;
    for (std::size_t j = 1; j < n; ++j)
        if (rest.parents[j] != somaJointParents()[j - 1] + 1) fail("soma_rest parents are not SOMA-77's");
    const auto& orient = r.at("joint_orient");
    const auto& offsets = r.at("rest_offsets_m");
    if (!orient.is_array() || orient.size() != n || !offsets.is_array() || offsets.size() != n)
        fail("soma_rest needs one orientation and one offset per public joint");
    for (std::size_t j = 0; j < n; ++j) {
        rest.orient.push_back(rotation9(orient[j], "soma_rest joint_orient " + std::to_string(j)));
        rest.offsets.push_back(triple(offsets[j], "soma_rest offset"));
    }
    return rest;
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
    if (root.contains("joint_parents")) {
        motion.jointParents = root.at("joint_parents").get<std::vector<int>>();
        if (motion.jointParents.size() != motion.jointNames.size())
            fail("joint_parents has " + std::to_string(motion.jointParents.size()) + " entries for " +
                 std::to_string(motion.jointNames.size()) + " joints");
        // Exactly one root, and every parent listed before its child: no cycles.
        for (std::size_t j = 0; j < motion.jointParents.size(); ++j) {
            const int p = motion.jointParents[j];
            if (j == 0 ? p != -1 : (p < 0 || p >= static_cast<int>(j)))
                fail("joint_parents is not a tree in parent-first order at " + motion.jointNames[j]);
        }
    }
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
    motion.hasNative = frames.front().contains("soma_incam");
    if (motion.hasNative) {
        if (motion.jointNames != somaJointNames())
            fail("native SOMA parameters need the SOMA-77 joints in GEM-X order");
        if (motion.jointParents != somaJointParents())
            fail("native SOMA parameters need SOMA-77 joint_parents");
        if (!timed) fail("native SOMA parameters need decoder timestamps (pts_ms)");
        if (root.contains("soma_rest")) motion.somaRest = readSomaRest(root.at("soma_rest"));
    } else if (root.contains("soma_rest")) {
        fail("soma_rest without native SOMA parameters");
    }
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
            if (f.contains("upright_from_camera")) {
                const auto& l = f.at("upright_from_camera");
                frame.uprightFromCamera = BodyMotionFrame::Levelling{
                    rotation9(l.at("rotation"), where + " levelling rotation"), triple(l.at("offset_m"), "levelling offset")};
                const auto& r = frame.uprightFromCamera->rotation;
                const auto& o = frame.uprightFromCamera->offset;
                // Straight-line distance per joint, the same rule as every other joint check.
                for (std::size_t j = 0; j < frame.jointsCamera.size(); ++j) {
                    const auto& c = frame.jointsCamera[j];
                    const auto& u = frame.jointsUpright[j];
                    double squared = 0;
                    for (int a = 0; a < 3; ++a) {
                        const double d = r[a * 3] * c[0] + r[a * 3 + 1] * c[1] + r[a * 3 + 2] * c[2] + o[a] - u[a];
                        squared += d * d;
                    }
                    if (!(std::sqrt(squared) <= 1e-4))
                        fail(where + " levelling does not turn the camera joints into the upright joints");
                }
            }
        }
        const auto& contact = f.at("contact_prob");
        if (!contact.is_array() || contact.size() != motion.contactJoints.size())
            fail(where + " contact list has the wrong length");
        for (const auto& c : contact) {
            const double p = number(c, "contact probability");
            if (p < 0.0 || p > 1.0) fail(where + " contact probability is outside 0..1");
            frame.contact.push_back(static_cast<float>(p));
        }
        if (f.contains("soma_incam") != motion.hasNative ||
            f.contains("observations_px_score") != motion.hasNative)
            fail(where + ": native SOMA parameters are on some frames but not others");
        if (motion.hasNative) frame.native = readNative(f, where);
        motion.frames.push_back(std::move(frame));
    }
    return motion;
}

} // namespace

namespace {

struct SomaLayout {
    std::vector<std::string> names;
    std::vector<int> parents;
};

// Mirrors tools/rig/native.py, which the Python writer checks against GEM-X.
SomaLayout buildSomaLayout() {
    SomaLayout s;
    const auto chain = [&s](int parent, std::initializer_list<std::string> joints) {
        for (const auto& name : joints) {
            s.names.push_back(name);
            s.parents.push_back(parent);
            parent = static_cast<int>(s.names.size()) - 1;
        }
        return parent;
    };
    chain(-1, {"Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd"});
    for (const char* name : {"Jaw", "LeftEye", "RightEye"}) chain(6, {name});
    for (const std::string side : {"Left", "Right"}) {
        const int hand = chain(3, {side + "Shoulder", side + "Arm", side + "ForeArm", side + "Hand"});
        for (const std::string finger : {"Thumb", "Index", "Middle", "Ring", "Pinky"}) {
            const std::string base = side + "Hand" + finger;
            if (finger == "Thumb")
                chain(hand, {base + "1", base + "2", base + "3", base + "End"});
            else
                chain(hand, {base + "1", base + "2", base + "3", base + "4", base + "End"});
        }
    }
    for (const std::string side : {"Left", "Right"})
        chain(0, {side + "Leg", side + "Shin", side + "Foot", side + "ToeBase", side + "ToeEnd"});
    return s;
}

const SomaLayout& somaLayout() {
    static const SomaLayout layout = buildSomaLayout();
    return layout;
}

} // namespace

const std::vector<std::string>& somaJointNames() { return somaLayout().names; }
const std::vector<int>& somaJointParents() { return somaLayout().parents; }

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
