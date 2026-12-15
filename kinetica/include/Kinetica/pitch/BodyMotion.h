#pragma once

#include "Kinetica/core/Types.h"

#include <nlohmann/json_fwd.hpp>
#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hm::pitch {

/// The format tools/kinetica_gemx.py writes.
inline constexpr const char* BODY_MOTION_SCHEMA = "kinetica.body_motion/1";

/// The camera one frame was seen through. A pitch point X, in metres, has
/// camera coordinates worldToCamera * (X - centre): x to the right of the
/// picture, y down it, z away from the lens. It lands on the pixel
/// (focalPx * x / z + principalX, focalPx * y / z + principalY).
struct MotionCamera {
    /// False when calibration failed on this frame and the camera was filled
    /// in from its calibrated neighbours. That is good enough as a hint to the
    /// body model, but not for putting the body on the pitch, so such frames
    /// are never placed.
    bool calibrated = false;
    double focalPx = 0.0;
    double principalX = 0.0;
    double principalY = 0.0;
    std::array<double, 3> centre{};          ///< pitch metres, Z up
    std::array<double, 9> worldToCamera{};   ///< rotation, row-major
};

/// Where a pitch point lands in the picture, or nothing if it is behind the
/// camera.
std::optional<Vec2> projectThrough(const MotionCamera& camera, const std::array<double, 3>& world);

/// One frame of one player's body, as the 3D body model saw it.
struct BodyMotionFrame {
    int frame = 0;            ///< frame number in the source video
    std::optional<double> ptsMs;  ///< Decoder timestamp, absent on early files
    BBox box;                 ///< the player's box, pixels
    bool boxDetected = true;  ///< false: bridged between two detections
    MotionCamera camera;
    /// Joints in the camera's own axes, in metres, in BodyMotion::jointNames
    /// order. Their size and distance are the model's estimate; only their
    /// direction from the camera is measured.
    std::vector<std::array<double, 3>> jointsCamera;
    /// Body-only files: the same joints stood on a floor with no pitch. Metres;
    /// x away from the camera, y to its left, z up from the floor; x and y are
    /// relative to the hips. "Up" is the body model's estimate. Empty otherwise.
    std::vector<std::array<double, 3>> jointsUpright;
    /// How likely each contact joint (BodyMotion::contactJoints) is to be
    /// planted — still, rather than moving — on this frame, 0 to 1.
    std::vector<float> contact;
};

/// One player's body, frame by frame, as written by tools/kinetica_gemx.py.
struct BodyMotion {
    /// True when the shot had no calibrated camera: the file holds the body's
    /// pose only. It cannot be placed on the pitch, and its lens was assumed.
    bool bodyOnly = false;
    double fps = 0.0;
    int width = 0;
    int height = 0;
    std::vector<std::string> jointNames;
    /// The joint each contact probability describes, e.g. "LeftFoot".
    std::vector<std::string> contactJoints;
    /// The model's body standing upright: its height, and how far each foot
    /// joint sits above the sole of the foot, in the model's metres.
    double restStandingHeight = 0.0;
    std::vector<std::pair<std::string, double>> restHeightAboveSole;
    std::vector<BodyMotionFrame> frames;

    /// Index of a joint in jointNames, or -1.
    int jointIndex(std::string_view name) const;
    std::optional<double> heightAboveSole(std::string_view joint) const;
};

/// If supplied, document receives the complete validated input for lossless
/// export, including model fields that the pitch solver does not use.
/// Reads a body-motion file. Returns nothing, and says why, when the file is
/// missing, is another format, or does not hold together: joint lists of the
/// wrong length, frames out of order, a camera that is not a rotation, a
/// joint behind the camera, or a body-only file that claims a calibrated
/// camera or lacks its upright joints.
std::optional<BodyMotion> loadBodyMotion(const std::filesystem::path& path,
                                         std::string* error = nullptr,
                                         nlohmann::json* document = nullptr);
std::optional<BodyMotion> parseBodyMotion(const std::string& text, std::string* error = nullptr);

} // namespace hm::pitch
