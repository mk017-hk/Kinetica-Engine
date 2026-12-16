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

/// The SOMA-77 skeleton GEM-X reports, in its file order, without the
/// asset's extra Root above Hips (tools/rig/native.py builds the same list).
/// Parents are indices into the same list; Hips has -1.
const std::vector<std::string>& somaJointNames();
const std::vector<int>& somaJointParents();

/// GEM-X's own body parameters for one frame, exactly as written, before any
/// conversion to positions. Angles are axis-angle in radians; transl is in
/// metres in the camera's axes (x right, y down, z away). body_pose holds one
/// axis-angle per SOMA joint after Hips, in somaJointNames() order. These are
/// relative to SOMA's T-pose joint orientation, not absolute local rotations.
struct NativeSomaSample {
    static constexpr std::size_t kBodyPose = 228;   ///< 76 joints x 3
    static constexpr std::size_t kIdentity = 128;
    static constexpr std::size_t kScale = 57;
    std::array<double, 3> globalOrient{};
    std::array<double, kBodyPose> bodyPose{};
    std::array<double, 3> transl{};
    std::array<double, kIdentity> identityCoeffs{};
    std::array<double, kScale> scaleParams{};
    /// The 2D observation GEM-X fitted to, per SOMA joint: pixel x, pixel y
    /// and the keypoint model's score.
    std::vector<std::array<double, 3>> observationsPx;
};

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
    /// GEM-X's native parameters. Present on every frame or on none.
    std::optional<NativeSomaSample> native;
    /// Body-only files: how jointsCamera became jointsUpright, as written.
    /// upright = rotation * camera + offset; rotation row-major, its rows the
    /// upright x, y, z axes in camera coordinates. Absent on older files.
    struct Levelling {
        std::array<double, 9> rotation{};
        std::array<double, 3> offset{};
    };
    std::optional<Levelling> uprightFromCamera;
};

/// The skeleton GEM-X's native rotations are played on, as the writer saved
/// it from SOMA: virtual Root first, then the 77 joints. joint_orient is O
/// (row-major), rest_offsets the joint's position in its parent's frame.
struct SomaRest {
    std::vector<int> parents;                     ///< Root -1
    std::vector<std::array<double, 9>> orient;
    std::vector<std::array<double, 3>> offsets;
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
    /// Parent of each joint (index into jointNames, -1 for the root). Empty
    /// on older files that did not record it.
    std::vector<int> jointParents;
    /// True when every frame carries GEM-X's native parameters. Older
    /// position-only files are false and can only drive the C1/C2 rigs.
    bool hasNative = false;
    /// SOMA's rest skeleton for native playback. Only with hasNative, and
    /// absent on native files written before it was saved.
    std::optional<SomaRest> somaRest;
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
/// camera or lacks its upright joints. Native SOMA parameters are refused
/// when only some frames have them, when the joints are not SOMA-77 in
/// order with the right parents, when frames lack decoder timestamps, or
/// when any value is the wrong length or not finite.
std::optional<BodyMotion> loadBodyMotion(const std::filesystem::path& path,
                                         std::string* error = nullptr,
                                         nlohmann::json* document = nullptr);
std::optional<BodyMotion> parseBodyMotion(const std::string& text, std::string* error = nullptr);

} // namespace hm::pitch
