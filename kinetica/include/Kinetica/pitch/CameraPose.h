#pragma once

#include "Kinetica/core/Types.h"
#include "Kinetica/pitch/Homography.h"

#include <array>
#include <optional>
#include <string>

namespace hm::pitch {

/// A broadcast camera, in pitch metres and radians.
///
/// Calibration could solve for the 8 numbers of a homography directly, but
/// most of those 8-number combinations describe cameras that could not exist —
/// underground, inside the pitch, with a negative focal length. Solving for a
/// camera instead means every candidate the search considers is a camera
/// somebody could actually have put in the stadium, which rules out a large
/// class of wrong answers for free and makes a bad fit easy to recognise.
///
/// Angles follow the broadcast convention:
///   pan   0 looks along +Y (from behind a touchline towards the far side),
///         positive pans towards +X.
///   tilt  0 is horizontal, positive looks down. A camera in the stands has a
///         positive tilt.
///   roll  0 is level. Broadcast cameras are close to level; this exists so a
///         small residual tilt of the horizon can be fitted.
struct CameraPose {
    /// Camera centre in pitch metres. Z is height above the grass.
    float x = 0.0f;
    float y = -60.0f;
    float z = 20.0f;

    float pan = 0.0f;
    float tilt = 0.3f;
    float roll = 0.0f;

    /// Focal length in pixels, for the frame this pose was fitted to. It is
    /// resolution-dependent, so it only means anything alongside a frame size.
    float focalPx = 2000.0f;

    /// Principal point in pixels. Defaults to the frame centre when a pose is
    /// built by the calibrator.
    float principalX = 0.0f;
    float principalY = 0.0f;

    bool isFinite() const;

    /// A one-line human-readable summary, e.g.
    /// "camera at (0.4, -62.1, 21.3) m, pan -3.2 deg, tilt 14.8 deg, f 2410 px".
    std::string describe() const;
};

/// Limits on what counts as a physically plausible broadcast camera. The search
/// never leaves these, and a fit that ends on a limit is reported as suspect.
struct CameraBounds {
    float minHeight = 3.0f;      ///< metres above the grass
    float maxHeight = 60.0f;
    /// How far outside the touchline the camera may stand. Negative values
    /// would put it on the pitch.
    float minTouchlineOffset = 1.0f;
    float maxTouchlineOffset = 80.0f;
    /// How far along the pitch from the halfway line.
    float maxAlongPitch = 70.0f;

    float minTiltRadians = 0.02f;   ///< must be looking at least slightly down
    float maxTiltRadians = 1.40f;   ///< ~80 degrees, almost straight down

    /// How far the camera may be turned away from the centre of the pitch.
    /// This is not a bound on `pan` itself, because the pan that looks across
    /// the pitch depends on which side the camera stands: a camera on the far
    /// touchline looks along -Y, which is a pan of pi. What matters is that it
    /// is pointed somewhere near the playing area.
    float maxPanOffCentreRadians = 1.40f;

    float maxRollRadians = 0.25f;   ///< ~14 degrees

    float minFocalPx = 300.0f;
    float maxFocalPx = 12000.0f;

    bool contains(const CameraPose& pose, float pitchHalfWidth) const;
};

/// The homography this camera induces from pitch metres to image pixels.
///
/// Exact for points on the grass, which is all this is ever used for. Returns
/// nothing when the pose is degenerate (non-finite, or looking along the
/// ground plane so that the pitch projects to a line).
std::optional<Homography> pitchToImage(const CameraPose& pose);

/// The inverse: image pixels to pitch metres. Returns nothing when the pose is
/// degenerate.
std::optional<Homography> imageToPitch(const CameraPose& pose);

/// Where the horizon falls in the image, as the line at infinity of the ground
/// plane: returns the image y of the horizon at the given image x, or nothing
/// when the horizon is not a function of x (a rolled camera looking sideways)
/// or the camera is degenerate. Anything above the horizon is not on the grass.
std::optional<float> horizonY(const CameraPose& pose, float imageX);

/// A line of sight out of the camera, in pitch metres.
struct CameraRay {
    Vec3 origin;      ///< the camera centre
    Vec3 direction;   ///< unit vector away from the camera
};

/// The ray of world points that project to a given pixel.
///
/// The homographies above only answer questions about the grass, where the
/// third dimension is pinned to zero. Anything off the ground — a knee, a
/// head, a ball in flight — needs the full camera, and a single pixel does not
/// determine such a point: it determines this ray. Something else has to
/// supply the missing constraint. Returns nothing for a degenerate pose.
std::optional<CameraRay> rayThroughPixel(const CameraPose& pose, const Vec2& imagePoint);

/// Project a world point in pitch metres (Z up from the grass) to pixels.
/// Returns nothing when the point is behind the camera or the pose is
/// degenerate.
std::optional<Vec2> projectPoint(const CameraPose& pose, const Vec3& world);

/// The rotation taking pitch axes to camera axes, row-major. Its rows are the
/// camera's right, down and forward directions in pitch coordinates, so a
/// world point X has camera coordinates R (X - C), with C the camera centre.
/// Those camera axes (x right, y down, z forward) are the convention most
/// vision models use, which is what lets a model's camera-space output be
/// carried onto the pitch. Returns nothing for a degenerate pose.
std::optional<std::array<double, 9>> worldToCameraRotation(const CameraPose& pose);

} // namespace hm::pitch
