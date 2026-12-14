#pragma once

#include "Kinetica/core/Types.h"

#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace hm::pitch {

/// A planar projective transform, stored row-major as
///
///     [ m[0] m[1] m[2] ]
///     [ m[3] m[4] m[5] ]
///     [ m[6] m[7] m[8] ]
///
/// and applied to a point as (x', y', w') = M (x, y, 1), then divided by w'.
///
/// In this codebase a Homography normally maps IMAGE PIXELS to PITCH METRES.
/// Because the pitch is flat, that mapping is exact: a point on the grass and
/// its pixel are related by a homography whatever the camera is doing, with no
/// need to know the focal length or where the camera is standing. That is why
/// calibration here solves for a homography rather than a full camera.
///
/// The transform is only valid for points ON the plane. A pixel that is not on
/// the grass — a player's head, the crossbar, a spectator — maps to a metric
/// position that is geometrically meaningless, so callers must only ever feed
/// it ground contact points.
///
/// Stored in double precision: a pitch homography spans ~10^2 metres and ~10^3
/// pixels, and chaining float transforms across a long shot loses accuracy fast.
class Homography {
public:
    /// Identity.
    Homography();

    explicit Homography(const std::array<double, 9>& m);

    /// Least-squares fit from 4 or more point correspondences, by the
    /// normalised Direct Linear Transform. Returns nothing when there are fewer
    /// than 4 points, when the points are degenerate (3 or more collinear, or
    /// duplicated), or when the solve produces a non-finite matrix.
    ///
    /// `src` and `dst` must be the same length. With exactly 4 points the fit
    /// is exact; with more it minimises algebraic error.
    static std::optional<Homography> fromCorrespondences(const std::vector<Vec2>& src,
                                                         const std::vector<Vec2>& dst);

    /// Apply the transform. Returns nothing when the point maps to or behind
    /// the horizon (w' at or below zero, or not finite) — for a pitch
    /// homography that means the pixel is not on the visible ground plane.
    std::optional<Vec2> map(const Vec2& p) const;

    /// Apply the transform, returning `fallback` instead of nothing. Convenient
    /// where the caller has already checked the point is on the plane.
    Vec2 mapOr(const Vec2& p, const Vec2& fallback = {}) const;

    /// Map many points, dropping any that fall at or behind the horizon.
    std::vector<Vec2> mapAll(const std::vector<Vec2>& points) const;

    /// The transform that undoes this one, or nothing if it is singular.
    std::optional<Homography> inverse() const;

    /// Compose: `this` applied after `first`.
    Homography compose(const Homography& first) const;

    const std::array<double, 9>& matrix() const { return m_; }

    /// Determinant of the 3x3 matrix.
    double determinant() const;

    /// True when every element is finite and the matrix is not singular.
    bool isValid() const;

    /// RMS transfer error, mapping src to dst. Returns -1 when the inputs are
    /// mismatched or empty. Points that fail to map count as `maxError` so a
    /// transform that folds points behind the horizon cannot score well.
    double rmsTransferError(const std::vector<Vec2>& src, const std::vector<Vec2>& dst,
                            double maxError = 1e6) const;

    /// Local scale at a point: how many `dst` units one `src` unit covers
    /// there. For an image-to-pitch homography this is metres per pixel, which
    /// grows towards the horizon. Returns nothing off the plane.
    ///
    /// Taken as the square root of the Jacobian determinant, so it is the
    /// isotropic average — near the horizon the true scale is strongly
    /// anisotropic and a single number understates the vertical stretch.
    std::optional<double> localScale(const Vec2& p) const;

    /// Scale normalised so m[8] == 1, which makes two homographies that
    /// describe the same mapping compare equal element-wise. Returns nothing
    /// when m[8] is zero.
    std::optional<Homography> normalized() const;

private:
    std::array<double, 9> m_{};
};

// ---------------------------------------------------------------------------
// Robust fitting
// ---------------------------------------------------------------------------
//
// These are free functions rather than members because the result holds a
// Homography by value, which is only possible once the class is complete.

struct RansacOptions {
    /// A correspondence counts as an inlier when it transfers to within this
    /// distance, in the units of `dst`.
    double inlierThreshold = 3.0;
    int maxIterations = 2000;
    /// Stop early once a consensus set this likely to be the best has been found.
    double confidence = 0.995;
    /// Refit on all inliers once the best consensus set is found.
    bool refineOnInliers = true;
};

/// Outcome of a robust fit: the transform, which of the input correspondences
/// supported it, and how well they did.
struct HomographyFit {
    Homography homography;
    std::vector<int> inliers;     ///< Indices into the input arrays.
    double inlierRatio = 0.0;
    double rmsError = 0.0;        ///< Over the inliers, in `dst` units.
};

/// Fit a homography by RANSAC, tolerating correspondences that are simply
/// wrong — which is the normal case when correspondences come from an
/// automatic line or landmark detector rather than from a human.
///
/// Needs at least 4 correspondences and returns nothing if no consensus set of
/// at least 4 can be found. Deterministic: the same inputs always give the same
/// result, so a calibration run can be repeated exactly.
std::optional<HomographyFit> fitHomographyRansac(const std::vector<Vec2>& src,
                                                 const std::vector<Vec2>& dst,
                                                 const RansacOptions& options = {});

inline std::optional<Vec2> Homography::map(const Vec2& p) const {
    const double x = static_cast<double>(p.x);
    const double y = static_cast<double>(p.y);

    const double w = m_[6] * x + m_[7] * y + m_[8];
    if (!std::isfinite(w) || w <= 1e-12) return std::nullopt;

    const double u = (m_[0] * x + m_[1] * y + m_[2]) / w;
    const double v = (m_[3] * x + m_[4] * y + m_[5]) / w;
    if (!std::isfinite(u) || !std::isfinite(v)) return std::nullopt;

    return Vec2{static_cast<float>(u), static_cast<float>(v)};
}

inline std::optional<double> Homography::localScale(const Vec2& p) const {
    const double x = static_cast<double>(p.x);
    const double y = static_cast<double>(p.y);

    const double w = m_[6] * x + m_[7] * y + m_[8];
    if (!std::isfinite(w) || std::abs(w) <= 1e-12) return std::nullopt;

    const double u = m_[0] * x + m_[1] * y + m_[2];
    const double v = m_[3] * x + m_[4] * y + m_[5];

    // d(u/w)/dx etc., by the quotient rule.
    const double w2 = w * w;
    const double dudx = (m_[0] * w - u * m_[6]) / w2;
    const double dudy = (m_[1] * w - u * m_[7]) / w2;
    const double dvdx = (m_[3] * w - v * m_[6]) / w2;
    const double dvdy = (m_[4] * w - v * m_[7]) / w2;

    const double jac = std::abs(dudx * dvdy - dudy * dvdx);
    if (!std::isfinite(jac)) return std::nullopt;
    return std::sqrt(jac);
}

} // namespace hm::pitch
