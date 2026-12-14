#pragma once

#include "HyperMotion/core/Types.h"
#include "HyperMotion/pitch/PitchModel.h"

#include <opencv2/core.hpp>

#include <memory>
#include <vector>

namespace hm::pitch {

/// A straight white marking found in an image, in pixels.
struct DetectedSegment {
    Vec2 a;
    Vec2 b;
    /// How many line-mask pixels voted for this segment. Longer, cleaner
    /// markings score higher; this is what ranks candidates for registration.
    float support = 0.0f;

    float length() const { return (b - a).length(); }
    Vec2 midpoint() const { return (a + b) * 0.5f; }
    /// Direction in radians, folded to [0, pi) so a segment and its reverse
    /// have the same angle.
    float angle() const;
};

/// What a single frame yielded.
struct LineDetectionResult {
    /// False when the frame is not a usable view of a pitch — a close-up, a
    /// crowd shot, a graphic, a replay wipe. Nothing else in this struct should
    /// be trusted when this is false.
    bool pitchVisible = false;

    /// Why, when pitchVisible is false. Empty otherwise.
    std::string rejectReason;

    /// Fraction of the frame that looked like grass, in [0,1].
    float grassFraction = 0.0f;

    /// Fraction of the grass that looked like a painted marking. A pitch in a
    /// wide shot runs around 1-3%; near zero means a featureless patch of grass
    /// with nothing to calibrate against.
    float markingFraction = 0.0f;

    /// Merged straight markings, longest first.
    std::vector<DetectedSegment> segments;

    /// Binary mask of pixels that look like grass (CV_8U, 0 or 255).
    cv::Mat grassMask;

    /// Binary mask of pixels that look like a painted marking on that grass.
    cv::Mat markingMask;
};

struct LineDetectorConfig {
    // --- Grass ---
    // OpenCV hue runs 0-179, so green sits around 35-85. The band is wide
    // because floodlight, shadow and mowing stripes move the hue a long way.
    int grassHueMin = 25;
    int grassHueMax = 95;
    int grassSaturationMin = 30;
    int grassValueMin = 25;

    /// Below this fraction of green pixels the frame is not a pitch view.
    float minGrassFraction = 0.25f;

    /// Radius of the morphological close that fills players, the ball and
    /// shadows back into the grass region, in pixels at 1080p.
    int grassCloseRadius = 12;

    // --- Markings ---
    /// Half-widths to test, in pixels. A marking is a ridge: brighter than the
    /// grass a short way to either side of it. Near lines in a 1080p broadcast
    /// are ~8-12 px wide and far ones ~2 px, so several scales are needed.
    std::vector<int> markingHalfWidths = {3, 6, 10};

    /// How much brighter than the flanking grass a marking must be, 0-255.
    int markingContrast = 16;

    /// Minimum absolute brightness. Stops dark-green mowing stripe boundaries
    /// being read as markings.
    int markingValueMin = 90;

    /// Below this fraction of marked grass there is nothing worth fitting.
    float minMarkingFraction = 0.0015f;

    // --- Segments ---
    int houghThreshold = 50;
    double minSegmentLength = 45.0;
    double maxSegmentGap = 14.0;

    /// Two segments merge when their angles agree to this, and each endpoint of
    /// one lies within mergeOffsetPx of the other's infinite line.
    double mergeAngleToleranceDeg = 2.5;
    double mergeOffsetPx = 7.0;

    /// Drop a merged segment whose support is less than this fraction of the
    /// distance it spans.
    ///
    /// Merging collapses a group of collinear fragments into the single
    /// segment spanning them all, which is what joins a marking broken up by
    /// players back into one line. The same step will happily join two
    /// unrelated fragments at opposite ends of the frame into one long line
    /// across nothing — a curve supplies these in quantity, because the top of
    /// the centre circle and the tops of both penalty arcs are very nearly
    /// collinear, and the result is a full-width "line" that no marking lies
    /// on. Support is the summed length of the fragments, so support below the
    /// span means the merge bridged a gap nothing was found in. Real markings
    /// here run at or above 1.0; the manufactured ones run at 0.5-0.8. The
    /// slack below 1.0 is what lets a genuine line survive being stood on.
    double minSupportRatio = 0.85;

    /// Keep at most this many merged segments, longest first.
    int maxSegments = 60;

    /// Scale the frame to this height before working, or 0 to use it as it
    /// comes. Detection at 720p is several times faster than at 1080p and the
    /// markings are still many pixels wide; results are reported in the
    /// original frame's pixels either way.
    int workingHeight = 720;
};

/// Finds the painted markings of a pitch in a broadcast frame.
///
/// This is deliberately a plain computer-vision step with no model behind it:
/// pitch markings are white, thin and on grass, which is enough to find them
/// without anything learned. It makes no attempt to say *which* marking each
/// segment is — that is registration's job.
class PitchLineDetector {
public:
    explicit PitchLineDetector(const LineDetectorConfig& config = {});
    ~PitchLineDetector();

    PitchLineDetector(const PitchLineDetector&) = delete;
    PitchLineDetector& operator=(const PitchLineDetector&) = delete;
    PitchLineDetector(PitchLineDetector&&) noexcept;
    PitchLineDetector& operator=(PitchLineDetector&&) noexcept;

    const LineDetectorConfig& config() const;
    void setConfig(const LineDetectorConfig& config);

    /// Detect markings in a BGR frame. Returns a result with pitchVisible set
    /// false, and a reason, when the frame cannot be used.
    LineDetectionResult detect(const cv::Mat& bgrFrame) const;

    /// Draw the result over a copy of the frame, for inspection: grass tinted,
    /// marking pixels highlighted, merged segments drawn with their index.
    static cv::Mat visualise(const cv::Mat& bgrFrame, const LineDetectionResult& result);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::pitch
