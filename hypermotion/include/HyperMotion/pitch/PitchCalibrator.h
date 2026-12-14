#pragma once

#include "HyperMotion/core/Types.h"
#include "HyperMotion/pitch/CameraPose.h"
#include "HyperMotion/pitch/Homography.h"
#include "HyperMotion/pitch/PitchLineDetector.h"
#include "HyperMotion/pitch/PitchModel.h"

#include <opencv2/core.hpp>

#include <memory>
#include <optional>
#include <string>

namespace hm::pitch {

/// What a calibration attempt produced.
struct CalibrationResult {
    /// False when no camera could be found that explains the markings well
    /// enough. Nothing else here should be used when this is false.
    bool ok = false;

    /// Why not, when ok is false.
    std::string failureReason;

    /// The physical camera the search settled on. Use it to sanity-check a
    /// result — a camera 200 m up is a wrong answer however well it scores —
    /// and to warm-start the next frame of the same shot.
    ///
    /// It is the camera *before* the final free-form polish of the mapping, so
    /// it describes the answer to within that polish rather than exactly. When
    /// what you want is pixels to metres, use imageToPitch, which is the
    /// authoritative result.
    CameraPose pose;

    Homography imageToPitch;   ///< pixels -> metres. Only for points on the grass.
    Homography pitchToImage;   ///< metres -> pixels.

    /// Mean distance, in pixels, from each reprojected model marking point that
    /// lands in frame to the nearest detected marking pixel. This is the
    /// headline accuracy number: under ~3 px on a 1080p frame is a good fit.
    float meanErrorPx = 0.0f;

    /// Fraction of reprojected model points that land within the match
    /// tolerance of a detected marking. Low coverage with a low mean error
    /// means the fit explains a little of the pitch very well, which is the
    /// signature of a wrong answer that found one line.
    float coverage = 0.0f;

    /// Fraction of the *detected* marking pixels that land on a predicted model
    /// marking — the opposite direction to coverage, and the one that actually
    /// says whether the fit is right.
    ///
    /// Coverage asks "do my predicted lines fall on white paint?", and on a
    /// pitch covered in white paint plenty of wrong cameras can answer yes. It
    /// is also unfairly punished by real markings the detector never found,
    /// which happens constantly in broadcast footage: lines go faint at the far
    /// end, players stand on them, the near touchline hides behind the
    /// advertising boards. This asks the question that has only one right
    /// answer: "is every line I can actually see accounted for?" A camera that
    /// ignores a clearly visible penalty area scores badly here no matter how
    /// neatly its own lines happen to land.
    float markingsExplained = 0.0f;

    /// Mean distance, in pixels, from each sampled detected marking pixel to
    /// the nearest predicted model marking. The companion number to
    /// markingsExplained, and the honest accuracy figure of the two.
    float markingErrorPx = 0.0f;

    /// How many model marking points landed inside the frame at all. A fit
    /// supported by a handful of points is not worth trusting however well it
    /// scores.
    int visibleModelPoints = 0;

    /// True when the search ended against one of the plausibility bounds, which
    /// usually means the real camera is outside them or the fit is wrong.
    bool hitBounds = false;
};

struct CalibratorConfig {
    PitchDimensions pitch;

    /// Spacing of the model marking samples used for scoring, in metres.
    /// Finer is more discriminating and slower.
    float modelSampleMetres = 0.75f;

    /// A reprojected model point counts as covered when a detected marking
    /// pixel lies within this distance, in pixels of the *working* resolution.
    float matchTolerancePx = 4.0f;

    /// Distances beyond this are all equally bad. Truncating stops a handful of
    /// far-away points dominating the score.
    float maxErrorPx = 30.0f;

    /// Roughly how many points to spread along the detected line segments when
    /// scoring the detection -> model direction. Trades the precision of that
    /// term against search speed; a few hundred is plenty, since the term is a
    /// fraction rather than a fine measurement.
    int markingSamples = 400;

    /// Cell size, in metres, of the precomputed "distance to the nearest pitch
    /// marking" grid used for that direction. The grid does not depend on the
    /// camera, so it is built once per calibrator rather than per candidate.
    float metricCellMetres = 0.10f;

    /// How far beyond the touchlines and goal lines that grid extends, in
    /// metres. Detected markings that map outside it are simply unexplained.
    float metricMarginMetres = 8.0f;

    // --- Acceptance ---
    /// Reject a fit whose mean error is worse than this.
    ///
    /// This is the model -> detection direction, which is dragged upwards by
    /// every real marking the detector missed, so it is deliberately loose. The
    /// tight gate is maxMarkingErrorPx below.
    float maxMeanErrorPx = 9.0f;

    /// Reject a fit that explains less of the visible pitch than this.
    ///
    /// Also loose, and for the same reason: a correct camera looking at a
    /// penalty area will predict the far half of the pitch too, and none of it
    /// will have been detected. Used as a sanity floor, not as the test.
    float minCoverage = 0.30f;

    /// Reject a fit that leaves more than this fraction of the markings the
    /// detector actually found unaccounted for. This is the real test.
    float minMarkingsExplained = 0.70f;

    /// Reject a fit whose detected markings sit further than this, on average,
    /// from the model markings it predicts, in pixels of the frame.
    float maxMarkingErrorPx = 6.0f;

    /// Reject a fit supported by fewer model points than this.
    int minVisibleModelPoints = 120;

    // --- Search ---
    /// Camera positions to try, as (distance outside the touchline, height) in
    /// metres. A broadcast main camera is typically 10-30 m back and 15-25 m up.
    std::vector<std::pair<float, float>> seedPositions = {
        {12.0f, 14.0f}, {20.0f, 20.0f}, {30.0f, 26.0f}, {45.0f, 34.0f}};

    /// Pan values to try in the coarse sweep, in degrees.
    float panSweepDegrees = 55.0f;
    int panSteps = 15;
    /// Focal lengths to try, as a geometric sweep between these bounds.
    float minFocalPx = 700.0f;
    float maxFocalPx = 6000.0f;
    int focalSteps = 14;
    /// Tilt values to try, swept between aiming at the far touchline and
    /// aiming at the near one. Tilt, focal length and height are strongly
    /// coupled, so this needs real resolution.
    int tiltSteps = 9;

    /// How many of the best coarse candidates to polish.
    int refineCandidates = 24;
    /// Iterations of the local search applied to each.
    int refineIterations = 220;

    /// Try the camera on both sides of the pitch. Broadcast main cameras are
    /// almost always on one side, but which side is a property of the ground.
    bool searchBothSides = true;

    /// Scale the marking mask to this height before scoring, or 0 to score on
    /// the mask exactly as the detector produced it.
    ///
    /// 0 is the default for a reason: pitch markings are only 2-3 pixels wide
    /// at the far end of the pitch, and shrinking a binary mask of them breaks
    /// those lines into dashes, which flattens the very gradient the search is
    /// following. The mask is already at the detector's reduced working height,
    /// so there is little left to save.
    int workingHeight = 0;

    CameraBounds bounds;
};

/// Finds the broadcast camera that best explains the markings detected in a
/// frame, and therefore the mapping from pixels to metres on the grass.
///
/// The search is over a physical camera rather than over the eight numbers of a
/// homography, so every candidate is a camera that could exist. Candidates are
/// scored by reprojecting the pitch model and measuring how close it lands to
/// the markings actually found in the image.
///
/// It refuses rather than guesses. A frame with one line in it has many cameras
/// that explain that line perfectly, and the coverage test is what rejects them.
///
/// ---------------------------------------------------------------------------
/// A pitch is symmetric under a half turn, and so is this answer
/// ---------------------------------------------------------------------------
///
/// Every marking on a football pitch maps onto another marking when the pitch
/// is rotated 180 degrees about the centre mark. Two cameras therefore explain
/// any frame equally well: the real one, and its half-turn twin on the opposite
/// side of the ground. Nothing in the painted lines can separate them.
///
/// This does not affect anything metric. Distances, speeds, and which player is
/// where relative to the others are identical under the half turn, because it
/// is a rigid motion of the pitch. What it does affect is absolute naming: the
/// calibrator may report the left-hand goal as the right-hand one, and the
/// camera as standing on the far touchline rather than the near one.
///
/// Resolving it needs information from outside the markings — which way the
/// teams are shooting, the advertising hoardings, or simply being told. Until
/// then, treat the end labels as arbitrary but consistent within a shot.
class PitchCalibrator {
public:
    explicit PitchCalibrator(const CalibratorConfig& config = {});
    ~PitchCalibrator();

    PitchCalibrator(const PitchCalibrator&) = delete;
    PitchCalibrator& operator=(const PitchCalibrator&) = delete;
    PitchCalibrator(PitchCalibrator&&) noexcept;
    PitchCalibrator& operator=(PitchCalibrator&&) noexcept;

    const CalibratorConfig& config() const;
    const PitchModel& pitch() const;

    /// Full search, with no prior. Slow: this is the first frame of a shot.
    CalibrationResult calibrate(const LineDetectionResult& lines, const cv::Size& frameSize) const;

    /// Search starting from a known camera, for the next frame of the same
    /// shot. Much faster, and much less likely to find a wrong answer, but it
    /// will not recover from a cut.
    CalibrationResult track(const LineDetectionResult& lines, const cv::Size& frameSize,
                            const CameraPose& previous) const;

    /// Score a pose against a frame's markings without searching. Returns
    /// nothing when the pose cannot form a homography at all.
    std::optional<CalibrationResult> evaluate(const LineDetectionResult& lines,
                                              const cv::Size& frameSize,
                                              const CameraPose& pose) const;

    /// Draw the fitted pitch model over a copy of the frame. This is the
    /// evidence that a calibration is right: the drawn model should sit on the
    /// painted lines.
    cv::Mat visualise(const cv::Mat& bgrFrame, const CalibrationResult& result) const;

    /// Draw a plan view of the pitch with the given points marked, in metres.
    /// Used to show tracked players in real coordinates.
    cv::Mat plan(const std::vector<Vec2>& positionsMetres, int widthPx = 900) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::pitch
