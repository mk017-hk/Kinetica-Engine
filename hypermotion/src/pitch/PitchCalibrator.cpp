#include "HyperMotion/pitch/PitchCalibrator.h"

#include "HyperMotion/core/Logger.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace hm::pitch {

namespace {

constexpr const char* TAG = "PitchCalibrator";
constexpr float kPi = 3.14159265358979323846f;

/// Score of a candidate camera against one frame's markings.
///
/// Both directions are measured, because neither alone is enough:
///
///   model -> detection (meanErrorPx, coverage)
///       Do the lines this camera predicts land on white paint? Cheap and a
///       good gradient to follow, but it is satisfied by any camera whose
///       lines happen to fall on *some* paint, and a football pitch has paint
///       everywhere. It is also punished for markings the detector never
///       found, which in broadcast footage is most of them.
///
///   detection -> model (markingErrorPx, explained)
///       Is every line the detector actually found accounted for by this
///       camera? A wrong camera almost always leaves a whole penalty area or
///       goal line unexplained, and nothing about the first direction notices.
///       This is the term that separates right from plausible.
struct Score {
    float meanErrorPx = std::numeric_limits<float>::max();
    float coverage = 0.0f;
    int visible = 0;

    float markingErrorPx = std::numeric_limits<float>::max();
    float explained = 0.0f;
    int sampledMarkings = 0;

    /// How many model points a fit should have in frame before its coverage is
    /// taken at face value. Below this the fit is extrapolating from very
    /// little and is penalised for it.
    static constexpr float kExpectedVisible = 150.0f;

    bool valid() const { return visible > 0 && sampledMarkings > 0; }

    /// Lower is better.
    ///
    /// The structural terms dominate the model -> detection distance on
    /// purpose. A search that minimises that distance alone reliably converges
    /// on a camera that lays the model's longest line along the one long
    /// marking it can see and throws the rest of the pitch out of frame: that
    /// fit has a superb mean error over the handful of points left. The
    /// support term penalises exactly that.
    ///
    /// The detection -> model distance carries the heaviest weight, because it
    /// is the term that knows a wrong answer when it sees one. It is the
    /// *distance* that appears here and not the explained fraction, even
    /// though the fraction is what the result is judged on. The fraction is a
    /// count of samples inside a tolerance, so it is a staircase: every step
    /// the local search takes that is too small to push a sample across the
    /// tolerance scores identically, and a descent on a staircase stalls on
    /// the first tread it lands on. Weighted heavily enough to matter, it
    /// stalled the search a good 3 m from a camera it had been finding
    /// exactly. The trimmed mean distance moves continuously with the camera,
    /// so it says the same thing while leaving the search a slope to follow.
    float cost() const {
        if (!valid()) return std::numeric_limits<float>::max();
        const float support = std::min(1.0f, static_cast<float>(visible) / kExpectedVisible);
        return meanErrorPx + 12.0f * markingErrorPx + 120.0f * (1.0f - coverage) +
               80.0f * (1.0f - support);
    }
};

/// Bilinear read of a CV_32F image. Returns nothing outside it.
inline std::optional<float> sampleBilinear(const cv::Mat& m, float fx, float fy) {
    if (fx < 0.0f || fy < 0.0f || fx >= static_cast<float>(m.cols - 1) ||
        fy >= static_cast<float>(m.rows - 1)) {
        return std::nullopt;
    }
    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const float ax = fx - static_cast<float>(x0);
    const float ay = fy - static_cast<float>(y0);
    const float top = m.at<float>(y0, x0) + (m.at<float>(y0, x0 + 1) - m.at<float>(y0, x0)) * ax;
    const float bot =
        m.at<float>(y0 + 1, x0) + (m.at<float>(y0 + 1, x0 + 1) - m.at<float>(y0 + 1, x0)) * ax;
    return top + (bot - top) * ay;
}

} // namespace

// ---------------------------------------------------------------------------

struct PitchCalibrator::Impl {
    CalibratorConfig config;
    PitchModel pitch;
    std::vector<Vec2> modelSamples;

    /// Distance, in metres, from any point on the ground to the nearest pitch
    /// marking. The pitch does not move, so this does not depend on the camera
    /// and is built once per calibrator. That is what makes it affordable to
    /// score the detection -> model direction inside the search loop: mapping a
    /// detected pixel onto the grass and reading this grid costs a homography
    /// multiply and four array lookups.
    struct MetricField {
        cv::Mat distance;        ///< CV_32F, metres
        float cell = 0.1f;       ///< metres per cell
        float originX = 0.0f;    ///< pitch X at column 0
        float originY = 0.0f;    ///< pitch Y at row 0
        bool valid = false;

        /// Distance in metres from a point on the grass to the nearest marking.
        /// Nothing when the point is off the grid entirely, which for a sane
        /// margin means it is nowhere near the pitch.
        std::optional<float> at(const Vec2& p) const {
            if (!valid) return std::nullopt;
            return sampleBilinear(distance, (p.x - originX) / cell, (p.y - originY) / cell);
        }
    };

    MetricField metric;

    explicit Impl(const CalibratorConfig& c)
        : config(c), pitch(c.pitch), modelSamples(pitch.sampleMarkings(c.modelSampleMetres)),
          metric(buildMetricField(c, pitch)) {}

    static MetricField buildMetricField(const CalibratorConfig& c, const PitchModel& pitch) {
        MetricField f;
        const float cell = std::max(0.01f, c.metricCellMetres);
        const float margin = std::max(0.0f, c.metricMarginMetres);
        const float halfL = pitch.dimensions().length * 0.5f + margin;
        const float halfW = pitch.dimensions().width * 0.5f + margin;

        const int w = static_cast<int>(std::lround(2.0f * halfL / cell)) + 1;
        const int h = static_cast<int>(std::lround(2.0f * halfW / cell)) + 1;
        if (w < 2 || h < 2) return f;

        f.cell = cell;
        f.originX = -halfL;
        f.originY = -halfW;

        // distanceTransform measures distance to the nearest *zero* pixel, so
        // the markings are painted as zero and everything else left non-zero.
        cv::Mat marks(h, w, CV_8U, cv::Scalar(255));
        // Half a cell between samples, so the rasterised lines have no gaps a
        // diagonal could slip through.
        for (const Vec2& m : pitch.sampleMarkings(cell * 0.5f)) {
            const int cx = static_cast<int>(std::lround((m.x - f.originX) / cell));
            const int cy = static_cast<int>(std::lround((m.y - f.originY) / cell));
            if (cx >= 0 && cy >= 0 && cx < w && cy < h) marks.at<uchar>(cy, cx) = 0;
        }

        cv::distanceTransform(marks, f.distance, cv::DIST_L2, 3);
        f.distance *= cell;   // cells -> metres
        f.valid = true;
        return f;
    }

    /// Distance transform of the marking mask, at the scoring resolution.
    /// Each pixel holds the distance to the nearest detected marking pixel.
    struct Field {
        cv::Mat distance;   ///< CV_32F
        double scale = 1.0; ///< original frame pixels per field pixel
        int width = 0;
        int height = 0;
        bool valid = false;

        /// An even sample of the detected marking pixels, in field pixels.
        /// These are what the detection -> model direction is measured over.
        std::vector<Vec2> markingPixels;
    };

    Field buildField(const LineDetectionResult& lines, const cv::Size& frameSize) const {
        Field f;
        if (lines.markingMask.empty() || frameSize.width <= 0 || frameSize.height <= 0) return f;

        cv::Mat mask = lines.markingMask;
        const int targetH = config.workingHeight > 0 ? config.workingHeight : mask.rows;
        if (mask.rows != targetH) {
            cv::Mat resized;
            cv::resize(mask, resized,
                       cv::Size(std::max(1, mask.cols * targetH / std::max(1, mask.rows)),
                                targetH),
                       0, 0, cv::INTER_NEAREST);
            mask = resized;
        }

        // distanceTransform measures distance to the nearest *zero* pixel, so
        // invert: we want distance to the nearest marking.
        cv::Mat inverted;
        cv::bitwise_not(mask, inverted);
        cv::distanceTransform(inverted, f.distance, cv::DIST_L2, 3);

        f.width = mask.cols;
        f.height = mask.rows;
        f.scale = static_cast<double>(frameSize.height) / static_cast<double>(mask.rows);
        f.markingPixels = sampleDetectedLines(lines, f.scale);
        f.valid = true;
        return f;
    }

    /// Points spread evenly along the line segments the detector verified,
    /// expressed in field pixels.
    ///
    /// The marking *mask* is the wrong thing to measure against here. It is a
    /// ridge filter, and a player's white sock, the shirt numbers, the
    /// scoreboard and the broadcaster's logo are all thin bright things with
    /// grass either side, so they all survive into it. Scoring a correct camera
    /// against the raw mask marks every player on the pitch as a marking it
    /// failed to explain — measured on a real frame, a camera sitting exactly
    /// on the halfway line and centre circle scored 48%.
    ///
    /// The segments have been through Hough accumulation and merging, so they
    /// are the things long and straight enough to be lines. Sampling along them
    /// at a fixed spacing also weights each by its length, which is right: a
    /// 40-metre touchline is far stronger evidence than a 2-metre fragment.
    std::vector<Vec2> sampleDetectedLines(const LineDetectionResult& lines, double scale) const {
        std::vector<Vec2> out;
        if (lines.segments.empty() || scale <= 0.0) return out;

        const auto inv = static_cast<float>(1.0 / scale);

        double totalLength = 0.0;
        for (const auto& s : lines.segments) totalLength += s.length() * inv;
        if (totalLength <= 0.0) return out;

        // Spacing chosen so the whole set lands near the requested budget,
        // but never finer than a pixel or coarser than every 8.
        const int wanted = std::max(16, config.markingSamples);
        const double spacing =
            std::clamp(totalLength / static_cast<double>(wanted), 1.0, 8.0);

        out.reserve(static_cast<std::size_t>(totalLength / spacing) + lines.segments.size());
        for (const auto& s : lines.segments) {
            const Vec2 a{s.a.x * inv, s.a.y * inv};
            const Vec2 b{s.b.x * inv, s.b.y * inv};
            const float len = s.length() * inv;
            const int steps = std::max(1, static_cast<int>(len / spacing));
            for (int i = 0; i <= steps; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(steps);
                out.push_back({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t});
            }
        }
        return out;
    }

    /// A pose fitted at the frame's own resolution, expressed for the scoring
    /// resolution: only the intrinsics change.
    CameraPose atFieldScale(const CameraPose& pose, const Field& field) const {
        CameraPose p = pose;
        const auto s = static_cast<float>(1.0 / field.scale);
        p.focalPx *= s;
        p.principalX *= s;
        p.principalY *= s;
        return p;
    }

    Score score(const CameraPose& posePx, const Field& field) const {
        const auto H = pitchToImage(atFieldScale(posePx, field));
        if (!H) return {};
        return scoreHomography(*H, field);
    }

    /// One pass of coordinate descent: nudge each parameter in turn with a
    /// shrinking step and keep any change that lowers the cost.
    CameraPose descend(CameraPose pose, const Field& field, int iterations,
                       float stepScale) const {
        const float halfWidth = pitch.dimensions().halfWidth();

        // Step sizes, in the units of each parameter.
        std::array<float, 7> step = {2.0f * stepScale,             // x metres
                                     2.0f * stepScale,             // y metres
                                     1.5f * stepScale,             // z metres
                                     0.05f * stepScale,            // pan radians
                                     0.04f * stepScale,            // tilt radians
                                     0.02f * stepScale,            // roll radians
                                     pose.focalPx * 0.08f * stepScale};

        auto apply = [](CameraPose p, int which, float delta) {
            switch (which) {
                case 0: p.x += delta; break;
                case 1: p.y += delta; break;
                case 2: p.z += delta; break;
                case 3: p.pan += delta; break;
                case 4: p.tilt += delta; break;
                case 5: p.roll += delta; break;
                default: p.focalPx += delta; break;
            }
            return p;
        };

        // Read the seven parameters out of a pose, so an exploratory move can
        // be extrapolated as a whole.
        auto read = [](const CameraPose& p) {
            return std::array<float, 7>{p.x, p.y, p.z, p.pan, p.tilt, p.roll, p.focalPx};
        };
        auto write = [](CameraPose p, const std::array<float, 7>& v) {
            p.x = v[0];
            p.y = v[1];
            p.z = v[2];
            p.pan = v[3];
            p.tilt = v[4];
            p.roll = v[5];
            p.focalPx = v[6];
            return p;
        };

        float best = score(pose, field).cost();

        for (int it = 0; it < iterations; ++it) {
            const CameraPose base = pose;
            const float baseCost = best;

            // Exploratory moves: one parameter at a time.
            bool improved = false;
            for (int k = 0; k < 7; ++k) {
                for (float sign : {1.0f, -1.0f}) {
                    const CameraPose candidate = apply(pose, k, step[static_cast<size_t>(k)] * sign);
                    if (!config.bounds.contains(candidate, halfWidth)) continue;
                    const float c = score(candidate, field).cost();
                    if (c < best) {
                        best = c;
                        pose = candidate;
                        improved = true;
                        break;   // take the first improvement in this direction
                    }
                }
            }

            if (improved) {
                // Pattern move (Hooke-Jeeves): the exploratory round found a
                // direction that helps, so try going twice as far along it.
                // Plain coordinate descent can only move along the axes, which
                // stalls badly when the parameters are coupled — and here they
                // are: a camera that pans, tilts and zooms at once, as one does
                // between two frames of a shot, moves diagonally through this
                // space and axis-aligned steps crawl along the diagonal.
                const auto b = read(base);
                const auto p = read(pose);
                std::array<float, 7> extrapolated{};
                for (size_t k = 0; k < 7; ++k) extrapolated[k] = p[k] + (p[k] - b[k]);

                const CameraPose jump = write(pose, extrapolated);
                if (config.bounds.contains(jump, halfWidth)) {
                    const float c = score(jump, field).cost();
                    if (c < best) {
                        best = c;
                        pose = jump;
                    }
                }
            }

            if (best >= baseCost) {
                bool anyLeft = false;
                for (auto& s : step) {
                    s *= 0.6f;
                    if (std::abs(s) > 1e-5f) anyLeft = true;
                }
                if (!anyLeft) break;
            }
        }
        return pose;
    }

    /// Polish a coarse candidate.
    ///
    /// Coordinate descent on its own settles into the nearest shallow minimum,
    /// which on a pitch typically means the markings are the right shape but a
    /// few percent out in scale. Re-running it from the converged pose with
    /// moderate steps gives it a chance to cross that ridge; the restart is
    /// only kept if it actually did better, so this can never make a fit worse.
    CameraPose refine(CameraPose pose, const Field& field, const cv::Size& frame,
                      int iterations) const {
        (void)frame;

        CameraPose best = descend(pose, field, iterations, 1.0f);
        float bestCost = score(best, field).cost();

        for (float reheat : {0.5f, 0.2f}) {
            const CameraPose again = descend(best, field, iterations / 2, reheat);
            const float cost = score(again, field).cost();
            if (cost < bestCost) {
                bestCost = cost;
                best = again;
            }
        }
        return best;
    }

    /// Score a homography directly, without going through a camera.
    Score scoreHomography(const Homography& pitchToImageAtField, const Field& field) const {
        Score out;
        if (!field.valid || !pitchToImageAtField.isValid()) return out;

        const float tol = config.matchTolerancePx;
        const float cap = config.maxErrorPx;

        double sum = 0.0;
        int visible = 0;
        int covered = 0;

        for (const Vec2& m : modelSamples) {
            const auto p = pitchToImageAtField.map(m);
            if (!p) continue;

            const float fx = p->x;
            const float fy = p->y;
            if (fx < 0.0f || fy < 0.0f || fx >= static_cast<float>(field.width - 1) ||
                fy >= static_cast<float>(field.height - 1)) {
                continue;
            }

            const auto d = sampleBilinear(field.distance, fx, fy);
            if (!d) continue;

            ++visible;
            const float capped = std::min(*d, cap);
            sum += capped;
            if (capped <= tol) ++covered;
        }

        if (visible <= 0) return out;
        out.visible = visible;
        out.meanErrorPx = static_cast<float>(sum / visible);
        out.coverage = static_cast<float>(covered) / static_cast<float>(visible);

        scoreMarkings(pitchToImageAtField, field, out);
        return out;
    }

    /// The detection -> model direction: take the markings the detector
    /// actually found, put them on the grass with this camera, and ask how far
    /// each one is from a real pitch marking.
    ///
    /// Measuring it this way round means the pitch's own geometry is a fixed,
    /// precomputed grid and the camera is the only thing that changes, so no
    /// distance transform has to be rebuilt per candidate. The answer comes out
    /// in metres and is converted back to pixels at the point where it lands,
    /// because a metre at the far touchline is a handful of pixels and a metre
    /// in the foreground is a hundred of them — a fixed tolerance in metres
    /// would be far too strict near the camera and far too lax away from it.
    void scoreMarkings(const Homography& pitchToImageAtField, const Field& field,
                       Score& out) const {
        out.sampledMarkings = 0;
        if (!metric.valid || field.markingPixels.empty()) return;

        const auto imageToPitchAtField = pitchToImageAtField.inverse();
        if (!imageToPitchAtField) return;

        const float tol = config.matchTolerancePx;
        const float cap = config.maxErrorPx;

        std::vector<float> distances;
        distances.reserve(field.markingPixels.size());
        int explained = 0;

        for (const Vec2& q : field.markingPixels) {
            // Anything that fails below is a marking this camera cannot
            // account for, so it costs the full capped distance rather than
            // being skipped. Skipping would let a camera that throws the
            // markings behind itself score perfectly on the ones left.
            float d = cap;

            if (const auto g = imageToPitchAtField->map(q)) {
                if (const auto metres = metric.at(*g)) {
                    // Pixels per metre on the ground at that point.
                    if (const auto perMetre = pitchToImageAtField.localScale(*g)) {
                        if (*perMetre > 0.0) {
                            d = std::min(*metres * static_cast<float>(*perMetre), cap);
                        }
                    }
                }
            }

            distances.push_back(d);
            if (d <= tol) ++explained;
        }

        const auto n = distances.size();
        out.sampledMarkings = static_cast<int>(n);
        out.explained = static_cast<float>(explained) / static_cast<float>(n);

        // A trimmed mean, not a plain one. Some of what the detector calls a
        // line is not a pitch marking — a stray edge on an advertising board,
        // the line of a crowd barrier, a run of shirt numbers — and each of
        // those contributes the full capped distance. A plain mean over every
        // sample is then mostly a restatement of how many were explained,
        // which the explained fraction already says. Dropping the worst
        // quarter leaves a number that means what it claims to: how closely
        // the lines that are genuinely pitch markings sit on the model.
        const auto keep = std::max<std::size_t>(1, (n * 3) / 4);
        std::partial_sort(distances.begin(),
                          distances.begin() + static_cast<std::ptrdiff_t>(keep),
                          distances.end());
        const double sum =
            std::accumulate(distances.begin(),
                            distances.begin() + static_cast<std::ptrdiff_t>(keep), 0.0);
        out.markingErrorPx = static_cast<float>(sum / static_cast<double>(keep));
    }

    /// Final free-form polish of the mapping itself.
    ///
    /// The camera search is deliberately constrained to cameras that could
    /// exist, which is what makes the global search tractable. But those seven
    /// parameters are badly conditioned near the answer: for a camera 50 m from
    /// the pitch, sliding 4 m along the touchline looks almost exactly like
    /// panning 4 degrees, so the descent wanders along that near-null direction
    /// and settles a long way from the true parameters while the picture still
    /// looks roughly right.
    ///
    /// This step drops the camera and optimises the eight numbers of the
    /// homography, parameterised as the image positions of four points on the
    /// grass. Those eight directions are independent and each one moves the
    /// reprojected model in a visible way, so the descent has something to
    /// follow. It only ever replaces the input when it scores better.
    std::optional<Homography> polish(const Homography& startAtField, const Field& field) const {
        if (!startAtField.isValid()) return std::nullopt;

        const auto inverse = startAtField.inverse();
        if (!inverse) return std::nullopt;

        // Four image points forming a rectangle inside the frame. Taking them
        // from the image rather than from the pitch keeps the parameterisation
        // well conditioned: each one is somewhere the markings actually are,
        // rather than a pitch corner that may project far off screen.
        const float w = static_cast<float>(field.width);
        const float h = static_cast<float>(field.height);
        const float insetX = w * 0.12f;
        const float insetTop = h * 0.30f;
        const float insetBottom = h * 0.08f;

        std::vector<Vec2> imagePoints = {
            {insetX, insetTop},
            {w - insetX, insetTop},
            {w - insetX, h - insetBottom},
            {insetX, h - insetBottom},
        };

        // Where those four land on the grass now. They stay pinned there; what
        // moves is where in the image they are.
        std::vector<Vec2> pitchAnchors;
        pitchAnchors.reserve(4);
        for (const auto& p : imagePoints) {
            const auto m = inverse->map(p);
            if (!m) return std::nullopt;   // above the horizon: no polish possible
            pitchAnchors.push_back(*m);
        }

        auto build = [&](const std::vector<Vec2>& pts) -> std::optional<Homography> {
            return Homography::fromCorrespondences(pitchAnchors, pts);
        };

        auto current = build(imagePoints);
        if (!current) return std::nullopt;

        float best = scoreHomography(*current, field).cost();
        const float startCost = best;
        std::vector<Vec2> bestPoints = imagePoints;

        float step = std::max(2.0f, h * 0.02f);
        for (int round = 0; round < 60 && step > 0.02f; ++round) {
            bool improved = false;

            for (size_t i = 0; i < bestPoints.size(); ++i) {
                for (int axis = 0; axis < 2; ++axis) {
                    for (float sign : {1.0f, -1.0f}) {
                        std::vector<Vec2> trial = bestPoints;
                        if (axis == 0) {
                            trial[i].x += step * sign;
                        } else {
                            trial[i].y += step * sign;
                        }
                        const auto H = build(trial);
                        if (!H) continue;
                        const float c = scoreHomography(*H, field).cost();
                        if (c < best) {
                            best = c;
                            bestPoints = trial;
                            improved = true;
                            break;
                        }
                    }
                }
            }
            if (!improved) step *= 0.5f;
        }

        if (best >= startCost) return std::nullopt;   // no better than we started
        return build(bestPoints);
    }

    CalibrationResult finish(const CameraPose& pose, const Field& field,
                             const cv::Size& frame) const {
        CalibrationResult r;
        r.pose = pose;

        if (!pitchToImage(pose)) {
            r.failureReason = "the fitted camera does not form a valid projection";
            return r;
        }

        // Work at the scoring resolution, then convert the answer back.
        const auto atField = pitchToImage(atFieldScale(pose, field));
        if (!atField) {
            r.failureReason = "the fitted camera does not form a valid projection";
            return r;
        }

        Homography bestAtField = *atField;
        Score s = scoreHomography(bestAtField, field);

        if (auto polished = polish(bestAtField, field)) {
            const Score ps = scoreHomography(*polished, field);
            if (ps.cost() < s.cost()) {
                bestAtField = *polished;
                s = ps;
            }
        }

        // Scale from the field's pixels back to the frame's.
        const double k = field.scale;
        const auto& f = bestAtField.matrix();
        const Homography fwd({f[0] * k, f[1] * k, f[2] * k, f[3] * k, f[4] * k, f[5] * k, f[6],
                              f[7], f[8]});

        const auto inv = fwd.inverse();
        if (!inv) {
            r.failureReason = "the fitted mapping cannot be inverted";
            return r;
        }

        r.pitchToImage = fwd;
        r.imageToPitch = *inv;

        // Report the error in the frame's own pixels, not the scoring grid's.
        r.meanErrorPx = static_cast<float>(s.meanErrorPx * field.scale);
        r.coverage = s.coverage;
        r.visibleModelPoints = s.visible;
        r.markingsExplained = s.explained;
        r.markingErrorPx = static_cast<float>(s.markingErrorPx * field.scale);
        r.hitBounds = !config.bounds.contains(pose, pitch.dimensions().halfWidth());

        if (s.visible < config.minVisibleModelPoints) {
            r.failureReason = "only " + std::to_string(s.visible) +
                              " model points fall inside the frame; too little pitch in shot";
            return r;
        }
        if (s.sampledMarkings <= 0) {
            r.failureReason = "no detected markings to check the fit against";
            return r;
        }
        // The decisive test first, so a wrong fit is reported as what it is —
        // a camera that ignores lines that are plainly there — rather than as
        // a near miss on one of the looser numbers.
        if (s.explained < config.minMarkingsExplained) {
            r.failureReason =
                "the best camera found leaves " +
                std::to_string(static_cast<int>((1.0f - s.explained) * 100.0f)) +
                "% of the markings on screen unexplained; it does not fit the pitch";
            return r;
        }
        if (r.markingErrorPx > config.maxMarkingErrorPx) {
            std::ostringstream os;
            os << "the markings on screen sit " << r.markingErrorPx
               << " px from where this camera puts the pitch";
            r.failureReason = os.str();
            return r;
        }
        if (s.coverage < config.minCoverage) {
            r.failureReason =
                "the best camera found explains only " +
                std::to_string(static_cast<int>(s.coverage * 100.0f)) +
                "% of the pitch markings it predicts; not enough of the pitch is identifiable";
            return r;
        }
        if (r.meanErrorPx > config.maxMeanErrorPx) {
            std::ostringstream os;
            os << "the best camera found is off by " << r.meanErrorPx << " px on average";
            r.failureReason = os.str();
            return r;
        }

        (void)frame;
        r.ok = true;
        return r;
    }
};

// ---------------------------------------------------------------------------

PitchCalibrator::PitchCalibrator(const CalibratorConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

PitchCalibrator::~PitchCalibrator() = default;
PitchCalibrator::PitchCalibrator(PitchCalibrator&&) noexcept = default;
PitchCalibrator& PitchCalibrator::operator=(PitchCalibrator&&) noexcept = default;

const CalibratorConfig& PitchCalibrator::config() const {
    return impl_->config;
}

const PitchModel& PitchCalibrator::pitch() const {
    return impl_->pitch;
}

std::optional<CalibrationResult> PitchCalibrator::evaluate(const LineDetectionResult& lines,
                                                           const cv::Size& frameSize,
                                                           const CameraPose& pose) const {
    const auto field = impl_->buildField(lines, frameSize);
    if (!field.valid) return std::nullopt;
    if (!pitchToImage(pose)) return std::nullopt;
    return impl_->finish(pose, field, frameSize);
}

CalibrationResult PitchCalibrator::calibrate(const LineDetectionResult& lines,
                                             const cv::Size& frameSize) const {
    CalibrationResult result;

    if (!lines.pitchVisible) {
        result.failureReason = lines.rejectReason.empty()
                                   ? "no pitch markings were detected in this frame"
                                   : lines.rejectReason;
        return result;
    }
    if (frameSize.width <= 0 || frameSize.height <= 0) {
        result.failureReason = "frame has no size";
        return result;
    }

    const auto field = impl_->buildField(lines, frameSize);
    if (!field.valid) {
        result.failureReason = "could not build a distance field from the marking mask";
        return result;
    }

    const auto& cfg = impl_->config;
    const float halfWidth = impl_->pitch.dimensions().halfWidth();

    // --- Coarse sweep -------------------------------------------------------
    // Enumerate plausible cameras and score each. This is the expensive part
    // and only runs for the first frame of a shot.
    struct Candidate {
        CameraPose pose;
        float cost = std::numeric_limits<float>::max();
    };
    std::vector<Candidate> candidates;

    std::vector<float> sides;
    sides.push_back(-1.0f);
    if (cfg.searchBothSides) sides.push_back(1.0f);

    for (float side : sides) {
        for (const auto& [offset, height] : cfg.seedPositions) {
            const float camY = side * (halfWidth + offset);
            // Tilt is swept directly rather than derived from an aim point.
            // Tilt, focal length and height are strongly coupled — a higher,
            // more steeply angled camera looks much like a longer lens — so
            // the sweep has to cover tilt properly or the polish step starts
            // in the wrong basin and converges on a plausible-looking camera
            // with the pitch at the wrong scale.
            //
            // The useful range runs from aiming at the far touchline (the
            // shallowest sensible angle) to aiming at the near one.
            const float toFar = std::abs(camY) + halfWidth;
            const float toNear = std::max(1.0f, std::abs(camY) - halfWidth);
            const float tiltMin = std::atan2(height, toFar);
            const float tiltMax = std::atan2(height, toNear);

            for (int ti = 0; ti < std::max(1, cfg.tiltSteps); ++ti) {
                const float tt = cfg.tiltSteps <= 1
                                     ? 0.5f
                                     : static_cast<float>(ti) / (cfg.tiltSteps - 1);
                const float tilt = tiltMin + (tiltMax - tiltMin) * tt;

                for (int pi = 0; pi < std::max(1, cfg.panSteps); ++pi) {
                    const float panDeg =
                        cfg.panSteps <= 1
                            ? 0.0f
                            : -cfg.panSweepDegrees +
                                  2.0f * cfg.panSweepDegrees * pi / (cfg.panSteps - 1);

                    for (int fi = 0; fi < std::max(1, cfg.focalSteps); ++fi) {
                        const float t = cfg.focalSteps <= 1
                                            ? 0.0f
                                            : static_cast<float>(fi) / (cfg.focalSteps - 1);
                        const float focal =
                            cfg.minFocalPx * std::pow(cfg.maxFocalPx / cfg.minFocalPx, t);

                        CameraPose pose;
                        pose.x = 0.0f;
                        pose.y = camY;
                        pose.z = height;
                        pose.tilt = tilt;
                        pose.roll = 0.0f;
                        pose.focalPx = focal;
                        pose.principalX = static_cast<float>(frameSize.width) * 0.5f;
                        pose.principalY = static_cast<float>(frameSize.height) * 0.5f;
                        // pan 0 looks across the pitch from this side.
                        pose.pan = (camY < 0.0f ? 0.0f : kPi) + panDeg * kPi / 180.0f;
                        while (pose.pan > kPi) pose.pan -= 2.0f * kPi;
                        while (pose.pan < -kPi) pose.pan += 2.0f * kPi;

                        if (!cfg.bounds.contains(pose, halfWidth)) continue;

                        const float cost = impl_->score(pose, field).cost();
                        if (!std::isfinite(cost)) continue;
                        candidates.push_back({pose, cost});
                    }
                }
            }
        }
    }

    if (candidates.empty()) {
        result.failureReason = "no plausible camera could be formed for this frame";
        return result;
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.cost < b.cost; });

    // Pick a *diverse* set to polish. Taking the top N by cost alone returns N
    // near-identical cameras from the same cell of the sweep, so every polish
    // runs down into the same minimum and the extra work buys nothing. Keeping
    // candidates that differ meaningfully gives the polish several basins to
    // try, which is what actually raises the success rate.
    std::vector<Candidate> seeds;
    const int want = std::max(1, cfg.refineCandidates);
    for (const auto& c : candidates) {
        bool tooSimilar = false;
        for (const auto& s : seeds) {
            const bool closeAngles = std::abs(c.pose.pan - s.pose.pan) < 0.12f &&
                                     std::abs(c.pose.tilt - s.pose.tilt) < 0.08f;
            const bool closeFocal =
                std::abs(c.pose.focalPx - s.pose.focalPx) < s.pose.focalPx * 0.18f;
            const bool closePosition = std::abs(c.pose.y - s.pose.y) < 8.0f &&
                                       std::abs(c.pose.z - s.pose.z) < 6.0f;
            if (closeAngles && closeFocal && closePosition) {
                tooSimilar = true;
                break;
            }
        }
        if (tooSimilar) continue;
        seeds.push_back(c);
        if (static_cast<int>(seeds.size()) >= want) break;
    }
    if (seeds.empty()) seeds.push_back(candidates.front());

    // --- Polish each seed ---------------------------------------------------
    CameraPose best = seeds.front().pose;
    float bestCost = std::numeric_limits<float>::max();

    for (const auto& seed : seeds) {
        const CameraPose polished =
            impl_->refine(seed.pose, field, frameSize, cfg.refineIterations);
        const float cost = impl_->score(polished, field).cost();
        if (cost < bestCost) {
            bestCost = cost;
            best = polished;
        }
    }

    return impl_->finish(best, field, frameSize);
}

CalibrationResult PitchCalibrator::track(const LineDetectionResult& lines,
                                         const cv::Size& frameSize,
                                         const CameraPose& previous) const {
    CalibrationResult result;

    if (!lines.pitchVisible) {
        result.failureReason = lines.rejectReason.empty()
                                   ? "no pitch markings were detected in this frame"
                                   : lines.rejectReason;
        return result;
    }

    const auto field = impl_->buildField(lines, frameSize);
    if (!field.valid) {
        result.failureReason = "could not build a distance field from the marking mask";
        return result;
    }
    if (!pitchToImage(previous)) {
        result.failureReason = "the previous camera is not a valid projection";
        return result;
    }

    const CameraPose polished =
        impl_->refine(previous, field, frameSize, impl_->config.refineIterations);
    return impl_->finish(polished, field, frameSize);
}

cv::Mat PitchCalibrator::visualise(const cv::Mat& bgrFrame,
                                   const CalibrationResult& result) const {
    cv::Mat out;
    if (bgrFrame.empty()) return out;
    bgrFrame.copyTo(out);

    const int bannerH = 34;

    // Draw the model even when the fit was rejected: seeing where the search
    // got to is the only way to tell "nothing was visible" from "it found the
    // wrong part of the pitch", and the banner says which it was.
    if (result.pitchToImage.isValid()) {
        const Homography& H = result.pitchToImage;
        const cv::Scalar modelColour =
            result.ok ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 140, 255);

        auto drawPolyline = [&](const std::vector<Vec2>& pts, const cv::Scalar& colour,
                                int thickness) {
            std::vector<cv::Point> screen;
            screen.reserve(pts.size());
            for (const auto& p : pts) {
                const auto q = H.map(p);
                if (!q) {
                    // The run is broken by the horizon; flush what we have.
                    if (screen.size() > 1) {
                        cv::polylines(out, screen, false, colour, thickness, cv::LINE_AA);
                    }
                    screen.clear();
                    continue;
                }
                screen.emplace_back(static_cast<int>(std::lround(q->x)),
                                    static_cast<int>(std::lround(q->y)));
            }
            if (screen.size() > 1) {
                cv::polylines(out, screen, false, colour, thickness, cv::LINE_AA);
            }
        };

        for (const auto& seg : impl_->pitch.segments()) {
            std::vector<Vec2> pts;
            const int steps = 40;
            for (int i = 0; i <= steps; ++i) pts.push_back(seg.at(static_cast<float>(i) / steps));
            drawPolyline(pts, modelColour, 2);
        }
        for (const auto& arc : impl_->pitch.arcs()) {
            std::vector<Vec2> pts;
            const int steps = 96;
            for (int i = 0; i <= steps; ++i) pts.push_back(arc.at(static_cast<float>(i) / steps));
            drawPolyline(pts, modelColour, 2);
        }

        // Landmarks as circles, so a small misalignment is visible.
        for (int i = 0; i < PITCH_LANDMARK_COUNT; ++i) {
            const auto q = H.map(impl_->pitch.landmark(static_cast<PitchLandmark>(i)));
            if (!q) continue;
            const cv::Point c(static_cast<int>(std::lround(q->x)),
                              static_cast<int>(std::lround(q->y)));
            if (c.x < -50 || c.y < -50 || c.x > out.cols + 50 || c.y > out.rows + 50) continue;
            cv::circle(out, c, 5, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        }
    }

    std::ostringstream banner;
    if (result.ok) {
        banner << std::fixed << std::setprecision(2) << "CALIBRATED  markings "
               << static_cast<int>(result.markingsExplained * 100.0f) << "% explained to "
               << result.markingErrorPx << " px  coverage "
               << static_cast<int>(result.coverage * 100.0f) << "%  " << result.pose.describe();
    } else {
        banner << "NOT CALIBRATED: " << result.failureReason;
    }

    cv::rectangle(out, cv::Rect(0, 0, out.cols, bannerH), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(out, banner.str(), cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                result.ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 128, 255), 2, cv::LINE_AA);
    return out;
}

cv::Mat PitchCalibrator::plan(const std::vector<Vec2>& positionsMetres, int widthPx) const {
    const auto& dims = impl_->pitch.dimensions();
    const float margin = 4.0f;
    const float spanX = dims.length + 2.0f * margin;
    const float spanY = dims.width + 2.0f * margin;

    const int w = std::max(200, widthPx);
    const int h = std::max(100, static_cast<int>(std::lround(w * spanY / spanX)));

    cv::Mat img(h, w, CV_8UC3, cv::Scalar(35, 90, 45));

    auto toPx = [&](const Vec2& m) {
        const float u = (m.x + spanX * 0.5f) / spanX * static_cast<float>(w);
        // Flip Y so +Y (the far touchline) is drawn at the top.
        const float v = (1.0f - (m.y + spanY * 0.5f) / spanY) * static_cast<float>(h);
        return cv::Point(static_cast<int>(std::lround(u)), static_cast<int>(std::lround(v)));
    };

    for (const auto& seg : impl_->pitch.segments()) {
        cv::line(img, toPx(seg.a), toPx(seg.b), cv::Scalar(235, 240, 238), 2, cv::LINE_AA);
    }
    for (const auto& arc : impl_->pitch.arcs()) {
        std::vector<cv::Point> pts;
        const int steps = 96;
        for (int i = 0; i <= steps; ++i) pts.push_back(toPx(arc.at(static_cast<float>(i) / steps)));
        cv::polylines(img, pts, false, cv::Scalar(235, 240, 238), 2, cv::LINE_AA);
    }

    for (const auto& p : positionsMetres) {
        const bool onPitch = impl_->pitch.containsPoint(p, 2.0f);
        cv::circle(img, toPx(p), 6, onPitch ? cv::Scalar(40, 200, 255) : cv::Scalar(80, 80, 200),
                   cv::FILLED, cv::LINE_AA);
        cv::circle(img, toPx(p), 6, cv::Scalar(20, 20, 20), 1, cv::LINE_AA);
    }

    return img;
}

} // namespace hm::pitch
