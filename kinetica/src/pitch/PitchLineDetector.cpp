#include "Kinetica/pitch/PitchLineDetector.h"

#include "Kinetica/core/Logger.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace hm::pitch {

namespace {
constexpr const char* TAG = "PitchLineDetector";
constexpr float kPi = 3.14159265358979323846f;

/// Shift an image by (dx, dy), filling the exposed edge by replication. Used to
/// compare each pixel with its neighbours a fixed distance away:
/// out(x, y) = src(x - dx, y - dy), clamped to the image.
cv::Mat shifted(const cv::Mat& src, int dx, int dy) {
    // Pad by replication, then view the window that lines up. This gives the
    // same pixels as a nearest-neighbour warp, for the cost of one copy.
    const int left = std::max(dx, 0), top = std::max(dy, 0);
    cv::Mat padded;
    cv::copyMakeBorder(src, padded, top, std::max(-dy, 0), left, std::max(-dx, 0),
                       cv::BORDER_REPLICATE);
    return padded(cv::Rect(left - dx, top - dy, src.cols, src.rows));
}

/// Angle of a segment, folded into [0, pi).
float foldedAngle(const Vec2& a, const Vec2& b) {
    float t = std::atan2(b.y - a.y, b.x - a.x);
    while (t < 0.0f) t += kPi;
    while (t >= kPi) t -= kPi;
    return t;
}

/// Smallest difference between two folded angles, in [0, pi/2].
float angleDelta(float a, float b) {
    float d = std::abs(a - b);
    if (d > kPi * 0.5f) d = kPi - d;
    return d;
}

/// Perpendicular distance from p to the infinite line through a and b.
float pointLineDistance(const Vec2& p, const Vec2& a, const Vec2& b) {
    const Vec2 d = b - a;
    const float len = d.length();
    if (len < 1e-6f) return (p - a).length();
    return std::abs(d.x * (a.y - p.y) - d.y * (a.x - p.x)) / len;
}

/// Replace a group of collinear segments with the single segment spanning them,
/// by projecting every endpoint onto the group's dominant direction.
DetectedSegment collapse(const std::vector<DetectedSegment>& group) {
    // Direction from the longest member, which is the least noisy.
    const DetectedSegment* longest = &group.front();
    for (const auto& s : group) {
        if (s.length() > longest->length()) longest = &s;
    }
    Vec2 dir = (longest->b - longest->a).normalized();
    if (dir.length() < 1e-6f) dir = Vec2{1.0f, 0.0f};

    const Vec2 origin = longest->a;
    float tMin = 0.0f, tMax = 0.0f;
    bool first = true;
    float support = 0.0f;

    for (const auto& s : group) {
        support += s.support;
        for (const Vec2& p : {s.a, s.b}) {
            const float t = (p - origin).dot(dir);
            if (first) {
                tMin = tMax = t;
                first = false;
            } else {
                tMin = std::min(tMin, t);
                tMax = std::max(tMax, t);
            }
        }
    }

    DetectedSegment out;
    out.a = origin + dir * tMin;
    out.b = origin + dir * tMax;
    out.support = support;
    return out;
}

} // namespace

float DetectedSegment::angle() const {
    return foldedAngle(a, b);
}

// ---------------------------------------------------------------------------

struct PitchLineDetector::Impl {
    LineDetectorConfig config;

    explicit Impl(const LineDetectorConfig& c) : config(c) {}

    /// Pixels that are literally green, with no morphology applied. Players,
    /// the ball, the markings and the score graphic are all holes in this.
    cv::Mat rawGrassMask(const cv::Mat& bgr) const {
        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

        cv::Mat mask;
        cv::inRange(hsv,
                    cv::Scalar(config.grassHueMin, config.grassSaturationMin,
                               config.grassValueMin),
                    cv::Scalar(config.grassHueMax, 255, 255), mask);
        return mask;
    }

    cv::Mat grassMask(const cv::Mat& rawGrass) const {
        // Players, the ball, shadows and the markings themselves punch holes in
        // the green. Close them so the pitch reads as one region; the markings
        // are put back deliberately in the next stage.
        const int r = std::max(1, config.grassCloseRadius);
        const cv::Mat kernel =
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r + 1, 2 * r + 1));
        cv::Mat mask;
        cv::morphologyEx(rawGrass, mask, cv::MORPH_CLOSE, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));

        // Keep only the largest green region. The crowd, advertising hoardings
        // and a green-tinted graphic all produce green pixels, but the pitch is
        // the one big connected area.
        cv::Mat labels, stats, centroids;
        const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8);
        if (n > 1) {
            int bestLabel = 0;
            int bestArea = 0;
            for (int i = 1; i < n; ++i) {
                const int area = stats.at<int>(i, cv::CC_STAT_AREA);
                if (area > bestArea) {
                    bestArea = area;
                    bestLabel = i;
                }
            }
            if (bestLabel > 0) mask = (labels == bestLabel);
        }
        return mask;
    }

    /// A marking is a bright ridge *on grass*: brighter than what sits a short
    /// way to either side of it, with real grass on both of those sides, and
    /// bright in absolute terms.
    ///
    /// The "grass on both sides" rule is what separates a painted line from a
    /// player. White shorts and socks are also bright ridges, and in a league
    /// where one side plays in white a naive ridge test turns every player into
    /// a cluster of false markings. A painted line, by contrast, always has
    /// grass immediately either side of it. The same rule removes the score
    /// graphic, the hoardings and anything else that is not on the pitch.
    cv::Mat markingMask(const cv::Mat& bgr, const cv::Mat& grass,
                        const cv::Mat& rawGrass) const {
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

        cv::Mat accum = cv::Mat::zeros(gray.size(), CV_8U);
        const int contrast = std::max(1, config.markingContrast);

        for (int d : config.markingHalfWidths) {
            if (d < 1) continue;

            // Horizontal ridge test: brighter than the pixels d to the left and
            // d to the right, with grass at both. Catches markings running up
            // and down the frame.
            const cv::Mat left = shifted(gray, d, 0);
            const cv::Mat right = shifted(gray, -d, 0);
            cv::Mat flankH;
            cv::max(left, right, flankH);   // compare against the brighter flank
            cv::Mat ridgeH;
            cv::subtract(gray, flankH, ridgeH, cv::noArray(), CV_16S);

            cv::Mat hitH = ridgeH > contrast;
            cv::bitwise_and(hitH, shifted(rawGrass, d, 0), hitH);
            cv::bitwise_and(hitH, shifted(rawGrass, -d, 0), hitH);

            // Vertical ridge test, for markings running across the frame.
            const cv::Mat up = shifted(gray, 0, d);
            const cv::Mat down = shifted(gray, 0, -d);
            cv::Mat flankV;
            cv::max(up, down, flankV);
            cv::Mat ridgeV;
            cv::subtract(gray, flankV, ridgeV, cv::noArray(), CV_16S);

            cv::Mat hitV = ridgeV > contrast;
            cv::bitwise_and(hitV, shifted(rawGrass, 0, d), hitV);
            cv::bitwise_and(hitV, shifted(rawGrass, 0, -d), hitV);

            cv::Mat hit;
            cv::bitwise_or(hitH, hitV, hit);
            cv::bitwise_or(accum, hit, accum);
        }

        // Absolute brightness: markings are white paint, not a slightly lighter
        // mowing stripe.
        const cv::Mat bright = gray > config.markingValueMin;
        cv::bitwise_and(accum, bright, accum);

        // And they are on the pitch.
        cv::bitwise_and(accum, grass, accum);

        // Bridge the one-pixel gaps the ridge test leaves where a marking is
        // crossed by a player's leg or another marking.
        cv::morphologyEx(accum, accum, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
        return accum;
    }

    std::vector<DetectedSegment> segments(const cv::Mat& mask, double scale) const {
        std::vector<cv::Vec4i> raw;
        cv::HoughLinesP(mask, raw, 1.0, kPi / 360.0, config.houghThreshold,
                        config.minSegmentLength, config.maxSegmentGap);

        std::vector<DetectedSegment> out;
        out.reserve(raw.size());
        for (const auto& l : raw) {
            DetectedSegment s;
            // Back to the original frame's pixels.
            s.a = Vec2{static_cast<float>(l[0] * scale), static_cast<float>(l[1] * scale)};
            s.b = Vec2{static_cast<float>(l[2] * scale), static_cast<float>(l[3] * scale)};
            s.support = s.length();
            out.push_back(s);
        }
        return out;
    }

    /// Hough returns many near-duplicate fragments of the same marking. Group
    /// the ones that share an angle and an offset, and collapse each group.
    std::vector<DetectedSegment> merge(std::vector<DetectedSegment> in) const {
        std::sort(in.begin(), in.end(),
                  [](const DetectedSegment& x, const DetectedSegment& y) {
                      return x.length() > y.length();
                  });

        const float angleTol = static_cast<float>(config.mergeAngleToleranceDeg) * kPi / 180.0f;
        const auto offsetTol = static_cast<float>(config.mergeOffsetPx);

        std::vector<bool> used(in.size(), false);
        std::vector<DetectedSegment> out;

        for (size_t i = 0; i < in.size(); ++i) {
            if (used[i]) continue;
            used[i] = true;

            std::vector<DetectedSegment> group{in[i]};
            const float ai = in[i].angle();

            for (size_t j = i + 1; j < in.size(); ++j) {
                if (used[j]) continue;
                if (angleDelta(ai, in[j].angle()) > angleTol) continue;
                // Both endpoints must lie on the seed's infinite line, or two
                // parallel markings (the two touchlines) would be merged.
                if (pointLineDistance(in[j].a, in[i].a, in[i].b) > offsetTol) continue;
                if (pointLineDistance(in[j].b, in[i].a, in[i].b) > offsetTol) continue;

                group.push_back(in[j]);
                used[j] = true;
            }
            DetectedSegment merged = collapse(group);

            // Refuse a merge that bridged a gap nothing was found in. See
            // minSupportRatio: collapsing a group spans every member, so two
            // unrelated fragments at opposite ends of the frame become one
            // long line lying on nothing at all.
            const float span = merged.length();
            if (span > 0.0f &&
                merged.support < span * static_cast<float>(config.minSupportRatio)) {
                // Keep the group's longest member instead of inventing the
                // span: that fragment really was found.
                const DetectedSegment* longest = &group.front();
                for (const auto& s : group) {
                    if (s.length() > longest->length()) longest = &s;
                }
                merged = *longest;
            }
            out.push_back(merged);
        }

        std::sort(out.begin(), out.end(),
                  [](const DetectedSegment& x, const DetectedSegment& y) {
                      return x.length() > y.length();
                  });
        if (config.maxSegments > 0 && out.size() > static_cast<size_t>(config.maxSegments)) {
            out.resize(static_cast<size_t>(config.maxSegments));
        }
        return out;
    }
};

// ---------------------------------------------------------------------------

PitchLineDetector::PitchLineDetector(const LineDetectorConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

PitchLineDetector::~PitchLineDetector() = default;
PitchLineDetector::PitchLineDetector(PitchLineDetector&&) noexcept = default;
PitchLineDetector& PitchLineDetector::operator=(PitchLineDetector&&) noexcept = default;

const LineDetectorConfig& PitchLineDetector::config() const {
    return impl_->config;
}

void PitchLineDetector::setConfig(const LineDetectorConfig& config) {
    impl_->config = config;
}

LineDetectionResult PitchLineDetector::detect(const cv::Mat& bgrFrame) const {
    LineDetectionResult result;

    if (bgrFrame.empty()) {
        result.rejectReason = "empty frame";
        return result;
    }
    if (bgrFrame.type() != CV_8UC3) {
        result.rejectReason = "frame is not 8-bit BGR";
        return result;
    }

    // Work at a reduced height for speed; markings are still several pixels
    // wide at 720p and the segment coordinates are scaled back at the end.
    cv::Mat work = bgrFrame;
    double scale = 1.0;
    if (impl_->config.workingHeight > 0 && bgrFrame.rows > impl_->config.workingHeight) {
        scale = static_cast<double>(bgrFrame.rows) / impl_->config.workingHeight;
        cv::resize(bgrFrame, work,
                   cv::Size(static_cast<int>(std::lround(bgrFrame.cols / scale)),
                            impl_->config.workingHeight),
                   0, 0, cv::INTER_AREA);
    }

    const cv::Mat rawGrass = impl_->rawGrassMask(work);
    result.grassMask = impl_->grassMask(rawGrass);
    const double total = static_cast<double>(work.rows) * work.cols;
    result.grassFraction = static_cast<float>(cv::countNonZero(result.grassMask) / total);

    if (result.grassFraction < impl_->config.minGrassFraction) {
        result.rejectReason = "only " +
                              std::to_string(static_cast<int>(result.grassFraction * 100.0f)) +
                              "% of the frame is grass; not a usable pitch view";
        return result;
    }

    result.markingMask = impl_->markingMask(work, result.grassMask, rawGrass);
    const double grassPixels = std::max(1.0, static_cast<double>(cv::countNonZero(result.grassMask)));
    result.markingFraction =
        static_cast<float>(cv::countNonZero(result.markingMask) / grassPixels);

    if (result.markingFraction < impl_->config.minMarkingFraction) {
        result.rejectReason = "almost no painted markings visible on the grass";
        return result;
    }

    result.segments = impl_->merge(impl_->segments(result.markingMask, scale));

    if (result.segments.empty()) {
        result.rejectReason = "no straight markings long enough to use";
        return result;
    }

    result.pitchVisible = true;
    return result;
}

cv::Mat PitchLineDetector::visualise(const cv::Mat& bgrFrame, const LineDetectionResult& result) {
    cv::Mat out;
    if (bgrFrame.empty()) return out;
    bgrFrame.copyTo(out);

    auto upscale = [&](const cv::Mat& m) {
        if (m.empty()) return cv::Mat();
        if (m.size() == out.size()) return m;
        cv::Mat r;
        cv::resize(m, r, out.size(), 0, 0, cv::INTER_NEAREST);
        return r;
    };

    // Tint the grass region so it is obvious what was and was not considered.
    const cv::Mat grass = upscale(result.grassMask);
    if (!grass.empty()) {
        cv::Mat tint(out.size(), out.type(), cv::Scalar(0, 60, 0));
        cv::Mat blended;
        cv::addWeighted(out, 0.82, tint, 0.18, 0.0, blended);
        blended.copyTo(out, grass);
    }

    // Marking pixels in magenta.
    const cv::Mat marks = upscale(result.markingMask);
    if (!marks.empty()) out.setTo(cv::Scalar(255, 0, 255), marks);

    // Merged segments in yellow, numbered longest first.
    for (size_t i = 0; i < result.segments.size(); ++i) {
        const auto& s = result.segments[i];
        const cv::Point a(static_cast<int>(s.a.x), static_cast<int>(s.a.y));
        const cv::Point b(static_cast<int>(s.b.x), static_cast<int>(s.b.y));
        cv::line(out, a, b, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        if (i < 20) {
            cv::putText(out, std::to_string(i), (a + b) / 2, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
            cv::putText(out, std::to_string(i), (a + b) / 2, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
    }

    // A banner saying what the detector concluded.
    const std::string banner =
        result.pitchVisible
            ? ("pitch visible  grass " +
               std::to_string(static_cast<int>(result.grassFraction * 100.0f)) + "%  markings " +
               std::to_string(result.markingFraction * 100.0f).substr(0, 4) + "%  segments " +
               std::to_string(result.segments.size()))
            : ("REJECTED: " + result.rejectReason);

    cv::rectangle(out, cv::Rect(0, 0, out.cols, 34), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(out, banner, cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                result.pitchVisible ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 128, 255), 2,
                cv::LINE_AA);
    return out;
}

} // namespace hm::pitch
