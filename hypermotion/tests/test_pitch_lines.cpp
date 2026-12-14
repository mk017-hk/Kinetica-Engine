// Tests for PitchLineDetector.
//
// These do not need footage. A pitch is rendered through a known camera onto a
// green canvas — markings, mowing stripes, players in white kit and a score
// graphic — and the detector is asked to find the markings and nothing else.
// Rendering the test image through the same camera model the pitch tests use
// means the expected answer is known exactly.

#include <gtest/gtest.h>

#include "HyperMotion/pitch/Homography.h"
#include "HyperMotion/pitch/PitchLineDetector.h"
#include "HyperMotion/pitch/PitchModel.h"

#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>

#include <cmath>

using namespace hm;
using namespace hm::pitch;

namespace {

constexpr int kW = 1280;
constexpr int kH = 720;

Homography cameraHomography(const Eigen::Vector3d& centre, const Eigen::Vector3d& lookAt,
                            double focalPx) {
    const Eigen::Vector3d worldUp(0.0, 0.0, 1.0);
    const Eigen::Vector3d forward = (lookAt - centre).normalized();
    const Eigen::Vector3d right = forward.cross(worldUp).normalized();
    const Eigen::Vector3d down = forward.cross(right).normalized();

    Eigen::Matrix3d R;
    R.row(0) = right;
    R.row(1) = down;
    R.row(2) = forward;
    const Eigen::Vector3d t = -R * centre;

    Eigen::Matrix3d K;
    K << focalPx, 0.0, kW / 2.0, 0.0, focalPx, kH / 2.0, 0.0, 0.0, 1.0;

    Eigen::Matrix3d Rt;
    Rt.col(0) = R.col(0);
    Rt.col(1) = R.col(1);
    Rt.col(2) = t;
    const Eigen::Matrix3d H = K * Rt;

    return Homography({H(0, 0), H(0, 1), H(0, 2), H(1, 0), H(1, 1), H(1, 2), H(2, 0), H(2, 1),
                       H(2, 2)});
}

cv::Point toPoint(const Vec2& v) {
    return {static_cast<int>(std::lround(v.x)), static_cast<int>(std::lround(v.y))};
}

/// Render a pitch as a broadcast camera would see it.
///
/// `withPlayers` adds figures in white shorts, which is the case that defeats a
/// naive bright-ridge detector. `withStripes` adds mowing bands, which are a
/// brightness change with no white paint.
cv::Mat renderPitch(const Homography& pitchToImage, const PitchModel& pitch, bool withPlayers,
                    bool withStripes, bool withGraphic) {
    cv::Mat img(kH, kW, CV_8UC3, cv::Scalar(40, 110, 55));   // BGR, a mid green

    if (withStripes) {
        // Mowing bands run across the pitch every 5 m, alternating lighter and
        // darker. No paint is involved, so none of this should be detected.
        for (int band = -12; band < 12; ++band) {
            if (band % 2 != 0) continue;
            std::vector<cv::Point> quad;
            bool ok = true;
            const float x0 = band * 5.0f, x1 = x0 + 5.0f;
            for (const Vec2& corner :
                 {Vec2{x0, -34.0f}, Vec2{x1, -34.0f}, Vec2{x1, 34.0f}, Vec2{x0, 34.0f}}) {
                const auto p = pitchToImage.map(corner);
                if (!p) { ok = false; break; }
                quad.push_back(toPoint(*p));
            }
            if (ok) cv::fillConvexPoly(img, quad, cv::Scalar(46, 126, 63), cv::LINE_AA);
        }
    }

    // The painted markings. Line width shrinks with distance, as it does in a
    // real frame, so the detector has to cope with several scales.
    auto drawPitchLine = [&](const Vec2& a, const Vec2& b) {
        const auto pa = pitchToImage.map(a);
        const auto pb = pitchToImage.map(b);
        if (!pa || !pb) return;
        const auto scale = pitchToImage.localScale((a + b) * 0.5f);
        const int thickness =
            std::clamp(static_cast<int>(std::lround(0.12 * (scale ? *scale : 10.0))), 2, 12);
        cv::line(img, toPoint(*pa), toPoint(*pb), cv::Scalar(235, 240, 238), thickness,
                 cv::LINE_AA);
    };

    for (const auto& seg : pitch.segments()) drawPitchLine(seg.a, seg.b);
    for (const auto& arc : pitch.arcs()) {
        const int steps = 96;
        for (int i = 0; i < steps; ++i) {
            drawPitchLine(arc.at(static_cast<float>(i) / steps),
                          arc.at(static_cast<float>(i + 1) / steps));
        }
    }

    if (withPlayers) {
        // Figures standing on the grass: dark shirt, white shorts, white socks.
        // The shorts are exactly the bright-on-grass ridge that a naive
        // detector mistakes for a marking.
        const Vec2 spots[] = {{-20.0f, -8.0f}, {-6.0f, 4.0f}, {5.0f, -12.0f},
                              {14.0f, 9.0f},   {-30.0f, 2.0f}, {25.0f, -3.0f}};
        for (const Vec2& spot : spots) {
            const auto feet = pitchToImage.map(spot);
            if (!feet) continue;
            const auto scale = pitchToImage.localScale(spot);
            if (!scale) continue;
            const int h = std::max(20, static_cast<int>(1.8 * *scale));   // 1.8 m tall
            const int w = std::max(6, h / 4);
            const cv::Point f = toPoint(*feet);

            cv::rectangle(img, cv::Rect(f.x - w / 2, f.y - h, w, h / 2),
                          cv::Scalar(60, 40, 150), cv::FILLED);                   // shirt
            cv::rectangle(img, cv::Rect(f.x - w / 2, f.y - h / 2, w, h / 4),
                          cv::Scalar(240, 245, 245), cv::FILLED);                 // white shorts
            cv::rectangle(img, cv::Rect(f.x - w / 2, f.y - h / 6, w / 3, h / 6),
                          cv::Scalar(238, 243, 243), cv::FILLED);                 // white socks
            cv::rectangle(img, cv::Rect(f.x + w / 6, f.y - h / 6, w / 3, h / 6),
                          cv::Scalar(238, 243, 243), cv::FILLED);
        }
    }

    if (withGraphic) {
        // A score bug: a bright rectangle that is not on the grass at all.
        cv::rectangle(img, cv::Rect(30, 20, 300, 70), cv::Scalar(250, 250, 250), cv::FILLED);
        cv::rectangle(img, cv::Rect(40, 30, 280, 50), cv::Scalar(90, 20, 20), cv::FILLED);
    }

    return img;
}

/// Shortest distance from a point to a segment.
float pointSegmentDistance(const Vec2& p, const Vec2& a, const Vec2& b) {
    const Vec2 ab = b - a;
    const float len2 = ab.dot(ab);
    if (len2 < 1e-9f) return (p - a).length();
    float t = (p - a).dot(ab) / len2;
    t = std::clamp(t, 0.0f, 1.0f);
    return (p - (a + ab * t)).length();
}

/// Perpendicular distance from p to the infinite line through a and b.
float pointLineDistance(const Vec2& p, const Vec2& a, const Vec2& b) {
    const Vec2 d = b - a;
    const float len = d.length();
    if (len < 1e-6f) return (p - a).length();
    return std::abs(d.x * (a.y - p.y) - d.y * (a.x - p.x)) / len;
}

/// True when a detected segment lies along the given image-space marking.
///
/// The test is collinearity with the *infinite* line plus comparable length,
/// not containment within the reference endpoints: a detector quite properly
/// runs a few pixels past a touchline where the corner arc continues the paint,
/// and that is not a miss.
bool matchesLine(const DetectedSegment& s, const Vec2& a, const Vec2& b, float tolPx) {
    if (pointLineDistance(s.a, a, b) >= tolPx) return false;
    if (pointLineDistance(s.b, a, b) >= tolPx) return false;
    const float reference = (b - a).length();
    return reference < 1e-3f || s.length() > reference * 0.5f;
}

} // namespace

class SyntheticPitch : public ::testing::Test {
protected:
    PitchModel pitch_;
    // High in the stands at the halfway line, so most of the pitch is in shot.
    Homography camera_ = cameraHomography({0.0, -75.0, 30.0}, {0.0, 0.0, 0.0}, 700.0);
    PitchLineDetector detector_;

    Vec2 project(const Vec2& m) const { return camera_.mapOr(m); }
};

TEST_F(SyntheticPitch, FindsTheMarkingsOnACleanPitch) {
    const cv::Mat img = renderPitch(camera_, pitch_, false, false, false);
    const auto result = detector_.detect(img);

    ASSERT_TRUE(result.pitchVisible) << result.rejectReason;
    EXPECT_GT(result.grassFraction, 0.8f);
    EXPECT_GT(result.markingFraction, 0.004f);
    EXPECT_GE(result.segments.size(), 4u);
}

TEST_F(SyntheticPitch, RecoversTheHalfwayLineAndTheTouchlines) {
    const cv::Mat img = renderPitch(camera_, pitch_, false, false, false);
    const auto result = detector_.detect(img);
    ASSERT_TRUE(result.pitchVisible) << result.rejectReason;

    struct Want { const char* name; Vec2 a, b; bool found = false; };
    Want wants[] = {
        {"halfway line", project(pitch_.landmark(PitchLandmark::HalfwayBottom)),
         project(pitch_.landmark(PitchLandmark::HalfwayTop))},
        {"far touchline", project(pitch_.landmark(PitchLandmark::CornerLeftTop)),
         project(pitch_.landmark(PitchLandmark::CornerRightTop))},
        {"near touchline", project(pitch_.landmark(PitchLandmark::CornerLeftBottom)),
         project(pitch_.landmark(PitchLandmark::CornerRightBottom))},
    };

    for (auto& w : wants) {
        for (const auto& s : result.segments) {
            if (matchesLine(s, w.a, w.b, 6.0f)) { w.found = true; break; }
        }
        EXPECT_TRUE(w.found) << "did not detect the " << w.name;
    }
}

TEST_F(SyntheticPitch, MowingStripesAreNotMarkings) {
    // Stripes change the brightness of the grass but involve no white paint.
    // Compare like with like: the same scene with and without them.
    const cv::Mat plain = renderPitch(camera_, pitch_, false, false, false);
    const cv::Mat striped = renderPitch(camera_, pitch_, false, true, false);

    const auto a = detector_.detect(plain);
    const auto b = detector_.detect(striped);
    ASSERT_TRUE(a.pitchVisible) << a.rejectReason;
    ASSERT_TRUE(b.pitchVisible) << b.rejectReason;

    // Stripes must not meaningfully increase what is called a marking.
    EXPECT_LT(b.markingFraction, a.markingFraction * 1.6f)
        << "mowing stripes were detected as markings: " << a.markingFraction << " -> "
        << b.markingFraction;
}

TEST_F(SyntheticPitch, PlayersInWhiteShortsAreNotMarkings) {
    // This is the case that a plain bright-ridge test gets wrong. The detector
    // requires grass on both sides of a marking, which a player does not have.
    const cv::Mat without = renderPitch(camera_, pitch_, false, false, false);
    const cv::Mat with = renderPitch(camera_, pitch_, true, false, false);

    const auto a = detector_.detect(without);
    const auto b = detector_.detect(with);
    ASSERT_TRUE(a.pitchVisible) << a.rejectReason;
    ASSERT_TRUE(b.pitchVisible) << b.rejectReason;

    EXPECT_LT(b.markingFraction, a.markingFraction * 1.5f)
        << "players were detected as markings: " << a.markingFraction << " -> "
        << b.markingFraction;

    // And no detected segment should run down a player.
    const Vec2 spots[] = {{-20.0f, -8.0f}, {-6.0f, 4.0f}, {5.0f, -12.0f},
                          {14.0f, 9.0f},   {-30.0f, 2.0f}, {25.0f, -3.0f}};
    for (const Vec2& spot : spots) {
        const Vec2 feet = project(spot);
        for (const auto& s : b.segments) {
            // A short segment passing very close to a player's feet, and not
            // along any real marking, would be kit mistaken for paint.
            if (s.length() < 60.0f && pointSegmentDistance(feet, s.a, s.b) < 4.0f) {
                ADD_FAILURE() << "a segment of length " << s.length()
                              << " px was found on the player at (" << spot.x << ", " << spot.y
                              << ") m";
            }
        }
    }
}

TEST_F(SyntheticPitch, ScoreGraphicsAreNotMarkings) {
    const cv::Mat img = renderPitch(camera_, pitch_, false, false, true);
    const auto result = detector_.detect(img);
    ASSERT_TRUE(result.pitchVisible) << result.rejectReason;

    // The graphic occupies roughly x in [30, 330], y in [20, 90]. Nothing
    // detected should sit inside it.
    const cv::Rect2f bug(25.0f, 15.0f, 310.0f, 80.0f);
    for (const auto& s : result.segments) {
        EXPECT_FALSE(bug.contains(cv::Point2f(s.a.x, s.a.y)) &&
                     bug.contains(cv::Point2f(s.b.x, s.b.y)))
            << "a segment was detected inside the score graphic";
    }
}

TEST_F(SyntheticPitch, EverythingTogetherStillWorks) {
    const cv::Mat img = renderPitch(camera_, pitch_, true, true, true);
    const auto result = detector_.detect(img);

    ASSERT_TRUE(result.pitchVisible) << result.rejectReason;
    EXPECT_GE(result.segments.size(), 4u);

    const Vec2 a = project(pitch_.landmark(PitchLandmark::HalfwayBottom));
    const Vec2 b = project(pitch_.landmark(PitchLandmark::HalfwayTop));
    bool foundHalfway = false;
    for (const auto& s : result.segments) {
        if (matchesLine(s, a, b, 8.0f)) { foundHalfway = true; break; }
    }
    EXPECT_TRUE(foundHalfway) << "lost the halfway line once stripes, players and a graphic "
                                 "were added";
}

// ---------------------------------------------------------------------------
// Refusal
// ---------------------------------------------------------------------------

TEST(PitchLineDetectorRefusal, EmptyFrame) {
    const PitchLineDetector d;
    const auto r = d.detect(cv::Mat());
    EXPECT_FALSE(r.pitchVisible);
    EXPECT_EQ("empty frame", r.rejectReason);
}

TEST(PitchLineDetectorRefusal, WrongPixelType) {
    const PitchLineDetector d;
    const cv::Mat gray(100, 100, CV_8UC1, cv::Scalar(0));
    const auto r = d.detect(gray);
    EXPECT_FALSE(r.pitchVisible);
    EXPECT_NE(std::string::npos, r.rejectReason.find("BGR"));
}

TEST(PitchLineDetectorRefusal, CrowdShotHasNoGrass) {
    // A frame with no green in it at all.
    cv::Mat crowd(kH, kW, CV_8UC3, cv::Scalar(70, 60, 120));
    cv::randu(crowd, cv::Scalar(40, 30, 90), cv::Scalar(110, 90, 160));

    const PitchLineDetector d;
    const auto r = d.detect(crowd);
    EXPECT_FALSE(r.pitchVisible);
    EXPECT_NE(std::string::npos, r.rejectReason.find("grass"));
}

TEST(PitchLineDetectorRefusal, BlankGrassHasNothingToCalibrateAgainst) {
    // A close-up of grass with no markings in shot: plenty of green, nothing to
    // register against. The detector must say so rather than return noise.
    cv::Mat grass(kH, kW, CV_8UC3, cv::Scalar(40, 110, 55));
    cv::randn(grass, cv::Scalar(40, 110, 55), cv::Scalar(4, 6, 4));

    const PitchLineDetector d;
    const auto r = d.detect(grass);
    EXPECT_FALSE(r.pitchVisible);
    EXPECT_FALSE(r.rejectReason.empty());
}

TEST(PitchLineDetectorRefusal, RejectReasonIsEmptyWhenAccepted) {
    PitchModel pitch;
    const auto cam = cameraHomography({0.0, -75.0, 30.0}, {0.0, 0.0, 0.0}, 700.0);
    const cv::Mat img = renderPitch(cam, pitch, false, false, false);

    const PitchLineDetector d;
    const auto r = d.detect(img);
    ASSERT_TRUE(r.pitchVisible) << r.rejectReason;
    EXPECT_TRUE(r.rejectReason.empty());
}

// ---------------------------------------------------------------------------
// Mechanics
// ---------------------------------------------------------------------------

TEST(PitchLineDetectorMechanics, SegmentCoordinatesAreInTheOriginalFramesPixels) {
    PitchModel pitch;
    const auto cam = cameraHomography({0.0, -75.0, 30.0}, {0.0, 0.0, 0.0}, 700.0);
    const cv::Mat img = renderPitch(cam, pitch, false, false, false);

    // Force a working height well below the frame height, so the detector must
    // scale its results back up.
    LineDetectorConfig cfg;
    cfg.workingHeight = 360;
    const PitchLineDetector d(cfg);

    const auto r = d.detect(img);
    ASSERT_TRUE(r.pitchVisible) << r.rejectReason;

    bool sawLowerHalf = false;
    for (const auto& s : r.segments) {
        EXPECT_GE(s.a.x, -2.0f);
        EXPECT_LE(s.a.x, static_cast<float>(img.cols) + 2.0f);
        EXPECT_GE(s.a.y, -2.0f);
        EXPECT_LE(s.a.y, static_cast<float>(img.rows) + 2.0f);
        if (s.a.y > img.rows / 2.0f || s.b.y > img.rows / 2.0f) sawLowerHalf = true;
    }
    // If the scaling back were missing, everything would sit in the top half.
    EXPECT_TRUE(sawLowerHalf);
}

// Merging collinear fragments is what rebuilds a marking that players have
// broken into pieces. Left unchecked it also invents lines: the top of the
// centre circle and the tops of both penalty arcs are very nearly collinear,
// so merging them produces a full-width "line" lying on nothing but grass.
// Measured on this render, two such phantoms accounted for 40% of all detected
// line length, and they were enough to make a perfectly correct camera look
// like it had failed to explain a third of the pitch.
//
// Every real marking here is covered by fragments along its whole span, so it
// has support at least equal to its length. A merge that bridges a void does
// not.
TEST(PitchLineDetectorMechanics, MergingDoesNotInventLinesAcrossEmptyGrass) {
    PitchModel pitch;
    const auto cam = cameraHomography({0.0, -52.0, 20.0}, {0.0, 0.0, 0.0}, 1100.0);
    const cv::Mat img = renderPitch(cam, pitch, false, false, false);

    const PitchLineDetector d;
    const auto r = d.detect(img);
    ASSERT_TRUE(r.pitchVisible) << r.rejectReason;
    ASSERT_FALSE(r.segments.empty());

    for (const auto& s : r.segments) {
        ASSERT_GT(s.length(), 0.0f);
        EXPECT_GE(s.support, s.length() * 0.85f)
            << "a segment " << s.length() << " px long is backed by only " << s.support
            << " px of detected marking, so most of it lies on nothing";
    }
}

TEST(PitchLineDetectorMechanics, SegmentsAreSortedLongestFirst) {
    PitchModel pitch;
    const auto cam = cameraHomography({0.0, -75.0, 30.0}, {0.0, 0.0, 0.0}, 700.0);
    const cv::Mat img = renderPitch(cam, pitch, false, false, false);

    const PitchLineDetector d;
    const auto r = d.detect(img);
    ASSERT_TRUE(r.pitchVisible) << r.rejectReason;

    for (size_t i = 1; i < r.segments.size(); ++i) {
        EXPECT_GE(r.segments[i - 1].length(), r.segments[i].length());
    }
}

TEST(PitchLineDetectorMechanics, MaxSegmentsIsHonoured) {
    PitchModel pitch;
    const auto cam = cameraHomography({0.0, -75.0, 30.0}, {0.0, 0.0, 0.0}, 700.0);
    const cv::Mat img = renderPitch(cam, pitch, false, false, false);

    LineDetectorConfig cfg;
    cfg.maxSegments = 3;
    const PitchLineDetector d(cfg);

    const auto r = d.detect(img);
    ASSERT_TRUE(r.pitchVisible) << r.rejectReason;
    EXPECT_LE(r.segments.size(), 3u);
}

TEST(PitchLineDetectorMechanics, SegmentAngleIsFoldedIntoHalfATurn) {
    DetectedSegment s;
    s.a = Vec2{0.0f, 0.0f};
    s.b = Vec2{10.0f, 0.0f};
    EXPECT_NEAR(0.0f, s.angle(), 1e-5f);

    // Reversing a segment must not change its angle.
    DetectedSegment r;
    r.a = Vec2{10.0f, 0.0f};
    r.b = Vec2{0.0f, 0.0f};
    EXPECT_NEAR(s.angle(), r.angle(), 1e-5f);

    DetectedSegment diag;
    diag.a = Vec2{0.0f, 0.0f};
    diag.b = Vec2{10.0f, 10.0f};
    EXPECT_NEAR(3.14159265f / 4.0f, diag.angle(), 1e-4f);
}

TEST(PitchLineDetectorMechanics, ConfigRoundTrips) {
    LineDetectorConfig cfg;
    cfg.markingContrast = 99;
    PitchLineDetector d(cfg);
    EXPECT_EQ(99, d.config().markingContrast);

    cfg.markingContrast = 7;
    d.setConfig(cfg);
    EXPECT_EQ(7, d.config().markingContrast);
}

TEST(PitchLineDetectorMechanics, VisualiseProducesAnImageOfTheRightSize) {
    PitchModel pitch;
    const auto cam = cameraHomography({0.0, -75.0, 30.0}, {0.0, 0.0, 0.0}, 700.0);
    const cv::Mat img = renderPitch(cam, pitch, false, false, false);

    const PitchLineDetector d;
    const auto r = d.detect(img);
    const cv::Mat vis = PitchLineDetector::visualise(img, r);

    ASSERT_FALSE(vis.empty());
    EXPECT_EQ(img.size(), vis.size());
    EXPECT_EQ(img.type(), vis.type());

    EXPECT_TRUE(PitchLineDetector::visualise(cv::Mat(), r).empty());
}
