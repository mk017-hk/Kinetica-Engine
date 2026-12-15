// Tests for CameraPose and PitchCalibrator.
//
// The calibrator is checked the only way that proves anything: render a pitch
// through a camera whose parameters are known exactly, hand the render to the
#include "Kinetica/pitch/ShotCamera.h"
// calibrator with no hint of the answer, and compare what comes back against
// the truth — in metres, not in pixels.
//
// Everything allows for the half-turn ambiguity. A football pitch maps onto
// itself when rotated 180 degrees about the centre mark, so the calibrator can
// return either the true camera or its twin on the far side, and both are
// metrically correct. Tests that ignored this would fail at random.

#include <gtest/gtest.h>

#include "Kinetica/pitch/CameraPose.h"
#include "Kinetica/pitch/PitchCalibrator.h"
#include "Kinetica/pitch/PitchLineDetector.h"
#include "Kinetica/pitch/PitchModel.h"

#include <opencv2/imgproc.hpp>

#include <cmath>

using namespace hm;
using namespace hm::pitch;

namespace {

constexpr int kW = 1280;
constexpr int kH = 720;
constexpr float kPi = 3.14159265358979323846f;

CameraPose mainCamera() {
    CameraPose p;
    p.x = 0.0f;
    p.y = -52.0f;     // 18 m outside the touchline
    p.z = 20.0f;
    p.pan = 0.0f;     // looking straight across
    p.tilt = std::atan2(20.0f, 52.0f);
    p.roll = 0.0f;
    p.focalPx = 1100.0f;
    p.principalX = kW / 2.0f;
    p.principalY = kH / 2.0f;
    return p;
}

/// Render the pitch as that camera sees it, with the clutter a real frame has.
cv::Mat render(const CameraPose& pose, const PitchModel& pitch, bool withPlayers = true) {
    const auto H = pitchToImage(pose);
    EXPECT_TRUE(H.has_value());
    if (!H) return {};

    cv::Mat img(kH, kW, CV_8UC3, cv::Scalar(40, 110, 55));

    auto toPoint = [](const Vec2& v) {
        return cv::Point(static_cast<int>(std::lround(v.x)), static_cast<int>(std::lround(v.y)));
    };
    auto drawLine = [&](const Vec2& a, const Vec2& b) {
        const auto pa = H->map(a);
        const auto pb = H->map(b);
        if (!pa || !pb) return;
        const auto s = H->localScale((a + b) * 0.5f);
        const int th = std::clamp(static_cast<int>(std::lround(0.12 * (s ? *s : 10.0))), 2, 10);
        cv::line(img, toPoint(*pa), toPoint(*pb), cv::Scalar(235, 240, 238), th, cv::LINE_AA);
    };

    for (const auto& seg : pitch.segments()) drawLine(seg.a, seg.b);
    for (const auto& arc : pitch.arcs()) {
        for (int i = 0; i < 96; ++i) {
            drawLine(arc.at(static_cast<float>(i) / 96.0f), arc.at(static_cast<float>(i + 1) / 96.0f));
        }
    }

    if (withPlayers) {
        const Vec2 spots[] = {{-24.0f, -10.0f}, {-8.0f, 6.0f},  {4.0f, -14.0f},
                              {16.0f, 11.0f},   {-34.0f, 3.0f}, {28.0f, -5.0f},
                              {0.0f, 0.0f},     {12.0f, -20.0f}};
        for (const Vec2& spot : spots) {
            const auto feet = H->map(spot);
            const auto scale = H->localScale(spot);
            if (!feet || !scale) continue;
            const int h = std::max(16, static_cast<int>(1.8 * *scale));
            const int w = std::max(5, h / 4);
            const cv::Point f = toPoint(*feet);
            cv::rectangle(img, cv::Rect(f.x - w / 2, f.y - h, w, h / 2), cv::Scalar(60, 40, 150),
                          cv::FILLED);
            cv::rectangle(img, cv::Rect(f.x - w / 2, f.y - h / 2, w, h / 4),
                          cv::Scalar(240, 245, 245), cv::FILLED);
        }
    }
    return img;
}

/// The half-turn twin of a pitch position.
Vec2 halfTurn(const Vec2& p) {
    return {-p.x, -p.y};
}

/// Distance from `got` to whichever of `want` or its half-turn twin is closer.
float errorUpToHalfTurn(const Vec2& got, const Vec2& want) {
    return std::min((got - want).length(), (got - halfTurn(want)).length());
}

} // namespace

// ===========================================================================
// CameraPose
// ===========================================================================

TEST(CameraPoseBasics, DescribeMentionsPositionAngleAndFocal) {
    const CameraPose p = mainCamera();
    const std::string s = p.describe();
    EXPECT_NE(std::string::npos, s.find("camera at"));
    EXPECT_NE(std::string::npos, s.find("pan"));
    EXPECT_NE(std::string::npos, s.find("tilt"));
    EXPECT_NE(std::string::npos, s.find("f "));
}

TEST(CameraPoseBasics, NonFinitePoseIsRejected) {
    CameraPose p = mainCamera();
    EXPECT_TRUE(p.isFinite());
    p.tilt = std::nan("");
    EXPECT_FALSE(p.isFinite());
    EXPECT_FALSE(pitchToImage(p).has_value());
}

TEST(CameraPoseBasics, ZeroOrNegativeFocalHasNoProjection) {
    CameraPose p = mainCamera();
    p.focalPx = 0.0f;
    EXPECT_FALSE(pitchToImage(p).has_value());
    p.focalPx = -1200.0f;
    EXPECT_FALSE(pitchToImage(p).has_value());
}

TEST(CameraPoseBasics, ProjectionPutsTheAimPointAtThePrincipalPoint) {
    // A camera aimed at the centre mark should put it in the middle of frame.
    const CameraPose p = mainCamera();
    const auto H = pitchToImage(p);
    ASSERT_TRUE(H.has_value());

    const auto centre = H->map(Vec2{0.0f, 0.0f});
    ASSERT_TRUE(centre.has_value());
    EXPECT_NEAR(p.principalX, centre->x, 1.0f);
    EXPECT_NEAR(p.principalY, centre->y, 1.0f);
}

TEST(CameraPoseBasics, NearerGroundIsLowerInFrame) {
    const CameraPose p = mainCamera();
    const auto H = pitchToImage(p);
    ASSERT_TRUE(H.has_value());

    const auto near = H->map(Vec2{0.0f, -30.0f});
    const auto far = H->map(Vec2{0.0f, 30.0f});
    ASSERT_TRUE(near.has_value() && far.has_value());
    EXPECT_GT(near->y, far->y);
}

TEST(CameraPoseBasics, PanMovesTheViewAcrossThePitch) {
    CameraPose p = mainCamera();
    const auto straight = pitchToImage(p);
    ASSERT_TRUE(straight.has_value());
    const auto centreStraight = straight->map(Vec2{0.0f, 0.0f});
    ASSERT_TRUE(centreStraight.has_value());

    p.pan += 0.2f;
    const auto panned = pitchToImage(p);
    ASSERT_TRUE(panned.has_value());
    const auto centrePanned = panned->map(Vec2{0.0f, 0.0f});
    ASSERT_TRUE(centrePanned.has_value());

    // Panning towards +X moves what is at the centre of the pitch towards the
    // left of the image.
    EXPECT_LT(centrePanned->x, centreStraight->x);
}

TEST(CameraPoseBasics, ImageToPitchInvertsPitchToImage) {
    const CameraPose p = mainCamera();
    const auto fwd = pitchToImage(p);
    const auto inv = imageToPitch(p);
    ASSERT_TRUE(fwd.has_value());
    ASSERT_TRUE(inv.has_value());

    for (const Vec2 m : {Vec2{0, 0}, Vec2{-30, 12}, Vec2{25, -20}, Vec2{50, 30}}) {
        const auto px = fwd->map(m);
        ASSERT_TRUE(px.has_value());
        const auto back = inv->map(*px);
        ASSERT_TRUE(back.has_value());
        EXPECT_NEAR(m.x, back->x, 0.02f);
        EXPECT_NEAR(m.y, back->y, 0.02f);
    }
}

TEST(CameraPoseBasics, HorizonIsAboveEverythingOnTheGrass) {
    const CameraPose p = mainCamera();
    const auto H = pitchToImage(p);
    ASSERT_TRUE(H.has_value());

    const auto hy = horizonY(p, static_cast<float>(kW) / 2.0f);
    ASSERT_TRUE(hy.has_value());

    // The far touchline is the most distant grass in shot, so it is the closest
    // thing to the horizon, and still below it.
    const auto farSide = H->map(Vec2{0.0f, 34.0f});
    ASSERT_TRUE(farSide.has_value());
    EXPECT_GT(farSide->y, *hy);
}

TEST(CameraBoundsTest, AcceptsAPlausibleBroadcastCameraOnEitherSide) {
    const CameraBounds bounds;
    const float halfWidth = 34.0f;

    EXPECT_TRUE(bounds.contains(mainCamera(), halfWidth));

    // The same camera on the far touchline, looking back across.
    CameraPose farSide = mainCamera();
    farSide.y = 52.0f;
    farSide.pan = kPi;
    EXPECT_TRUE(bounds.contains(farSide, halfWidth));
}

TEST(CameraBoundsTest, RejectsCamerasThatCouldNotExist) {
    const CameraBounds bounds;
    const float halfWidth = 34.0f;

    {   // Underground.
        CameraPose p = mainCamera();
        p.z = -5.0f;
        EXPECT_FALSE(bounds.contains(p, halfWidth));
    }
    {   // Standing on the pitch.
        CameraPose p = mainCamera();
        p.y = -10.0f;
        EXPECT_FALSE(bounds.contains(p, halfWidth));
    }
    {   // In orbit.
        CameraPose p = mainCamera();
        p.z = 400.0f;
        EXPECT_FALSE(bounds.contains(p, halfWidth));
    }
    {   // Looking up at the sky.
        CameraPose p = mainCamera();
        p.tilt = -0.4f;
        EXPECT_FALSE(bounds.contains(p, halfWidth));
    }
    {   // Pointed away from the ground entirely.
        CameraPose p = mainCamera();
        p.pan = kPi;   // a camera at -Y looking further away from the pitch
        EXPECT_FALSE(bounds.contains(p, halfWidth));
    }
    {   // On its side.
        CameraPose p = mainCamera();
        p.roll = 1.0f;
        EXPECT_FALSE(bounds.contains(p, halfWidth));
    }
    {   // Absurd lens.
        CameraPose p = mainCamera();
        p.focalPx = 50.0f;
        EXPECT_FALSE(bounds.contains(p, halfWidth));
    }
}

// ===========================================================================
// Calibration against a camera whose answer is known
// ===========================================================================

class Calibration : public ::testing::Test {
protected:
    PitchModel pitch_;
    PitchLineDetector detector_;
    PitchCalibrator calibrator_;

    CalibrationResult run(const cv::Mat& img) const {
        const auto lines = detector_.detect(img);
        EXPECT_TRUE(lines.pitchVisible) << lines.rejectReason;
        return calibrator_.calibrate(lines, img.size());
    }
};

TEST_F(Calibration, RecoversAWideShotToWithinAFewCentimetres) {
    const CameraPose truth = mainCamera();
    const cv::Mat img = render(truth, pitch_);
    ASSERT_FALSE(img.empty());

    const auto result = run(img);
    ASSERT_TRUE(result.ok) << result.failureReason;

    EXPECT_LT(result.meanErrorPx, 5.0f);
    EXPECT_GT(result.coverage, 0.55f);
    EXPECT_GE(result.visibleModelPoints, 120);
    EXPECT_FALSE(result.hitBounds);

    // The real test: push points through the true camera to get pixels, then
    // back through the recovered calibration, and see where they land in
    // metres. This is what the whole milestone is for.
    const auto fwd = pitchToImage(truth);
    ASSERT_TRUE(fwd.has_value());

    float worst = 0.0f;
    int checked = 0;
    for (float x = -45.0f; x <= 45.0f; x += 15.0f) {
        for (float y = -28.0f; y <= 28.0f; y += 14.0f) {
            const Vec2 m{x, y};
            const auto px = fwd->map(m);
            if (!px) continue;
            if (px->x < 0 || px->y < 0 || px->x >= kW || px->y >= kH) continue;

            const auto back = result.imageToPitch.map(*px);
            ASSERT_TRUE(back.has_value());
            worst = std::max(worst, errorUpToHalfTurn(*back, m));
            ++checked;
        }
    }
    ASSERT_GT(checked, 10) << "not enough of the pitch was in shot to test";
    EXPECT_LT(worst, 1.0f) << "worst position error was " << worst << " m over " << checked
                           << " points";
}

TEST_F(Calibration, RecoveredPitchMeasuresLikeTheLawsOfTheGame) {
    const CameraPose truth = mainCamera();
    const cv::Mat img = render(truth, pitch_);
    const auto result = run(img);
    ASSERT_TRUE(result.ok) << result.failureReason;

    const auto fwd = pitchToImage(truth);
    ASSERT_TRUE(fwd.has_value());

    auto measure = [&](PitchLandmark a, PitchLandmark b) -> float {
        const auto pa = fwd->map(pitch_.landmark(a));
        const auto pb = fwd->map(pitch_.landmark(b));
        if (!pa || !pb) return -1.0f;
        const auto ma = result.imageToPitch.map(*pa);
        const auto mb = result.imageToPitch.map(*pb);
        if (!ma || !mb) return -1.0f;
        return (*ma - *mb).length();
    };

    // Distances are invariant under the half turn, so these need no special
    // handling: a correct calibration must get them right either way.
    EXPECT_NEAR(18.30f, measure(PitchLandmark::CentreCircleBottom,
                                PitchLandmark::CentreCircleTop), 0.8f);
    EXPECT_NEAR(68.0f, measure(PitchLandmark::HalfwayBottom, PitchLandmark::HalfwayTop), 1.5f);
    EXPECT_NEAR(105.0f,
                measure(PitchLandmark::CornerLeftBottom, PitchLandmark::CornerRightBottom), 2.5f);
}

TEST_F(Calibration, RecoversTheCameraItselfUpToTheHalfTurn) {
    const CameraPose truth = mainCamera();
    const cv::Mat img = render(truth, pitch_);
    const auto result = run(img);
    ASSERT_TRUE(result.ok) << result.failureReason;

    // Either the camera, or its twin rotated 180 degrees about the centre mark.
    const float sameSide = std::abs(result.pose.y - truth.y);
    const float farSide = std::abs(result.pose.y + truth.y);
    EXPECT_LT(std::min(sameSide, farSide), 8.0f)
        << "recovered " << result.pose.describe();

    EXPECT_NEAR(truth.z, result.pose.z, 8.0f) << "recovered " << result.pose.describe();
    // Focal length is strongly coupled to height and tilt, so it is checked
    // loosely; what matters is that the geometry it produces is right, which
    // the metric tests above already establish.
    EXPECT_GT(result.pose.focalPx, truth.focalPx * 0.6f);
    EXPECT_LT(result.pose.focalPx, truth.focalPx * 1.7f);
}

TEST_F(Calibration, TrackingFromTheRightAnswerKeepsIt) {
    const CameraPose truth = mainCamera();
    const cv::Mat img = render(truth, pitch_);
    const auto lines = detector_.detect(img);
    ASSERT_TRUE(lines.pitchVisible) << lines.rejectReason;

    const auto tracked = calibrator_.track(lines, img.size(), truth);
    ASSERT_TRUE(tracked.ok) << tracked.failureReason;
    EXPECT_LT(tracked.meanErrorPx, 4.0f);
    EXPECT_GT(tracked.coverage, 0.7f);
}

TEST_F(Calibration, TrackingFollowsTheCameraBetweenConsecutiveFrames) {
    // What tracking actually faces: one frame later at 25 fps. Even a brisk
    // broadcast pan of 20 degrees per second moves less than a degree between
    // frames, which is a few tens of pixels at this focal length.
    const CameraPose truth = mainCamera();
    CameraPose moved = truth;
    moved.pan += 0.012f;     // 0.7 degrees
    moved.tilt += 0.004f;
    moved.focalPx *= 1.01f;

    const cv::Mat img = render(moved, pitch_);
    const auto lines = detector_.detect(img);
    ASSERT_TRUE(lines.pitchVisible) << lines.rejectReason;

    // Start from the previous frame's answer, not the new one.
    const auto tracked = calibrator_.track(lines, img.size(), truth);
    ASSERT_TRUE(tracked.ok) << tracked.failureReason;

    const auto fwd = pitchToImage(moved);
    ASSERT_TRUE(fwd.has_value());

    for (const Vec2 m : {Vec2{10.0f, -5.0f}, Vec2{-25.0f, 10.0f}, Vec2{0.0f, 0.0f}}) {
        const auto px = fwd->map(m);
        ASSERT_TRUE(px.has_value());
        const auto back = tracked.imageToPitch.map(*px);
        ASSERT_TRUE(back.has_value());
        EXPECT_LT(errorUpToHalfTurn(*back, m), 1.5f);
    }
}

TEST_F(Calibration, TrackingAcrossACutFailsRatherThanDrifting) {
    // A cut puts the camera somewhere unrelated. Tracking from the old camera
    // must not quietly return a wrong answer; a pipeline relies on the failure
    // to know it has to search again.
    //
    // The pitch has several sets of parallel lines a few metres apart, so a
    // model that starts tens of pixels out can settle with its touchline on a
    // penalty area line and score tolerably. The acceptance thresholds are what
    // stop that becoming a silent error.
    const CameraPose before = mainCamera();

    CameraPose after = before;
    after.pan += 0.55f;       // ~31 degrees: a different part of the pitch
    after.tilt += 0.10f;
    after.focalPx *= 1.6f;

    const cv::Mat img = render(after, pitch_);
    const auto lines = detector_.detect(img);
    ASSERT_TRUE(lines.pitchVisible) << lines.rejectReason;

    const auto tracked = calibrator_.track(lines, img.size(), before);

    if (tracked.ok) {
        // If it does claim success, it had better actually be right.
        const auto fwd = pitchToImage(after);
        ASSERT_TRUE(fwd.has_value());
        const auto px = fwd->map(Vec2{0.0f, 0.0f});
        ASSERT_TRUE(px.has_value());
        const auto back = tracked.imageToPitch.map(*px);
        ASSERT_TRUE(back.has_value());
        EXPECT_LT(errorUpToHalfTurn(*back, Vec2{0.0f, 0.0f}), 3.0f)
            << "tracking claimed success across a cut but landed " << back->x << ", " << back->y
            << " m from the centre mark";
    } else {
        EXPECT_FALSE(tracked.failureReason.empty());
    }
}

// Four straight lines alone must seed the physical solve. Suppress all
// circle evidence and feed perfect but unlabelled penalty box segments.
TEST_F(Calibration, FourBoxSidesDetermineAnOffCentreRolledCamera) {
    CameraPose truth = mainCamera();
    truth.pan = 0.60f;
    truth.x = 5;
    truth.roll = 0.03f;
    const auto H = pitchToImage(truth);
    ASSERT_TRUE(H);
    LineDetectionResult lines;
    lines.pitchVisible = true;
    lines.markingMask = cv::Mat::zeros(kH, kW, CV_8U);
    for (const auto& s : pitch_.segments()) {
        auto a = H->map(s.a), b = H->map(s.b);
        if (!a || !b) continue;
        cv::line(lines.markingMask, {cvRound(a->x),cvRound(a->y)},
                 {cvRound(b->x),cvRound(b->y)}, cv::Scalar(255), 3);
        const bool side = s.a.y == s.b.y && std::abs(s.a.y) > 20 && std::abs(s.a.y) < 21;
        if ((s.a.x == s.b.x && (s.a.x == 36 || s.a.x == 52.5f)) ||
            (side && std::min(s.a.x,s.b.x) > 0))
            lines.segments.push_back({*b,*a});
    }
    ASSERT_EQ(lines.segments.size(), 4u);
    const auto r = calibrator_.calibrate(lines, {kW,kH});
    ASSERT_TRUE(r.ok) << r.failureReason;
    EXPECT_NEAR(r.pose.focalPx, truth.focalPx, 25);
    EXPECT_NEAR(r.pose.roll, truth.roll, 0.01);
    for (Vec2 point : {Vec2{36,12}, Vec2{46,-12}, Vec2{31,3}}) {
        auto back = r.imageToPitch.map(*H->map(point));
        ASSERT_TRUE(back);
        EXPECT_LT((*back-point).length(), 0.5);
    }
}

// A high hit rate is useful only if each accepted camera also puts the
// visible grid points back in the right place. Exercise both conditions.
TEST_F(Calibration, AFullSearchRecoversPannedViewsAndNeverLiesWhenItFails) {
    const float pans[] = {0.0f, 0.05f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.35f, 0.45f};
    const float zooms[] = {1.0f, 1.15f};

    int attempts = 0;
    int solved = 0;

    for (const float pan : pans) {
        for (const float zoom : zooms) {
            CameraPose after = mainCamera();
            after.pan += pan;
            if (pan > 0.0f) after.tilt += 0.05f;
            after.focalPx *= zoom;

            const cv::Mat img = render(after, pitch_);
            const auto lines = detector_.detect(img);
            ASSERT_TRUE(lines.pitchVisible) << lines.rejectReason;
            const auto result = calibrator_.calibrate(lines, img.size());
            ++attempts;

            if (!result.ok) {
                EXPECT_FALSE(result.failureReason.empty())
                    << "a refusal must say why it refused";
                continue;
            }

            // It claimed the camera. Check it in metres, at the far corner of
            // the pitch where any error in the fit is largest.
            const auto fwd = pitchToImage(after);
            ASSERT_TRUE(fwd.has_value());

            float worst = 0.0f;
            int checked = 0;
            for (float x = -45.0f; x <= 45.0f; x += 15.0f) {
                for (float y = -30.0f; y <= 30.0f; y += 10.0f) {
                    const Vec2 p{x, y};
                    const auto px = fwd->map(p);
                    if (!px) continue;
                    if (px->x < 0.0f || px->y < 0.0f || px->x >= static_cast<float>(kW) ||
                        px->y >= static_cast<float>(kH)) {
                        continue;
                    }
                    const auto back = result.imageToPitch.map(*px);
                    if (!back) continue;
                    worst = std::max(worst, errorUpToHalfTurn(*back, p));
                    ++checked;
                }
            }
            ASSERT_GT(checked, 0);

            EXPECT_LT(worst, 3.5f) << "accepted a camera that puts a point on the pitch "
                                   << worst << " m from where it belongs, at pan "
                                   << pan * 180.0f / kPi << " deg, zoom " << zoom;
            if (worst < 2.0f) ++solved;
        }
    }

    EXPECT_GE(solved, 15)
        << "only " << solved << " of " << attempts << " panned views were recovered";
}

// The bug this whole two-directional score exists to prevent.
//
// On real broadcast footage the calibrator used to accept a camera that was
// visibly nowhere near right: its predicted lines happened to fall on white
// paint, it scored 4.1 px mean error and 84% coverage, and the penalty area,
// goal area and goal line it was looking straight at went completely
// unexplained. Asking only "do my lines land on paint?" cannot catch that,
// because a pitch is covered in paint. Asking "is every line I can see
// accounted for?" catches it immediately.
TEST_F(Calibration, ACameraThatIgnoresVisibleMarkingsIsRejected) {
    const CameraPose truth = mainCamera();
    const cv::Mat img = render(truth, pitch_);
    const auto lines = detector_.detect(img);
    ASSERT_TRUE(lines.pitchVisible) << lines.rejectReason;

    const auto honest = calibrator_.evaluate(lines, img.size(), truth);
    ASSERT_TRUE(honest.has_value());
    ASSERT_TRUE(honest->ok) << honest->failureReason;

    // Slide the camera along the touchline and zoom to match, which keeps the
    // model's long lines lying along the real long lines — so it still scores
    // respectably in the model -> detection direction — while shifting
    // everything that fixes *where* along the pitch we are.
    CameraPose impostor = truth;
    impostor.x += 16.0f;
    impostor.focalPx *= 1.1f;

    const auto wrong = calibrator_.evaluate(lines, img.size(), impostor);
    ASSERT_TRUE(wrong.has_value());

    EXPECT_FALSE(wrong->ok) << "accepted a camera 16 m from the truth: "
                            << wrong->markingsExplained << " explained, "
                            << wrong->markingErrorPx << " px, " << wrong->coverage
                            << " coverage";
    EXPECT_LT(wrong->markingsExplained, honest->markingsExplained)
        << "the detected markings must be better explained by the true camera";
    EXPECT_GT(wrong->markingErrorPx, honest->markingErrorPx);
}

TEST_F(Calibration, PlayersOnThePitchDoNotBreakTheFit) {
    const CameraPose truth = mainCamera();
    const auto bare = run(render(truth, pitch_, false));
    const auto peopled = run(render(truth, pitch_, true));

    ASSERT_TRUE(bare.ok) << bare.failureReason;
    ASSERT_TRUE(peopled.ok) << peopled.failureReason;
    EXPECT_LT(peopled.meanErrorPx, bare.meanErrorPx + 2.0f);
}

// ===========================================================================
// Refusal
// ===========================================================================

TEST(CalibrationRefusal, AFrameWithNoPitchIsRefused) {
    cv::Mat crowd(kH, kW, CV_8UC3, cv::Scalar(70, 60, 120));
    cv::randu(crowd, cv::Scalar(40, 30, 90), cv::Scalar(110, 90, 160));

    const PitchLineDetector detector;
    const PitchCalibrator calibrator;

    const auto lines = detector.detect(crowd);
    ASSERT_FALSE(lines.pitchVisible);

    const auto result = calibrator.calibrate(lines, crowd.size());
    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.failureReason.empty());
}

TEST(CalibrationRefusal, BlankGrassIsRefusedRatherThanGuessed) {
    // A close-up of grass with one stray line in it. There is no shortage of
    // cameras that would put *some* marking there; the calibrator must not
    // pick one.
    cv::Mat grass(kH, kW, CV_8UC3, cv::Scalar(40, 110, 55));
    cv::randn(grass, cv::Scalar(40, 110, 55), cv::Scalar(4, 6, 4));
    cv::line(grass, cv::Point(200, 400), cv::Point(1000, 430), cv::Scalar(235, 240, 238), 6,
             cv::LINE_AA);

    const PitchLineDetector detector;
    const PitchCalibrator calibrator;

    const auto lines = detector.detect(grass);
    const auto result = calibrator.calibrate(lines, grass.size());
    EXPECT_FALSE(result.ok) << "accepted a fit from a single stray line: " << result.pose.describe();
    EXPECT_FALSE(result.failureReason.empty());
}

TEST_F(Calibration, RecoversAZoomThatStillShowsBothBoxes) {
    // Previously a refusal case. At 1760 px both boxes and the penalty
    // arc supply real constraints. Check this exact camera in metres too.
    CameraPose zoomed;
    zoomed.x = 0.0f;
    zoomed.y = -52.0f;
    zoomed.z = 20.0f;
    zoomed.pan = 0.55f;
    zoomed.tilt = std::atan2(20.0f, 52.0f) + 0.10f;
    zoomed.focalPx = 1760.0f;
    zoomed.principalX = kW / 2.0f;
    zoomed.principalY = kH / 2.0f;

    const auto img = render(zoomed, pitch_);
    const auto result = run(img);
    ASSERT_TRUE(result.ok) << result.failureReason;
    const auto truth = pitchToImage(zoomed);
    ASSERT_TRUE(truth);
    int checked = 0;
    for (float x = -45; x <= 45; x += 15) {
        for (float y = -30; y <= 30; y += 10) {
            const Vec2 point{x,y};
            const auto q = truth->map(point);
            if (!q || q->x < 0 || q->x >= kW || q->y < 0 || q->y >= kH) continue;
            const auto back = result.imageToPitch.map(*q);
            ASSERT_TRUE(back);
            EXPECT_LT(errorUpToHalfTurn(*back, point), 2.0f);
            ++checked;
        }
    }
    EXPECT_GT(checked, 0);
}

TEST(CalibrationRefusal, ATightZoomShowsTooLittlePitchToCalibrate) {
    // Same direction, but now only isolated fragments remain. A guessed
    // labelling has no independent support from other markings.
    PitchModel pitch;
    CameraPose zoomed = mainCamera();
    zoomed.pan = 0.55f;
    zoomed.tilt += 0.10f;
    zoomed.focalPx = 2640.0f;

    const cv::Mat img = render(zoomed, pitch);
    const PitchLineDetector detector;
    const PitchCalibrator calibrator;

    const auto lines = detector.detect(img);
    const auto result = calibrator.calibrate(lines, img.size());

    EXPECT_FALSE(result.ok) << "claimed a calibration from a tight zoom: "
                            << result.pose.describe();
    EXPECT_NE(std::string::npos, result.failureReason.find("pitch"));
}

TEST(CalibrationRefusal, ZeroSizedFrameIsRefused) {
    PitchModel pitch;
    const auto img = render(mainCamera(), pitch);
    const PitchLineDetector detector;
    const PitchCalibrator calibrator;
    const auto lines = detector.detect(img);

    const auto result = calibrator.calibrate(lines, cv::Size(0, 0));
    EXPECT_FALSE(result.ok);
}

TEST(CalibrationRefusal, TrackingFromAnInvalidPoseIsRefused) {
    PitchModel pitch;
    const auto img = render(mainCamera(), pitch);
    const PitchLineDetector detector;
    const PitchCalibrator calibrator;
    const auto lines = detector.detect(img);

    CameraPose broken;
    broken.focalPx = 0.0f;
    const auto result = calibrator.track(lines, img.size(), broken);
    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.failureReason.empty());
}

// ===========================================================================
// Drawing
// ===========================================================================

TEST(CalibrationDrawing, PlanViewHasTheRightShapeAndMarksPositions) {
    const PitchCalibrator calibrator;

    const cv::Mat empty = calibrator.plan({}, 900);
    ASSERT_FALSE(empty.empty());
    EXPECT_EQ(900, empty.cols);
    // A standard pitch plus margins is about 113 x 76 m, so the plan is wider
    // than it is tall by roughly that ratio.
    EXPECT_NEAR(900.0 * 76.0 / 113.0, empty.rows, 40.0);

    const cv::Mat marked = calibrator.plan({{0.0f, 0.0f}, {-40.0f, 20.0f}}, 900);
    ASSERT_EQ(empty.size(), marked.size());
    EXPECT_GT(cv::norm(empty, marked, cv::NORM_L1), 0.0);
}

TEST(CalibrationDrawing, VisualiseReturnsAnImageOfTheSameSize) {
    PitchModel pitch;
    const auto img = render(mainCamera(), pitch);
    const PitchLineDetector detector;
    const PitchCalibrator calibrator;

    const auto lines = detector.detect(img);
    const auto result = calibrator.calibrate(lines, img.size());

    const cv::Mat vis = calibrator.visualise(img, result);
    ASSERT_FALSE(vis.empty());
    EXPECT_EQ(img.size(), vis.size());
    EXPECT_TRUE(calibrator.visualise(cv::Mat(), result).empty());
}

TEST_F(Calibration, AShotCutDiscardsThePriorAndAnUnusableFrameCannotCarryAPose) {
    ShotCamera camera;
    const auto view = render(mainCamera(), pitch_);
    auto start = camera.update(view);
    ASSERT_TRUE(start.fit.ok);
    EXPECT_FALSE(start.continued);
    const auto same = camera.update(view);
    ASSERT_TRUE(same.fit.ok);
    EXPECT_FALSE(same.cut);
    EXPECT_TRUE(same.continued);

    cv::Mat crowd(kH, kW, CV_8UC3, cv::Scalar(120, 30, 40));
    const auto cut = camera.update(crowd);
    EXPECT_TRUE(cut.cut);
    EXPECT_FALSE(cut.fit.ok);
    EXPECT_FALSE(cut.continued);
    const auto back = camera.update(view);
    EXPECT_TRUE(back.cut);
    EXPECT_TRUE(back.fit.ok);
    EXPECT_FALSE(back.continued);
    EXPECT_FALSE(camera.update({}).fit.ok);
    EXPECT_FALSE(camera.update(view).continued);
}

TEST_F(Calibration, GrassTrackingKeepsTheTripodFixedDuringPanTiltAndZoom) {
    // A stationary textured field photographed from a known pan/tilt head.
    // The warp here is exact for the plane and is independent of the fitter.
    const auto initial = mainCamera();
    cv::Mat frame = render(initial, pitch_);
    cv::Mat noise(frame.size(), CV_16S);
    cv::RNG rng(5529);
    rng.fill(noise, cv::RNG::NORMAL, 0, 6);
    cv::Mat texture;
    cv::merge(std::vector<cv::Mat>{noise, noise, noise}, texture);
    cv::add(frame, texture, frame, cv::noArray(), CV_8UC3);
    ShotCamera camera;
    auto first = camera.update(frame);
    ASSERT_TRUE(first.fit.ok) << first.fit.failureReason;
    const auto h = pitchToImage(initial).value();
    const cv::Matx33d start(h.matrix().data());
    double worst = 0;
    for (int i = 1; i <= 8; ++i) {
        auto truth = initial;
        truth.pan += 0.008f * i;
        truth.tilt += 0.001f * i;
        truth.focalPx += 3 * i;
        const auto target = pitchToImage(truth).value();
        cv::Mat next;
        cv::warpPerspective(frame, next, cv::Matx33d(target.matrix().data()) * start.inv(),
                            frame.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
        const auto view = camera.update(next);
        ASSERT_TRUE(view.fit.ok) << view.fit.failureReason;
        EXPECT_TRUE(view.continued);
        EXPECT_GE(view.flowInliers, 16);
        EXPECT_LT(view.flowErrorPx, 1.0);
        EXPECT_EQ(view.fit.pose.x, first.fit.pose.x);
        EXPECT_EQ(view.fit.pose.y, first.fit.pose.y);
        EXPECT_EQ(view.fit.pose.z, first.fit.pose.z);
        const auto inverse = imageToPitch(view.fit.pose).value();
        for (float x : {-16.f, 0.f, 16.f}) {
            for (float y : {-12.f, 0.f, 12.f}) {
                const Vec2 spot{x,y};
                const auto pixel = target.map(spot).value();
                const auto metres = inverse.map(pixel).value();
                worst = std::max(worst, double(errorUpToHalfTurn(metres, spot)));
            }
        }
    }
    RecordProperty("worst_grid_error_mm", int(std::round(worst * 1000)));
    EXPECT_LT(worst, 1.0);
    // Keeping the texture while removing all markings must not yield a pose.
    cv::Mat blank(frame.size(), CV_8UC3, cv::Scalar(40,110,55));
    cv::add(blank, texture, blank, cv::noArray(), CV_8UC3);
    const auto missing = camera.update(blank);
    EXPECT_FALSE(missing.fit.ok);
    EXPECT_FALSE(missing.continued);
    const auto resumed = camera.update(frame);
    EXPECT_FALSE(resumed.continued);
    EXPECT_TRUE(resumed.fit.ok);
}

TEST_F(Calibration, GrassPredictionCannotOverrideMarkingSupportOrBounds) {
    const auto truth = mainCamera();
    PitchLineDetector detector;
    const auto lines = detector.detect(render(truth, pitch_));
    CalibratorConfig config;
    config.minVisibleModelPoints = 1000000;
    PitchCalibrator strict(config);
    EXPECT_FALSE(strict.trackTripod(lines, {kW,kH}, truth).ok);
    LineDetectionResult empty;
    EXPECT_FALSE(strict.trackTripod(empty, {kW,kH}, truth).ok);
    config = {};
    config.bounds.maxHeight = 15;
    PitchCalibrator limited(config);
    EXPECT_TRUE(limited.trackTripod(lines, {kW,kH}, truth).hitBounds);
}

TEST_F(Calibration, GrassCanSeedReacquisitionButCannotCarryIdentityAcrossABadFit) {
    cv::Mat noise(kH, kW, CV_16S), texture;
    cv::RNG rng(7032);
    rng.fill(noise, cv::RNG::NORMAL, 0, 5);
    cv::merge(std::vector<cv::Mat>{noise, noise, noise}, texture);
    cv::Mat good = render(mainCamera(), pitch_);
    // Keep the upper field unchanged, but introduce unrelated stripes in
    // the lower section. Replacing the whole field destroys the optical
    // matches and tests cold acquisition instead of gap handling.
    cv::Mat wrong = good.clone();
    for (int y = 500; y < 700; y += 20)
        cv::line(wrong, {70, y}, {1150, y}, {240, 240, 240}, 4);
    cv::add(good, texture, good, cv::noArray(), CV_8UC3);
    cv::add(wrong, texture, wrong, cv::noArray(), CV_8UC3);

    ShotCamera camera;
    ASSERT_TRUE(camera.update(good).fit.ok);
    const auto gap = camera.update(wrong);
    EXPECT_FALSE(gap.fit.ok);
    EXPECT_FALSE(gap.continued);
    EXPECT_FALSE(gap.cut);
    EXPECT_GE(gap.flowInliers, 16);
    EXPECT_EQ(gap.flowAge, 1);
    const auto restored = camera.update(good);
    EXPECT_TRUE(restored.fit.ok);
    EXPECT_FALSE(restored.continued);
    EXPECT_EQ(restored.flowAge, 1);
    EXPECT_TRUE(camera.update(good).continued);
    EXPECT_FALSE(camera.update(wrong).fit.ok);
    const auto cut = camera.update(cv::Mat(kH, kW, CV_8UC3, cv::Scalar(120, 30, 40)));
    EXPECT_TRUE(cut.cut);
    EXPECT_EQ(cut.flowAge, 0);
    EXPECT_FALSE(cut.fit.ok);
    EXPECT_FALSE(camera.update(good).continued);
}
