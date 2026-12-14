// Tests for the pitch geometry module: the standard pitch model, and the
// planar homography that turns image pixels into metres on the grass.
//
// The interesting tests are at the bottom: a synthetic broadcast camera is
// built from first principles, four pitch corners are projected through it, a
// homography is fitted to those four points alone, and then the fit is checked
// against landmarks it never saw. If the units or the algebra were wrong, the
// centre circle would not come back 9.15 m.

#include <gtest/gtest.h>

#include "HyperMotion/pitch/Homography.h"
#include "HyperMotion/pitch/PitchModel.h"

#include <Eigen/Dense>

#include <cmath>
#include <set>

using namespace hm;
using namespace hm::pitch;

namespace {

constexpr float kPi = 3.14159265358979323846f;

float dist(const Vec2& a, const Vec2& b) {
    return (a - b).length();
}

/// A pinhole camera that can only see the Z = 0 plane, expressed as the
/// homography it induces from pitch metres to image pixels.
///
/// This is the forward model of a real broadcast camera: put it somewhere in
/// the stands, point it at a spot on the grass, give it a focal length in
/// pixels, and you get the exact pitch-to-image mapping.
Homography makeCameraHomography(const Eigen::Vector3d& centre, const Eigen::Vector3d& lookAt,
                                double focalPx, double principalX, double principalY) {
    const Eigen::Vector3d worldUp(0.0, 0.0, 1.0);

    const Eigen::Vector3d forward = (lookAt - centre).normalized();
    const Eigen::Vector3d right = forward.cross(worldUp).normalized();
    const Eigen::Vector3d down = forward.cross(right).normalized();

    // Camera axes: x right, y down, z forward.
    Eigen::Matrix3d R;
    R.row(0) = right;
    R.row(1) = down;
    R.row(2) = forward;

    const Eigen::Vector3d t = -R * centre;

    Eigen::Matrix3d K;
    K << focalPx, 0.0, principalX, 0.0, focalPx, principalY, 0.0, 0.0, 1.0;

    // For points on Z = 0 the third column of R drops out.
    Eigen::Matrix3d Rt;
    Rt.col(0) = R.col(0);
    Rt.col(1) = R.col(1);
    Rt.col(2) = t;

    const Eigen::Matrix3d H = K * Rt;

    return Homography({H(0, 0), H(0, 1), H(0, 2), H(1, 0), H(1, 1), H(1, 2), H(2, 0), H(2, 1),
                       H(2, 2)});
}

} // namespace

// ===========================================================================
// PitchDimensions
// ===========================================================================

TEST(PitchDimensions, DefaultsAreAStandardPitch) {
    PitchDimensions d;
    EXPECT_TRUE(d.isValid()) << d.validationError();

    EXPECT_FLOAT_EQ(105.0f, d.length);
    EXPECT_FLOAT_EQ(68.0f, d.width);
    EXPECT_FLOAT_EQ(52.5f, d.halfLength());
    EXPECT_FLOAT_EQ(34.0f, d.halfWidth());
}

TEST(PitchDimensions, DerivedBoxWidthsFollowTheLaws) {
    PitchDimensions d;
    // Law 1: the penalty area extends 16.5 m beyond each post, the goal area
    // 5.5 m. With a 7.32 m goal that is 40.32 m and 18.32 m.
    EXPECT_NEAR(40.32f, d.penaltyAreaWidth(), 1e-4f);
    EXPECT_NEAR(18.32f, d.goalAreaWidth(), 1e-4f);
}

TEST(PitchDimensions, RejectsUnitMistakes) {
    // A pitch given in yards rather than metres.
    PitchDimensions yards;
    yards.length = 115.0f;   // still inside the legal range
    yards.width = 74.0f;
    EXPECT_TRUE(yards.isValid()) << yards.validationError();

    // A pitch given in feet is far too long.
    PitchDimensions feet;
    feet.length = 344.0f;
    feet.width = 223.0f;
    EXPECT_FALSE(feet.isValid());
    EXPECT_NE(std::string::npos, feet.validationError().find("units"));

    // Centimetres.
    PitchDimensions cm;
    cm.length = 10500.0f;
    cm.width = 6800.0f;
    EXPECT_FALSE(cm.isValid());
}

TEST(PitchDimensions, RejectsImpossibleGeometry) {
    {
        PitchDimensions d;
        d.width = 30.0f;   // narrower than a penalty area, and below Law 1's floor
        EXPECT_FALSE(d.isValid());
    }
    {
        PitchDimensions d;
        d.goalWidth = 80.0f;   // wider than the pitch
        EXPECT_FALSE(d.isValid());
        EXPECT_NE(std::string::npos, d.validationError().find("goal width"));
    }
    {
        PitchDimensions d;
        d.penaltySpotDistance = 20.0f;   // outside its own penalty area
        EXPECT_FALSE(d.isValid());
    }
    {
        PitchDimensions d;
        d.goalAreaDepth = 20.0f;   // deeper than the penalty area
        EXPECT_FALSE(d.isValid());
    }
    {
        PitchDimensions d;
        d.length = 0.0f;
        EXPECT_FALSE(d.isValid());
    }
}

TEST(PitchDimensions, ValidationErrorIsEmptyExactlyWhenValid) {
    PitchDimensions good;
    EXPECT_TRUE(good.validationError().empty());

    PitchDimensions bad;
    bad.centreCircleRadius = 50.0f;
    EXPECT_FALSE(bad.isValid());
    EXPECT_FALSE(bad.validationError().empty());
}

// ===========================================================================
// Landmarks
// ===========================================================================

TEST(PitchModel, CornersAreAtHalfLengthAndHalfWidth) {
    PitchModel pitch;

    EXPECT_FLOAT_EQ(-52.5f, pitch.landmark(PitchLandmark::CornerLeftBottom).x);
    EXPECT_FLOAT_EQ(-34.0f, pitch.landmark(PitchLandmark::CornerLeftBottom).y);
    EXPECT_FLOAT_EQ(52.5f, pitch.landmark(PitchLandmark::CornerRightTop).x);
    EXPECT_FLOAT_EQ(34.0f, pitch.landmark(PitchLandmark::CornerRightTop).y);
}

TEST(PitchModel, PenaltyAndGoalAreasMatchTheLaws) {
    PitchModel pitch;

    // The 18-yard box is 16.5 m deep and 40.32 m wide.
    const Vec2 glBottom = pitch.landmark(PitchLandmark::LeftPenaltyAreaGoalLineBottom);
    const Vec2 glTop = pitch.landmark(PitchLandmark::LeftPenaltyAreaGoalLineTop);
    const Vec2 cornerBottom = pitch.landmark(PitchLandmark::LeftPenaltyAreaCornerBottom);

    EXPECT_NEAR(40.32f, dist(glBottom, glTop), 1e-3f);
    EXPECT_NEAR(16.5f, dist(glBottom, cornerBottom), 1e-3f);
    EXPECT_FLOAT_EQ(-52.5f, glBottom.x);
    EXPECT_FLOAT_EQ(-36.0f, cornerBottom.x);   // -52.5 + 16.5

    // The 6-yard box is 5.5 m deep and 18.32 m wide.
    const Vec2 gaBottom = pitch.landmark(PitchLandmark::LeftGoalAreaGoalLineBottom);
    const Vec2 gaTop = pitch.landmark(PitchLandmark::LeftGoalAreaGoalLineTop);
    const Vec2 gaCorner = pitch.landmark(PitchLandmark::LeftGoalAreaCornerBottom);

    EXPECT_NEAR(18.32f, dist(gaBottom, gaTop), 1e-3f);
    EXPECT_NEAR(5.5f, dist(gaBottom, gaCorner), 1e-3f);
}

TEST(PitchModel, PenaltySpotAndGoalWidth) {
    PitchModel pitch;

    const Vec2 spot = pitch.landmark(PitchLandmark::LeftPenaltySpot);
    EXPECT_NEAR(-41.5f, spot.x, 1e-4f);   // 11 m from a goal line at -52.5
    EXPECT_NEAR(0.0f, spot.y, 1e-4f);

    const Vec2 postB = pitch.landmark(PitchLandmark::LeftGoalPostBottom);
    const Vec2 postT = pitch.landmark(PitchLandmark::LeftGoalPostTop);
    EXPECT_NEAR(7.32f, dist(postB, postT), 1e-4f);
}

TEST(PitchModel, PenaltyArcMeetsTheBoxWhereTrigonometrySaysItShould) {
    PitchModel pitch;

    // The arc has radius 9.15 m about a mark 11 m out; the penalty area line is
    // 16.5 m out, so 5.5 m further on. sqrt(9.15^2 - 5.5^2) = 7.3122...
    const float expected = std::sqrt(9.15f * 9.15f - 5.5f * 5.5f);
    EXPECT_NEAR(7.3122f, expected, 1e-3f);

    const Vec2 arcTop = pitch.landmark(PitchLandmark::LeftPenaltyArcTop);
    EXPECT_NEAR(-36.0f, arcTop.x, 1e-3f);
    EXPECT_NEAR(expected, arcTop.y, 1e-3f);

    // And it really is 9.15 m from the spot.
    EXPECT_NEAR(9.15f, dist(pitch.landmark(PitchLandmark::LeftPenaltySpot), arcTop), 1e-3f);
}

TEST(PitchModel, HalvesMirrorEachOther) {
    PitchModel pitch;

    struct Pair { PitchLandmark left, right; };
    const Pair pairs[] = {
        {PitchLandmark::LeftPenaltyAreaGoalLineBottom,
         PitchLandmark::RightPenaltyAreaGoalLineBottom},
        {PitchLandmark::LeftPenaltyAreaCornerTop, PitchLandmark::RightPenaltyAreaCornerTop},
        {PitchLandmark::LeftGoalAreaCornerBottom, PitchLandmark::RightGoalAreaCornerBottom},
        {PitchLandmark::LeftPenaltySpot, PitchLandmark::RightPenaltySpot},
        {PitchLandmark::LeftPenaltyArcTop, PitchLandmark::RightPenaltyArcTop},
        {PitchLandmark::LeftGoalPostBottom, PitchLandmark::RightGoalPostBottom},
    };

    for (const auto& p : pairs) {
        const Vec2 l = pitch.landmark(p.left);
        const Vec2 r = pitch.landmark(p.right);
        EXPECT_NEAR(-l.x, r.x, 1e-3f) << toString(p.left) << " vs " << toString(p.right);
        EXPECT_NEAR(l.y, r.y, 1e-3f) << toString(p.left) << " vs " << toString(p.right);
    }
}

TEST(PitchModel, EveryLandmarkIsOnOrNearThePitch) {
    PitchModel pitch;
    for (int i = 0; i < PITCH_LANDMARK_COUNT; ++i) {
        const auto id = static_cast<PitchLandmark>(i);
        EXPECT_TRUE(pitch.containsPoint(pitch.landmark(id), 0.01f))
            << toString(id) << " is off the pitch";
    }
}

TEST(PitchModel, LandmarkNamesRoundTripAndAreUnique) {
    std::set<std::string> seen;
    for (int i = 0; i < PITCH_LANDMARK_COUNT; ++i) {
        const auto id = static_cast<PitchLandmark>(i);
        const std::string name = toString(id);

        EXPECT_NE("Unknown", name) << "landmark " << i << " has no name";
        EXPECT_TRUE(seen.insert(name).second) << "duplicate landmark name: " << name;
        EXPECT_EQ(id, landmarkFromString(name));
    }
    EXPECT_EQ(static_cast<size_t>(PITCH_LANDMARK_COUNT), seen.size());

    EXPECT_EQ(PitchLandmark::Count, landmarkFromString("NotALandmark"));
    EXPECT_EQ(PitchLandmark::Count, landmarkFromString(""));
    EXPECT_STREQ("Unknown", toString(PitchLandmark::Count));
}

TEST(PitchModel, LineClassNamesAreComplete) {
    for (int i = 0; i < static_cast<int>(PitchLineClass::Count); ++i) {
        EXPECT_STRNE("Unknown", toString(static_cast<PitchLineClass>(i)));
    }
    EXPECT_STREQ("Unknown", toString(PitchLineClass::Count));
}

// ===========================================================================
// Segments and arcs
// ===========================================================================

TEST(PitchModel, BoundarySegmentsHaveTheRightLengths) {
    PitchModel pitch;

    int goalLines = 0, touchlines = 0, halfway = 0;
    for (const auto& s : pitch.segments()) {
        switch (s.lineClass) {
            case PitchLineClass::GoalLine:
                ++goalLines;
                EXPECT_NEAR(68.0f, s.length(), 1e-3f);
                break;
            case PitchLineClass::Touchline:
                ++touchlines;
                EXPECT_NEAR(105.0f, s.length(), 1e-3f);
                break;
            case PitchLineClass::HalfwayLine:
                ++halfway;
                EXPECT_NEAR(68.0f, s.length(), 1e-3f);
                break;
            default:
                break;
        }
    }
    EXPECT_EQ(2, goalLines);
    EXPECT_EQ(2, touchlines);
    EXPECT_EQ(1, halfway);
}

TEST(PitchModel, EachBoxContributesThreeSegments) {
    PitchModel pitch;

    int penalty = 0, goalArea = 0;
    for (const auto& s : pitch.segments()) {
        if (s.lineClass == PitchLineClass::PenaltyAreaLine) ++penalty;
        if (s.lineClass == PitchLineClass::GoalAreaLine) ++goalArea;
    }
    // Three painted sides per box (the fourth is the goal line), two boxes.
    EXPECT_EQ(6, penalty);
    EXPECT_EQ(6, goalArea);
    EXPECT_EQ(17u, pitch.segments().size());
}

TEST(PitchModel, SegmentHelpers) {
    PitchSegment s{Vec2{0.0f, 0.0f}, Vec2{10.0f, 0.0f}, PitchLineClass::Touchline};
    EXPECT_FLOAT_EQ(10.0f, s.length());
    EXPECT_FLOAT_EQ(5.0f, s.midpoint().x);
    EXPECT_FLOAT_EQ(2.5f, s.at(0.25f).x);
    EXPECT_FLOAT_EQ(0.0f, s.at(0.0f).x);
    EXPECT_FLOAT_EQ(10.0f, s.at(1.0f).x);
}

TEST(PitchModel, ArcsAreTheCentreCircleTwoPenaltyArcsAndFourCorners) {
    PitchModel pitch;
    ASSERT_EQ(7u, pitch.arcs().size());

    // The first arc is the full centre circle.
    const auto& centre = pitch.arcs()[0];
    EXPECT_NEAR(0.0f, centre.centre.x, 1e-5f);
    EXPECT_NEAR(0.0f, centre.centre.y, 1e-5f);
    EXPECT_NEAR(9.15f, centre.radius, 1e-5f);
    EXPECT_NEAR(2.0f * kPi, centre.sweep(), 1e-4f);

    // Every point on it is exactly one radius out.
    for (int i = 0; i <= 16; ++i) {
        const Vec2 p = centre.at(static_cast<float>(i) / 16.0f);
        EXPECT_NEAR(9.15f, p.length(), 1e-3f);
    }
}

TEST(PitchModel, PenaltyArcSweepsOnlyOutsideTheBox) {
    PitchModel pitch;

    const auto& arc = pitch.arcs()[1];   // left penalty arc
    EXPECT_NEAR(pitch.landmark(PitchLandmark::LeftPenaltySpot).x, arc.centre.x, 1e-4f);

    // acos(5.5 / 9.15) = 0.9273 rad each side, so a 1.855 rad sweep.
    EXPECT_NEAR(2.0f * std::acos(5.5f / 9.15f), arc.sweep(), 1e-3f);

    // Its endpoints are the two arc landmarks, and all of it lies outside the
    // penalty area line at x = -36.
    EXPECT_NEAR(dist(arc.at(0.0f), pitch.landmark(PitchLandmark::LeftPenaltyArcBottom)), 0.0f,
                1e-3f);
    EXPECT_NEAR(dist(arc.at(1.0f), pitch.landmark(PitchLandmark::LeftPenaltyArcTop)), 0.0f, 1e-3f);
    for (int i = 0; i <= 20; ++i) {
        EXPECT_GE(arc.at(static_cast<float>(i) / 20.0f).x, -36.0f - 1e-3f);
    }
}

TEST(PitchModel, SampleMarkingsRespectsSpacing) {
    PitchModel pitch;

    const auto coarse = pitch.sampleMarkings(2.0f);
    const auto fine = pitch.sampleMarkings(0.25f);

    EXPECT_GT(coarse.size(), 100u);
    EXPECT_GT(fine.size(), coarse.size() * 4);

    // Every sample sits on the pitch, within a corner-arc's slack.
    for (const auto& p : fine) {
        EXPECT_TRUE(pitch.containsPoint(p, 1.1f));
    }

    EXPECT_TRUE(pitch.sampleMarkings(0.0f).empty());
    EXPECT_TRUE(pitch.sampleMarkings(-1.0f).empty());
}

TEST(PitchModel, ContainsPointAndOutline) {
    PitchModel pitch;

    EXPECT_TRUE(pitch.containsPoint(Vec2{0.0f, 0.0f}));
    EXPECT_TRUE(pitch.containsPoint(Vec2{52.5f, 34.0f}));
    EXPECT_FALSE(pitch.containsPoint(Vec2{52.6f, 0.0f}));
    EXPECT_FALSE(pitch.containsPoint(Vec2{0.0f, -34.1f}));
    EXPECT_TRUE(pitch.containsPoint(Vec2{54.0f, 0.0f}, 2.0f));

    const auto outline = pitch.outline();
    EXPECT_FLOAT_EQ(-52.5f, outline[0].x);
    EXPECT_FLOAT_EQ(52.5f, outline[1].x);
    EXPECT_FLOAT_EQ(34.0f, outline[2].y);
}

TEST(PitchModel, NonStandardPitchScalesWithItsDimensions) {
    PitchDimensions small;
    small.length = 100.0f;
    small.width = 64.0f;
    ASSERT_TRUE(small.isValid()) << small.validationError();

    PitchModel pitch(small);
    EXPECT_FLOAT_EQ(-50.0f, pitch.landmark(PitchLandmark::CornerLeftBottom).x);
    EXPECT_FLOAT_EQ(-32.0f, pitch.landmark(PitchLandmark::CornerLeftBottom).y);

    // The boxes do not shrink with the pitch: Law 1 fixes them.
    EXPECT_NEAR(-33.5f, pitch.landmark(PitchLandmark::LeftPenaltyAreaCornerTop).x, 1e-3f);
    EXPECT_NEAR(20.16f, pitch.landmark(PitchLandmark::LeftPenaltyAreaCornerTop).y, 1e-3f);
}

TEST(PitchModel, OutOfRangeLandmarkIsZeroNotUndefined) {
    PitchModel pitch;
    const Vec2 bad = pitch.landmark(PitchLandmark::Count);
    EXPECT_FLOAT_EQ(0.0f, bad.x);
    EXPECT_FLOAT_EQ(0.0f, bad.y);
}

// ===========================================================================
// Homography: basics
// ===========================================================================

TEST(Homography, DefaultIsIdentity) {
    Homography h;
    EXPECT_TRUE(h.isValid());

    const Vec2 p{123.0f, -45.0f};
    const auto mapped = h.map(p);
    ASSERT_TRUE(mapped.has_value());
    EXPECT_FLOAT_EQ(p.x, mapped->x);
    EXPECT_FLOAT_EQ(p.y, mapped->y);
}

TEST(Homography, RejectsTooFewPoints) {
    std::vector<Vec2> src{{0, 0}, {1, 0}, {1, 1}};
    std::vector<Vec2> dst{{0, 0}, {2, 0}, {2, 2}};
    EXPECT_FALSE(Homography::fromCorrespondences(src, dst).has_value());
    EXPECT_FALSE(Homography::fromCorrespondences({}, {}).has_value());
}

TEST(Homography, RejectsMismatchedInputSizes) {
    std::vector<Vec2> src{{0, 0}, {1, 0}, {1, 1}, {0, 1}, {2, 2}};
    std::vector<Vec2> dst{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    EXPECT_FALSE(Homography::fromCorrespondences(src, dst).has_value());
}

TEST(Homography, RejectsCollinearPoints) {
    // Four points on a line cannot define a plane-to-plane map.
    std::vector<Vec2> src{{0, 0}, {1, 1}, {2, 2}, {3, 3}};
    std::vector<Vec2> dst{{0, 0}, {2, 2}, {4, 4}, {6, 6}};
    EXPECT_FALSE(Homography::fromCorrespondences(src, dst).has_value());
}

TEST(Homography, RejectsDuplicatePoints) {
    std::vector<Vec2> src{{5, 5}, {5, 5}, {5, 5}, {5, 5}};
    std::vector<Vec2> dst{{1, 1}, {2, 2}, {3, 3}, {4, 4}};
    EXPECT_FALSE(Homography::fromCorrespondences(src, dst).has_value());
}

TEST(Homography, RecoversAKnownAffineMap) {
    // Scale by 3 and translate by (10, -4).
    std::vector<Vec2> src{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    std::vector<Vec2> dst;
    for (const auto& p : src) dst.push_back(Vec2{p.x * 3.0f + 10.0f, p.y * 3.0f - 4.0f});

    const auto h = Homography::fromCorrespondences(src, dst);
    ASSERT_TRUE(h.has_value());

    // Including a point that was not in the fit.
    const auto mapped = h->map(Vec2{2.0f, 5.0f});
    ASSERT_TRUE(mapped.has_value());
    EXPECT_NEAR(16.0f, mapped->x, 1e-3f);
    EXPECT_NEAR(11.0f, mapped->y, 1e-3f);

    EXPECT_LT(h->rmsTransferError(src, dst), 1e-4);
}

TEST(Homography, RecoversAKnownProjectiveMap) {
    const Homography truth({1.2, 0.3, 40.0, -0.2, 1.5, -15.0, 0.0004, 0.0009, 1.0});

    std::vector<Vec2> src{{0, 0}, {400, 0}, {400, 300}, {0, 300}, {150, 120}, {380, 40}};
    std::vector<Vec2> dst;
    for (const auto& p : src) {
        const auto m = truth.map(p);
        ASSERT_TRUE(m.has_value());
        dst.push_back(*m);
    }

    const auto fitted = Homography::fromCorrespondences(src, dst);
    ASSERT_TRUE(fitted.has_value());
    EXPECT_LT(fitted->rmsTransferError(src, dst), 1e-2);

    // A held-out point maps the same way.
    const auto a = truth.map(Vec2{200.0f, 200.0f});
    const auto b = fitted->map(Vec2{200.0f, 200.0f});
    ASSERT_TRUE(a.has_value());
    ASSERT_TRUE(b.has_value());
    EXPECT_NEAR(a->x, b->x, 1e-2f);
    EXPECT_NEAR(a->y, b->y, 1e-2f);
}

TEST(Homography, InverseUndoesTheTransform) {
    const Homography h({1.2, 0.3, 40.0, -0.2, 1.5, -15.0, 0.0004, 0.0009, 1.0});
    const auto inv = h.inverse();
    ASSERT_TRUE(inv.has_value());

    for (const Vec2 p : {Vec2{0, 0}, Vec2{100, 50}, Vec2{-30, 200}}) {
        const auto fwd = h.map(p);
        ASSERT_TRUE(fwd.has_value());
        const auto back = inv->map(*fwd);
        ASSERT_TRUE(back.has_value());
        EXPECT_NEAR(p.x, back->x, 1e-2f);
        EXPECT_NEAR(p.y, back->y, 1e-2f);
    }
}

TEST(Homography, SingularMatrixHasNoInverseAndIsNotValid) {
    // Two identical rows.
    const Homography singular({1, 2, 3, 1, 2, 3, 0, 0, 1});
    EXPECT_FALSE(singular.isValid());
    EXPECT_FALSE(singular.inverse().has_value());
}

TEST(Homography, NonFiniteMatrixIsNotValid) {
    const Homography bad({std::nan(""), 0, 0, 0, 1, 0, 0, 0, 1});
    EXPECT_FALSE(bad.isValid());
}

TEST(Homography, ComposeAppliesTheSecondTransformToTheFirstResult) {
    const Homography translate({1, 0, 5, 0, 1, 7, 0, 0, 1});
    const Homography scale({2, 0, 0, 0, 2, 0, 0, 0, 1});

    // scale.compose(translate) means: translate, then scale.
    const auto both = scale.compose(translate);
    const auto mapped = both.map(Vec2{1.0f, 1.0f});
    ASSERT_TRUE(mapped.has_value());
    EXPECT_NEAR(12.0f, mapped->x, 1e-4f);   // (1 + 5) * 2
    EXPECT_NEAR(16.0f, mapped->y, 1e-4f);   // (1 + 7) * 2
}

TEST(Homography, PointsAtOrBehindTheHorizonDoNotMap) {
    // w' = 1 - y/100, so y = 100 is the horizon and y > 100 is behind it.
    const Homography h({1, 0, 0, 0, 1, 0, 0.0, -0.01, 1.0});

    EXPECT_TRUE(h.map(Vec2{0.0f, 0.0f}).has_value());
    EXPECT_FALSE(h.map(Vec2{0.0f, 100.0f}).has_value());
    EXPECT_FALSE(h.map(Vec2{0.0f, 150.0f}).has_value());

    // mapOr gives the caller's fallback rather than a bogus coordinate.
    const Vec2 fb{-1.0f, -1.0f};
    EXPECT_FLOAT_EQ(fb.x, h.mapOr(Vec2{0.0f, 150.0f}, fb).x);
}

TEST(Homography, MapAllDropsUnmappablePoints) {
    const Homography h({1, 0, 0, 0, 1, 0, 0.0, -0.01, 1.0});
    const std::vector<Vec2> pts{{0, 0}, {0, 50}, {0, 150}, {0, 10}};
    const auto out = h.mapAll(pts);
    EXPECT_EQ(3u, out.size());
}

TEST(Homography, RmsTransferErrorHandlesBadInput) {
    const Homography h;
    EXPECT_LT(h.rmsTransferError({}, {}), 0.0);
    EXPECT_LT(h.rmsTransferError({{0, 0}}, {}), 0.0);

    // A perfect identity fit has zero error.
    const std::vector<Vec2> p{{1, 2}, {3, 4}};
    EXPECT_NEAR(0.0, h.rmsTransferError(p, p), 1e-9);
}

TEST(Homography, LocalScaleOfAPureScaleIsThatScale) {
    const Homography h({4, 0, 0, 0, 4, 0, 0, 0, 1});
    const auto s = h.localScale(Vec2{10.0f, 10.0f});
    ASSERT_TRUE(s.has_value());
    EXPECT_NEAR(4.0, *s, 1e-9);
}

TEST(Homography, LocalScaleGrowsTowardsTheHorizon) {
    // A perspective map: things further up the image cover more ground.
    const Homography h({1, 0, 0, 0, 1, 0, 0.0, -0.005, 1.0});
    const auto near = h.localScale(Vec2{0.0f, 0.0f});
    const auto far = h.localScale(Vec2{0.0f, 150.0f});
    ASSERT_TRUE(near.has_value());
    ASSERT_TRUE(far.has_value());
    EXPECT_GT(*far, *near);
}

TEST(Homography, NormalizedMakesEquivalentMatricesCompareEqual) {
    const Homography a({2, 0, 0, 0, 2, 0, 0, 0, 2});
    const Homography b({1, 0, 0, 0, 1, 0, 0, 0, 1});

    const auto na = a.normalized();
    const auto nb = b.normalized();
    ASSERT_TRUE(na.has_value());
    ASSERT_TRUE(nb.has_value());
    for (size_t i = 0; i < 9; ++i) {
        EXPECT_NEAR(na->matrix()[i], nb->matrix()[i], 1e-12);
    }

    // A matrix whose last element is zero cannot be normalised this way.
    EXPECT_FALSE(Homography({1, 0, 0, 0, 1, 0, 0, 0, 0}).normalized().has_value());
}

// ===========================================================================
// Homography: RANSAC
// ===========================================================================

TEST(HomographyRansac, FindsTheRightModelDespiteOutliers) {
    const Homography truth({1.2, 0.3, 40.0, -0.2, 1.5, -15.0, 0.0004, 0.0009, 1.0});

    std::vector<Vec2> src, dst;
    for (int i = 0; i < 20; ++i) {
        const Vec2 p{static_cast<float>(20 * (i % 5)), static_cast<float>(25 * (i / 5))};
        src.push_back(p);
        dst.push_back(truth.mapOr(p));
    }
    // Corrupt a quarter of the correspondences.
    for (int i : {2, 7, 11, 16, 18}) {
        dst[static_cast<size_t>(i)] = Vec2{dst[static_cast<size_t>(i)].x + 250.0f,
                                           dst[static_cast<size_t>(i)].y - 180.0f};
    }

    RansacOptions opts;
    opts.inlierThreshold = 2.0;
    const auto result = fitHomographyRansac(src, dst, opts);
    ASSERT_TRUE(result.has_value());

    EXPECT_EQ(15u, result->inliers.size());
    EXPECT_NEAR(0.75, result->inlierRatio, 1e-6);
    EXPECT_LT(result->rmsError, 1.0);

    // None of the corrupted indices was accepted.
    for (int bad : {2, 7, 11, 16, 18}) {
        EXPECT_EQ(result->inliers.end(),
                  std::find(result->inliers.begin(), result->inliers.end(), bad));
    }
}

TEST(HomographyRansac, IsDeterministic) {
    const Homography truth({1.1, 0.2, 10.0, -0.1, 1.3, -5.0, 0.0002, 0.0005, 1.0});

    std::vector<Vec2> src, dst;
    for (int i = 0; i < 24; ++i) {
        const Vec2 p{static_cast<float>(17 * (i % 6)), static_cast<float>(23 * (i / 6))};
        src.push_back(p);
        dst.push_back(truth.mapOr(p));
    }
    dst[3] = Vec2{999.0f, -999.0f};
    dst[13] = Vec2{-800.0f, 400.0f};

    const auto a = fitHomographyRansac(src, dst);
    const auto b = fitHomographyRansac(src, dst);
    ASSERT_TRUE(a.has_value());
    ASSERT_TRUE(b.has_value());

    EXPECT_EQ(a->inliers, b->inliers);
    for (size_t i = 0; i < 9; ++i) {
        EXPECT_DOUBLE_EQ(a->homography.matrix()[i], b->homography.matrix()[i]);
    }
}

TEST(HomographyRansac, ExactlyFourPointsIsAPlainFit) {
    std::vector<Vec2> src{{0, 0}, {10, 0}, {10, 10}, {0, 10}};
    std::vector<Vec2> dst{{0, 0}, {20, 1}, {19, 22}, {-1, 20}};

    const auto r = fitHomographyRansac(src, dst);
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(4u, r->inliers.size());
    EXPECT_DOUBLE_EQ(1.0, r->inlierRatio);
    EXPECT_LT(r->rmsError, 1e-3);
}

TEST(HomographyRansac, RejectsBadArguments) {
    std::vector<Vec2> src{{0, 0}, {1, 0}, {1, 1}};
    EXPECT_FALSE(fitHomographyRansac(src, src).has_value());

    std::vector<Vec2> ok{{0, 0}, {10, 0}, {10, 10}, {0, 10}, {5, 5}};
    RansacOptions bad;
    bad.inlierThreshold = 0.0;
    EXPECT_FALSE(fitHomographyRansac(ok, ok, bad).has_value());

    bad = {};
    bad.maxIterations = 0;
    EXPECT_FALSE(fitHomographyRansac(ok, ok, bad).has_value());
}

TEST(HomographyRansac, GivesUpWhenNothingAgrees) {
    // Random noise on both sides: no 4-point consensus should survive a tight
    // threshold with points this scattered.
    std::vector<Vec2> src, dst;
    for (int i = 0; i < 12; ++i) {
        src.push_back(Vec2{static_cast<float>((i * 37) % 101), static_cast<float>((i * 71) % 97)});
        dst.push_back(Vec2{static_cast<float>((i * 53) % 89), static_cast<float>((i * 29) % 83)});
    }
    RansacOptions opts;
    opts.inlierThreshold = 0.01;

    const auto r = fitHomographyRansac(src, dst, opts);
    // Four points always fit exactly, so a result may exist, but it must not
    // claim broad support.
    if (r) EXPECT_LT(r->inlierRatio, 0.6);
}

// ===========================================================================
// The real thing: a broadcast camera, and metres recovered from pixels
// ===========================================================================

class BroadcastCamera : public ::testing::Test {
protected:
    PitchModel pitch_;

    // A main camera in the stands at the halfway line: 50 m back from the
    // centre of the pitch, 20 m up, pointed at the centre mark, with a 2600 px
    // focal length on a 1920x1080 frame.
    Homography pitchToImage_ =
        makeCameraHomography({0.0, -50.0, 20.0}, {0.0, 0.0, 0.0}, 2600.0, 960.0, 540.0);

    /// Where a pitch point lands on screen.
    Vec2 project(const Vec2& metres) const { return pitchToImage_.mapOr(metres); }
};

TEST_F(BroadcastCamera, ProjectsThePitchIntoAPlausibleFrame) {
    // The centre mark should land near the middle of the frame.
    const Vec2 centre = project(pitch_.landmark(PitchLandmark::CentreMark));
    EXPECT_NEAR(960.0f, centre.x, 1.0f);
    EXPECT_NEAR(540.0f, centre.y, 1.0f);

    // The near touchline is below the centre mark on screen, the far one above.
    const Vec2 nearSide = project(Vec2{0.0f, -34.0f});
    const Vec2 farSide = project(Vec2{0.0f, 34.0f});
    EXPECT_GT(nearSide.y, centre.y);
    EXPECT_LT(farSide.y, centre.y);

    // And the far touchline is foreshortened: 68 m of width spans fewer pixels
    // up the frame than the same 68 m does near the camera.
    const float nearSpan = dist(project(Vec2{-10.0f, -34.0f}), project(Vec2{10.0f, -34.0f}));
    const float farSpan = dist(project(Vec2{-10.0f, 34.0f}), project(Vec2{10.0f, 34.0f}));
    EXPECT_GT(nearSpan, farSpan);
}

TEST_F(BroadcastCamera, FourCornersAreEnoughToRecoverTheWholePitch) {
    // Fit using nothing but the four pitch corners, as a human clicking on a
    // frame would provide.
    const PitchLandmark corners[] = {
        PitchLandmark::CornerLeftBottom, PitchLandmark::CornerRightBottom,
        PitchLandmark::CornerRightTop, PitchLandmark::CornerLeftTop};

    std::vector<Vec2> imagePts, pitchPts;
    for (auto c : corners) {
        pitchPts.push_back(pitch_.landmark(c));
        imagePts.push_back(project(pitch_.landmark(c)));
    }

    const auto imageToPitch = Homography::fromCorrespondences(imagePts, pitchPts);
    ASSERT_TRUE(imageToPitch.has_value());

    // Now check landmarks the fit never saw. These are a genuine hold-out: the
    // penalty spots, boxes and centre circle played no part in the four-point
    // solve, so agreeing to a few millimetres is evidence the algebra and the
    // units are both right.
    double worst = 0.0;
    for (int i = 0; i < PITCH_LANDMARK_COUNT; ++i) {
        const auto id = static_cast<PitchLandmark>(i);
        const Vec2 truth = pitch_.landmark(id);
        const auto recovered = imageToPitch->map(project(truth));
        ASSERT_TRUE(recovered.has_value()) << toString(id) << " did not map back";
        worst = std::max<double>(worst, dist(truth, *recovered));
    }
    EXPECT_LT(worst, 0.01) << "worst landmark error was " << worst << " m";
}

TEST_F(BroadcastCamera, RecoveredMeasurementsMatchTheLawsOfTheGame) {
    // Fit from the corners only, then *measure* the pitch through the fit and
    // compare against the Laws. This is the check that catches a wrong scale:
    // a homography can reproject its own fit points perfectly and still have
    // the pitch the wrong size.
    const PitchLandmark corners[] = {
        PitchLandmark::CornerLeftBottom, PitchLandmark::CornerRightBottom,
        PitchLandmark::CornerRightTop, PitchLandmark::CornerLeftTop};

    std::vector<Vec2> imagePts, pitchPts;
    for (auto c : corners) {
        pitchPts.push_back(pitch_.landmark(c));
        imagePts.push_back(project(pitch_.landmark(c)));
    }
    const auto H = Homography::fromCorrespondences(imagePts, pitchPts);
    ASSERT_TRUE(H.has_value());

    auto measure = [&](PitchLandmark a, PitchLandmark b) {
        const auto pa = H->map(project(pitch_.landmark(a)));
        const auto pb = H->map(project(pitch_.landmark(b)));
        EXPECT_TRUE(pa.has_value() && pb.has_value());
        return dist(*pa, *pb);
    };

    // Goal width: 7.32 m.
    EXPECT_NEAR(7.32f, measure(PitchLandmark::LeftGoalPostBottom, PitchLandmark::LeftGoalPostTop),
                0.02f);
    // Penalty area width: 40.32 m, depth 16.5 m.
    EXPECT_NEAR(40.32f,
                measure(PitchLandmark::LeftPenaltyAreaGoalLineBottom,
                        PitchLandmark::LeftPenaltyAreaGoalLineTop),
                0.02f);
    EXPECT_NEAR(16.5f,
                measure(PitchLandmark::LeftPenaltyAreaGoalLineBottom,
                        PitchLandmark::LeftPenaltyAreaCornerBottom),
                0.02f);
    // Goal area width: 18.32 m.
    EXPECT_NEAR(18.32f,
                measure(PitchLandmark::LeftGoalAreaGoalLineBottom,
                        PitchLandmark::LeftGoalAreaGoalLineTop),
                0.02f);
    // Centre circle diameter: 18.30 m.
    EXPECT_NEAR(18.30f,
                measure(PitchLandmark::CentreCircleBottom, PitchLandmark::CentreCircleTop), 0.02f);
    // Penalty mark to goal line: 11 m. Measured along the pitch, so compare the
    // x coordinates rather than a diagonal.
    const auto spot = H->map(project(pitch_.landmark(PitchLandmark::LeftPenaltySpot)));
    ASSERT_TRUE(spot.has_value());
    EXPECT_NEAR(11.0f, spot->x + 52.5f, 0.02f);
}

TEST_F(BroadcastCamera, MetresPerPixelGrowsWithDistanceFromTheCamera) {
    const PitchLandmark corners[] = {
        PitchLandmark::CornerLeftBottom, PitchLandmark::CornerRightBottom,
        PitchLandmark::CornerRightTop, PitchLandmark::CornerLeftTop};
    std::vector<Vec2> imagePts, pitchPts;
    for (auto c : corners) {
        pitchPts.push_back(pitch_.landmark(c));
        imagePts.push_back(project(pitch_.landmark(c)));
    }
    const auto H = Homography::fromCorrespondences(imagePts, pitchPts);
    ASSERT_TRUE(H.has_value());

    // One pixel near the camera covers less grass than one pixel at the far
    // touchline. This is why a fixed pixel threshold is useless for metric work
    // and why speeds have to be computed in metres.
    const auto nearScale = H->localScale(project(Vec2{0.0f, -30.0f}));
    const auto farScale = H->localScale(project(Vec2{0.0f, 30.0f}));
    ASSERT_TRUE(nearScale.has_value());
    ASSERT_TRUE(farScale.has_value());

    EXPECT_GT(*farScale, *nearScale * 2.0);
    // Sanity: a 1080p broadcast frame resolves a few centimetres per pixel.
    EXPECT_GT(*nearScale, 0.001);
    EXPECT_LT(*farScale, 1.0);
}

TEST_F(BroadcastCamera, RansacRecoversTheFitFromNoisyLandmarkCorrespondences) {
    // Simulate what an automatic detector produces: many landmark
    // correspondences, most good to a pixel or two, a few matched to the wrong
    // landmark entirely.
    std::vector<Vec2> imagePts, pitchPts;

    const PitchLandmark used[] = {
        PitchLandmark::CornerLeftBottom,          PitchLandmark::CornerRightBottom,
        PitchLandmark::CornerRightTop,            PitchLandmark::CornerLeftTop,
        PitchLandmark::HalfwayBottom,             PitchLandmark::HalfwayTop,
        PitchLandmark::CentreCircleBottom,        PitchLandmark::CentreCircleTop,
        PitchLandmark::LeftPenaltyAreaCornerTop,  PitchLandmark::LeftPenaltyAreaCornerBottom,
        PitchLandmark::RightPenaltyAreaCornerTop, PitchLandmark::RightPenaltyAreaCornerBottom,
    };

    // `i` is deliberately int: (i % 3) - 1 on an unsigned type underflows to a
    // huge positive value instead of -1, which silently turns "a pixel of
    // noise" into 1e19 and makes the whole test meaningless.
    for (int i = 0; i < static_cast<int>(std::size(used)); ++i) {
        const Vec2 truth = pitch_.landmark(used[static_cast<size_t>(i)]);
        Vec2 px = project(truth);
        // A pixel or so of detector noise, deterministic.
        px.x += static_cast<float>((i % 3) - 1) * 0.8f;
        px.y += static_cast<float>((i % 5) - 2) * 0.5f;
        imagePts.push_back(px);
        pitchPts.push_back(truth);
    }

    // Three correspondences matched to the wrong landmark.
    pitchPts[1] = pitch_.landmark(PitchLandmark::CornerLeftTop);
    pitchPts[6] = pitch_.landmark(PitchLandmark::RightPenaltySpot);
    pitchPts[9] = pitch_.landmark(PitchLandmark::RightGoalAreaCornerTop);

    RansacOptions opts;
    opts.inlierThreshold = 0.5;   // metres
    const auto result = fitHomographyRansac(imagePts, pitchPts, opts);
    ASSERT_TRUE(result.has_value());

    EXPECT_GE(result->inliers.size(), 9u);
    EXPECT_LT(result->rmsError, 0.5);

    for (int bad : {1, 6, 9}) {
        EXPECT_EQ(result->inliers.end(),
                  std::find(result->inliers.begin(), result->inliers.end(), bad))
            << "accepted a wrongly-matched landmark at index " << bad;
    }

    // Despite the noise and the bad matches, the pitch still measures correctly.
    const auto a = result->homography.map(project(pitch_.landmark(PitchLandmark::CentreCircleTop)));
    const auto b =
        result->homography.map(project(pitch_.landmark(PitchLandmark::CentreCircleBottom)));
    ASSERT_TRUE(a.has_value() && b.has_value());
    EXPECT_NEAR(18.30f, dist(*a, *b), 0.3f);
}

TEST_F(BroadcastCamera, ATightZoomOnOnePenaltyAreaStillCalibrates) {
    // A camera zoomed into the left penalty area, as happens at a corner or a
    // penalty. Only the box markings are in shot, so only they can be used.
    const Homography zoom =
        makeCameraHomography({-40.0, -45.0, 12.0}, {-45.0, 0.0, 0.0}, 3400.0, 960.0, 540.0);

    const PitchLandmark boxPoints[] = {
        PitchLandmark::LeftPenaltyAreaGoalLineBottom, PitchLandmark::LeftPenaltyAreaGoalLineTop,
        PitchLandmark::LeftPenaltyAreaCornerBottom,   PitchLandmark::LeftPenaltyAreaCornerTop,
        PitchLandmark::LeftGoalAreaGoalLineBottom,    PitchLandmark::LeftGoalAreaCornerTop,
    };

    std::vector<Vec2> imagePts, pitchPts;
    for (auto id : boxPoints) {
        const Vec2 truth = pitch_.landmark(id);
        pitchPts.push_back(truth);
        imagePts.push_back(zoom.mapOr(truth));
    }

    const auto H = Homography::fromCorrespondences(imagePts, pitchPts);
    ASSERT_TRUE(H.has_value());

    // The penalty spot, which was not in the fit, comes back in the right place.
    const Vec2 spotTruth = pitch_.landmark(PitchLandmark::LeftPenaltySpot);
    const auto spot = H->map(zoom.mapOr(spotTruth));
    ASSERT_TRUE(spot.has_value());
    EXPECT_NEAR(spotTruth.x, spot->x, 0.05f);
    EXPECT_NEAR(spotTruth.y, spot->y, 0.05f);
}

TEST_F(BroadcastCamera, PlayerGroundPositionsBecomeMetresAndSpeeds) {
    // The end that Milestone 4 exists for: a player's feet, tracked across
    // frames in pixels, become a position in metres and a speed in m/s.
    const PitchLandmark corners[] = {
        PitchLandmark::CornerLeftBottom, PitchLandmark::CornerRightBottom,
        PitchLandmark::CornerRightTop, PitchLandmark::CornerLeftTop};
    std::vector<Vec2> imagePts, pitchPts;
    for (auto c : corners) {
        pitchPts.push_back(pitch_.landmark(c));
        imagePts.push_back(project(pitch_.landmark(c)));
    }
    const auto H = Homography::fromCorrespondences(imagePts, pitchPts);
    ASSERT_TRUE(H.has_value());

    // A player sprinting along the pitch at a true 8 m/s, sampled at 25 fps.
    constexpr double fps = 25.0;
    constexpr float trueSpeed = 8.0f;

    float previousX = 0.0f;
    bool first = true;
    for (int frame = 0; frame < 25; ++frame) {
        const float t = static_cast<float>(frame) / static_cast<float>(fps);
        const Vec2 truthMetres{-20.0f + trueSpeed * t, 5.0f};

        // Forward: where the feet appear on screen.
        const Vec2 feetPixels = project(truthMetres);
        // Backward: what the pipeline recovers from those pixels.
        const auto recovered = H->map(feetPixels);
        ASSERT_TRUE(recovered.has_value());

        EXPECT_NEAR(truthMetres.x, recovered->x, 0.01f);
        EXPECT_NEAR(truthMetres.y, recovered->y, 0.01f);

        if (!first) {
            const float speed = (recovered->x - previousX) * static_cast<float>(fps);
            EXPECT_NEAR(trueSpeed, speed, 0.05f);
        }
        previousX = recovered->x;
        first = false;
    }
}
