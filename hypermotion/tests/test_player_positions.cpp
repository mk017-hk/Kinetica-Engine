// Tests for turning a detected player into a position on the pitch in metres,
// and into a speed in metres per second.
//
// The end-to-end tests build a camera, put a player at a known place on the
// grass, work out where their feet appear on screen, and then check the
// pipeline recovers the place they were standing.

#include <gtest/gtest.h>

#include "HyperMotion/pitch/CameraPose.h"
#include "HyperMotion/pitch/PlayerPositions.h"

#include <cmath>

using namespace hm;
using namespace hm::pitch;

namespace {

constexpr int kW = 1920;
constexpr int kH = 1080;

CameraPose camera() {
    CameraPose p;
    p.x = 0.0f;
    p.y = -52.0f;
    p.z = 20.0f;
    p.pan = 0.0f;
    p.tilt = std::atan2(20.0f, 52.0f);
    p.focalPx = 1600.0f;
    p.principalX = kW / 2.0f;
    p.principalY = kH / 2.0f;
    return p;
}

/// A pose with both ankles at the given pixel positions, everything else blank.
std::array<Keypoint2D, COCO_KEYPOINTS> poseWithAnkles(Vec2 leftPx, float leftConf, Vec2 rightPx,
                                                      float rightConf) {
    std::array<Keypoint2D, COCO_KEYPOINTS> kp{};
    kp[15].position = Vec2{leftPx.x / kW, leftPx.y / kH};
    kp[15].confidence = leftConf;
    kp[16].position = Vec2{rightPx.x / kW, rightPx.y / kH};
    kp[16].confidence = rightConf;
    return kp;
}

BBox boxAround(Vec2 feetPx, float heightPx) {
    BBox b;
    b.width = heightPx / 3.0f;
    b.height = heightPx;
    b.x = feetPx.x - b.width * 0.5f;
    b.y = feetPx.y - heightPx;
    b.confidence = 0.9f;
    return b;
}

} // namespace

// ===========================================================================
// Ground contact
// ===========================================================================

TEST(GroundContactTest, LowerFootIsTheOneNearerTheBottomOfFrame) {
    // A running player: one foot planted, one swinging through in the air. The
    // planted foot is the lower of the two in the image.
    const auto kp = poseWithAnkles({900.0f, 700.0f}, 0.9f, {930.0f, 740.0f}, 0.85f);
    const auto c = groundContact(kp, boxAround({915.0f, 740.0f}, 200.0f), kW, kH,
                                 GroundContactMode::LowerFoot);

    ASSERT_TRUE(c.usable());
    EXPECT_TRUE(c.fromFeet);
    EXPECT_NEAR(930.0f, c.imagePoint.x, 0.5f);
    EXPECT_NEAR(740.0f, c.imagePoint.y, 0.5f);
}

TEST(GroundContactTest, MidpointModeSitsBetweenTheFeet) {
    const auto kp = poseWithAnkles({900.0f, 700.0f}, 0.9f, {930.0f, 740.0f}, 0.85f);
    const auto c = groundContact(kp, boxAround({915.0f, 740.0f}, 200.0f), kW, kH,
                                 GroundContactMode::FeetMidpoint);

    ASSERT_TRUE(c.usable());
    EXPECT_NEAR(915.0f, c.imagePoint.x, 0.5f);
    EXPECT_NEAR(720.0f, c.imagePoint.y, 0.5f);
}

TEST(GroundContactTest, OneVisibleFootIsUsedButTrustedLess) {
    const auto kp = poseWithAnkles({900.0f, 700.0f}, 0.9f, {930.0f, 740.0f}, 0.05f);
    const auto c = groundContact(kp, boxAround({915.0f, 740.0f}, 200.0f), kW, kH);

    ASSERT_TRUE(c.usable());
    EXPECT_TRUE(c.fromFeet);
    EXPECT_NEAR(900.0f, c.imagePoint.x, 0.5f);

    const auto both = groundContact(poseWithAnkles({900.0f, 700.0f}, 0.9f, {930.0f, 740.0f}, 0.9f),
                                    boxAround({915.0f, 740.0f}, 200.0f), kW, kH);
    EXPECT_LT(c.confidence, both.confidence);
}

TEST(GroundContactTest, FallsBackToTheBoxWhenNoFeetAreVisible) {
    // Feet occluded by another player, as happens constantly in a crowd.
    const auto kp = poseWithAnkles({900.0f, 700.0f}, 0.02f, {930.0f, 740.0f}, 0.01f);
    const BBox box = boxAround({915.0f, 760.0f}, 200.0f);
    const auto c = groundContact(kp, box, kW, kH);

    ASSERT_TRUE(c.usable());
    EXPECT_FALSE(c.fromFeet);
    EXPECT_NEAR(box.centerX(), c.imagePoint.x, 0.5f);
    EXPECT_NEAR(box.y + box.height, c.imagePoint.y, 0.5f);
}

TEST(GroundContactTest, BoxFallbackIsNeverTrustedMoreThanFeet) {
    const auto noFeet = poseWithAnkles({0, 0}, 0.0f, {0, 0}, 0.0f);
    const auto fallback = groundContact(noFeet, boxAround({915.0f, 760.0f}, 200.0f), kW, kH);
    const auto feet = groundContact(poseWithAnkles({900.0f, 700.0f}, 0.8f, {930.0f, 740.0f}, 0.8f),
                                    boxAround({915.0f, 740.0f}, 200.0f), kW, kH);
    ASSERT_TRUE(fallback.usable());
    ASSERT_TRUE(feet.usable());
    EXPECT_LT(fallback.confidence, feet.confidence);
}

TEST(GroundContactTest, NothingUsableIsReportedAsUnusable) {
    const auto noFeet = poseWithAnkles({0, 0}, 0.0f, {0, 0}, 0.0f);
    BBox empty;
    const auto c = groundContact(noFeet, empty, kW, kH);
    EXPECT_FALSE(c.usable());
}

TEST(GroundContactTest, ZeroSizedFrameIsRejected) {
    const auto kp = poseWithAnkles({900.0f, 700.0f}, 0.9f, {930.0f, 740.0f}, 0.9f);
    EXPECT_FALSE(groundContact(kp, boxAround({915, 740}, 200.0f), 0, 0).usable());
}

TEST(GroundContactTest, ModeBoundingBoxBaseIgnoresVisibleFeet) {
    const auto kp = poseWithAnkles({900.0f, 700.0f}, 0.95f, {930.0f, 740.0f}, 0.95f);
    const BBox box = boxAround({915.0f, 800.0f}, 200.0f);
    const auto c = groundContact(kp, box, kW, kH, GroundContactMode::BoundingBoxBase);
    ASSERT_TRUE(c.usable());
    EXPECT_FALSE(c.fromFeet);
    EXPECT_NEAR(box.y + box.height, c.imagePoint.y, 0.5f);
}

// ===========================================================================
// Pixels to metres
// ===========================================================================

class MetricPositions : public ::testing::Test {
protected:
    PitchModel pitch_;
    CameraPose camera_ = camera();
    Homography toImage_ = *pitchToImage(camera());
    Homography toPitch_ = *imageToPitch(camera());

    /// A player standing at `metres`: where their feet are on screen.
    GroundContact feetAt(const Vec2& metres) const {
        GroundContact c;
        c.imagePoint = toImage_.mapOr(metres);
        c.confidence = 0.9f;
        c.fromFeet = true;
        return c;
    }
};

TEST_F(MetricPositions, APlayerLandsWhereTheyAreStanding) {
    for (const Vec2 truth : {Vec2{0, 0}, Vec2{-30, 12}, Vec2{25, -20}, Vec2{45, 25}}) {
        const auto p = toPitch(feetAt(truth), toPitch_, pitch_, 7, 1.0);
        ASSERT_TRUE(p.has_value()) << "no position for " << truth.x << ", " << truth.y;
        EXPECT_NEAR(truth.x, p->metres.x, 0.05f);
        EXPECT_NEAR(truth.y, p->metres.y, 0.05f);
        EXPECT_TRUE(p->onPitch);
        EXPECT_EQ(7, p->playerId);
        EXPECT_DOUBLE_EQ(1.0, p->timeSeconds);
    }
}

TEST_F(MetricPositions, SomeoneOffThePitchIsFlagged) {
    // A substitute warming up behind the touchline.
    const auto p = toPitch(feetAt(Vec2{0.0f, -40.0f}), toPitch_, pitch_, 3, 0.0);
    ASSERT_TRUE(p.has_value());
    EXPECT_NEAR(-40.0f, p->metres.y, 0.1f);
    EXPECT_FALSE(p->onPitch);
}

TEST_F(MetricPositions, TheMarginAllowsForPlayersOnTheLine) {
    // A player standing a metre over the touchline, taking a throw-in, is still
    // part of the match.
    const auto p = toPitch(feetAt(Vec2{0.0f, -35.0f}), toPitch_, pitch_, 3, 0.0, 2.0f);
    ASSERT_TRUE(p.has_value());
    EXPECT_TRUE(p->onPitch);

    const auto strict = toPitch(feetAt(Vec2{0.0f, -35.0f}), toPitch_, pitch_, 3, 0.0, 0.0f);
    ASSERT_TRUE(strict.has_value());
    EXPECT_FALSE(strict->onPitch);
}

TEST_F(MetricPositions, UnusableContactGivesNothing) {
    GroundContact none;
    EXPECT_FALSE(toPitch(none, toPitch_, pitch_, 1, 0.0).has_value());
}

TEST_F(MetricPositions, AnInvalidMappingGivesNothing) {
    const Homography singular({1, 2, 3, 1, 2, 3, 0, 0, 1});
    EXPECT_FALSE(toPitch(feetAt(Vec2{0, 0}), singular, pitch_, 1, 0.0).has_value());
}

TEST_F(MetricPositions, APixelAboveTheHorizonIsNotOnTheGrass) {
    const auto horizon = horizonY(camera_, kW / 2.0f);
    ASSERT_TRUE(horizon.has_value());

    GroundContact sky;
    sky.imagePoint = Vec2{kW / 2.0f, *horizon - 20.0f};
    sky.confidence = 0.9f;
    EXPECT_FALSE(toPitch(sky, toPitch_, pitch_, 1, 0.0).has_value());
}

TEST_F(MetricPositions, UsingTheHeadInsteadOfTheFeetWouldBeWrongByMetres) {
    // Why the ground point matters. A player standing at the centre mark, with
    // their head 1.8 m up: mapping the head pixel through a ground homography
    // puts them metres away, because the head is not on the plane.
    const Vec2 truth{0.0f, 0.0f};
    const Vec2 feetPx = toImage_.mapOr(truth);

    const auto scale = toImage_.localScale(truth);
    ASSERT_TRUE(scale.has_value());
    const Vec2 headPx{feetPx.x, feetPx.y - 1.8f * static_cast<float>(*scale)};

    const auto fromFeet = toPitch_.map(feetPx);
    const auto fromHead = toPitch_.map(headPx);
    ASSERT_TRUE(fromFeet.has_value() && fromHead.has_value());

    EXPECT_LT((*fromFeet - truth).length(), 0.05f);
    EXPECT_GT((*fromHead - truth).length(), 3.0f)
        << "the head mapped to " << fromHead->x << ", " << fromHead->y;
}

// ===========================================================================
// Speed
// ===========================================================================

TEST(PlayerTrackStoreTest, SprintSpeedIsRecoveredInMetresPerSecond) {
    PlayerTrackStore store;

    // A player running in a straight line at 8 m/s, sampled at 25 fps.
    constexpr double fps = 25.0;
    constexpr float trueSpeed = 8.0f;
    for (int frame = 0; frame <= 25; ++frame) {
        const double t = frame / fps;
        PlayerPosition p;
        p.playerId = 4;
        p.timeSeconds = t;
        p.metres = Vec2{-20.0f + trueSpeed * static_cast<float>(t), 5.0f};
        EXPECT_TRUE(store.add(p));
    }

    const auto s = store.speed(4);
    ASSERT_TRUE(s.has_value());
    EXPECT_NEAR(trueSpeed, *s, 0.1f);
}

TEST(PlayerTrackStoreTest, StandingStillReadsAsZero) {
    PlayerTrackStore store;
    for (int frame = 0; frame <= 25; ++frame) {
        PlayerPosition p;
        p.playerId = 1;
        p.timeSeconds = frame / 25.0;
        p.metres = Vec2{10.0f, -3.0f};
        store.add(p);
    }
    const auto s = store.speed(1);
    ASSERT_TRUE(s.has_value());
    EXPECT_NEAR(0.0f, *s, 1e-4f);
}

TEST(PlayerTrackStoreTest, AveragingOverAWindowSuppressesPositionJitter) {
    // This is why speed is differentiated over a window. A pixel of detector
    // jitter at the far touchline is tens of centimetres on the grass, and
    // between two frames 40 ms apart that alone reads as several m/s.
    PlayerTrackStore store;

    constexpr double fps = 25.0;
    constexpr float trueSpeed = 5.0f;
    for (int frame = 0; frame <= 30; ++frame) {
        const double t = frame / fps;
        // Deterministic +/- 25 cm of jitter, alternating.
        const float jitter = (frame % 2 == 0) ? 0.25f : -0.25f;
        PlayerPosition p;
        p.playerId = 2;
        p.timeSeconds = t;
        p.metres = Vec2{trueSpeed * static_cast<float>(t) + jitter, 0.0f};
        store.add(p);
    }

    const auto windowed = store.speed(2);
    ASSERT_TRUE(windowed.has_value());

    // Frame to frame, that jitter alone is 0.5 m in 0.04 s = 12.5 m/s of noise
    // on top of the real 5 m/s. Over the window it is a fraction of a m/s.
    EXPECT_NEAR(trueSpeed, *windowed, 1.5f);
}

TEST(PlayerTrackStoreTest, ImplausibleJumpsAreRejectedNotSmoothed) {
    PlayerTrackStore store;

    PlayerPosition a;
    a.playerId = 9;
    a.timeSeconds = 0.0;
    a.metres = Vec2{0.0f, 0.0f};
    EXPECT_TRUE(store.add(a));

    // The tracker swapped identities with someone 30 m away.
    PlayerPosition jump = a;
    jump.timeSeconds = 0.04;
    jump.metres = Vec2{30.0f, 0.0f};
    EXPECT_FALSE(store.add(jump));
    EXPECT_EQ(1, store.rejectedCount());

    // The real player's next position is still accepted.
    PlayerPosition next = a;
    next.timeSeconds = 0.04;
    next.metres = Vec2{0.3f, 0.0f};
    EXPECT_TRUE(store.add(next));
}

TEST(PlayerTrackStoreTest, NotEnoughHistoryMeansNoSpeed) {
    PlayerTrackStore store;
    EXPECT_FALSE(store.speed(5).has_value());

    PlayerPosition p;
    p.playerId = 5;
    p.timeSeconds = 0.0;
    p.metres = Vec2{0.0f, 0.0f};
    store.add(p);
    EXPECT_FALSE(store.speed(5).has_value());
}

TEST(PlayerTrackStoreTest, OutOfOrderAndRepeatedTimesAreRefused) {
    PlayerTrackStore store;

    PlayerPosition p;
    p.playerId = 1;
    p.timeSeconds = 1.0;
    p.metres = Vec2{0.0f, 0.0f};
    EXPECT_TRUE(store.add(p));

    p.timeSeconds = 1.0;   // same instant again
    EXPECT_FALSE(store.add(p));

    p.timeSeconds = 0.5;   // backwards
    EXPECT_FALSE(store.add(p));
}

TEST(PlayerTrackStoreTest, NegativeIdsAndNonFinitePositionsAreRefused) {
    PlayerTrackStore store;

    PlayerPosition p;
    p.playerId = -1;
    p.timeSeconds = 0.0;
    p.metres = Vec2{0.0f, 0.0f};
    EXPECT_FALSE(store.add(p));

    p.playerId = 1;
    p.metres = Vec2{std::nanf(""), 0.0f};
    EXPECT_FALSE(store.add(p));
}

TEST(PlayerTrackStoreTest, DistanceCoveredAddsUpTheWholePath) {
    PlayerTrackStore::Config cfg;
    cfg.historySeconds = 100.0;
    PlayerTrackStore store(cfg);

    // Walk 10 m east, then 10 m north, slowly enough to be plausible.
    for (int i = 0; i <= 10; ++i) {
        PlayerPosition p;
        p.playerId = 1;
        p.timeSeconds = i * 0.5;
        p.metres = Vec2{static_cast<float>(i), 0.0f};
        store.add(p);
    }
    for (int i = 1; i <= 10; ++i) {
        PlayerPosition p;
        p.playerId = 1;
        p.timeSeconds = 5.0 + i * 0.5;
        p.metres = Vec2{10.0f, static_cast<float>(i)};
        store.add(p);
    }

    const auto d = store.distanceCovered(1);
    ASSERT_TRUE(d.has_value());
    EXPECT_NEAR(20.0f, *d, 0.01f);
}

TEST(PlayerTrackStoreTest, HistoryIsTrimmedToTheConfiguredWindow) {
    PlayerTrackStore::Config cfg;
    cfg.historySeconds = 1.0;
    PlayerTrackStore store(cfg);

    for (int i = 0; i <= 100; ++i) {
        PlayerPosition p;
        p.playerId = 1;
        p.timeSeconds = i * 0.04;
        p.metres = Vec2{static_cast<float>(i) * 0.1f, 0.0f};
        store.add(p);
    }

    // One second of history at 25 fps is about 26 samples, not 101.
    const auto trail = store.trail(1, 10.0);
    EXPECT_LE(trail.size(), 30u);
    EXPECT_GE(trail.size(), 20u);
}

TEST(PlayerTrackStoreTest, TrailReturnsTheRecentPathOldestFirst) {
    PlayerTrackStore store;
    for (int i = 0; i <= 10; ++i) {
        PlayerPosition p;
        p.playerId = 1;
        p.timeSeconds = i * 0.1;
        p.metres = Vec2{static_cast<float>(i), 0.0f};
        store.add(p);
    }

    const auto recent = store.trail(1, 0.35);
    ASSERT_GE(recent.size(), 3u);
    for (size_t i = 1; i < recent.size(); ++i) {
        EXPECT_GT(recent[i].x, recent[i - 1].x);
    }
    EXPECT_NEAR(10.0f, recent.back().x, 1e-4f);
}

TEST(PlayerTrackStoreTest, LatestAndPlayerIdsReportWhatIsStored) {
    PlayerTrackStore store;
    EXPECT_TRUE(store.playerIds().empty());
    EXPECT_FALSE(store.latest(1).has_value());

    for (int id : {3, 7}) {
        PlayerPosition p;
        p.playerId = id;
        p.timeSeconds = 0.0;
        p.metres = Vec2{static_cast<float>(id), 0.0f};
        store.add(p);
    }

    auto ids = store.playerIds();
    std::sort(ids.begin(), ids.end());
    ASSERT_EQ(2u, ids.size());
    EXPECT_EQ(3, ids[0]);
    EXPECT_EQ(7, ids[1]);

    const auto last = store.latest(7);
    ASSERT_TRUE(last.has_value());
    EXPECT_NEAR(7.0f, last->metres.x, 1e-4f);
}

TEST(PlayerTrackStoreTest, ClearForgetsEverything) {
    PlayerTrackStore store;
    PlayerPosition p;
    p.playerId = 1;
    p.timeSeconds = 0.0;
    p.metres = Vec2{0.0f, 0.0f};
    store.add(p);

    store.clear();
    EXPECT_TRUE(store.playerIds().empty());
    EXPECT_FALSE(store.latest(1).has_value());
}

// ===========================================================================
// The whole path: pixels to a believable speed
// ===========================================================================

TEST_F(MetricPositions, FeetOnScreenBecomeASprintSpeedOnTheGrass) {
    PlayerTrackStore store;

    constexpr double fps = 25.0;
    constexpr float trueSpeed = 8.5f;   // a fast footballer

    for (int frame = 0; frame <= 25; ++frame) {
        const double t = frame / fps;
        const Vec2 truth{-25.0f + trueSpeed * static_cast<float>(t), 8.0f};

        // Forward: where the planted foot appears on screen, rounded to a whole
        // pixel as a real detector would report it.
        const Vec2 exact = toImage_.mapOr(truth);
        GroundContact contact;
        contact.imagePoint = Vec2{std::round(exact.x), std::round(exact.y)};
        contact.confidence = 0.9f;
        contact.fromFeet = true;

        // Backward: what the pipeline makes of it.
        const auto p = toPitch(contact, toPitch_, pitch_, 11, t);
        ASSERT_TRUE(p.has_value());
        EXPECT_TRUE(p->onPitch);
        EXPECT_LT((p->metres - truth).length(), 0.3f);
        store.add(*p);
    }

    const auto speed = store.speed(11);
    ASSERT_TRUE(speed.has_value());
    EXPECT_NEAR(trueSpeed, *speed, 0.6f) << "recovered " << *speed << " m/s";

    // And a sanity check on the scale of the answer: this is a footballer, not
    // a car. The world record for 100 m averages about 10.4 m/s.
    EXPECT_GT(*speed, 1.0f);
    EXPECT_LT(*speed, 12.0f);
}
