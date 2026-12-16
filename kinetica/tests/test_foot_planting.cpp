// Tests for foot contact and planting (C6).

#include "Kinetica/motion/FootPlanting.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

using namespace hm::motion;
using Eigen::Vector3d;

namespace {

using Frames = std::vector<std::array<FootObservation, 2>>;

/// A foot flat on the floor with the given contact probabilities.
FootObservation down(double heelProb, double toeProb, double lift = 0) {
    FootObservation o;
    o.heel = Vector3d(0, 0, lift);
    o.toe = Vector3d(0.25, 0, lift);
    o.heelProb = heelProb;
    o.toeProb = toeProb;
    return o;
}

FootObservation air() { return down(0, 0, 0.3); }

Frames leftOnly(const std::vector<FootObservation>& left) {
    Frames f;
    for (const auto& o : left) f.push_back({o, air()});
    return f;
}

} // namespace

TEST(FootContact, HysteresisFadesInAndOutWithoutFlicker) {
    // 0.5 and 0.4 would not start a contact but do not end one either.
    const auto phases = trackFootContact(leftOnly({down(0, 0), down(.7, .7), down(.5, .5), down(.4, .4), down(.5, .5),
                                                   down(.3, .3), down(0, 0), down(0, 0)}),
                                         {});
    const auto& l = [&](std::size_t t) { return phases[t][0]; };
    EXPECT_EQ(l(0).state, FootState::Airborne);
    EXPECT_EQ(l(1).state, FootState::Landing);
    EXPECT_NEAR(l(1).toeWeight, 1.0 / 3, 1e-12);
    EXPECT_EQ(l(2).state, FootState::Landing);
    EXPECT_NEAR(l(2).heelWeight, 2.0 / 3, 1e-12);
    EXPECT_EQ(l(3).state, FootState::Stance);
    EXPECT_EQ(l(4).state, FootState::Stance);
    EXPECT_DOUBLE_EQ(l(4).heelWeight, 1.0);
    EXPECT_EQ(l(5).state, FootState::Release);   // contact 0.3: lifting
    EXPECT_NEAR(l(5).toeWeight, 2.0 / 3, 1e-12);
    EXPECT_DOUBLE_EQ(l(5).heelWeight, 0.0);
    EXPECT_EQ(l(6).state, FootState::Release);
    EXPECT_NEAR(l(6).toeWeight, 1.0 / 3, 1e-12);
    EXPECT_EQ(l(7).state, FootState::Airborne);
    EXPECT_NE(l(1).why.find("down"), std::string::npos);
    EXPECT_NE(l(5).why.find("lifting"), std::string::npos);
    for (const auto& p : phases) EXPECT_EQ(p[1].state, FootState::Airborne);
}

TEST(FootContact, HighSoleIsNeverForcedDownEvenWhenTheModelSaysContact) {
    // A jump: GEM-X still reports contact but both soles are 20 cm up.
    Frames f;
    for (int t = 0; t < 6; ++t) f.push_back({down(.9, .9, 0.2), down(.9, .9, 0.2)});
    for (const auto& p : trackFootContact(f, {}))
        for (const auto& foot : p) {
            EXPECT_EQ(foot.state, FootState::Airborne);
            EXPECT_EQ(foot.toeWeight, 0.0);
        }
}

TEST(FootContact, HeelUpOnTheToeIsAPivotHoldingOnlyTheToe) {
    const auto phases = trackFootContact(leftOnly({down(.1, .9), down(.1, .9), down(.1, .9), down(.1, .9)}), {});
    EXPECT_EQ(phases[3][0].state, FootState::ToePivot);
    EXPECT_DOUBLE_EQ(phases[3][0].toeWeight, 1.0);
    EXPECT_DOUBLE_EQ(phases[3][0].heelWeight, 0.0);
}

TEST(FootContact, KickingFootIsUnlockedAtOnceWithNoRelease) {
    std::vector<FootObservation> left(6, down(.9, .9));
    left[4].swingSpeed = 12;   // the swing starts while GEM-X still says contact
    const auto phases = trackFootContact(leftOnly(left), {});
    EXPECT_EQ(phases[3][0].state, FootState::Stance);
    EXPECT_EQ(phases[4][0].state, FootState::Airborne);
    EXPECT_EQ(phases[4][0].toeWeight, 0.0);
    EXPECT_NE(phases[4][0].why.find("unlocked"), std::string::npos);
}

TEST(FootContact, ACutStartsEveryFootAfresh) {
    const auto phases = trackFootContact(leftOnly(std::vector<FootObservation>(6, down(.9, .9))),
                                         {false, false, false, true, false, false});
    EXPECT_EQ(phases[2][0].state, FootState::Stance);
    EXPECT_EQ(phases[3][0].state, FootState::Landing);
    EXPECT_NEAR(phases[3][0].toeWeight, 1.0 / 3, 1e-12);
    EXPECT_EQ(phases[3][0].why.substr(0, 4), "down");
}

TEST(FootContact, RefusesBadInput) {
    auto f = leftOnly({down(.9, .9)});
    f[0][0].heel.x() = NAN;
    EXPECT_THROW(trackFootContact(f, {}), std::invalid_argument);
    EXPECT_THROW(trackFootContact(leftOnly({down(.9, .9)}), {false, true}), std::invalid_argument);
    ContactSettings s;
    s.offProb = 0.9;
    EXPECT_THROW(trackFootContact(leftOnly({down(.9, .9)}), {}, s), std::invalid_argument);
}

namespace {

/// A walk at 1.5 m/s, 25 fps: each foot is down for 12 frames, then swings
/// for 8, the two feet half a cycle apart. The true body moves smoothly; what
/// the camera gives is the true body shifted by noise of a few centimetres
/// (the whole body moves together, as with the No. 42 camera fit).
struct Walk {
    std::vector<Vector3d> roots, trueRoots;
    Frames frames, trueFrames;
};

Walk walk(int count, double noise, unsigned seed) {
    Walk w;
    std::mt19937 rng(seed);
    std::normal_distribution<double> n(0, noise);
    const double v = 1.5 / 25;
    const int cycle = 20;
    for (int t = 0; t < count; ++t) {
        const Vector3d root(v * t, 0, 0.95);
        std::array<FootObservation, 2> truth;
        for (int foot = 0; foot < 2; ++foot) {
            const int phase = (t + foot * cycle / 2) % cycle;
            const int stepStart = t - phase;
            FootObservation o;
            const double y = foot == 0 ? 0.1 : -0.1;
            if (phase < 12) {
                // Planted where the body was at mid-stance.
                const double x = v * (stepStart + 6) + 0.1;
                o.heel = Vector3d(x - 0.12, y, 0);
                o.toe = Vector3d(x + 0.12, y, 0);
                o.heelProb = o.toeProb = 0.95;
            } else {
                // Rolls off the toe and swings to the next plant, 20 frames on.
                const double from = v * (stepStart + 6) + 0.1, s = (phase - 11) / 9.0;
                const double x = from + 20 * v * 0.5 * (1 - std::cos(M_PI * s));
                const double lift = 0.12 * std::sin(M_PI * s);
                o.heel = Vector3d(x - 0.12, y, lift);
                o.toe = Vector3d(x + 0.12, y, lift);
            }
            truth[static_cast<std::size_t>(foot)] = o;
        }
        const Vector3d shake(n(rng), n(rng), 0);
        auto seen = truth;
        for (auto& o : seen) {
            o.heel += shake;
            o.toe += shake;
        }
        w.trueRoots.push_back(root);
        w.roots.push_back(root + shake);
        w.trueFrames.push_back(truth);
        w.frames.push_back(seen);
    }
    return w;
}

/// The largest frame-to-frame move of a fully held point, before and after.
double worstHeldSlip(const Walk& w, const std::vector<std::array<FootPhase, 2>>& phases,
                     const std::vector<Vector3d>* offset) {
    double worst = 0;
    for (std::size_t t = 1; t < w.frames.size(); ++t)
        for (int foot = 0; foot < 2; ++foot) {
            const auto& a = phases[t - 1][static_cast<std::size_t>(foot)];
            const auto& b = phases[t][static_cast<std::size_t>(foot)];
            if (a.heelWeight < 1 || b.heelWeight < 1) continue;
            Vector3d p = w.frames[t - 1][static_cast<std::size_t>(foot)].heel, q = w.frames[t][static_cast<std::size_t>(foot)].heel;
            if (offset) {
                p += (*offset)[t - 1];
                q += (*offset)[t];
            }
            worst = std::max(worst, (q - p).head<2>().norm());
        }
    return worst;
}

} // namespace

TEST(FootPlanting, PlantedFeetStopSlidingWhileTheBodyKeepsItsAverageCourse) {
    const auto w = walk(120, 0.03, 7);
    const auto phases = trackFootContact(w.frames, {});
    const auto plan = planFootAnchors(w.roots, w.frames, phases, {});
    const double before = worstHeldSlip(w, phases, nullptr), after = worstHeldSlip(w, phases, &plan.offset);
    EXPECT_GT(before, 0.03);
    EXPECT_LT(after, 0.004);
    // The corrected hips stay near where the camera put them on average,
    // and closer to the truth than the noisy evidence.
    double mean = 0, errBefore = 0, errAfter = 0;
    for (std::size_t t = 0; t < w.roots.size(); ++t) {
        mean += plan.offset[t].head<2>().norm() / w.roots.size();
        errBefore += (w.roots[t] - w.trueRoots[t]).head<2>().norm() / w.roots.size();
        errAfter += (w.roots[t] + plan.offset[t] - w.trueRoots[t]).head<2>().norm() / w.roots.size();
    }
    EXPECT_LT(mean, 0.06);
    EXPECT_LT(errAfter, errBefore);
    // Every anchor lies on the floor, and every held frame points at one.
    for (const auto& a : plan.anchors) EXPECT_DOUBLE_EQ(a.at.z(), 0.0);
    for (std::size_t t = 0; t < phases.size(); ++t)
        for (int foot = 0; foot < 2; ++foot) {
            EXPECT_EQ(phases[t][static_cast<std::size_t>(foot)].heelWeight > 0, plan.anchorOf[t][static_cast<std::size_t>(foot)][0] >= 0);
            EXPECT_EQ(phases[t][static_cast<std::size_t>(foot)].toeWeight > 0, plan.anchorOf[t][static_cast<std::size_t>(foot)][1] >= 0);
        }
}

TEST(FootPlanting, NoContactAndAStraightPathChangeNothing) {
    Frames f(10, {air(), air()});
    std::vector<Vector3d> roots;
    for (int t = 0; t < 10; ++t) roots.emplace_back(0.06 * t, 0.01 * t, 0.9);
    const auto phases = trackFootContact(f, {});
    const auto plan = planFootAnchors(roots, f, phases, {});
    EXPECT_TRUE(plan.anchors.empty());
    for (const auto& o : plan.offset) EXPECT_LT(o.norm(), 1e-9);
}

TEST(FootPlanting, SoleAboveTheFloorIsBroughtDownWithTheBody) {
    // Held 2 cm up: the body comes down 2 cm while the foot is planted.
    const auto f = leftOnly(std::vector<FootObservation>(8, down(.9, .9, 0.02)));
    const std::vector<Vector3d> roots(8, Vector3d(0, 0, 0.9));
    const auto phases = trackFootContact(f, {});
    const auto plan = planFootAnchors(roots, f, phases, {});
    EXPECT_NEAR(plan.offset[5].z(), -0.02, 0.002);
}

TEST(FootPlanting, NothingIsCarriedAcrossACut) {
    // Planted throughout, but the camera jumps 1 m at a cut: the foot gets a
    // new anchor after the cut instead of dragging the body back.
    Frames f;
    std::vector<Vector3d> roots;
    std::vector<bool> breaks;
    for (int t = 0; t < 12; ++t) {
        const double jump = t >= 6 ? 1.0 : 0.0;
        auto o = down(.9, .9);
        o.heel.x() += jump;
        o.toe.x() += jump;
        f.push_back({o, air()});
        roots.emplace_back(jump, 0, 0.9);
        breaks.push_back(t == 6);
    }
    const auto phases = trackFootContact(f, breaks);
    const auto plan = planFootAnchors(roots, f, phases, breaks);
    ASSERT_EQ(plan.anchors.size(), 4u);   // heel and toe, before and after
    for (const auto& o : plan.offset) EXPECT_LT(o.norm(), 1e-6);
    EXPECT_NEAR(plan.anchors[0].at.x() + 1.0, plan.anchors[2].at.x(), 1e-6);   // heel, before and after
}

TEST(FootPlanting, RefusesMismatchedInput) {
    const auto f = leftOnly({down(.9, .9), down(.9, .9)});
    const auto phases = trackFootContact(f, {});
    EXPECT_THROW(planFootAnchors({Vector3d::Zero()}, f, phases, {}), std::invalid_argument);
    PlantSettings s;
    s.prior = 0;
    EXPECT_THROW(planFootAnchors({Vector3d::Zero(), Vector3d::Zero()}, f, phases, {}, s), std::invalid_argument);
}

TEST(CentreOfMass, StandingBodyBalancesOnItsMidlineAtHipHeight) {
    // Kinetica's 22 joints, standing, z up, left on +y.
    std::vector<Vector3d> j(22);
    j[0] = {0, 0, 0.95};
    j[1] = {0, 0, 1.05};
    j[2] = {0, 0, 1.17};
    j[3] = {0, 0, 1.29};
    j[4] = {0, 0, 1.45};
    j[5] = {0, 0, 1.55};
    for (int s : {1, -1}) {
        const int base = s > 0 ? 6 : 10, leg = s > 0 ? 14 : 18;
        j[base] = {0, s * 0.05, 1.41};
        j[base + 1] = {0, s * 0.18, 1.41};
        j[base + 2] = {0, s * 0.2, 1.11};
        j[base + 3] = {0, s * 0.21, 0.84};
        j[leg] = {0, s * 0.1, 0.95};
        j[leg + 1] = {0, s * 0.1, 0.5};
        j[leg + 2] = {0, s * 0.1, 0.08};
        j[leg + 3] = {0.12, s * 0.1, 0.02};
    }
    const Vector3d c = centreOfMass(j, {0, 0, 1.75}, {0, 0.22, 0.66}, {0, -0.22, 0.66}, {0.2, 0.1, 0.0}, {0.2, -0.1, 0.0});
    EXPECT_NEAR(c.y(), 0.0, 1e-12);
    EXPECT_GT(c.z(), 0.9);   // about 55-57 % of standing height
    EXPECT_LT(c.z(), 1.05);
    EXPECT_THROW(centreOfMass({}, {}, {}, {}, {}, {}), std::invalid_argument);
}

TEST(CentreOfMass, DistanceOutsideTheSupport) {
    const std::vector<Vector3d> square{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
    EXPECT_DOUBLE_EQ(*outsideSupport({0.5, 0.5, 3}, square), 0.0);
    EXPECT_NEAR(*outsideSupport({2, 0.5, 0}, square), 1.0, 1e-12);
    EXPECT_NEAR(*outsideSupport({0.5, 2, 0}, {{0, 0, 0}, {1, 0, 0}}), std::hypot(0.0, 2.0), 1e-12);
    EXPECT_NEAR(*outsideSupport({3, 4, 0}, {{0, 0, 0}}), 5.0, 1e-12);
    EXPECT_FALSE(outsideSupport({0, 0, 0}, {}).has_value());
}
