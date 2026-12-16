#include <gtest/gtest.h>

#include "Kinetica/motion/Grounding.h"

#include <cmath>

using hm::motion::groundBody;

namespace {
std::vector<double> clock(std::size_t n, double fps = 30) {
    std::vector<double> t(n);
    for (std::size_t i = 0; i < n; ++i) t[i] = i / fps;
    return t;
}
} // namespace

TEST(Grounding, LeavesAPlayerOnTheFloorAlone) {
    const std::vector<double> lowest(40, 0.02);
    const auto g = groundBody(clock(40), lowest, std::vector<bool>(40, true));
    EXPECT_NEAR(g.floor, 0.02, 1e-12);
    for (double s : g.shift) EXPECT_EQ(s, 0.0);
    EXPECT_TRUE(g.rejected.empty());
}

TEST(Grounding, KeepsARealJumpWithinItsArc) {
    // A 0.3 s jump at 30 fps peaking 10 cm up (the most such a flight allows
    // is g*T^2/8 = 11 cm): kept as it is.
    const auto times = clock(30);
    std::vector<double> lowest(30, 0.0);
    std::vector<bool> on(30, true);
    for (std::size_t k = 10; k < 18; ++k) {
        const double tau = times[k] - times[9], T = times[18] - times[9];
        lowest[k] = 0.9 * 9.81 * tau * (T - tau) / 2;
        on[k] = false;
    }
    const auto g = groundBody(times, lowest, on);
    for (double s : g.shift) EXPECT_EQ(s, 0.0);
    EXPECT_TRUE(g.rejected.empty());
}

TEST(Grounding, PullsDownAShortSpellThatRisesTooHigh) {
    // 0.2 s off the ground but 50 cm up: only the arc (a few cm) is kept.
    const auto times = clock(20);
    std::vector<double> lowest(20, 0.0);
    std::vector<bool> on(20, true);
    for (std::size_t k = 8; k < 13; ++k) {
        lowest[k] = 0.5;
        on[k] = false;
    }
    const auto g = groundBody(times, lowest, on);
    const double T = times[13] - times[7], tau = times[10] - times[7];
    EXPECT_NEAR(lowest[10] + g.shift[10], 0.03 + 9.81 * tau * (T - tau) / 2, 1e-9);
    EXPECT_LT(lowest[10] + g.shift[10], 0.1);
    EXPECT_TRUE(g.rejected.empty());
}

TEST(Grounding, PutsAnImpossibleFlightBackOnTheFloor) {
    // Half a second a metre up while running (GEM-X on a fast pan).
    const auto times = clock(40);
    std::vector<double> lowest(40, 0.01);
    std::vector<bool> on(40, true);
    for (std::size_t k = 10; k < 25; ++k) {
        lowest[k] = 1.0;
        on[k] = false;
    }
    const auto g = groundBody(times, lowest, on);
    ASSERT_EQ(g.rejected.size(), 1u);
    EXPECT_EQ(g.rejected[0].first, 10u);
    EXPECT_EQ(g.rejected[0].second, 24u);
    for (std::size_t k = 10; k < 25; ++k) EXPECT_NEAR(lowest[k] + g.shift[k], 0.01 + 0.03, 1e-12);
    EXPECT_EQ(g.shift[9], 0.0);
    EXPECT_EQ(g.shift[25], 0.0);
}

TEST(Grounding, UsesUnevenTimestampsAndClipEnds) {
    const std::vector<double> times{0.0, 0.03, 0.07, 0.1, 0.5, 0.52};
    const std::vector<double> lowest{0.8, 0.0, 0.0, 0.0, 0.0, 0.9};
    const auto g = groundBody(times, lowest, std::vector<bool>{false, true, true, true, true, false});
    EXPECT_LT(lowest[0] + g.shift[0], 0.05);
    EXPECT_LT(lowest[5] + g.shift[5], 0.05);
}

TEST(Grounding, RefusesBadInput) {
    EXPECT_THROW(groundBody({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(groundBody({0.0, 0.0}, {0.0, 0.0}, {true, true}), std::invalid_argument);
    EXPECT_THROW(groundBody({0.0, 0.1}, {0.0, NAN}, {true, true}), std::invalid_argument);
    EXPECT_THROW(groundBody({0.0, 0.1}, {0.0}, {true, true}), std::invalid_argument);
}
