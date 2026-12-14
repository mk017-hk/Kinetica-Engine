#include "HyperMotion/pitch/PitchModel.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace hm::pitch {

namespace {
constexpr float kPi = 3.14159265358979323846f;

// Law 1 permits a range of pitch sizes. Anything outside it is almost certainly
// a units mistake (feet, yards, centimetres) rather than a real pitch.
constexpr float kMinLength = 90.0f;
constexpr float kMaxLength = 120.0f;
constexpr float kMinWidth = 45.0f;
constexpr float kMaxWidth = 90.0f;
} // namespace

// ---------------------------------------------------------------------------
// PitchDimensions
// ---------------------------------------------------------------------------

std::string PitchDimensions::validationError() const {
    std::ostringstream os;

    if (!(length > 0.0f) || !(width > 0.0f)) {
        os << "length and width must be positive (got " << length << " x " << width << " m)";
        return os.str();
    }
    if (length < kMinLength || length > kMaxLength) {
        os << "length " << length << " m is outside the " << kMinLength << "-" << kMaxLength
           << " m that Law 1 permits; check the units";
        return os.str();
    }
    if (width < kMinWidth || width > kMaxWidth) {
        os << "width " << width << " m is outside the " << kMinWidth << "-" << kMaxWidth
           << " m that Law 1 permits; check the units";
        return os.str();
    }
    if (!(goalWidth > 0.0f) || !(goalHeight > 0.0f)) {
        os << "goal must have positive width and height";
        return os.str();
    }
    if (goalWidth >= width) {
        os << "goal width " << goalWidth << " m does not fit inside a " << width << " m goal line";
        return os.str();
    }
    if (!(goalAreaDepth > 0.0f) || !(penaltyAreaDepth > goalAreaDepth)) {
        os << "penalty area must be deeper than the goal area and both must be positive";
        return os.str();
    }
    // Both boxes have to fit between the goal line and the halfway line, and
    // between the touchlines.
    if (2.0f * penaltyAreaDepth >= length) {
        os << "the two penalty areas (" << penaltyAreaDepth << " m each) do not fit in a "
           << length << " m pitch";
        return os.str();
    }
    if (penaltyAreaWidth() > width) {
        os << "penalty area is " << penaltyAreaWidth() << " m wide, which does not fit inside a "
           << width << " m goal line";
        return os.str();
    }
    if (!(penaltySpotDistance > 0.0f) || penaltySpotDistance >= penaltyAreaDepth) {
        os << "penalty mark must lie between the goal line and the penalty area line";
        return os.str();
    }
    if (!(centreCircleRadius > 0.0f) || 2.0f * centreCircleRadius >= length) {
        os << "centre circle radius " << centreCircleRadius << " m does not fit in a " << length
           << " m pitch";
        return os.str();
    }
    if (centreCircleRadius > halfWidth()) {
        os << "centre circle radius " << centreCircleRadius
           << " m is wider than half the pitch width";
        return os.str();
    }
    // The centre circle must not reach into a penalty area, or the "is this
    // point in the circle" tests a calibrator does stop being meaningful.
    if (halfLength() - penaltyAreaDepth <= centreCircleRadius) {
        os << "penalty areas and the centre circle overlap";
        return os.str();
    }
    if (!(cornerArcRadius > 0.0f) || cornerArcRadius >= halfWidth()) {
        os << "corner arc radius " << cornerArcRadius << " m is not plausible";
        return os.str();
    }
    return {};
}

bool PitchDimensions::isValid() const {
    return validationError().empty();
}

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

namespace {
// Kept in the same order as the enum; the static_assert below holds them together.
const char* const kLandmarkNames[] = {
    "CornerLeftBottom",
    "CornerLeftTop",
    "CornerRightBottom",
    "CornerRightTop",
    "HalfwayBottom",
    "HalfwayTop",
    "CentreMark",
    "CentreCircleBottom",
    "CentreCircleTop",
    "LeftPenaltyAreaGoalLineBottom",
    "LeftPenaltyAreaGoalLineTop",
    "LeftPenaltyAreaCornerBottom",
    "LeftPenaltyAreaCornerTop",
    "LeftGoalAreaGoalLineBottom",
    "LeftGoalAreaGoalLineTop",
    "LeftGoalAreaCornerBottom",
    "LeftGoalAreaCornerTop",
    "LeftPenaltySpot",
    "LeftPenaltyArcBottom",
    "LeftPenaltyArcTop",
    "LeftGoalPostBottom",
    "LeftGoalPostTop",
    "RightPenaltyAreaGoalLineBottom",
    "RightPenaltyAreaGoalLineTop",
    "RightPenaltyAreaCornerBottom",
    "RightPenaltyAreaCornerTop",
    "RightGoalAreaGoalLineBottom",
    "RightGoalAreaGoalLineTop",
    "RightGoalAreaCornerBottom",
    "RightGoalAreaCornerTop",
    "RightPenaltySpot",
    "RightPenaltyArcBottom",
    "RightPenaltyArcTop",
    "RightGoalPostBottom",
    "RightGoalPostTop",
};

static_assert(sizeof(kLandmarkNames) / sizeof(kLandmarkNames[0]) == PITCH_LANDMARK_COUNT,
              "kLandmarkNames must list every PitchLandmark exactly once");

const char* const kLineClassNames[] = {
    "GoalLine", "Touchline", "HalfwayLine", "PenaltyAreaLine", "GoalAreaLine",
};

static_assert(sizeof(kLineClassNames) / sizeof(kLineClassNames[0]) ==
                  static_cast<int>(PitchLineClass::Count),
              "kLineClassNames must list every PitchLineClass exactly once");
} // namespace

const char* toString(PitchLandmark landmark) {
    const int i = static_cast<int>(landmark);
    if (i < 0 || i >= PITCH_LANDMARK_COUNT) return "Unknown";
    return kLandmarkNames[i];
}

PitchLandmark landmarkFromString(const std::string& name) {
    for (int i = 0; i < PITCH_LANDMARK_COUNT; ++i) {
        if (name == kLandmarkNames[i]) return static_cast<PitchLandmark>(i);
    }
    return PitchLandmark::Count;
}

const char* toString(PitchLineClass cls) {
    const int i = static_cast<int>(cls);
    if (i < 0 || i >= static_cast<int>(PitchLineClass::Count)) return "Unknown";
    return kLineClassNames[i];
}

// ---------------------------------------------------------------------------
// PitchArc
// ---------------------------------------------------------------------------

Vec2 PitchArc::at(float t) const {
    const float angle = startAngle + (endAngle - startAngle) * t;
    return {centre.x + radius * std::cos(angle), centre.y + radius * std::sin(angle)};
}

// ---------------------------------------------------------------------------
// PitchModel
// ---------------------------------------------------------------------------

PitchModel::PitchModel(const PitchDimensions& dims) : dims_(dims) {
    buildLandmarks();
    buildSegments();
    buildArcs();
}

void PitchModel::buildLandmarks() {
    const float hx = dims_.halfLength();   // +/- 52.5 on a standard pitch
    const float hy = dims_.halfWidth();    // +/- 34
    const float hGoal = dims_.goalWidth * 0.5f;          // 3.66
    const float hPen = dims_.penaltyAreaWidth() * 0.5f;  // 20.16
    const float hGoalArea = dims_.goalAreaWidth() * 0.5f;// 9.16

    auto set = [this](PitchLandmark id, float x, float y) {
        landmarks_[static_cast<int>(id)] = Vec2{x, y};
    };

    set(PitchLandmark::CornerLeftBottom, -hx, -hy);
    set(PitchLandmark::CornerLeftTop, -hx, hy);
    set(PitchLandmark::CornerRightBottom, hx, -hy);
    set(PitchLandmark::CornerRightTop, hx, hy);

    set(PitchLandmark::HalfwayBottom, 0.0f, -hy);
    set(PitchLandmark::HalfwayTop, 0.0f, hy);

    set(PitchLandmark::CentreMark, 0.0f, 0.0f);
    set(PitchLandmark::CentreCircleBottom, 0.0f, -dims_.centreCircleRadius);
    set(PitchLandmark::CentreCircleTop, 0.0f, dims_.centreCircleRadius);

    // --- Left half (-X) ---
    const float leftGoalLineX = -hx;
    const float leftPenX = -hx + dims_.penaltyAreaDepth;
    const float leftGoalAreaX = -hx + dims_.goalAreaDepth;
    const float leftSpotX = -hx + dims_.penaltySpotDistance;

    set(PitchLandmark::LeftPenaltyAreaGoalLineBottom, leftGoalLineX, -hPen);
    set(PitchLandmark::LeftPenaltyAreaGoalLineTop, leftGoalLineX, hPen);
    set(PitchLandmark::LeftPenaltyAreaCornerBottom, leftPenX, -hPen);
    set(PitchLandmark::LeftPenaltyAreaCornerTop, leftPenX, hPen);

    set(PitchLandmark::LeftGoalAreaGoalLineBottom, leftGoalLineX, -hGoalArea);
    set(PitchLandmark::LeftGoalAreaGoalLineTop, leftGoalLineX, hGoalArea);
    set(PitchLandmark::LeftGoalAreaCornerBottom, leftGoalAreaX, -hGoalArea);
    set(PitchLandmark::LeftGoalAreaCornerTop, leftGoalAreaX, hGoalArea);

    set(PitchLandmark::LeftPenaltySpot, leftSpotX, 0.0f);

    // The penalty arc is centred on the penalty mark with radius 9.15 m. It
    // crosses the penalty area line (x = leftPenX) at
    //     dy = sqrt(r^2 - (penaltyAreaDepth - penaltySpotDistance)^2)
    // which is +/- 7.312 m on a standard pitch (r = 9.15, dx = 5.5).
    const float arcDx = dims_.penaltyAreaDepth - dims_.penaltySpotDistance;
    const float arcDySq = dims_.centreCircleRadius * dims_.centreCircleRadius - arcDx * arcDx;
    const float arcDy = arcDySq > 0.0f ? std::sqrt(arcDySq) : 0.0f;
    set(PitchLandmark::LeftPenaltyArcBottom, leftPenX, -arcDy);
    set(PitchLandmark::LeftPenaltyArcTop, leftPenX, arcDy);

    set(PitchLandmark::LeftGoalPostBottom, leftGoalLineX, -hGoal);
    set(PitchLandmark::LeftGoalPostTop, leftGoalLineX, hGoal);

    // --- Right half (+X): mirror of the left in X ---
    const float rightGoalLineX = hx;
    const float rightPenX = hx - dims_.penaltyAreaDepth;
    const float rightGoalAreaX = hx - dims_.goalAreaDepth;
    const float rightSpotX = hx - dims_.penaltySpotDistance;

    set(PitchLandmark::RightPenaltyAreaGoalLineBottom, rightGoalLineX, -hPen);
    set(PitchLandmark::RightPenaltyAreaGoalLineTop, rightGoalLineX, hPen);
    set(PitchLandmark::RightPenaltyAreaCornerBottom, rightPenX, -hPen);
    set(PitchLandmark::RightPenaltyAreaCornerTop, rightPenX, hPen);

    set(PitchLandmark::RightGoalAreaGoalLineBottom, rightGoalLineX, -hGoalArea);
    set(PitchLandmark::RightGoalAreaGoalLineTop, rightGoalLineX, hGoalArea);
    set(PitchLandmark::RightGoalAreaCornerBottom, rightGoalAreaX, -hGoalArea);
    set(PitchLandmark::RightGoalAreaCornerTop, rightGoalAreaX, hGoalArea);

    set(PitchLandmark::RightPenaltySpot, rightSpotX, 0.0f);
    set(PitchLandmark::RightPenaltyArcBottom, rightPenX, -arcDy);
    set(PitchLandmark::RightPenaltyArcTop, rightPenX, arcDy);

    set(PitchLandmark::RightGoalPostBottom, rightGoalLineX, -hGoal);
    set(PitchLandmark::RightGoalPostTop, rightGoalLineX, hGoal);
}

void PitchModel::buildSegments() {
    segments_.clear();
    segments_.reserve(18);

    auto add = [this](PitchLandmark a, PitchLandmark b, PitchLineClass cls) {
        segments_.push_back(PitchSegment{landmark(a), landmark(b), cls});
    };

    // Boundary.
    add(PitchLandmark::CornerLeftBottom, PitchLandmark::CornerLeftTop,
        PitchLineClass::GoalLine);
    add(PitchLandmark::CornerRightBottom, PitchLandmark::CornerRightTop,
        PitchLineClass::GoalLine);
    add(PitchLandmark::CornerLeftBottom, PitchLandmark::CornerRightBottom,
        PitchLineClass::Touchline);
    add(PitchLandmark::CornerLeftTop, PitchLandmark::CornerRightTop,
        PitchLineClass::Touchline);

    // Halfway line.
    add(PitchLandmark::HalfwayBottom, PitchLandmark::HalfwayTop,
        PitchLineClass::HalfwayLine);

    // Penalty areas: two lines out from the goal line plus the front line.
    add(PitchLandmark::LeftPenaltyAreaGoalLineBottom, PitchLandmark::LeftPenaltyAreaCornerBottom,
        PitchLineClass::PenaltyAreaLine);
    add(PitchLandmark::LeftPenaltyAreaGoalLineTop, PitchLandmark::LeftPenaltyAreaCornerTop,
        PitchLineClass::PenaltyAreaLine);
    add(PitchLandmark::LeftPenaltyAreaCornerBottom, PitchLandmark::LeftPenaltyAreaCornerTop,
        PitchLineClass::PenaltyAreaLine);

    add(PitchLandmark::RightPenaltyAreaGoalLineBottom, PitchLandmark::RightPenaltyAreaCornerBottom,
        PitchLineClass::PenaltyAreaLine);
    add(PitchLandmark::RightPenaltyAreaGoalLineTop, PitchLandmark::RightPenaltyAreaCornerTop,
        PitchLineClass::PenaltyAreaLine);
    add(PitchLandmark::RightPenaltyAreaCornerBottom, PitchLandmark::RightPenaltyAreaCornerTop,
        PitchLineClass::PenaltyAreaLine);

    // Goal areas.
    add(PitchLandmark::LeftGoalAreaGoalLineBottom, PitchLandmark::LeftGoalAreaCornerBottom,
        PitchLineClass::GoalAreaLine);
    add(PitchLandmark::LeftGoalAreaGoalLineTop, PitchLandmark::LeftGoalAreaCornerTop,
        PitchLineClass::GoalAreaLine);
    add(PitchLandmark::LeftGoalAreaCornerBottom, PitchLandmark::LeftGoalAreaCornerTop,
        PitchLineClass::GoalAreaLine);

    add(PitchLandmark::RightGoalAreaGoalLineBottom, PitchLandmark::RightGoalAreaCornerBottom,
        PitchLineClass::GoalAreaLine);
    add(PitchLandmark::RightGoalAreaGoalLineTop, PitchLandmark::RightGoalAreaCornerTop,
        PitchLineClass::GoalAreaLine);
    add(PitchLandmark::RightGoalAreaCornerBottom, PitchLandmark::RightGoalAreaCornerTop,
        PitchLineClass::GoalAreaLine);
}

void PitchModel::buildArcs() {
    arcs_.clear();
    arcs_.reserve(7);

    // Centre circle: a full circle on the centre mark.
    arcs_.push_back(PitchArc{Vec2{0.0f, 0.0f}, dims_.centreCircleRadius, 0.0f, 2.0f * kPi});

    // Penalty arcs: only the part of the 9.15 m circle that lies outside the
    // penalty area is painted. For the left arc that is the part with
    // x > penalty area line, i.e. angles within +/- acos(dx/r) of 0.
    const float dx = dims_.penaltyAreaDepth - dims_.penaltySpotDistance;
    const float ratio = std::clamp(dx / dims_.centreCircleRadius, -1.0f, 1.0f);
    const float half = std::acos(ratio);   // 0.927 rad = 53.1 deg on a standard pitch

    arcs_.push_back(PitchArc{landmark(PitchLandmark::LeftPenaltySpot),
                             dims_.centreCircleRadius, -half, half});
    arcs_.push_back(PitchArc{landmark(PitchLandmark::RightPenaltySpot),
                             dims_.centreCircleRadius, kPi - half, kPi + half});

    // Corner arcs: a quarter circle sweeping into the pitch from each corner.
    const float hx = dims_.halfLength();
    const float hy = dims_.halfWidth();
    const float r = dims_.cornerArcRadius;
    arcs_.push_back(PitchArc{Vec2{-hx, -hy}, r, 0.0f, kPi * 0.5f});
    arcs_.push_back(PitchArc{Vec2{-hx, hy}, r, -kPi * 0.5f, 0.0f});
    arcs_.push_back(PitchArc{Vec2{hx, -hy}, r, kPi * 0.5f, kPi});
    arcs_.push_back(PitchArc{Vec2{hx, hy}, r, kPi, kPi * 1.5f});
}

Vec2 PitchModel::landmark(PitchLandmark id) const {
    const int i = static_cast<int>(id);
    if (i < 0 || i >= PITCH_LANDMARK_COUNT) return {};
    return landmarks_[i];
}

std::vector<Vec2> PitchModel::sampleMarkings(float spacingMetres) const {
    std::vector<Vec2> out;
    if (!(spacingMetres > 0.0f)) return out;

    // Rough reserve: total painted length is about 700 m on a standard pitch.
    out.reserve(static_cast<size_t>(800.0f / spacingMetres) + 64);

    for (const auto& seg : segments_) {
        const float len = seg.length();
        const int steps = std::max(1, static_cast<int>(std::ceil(len / spacingMetres)));
        for (int i = 0; i <= steps; ++i) {
            out.push_back(seg.at(static_cast<float>(i) / static_cast<float>(steps)));
        }
    }
    for (const auto& arc : arcs_) {
        const float len = std::abs(arc.sweep()) * arc.radius;
        const int steps = std::max(1, static_cast<int>(std::ceil(len / spacingMetres)));
        for (int i = 0; i <= steps; ++i) {
            out.push_back(arc.at(static_cast<float>(i) / static_cast<float>(steps)));
        }
    }
    return out;
}

bool PitchModel::containsPoint(const Vec2& p, float marginMetres) const {
    const float hx = dims_.halfLength() + marginMetres;
    const float hy = dims_.halfWidth() + marginMetres;
    return p.x >= -hx && p.x <= hx && p.y >= -hy && p.y <= hy;
}

std::array<Vec2, 4> PitchModel::outline() const {
    return {landmark(PitchLandmark::CornerLeftBottom),
            landmark(PitchLandmark::CornerRightBottom),
            landmark(PitchLandmark::CornerRightTop),
            landmark(PitchLandmark::CornerLeftTop)};
}

} // namespace hm::pitch
