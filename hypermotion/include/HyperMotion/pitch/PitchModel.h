#pragma once

#include "HyperMotion/core/Types.h"

#include <array>
#include <string>
#include <vector>

namespace hm::pitch {

// ---------------------------------------------------------------------------
// Pitch coordinate system
// ---------------------------------------------------------------------------
//
// All pitch geometry is expressed in METRES on the ground plane, right-handed:
//
//     +X  runs along the length of the pitch  (goal to goal)
//     +Y  runs across the width               (touchline to touchline)
//     +Z  is up out of the grass              (not used by this header; the
//                                              pitch surface is the Z = 0 plane)
//
// The origin is the centre mark, so a standard pitch spans
// X in [-52.5, +52.5] and Y in [-34, +34].
//
// Naming: "Left" is the -X half (and the goal defended there), "Right" is +X.
// "Bottom" is the -Y touchline, "Top" is the +Y touchline. These are labels for
// the model's own frame, not a claim about where anything is on screen.
// ---------------------------------------------------------------------------

/// Pitch dimensions in metres. Defaults are the standard competition sizes
/// from the IFAB Laws of the Game (Law 1), which Premier League and most
/// professional pitches use. Everything except `length` and `width` is fixed
/// by the Laws and is the same on every pitch.
struct PitchDimensions {
    float length = 105.0f;             ///< Touchline length. Law 1: 90-120 m.
    float width = 68.0f;               ///< Goal line length. Law 1: 45-90 m.

    float goalWidth = 7.32f;           ///< Inside of post to inside of post (8 yd).
    float goalHeight = 2.44f;          ///< Ground to underside of crossbar (8 ft).

    float goalAreaDepth = 5.5f;        ///< "6-yard box" depth from the goal line.
    float penaltyAreaDepth = 16.5f;    ///< "18-yard box" depth from the goal line.

    float penaltySpotDistance = 11.0f; ///< Penalty mark, from the goal line (12 yd).
    float centreCircleRadius = 9.15f;  ///< Also the penalty arc radius (10 yd).
    float cornerArcRadius = 1.0f;      ///< Corner arc (1 yd).

    /// Goal area width: the goal plus 5.5 m beyond each post = 18.32 m.
    float goalAreaWidth() const { return goalWidth + 2.0f * goalAreaDepth; }
    /// Penalty area width: the goal plus 16.5 m beyond each post = 40.32 m.
    float penaltyAreaWidth() const { return goalWidth + 2.0f * penaltyAreaDepth; }

    float halfLength() const { return length * 0.5f; }
    float halfWidth() const { return width * 0.5f; }

    /// True when the dimensions describe a pitch that could physically exist:
    /// positive, within the ranges Law 1 permits, and with the boxes fitting
    /// inside the playing area.
    bool isValid() const;

    /// Human-readable reason why isValid() is false, or an empty string.
    std::string validationError() const;
};

// ---------------------------------------------------------------------------
// Landmarks
// ---------------------------------------------------------------------------

/// Points on the pitch whose metric position is fixed by the Laws, and which a
/// calibrator can put into correspondence with points found in an image.
///
/// These are the line *intersections* and marks — the features that survive
/// perspective projection as identifiable points.
enum class PitchLandmark : int {
    // Pitch corners (goal line x touchline).
    CornerLeftBottom = 0,
    CornerLeftTop,
    CornerRightBottom,
    CornerRightTop,

    // Halfway line x touchline.
    HalfwayBottom,
    HalfwayTop,

    // Centre mark, and where the centre circle crosses the halfway line.
    CentreMark,
    CentreCircleBottom,
    CentreCircleTop,

    // Left penalty area (18-yard box).
    LeftPenaltyAreaGoalLineBottom,   ///< box meets the goal line, -Y side
    LeftPenaltyAreaGoalLineTop,
    LeftPenaltyAreaCornerBottom,     ///< box corner 16.5 m out, -Y side
    LeftPenaltyAreaCornerTop,

    // Left goal area (6-yard box).
    LeftGoalAreaGoalLineBottom,
    LeftGoalAreaGoalLineTop,
    LeftGoalAreaCornerBottom,
    LeftGoalAreaCornerTop,

    // Left penalty mark, and where the penalty arc meets the penalty area line.
    LeftPenaltySpot,
    LeftPenaltyArcBottom,
    LeftPenaltyArcTop,

    // Base of the left goalposts.
    LeftGoalPostBottom,
    LeftGoalPostTop,

    // Right penalty area.
    RightPenaltyAreaGoalLineBottom,
    RightPenaltyAreaGoalLineTop,
    RightPenaltyAreaCornerBottom,
    RightPenaltyAreaCornerTop,

    // Right goal area.
    RightGoalAreaGoalLineBottom,
    RightGoalAreaGoalLineTop,
    RightGoalAreaCornerBottom,
    RightGoalAreaCornerTop,

    // Right penalty mark and arc.
    RightPenaltySpot,
    RightPenaltyArcBottom,
    RightPenaltyArcTop,

    // Base of the right goalposts.
    RightGoalPostBottom,
    RightGoalPostTop,

    Count
};

constexpr int PITCH_LANDMARK_COUNT = static_cast<int>(PitchLandmark::Count);

/// Stable short name, e.g. "CornerLeftBottom". Useful for config files and for
/// labelling hand-clicked correspondences.
const char* toString(PitchLandmark landmark);

/// Inverse of toString(). Returns PitchLandmark::Count when the name is unknown.
PitchLandmark landmarkFromString(const std::string& name);

// ---------------------------------------------------------------------------
// Line and arc primitives
// ---------------------------------------------------------------------------

/// Which marking a segment belongs to. Line *class* matters for registration:
/// a detected segment can usually be classified long before it is known which
/// specific line it is.
enum class PitchLineClass : int {
    GoalLine = 0,       ///< The two 68 m lines the goals stand on.
    Touchline,          ///< The two 105 m side lines.
    HalfwayLine,
    PenaltyAreaLine,    ///< Any of the 6 segments bounding an 18-yard box.
    GoalAreaLine,       ///< Any of the 6 segments bounding a 6-yard box.
    Count
};

const char* toString(PitchLineClass cls);

/// A straight painted marking, as a segment between two points in metres.
struct PitchSegment {
    Vec2 a;
    Vec2 b;
    PitchLineClass lineClass = PitchLineClass::Touchline;

    float length() const { return (b - a).length(); }
    Vec2 midpoint() const { return (a + b) * 0.5f; }
    /// Point at parameter t in [0,1] along the segment.
    Vec2 at(float t) const { return a + (b - a) * t; }
};

/// A painted arc, as a centre, radius and angular span in radians measured from
/// +X towards +Y. A full circle has endAngle - startAngle == 2*pi.
struct PitchArc {
    Vec2 centre;
    float radius = 0.0f;
    float startAngle = 0.0f;
    float endAngle = 0.0f;

    float sweep() const { return endAngle - startAngle; }
    /// Point at parameter t in [0,1] along the arc.
    Vec2 at(float t) const;
};

// ---------------------------------------------------------------------------
// PitchModel
// ---------------------------------------------------------------------------

/// The painted markings of a football pitch, in metres, as data.
///
/// This class holds no image, no camera and no state beyond the dimensions it
/// was built from. It is the fixed half of the calibration problem: the thing
/// an image is registered *to*.
class PitchModel {
public:
    explicit PitchModel(const PitchDimensions& dims = {});

    const PitchDimensions& dimensions() const { return dims_; }

    /// Metric position of a landmark. Asserts on PitchLandmark::Count.
    Vec2 landmark(PitchLandmark id) const;

    /// All landmarks, indexed by static_cast<int>(PitchLandmark).
    const std::array<Vec2, PITCH_LANDMARK_COUNT>& landmarks() const { return landmarks_; }

    /// Every straight marking on the pitch.
    const std::vector<PitchSegment>& segments() const { return segments_; }

    /// Every curved marking: centre circle, two penalty arcs, four corner arcs.
    const std::vector<PitchArc>& arcs() const { return arcs_; }

    /// Dense sample of all markings, roughly `spacingMetres` apart. This is the
    /// point set a calibrator reprojects into the image to score a candidate
    /// camera against a detected line mask.
    std::vector<Vec2> sampleMarkings(float spacingMetres = 0.5f) const;

    /// True when p is inside the playing area, allowing `marginMetres` of slack
    /// outside the touchlines and goal lines.
    bool containsPoint(const Vec2& p, float marginMetres = 0.0f) const;

    /// The four corners of the playing area, anticlockwise from (-X, -Y).
    std::array<Vec2, 4> outline() const;

private:
    PitchDimensions dims_;
    std::array<Vec2, PITCH_LANDMARK_COUNT> landmarks_{};
    std::vector<PitchSegment> segments_;
    std::vector<PitchArc> arcs_;

    void buildLandmarks();
    void buildSegments();
    void buildArcs();
};

} // namespace hm::pitch
