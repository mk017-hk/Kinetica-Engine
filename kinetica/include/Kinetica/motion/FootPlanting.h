#pragma once

// Foot contact and planting for native playback (C6).
//
// trackFootContact decides, foot by foot and frame by frame, whether the boot
// is in the air, landing, flat on the grass, pivoting on its toe or lifting
// off. It fuses GEM-X's contact probabilities (ankle = heel, foot = toe) with
// the height of the boot's sole above the floor and with how fast the boot
// swings relative to the pelvis. That speed comes from the pose alone, so
// camera noise does not reach it; it unlocks a kicking foot. Entering and
// leaving contact use different thresholds (hysteresis), so a probability
// that wobbles around one value does not make the foot flicker.
//
// planFootAnchors then moves the whole body (one offset per frame, added to
// the root) so each planted point stays where it landed. Each contact gets
// one fixed anchor per point; the anchors and offsets are solved together by
// linear least squares over the whole shot, with weights that fade in and out
// at landing and lift-off. When neither foot is down the corrected hips
// follow a smooth path instead. A weak pull keeps the offset near zero, so
// the body stays where the camera evidence puts it on average. Nothing is
// carried across a cut or a gap.
//
// The offsets are the "root change"; they are returned for logging. The legs
// are then solved through the C5 BodySolver with the anchors as point targets.

#include <Eigen/Core>

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace hm::motion {

enum class FootState { Airborne, Landing, Stance, ToePivot, Release };
const char* toString(FootState state);

/// One foot in one frame. Positions in the solver's world axes: metres, z up.
struct FootObservation {
    Eigen::Vector3d heel = Eigen::Vector3d::Zero();   ///< back of the sole
    Eigen::Vector3d toe = Eigen::Vector3d::Zero();    ///< front of the sole
    double heelProb = 0;    ///< GEM-X's ankle contact probability
    double toeProb = 0;     ///< GEM-X's foot contact probability
    double floor = 0;       ///< height of the grass under the player
    double swingSpeed = 0;  ///< sole speed relative to the pelvis, m/s
};

struct ContactSettings {
    double onProb = 0.6;          ///< enter contact at or above this probability
    double offProb = 0.35;        ///< leave contact below this probability
    double heelProb = 0.35;       ///< the heel counts as down at or above this
    double maxHeight = 0.10;      ///< metres: no contact starts, and no lift-off toe is held, with the sole higher
    double releaseHeight = 0.15;  ///< metres: contact ends when the sole rises past this
    double unlockSpeed = 10.0;    ///< m/s relative to the pelvis: a swing, not a plant
    int fadeInFrames = 0;         ///< frames to fade a plant in; a boot stops when it lands, and a
                                  ///< sprint's contact lasts only 3-4 frames at 25 fps
    int fadeFrames = 2;           ///< frames to fade a plant out (release)
};

/// What one foot does in one frame and how firmly each point is held (0-1).
struct FootPhase {
    FootState state = FootState::Airborne;
    double heelWeight = 0, toeWeight = 0;
    std::string why;   ///< why the state changed, on the frame it changed
};

/// frames[t][0] is the left foot, [1] the right. breaks[t] true when frame t
/// starts a new shot (a cut, or a gap before it); breaks may be empty.
/// Throws std::invalid_argument on non-finite input or mismatched sizes.
std::vector<std::array<FootPhase, 2>> trackFootContact(const std::vector<std::array<FootObservation, 2>>& frames,
                                                       const std::vector<bool>& breaks,
                                                       const ContactSettings& settings = {});

struct PlantSettings {
    double prior = 0.02;          ///< pull of the horizontal offset towards zero
    double verticalPrior = 0.02;  ///< pull of the vertical offset towards zero
    double flight = 1.0;          ///< smoothness of the hips' horizontal path while no foot is down
    double accel = 0.002;         ///< smoothness of the horizontal offset (only enough to settle transitions)
    double verticalAccel = 0.2;   ///< smoothness of the vertical offset, so height changes ease in and out
    double fading = 0.01;         ///< weight of a point fading in or out, relative to a held one
    /// A point fading in or out is let go once the moved body leaves it
    /// further than this from its anchor: pulling a lifting toe back would
    /// only twist the foot.
    double fadeReach = 0.03;
    /// true: planted points sit on the floor (a calibrated pitch). false:
    /// each anchor keeps the height it landed at (body-only clips, whose
    /// floor is only an estimate).
    bool anchorToFloor = true;
};

/// One planted point over one contact.
struct Anchor {
    int foot = 0;            ///< 0 left, 1 right
    bool heel = false;       ///< heel point, else toe point
    int first = 0, last = 0; ///< frames held (inclusive)
    Eigen::Vector3d at = Eigen::Vector3d::Zero();
};

struct FootPlan {
    std::vector<Eigen::Vector3d> offset;   ///< per frame, added to the root
    std::vector<Anchor> anchors;
    /// Per frame and foot: index into anchors for the heel and toe points, or -1.
    std::vector<std::array<std::array<int, 2>, 2>> anchorOf;
    /// Per frame and foot: how strongly to hold the heel and toe points, the
    /// phases' weights less any fading point beyond fadeReach (then 0, with
    /// anchorOf -1).
    std::vector<std::array<std::array<double, 2>, 2>> weight;
};

/// Only fully held points (weight 1) move the body; fading points mostly just
/// place their anchor. roots[t]: where the hips are before planting; frames and phases as from
/// trackFootContact, with the markers placed from those roots. With
/// anchorToFloor the anchors sit on the floor (z = floor); otherwise their
/// height is free like x and y. The hips' vertical path is never smoothed
/// through flight: a run bounces.
FootPlan planFootAnchors(const std::vector<Eigen::Vector3d>& roots,
                         const std::vector<std::array<FootObservation, 2>>& frames,
                         const std::vector<std::array<FootPhase, 2>>& phases, const std::vector<bool>& breaks,
                         const PlantSettings& settings = {});

/// Centre of mass from Kinetica's 22 joints (core/Types.h order) plus the top
/// of the head, using de Leva's (1996) adjustment of Zatsiorsky-Seluyanov's
/// segment masses and centre positions for men. Hands and feet follow their
/// joint to the chain end given. A model of an average body, not a
/// measurement of this player.
Eigen::Vector3d centreOfMass(const std::vector<Eigen::Vector3d>& joints, const Eigen::Vector3d& headTop,
                             const Eigen::Vector3d& leftHandEnd, const Eigen::Vector3d& rightHandEnd,
                             const Eigen::Vector3d& leftToeEnd, const Eigen::Vector3d& rightToeEnd);

/// Horizontal distance (m) from a point to the convex hull of the support
/// points (x, y only); 0 inside. Empty support gives nothing.
std::optional<double> outsideSupport(const Eigen::Vector3d& point, const std::vector<Eigen::Vector3d>& support);

} // namespace hm::motion
