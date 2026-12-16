#include "PreviewRenderer.h"
#include "BodyRenderer.h"

#include <opencv2/imgproc.hpp>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <sstream>

namespace preview {
namespace {
using namespace hm;
using cv::Point;
using cv::Scalar;
const Scalar ink(26, 19, 13), panel(40, 31, 23), light(244, 245, 234), muted(188, 169, 152);
const Scalar mint(193, 236, 81), amber(81, 198, 255), sky(248, 186, 93);

void text(cv::Mat& m, const std::string& label, Point at, double size, Scalar colour = light,
          int weight = 1) {
    cv::putText(m, label, at, cv::FONT_HERSHEY_SIMPLEX, size, colour, weight, cv::LINE_AA);
}

std::string fixed(double n, int digits = 2) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << n;
    return s.str();
}

template <class Map>
void markings(cv::Mat& panel, const pitch::PitchModel& model, Map project, Scalar colour) {
    auto stroke = [&](Vec2 a, Vec2 b) {
        auto x = project(a), y = project(b);
        if (x && y) cv::line(panel, *x, *y, colour, 1, cv::LINE_AA);
    };
    for (const auto& s : model.segments())
        stroke(s.a, s.b);
    for (const auto& arc : model.arcs())
        for (int i = 0; i < 96; ++i)
            stroke(arc.at(i / 96.f), arc.at((i + 1) / 96.f));
}

template <class Map>
void skeleton(cv::Mat& panel, const Player& player, Map project, bool large, bool active) {
    // COCO-17. Do not connect an occluded knee to a made-up position.
    constexpr int edges[][2] = {{0, 5},  {0, 6},  {5, 6},   {5, 7},   {7, 9},   {6, 8},   {8, 10},
                                {5, 11}, {6, 12}, {11, 12}, {11, 13}, {13, 15}, {12, 14}, {14, 16}};
    const int thickness = large ? 6 : (active ? 3 : 2);
    auto good = [&](int i) { return player.body.joints[i].confidence >= 0.3f; };
    for (const auto& [a, b] : edges) {
        if (!good(a) || !good(b)) continue;
        const Scalar colour = large ? (b % 2 ? mint : sky) : (active ? amber : mint);
        cv::line(panel, project(a), project(b), ink, thickness + 2, cv::LINE_AA);
        cv::line(panel, project(a), project(b), colour, thickness, cv::LINE_AA);
    }
    for (int i = 0; i < COCO_KEYPOINTS; ++i) {
        if (!good(i) || (i > 0 && i < 5)) continue;
        const Point p = project(i);
        const int r = large ? (i == 0 ? 11 : 6) : (active ? 3 : 2);
        cv::circle(panel, p, r + 1, ink, -1, cv::LINE_AA);
        cv::circle(panel, p, r, active ? amber : light, -1, cv::LINE_AA);
    }
}

// Both 3D panels share one oblique orthographic camera in pitch axes, so the
// skeleton and the body can be read side by side. Horizontal translation is
// subtracted; scale and ground stay fixed over time.
const BodyView kBodyView{{0.88, -0.475, 0.0}, {0.1625, 0.301, 0.94}, 150.0, {156.0, 395.0}};

Point bodyPoint(Vec3 v, const BodyView& b = kBodyView) {
    const double x = b.right[0] * v.x + b.right[1] * v.y + b.right[2] * v.z;
    const double y = b.up[0] * v.x + b.up[1] * v.y + b.up[2] * v.z;
    return Point(cvRound(b.origin.x + b.pixelsPerMetre * x), cvRound(b.origin.y - b.pixelsPerMetre * y));
}

void detail(cv::Mat& m, const Player& player) {
    for (int i = -5; i <= 5; ++i) {
        const float a = i * 0.5f;
        const Scalar c = i == 0 ? Scalar(108, 88, 66) : Scalar(72, 55, 41);
        cv::line(m, bodyPoint({a, -2.5, 0}), bodyPoint({a, 2.5, 0}), c, 1, cv::LINE_AA);
        cv::line(m, bodyPoint({-2.5, a, 0}), bodyPoint({2.5, a, 0}), c, 1, cv::LINE_AA);
    }
    const auto& body = player.body;
    auto joint = [&](int i) {
        const auto& v = body.joints[i].position;
        return bodyPoint({v.x - body.groundMetres.x, v.y - body.groundMetres.y, v.z});
    };
    skeleton(m, player, joint, true, true);
    text(m, "0.5 m grid", {14, 448}, .48, muted);
}

/// Bones of Kinetica's 22-joint skeleton plus the model's end points.
template <class Map>
void fullSkeleton(cv::Mat& panel, const MotionHero& hero, Map project, bool large) {
    const int thickness = large ? 6 : 3;
    auto bone = [&](Point a, Point b, Scalar colour) {
        cv::line(panel, a, b, ink, thickness + 2, cv::LINE_AA);
        cv::line(panel, a, b, colour, thickness, cv::LINE_AA);
    };
    for (int j = 1; j < JOINT_COUNT; ++j) {
        const std::string name = JOINT_NAMES[j];
        const bool left = name.rfind("Left", 0) == 0, right = name.rfind("Right", 0) == 0;
        bone(project(JOINT_PARENT[j]), project(j), large ? (left ? mint : right ? sky : light) : amber);
    }
    if (auto top = project.headTop()) bone(project(static_cast<int>(Joint::Head)), *top, large ? light : amber);
    if (auto toe = project.leftToe()) bone(project(static_cast<int>(Joint::LeftToeBase)), *toe, large ? mint : amber);
    if (auto toe = project.rightToe()) bone(project(static_cast<int>(Joint::RightToeBase)), *toe, large ? sky : amber);
    // Planted feet: the joints the model says are still on this frame.
    const int feet[4] = {static_cast<int>(Joint::LeftFoot), static_cast<int>(Joint::LeftToeBase),
                         static_cast<int>(Joint::RightFoot), static_cast<int>(Joint::RightToeBase)};
    for (int j = 0; j < JOINT_COUNT; ++j) {
        const int r = large ? (j == 0 ? 9 : 5) : 3;
        cv::circle(panel, project(j), r + 1, ink, -1, cv::LINE_AA);
        cv::circle(panel, project(j), r, large ? light : amber, -1, cv::LINE_AA);
    }
    for (int k = 0; k < 4; ++k)
        if (hero.planted[k]) {
            cv::circle(panel, project(feet[k]), large ? 10 : 6, mint, 2, cv::LINE_AA);
        }
    if constexpr (requires(const Map& m, const Vec3& v) { { m.at(v) } -> std::convertible_to<Point>; })
        for (const auto& [a, b] : large ? hero.twistMarks : decltype(hero.twistMarks){}) {
            const auto pa = project.at(a), pb = project.at(b);
            cv::line(panel, pa, pb, ink, 5, cv::LINE_AA);
            cv::line(panel, pa, pb, amber, 3, cv::LINE_AA);
        }
}

/// The 22 joints as COCO-17 pixels, for sampling the kit colours.
std::array<Keypoint2D, COCO_KEYPOINTS> cocoPixels(const MotionHero& hero, const cv::Mat& video) {
    std::array<Keypoint2D, COCO_KEYPOINTS> out{};
    const std::pair<int, Joint> map[] = {
        {5, Joint::LeftArm},      {6, Joint::RightArm},    {7, Joint::LeftForeArm},
        {8, Joint::RightForeArm}, {9, Joint::LeftHand},    {10, Joint::RightHand},
        {11, Joint::LeftUpLeg},   {12, Joint::RightUpLeg}, {13, Joint::LeftLeg},
        {14, Joint::RightLeg},    {15, Joint::LeftFoot},   {16, Joint::RightFoot}};
    for (const auto& [coco, joint] : map) {
        const auto& p = hero.pixels[static_cast<int>(joint)];
        out[coco].position = Vec2(static_cast<float>(p.x / video.cols), static_cast<float>(p.y / video.rows));
        out[coco].confidence = 1.0f;
    }
    return out;
}

} // namespace

cv::Mat render(const cv::Mat& video, int frame, double fps, const pitch::CameraFrame& camera,
               const pitch::PitchModel& pitch, const std::vector<Player>& players, int focus,
               const MotionHero* motion, const PlayerModel* model) {
    cv::Mat out(height, width, CV_8UC3, ink);
    const auto& fit = camera.fit;
    const Player* hero = nullptr;
    if (!motion)
        for (const auto& p : players)
            if (p.id == focus) hero = &p;
    const std::string subject =
        motion ? "Followed" : hero ? "P" + std::to_string(focus) : "No pose";
    text(out, "KINETICA", {24, 54}, 1.17, mint, 2);
    const bool bodyOnly = motion && motion->bodyOnly;
    text(out, bodyOnly ? "3D body only" : motion ? "Pitch & 3D body" : "Pitch & pose", {254, 53}, .89, light, 2);
    text(out, "FRAME  " + std::to_string(frame), {900, 50}, .62, muted);
    text(out, fixed(frame / fps) + " s   /   " + fixed(fps, 2) + " fps", {1135, 50}, .62, muted);
    const std::string state = bodyOnly ? "NO PITCH CAMERA" : !fit.ok ? "NO CAMERA"
                              : camera.flowInliers ? "GRASS TRACK" : camera.continued ? "TRACKED" : "NEW SOLVE";
    cv::circle(out, {1680, 43}, 6, fit.ok ? mint : amber, -1, cv::LINE_AA);
    text(out, state, {1700, 50}, .61, fit.ok ? mint : amber, 2);
    cv::line(out, {24, 76}, {1896, 76}, Scalar(79, 64, 50));
    text(out, "01    BROADCAST", {24, 111}, .56, light, 2);
    if (!bodyOnly) text(out, "Pitch markings", {872, 111}, .54, mint);
    text(out, "Focus   " + subject, {1058, 111}, .54, amber);
    text(out, "02    SKELETON", {1248, 111}, .56, light, 2);
    text(out, "03    PLAYER", {1584, 111}, .56, light, 2);
    text(out, subject, {1800, 111}, .56, amber, 2);

    // Letterbox once. All overlays share this single frame transform.
    constexpr int bw = 1200, bh = 675;
    cv::Mat left = out(cv::Rect(24, 128, bw, bh));
    const double scale = std::min(double(bw) / video.cols, double(bh) / video.rows);
    const int w = cvRound(scale * video.cols), h = cvRound(scale * video.rows);
    cv::Mat view = left(cv::Rect((bw - w) / 2, (bh - h) / 2, w, h));
    cv::resize(video, view, view.size(), 0, 0, cv::INTER_AREA);
    if (fit.ok) {
        auto cameraPoint = [&](Vec2 p) -> std::optional<Point> {
            auto q = fit.pitchToImage.map(p);
            if (!q || std::abs(q->x) > 1e6 || std::abs(q->y) > 1e6) return {};
            return Point(cvRound(q->x * scale), cvRound(q->y * scale));
        };
        markings(view, pitch, cameraPoint, mint);
    }
    for (const auto& p : players) {
        auto pixel = [&](int i) {
            const auto& q = p.pixels[i].position;
            return Point(cvRound(q.x * w), cvRound(q.y * h));
        };
        skeleton(view, p, pixel, false, !motion && p.id == focus);
        if (!motion && p.id == focus) {
            const Point tag = pixel(0) + Point(-18, -19);
            cv::rectangle(view, tag - Point(5, 17), tag + Point(43, 5), amber, -1);
            text(view, subject, tag, .46, ink, 1);
        }
    }
    if (motion) {
        struct {
            const MotionHero& m;
            double s;
            Point operator()(int j) const { return at(m.pixels[j]); }
            Point at(const cv::Point2d& p) const { return Point(cvRound(p.x * s), cvRound(p.y * s)); }
            std::optional<Point> headTop() const { return m.headTopPixel ? std::optional(at(*m.headTopPixel)) : std::nullopt; }
            std::optional<Point> leftToe() const { return m.leftToePixel ? std::optional(at(*m.leftToePixel)) : std::nullopt; }
            std::optional<Point> rightToe() const { return m.rightToePixel ? std::optional(at(*m.rightToePixel)) : std::nullopt; }
        } pixel{*motion, scale};
        fullSkeleton(view, *motion, pixel, false);
        for (const auto& mk : motion->marks) {
            const Point c = pixel.at(mk.centre);
            if (mk.ball) {
                const int r = std::max(6, cvRound(0.5 * mk.width * scale) + 4);
                const Scalar ring = mk.estimated ? Scalar(150, 150, 150) : Scalar(255, 255, 255);
                cv::circle(view, c, r + 1, Scalar(0, 0, 0), 3, cv::LINE_AA);
                cv::circle(view, c, r, ring, 2, cv::LINE_AA);
                text(view, mk.estimated ? "Ball (est.)" : "Ball", c + Point(r + 4, -r), .46, ring, 1);
            } else {
                const int hw = std::max(5, cvRound(0.5 * mk.width * scale) + 3);
                const int ht = std::max(8, cvRound(mk.height * scale) + 5);
                const Scalar cone(0, 200, 255);
                std::vector<Point> tri{c + Point(-hw, 3), c + Point(hw, 3), c + Point(0, -ht)};
                cv::polylines(view, tri, true, Scalar(0, 0, 0), 3, cv::LINE_AA);
                cv::polylines(view, tri, true, cone, 1, cv::LINE_AA);
                text(view, "Cone", c + Point(-hw, 17), .4, cone, 1);
            }
        }
        if (!motion->ballStatus.empty()) text(out, motion->ballStatus, {34, 128 + bh - 12}, .5, Scalar(255, 255, 255), 1);
        const Point tag = pixel(static_cast<int>(Joint::Head)) + Point(-36, -34);
        cv::rectangle(view, tag - Point(5, 17), tag + Point(78, 5), amber, -1);
        text(view, subject, tag, .46, ink, 1);
    }

    const std::string waiting = fit.ok ? "No reliable pose" : "No pitch markings";
    cv::Mat close = out(cv::Rect(1248, 128, 312, 460));
    close.setTo(panel);
    struct Projection {
        const MotionHero& m;
        BodyView view;
        Point operator()(int j) const { return bodyPoint(m.body.joints[j], view); }
        Point at(const Vec3& p) const { return bodyPoint(p, view); }
        std::optional<Point> endpoint(const std::optional<Vec3>& p) const {
            return p ? std::optional(bodyPoint(*p, view)) : std::nullopt;
        }
        std::optional<Point> headTop() const { return endpoint(m.body.headTop); }
        std::optional<Point> leftToe() const { return endpoint(m.body.leftToeEnd); }
        std::optional<Point> rightToe() const { return endpoint(m.body.rightToeEnd); }
    };
    BodyView bodyView = kBodyView;
    if (bodyOnly) {
        // Follow the hips in the display only. A moving crop can shift
        // estimated gravity and floor height substantially during one shot.
        bodyView.drawGround = false;
        bodyView.up = cv::normalize(bodyView.up);
        bodyView.origin.y = 215.0 + bodyView.pixelsPerMetre * bodyView.up[2] * motion->body.joints[0].z;
    }
    if (motion) {
        for (int i = -5; !bodyOnly && i <= 5; ++i) {
            const float a = i * 0.5f;
            const Scalar c = i == 0 ? Scalar(108, 88, 66) : Scalar(72, 55, 41);
            cv::line(close, bodyPoint({a, -2.5, 0}), bodyPoint({a, 2.5, 0}), c, 1, cv::LINE_AA);
            cv::line(close, bodyPoint({-2.5, a, 0}), bodyPoint({2.5, a, 0}), c, 1, cv::LINE_AA);
        }
        fullSkeleton(close, *motion, Projection{*motion, bodyView}, true);
        text(close, motion->nativePose ? "Native rotations   - twist marks"
                    : bodyOnly ? "Hip-centred   o estimated plant" : "0.5 m grid   o planted", {14, 448}, .48, muted);
    } else if (hero)
        detail(close, *hero);
    else
        text(close, waiting, {58, 230}, .62, muted);

    cv::Mat body = out(cv::Rect(1584, 128, 312, 460));
    body.setTo(panel);
    if (motion) {
        if (model) {
            if (motion->posed) model->draw(body, *motion->posed, bodyView);
            else model->draw(body, model->pose(poseTargets(motion->body)), bodyView);
            text(body, !motion->rigLabel.empty()                ? motion->rigLabel
                       : motion->nativePose && motion->posed      ? std::string("Native rotations (C4)")
                       : model->mode() == RigMode::Fixed          ? std::string("C1 fixed bones")
                                                                  : std::string("C2 joint limits"),
                 {14, 448}, .48, muted);
            if (!motion->handStatus.empty()) text(body, motion->handStatus, {14, 426}, .48, muted);
        } else {
            const Kit kit = sampleKit(video, cocoPixels(*motion, video));
            renderBody(body, motion->body, kit, bodyView);
            text(body, kit.sampled ? "Kit colour from frame" : "Kit not visible", {14, 448}, .48, muted);
        }
    } else if (hero && model) {
        if (const auto targets = poseTargets(hero->body)) {
            model->draw(body, model->pose(*targets), kBodyView);
            text(body, model->mode() == RigMode::Fixed ? "C1 fixed bones" : "C2 joint limits", {14, 448}, .48, muted);
        } else {
            text(body, "Torso not seen", {58, 230}, .62, muted);
        }
    } else if (hero) {
        // Kit colours come from the full-resolution frame, not the letterbox.
        const Kit kit = sampleKit(video, hero->pixels);
        renderBody(body, hero->body, kit, kBodyView);
        text(body, kit.sampled ? "Kit colour from frame" : "Kit not visible", {14, 448}, .48,
             muted);
    } else {
        text(body, waiting, {58, 230}, .62, muted);
    }

    text(out, bodyOnly ? "04    OVERHEAD    /    HIP RELATIVE" : "04    OVERHEAD", {1248, 624}, .56, light, 2);
    cv::Mat plan = out(cv::Rect(1248, 640, 648, 416));
    if (bodyOnly) {
        plan.setTo(panel);
        const BodyView top{{0, -1, 0}, {1, 0, 0}, 180, {324, 204}, false};
        fullSkeleton(plan, *motion, Projection{*motion, top}, true);
        text(plan, "Left", {16, 32}, .54, mint);
        text(plan, "Right", {84, 32}, .54, sky);
        text(plan, "View from above the hips", {16, 396}, .50, muted);
        auto metric = [&](int x, const std::string& label, const std::string& value) {
            text(out, label, {x, 852}, .54, muted);
            text(out, value, {x, 898}, .92, light, 2);
        };
        metric(24, "SOURCE", "GEM-X");
        metric(340, "RIG INPUT", motion->nativePose ? "Native rotations" : "22 joints");
        metric(640, "BODY MODEL HEIGHT", fixed(motion->standingHeight) + " m");
        metric(960, "REFERENCE", "Hips");
        cv::line(out, {24, 930}, {1224, 930}, Scalar(79, 64, 50));
        text(out, "No pitch camera. Position, speed, jump height and foot sliding are unknown.",
             {24, 972}, .66, muted);
        text(out, "The lens is assumed and 'up' is the body model's estimate. Body shape and boots are drawn.",
             {24, 1010}, .66, muted);
        return out;
    }
    text(out, std::to_string(players.size() + (motion ? 1 : 0)) + " lifted", {1790, 624}, .56, mint, 2);
    plan.setTo(Scalar(58, 65, 24));
    const auto& d = pitch.dimensions();
    const float ppm = std::min(618 / d.length, 386 / d.width);
    auto top = [&](Vec2 p) { return Point(cvRound(324 + p.x * ppm), cvRound(208 - p.y * ppm)); };
    markings(
        plan, pitch, [&](Vec2 p) { return std::optional<Point>(top(p)); }, Scalar(157, 168, 104));
    for (const auto& p : players) {
        const auto pt = top(p.body.groundMetres);
        cv::circle(plan, pt, 7, ink, -1, cv::LINE_AA);
        cv::circle(plan, pt, 5, mint, -1, cv::LINE_AA);
    }
    if (hero || motion) {
        auto pt = top(motion ? motion->ground : hero->body.groundMetres);
        cv::circle(plan, pt, 7, amber, -1, cv::LINE_AA);
        cv::circle(plan, pt, 11, amber, 1, cv::LINE_AA);
    }
    auto metric = [&](int x, const std::string& label, const std::string& value) {
        text(out, label, {x, 852}, .54, muted);
        text(out, value, {x, 898}, .92, light, 2);
    };
    if (motion) {
        metric(24, "FOLLOWED    /    X, Y",
               fixed(motion->ground.x, 1) + ",  " + fixed(motion->ground.y, 1) + " m");
        metric(395, "SPEED", motion->speed ? fixed(*motion->speed, 1) + " m/s" : "--");
        metric(640, "HEIGHT", fixed(motion->standingHeight) + " m");
        metric(905, "MARKINGS MATCHED", fit.ok ? fixed(100 * fit.markingsExplained, 0) + "%" : "--");
        cv::line(out, {24, 930}, {1224, 930}, Scalar(79, 64, 50));
        text(out, "GEM-X 3D body   /   Size and distance set by planted feet on the calibrated pitch.",
             {24, 972}, .66, muted);
        text(out, motion->depthFromContact
                      ? "This frame: a planted foot fixes the distance. Body shape and boots are drawn."
                      : "This frame: no foot planted; distance carried from nearby frames. Shape is drawn.",
             {24, 1010}, .66, muted);
        return out;
    }
    metric(24, "FOCUS    /    X, Y",
           hero ? fixed(hero->body.groundMetres.x, 1) + ",  " +
                      fixed(hero->body.groundMetres.y, 1) + " m"
                : "--");
    metric(395, "SPEED", hero && hero->speed ? fixed(*hero->speed, 1) + " m/s" : "--");
    metric(640, "JOINT SPAN", hero ? fixed(hero->body.heightMetres) + " m" : "--");
    metric(905, "MARKINGS MATCHED", fit.ok ? fixed(100 * fit.markingsExplained, 0) + "%" : "--");
    cv::line(out, {24, 930}, {1224, 930}, Scalar(79, 64, 50));
    text(out, "GroundLifter   /   Ground scale and joint height. Limb depth is unmeasured.",
         {24, 972}, .66, muted);
    text(out, "Body shape and boots are drawn around the measured joints, not measured.",
         {24, 1010}, .66, muted);
    return out;
}
} // namespace preview
