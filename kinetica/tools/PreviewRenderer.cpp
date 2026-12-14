#include "PreviewRenderer.h"
#include "BodyRenderer.h"

#include <opencv2/imgproc.hpp>
#include <iomanip>
#include <algorithm>
#include <cmath>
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

Point bodyPoint(Vec3 v) {
    const auto& b = kBodyView;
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

} // namespace

cv::Mat render(const cv::Mat& video, int frame, double fps, const pitch::CameraFrame& camera,
               const pitch::PitchModel& pitch, const std::vector<Player>& players, int focus) {
    cv::Mat out(height, width, CV_8UC3, ink);
    const auto& fit = camera.fit;
    const Player* hero = nullptr;
    for (const auto& p : players)
        if (p.id == focus) hero = &p;
    const std::string subject = hero ? "P" + std::to_string(focus) : "No pose";
    text(out, "KINETICA", {24, 54}, 1.17, mint, 2);
    text(out, "Pitch & pose", {254, 53}, .89, light, 2);
    text(out, "FRAME  " + std::to_string(frame), {900, 50}, .62, muted);
    text(out, fixed(frame / fps) + " s   /   " + fixed(fps, 2) + " fps", {1135, 50}, .62, muted);
    const std::string state = !fit.ok ? "NO CAMERA" : camera.continued ? "TRACKED" : "NEW SOLVE";
    cv::circle(out, {1680, 43}, 6, fit.ok ? mint : amber, -1, cv::LINE_AA);
    text(out, state, {1700, 50}, .61, fit.ok ? mint : amber, 2);
    cv::line(out, {24, 76}, {1896, 76}, Scalar(79, 64, 50));
    text(out, "01    BROADCAST", {24, 111}, .56, light, 2);
    text(out, "Pitch markings", {872, 111}, .54, mint);
    text(out, "Focus   " + subject, {1058, 111}, .54, amber);
    text(out, "02    SKELETON", {1248, 111}, .56, light, 2);
    text(out, "03    PLAYER", {1584, 111}, .56, light, 2);
    text(out, subject, {1846, 111}, .56, amber, 2);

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
        skeleton(view, p, pixel, false, p.id == focus);
        if (p.id == focus) {
            const Point tag = pixel(0) + Point(-18, -19);
            cv::rectangle(view, tag - Point(5, 17), tag + Point(43, 5), amber, -1);
            text(view, subject, tag, .46, ink, 1);
        }
    }

    const std::string waiting = fit.ok ? "No reliable pose" : "No pitch markings";
    cv::Mat close = out(cv::Rect(1248, 128, 312, 460));
    close.setTo(panel);
    if (hero)
        detail(close, *hero);
    else
        text(close, waiting, {58, 230}, .62, muted);

    cv::Mat body = out(cv::Rect(1584, 128, 312, 460));
    body.setTo(panel);
    if (hero) {
        // Kit colours come from the full-resolution frame, not the letterbox.
        const Kit kit = sampleKit(video, hero->pixels);
        renderBody(body, hero->body, kit, kBodyView);
        text(body, kit.sampled ? "Kit colour from frame" : "Kit not visible", {14, 448}, .48,
             muted);
    } else {
        text(body, waiting, {58, 230}, .62, muted);
    }

    text(out, "04    OVERHEAD", {1248, 624}, .56, light, 2);
    text(out, std::to_string(players.size()) + " lifted", {1790, 624}, .56, mint, 2);
    cv::Mat plan = out(cv::Rect(1248, 640, 648, 416));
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
    if (hero) {
        auto pt = top(hero->body.groundMetres);
        cv::circle(plan, pt, 7, amber, -1, cv::LINE_AA);
        cv::circle(plan, pt, 11, amber, 1, cv::LINE_AA);
    }
    auto metric = [&](int x, const std::string& label, const std::string& value) {
        text(out, label, {x, 852}, .54, muted);
        text(out, value, {x, 898}, .92, light, 2);
    };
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
