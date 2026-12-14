#include "PreviewRenderer.h"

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

void detail(cv::Mat& m, const Player& player) {
    // A separate, oblique orthographic camera in pitch axes. Subtract
    // horizontal translation only. Scale and ground stay fixed over time.
    auto project = [](Vec3 v) {
        const double right = 0.88 * v.x - 0.475 * v.y;
        const double forward = 0.475 * v.x + 0.88 * v.y;
        return Point(252 + cvRound(164 * right),
                     355 - cvRound(164 * (0.94 * v.z + 0.342 * forward)));
    };
    for (int i = -5; i <= 5; ++i) {
        const float a = i * 0.5f;
        const Scalar c = i == 0 ? Scalar(108, 88, 66) : Scalar(72, 55, 41);
        cv::line(m, project({a, -2.5, 0}), project({a, 2.5, 0}), c, 1, cv::LINE_AA);
        cv::line(m, project({-2.5, a, 0}), project({2.5, a, 0}), c, 1, cv::LINE_AA);
    }
    const auto& body = player.body;
    auto joint = [&](int i) {
        const auto& v = body.joints[i].position;
        return project({v.x - body.groundMetres.x, v.y - body.groundMetres.y, v.z});
    };
    skeleton(m, player, joint, true, true);
    text(m, "0.5 m grid", {18, 402}, .51, muted);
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
    text(out, "FRAME  " + std::to_string(frame), {780, 50}, .62, muted);
    text(out, fixed(frame / fps) + " s   /   " + fixed(fps, 2) + " fps", {1015, 50}, .62, muted);
    const std::string state = !fit.ok ? "NO CAMERA" : camera.continued ? "TRACKED" : "NEW SOLVE";
    cv::circle(out, {1440, 43}, 6, fit.ok ? mint : amber, -1, cv::LINE_AA);
    text(out, state, {1460, 50}, .61, fit.ok ? mint : amber, 2);
    cv::line(out, {24, 76}, {1656, 76}, Scalar(79, 64, 50));
    text(out, "01    BROADCAST", {24, 111}, .56, light, 2);
    text(out, "Pitch markings", {776, 111}, .54, mint);
    text(out, "Focus   " + subject, {962, 111}, .54, amber);
    text(out, "02    3D SKELETON", {1152, 111}, .56, light, 2);
    text(out, subject, {1546, 111}, .56, amber, 2);

    // Letterbox once. All overlays share this single frame transform.
    cv::Mat left = out(cv::Rect(24, 128, 1104, 621));
    const double scale = std::min(1104. / video.cols, 621. / video.rows);
    const int w = cvRound(scale * video.cols), h = cvRound(scale * video.rows);
    cv::Mat view = left(cv::Rect((1104 - w) / 2, (621 - h) / 2, w, h));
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

    cv::Mat close = out(cv::Rect(1152, 128, 504, 424));
    close.setTo(panel);
    if (hero)
        detail(close, *hero);
    else
        text(close, fit.ok ? "No reliable focus pose" : "Waiting for pitch markings", {64, 212},
             .76, muted);
    text(out, "03    OVERHEAD", {1152, 590}, .56, light, 2);
    text(out, std::to_string(players.size()) + " lifted", {1546, 590}, .56, mint, 2);
    cv::Mat plan = out(cv::Rect(1152, 606, 504, 330));
    plan.setTo(Scalar(58, 65, 24));
    const auto& d = pitch.dimensions();
    const float ppm = std::min(474 / d.length, 300 / d.width);
    auto top = [&](Vec2 p) { return Point(cvRound(252 + p.x * ppm), cvRound(165 - p.y * ppm)); };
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
        text(out, label, {x, 797}, .54, muted);
        text(out, value, {x, 843}, .92, light, 2);
    };
    metric(24, "FOCUS    /    X, Y",
           hero ? fixed(hero->body.groundMetres.x, 1) + ",  " +
                      fixed(hero->body.groundMetres.y, 1) + " m"
                : "--");
    metric(375, "SPEED", hero && hero->speed ? fixed(*hero->speed, 1) + " m/s" : "--");
    metric(601, "JOINT SPAN", hero ? fixed(hero->body.heightMetres) + " m" : "--");
    metric(847, "MARKINGS MATCHED", fit.ok ? fixed(100 * fit.markingsExplained, 0) + "%" : "--");
    cv::line(out, {24, 873}, {1128, 873}, Scalar(79, 64, 50));
    text(out, "GroundLifter   /   Ground scale and joint height. Limb depth is unmeasured.",
         {24, 917}, .68, muted);
    return out;
}
} // namespace preview
