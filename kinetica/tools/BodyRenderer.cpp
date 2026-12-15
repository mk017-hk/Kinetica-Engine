#include "BodyRenderer.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <tuple>
#include <vector>

namespace preview {
namespace {

using V = cv::Vec3d;

double dot(const V& a, const V& b) { return a.dot(b); }
V unit(const V& v) { return v / std::sqrt(v.dot(v)); }

// COCO-17 indices used below.
enum : int {
    Nose = 0, LEye = 1, REye = 2, LEar = 3, REar = 4,
    LShoulder = 5, RShoulder = 6, LElbow = 7, RElbow = 8, LWrist = 9, RWrist = 10,
    LHip = 11, RHip = 12, LKnee = 13, RKnee = 14, LAnkle = 15, RAnkle = 16
};

constexpr float kConfident = 0.3f;   // the same rule the skeleton panel uses

// ---------------------------------------------------------------------------
// Kit sampling
// ---------------------------------------------------------------------------

/// Median colour of the non-grass pixels inside a polygon, or nothing when
/// too few pixels survive to trust.
std::optional<cv::Vec3b> medianInside(const cv::Mat& frame, const std::vector<cv::Point>& poly) {
    const cv::Rect box = cv::boundingRect(poly) & cv::Rect(0, 0, frame.cols, frame.rows);
    if (box.area() <= 0) return std::nullopt;
    cv::Mat mask = cv::Mat::zeros(box.size(), CV_8U);
    std::vector<cv::Point> local;
    for (const auto& p : poly) local.push_back(p - box.tl());
    cv::fillConvexPoly(mask, local, 255);

    cv::Mat hsv;
    cv::cvtColor(frame(box), hsv, cv::COLOR_BGR2HSV);
    std::array<std::vector<uchar>, 3> channels;
    for (int y = 0; y < box.height; ++y)
        for (int x = 0; x < box.width; ++x) {
            if (!mask.at<uchar>(y, x)) continue;
            const auto& h = hsv.at<cv::Vec3b>(y, x);
            // Turf: a green hue with real saturation. A white or black kit has
            // little saturation and is kept.
            if (h[0] >= 33 && h[0] <= 88 && h[1] > 50) continue;
            const auto& c = frame(box).at<cv::Vec3b>(y, x);
            for (int k = 0; k < 3; ++k) channels[k].push_back(c[k]);
        }
    if (channels[0].size() < 8) return std::nullopt;
    cv::Vec3b out;
    for (int k = 0; k < 3; ++k) {
        auto& v = channels[k];
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        out[k] = v[v.size() / 2];
    }
    return out;
}

} // namespace

Kit sampleKit(const cv::Mat& frame,
              const std::array<hm::Keypoint2D, hm::COCO_KEYPOINTS>& pixels) {
    Kit kit;
    auto good = [&](int i) { return pixels[i].confidence >= kConfident; };
    auto px = [&](int i) {
        return cv::Point2d(pixels[i].position.x * frame.cols, pixels[i].position.y * frame.rows);
    };
    auto lerp = [](cv::Point2d a, cv::Point2d b, double t) { return a + t * (b - a); };
    // Pull a quad towards its centre so the edge pixels (grass, neighbours)
    // are left out.
    auto shrink = [](std::vector<cv::Point2d> q, double f) {
        cv::Point2d c(0, 0);
        for (const auto& p : q) c += p;
        c *= 1.0 / q.size();
        std::vector<cv::Point> out;
        for (const auto& p : q) out.emplace_back(cvRound(c.x + f * (p.x - c.x)), cvRound(c.y + f * (p.y - c.y)));
        return out;
    };

    int found = 0;
    if (good(LShoulder) && good(RShoulder) && good(LHip) && good(RHip)) {
        if (auto c = medianInside(frame, shrink({px(LShoulder), px(RShoulder), px(RHip), px(LHip)}, 0.7))) {
            kit.shirt = *c;
            ++found;
        }
    }
    if (good(LHip) && good(RHip) && good(LKnee) && good(RKnee)) {
        const auto a = px(LHip), b = px(RHip);
        if (auto c = medianInside(frame, shrink({a, b, lerp(b, px(RKnee), 0.45), lerp(a, px(LKnee), 0.45)}, 0.75))) {
            kit.shorts = *c;
            ++found;
        }
    }
    // Socks: a narrow strip down the lower shin of each visible leg.
    std::vector<cv::Point> sockPixels;
    for (auto [knee, ankle] : {std::pair{LKnee, LAnkle}, std::pair{RKnee, RAnkle}}) {
        if (!good(knee) || !good(ankle)) continue;
        const auto k = px(knee), a = px(ankle);
        const auto top = lerp(k, a, 0.35), bottom = lerp(k, a, 0.9);
        const cv::Point2d along = a - k;
        const double len = std::hypot(along.x, along.y);
        if (len < 4) continue;
        const cv::Point2d side(-along.y / len * std::max(1.0, 0.09 * len), along.x / len * std::max(1.0, 0.09 * len));
        if (auto c = medianInside(frame, shrink({top - side, top + side, bottom + side, bottom - side}, 1.0))) {
            kit.socks = *c;
            ++found;
            break;
        }
    }
    kit.sampled = found > 0;
    return kit;
}

namespace {

// ---------------------------------------------------------------------------
// Ray tracing
// ---------------------------------------------------------------------------

struct Capsule {
    V a, b;
    double r;
    V albedo;   // 0..1, BGR
};

/// Nearest positive hit of a ray with a capsule (Inigo Quilez's closed form).
std::optional<double> hit(const V& ro, const V& rd, const Capsule& c) {
    const V ba = c.b - c.a, oa = ro - c.a;
    const double baba = dot(ba, ba), bard = dot(ba, rd), baoa = dot(ba, oa);
    const double rdoa = dot(rd, oa), oaoa = dot(oa, oa);
    if (baba > 1e-12) {
        const double a = baba - bard * bard;
        const double b = baba * rdoa - baoa * bard;
        const double cc = baba * oaoa - baoa * baoa - c.r * c.r * baba;
        const double h = b * b - a * cc;
        if (h >= 0.0 && a > 1e-12) {
            const double t = (-b - std::sqrt(h)) / a;
            const double y = baoa + t * bard;
            if (y > 0.0 && y < baba && t > 0) return t;
        }
    }
    // The two end caps (the whole thing, for a sphere); keep the nearer.
    std::optional<double> best;
    for (const V& centre : {c.a, c.b}) {
        const V o = ro - centre;
        const double b = dot(o, rd);
        const double cc = dot(o, o) - c.r * c.r;
        const double h = b * b - cc;
        if (h < 0) continue;
        const double t = -b - std::sqrt(h);
        if (t > 0 && (!best || t < *best)) best = t;
    }
    return best;
}

V normalAt(const V& p, const Capsule& c) {
    const V ba = c.b - c.a;
    const double baba = dot(ba, ba);
    const double h = baba > 1e-12 ? std::clamp(dot(p - c.a, ba) / baba, 0.0, 1.0) : 0.0;
    return unit(p - (c.a + ba * h));
}

double segmentDistance(const V& p, const Capsule& c) {
    const V ba = c.b - c.a;
    const double baba = dot(ba, ba);
    const double h = baba > 1e-12 ? std::clamp(dot(p - c.a, ba) / baba, 0.0, 1.0) : 0.0;
    const V d = p - (c.a + ba * h);
    return std::sqrt(dot(d, d)) - c.r;
}

V albedo(const cv::Vec3b& c) { return V(c[0], c[1], c[2]) / 255.0; }

/// Ray-trace capsules over a grass plane with a 5 m grid, lit from above
/// the viewer's left, into `panel`.
void trace(cv::Mat& panel, const std::vector<Capsule>& parts, const BodyView& view) {
    // View basis. `right` and `up` span the screen; `into` points away from
    // the viewer, down towards the grass.
    const V R = unit(view.right), U = unit(view.up);
    const V into = unit(U.cross(R));
    const V light = unit(U * 0.75 - R * 0.45 - into * 0.55);
    const V half = unit(light - into);

    const cv::Vec3b bg = panel.empty() ? cv::Vec3b(23, 31, 40) : panel.at<cv::Vec3b>(0, 0);
    const V ground = V(bg[0], bg[1], bg[2]) / 255.0;
    const V floor = ground * 1.18 + V(0.015, 0.012, 0.01);
    const V gridMinor = V(41, 55, 72) / 255.0, gridMajor = V(66, 88, 108) / 255.0;

    const double s = view.pixelsPerMetre;
    constexpr int ss = 2;   // 2x2 samples per pixel
    // Bin capsules conservatively before tracing. For each orthographic
    // projection, the extrema are at the two endpoints plus the projected
    // radius. Keep insertion order so ties use exactly the same part.
    struct Tile {
        std::vector<const Capsule*> visible, shadow, contact;
    };
    constexpr int tileSize = 16;
    const int cols = (panel.cols + tileSize - 1) / tileSize;
    const int rows = (panel.rows + tileSize - 1) / tileSize;
    std::vector<Tile> tiles(cols * rows);
    // Dual basis also handles slightly non-orthogonal view axes.
    const double cross = dot(R, U);
    const V dx = (R - U * cross) * (s / (1 - cross * cross));
    const V dy = (U - R * cross) * (-s / (1 - cross * cross));
    const auto bin = [&](const Capsule& c, V x, V y, double radius, auto list) {
        const auto bounds = [&](V axis, double origin, int limit) {
            const double a = dot(axis, c.a) + origin, b = dot(axis, c.b) + origin;
            const double margin = cv::norm(axis) * radius + 1;
            auto tile = [&](double pixel) {
                return int(std::clamp(pixel / tileSize, 0., double(limit)));
            };
            return std::pair{tile(std::min(a, b) - margin), tile(std::max(a, b) + margin)};
        };
        auto [x0, x1] = bounds(x, view.origin.x, cols - 1);
        auto [y0, y1] = bounds(y, view.origin.y, rows - 1);
        for (int j = y0; j <= y1; ++j)
            for (int i = x0; i <= x1; ++i)
                (tiles[j * cols + i].*list).push_back(&c);
    };
    // A shadow ray starts 1 mm above the floor. Include that offset
    // in the radius of its projection along the light onto z = 0.
    auto shadowAxis = [&](V axis) { return axis - V(0, 0, dot(axis, light) / light[2]); };
    if (rows == 0 || cols == 0) return;
    for (const auto& c : parts) {
        bin(c, dx, dy, c.r, &Tile::visible);
        if (std::abs(light[2]) > 1e-8)
            bin(c, shadowAxis(dx), shadowAxis(dy), c.r + .001, &Tile::shadow);
        else
            for (auto& tile : tiles) tile.shadow.push_back(&c);
        if (std::min(c.a[2], c.b[2]) <= c.r + .12)
            bin(c, dx, dy, c.r + .12, &Tile::contact);
    }
    cv::parallel_for_(cv::Range(0, panel.rows), [&](const cv::Range& range) {
        for (int py = range.start; py < range.end; ++py) {
            auto* row = panel.ptr<cv::Vec3b>(py);
            for (int px = 0; px < panel.cols; ++px) {
                const auto& tile = tiles[(py / tileSize) * cols + px / tileSize];
                V sum(0, 0, 0);
                for (int sy = 0; sy < ss; ++sy)
                    for (int sx = 0; sx < ss; ++sx) {
                        const double X = (px + (sx + 0.5) / ss - view.origin.x) / s;
                        const double Y = (view.origin.y - (py + (sy + 0.5) / ss)) / s;
                        const V ro = R * X + U * Y - into * 20.0;

                        double best = 1e30;
                        const Capsule* part = nullptr;
                        for (const auto* c : tile.visible)
                            if (auto t = hit(ro, into, *c); t && *t < best) best = *t, part = c;

                        V colour;
                        if (part) {
                            const V p = ro + into * best;
                            const V n = normalAt(p, *part);
                            const double diffuse = std::max(0.0, dot(n, light));
                            const double rim = std::pow(1.0 - std::max(0.0, -dot(n, into)), 3.0);
                            const double spec = std::pow(std::max(0.0, dot(n, half)), 40.0);
                            // A little shadowing from the rest of the body.
                            bool shadowed = false;
                            for (const auto& c : parts)
                                if (&c != part)
                                    if (auto t = hit(p + n * 1e-3, light, c); t) { shadowed = true; break; }
                            const double key = shadowed ? 0.25 * diffuse : diffuse;
                            colour = part->albedo * (0.30 + 0.78 * key) + V(1, 1, 1) * (0.18 * spec + 0.16 * rim);
                        } else if (!view.drawGround) {
                            colour = ground;
                        } else {
                            // The grass plane, z = 0.
                            const double t = -ro[2] / into[2];
                            const V g = ro + into * t;
                            const bool onFloor = std::abs(g[0]) <= 2.5 && std::abs(g[1]) <= 2.5;
                            colour = onFloor ? floor : ground;
                            if (onFloor) {
                                auto line = [&](double v) {
                                    const double d = std::abs(v * 2.0 - std::round(v * 2.0)) / 2.0;
                                    return d < 0.6 / s;
                                };
                                if (std::abs(g[0]) < 0.6 / s || std::abs(g[1]) < 0.6 / s) colour = gridMajor;
                                else if (line(g[0]) || line(g[1])) colour = gridMinor;
                            }
                            // Cast shadow, plus a soft darkening where a limb
                            // comes close to the grass (contact).
                            double shade = 1.0;
                            for (const auto* c : tile.shadow)
                                if (hit(g + V(0, 0, 1e-3), light, *c)) { shade = 0.55; break; }
                            double contact = 1.0;
                            for (const auto* c : tile.contact)
                                contact = std::min(contact, 0.45 + 0.55 * std::min(1.0, std::max(0.0, segmentDistance(g, *c)) / 0.12));
                            colour = colour * (shade * contact);
                        }
                        sum += colour;
                    }
                sum /= double(ss * ss);
                row[px] = cv::Vec3b(cv::saturate_cast<uchar>(255 * sum[0]),
                                    cv::saturate_cast<uchar>(255 * sum[1]),
                                    cv::saturate_cast<uchar>(255 * sum[2]));
            }
        }
    });
}


} // namespace

void renderBody(cv::Mat& panel, const hm::pitch::GroundedPose& body, const Kit& kit,
                const BodyView& view) {
    const auto& J = body.joints;
    auto good = [&](int i) { return J[i].confidence >= kConfident; };
    auto at = [&](int i) {
        const auto& v = J[i].position;
        return V(v.x - body.groundMetres.x, v.y - body.groundMetres.y, v.z);
    };
    auto mid = [](const V& a, const V& b) { return (a + b) * 0.5; };
    auto lerp = [](const V& a, const V& b, double t) { return a + (b - a) * t; };

    // Neutral "mould" grey for anything that is not kit: head, forearms,
    // knees. No skin tone or hair is invented.
    const V mould(0.70, 0.70, 0.68), boot(0.13, 0.13, 0.14);
    const V shirt = albedo(kit.shirt), shorts = albedo(kit.shorts), socks = albedo(kit.socks);

    std::vector<Capsule> parts;
    auto add = [&](const V& a, const V& b, double r, const V& colour) { parts.push_back({a, b, r, colour}); };

    const bool torso = good(LShoulder) && good(RShoulder) && good(LHip) && good(RHip);
    if (torso) {
        const V ls = at(LShoulder), rs = at(RShoulder), lh = at(LHip), rh = at(RHip);
        const V sm = mid(ls, rs), hm = mid(lh, rh);
        add(lerp(sm, hm, 0.08), lerp(hm, sm, 0.05), 0.13, shirt);   // trunk
        add(lerp(ls, rs, 0.08), lerp(rs, ls, 0.08), 0.075, shirt);   // shoulder line
        add(lerp(ls, lh, 0.1), lerp(lh, ls, 0.15), 0.09, shirt);     // left flank
        add(lerp(rs, rh, 0.1), lerp(rh, rs, 0.15), 0.09, shirt);     // right flank
        add(lh, rh, 0.10, shorts);                                    // pelvis
        // Neck and head, above the shoulders. The head sits where the face
        // keypoints put it; the neck joins it to the shoulder line.
        std::optional<V> head;
        if (good(LEar) && good(REar)) head = mid(at(LEar), at(REar));
        else if (good(Nose)) head = at(Nose);
        else if (good(LEye) && good(REye)) head = mid(at(LEye), at(REye));
        if (head) {
            add(sm, lerp(sm, *head, 0.55), 0.05, mould);
            add(*head, *head, 0.105, mould);
        }
    }
    for (auto [s, e, w] : {std::tuple{LShoulder, LElbow, LWrist}, std::tuple{RShoulder, RElbow, RWrist}}) {
        if (!good(s) || !good(e)) continue;
        const V S = at(s), E = at(e);
        add(S, lerp(S, E, 0.5), 0.058, shirt);        // sleeve
        add(lerp(S, E, 0.5), E, 0.048, mould);
        if (good(w)) {
            const V W = at(w);
            add(E, W, 0.040, mould);
            add(W, W, 0.045, mould);
        }
    }
    for (auto [h, k, a] : {std::tuple{LHip, LKnee, LAnkle}, std::tuple{RHip, RKnee, RAnkle}}) {
        if (!good(h) || !good(k)) continue;
        const V H = at(h), K = at(k);
        add(H, lerp(H, K, 0.45), 0.088, shorts);
        add(lerp(H, K, 0.45), K, 0.068, mould);
        if (good(a)) {
            const V A = at(a);
            add(K, lerp(K, A, 0.2), 0.058, mould);
            add(lerp(K, A, 0.2), A, 0.052, socks);
            // Boot: straight down from the ankle to the grass. COCO-17 has no
            // toe point, so its direction is not known and is not guessed.
            add(A, V(A[0], A[1], 0.045), 0.05, boot);
        }
    }

    trace(panel, parts, view);
}

void renderBody(cv::Mat& panel, const SkeletonBody& body, const Kit& kit, const BodyView& view) {
    using hm::Joint;
    auto at = [&](Joint j) {
        const auto& v = body.joints[static_cast<std::size_t>(j)];
        return V(v.x, v.y, v.z);
    };
    auto vec = [](const hm::Vec3& v) { return V(v.x, v.y, v.z); };
    auto lerp = [](const V& a, const V& b, double t) { return a + (b - a) * t; };
    const V mould(0.70, 0.70, 0.68), boot(0.13, 0.13, 0.14);
    const V shirt = albedo(kit.shirt), shorts = albedo(kit.shorts), socks = albedo(kit.socks);
    std::vector<Capsule> parts;
    auto add = [&](const V& a, const V& b, double r, const V& colour) { parts.push_back({a, b, r, colour}); };

    // Trunk: up the spine, with the shirt filled out between the shoulder
    // joints and the hip joints.
    const V hips = at(Joint::Hips), chest = at(Joint::Spine2), neck = at(Joint::Neck);
    const V ls = at(Joint::LeftArm), rs = at(Joint::RightArm);
    const V lh = at(Joint::LeftUpLeg), rh = at(Joint::RightUpLeg);
    add(lerp(hips, chest, 0.05), at(Joint::Spine1), 0.125, shirt);
    add(at(Joint::Spine1), lerp(chest, neck, 0.2), 0.13, shirt);
    add(lerp(ls, rs, 0.08), lerp(rs, ls, 0.08), 0.075, shirt);   // shoulder line
    add(lerp(ls, lh, 0.1), lerp(lh, ls, 0.15), 0.09, shirt);     // flanks
    add(lerp(rs, rh, 0.1), lerp(rh, rs, 0.15), 0.09, shirt);
    add(at(Joint::LeftShoulder), ls, 0.065, shirt);              // collarbones
    add(at(Joint::RightShoulder), rs, 0.065, shirt);
    add(lh, rh, 0.10, shorts);                                    // pelvis
    // Neck and head. The model's head joint is at the base of the skull; the
    // head is centred halfway to the top of the head when that is known.
    const V head = at(Joint::Head);
    const V centre = body.headTop ? lerp(head, vec(*body.headTop), 0.45) : head + V(0, 0, 0.09);
    add(neck, head, 0.052, mould);
    add(centre, centre, 0.105, mould);

    for (auto [s, e, w] : {std::tuple{Joint::LeftArm, Joint::LeftForeArm, Joint::LeftHand},
                           std::tuple{Joint::RightArm, Joint::RightForeArm, Joint::RightHand}}) {
        const V S = at(s), E = at(e), W = at(w);
        add(S, lerp(S, E, 0.5), 0.058, shirt);   // sleeve
        add(lerp(S, E, 0.5), E, 0.048, mould);
        add(E, W, 0.040, mould);
        add(W, W, 0.045, mould);
    }
    for (auto [h, k, a, t, end] :
         {std::tuple{Joint::LeftUpLeg, Joint::LeftLeg, Joint::LeftFoot, Joint::LeftToeBase, body.leftToeEnd},
          std::tuple{Joint::RightUpLeg, Joint::RightLeg, Joint::RightFoot, Joint::RightToeBase, body.rightToeEnd}}) {
        const V H = at(h), K = at(k), A = at(a), T = at(t);
        add(H, lerp(H, K, 0.45), 0.088, shorts);
        add(lerp(H, K, 0.45), K, 0.068, mould);
        add(K, lerp(K, A, 0.2), 0.058, mould);
        add(lerp(K, A, 0.2), A, 0.052, socks);
        // Boot along the measured foot: heel below the ankle, then ankle to
        // the ball of the foot, then on to the toe tip.
        const V along = unit(T - A);
        V down = V(0, 0, -1) - along * dot(V(0, 0, -1), along);
        down = dot(down, down) > 1e-9 ? unit(down) : V(0, 0, -1);
        add(A + down * 0.045 - along * 0.03, A, 0.05, boot);
        add(A, T, 0.048, boot);
        if (end) add(T, vec(*end), 0.038, boot);
    }
    trace(panel, parts, view);
}

} // namespace preview
