#include "PlayerModel.h"
#include "SurfaceConstraints.h"
#include "RotationSkin.h"

#include <nlohmann/json.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>

namespace preview {
namespace {

using json = nlohmann::json;
using V = cv::Vec3d;
using M3 = cv::Matx33d;
using M4 = cv::Matx44d;

// Kinetica's joints (core/Types.h), then the end points where the last bone of
// each chain stops.
enum : int {
    Hips, Spine, Spine1, Spine2, Neck, Head,
    LShoulder, LArm, LForeArm, LHand, RShoulder, RArm, RForeArm, RHand,
    LUpLeg, LLeg, LFoot, LToe, RUpLeg, RLeg, RFoot, RToe,
    HeadTop, LeftHandEnd, RightHandEnd, LeftToeEnd, RightToeEnd, PointCount
};
constexpr const char* kEndNames[] = {"HeadTop", "LeftHandEnd", "RightHandEnd", "LeftToeEnd", "RightToeEnd"};

/// The point each joint's bone aims at.
constexpr int kAim[hm::JOINT_COUNT] = {
    Spine, Spine1, Spine2, Neck, Head, HeadTop,
    LArm, LForeArm, LHand, LeftHandEnd, RArm, RForeArm, RHand, RightHandEnd,
    LLeg, LFoot, LToe, LeftToeEnd, RLeg, RFoot, RToe, RightToeEnd};

// COCO-17.
enum : int {
    kNose, kLEye, kREye, kLEar, kREar, kLShoulder, kRShoulder, kLElbow, kRElbow,
    kLWrist, kRWrist, kLHip, kRHip, kLKnee, kRKnee, kLAnkle, kRAnkle
};
constexpr float kConfident = 0.3f;   // the rule the skeleton panel and capsule body use

// glTF constants.
constexpr int kRepeat = 10497, kClamp = 33071, kMirror = 33648;

[[noreturn]] void refuse(const std::string& path, const std::string& why) {
    throw std::runtime_error("Cannot use player model " + path + ": " + why);
}

double length(const V& v) { return std::sqrt(v.dot(v)); }

std::optional<V> unitOf(const V& v) {
    const double n = length(v);
    if (!(n > 1e-9)) return std::nullopt;
    return v / n;
}

/// Distance from p to the segment a-b.
double fromSegment(const V& p, const V& a, const V& b) {
    const V d = b - a;
    const double len2 = d.dot(d);
    const double t = len2 > 0 ? std::clamp((p - a).dot(d) / len2, 0.0, 1.0) : 0.0;
    return length(p - (a + t * d));
}

/// True when m is a proper rotation (orthonormal, no mirror) to 1e-6.
bool isRotation(const cv::Matx33d& m) {
    const cv::Matx33d e = m.t() * m - cv::Matx33d::eye();
    double worst = 0;
    for (int i = 0; i < 9; ++i) worst = std::max(worst, std::abs(e.val[i]));
    return worst < 1e-6 && cv::determinant(m) > 0;
}

/// A rigid transform as a unit dual quaternion: real part the turn (w, x, y, z),
/// dual part half the move times the turn. Weighted sums are normalised by the
/// real part's length before use (Kavan, Collins, Zara and O'Sullivan 2007).
struct DualQuaternion {
    cv::Vec4d real{0, 0, 0, 0}, dual{0, 0, 0, 0};

    static cv::Vec4d product(const cv::Vec4d& a, const cv::Vec4d& b) {
        return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
    }
    static DualQuaternion of(const cv::Matx33d& r, const V& t) {
        // Shepperd's method: start from the largest of w, x, y, z.
        const double tr = r(0, 0) + r(1, 1) + r(2, 2);
        cv::Vec4d q;
        if (tr >= r(0, 0) && tr >= r(1, 1) && tr >= r(2, 2)) {
            const double s = 2 * std::sqrt(std::max(1 + tr, 0.0));
            q = {s / 4, (r(2, 1) - r(1, 2)) / s, (r(0, 2) - r(2, 0)) / s, (r(1, 0) - r(0, 1)) / s};
        } else if (r(0, 0) >= r(1, 1) && r(0, 0) >= r(2, 2)) {
            const double s = 2 * std::sqrt(std::max(1 + r(0, 0) - r(1, 1) - r(2, 2), 0.0));
            q = {(r(2, 1) - r(1, 2)) / s, s / 4, (r(0, 1) + r(1, 0)) / s, (r(0, 2) + r(2, 0)) / s};
        } else if (r(1, 1) >= r(2, 2)) {
            const double s = 2 * std::sqrt(std::max(1 - r(0, 0) + r(1, 1) - r(2, 2), 0.0));
            q = {(r(0, 2) - r(2, 0)) / s, (r(0, 1) + r(1, 0)) / s, s / 4, (r(1, 2) + r(2, 1)) / s};
        } else {
            const double s = 2 * std::sqrt(std::max(1 - r(0, 0) - r(1, 1) + r(2, 2), 0.0));
            q = {(r(1, 0) - r(0, 1)) / s, (r(0, 2) + r(2, 0)) / s, (r(1, 2) + r(2, 1)) / s, s / 4};
        }
        q *= 1.0 / cv::norm(q);
        DualQuaternion d;
        d.real = q;
        d.dual = product(cv::Vec4d(0, t[0], t[1], t[2]), q) * 0.5;
        return d;
    }
    void add(const DualQuaternion& d, double w) {
        real += d.real * w;
        dual += d.dual * w;
    }
    V turn(const V& x) const {
        const double len = cv::norm(real);
        const cv::Vec4d q = real * (1.0 / len);
        const V u(q[1], q[2], q[3]);
        return x + 2.0 * u.cross(u.cross(x) + q[0] * x);
    }
    V apply(const V& x) const {
        const double len = cv::norm(real);
        const cv::Vec4d q = real * (1.0 / len), e = dual * (1.0 / len);
        const V u(q[1], q[2], q[3]), ue(e[1], e[2], e[3]);
        const V move = 2.0 * (q[0] * ue - e[0] * u + u.cross(ue));
        return turn(x) + move;
    }
};

V unit(const V& v) { return v / length(v); }

M3 skew(const V& v) { return M3(0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0); }

M3 axisAngle(const V& axis, double angle) {
    const M3 K = skew(axis);
    return M3::eye() + K * std::sin(angle) + K * K * (1.0 - std::cos(angle));
}

/// The smallest rotation that turns unit vector `a` onto unit vector `b`.
M3 swing(const V& a, const V& b) {
    const double c = a.dot(b);
    if (c < -1.0 + 1e-9) {
        const V axis = a.cross(std::abs(a[0]) < 0.9 ? V(1, 0, 0) : V(0, 1, 0));
        return axisAngle(unit(axis), CV_PI);
    }
    const M3 K = skew(a.cross(b));
    return M3::eye() + K + K * K * (1.0 / (1.0 + c));
}

/// An orthonormal frame: first column along `primary`, second the part of
/// `secondary` square to it.
std::optional<M3> frame(const V& primary, const V& secondary) {
    const auto p = unitOf(primary);
    if (!p) return std::nullopt;
    const auto s = unitOf(secondary - *p * secondary.dot(*p));
    if (!s) return std::nullopt;
    const V t = p->cross(*s);
    return M3((*p)[0], (*s)[0], t[0], (*p)[1], (*s)[1], t[1], (*p)[2], (*s)[2], t[2]);
}


double smoothstep(double from, double to, double x) {
    const double t = std::clamp((x - from) / (to - from), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// ---------------------------------------------------------------------------
// Reading the .glb
// ---------------------------------------------------------------------------

struct Glb {
    json doc;
    std::string bin;
};

Glb readGlb(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) refuse(path, "the file cannot be opened");
    const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u32 = [&](std::size_t at) {
        std::uint32_t v;
        std::memcpy(&v, data.data() + at, 4);
        return v;
    };
    if (data.size() < 20 || data.compare(0, 4, "glTF") != 0) refuse(path, "it is not a glTF binary (.glb) file");
    if (u32(4) != 2) refuse(path, "it is not glTF version 2");
    Glb glb;
    bool haveJson = false;
    const std::size_t end = std::min<std::size_t>(u32(8), data.size());
    for (std::size_t at = 12; at + 8 <= end;) {
        const std::size_t size = u32(at);
        const std::uint32_t kind = u32(at + 4);
        if (at + 8 + size > end) refuse(path, "the file is cut short");
        if (kind == 0x4E4F534Au) {   // "JSON"
            glb.doc = json::parse(data.begin() + static_cast<std::ptrdiff_t>(at + 8),
                                  data.begin() + static_cast<std::ptrdiff_t>(at + 8 + size));
            haveJson = true;
        } else if (kind == 0x004E4942u) {   // "BIN\0"
            glb.bin = data.substr(at + 8, size);
        }
        at += 8 + size;
    }
    if (!haveJson) refuse(path, "it has no glTF description");
    return glb;
}

struct Accessor {
    std::vector<double> values;
    int count = 0, width = 0;
    double at(int i, int k) const { return values[static_cast<std::size_t>(i) * width + k]; }
};

Accessor readAccessor(const Glb& glb, int index, const std::string& path) {
    const json& a = glb.doc.at("accessors").at(index);
    if (a.contains("sparse")) refuse(path, "it uses sparse accessors; export it again without them");
    if (!a.contains("bufferView")) refuse(path, "an accessor has no data");
    static const std::map<std::string, int> widths{{"SCALAR", 1}, {"VEC2", 2}, {"VEC3", 3}, {"VEC4", 4}, {"MAT4", 16}};
    const auto width = widths.find(a.at("type").get<std::string>());
    if (width == widths.end()) refuse(path, "an accessor has an unsupported type");
    const int type = a.at("componentType").get<int>();
    const int size = type == 5126 || type == 5125 ? 4 : type == 5123 || type == 5122 ? 2 : 1;
    if (type != 5120 && type != 5121 && type != 5122 && type != 5123 && type != 5125 && type != 5126)
        refuse(path, "an accessor has an unknown number type");
    const int count = a.at("count").get<int>();
    const json& view = glb.doc.at("bufferViews").at(a.at("bufferView").get<int>());
    if (view.value("buffer", 0) != 0) refuse(path, "its data is not all inside the .glb");
    const std::size_t offset = view.value("byteOffset", std::size_t{0}) + a.value("byteOffset", std::size_t{0});
    const std::size_t packed = static_cast<std::size_t>(size) * width->second;
    const std::size_t stride = view.value("byteStride", std::size_t{0}) ? view["byteStride"].get<std::size_t>() : packed;
    if (count < 0 || (count > 0 && offset + stride * (count - 1) + packed > glb.bin.size()))
        refuse(path, "an accessor runs past the end of the data");
    const bool normalized = a.value("normalized", false);
    Accessor out{std::vector<double>(static_cast<std::size_t>(count) * width->second), count, width->second};
    for (int i = 0; i < count; ++i)
        for (int k = 0; k < out.width; ++k) {
            const char* p = glb.bin.data() + offset + stride * i + static_cast<std::size_t>(size) * k;
            double v = 0;
            switch (type) {
                case 5126: { float f; std::memcpy(&f, p, 4); v = f; break; }
                case 5125: { std::uint32_t u; std::memcpy(&u, p, 4); v = u; break; }
                case 5123: { std::uint16_t u; std::memcpy(&u, p, 2); v = normalized ? u / 65535.0 : u; break; }
                case 5122: { std::int16_t s; std::memcpy(&s, p, 2); v = normalized ? std::max(s / 32767.0, -1.0) : s; break; }
                case 5121: { const auto u = static_cast<std::uint8_t>(*p); v = normalized ? u / 255.0 : u; break; }
                default: { const auto s = static_cast<std::int8_t>(*p); v = normalized ? std::max(s / 127.0, -1.0) : s; }
            }
            out.values[static_cast<std::size_t>(i) * out.width + k] = v;
        }
    return out;
}

M4 localMatrix(const json& node) {
    if (node.contains("matrix")) {
        const auto m = node["matrix"].get<std::vector<double>>();
        M4 out;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) out(r, c) = m.at(static_cast<std::size_t>(c) * 4 + r);
        return out;
    }
    const auto t = node.value("translation", std::vector<double>{0, 0, 0});
    const auto q = node.value("rotation", std::vector<double>{0, 0, 0, 1});
    const auto s = node.value("scale", std::vector<double>{1, 1, 1});
    const double x = q.at(0), y = q.at(1), z = q.at(2), w = q.at(3);
    const M3 r(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
               2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
               2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y));
    M4 out = M4::eye();
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) out(i, k) = r(i, k) * s.at(k);
        out(i, 3) = t.at(i);
    }
    return out;
}

V transformPoint(const M4& m, const V& p) {
    return V(m(0, 0) * p[0] + m(0, 1) * p[1] + m(0, 2) * p[2] + m(0, 3),
             m(1, 0) * p[0] + m(1, 1) * p[1] + m(1, 2) * p[2] + m(1, 3),
             m(2, 0) * p[0] + m(2, 1) * p[1] + m(2, 2) * p[2] + m(2, 3));
}

M3 linearPart(const M4& m) {
    return M3(m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), m(2, 0), m(2, 1), m(2, 2));
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------

struct Texture {
    std::vector<cv::Mat> levels;   ///< CV_8UC4 BGRA, each half the size of the last
    int wrapS = kRepeat, wrapT = kRepeat;
};

struct Material {
    int texture = -1;
    int texCoord = 0;
    cv::Vec4f factor{1, 1, 1, 1};   ///< BGRA
    bool masked = false;            ///< see-through where the texture's alpha is low (hair)
    float cutoff = 0.5f;
};

int wrapIndex(int i, int n, int mode) {
    if (mode == kClamp) return std::clamp(i, 0, n - 1);
    if (mode == kMirror) {
        const int p = ((i % (2 * n)) + 2 * n) % (2 * n);
        return p < n ? p : 2 * n - 1 - p;
    }
    return ((i % n) + n) % n;
}

cv::Vec4f bilinear(const cv::Mat& image, double u, double v, int wrapS, int wrapT) {
    if (!std::isfinite(u) || !std::isfinite(v)) u = v = 0;
    // Keep huge coordinates from overflowing; repeating textures are periodic.
    if (wrapS != kClamp) u -= std::floor(u / 2.0) * 2.0;
    if (wrapT != kClamp) v -= std::floor(v / 2.0) * 2.0;
    const double x = std::clamp(u, -4.0, 4.0) * image.cols - 0.5, y = std::clamp(v, -4.0, 4.0) * image.rows - 0.5;
    const double fx0 = std::floor(x), fy0 = std::floor(y);
    const int x0 = static_cast<int>(fx0), y0 = static_cast<int>(fy0);
    const float fx = static_cast<float>(x - fx0), fy = static_cast<float>(y - fy0);
    const int xa = wrapIndex(x0, image.cols, wrapS), xb = wrapIndex(x0 + 1, image.cols, wrapS);
    const int ya = wrapIndex(y0, image.rows, wrapT), yb = wrapIndex(y0 + 1, image.rows, wrapT);
    auto px = [&](int xi, int yi) {
        const auto& p = image.at<cv::Vec4b>(yi, xi);
        return cv::Vec4f(p[0], p[1], p[2], p[3]);
    };
    const cv::Vec4f top = px(xa, ya) * (1 - fx) + px(xb, ya) * fx;
    const cv::Vec4f bottom = px(xa, yb) * (1 - fx) + px(xb, yb) * fx;
    return (top * (1 - fy) + bottom * fy) * (1.0f / 255.0f);
}

/// Colour and alpha (0..1, BGRA), filtered between the two mip levels nearest
/// `lod` so a detailed texture does not shimmer when drawn small.
cv::Vec4f sample(const Texture& t, double u, double v, double lod) {
    const int last = static_cast<int>(t.levels.size()) - 1;
    lod = std::clamp(lod, 0.0, static_cast<double>(last));
    const int level = static_cast<int>(lod);
    const float f = static_cast<float>(lod - level);
    cv::Vec4f c = bilinear(t.levels[level], u, v, t.wrapS, t.wrapT);
    if (f > 0.02f && level < last) c = c * (1 - f) + bilinear(t.levels[level + 1], u, v, t.wrapS, t.wrapT) * f;
    return c;
}

Texture decodeTexture(const Glb& glb, const json& texture, const std::string& path) {
    Texture out;
    if (!texture.contains("source")) refuse(path, "a texture has no image");
    const json& image = glb.doc.at("images").at(texture["source"].get<int>());
    if (!image.contains("bufferView")) refuse(path, "a texture is kept in a separate file; export a single .glb");
    const json& view = glb.doc.at("bufferViews").at(image["bufferView"].get<int>());
    const std::size_t offset = view.value("byteOffset", std::size_t{0}), size = view.at("byteLength").get<std::size_t>();
    if (offset + size > glb.bin.size()) refuse(path, "a texture runs past the end of the data");
    const std::vector<uchar> bytes(glb.bin.begin() + static_cast<std::ptrdiff_t>(offset),
                                   glb.bin.begin() + static_cast<std::ptrdiff_t>(offset + size));
    cv::Mat decoded = cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
    if (decoded.empty()) refuse(path, "a texture image could not be decoded (" + image.value("mimeType", std::string("unknown type")) + ")");
    if (decoded.depth() == CV_16U) decoded.convertTo(decoded, CV_8U, 1.0 / 257.0);
    if (decoded.depth() != CV_8U) refuse(path, "a texture image has an unsupported pixel format");
    cv::Mat bgra;
    if (decoded.channels() == 1) cv::cvtColor(decoded, bgra, cv::COLOR_GRAY2BGRA);
    else if (decoded.channels() == 3) cv::cvtColor(decoded, bgra, cv::COLOR_BGR2BGRA);
    else if (decoded.channels() == 4) bgra = decoded;
    else refuse(path, "a texture image has an unsupported number of channels");
    out.levels.push_back(bgra);
    while (out.levels.back().cols > 1 || out.levels.back().rows > 1) {
        const cv::Mat& last = out.levels.back();
        cv::Mat next;
        cv::resize(last, next, cv::Size(std::max(1, last.cols / 2), std::max(1, last.rows / 2)), 0, 0, cv::INTER_AREA);
        out.levels.push_back(next);
    }
    if (texture.contains("sampler")) {
        const json& sampler = glb.doc.at("samplers").at(texture["sampler"].get<int>());
        out.wrapS = sampler.value("wrapS", kRepeat);
        out.wrapT = sampler.value("wrapT", kRepeat);
    }
    return out;
}

struct Triangle {
    std::array<std::uint32_t, 3> v;
    int material;
    float texels;   ///< area of the triangle on its texture, in full-size texels
};

/// Everything read from the file.
struct DetailBone {
    std::string name, aimName;
    int parent, owner;
    V rest, aim;
};
struct ModelData {
    std::vector<DetailBone> detail;
    std::vector<cv::Vec3f> rest, restNormals;
    std::vector<cv::Vec2f> uv;
    std::vector<std::array<std::uint8_t, 4>> joints;   ///< Kinetica joint of each influence
    std::vector<cv::Vec4f> weights;
    std::vector<std::uint8_t> dominant;                ///< the joint each vertex follows most
    std::vector<float> restThickness;                  ///< shared skin's distance from its main bone, else -1
    std::vector<Triangle> triangles;
    std::vector<Material> materials;
    std::vector<Texture> textures;
    RestRig rig;
    SurfaceConstraints surface;
    std::unique_ptr<RotationSkin> rotationSkin;
    double height = 0;
};

void load(ModelData& m, const std::string& path) {
    const Glb glb = readGlb(path);
    const json& doc = glb.doc;
    if (doc.contains("extensionsRequired") && !doc["extensionsRequired"].empty())
        refuse(path, "it needs glTF extensions; export it again without mesh or texture compression");
    if (!doc.contains("skins") || doc["skins"].empty())
        refuse(path, "it has no skeleton; give it one with tools/rig_player_model.py first");
    const json& skin = doc["skins"][0];
    const json& nodes = doc.at("nodes");

    // Every node's place in the model.
    std::vector<int> parent(nodes.size(), -1);
    for (std::size_t i = 0; i < nodes.size(); ++i)
        for (int c : nodes[i].value("children", std::vector<int>{})) parent.at(static_cast<std::size_t>(c)) = static_cast<int>(i);
    std::vector<M4> world(nodes.size(), M4::eye());
    std::vector<char> seen(nodes.size(), 0);
    std::function<void(int, const M4&)> walk = [&](int i, const M4& above) {
        if (seen.at(static_cast<std::size_t>(i))) refuse(path, "its node tree has a loop");
        seen[static_cast<std::size_t>(i)] = 1;
        world[static_cast<std::size_t>(i)] = above * localMatrix(nodes[static_cast<std::size_t>(i)]);
        for (int c : nodes[static_cast<std::size_t>(i)].value("children", std::vector<int>{})) walk(c, world[static_cast<std::size_t>(i)]);
    };
    for (std::size_t i = 0; i < nodes.size(); ++i)
        if (parent[i] < 0) walk(static_cast<int>(i), M4::eye());

    // Kinetica's joints, by name.
    const auto skinJoints = skin.at("joints").get<std::vector<int>>();
    std::vector<int> toKinetica(skinJoints.size(), -1);
    std::array<int, hm::JOINT_COUNT> slotOf;
    slotOf.fill(-1);
    for (std::size_t k = 0; k < skinJoints.size(); ++k) {
        const std::string name = nodes.at(static_cast<std::size_t>(skinJoints[k])).value("name", std::string());
        for (int j = 0; j < hm::JOINT_COUNT; ++j)
            if (name == hm::JOINT_NAMES[j]) toKinetica[k] = j, slotOf[j] = static_cast<int>(k);
    }
    for (int j = 0; j < hm::JOINT_COUNT; ++j)
        if (slotOf[j] < 0)
            refuse(path, std::string("its skeleton has no joint named ") + hm::JOINT_NAMES[j] +
                             "; it needs Kinetica's 22 joint names, which tools/rig_player_model.py writes");

    // The mesh was bound with the skeleton in one pose; the bones must be in
    // that pose now, so every joint agrees on where the mesh sits.
    std::vector<M4> inverseBind(skinJoints.size(), M4::eye());
    if (skin.contains("inverseBindMatrices")) {
        const Accessor ibm = readAccessor(glb, skin["inverseBindMatrices"].get<int>(), path);
        if (ibm.width != 16 || ibm.count != static_cast<int>(skinJoints.size()))
            refuse(path, "its skeleton's bind matrices do not match its joints");
        for (std::size_t k = 0; k < skinJoints.size(); ++k)
            for (int c = 0; c < 4; ++c)
                for (int r = 0; r < 4; ++r) inverseBind[k](r, c) = ibm.at(static_cast<int>(k), c * 4 + r);
    }
    const M4 bind = world[static_cast<std::size_t>(skinJoints[static_cast<std::size_t>(slotOf[Hips])])] *
                    inverseBind[static_cast<std::size_t>(slotOf[Hips])];
    for (int j = 0; j < hm::JOINT_COUNT; ++j) {
        const auto k = static_cast<std::size_t>(slotOf[j]);
        const M4 other = world[static_cast<std::size_t>(skinJoints[k])] * inverseBind[k];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                if (std::abs(other(r, c) - bind(r, c)) > 1e-3)
                    refuse(path, "its skeleton is not in the pose the mesh was bound in");
        const M4& w = world[static_cast<std::size_t>(skinJoints[k])];
        m.rig.joints[static_cast<std::size_t>(j)] = V(w(0, 3), w(1, 3), w(2, 3));
    }
    for (int e = 0; e < PointCount - hm::JOINT_COUNT; ++e)
        for (std::size_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].value("name", std::string()) == kEndNames[e]) {
                m.rig.ends[static_cast<std::size_t>(e)] = V(world[i](0, 3), world[i](1, 3), world[i](2, 3));
            }

    // The player extension has a fixed semantic order independent of glTF skin slots.
    auto findNode = [&](const std::string& name) {
        for (std::size_t i=0;i<nodes.size();++i)
            if (nodes[i].value("name", "") == name) return static_cast<int>(i);
        return -1;
    };
    if (findNode("LeftForeArmTwist") >= 0 || findNode("RightForeArmTwist") >= 0) {
        auto position = [&](int i) {
            const auto& w = world.at(i);
            return V(w(0,3), w(1,3), w(2,3));
        };
        auto add = [&](const std::string& name, const std::string& aim, int up, int owner, bool helper) {
            const int node = findNode(name), end = findNode(aim);
            const int parentNode = up < hm::JOINT_COUNT ? skinJoints[slotOf[up]] :
                findNode(m.detail.at(up-hm::JOINT_COUNT).name);
            auto slot = std::find(skinJoints.begin(),skinJoints.end(),node);
            if (node<0 || end<0 || slot==skinJoints.end() || parent[node]!=parentNode ||
                (!helper && parent[end]!=node) || cv::norm(position(node)-position(end))<1e-5)
                refuse(path,"bad hand chain at "+name);
            const auto k = slot-skinJoints.begin();
            if (cv::norm(world[node]*inverseBind[k]-bind)>1e-3) refuse(path,"bad bind for "+name);
            toKinetica[k] = static_cast<int>(hm::JOINT_COUNT + m.detail.size());
            m.detail.push_back({name,aim,up,owner,position(node),position(end)});
        };
        for (int hand : {LHand,RHand}) {
            const std::string side = hand==LHand ? "Left" : "Right";
            add(side+"ForeArmTwist",side+"Hand",hand-1,hand-1,true);
            for (const char* digit : {"Thumb","Index","Middle","Ring","Pinky"}) {
                const auto prefix = side+"Hand"+digit;
                for (int k=1;k<=3;++k)
                    add(prefix+std::to_string(k),prefix+(k==3?"End":std::to_string(k+1)),
                        k==1 ? hand : static_cast<int>(hm::JOINT_COUNT + m.detail.size()-1),hand,false);
            }
        }
    }

    // Materials and their textures.
    if (doc.contains("textures"))
        for (const json& t : doc["textures"]) m.textures.push_back(decodeTexture(glb, t, path));
    if (doc.contains("materials"))
        for (const json& mj : doc["materials"]) {
            Material mat;
            if (mj.contains("pbrMetallicRoughness")) {
                const json& pbr = mj["pbrMetallicRoughness"];
                if (pbr.contains("baseColorFactor")) {
                    const auto f = pbr["baseColorFactor"].get<std::vector<float>>();
                    if (f.size() == 4) mat.factor = cv::Vec4f(f[2], f[1], f[0], f[3]);
                }
                if (pbr.contains("baseColorTexture")) {
                    mat.texture = pbr["baseColorTexture"].at("index").get<int>();
                    mat.texCoord = pbr["baseColorTexture"].value("texCoord", 0);
                    if (mat.texture < 0 || mat.texture >= static_cast<int>(m.textures.size()))
                        refuse(path, "a material names a texture that does not exist");
                }
            }
            const std::string mode = mj.value("alphaMode", std::string("OPAQUE"));
            mat.masked = mode != "OPAQUE";
            if (mode == "MASK") mat.cutoff = mj.value("alphaCutoff", 0.5f);
            m.materials.push_back(mat);
        }
    m.materials.push_back(Material{});   // for primitives with no material: plain grey
    m.materials.back().factor = cv::Vec4f(0.7f, 0.7f, 0.7f, 1.0f);
    const int plain = static_cast<int>(m.materials.size()) - 1;

    // The meshes, placed where the skeleton is.
    const M3 bindLinear = linearPart(bind);
    const M3 bindNormals = bindLinear.inv().t();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const json& node = nodes[i];
        if (!node.contains("mesh")) continue;
        const std::string name = node.value("name", "mesh " + std::to_string(i));
        if (!node.contains("skin")) refuse(path, "mesh '" + name + "' is not tied to the skeleton");
        if (node["skin"].get<int>() != 0) refuse(path, "it has more than one skeleton");
        for (const json& prim : doc.at("meshes").at(node["mesh"].get<std::size_t>()).at("primitives")) {
            if (prim.value("mode", 4) != 4) refuse(path, "mesh '" + name + "' is not made of triangles");
            if (prim.contains("targets") && !prim["targets"].empty()) refuse(path, "mesh '" + name + "' has morph targets");
            const json& attrs = prim.at("attributes");
            if (!attrs.contains("POSITION") || !attrs.contains("JOINTS_0") || !attrs.contains("WEIGHTS_0"))
                refuse(path, "mesh '" + name + "' has no skin weights");
            const int material = prim.contains("material") ? prim["material"].get<int>() : plain;
            if (material < 0 || material >= static_cast<int>(m.materials.size()))
                refuse(path, "mesh '" + name + "' names a material that does not exist");
            const Accessor pos = readAccessor(glb, attrs["POSITION"].get<int>(), path);
            const Accessor jnt = readAccessor(glb, attrs["JOINTS_0"].get<int>(), path);
            const Accessor wgt = readAccessor(glb, attrs["WEIGHTS_0"].get<int>(), path);
            const int n = pos.count;
            if (pos.width != 3 || jnt.width != 4 || wgt.width != 4 || jnt.count != n || wgt.count != n)
                refuse(path, "mesh '" + name + "' has mismatched vertex data");
            std::optional<Accessor> nrm, tex;
            if (attrs.contains("NORMAL")) nrm = readAccessor(glb, attrs["NORMAL"].get<int>(), path);
            const std::string uvName = "TEXCOORD_" + std::to_string(m.materials[static_cast<std::size_t>(material)].texCoord);
            if (attrs.contains(uvName)) tex = readAccessor(glb, attrs[uvName].get<int>(), path);
            if ((nrm && (nrm->count != n || nrm->width != 3)) || (tex && (tex->count != n || tex->width != 2)))
                refuse(path, "mesh '" + name + "' has mismatched vertex data");
            std::vector<std::uint32_t> index;
            if (prim.contains("indices")) {
                const Accessor idx = readAccessor(glb, prim["indices"].get<int>(), path);
                for (double v : idx.values) {
                    if (v < 0 || v >= n) refuse(path, "mesh '" + name + "' points at a vertex that does not exist");
                    index.push_back(static_cast<std::uint32_t>(v));
                }
            } else {
                for (int v = 0; v < n; ++v) index.push_back(static_cast<std::uint32_t>(v));
            }
            if (index.size() % 3) refuse(path, "mesh '" + name + "' has a broken triangle list");

            const auto base = static_cast<std::uint32_t>(m.rest.size());
            for (int v = 0; v < n; ++v) {
                const V p = transformPoint(bind, V(pos.at(v, 0), pos.at(v, 1), pos.at(v, 2)));
                m.rest.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
                V nv(0, 0, 0);
                if (nrm) nv = unitOf(bindNormals * V(nrm->at(v, 0), nrm->at(v, 1), nrm->at(v, 2))).value_or(V(0, 0, 0));
                m.restNormals.emplace_back(static_cast<float>(nv[0]), static_cast<float>(nv[1]), static_cast<float>(nv[2]));
                m.uv.emplace_back(tex ? static_cast<float>(tex->at(v, 0)) : 0.f, tex ? static_cast<float>(tex->at(v, 1)) : 0.f);
                std::array<std::uint8_t, 4> js{};
                cv::Vec4f ws;
                float total = 0;
                for (int k = 0; k < 4; ++k) {
                    ws[k] = static_cast<float>(std::max(0.0, wgt.at(v, k)));
                    const int slot = static_cast<int>(jnt.at(v, k));
                    if (ws[k] > 0) {
                        if (slot < 0 || slot >= static_cast<int>(toKinetica.size()) || toKinetica[static_cast<std::size_t>(slot)] < 0)
                            refuse(path, "mesh '" + name + "' follows a bone that is not one of Kinetica's joints");
                        js[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(toKinetica[static_cast<std::size_t>(slot)]);
                    }
                    total += ws[k];
                }
                if (!(total > 1e-6f)) refuse(path, "mesh '" + name + "' has a vertex that follows no bone");
                ws *= 1.0f / total;
                m.joints.push_back(js);
                m.weights.push_back(ws);
            }
            if (!nrm) {   // no normals given: work them out from the faces
                for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
                    const auto& a = m.rest[base + index[t]];
                    const auto& b = m.rest[base + index[t + 1]];
                    const auto& c = m.rest[base + index[t + 2]];
                    const cv::Vec3f face = (b - a).cross(c - a);
                    for (int k = 0; k < 3; ++k) m.restNormals[base + index[t + static_cast<std::size_t>(k)]] += face;
                }
                for (std::size_t v = base; v < m.restNormals.size(); ++v) {
                    const float l = static_cast<float>(cv::norm(m.restNormals[v]));
                    if (l > 0) m.restNormals[v] *= 1.0f / l;
                }
            }
            for (std::size_t t = 0; t + 2 < index.size(); t += 3) {
                Triangle tri{{base + index[t], base + index[t + 1], base + index[t + 2]}, material, 0.f};
                const Material& mat = m.materials[static_cast<std::size_t>(material)];
                if (mat.texture >= 0) {
                    const cv::Mat& image = m.textures[static_cast<std::size_t>(mat.texture)].levels[0];
                    const cv::Vec2f e1 = m.uv[tri.v[1]] - m.uv[tri.v[0]], e2 = m.uv[tri.v[2]] - m.uv[tri.v[0]];
                    tri.texels = 0.5f * std::abs(e1[0] * e2[1] - e1[1] * e2[0]) * static_cast<float>(image.cols) *
                                 static_cast<float>(image.rows);
                }
                m.triangles.push_back(tri);
            }
        }
    }
    if (m.triangles.empty()) refuse(path, "it has no mesh");
    m.surface.prepare(m.rest, m.triangles);
    if (doc.contains("asset") && doc["asset"].contains("extras")) {
        const auto& extras = doc["asset"]["extras"];
        if (extras.is_object() && extras.contains("kineticaSkin") && extras["kineticaSkin"] == "fitted-kit-v1") {
            m.surface.orderForSkinning();
            m.rotationSkin = std::make_unique<RotationSkin>();
            m.rotationSkin->prepare(m.surface, .09);
        }
    }

    m.dominant.resize(m.rest.size());
    for (std::size_t v = 0; v < m.rest.size(); ++v) {
        int best = 0;
        for (int k = 1; k < 4; ++k)
            if (m.weights[v][k] > m.weights[v][best]) best = k;
        m.dominant[v] = m.joints[v][static_cast<std::size_t>(best)];
    }

    // A person, in metres, standing up in glTF's axes.
    float low = std::numeric_limits<float>::max(), high = std::numeric_limits<float>::lowest();
    for (const auto& p : m.rest) low = std::min(low, p[1]), high = std::max(high, p[1]);
    m.height = high - low;
    if (!(m.height > 1.0 && m.height < 2.6))
        refuse(path, "it is " + std::to_string(m.height) + " units tall; it must be a person in metres with Y up");
    const auto& J = m.rig.joints;
    if (!(J[Head][1] > J[Hips][1] && J[Hips][1] > J[LFoot][1]) || !(J[LUpLeg][0] > J[RUpLeg][0]) ||
        !(J[LToe][2] > J[LFoot][2]))
        refuse(path, "it must stand upright with Y up, facing +Z with its left side on +X, as glTF expects");
}

} // namespace

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

struct PlayerModel::Impl : ModelData {};

PlayerModel::PlayerModel(const std::string& path, RigMode mode, Skinning skinning)
    : impl_(std::make_unique<Impl>()), mode_(mode), skinning_(skinning) {
    try {
        load(*impl_, path);
    } catch (const json::exception& e) {
        refuse(path, std::string("its glTF description is not valid (") + e.what() + ")");
    }
}

PlayerModel::~PlayerModel() = default;

const std::array<cv::Vec3d, hm::JOINT_COUNT>& PlayerModel::restJoints() const { return impl_->rig.joints; }
const std::vector<cv::Vec3f>& PlayerModel::restPositions() const { return impl_->rest; }
double PlayerModel::height() const { return impl_->height; }

std::vector<std::string> PlayerModel::skinJointNames() const {
    std::vector<std::string> names(hm::JOINT_NAMES, hm::JOINT_NAMES + hm::JOINT_COUNT);
    for (const auto& b : impl_->detail) names.push_back(b.name);
    return names;
}

std::vector<int> PlayerModel::skinJointParents() const {
    std::vector<int> parents(hm::JOINT_PARENT, hm::JOINT_PARENT + hm::JOINT_COUNT);
    for (const auto& b : impl_->detail) parents.push_back(b.parent);
    return parents;
}
std::size_t PlayerModel::triangleCount() const { return impl_->triangles.size(); }

// ---------------------------------------------------------------------------
// Posing
// ---------------------------------------------------------------------------

PoseTargets poseTargets(const SkeletonBody& body) {
    PoseTargets t;
    auto vec = [](const hm::Vec3& v) { return cv::Vec3d(v.x, v.y, v.z); };
    for (int j = 0; j < hm::JOINT_COUNT; ++j) t.joints[static_cast<std::size_t>(j)] = vec(body.joints[static_cast<std::size_t>(j)]);
    if (body.headTop) t.headTop = vec(*body.headTop);
    if (body.leftToeEnd) t.leftToeEnd = vec(*body.leftToeEnd);
    if (body.rightToeEnd) t.rightToeEnd = vec(*body.rightToeEnd);
    t.shown.fill(true);
    return t;
}

std::optional<PoseTargets> poseTargets(const hm::pitch::GroundedPose& body) {
    const auto& J = body.joints;
    auto good = [&](int i) { return J[static_cast<std::size_t>(i)].confidence >= kConfident; };
    auto at = [&](int i) {
        const auto& v = J[static_cast<std::size_t>(i)].position;
        return cv::Vec3d(v.x - body.groundMetres.x, v.y - body.groundMetres.y, v.z);
    };
    if (!(good(kLShoulder) && good(kRShoulder) && good(kLHip) && good(kRHip))) return std::nullopt;
    PoseTargets t;
    t.joints[LUpLeg] = at(kLHip);
    t.joints[RUpLeg] = at(kRHip);
    t.joints[LArm] = at(kLShoulder);
    t.joints[RArm] = at(kRShoulder);
    for (int j : {Hips, Spine, Spine1, Spine2, LShoulder, RShoulder}) t.shown[static_cast<std::size_t>(j)] = true;
    const bool head = good(kNose) || (good(kLEar) && good(kREar)) || (good(kLEye) && good(kREye));
    t.shown[Neck] = t.shown[Head] = head;
    struct Limb { int upper, lower, end; int k1, k2; };
    for (const Limb& limb : {Limb{LArm, LForeArm, LHand, kLElbow, kLWrist}, Limb{RArm, RForeArm, RHand, kRElbow, kRWrist},
                             Limb{LUpLeg, LLeg, LFoot, kLKnee, kLAnkle}, Limb{RUpLeg, RLeg, RFoot, kRKnee, kRAnkle}}) {
        if (!good(limb.k1)) continue;
        t.joints[static_cast<std::size_t>(limb.lower)] = at(limb.k1);
        t.shown[static_cast<std::size_t>(limb.upper)] = true;
        if (!good(limb.k2)) continue;
        t.joints[static_cast<std::size_t>(limb.end)] = at(limb.k2);
        t.shown[static_cast<std::size_t>(limb.lower)] = true;
        // The hand or foot below: drawn, at its rest angle to the forearm or shin.
        t.shown[static_cast<std::size_t>(limb.end)] = true;
        if (limb.end == LFoot) t.shown[LToe] = true;
        if (limb.end == RFoot) t.shown[RToe] = true;
    }
    return t;
}

namespace {
constexpr double degree = CV_PI / 180.0;

// Two-link IK in pitch space. Keep the measured bend as a prior so a
// difference in character height does not turn a standing pose into a squat.
void fitLimb(RigPose& pose, const RestRig& rig, int start, const V& goal) {
    const bool leg = start == LUpLeg || start == RUpLeg;
    const int mid = start + 1, end = mid + 1;
    auto& g = pose.rotations;
    const auto& p = pose.joints;
    const auto& r = rig.joints;
    const V a = r[mid] - r[start], b = r[end] - r[mid];
    const double l = length(a), m = length(b);
    const V upper = g[start] * unit(a), lower = g[mid] * unit(b);
    const V delta = goal - p[start];

    const double limit = (leg ? 155 : 150) * degree;
    const double prior = std::min(limit, std::acos(std::clamp(upper.dot(lower), -1., 1.)));
    if (prior < 1e-6) return; // No bend plane. Keep the straight C1 direction.
    const V original = l * upper + m * lower;
    const double weight = smoothstep(0, 15 * degree, prior);
    const V axis = unitOf((1 - weight) * original + weight * delta).value_or(upper);
    const double desired = std::acos(std::clamp((delta.dot(delta) - l * l - m * m) / (2 * l * m), -1., 1.));
    const double margin = std::min(8 * degree, prior * .5 * weight);
    const double bend = std::clamp(desired, prior - margin, std::min(limit, prior + margin));

    // The knee points forward, the elbow back. Transport that reference
    // with the parent, then allow the measured bend plane to turn around
    // the reach axis. A straight or folded chain has no reliable plane.
    const M3 parent = g[hm::JOINT_PARENT[start]];
    const V reference = swing(parent * V(0, -1, 0), axis) * parent * V(0, 0, leg ? 1 : -1);
    V pole = reference;
    if (const auto seen = unitOf(upper - axis * upper.dot(axis))) {
        const double roll = std::atan2(reference.cross(*seen).dot(axis), reference.dot(*seen));
        const double bound = (leg ? 70. : 150.) * degree;
        pole = axisAngle(axis, std::clamp(roll, -bound, bound)) * reference;
    }
    const double reach = std::sqrt(l * l + m * m + 2 * l * m*std::cos(bend));
    const double along = (l * l - m * m + reach * reach) / (2 * reach);
    const V elbow = along * axis + (l * m * std::sin(bend) / reach) * pole;
    g[start] = swing(upper, unit(elbow)) * g[start];
    g[mid] = swing(lower, unit(reach * axis - elbow)) * g[mid];
}

// Limit swing from the parent-relative bind direction. The incoming
// rotation here has only swing, so there is no independent twist to lose.
M3 limitedSwing(const M3& parent, const M3& proposed, const V& offset, double degrees) {
    const auto dir = unitOf(offset);
    if (!dir) return parent;
    const V a = parent * *dir, b = proposed * *dir;
    if (a.dot(b) >= std::cos(degrees * degree)) return proposed;
    const auto axis = unitOf(a.cross(b));
    if (!axis) return parent;
    return axisAngle(*axis, degrees * degree) * parent;
}
} // namespace

RigPose retarget(const RestRig& rig, const PoseTargets& targets, RigMode mode) {
    std::array<V, PointCount> R{};
    std::copy(rig.joints.begin(), rig.joints.end(), R.begin());
    for (std::size_t i = 0; i < rig.ends.size(); ++i)
        if (rig.ends[i]) R[hm::JOINT_COUNT + i] = *rig.ends[i];
    std::array<std::optional<V>, PointCount> T{};
    for (int j = 0; j < hm::JOINT_COUNT; ++j) T[static_cast<std::size_t>(j)] = targets.joints[static_cast<std::size_t>(j)];
    T[HeadTop] = targets.headTop;
    T[LeftToeEnd] = targets.leftToeEnd;
    T[RightToeEnd] = targets.rightToeEnd;
    if (!T[LUpLeg] || !T[RUpLeg] || !T[LArm] || !T[RArm])
        throw std::invalid_argument("Posing a player model needs both hips and both shoulders");

    auto mid = [](const V& a, const V& b) { return (a + b) * 0.5; };
    auto finite = [](const V& p) { return std::isfinite(p.dot(p)); };
    for (std::size_t i = 0; i < R.size(); ++i) {
        if (!finite(R[i]) || (T[i] && !finite(*T[i])))
            throw std::invalid_argument("Non-finite joint in rig or pose");
        if (i > 0 && i < hm::JOINT_COUNT && !unitOf(R[i] - R[hm::JOINT_PARENT[i]]))
            throw std::invalid_argument(std::string("Zero-length rest bone at ") + hm::JOINT_NAMES[i]);
    }
    const V hipMidT = mid(*T[LUpLeg], *T[RUpLeg]), hipMidR = mid(R[LUpLeg], R[RUpLeg]);
    const V upT = mid(*T[LArm], *T[RArm]) - hipMidT;
    // Side-to-side directions of the hips and the shoulders, measured and at
    // rest; the spine turns gradually from one to the other.
    const V hipLeftT = *T[LUpLeg] - *T[RUpLeg], hipLeftR = R[LUpLeg] - R[RUpLeg];
    const V shoulderLeftT = *T[LArm] - *T[RArm], shoulderLeftR = R[LArm] - R[RArm];
    const V upR = mid(R[LArm], R[RArm]) - hipMidR;
    if (!frame(upT, hipLeftT) || !frame(upT, shoulderLeftT) ||
        !frame(upR, hipLeftR) ||
        !frame(upR, shoulderLeftR))
        throw std::invalid_argument("Cannot orient a collapsed torso");
    auto blend = [](const V& a, const V& b, double f) {
        return unitOf(unit(a) * (1 - f) + unit(b) * f).value_or(unit(b));
    };

    RigPose out;
    auto& G = out.rotations;
    auto& P = out.joints;
    for (int j = 0; j < hm::JOINT_COUNT; ++j) {
        const auto js = static_cast<std::size_t>(j);
        const int parent = hm::JOINT_PARENT[j];
        const auto ps = static_cast<std::size_t>(std::max(parent, 0));
        const int aim = kAim[j];
        const auto as = static_cast<std::size_t>(aim);
        // Use source-to-source vectors only. A longer target thigh must not
        // change the measured direction of the shin downstream.
        const bool aimed = T[js] && T[as] &&
                           (as < hm::JOINT_COUNT || rig.ends[as - hm::JOINT_COUNT]);

        if (j <= Spine2) {
            // Rest spines have different curvature. Matching their short
            // segments individually can twist the waist even in a neutral
            // pose. Transfer tilt over longer spans and distribute the bend.
            const double f = j / 3.0;
            V primaryT = upT, primaryR = upR;
            if (T[Hips] && T[Spine1] && T[Spine2] && T[Neck]) {
                primaryT = (*T[Spine2] - *T[Hips]) * (1 - f) + (*T[Neck] - *T[Spine1]) * f;
                primaryR = (R[Spine2] - R[Hips]) * (1 - f) + (R[Neck] - R[Spine1]) * f;
            }
            const auto ft = frame(primaryT, blend(hipLeftT, shoulderLeftT, f));
            const auto fr = frame(primaryR, blend(hipLeftR, shoulderLeftR, f));
            if (ft && fr) G[js] = *ft * fr->t();
            else if (parent >= 0) G[js] = G[ps];
            else throw std::invalid_argument("Cannot orient the pelvis");
        } else if (j == LArm || j == RArm || j == LUpLeg || j == RUpLeg) {
            // Upper arm or thigh: the smallest turn from the parent, then
            // twisted so the elbow or knee bends about its natural hinge.
            G[js] = G[ps];
            const auto dT = aimed ? unitOf(*T[as] - *T[js]) : std::nullopt;
            const auto dR = unitOf(R[as] - R[js]);
            if (dT && dR) {
                const M3 least = swing(G[ps] * *dR, *dT) * G[ps];
                G[js] = least;
                const auto end = static_cast<std::size_t>(kAim[aim]);
                const auto eT = T[end] ? unitOf(*T[end] - *T[as]) : std::nullopt;
                if (eT) {
                    const bool arm = j == LArm || j == RArm;
                    // Rest hinge: an elbow bends the forearm forward, a knee
                    // the shin backward, both about the side-to-side axis.
                    const V h0 = arm ? V(-1, 0, 0) : V(1, 0, 0);
                    const auto hR = unitOf(h0 - *dR * h0.dot(*dR));
                    const auto hT = unitOf(dT->cross(*eT));
                    const double bend = std::acos(std::clamp(dT->dot(*eT), -1.0, 1.0));
                    const double weight = smoothstep(12.0 * CV_PI / 180, 35.0 * CV_PI / 180, bend);
                    if (hR && hT && weight > 0) {
                        const V hP = least * *hR;
                        const double limit = (arm ? 150.0 : 70.0) * CV_PI / 180;
                        const double twist = std::clamp(std::atan2(hP.cross(*hT).dot(*dT), hP.dot(*hT)), -limit, limit);
                        G[js] = axisAngle(*dT, weight * twist) * least;
                    }
                }
            }
        } else {
            // Every other bone: the smallest turn from its parent's. A bone
            // with nothing to aim at (hands; COCO-17 feet) keeps its rest angle.
            G[js] = G[ps];
            const auto dT = aimed ? unitOf(*T[as] - *T[js]) : std::nullopt;
            const auto dR = unitOf(R[as] - R[js]);
            if (dT && dR) G[js] = swing(G[ps] * *dR, *dT) * G[ps];
        }

        if (mode == RigMode::Constrained && aimed) {
            const bool hinge = j == LLeg || j == RLeg || j == LForeArm || j == RForeArm;
            if (hinge && T[ps]) {
                // The hinge position has not been emitted yet. Refit its
                // parent, then propagate the new pose through all children.
                fitLimb(out, rig, parent, *T[as]);
            } else if (j == LFoot || j == RFoot || j == LToe || j == RToe || j == Neck || j == Head) {
                const double cap = (j == LFoot || j == RFoot) ? 55 : (j == Neck || j == Head) ? 40 : 45;
                G[js] = limitedSwing(G[ps], G[js], R[as] - R[js], cap);
            }
        }

        // Forward kinematics. Each parent rotates its entire set of child
        // offsets together, including the hips and the shoulder girdle.
        if (parent < 0) P[js] = T[js].value_or(hipMidT + G[js] * (R[js] - hipMidR));
        else P[js] = P[ps] + G[ps] * (R[js] - R[ps]);
        if (as >= hm::JOINT_COUNT) {
            const auto e = as - hm::JOINT_COUNT;
            out.ends[e] = rig.ends[e] ? P[js] + G[js] * (R[as] - R[js]) : P[js];
        }
    }
    return out;
}

PosedModel PlayerModel::pose(const PoseTargets& targets) const {
    return skin(retarget(impl_->rig, targets, mode_), targets.shown);
}

PosedModel PlayerModel::poseRotations(const std::array<cv::Matx33d, hm::JOINT_COUNT>& rotations, const cv::Vec3d& hips,
                                      const std::array<bool, hm::JOINT_COUNT>& shown, const std::vector<M3>& detail) const {
    const RestRig& rig = impl_->rig;
    RigPose pose;
    pose.rotations = rotations;
    for (const auto& g : rotations) {
        const M3 check = g.t() * g - M3::eye();
        double worst = 0;
        for (int a = 0; a < 9; ++a) worst = std::max(worst, std::abs(check.val[a]));
        if (!(worst < 1e-6) || !(cv::determinant(g) > 0)) throw std::invalid_argument("Posing needs proper rotations");
    }
    if (!std::isfinite(hips.dot(hips))) throw std::invalid_argument("Non-finite hips position");
    for (int j = 0; j < hm::JOINT_COUNT; ++j) {
        const int p = hm::JOINT_PARENT[j];
        const auto js = static_cast<std::size_t>(j);
        pose.joints[js] = p < 0 ? hips : pose.joints[static_cast<std::size_t>(p)] +
                                             rotations[static_cast<std::size_t>(p)] * (rig.joints[js] - rig.joints[static_cast<std::size_t>(p)]);
        const int aim = kAim[j];
        if (aim >= hm::JOINT_COUNT) {
            const auto e = static_cast<std::size_t>(aim - hm::JOINT_COUNT);
            pose.ends[e] = rig.ends[e] ? pose.joints[js] + rotations[js] * (*rig.ends[e] - rig.joints[js]) : pose.joints[js];
        }
    }
    return skin(pose, shown, detail);
}

BootMarkers PlayerModel::bootMarkers() const {
    const Impl& m = *impl_;
    const auto frame = rigProfile().bodyFrame();   // forward, left, up as columns
    const V forward(frame(0, 0), frame(1, 0), frame(2, 0)), up(frame(0, 2), frame(1, 2), frame(2, 2));
    const auto boot = [&](int foot, int toe, const char* side) {
        // Skin that mostly follows this foot or its toe.
        std::vector<V> skin;
        for (std::size_t v = 0; v < m.rest.size(); ++v) {
            double share = 0;
            for (int k = 0; k < 4; ++k) {
                const int j = m.joints[v][static_cast<std::size_t>(k)];
                if (j == foot || j == toe) share += m.weights[v][k];
            }
            if (share >= 0.5) skin.emplace_back(m.rest[v][0], m.rest[v][1], m.rest[v][2]);
        }
        if (skin.size() < 8) throw std::runtime_error(std::string("The ") + side + " boot has no skin of its own to plant");
        double low = std::numeric_limits<double>::infinity();
        for (const auto& p : skin) low = std::min(low, p.dot(up));
        std::vector<V> sole;
        for (const auto& p : skin)
            if (p.dot(up) <= low + 0.015) sole.push_back(p);
        double back = std::numeric_limits<double>::infinity(), front = -back;
        for (const auto& p : sole) back = std::min(back, p.dot(forward)), front = std::max(front, p.dot(forward));
        const auto mean = [&](bool rear) {
            V sum(0, 0, 0);
            int count = 0;
            for (const auto& p : sole)
                if (rear ? p.dot(forward) <= back + 0.01 : p.dot(forward) >= front - 0.01) sum += p, ++count;
            sum *= 1.0 / count;
            return V(sum + (low - sum.dot(up)) * up);   // on the sole
        };
        return BootMarkers::Boot{mean(true), mean(false)};
    };
    return {boot(LFoot, LToe, "left"), boot(RFoot, RToe, "right")};
}

hm::skeleton::RigProfile PlayerModel::rigProfile(bool includeHands) const {
    const RestRig& rig = impl_->rig;
    hm::skeleton::RigProfile r;
    const auto eig = [](const V& v) { return Eigen::Vector3d(v[0], v[1], v[2]); };
    for (int j = 0; j < hm::JOINT_COUNT; ++j) {
        const auto js = static_cast<std::size_t>(j);
        r.names.emplace_back(hm::JOINT_NAMES[j]);
        r.parents.push_back(hm::JOINT_PARENT[j]);
        r.restPositions.push_back(eig(rig.joints[js]));
        r.restOrientations.push_back(Eigen::Matrix3d::Identity());   // glTF joints here carry no orientation
        const int aim = kAim[j];
        if (aim < hm::JOINT_COUNT) {
            r.restAim.emplace_back(eig(rig.joints[static_cast<std::size_t>(aim)]));
            r.aimNames.emplace_back(hm::JOINT_NAMES[aim]);
        } else if (const auto& end = rig.ends[static_cast<std::size_t>(aim - hm::JOINT_COUNT)]) {
            r.restAim.emplace_back(eig(*end));
            r.aimNames.emplace_back(kEndNames[aim - hm::JOINT_COUNT]);
        } else {
            r.restAim.emplace_back(std::nullopt);
            r.aimNames.emplace_back();
        }
    }
    if (includeHands) for (const auto& b : impl_->detail) {
        r.names.push_back(b.name);
        r.parents.push_back(b.parent);
        r.restPositions.push_back(eig(b.rest));
        r.restOrientations.push_back(Eigen::Matrix3d::Identity());
        r.restAim.emplace_back(eig(b.aim));
        r.aimNames.push_back(b.aimName);
    }
    r.landmarks = {Hips, Head, LUpLeg, RUpLeg, LFoot, RFoot, LToe, RToe};
    return r;
}

PosedModel PlayerModel::skin(const RigPose& pose, const std::array<bool, hm::JOINT_COUNT>& shown, const std::vector<M3>& detail) const {
    const Impl& m = *impl_;
    if (!detail.empty() && detail.size()!=m.detail.size())
        throw std::invalid_argument("Incomplete player hand rotations");
    std::vector<M3> G(pose.rotations.begin(),pose.rotations.end());
    std::vector<V> rest(m.rig.joints.begin(),m.rig.joints.end()), posedAt(pose.joints.begin(),pose.joints.end());
    for (std::size_t k=0;k<m.detail.size();++k) {
        const auto& b=m.detail[k];
        const auto up=b.parent;
        if (!detail.empty() && !isRotation(detail[k])) throw std::invalid_argument("Invalid hand rotation");
        G.push_back(detail.empty()?G[up]:detail[k]);
        rest.push_back(b.rest);
        posedAt.push_back(posedAt[up]+G[up]*(b.rest-rest[up]));
    }
    const auto core = [&](int j) {return j<hm::JOINT_COUNT ? j : m.detail.at(j-hm::JOINT_COUNT).owner;};
    PosedModel out;
    out.joints = pose.joints;
    out.ends = pose.ends;
    out.rotations = pose.rotations;
    out.shown = shown;

    out.detailJoints.assign(posedAt.begin()+hm::JOINT_COUNT,posedAt.end());
    out.skinRotations = G;
    out.skinPositions = posedAt;
    std::vector<cv::Matx34d> skinning(G.size());
    std::vector<DualQuaternion> dual(G.size());
    std::vector<char> rigid(G.size());
    for (std::size_t j=0;j<G.size();++j) {
        const V t = posedAt[j] - G[j] * rest[j];
        skinning[j] = cv::Matx34d(G[j](0, 0), G[j](0, 1), G[j](0, 2), t[0], G[j](1, 0), G[j](1, 1), G[j](1, 2), t[1],
                                  G[j](2, 0), G[j](2, 1), G[j](2, 2), t[2]);
        rigid[j] = isRotation(G[j]);
        if (rigid[j]) dual[j] = DualQuaternion::of(G[j], t);
    }
    const bool blendTurns = skinning_ == Skinning::DualQuaternion;
    std::vector<DualQuaternion> turns;
    if (m.rotationSkin && blendTurns) turns.resize(m.rest.size());
    out.skinning = skinning_;
    const std::size_t n = m.rest.size();
    out.positions.resize(n);
    out.normals.resize(n);
    for (std::size_t v = 0; v < n; ++v) {
        const cv::Vec4d x(m.rest[v][0], m.rest[v][1], m.rest[v][2], 1.0);
        const V xr(m.rest[v][0], m.rest[v][1], m.rest[v][2]);
        const V nr(m.restNormals[v][0], m.restNormals[v][1], m.restNormals[v][2]);
        V p(0, 0, 0), nv(0, 0, 0);
        bool linear = !blendTurns;
        for (int k = 0; k < 4 && !linear; ++k)
            if (m.weights[v][k] > 0 && !rigid[m.joints[v][static_cast<std::size_t>(k)]]) linear = true;
        if (linear) {
            turns.clear();
            for (int k = 0; k < 4; ++k) {
                const float w = m.weights[v][k];
                if (w <= 0) continue;
                const std::size_t j = m.joints[v][static_cast<std::size_t>(k)];
                p += (skinning[j] * x) * static_cast<double>(w);
                nv += (G[j] * nr) * static_cast<double>(w);
            }
        } else {
            DualQuaternion sum;
            const DualQuaternion* first = nullptr;
            for (int k = 0; k < 4; ++k) {
                const float w = m.weights[v][k];
                if (w <= 0) continue;
                const DualQuaternion& d = dual[m.joints[v][static_cast<std::size_t>(k)]];
                if (!first) first = &d;
                // q and -q are the same turn: blend each on the same side as
                // the first, or the average passes through the long way round.
                sum.add(d, first->real.dot(d.real) < 0 ? -static_cast<double>(w) : static_cast<double>(w));
            }
            p = sum.apply(xr);
            if (!turns.empty()) turns[v] = sum;
            nv = sum.turn(nr);
        }
        out.positions[v] = cv::Vec3f(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
        const V nu = unitOf(nv).value_or(V(0, 0, 1));
        out.normals[v] = cv::Vec3f(static_cast<float>(nu[0]), static_cast<float>(nu[1]), static_cast<float>(nu[2]));
    }
    // How far shared skin stays from its main bone (pinching shows as < 1).
    const auto& bindAt = rest;
    const auto boneEnd = [&](std::size_t j, bool posed) -> std::optional<V> {
        if (j>=hm::JOINT_COUNT) {
            const auto& b=m.detail[j-hm::JOINT_COUNT];
            return posed ? posedAt[j]+G[j]*(b.aim-b.rest) : b.aim;
        }
        const int aim = kAim[j];
        if (aim < hm::JOINT_COUNT) return posed ? pose.joints[static_cast<std::size_t>(aim)] : m.rig.joints[static_cast<std::size_t>(aim)];
        const auto e = static_cast<std::size_t>(aim - hm::JOINT_COUNT);
        if (!m.rig.ends[e]) return std::nullopt;
        return posed ? pose.ends[e] : *m.rig.ends[e];
    };
    const bool fitted = !turns.empty();

    if (fitted) {
        out.beforeFit = m.surface.stretch(out.positions);
        m.rotationSkin->pose(m.surface, m.rest, turns, out.positions);
        std::vector<SurfaceConstraints::Support> supports;
        for (std::size_t v = 0; v < n; ++v) {
            const auto j = m.dominant[v];
            const auto restEnd = boneEnd(j, false), posedEnd = boneEnd(j, true);
            if (!restEnd || !posedEnd) continue;
            const double radius = fromSegment(m.rest[v], bindAt[j], *restEnd);
            const V axis = *posedEnd - posedAt[j];
            if (axis.dot(axis) < 1e-10) continue;
            const V offset = V(out.positions[v]) - posedAt[j];
            const V centre = posedAt[j] + axis * std::clamp(offset.dot(axis) / axis.dot(axis), 0., 1.);
            supports.push_back({v, cv::Vec3f(centre), static_cast<float>(.968 * radius)});
        }
        m.surface.constrain(out.positions, supports);
    }
    std::vector<float> ratios;
    for (std::size_t v = 0; v < n; ++v) {
        float top = 0;
        for (int k = 0; k < 4; ++k) top = std::max(top, m.weights[v][k]);
        if (top > 0.9f) continue;
        const std::size_t j = m.dominant[v];
        const auto restEnd = boneEnd(j, false), posedEnd = boneEnd(j, true);
        if (!restEnd || !posedEnd) continue;
        const double rest = fromSegment(V(m.rest[v][0], m.rest[v][1], m.rest[v][2]), bindAt[j], *restEnd);
        if (rest < 0.01) continue;
        const V p(out.positions[v][0], out.positions[v][1], out.positions[v][2]);
        ratios.push_back(static_cast<float>(fromSegment(p, posedAt[j], *posedEnd) / rest));
    }
    if (!ratios.empty()) {
        const auto at = [&](double q) {
            auto it = ratios.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(ratios.size() - 1));
            std::nth_element(ratios.begin(), it, ratios.end());
            return *it;
        };
        out.thickness = {at(0.5), at(0.05), *std::min_element(ratios.begin(), ratios.end())};
    }
    std::size_t worst = 0;
    out.stretch = m.surface.stretch(out.positions, &worst, &out.edgeRatio);
    if (worst < m.dominant.size()) out.stretchJoint = core(m.dominant[worst]);
    if (!fitted) m.surface.relax(out.positions);
    out.drawn.resize(m.triangles.size());
    for (std::size_t t = 0; t < m.triangles.size(); ++t) {
        const auto& tri = m.triangles[t].v;
        out.drawn[t] = shown[core(m.dominant[tri[0]])] && shown[core(m.dominant[tri[1]])] && shown[core(m.dominant[tri[2]])];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

namespace {

/// Triangles on a pixel grid, nearest one wins. Rows are split into bands that
/// are filled at the same time; each pixel belongs to one band, so the result
/// is the same as drawing them in turn.
struct Raster {
    int width = 0, height = 0;
    std::vector<float> depth;
    std::vector<int> id;            ///< triangle, or -1
    std::vector<cv::Vec2f> bary;    ///< weights of the triangle's second and third corners
};

struct Corner {
    float x, y, z;
};

void rasterize(Raster& r, const std::vector<Corner>& corners, const ModelData& m,
               const std::vector<std::uint8_t>& drawn, const std::vector<float>& lod, bool keepIds) {
    const int bands = std::max(1, std::min(r.height, cv::getNumThreads() * 4));
    cv::parallel_for_(cv::Range(0, bands), [&](const cv::Range& range) {
        for (int band = range.start; band < range.end; ++band) {
            const int y0 = r.height * band / bands, y1 = r.height * (band + 1) / bands;
            for (std::size_t t = 0; t < m.triangles.size(); ++t) {
                if (!drawn[t]) continue;
                const auto& tri = m.triangles[t];
                const Corner &a = corners[tri.v[0]], &b = corners[tri.v[1]], &c = corners[tri.v[2]];
                const float minY = std::min({a.y, b.y, c.y}), maxY = std::max({a.y, b.y, c.y});
                if (maxY < static_cast<float>(y0) || minY > static_cast<float>(y1)) continue;
                const float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if (std::abs(area) < 1e-8f) continue;
                const float inv = 1.0f / area;
                const int xs = std::max(0, static_cast<int>(std::floor(std::min({a.x, b.x, c.x}))));
                const int xe = std::min(r.width - 1, static_cast<int>(std::ceil(std::max({a.x, b.x, c.x}))));
                const int ys = std::max(y0, static_cast<int>(std::floor(minY)));
                const int ye = std::min(y1 - 1, static_cast<int>(std::ceil(maxY)));
                const Material& mat = m.materials[static_cast<std::size_t>(tri.material)];
                const Texture* alpha = mat.masked && mat.texture >= 0 ? &m.textures[static_cast<std::size_t>(mat.texture)] : nullptr;
                for (int y = ys; y <= ye; ++y)
                    for (int x = xs; x <= xe; ++x) {
                        const float px = x + 0.5f, py = y + 0.5f;
                        const float w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) * inv;
                        const float w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) * inv;
                        const float w2 = 1.0f - w0 - w1;
                        if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) continue;
                        const float z = w0 * a.z + w1 * b.z + w2 * c.z;
                        const std::size_t at = static_cast<std::size_t>(y) * r.width + x;
                        if (z >= r.depth[at]) continue;
                        if (alpha) {
                            const cv::Vec2f uv = m.uv[tri.v[0]] * w0 + m.uv[tri.v[1]] * w1 + m.uv[tri.v[2]] * w2;
                            if (sample(*alpha, uv[0], uv[1], lod[t])[3] * mat.factor[3] < mat.cutoff) continue;
                        }
                        r.depth[at] = z;
                        if (keepIds) {
                            r.id[at] = static_cast<int>(t);
                            r.bary[at] = cv::Vec2f(w1, w2);
                        }
                    }
            }
        }
    });
}

double segmentDistance(const V& p, const V& a, const V& b) {
    const V ab = b - a;
    const double len2 = ab.dot(ab);
    const double h = len2 > 1e-12 ? std::clamp((p - a).dot(ab) / len2, 0.0, 1.0) : 0.0;
    return length(p - (a + ab * h));
}

} // namespace

/// Where a ray first meets a ball or cone (distance along the ray), and the
/// outward surface normal there. Cones stand on their base with the tip up.
struct PropHit { double t = std::numeric_limits<double>::infinity(); V normal; };

PropHit hitProp(const SceneProp& prop, const V& ro, const V& rd) {
    PropHit hit;
    if (prop.kind == SceneProp::Kind::Ball) {
        const V oc = ro - prop.at;
        const double b = oc.dot(rd), c = oc.dot(oc) - prop.radius * prop.radius;
        const double disc = b * b - c;
        if (disc < 0) return hit;
        const double t = -b - std::sqrt(disc);
        if (t <= 1e-6) return hit;
        hit.t = t;
        hit.normal = unit(ro + rd * t - prop.at);
        return hit;
    }
    if (prop.height <= 0 || prop.radius <= 0) return hit;
    // Side: points q with |q.xy - apex.xy| = k (apex.z - q.z), base.z <= q.z <= apex.z.
    const V apex = prop.at + V(0, 0, prop.height);
    const double k = prop.radius / prop.height, k2 = k * k;
    const V o = ro - apex;
    const double a = rd[0] * rd[0] + rd[1] * rd[1] - k2 * rd[2] * rd[2];
    const double b = 2 * (o[0] * rd[0] + o[1] * rd[1] - k2 * o[2] * rd[2]);
    const double c = o[0] * o[0] + o[1] * o[1] - k2 * o[2] * o[2];
    const double disc = b * b - 4 * a * c;
    if (std::abs(a) > 1e-12 && disc >= 0) {
        const double sq = std::sqrt(disc);
        for (double t : {(-b - sq) / (2 * a), (-b + sq) / (2 * a)}) {
            if (t <= 1e-6 || t >= hit.t) continue;
            const V q = ro + rd * t;
            if (q[2] < prop.at[2] || q[2] > apex[2]) continue;
            const V radial = V(q[0] - apex[0], q[1] - apex[1], 0);
            const double len = std::sqrt(radial.dot(radial));
            hit.t = t;
            hit.normal = len > 1e-9 ? unit(radial / len + V(0, 0, k)) : V(0, 0, 1);
        }
    }
    // Base disc, seen only from below.
    if (std::abs(rd[2]) > 1e-9) {
        const double t = (prop.at[2] - ro[2]) / rd[2];
        const V q = ro + rd * t;
        const double dx = q[0] - prop.at[0], dy = q[1] - prop.at[1];
        if (t > 1e-6 && t < hit.t && dx * dx + dy * dy <= prop.radius * prop.radius) hit = {t, V(0, 0, -1)};
    }
    return hit;
}

/// Ball panels: dark where the surface faces one of the 12 directions of an
/// icosahedron, like the black pentagons on a classic football.
bool ballPatch(const V& normal) {
    static const std::array<V, 12> dirs = [] {
        const double g = (1 + std::sqrt(5.0)) / 2;
        std::array<V, 12> d;
        int i = 0;
        for (double s1 : {-1.0, 1.0})
            for (double s2 : {-1.0, 1.0}) {
                d[i++] = unit(V(0, s1, s2 * g));
                d[i++] = unit(V(s1, s2 * g, 0));
                d[i++] = unit(V(s2 * g, 0, s1));
            }
        return d;
    }();
    for (const V& d : dirs)
        if (normal.dot(d) > 0.93) return true;
    return false;
}

void PlayerModel::draw(cv::Mat& panel, const PosedModel& posed, const BodyView& view) const {
    const Impl& m = *impl_;
    CV_Assert(panel.type() == CV_8UC3);
    constexpr int ss = 2;   // 2x2 samples per pixel
    const int W = panel.cols * ss, H = panel.rows * ss;

    // The capsule body's view and light, so the two can be compared.
    const V R = unit(view.right), U = unit(view.up);
    const V into = unit(U.cross(R));
    const V light = unit(U * 0.75 - R * 0.45 - into * 0.55);
    const V half = unit(light - into);
    const double s = view.pixelsPerMetre * ss;

    const cv::Vec3b bg = panel.empty() ? cv::Vec3b(23, 31, 40) : panel.at<cv::Vec3b>(0, 0);
    const V ground = V(bg[0], bg[1], bg[2]) / 255.0;
    const V floor = ground * 1.18 + V(0.015, 0.012, 0.01);
    const V gridMinor = V(41, 55, 72) / 255.0, gridMajor = V(66, 88, 108) / 255.0;

    const bool posedOk = posed.positions.size() == m.rest.size() && posed.drawn.size() == m.triangles.size();
    const std::size_t n = posedOk ? m.rest.size() : 0;

    // Corners on screen; depth grows away from the viewer.
    std::vector<Corner> screen(n);
    for (std::size_t v = 0; v < n; ++v) {
        const V p(posed.positions[v][0], posed.positions[v][1], posed.positions[v][2]);
        screen[v] = {static_cast<float>(view.origin.x * ss + s * p.dot(R)),
                     static_cast<float>(view.origin.y * ss - s * p.dot(U)), static_cast<float>(p.dot(into))};
    }
    std::vector<std::uint8_t> drawn = posedOk ? posed.drawn : std::vector<std::uint8_t>(m.triangles.size(), 0);
    // Texture detail level per triangle: how many texels land on each sample.
    std::vector<float> lod(m.triangles.size(), 0.f);
    for (std::size_t t = 0; t < m.triangles.size() && n; ++t) {
        const auto& tri = m.triangles[t];
        const Corner &a = screen[tri.v[0]], &b = screen[tri.v[1]], &c = screen[tri.v[2]];
        const float area = 0.5f * std::abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
        if (tri.texels > 0) lod[t] = 0.5f * std::log2(std::max(tri.texels, 1e-6f) / std::max(area, 1e-3f)) - 0.25f;
    }

    // The grass at each sample, and how far away it is: the body is drawn
    // only above it.
    Raster body;
    body.width = W, body.height = H;
    body.depth.assign(static_cast<std::size_t>(W) * H, std::numeric_limits<float>::max());
    body.id.assign(body.depth.size(), -1);
    body.bary.assign(body.depth.size(), cv::Vec2f(0, 0));
    std::vector<cv::Vec3d> grass(body.depth.size());
    std::vector<std::uint8_t> onGrass(body.depth.size(), 0);
    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range& rows) {
    for (int y = rows.start; y < rows.end; ++y)
        for (int x = 0; x < W; ++x) {
            const double X = ((x + 0.5) / ss - view.origin.x) / view.pixelsPerMetre;
            const double Y = (view.origin.y - (y + 0.5) / ss) / view.pixelsPerMetre;
            const V ro = R * X + U * Y - into * 20.0;
            if (view.drawGround && into[2] < -1e-6) {
                const double t = -ro[2] / into[2];
                const V g = ro + into * t;
                const std::size_t at = static_cast<std::size_t>(y) * W + x;
                grass[at] = g;
                onGrass[at] = 1;
                body.depth[at] = static_cast<float>(g.dot(into));
            }
        }
    });
    if (n) rasterize(body, screen, m, drawn, lod, true);

    // Shadows: depth of the body as seen from the light.
    const V lw = -light;
    const V la = unitOf(lw.cross(V(0, 0, 1))).value_or(V(1, 0, 0));
    const V lb = lw.cross(la);
    double aMin = 1e30, aMax = -1e30, bMin = 1e30, bMax = -1e30;
    for (std::size_t t = 0; t < m.triangles.size() && n; ++t) {
        if (!drawn[t]) continue;
        for (std::uint32_t v : m.triangles[t].v) {
            const V p(posed.positions[v][0], posed.positions[v][1], posed.positions[v][2]);
            aMin = std::min(aMin, p.dot(la)), aMax = std::max(aMax, p.dot(la));
            bMin = std::min(bMin, p.dot(lb)), bMax = std::max(bMax, p.dot(lb));
        }
    }
    Raster shadow;
    double texel = 0.004;
    if (aMax > aMin) {
        aMin -= 0.05, aMax += 0.05, bMin -= 0.05, bMax += 0.05;
        texel = std::max(texel, std::max(aMax - aMin, bMax - bMin) / 1024.0);
        shadow.width = static_cast<int>(std::ceil((aMax - aMin) / texel));
        shadow.height = static_cast<int>(std::ceil((bMax - bMin) / texel));
        shadow.depth.assign(static_cast<std::size_t>(shadow.width) * shadow.height, std::numeric_limits<float>::max());
        std::vector<Corner> fromLight(n);
        for (std::size_t v = 0; v < n; ++v) {
            const V p(posed.positions[v][0], posed.positions[v][1], posed.positions[v][2]);
            fromLight[v] = {static_cast<float>((p.dot(la) - aMin) / texel), static_cast<float>((p.dot(lb) - bMin) / texel),
                            static_cast<float>(p.dot(lw))};
        }
        rasterize(shadow, fromLight, m, drawn, std::vector<float>(m.triangles.size(), 2.f), false);
    }
    auto inShadow = [&](const V& p, const V& normal) {   // 0 lit .. 1 in shadow
        if (shadow.width == 0) return 0.0;
        const V q = p + normal * 0.012;
        const int u = static_cast<int>(std::floor((q.dot(la) - aMin) / texel));
        const int v = static_cast<int>(std::floor((q.dot(lb) - bMin) / texel));
        const float d = static_cast<float>(q.dot(lw) - 0.015);
        int hits = 0;
        for (int dv = -1; dv <= 1; ++dv)
            for (int du = -1; du <= 1; ++du) {
                const int x = u + du, y = v + dv;
                if (x < 0 || y < 0 || x >= shadow.width || y >= shadow.height) continue;
                hits += shadow.depth[static_cast<std::size_t>(y) * shadow.width + x] < d;
            }
        return hits / 9.0;
    };

    // Balls and cones cast shadows too: is anything between p and the light?
    auto propShadow = [&](const V& p, int skip) {
        for (std::size_t i = 0; i < posed.props.size(); ++i)
            if (static_cast<int>(i) != skip && std::isfinite(hitProp(posed.props[i], p, light).t)) return 1.0;
        return 0.0;
    };

    // Where the legs come close to the grass, it darkens (as with the capsules).
    struct Segment { V a, b; double r; };
    std::vector<Segment> legs;
    if (n) {
        const auto& P = posed.joints;
        for (auto [up, knee, ankle, toe, end] : {std::array<int, 5>{LUpLeg, LLeg, LFoot, LToe, 3},
                                                std::array<int, 5>{RUpLeg, RLeg, RFoot, RToe, 4}}) {
            if (posed.shown[static_cast<std::size_t>(up)]) legs.push_back({P[static_cast<std::size_t>(up)], P[static_cast<std::size_t>(knee)], 0.07});
            if (posed.shown[static_cast<std::size_t>(knee)]) legs.push_back({P[static_cast<std::size_t>(knee)], P[static_cast<std::size_t>(ankle)], 0.05});
            if (posed.shown[static_cast<std::size_t>(ankle)]) {
                legs.push_back({P[static_cast<std::size_t>(ankle)], P[static_cast<std::size_t>(toe)], 0.045});
                if (m.rig.ends[static_cast<std::size_t>(end)])
                    legs.push_back({P[static_cast<std::size_t>(toe)], posed.ends[static_cast<std::size_t>(end)], 0.035});
            }
        }
    }

    cv::Mat big(H, W, CV_8UC3);
    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto* row = big.ptr<cv::Vec3b>(y);
            for (int x = 0; x < W; ++x) {
                const std::size_t at = static_cast<std::size_t>(y) * W + x;
                V colour;
                // A ball or cone nearer than the body or grass covers them.
                int prop = -1;
                PropHit near;
                if (!posed.props.empty()) {
                    const double X = ((x + 0.5) / ss - view.origin.x) / view.pixelsPerMetre;
                    const double Y = (view.origin.y - (y + 0.5) / ss) / view.pixelsPerMetre;
                    const V ro = R * X + U * Y - into * 20.0;
                    for (std::size_t i = 0; i < posed.props.size(); ++i) {
                        const PropHit h = hitProp(posed.props[i], ro, into);
                        if (h.t < near.t && (ro + into * h.t).dot(into) < body.depth[at]) near = h, prop = static_cast<int>(i);
                    }
                    if (prop >= 0) {
                        const SceneProp& sp = posed.props[static_cast<std::size_t>(prop)];
                        const V p = ro + into * near.t;
                        const V& nrm = near.normal;
                        V albedo = sp.colour;
                        if (sp.kind == SceneProp::Kind::Ball) albedo = ballPatch(nrm) ? V(0.08, 0.08, 0.09) : V(0.93, 0.93, 0.92);
                        const double diffuse = std::max(0.0, nrm.dot(light));
                        const double spec = std::pow(std::max(0.0, nrm.dot(half)), 40.0);
                        const double rim = std::pow(1.0 - std::max(0.0, -nrm.dot(into)), 3.0);
                        const double key = diffuse * (1.0 - 0.75 * std::max(inShadow(p, nrm), propShadow(p + nrm * 0.004, prop)));
                        colour = albedo * (0.34 + 0.74 * key) + V(1, 1, 1) * (0.10 * spec + 0.08 * rim);
                    }
                }
                if (prop >= 0) {
                } else if (body.id[at] >= 0) {
                    const auto& tri = m.triangles[static_cast<std::size_t>(body.id[at])];
                    const float w1 = body.bary[at][0], w2 = body.bary[at][1], w0 = 1.0f - w1 - w2;
                    auto mix = [&](const std::vector<cv::Vec3f>& data) {
                        const cv::Vec3f v = data[tri.v[0]] * w0 + data[tri.v[1]] * w1 + data[tri.v[2]] * w2;
                        return V(v[0], v[1], v[2]);
                    };
                    const V p = mix(posed.positions);
                    V normal = unitOf(mix(posed.normals)).value_or(-into);
                    if (normal.dot(into) > 0) normal = -normal;   // the inside of a surface
                    const Material& mat = m.materials[static_cast<std::size_t>(tri.material)];
                    cv::Vec4f albedo = mat.factor;
                    if (mat.texture >= 0) {
                        const cv::Vec2f uv = m.uv[tri.v[0]] * w0 + m.uv[tri.v[1]] * w1 + m.uv[tri.v[2]] * w2;
                        const cv::Vec4f c = sample(m.textures[static_cast<std::size_t>(mat.texture)], uv[0], uv[1],
                                                   lod[static_cast<std::size_t>(body.id[at])]);
                        albedo = cv::Vec4f(c[0] * albedo[0], c[1] * albedo[1], c[2] * albedo[2], c[3] * albedo[3]);
                    }
                    const double diffuse = std::max(0.0, normal.dot(light));
                    const double rim = std::pow(1.0 - std::max(0.0, -normal.dot(into)), 3.0);
                    const double spec = std::pow(std::max(0.0, normal.dot(half)), 40.0);
                    const double key = diffuse * (1.0 - 0.75 * std::max(inShadow(p, normal), propShadow(p + normal * 0.004, -1)));
                    colour = V(albedo[0], albedo[1], albedo[2]) * (0.34 + 0.74 * key) + V(1, 1, 1) * (0.06 * spec + 0.08 * rim);
                } else if (onGrass[at]) {
                    const V& g = grass[at];
                    const bool onFloor = std::abs(g[0]) <= 2.5 && std::abs(g[1]) <= 2.5;
                    colour = onFloor ? floor : ground;
                    if (onFloor) {
                        const double px = 0.6 / view.pixelsPerMetre;
                        auto line = [&](double v) { return std::abs(v * 2.0 - std::round(v * 2.0)) / 2.0 < px; };
                        if (std::abs(g[0]) < px || std::abs(g[1]) < px) colour = gridMajor;
                        else if (line(g[0]) || line(g[1])) colour = gridMinor;
                    }
                    double contact = 1.0;
                    for (const auto& seg : legs)
                        contact = std::min(contact, 0.45 + 0.55 * std::min(1.0, std::max(0.0, segmentDistance(g, seg.a, seg.b) - seg.r) / 0.12));
                    for (const auto& sp : posed.props) {   // props darken the grass right under them too
                        const double r = sp.kind == SceneProp::Kind::Ball ? sp.radius : sp.radius * 0.9;
                        const double dx = g[0] - sp.at[0], dy = g[1] - sp.at[1];
                        const double lift = sp.kind == SceneProp::Kind::Ball ? std::max(0.0, sp.at[2] - sp.radius) : 0.0;
                        const double d = std::sqrt(dx * dx + dy * dy) - r;
                        contact = std::min(contact, 0.5 + 0.5 * std::min(1.0, std::max(0.0, d + lift * 0.8) / 0.06 + lift * 2.0));
                    }
                    colour = colour * ((1.0 - 0.45 * std::max(inShadow(g, V(0, 0, 1)), propShadow(g + V(0, 0, 0.002), -1))) * contact);
                } else {
                    colour = ground;
                }
                row[x] = cv::Vec3b(cv::saturate_cast<uchar>(255 * colour[0]), cv::saturate_cast<uchar>(255 * colour[1]),
                                   cv::saturate_cast<uchar>(255 * colour[2]));
            }
        }
    });
    cv::resize(big, panel, panel.size(), 0, 0, cv::INTER_AREA);
}

} // namespace preview
