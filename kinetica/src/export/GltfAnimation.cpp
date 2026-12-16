#include "Kinetica/export/GltfAnimation.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>

namespace hm::xport {
namespace {

using json = nlohmann::json;

struct Glb {
    json document;
    std::vector<std::uint8_t> bin;
};

std::uint32_t u32(const std::vector<std::uint8_t>& b, std::size_t at) {
    std::uint32_t v;
    std::memcpy(&v, b.data() + at, 4);
    return v;
}

Glb readGlb(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    const std::vector<std::uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (b.size() < 20 || std::memcmp(b.data(), "glTF", 4) != 0 || u32(b, 4) != 2)
        throw std::runtime_error(path + " is not a glTF 2.0 binary (.glb)");
    if (u32(b, 8) != b.size()) throw std::runtime_error(path + ": the file length does not match its header");
    Glb g;
    std::size_t at = 12;
    bool haveJson = false;
    while (at + 8 <= b.size()) {
        const std::uint32_t length = u32(b, at), type = u32(b, at + 4);
        if (at + 8 + length > b.size()) throw std::runtime_error(path + ": a chunk runs past the end of the file");
        if (type == 0x4E4F534A) {   // JSON
            g.document = json::parse(b.begin() + static_cast<std::ptrdiff_t>(at + 8),
                                     b.begin() + static_cast<std::ptrdiff_t>(at + 8 + length));
            haveJson = true;
        } else if (type == 0x004E4942) {   // BIN
            g.bin.assign(b.begin() + static_cast<std::ptrdiff_t>(at + 8), b.begin() + static_cast<std::ptrdiff_t>(at + 8 + length));
        }
        at += 8 + length;
    }
    if (!haveJson) throw std::runtime_error(path + " has no JSON chunk");
    if (g.document.value("asset", json::object()).value("version", "") != "2.0")
        throw std::runtime_error(path + " is not glTF version 2.0");
    return g;
}

void writeGlb(const std::string& path, const Glb& g) {
    std::string text = g.document.dump();
    while (text.size() % 4) text.push_back(' ');
    std::vector<std::uint8_t> bin = g.bin;
    while (bin.size() % 4) bin.push_back(0);
    const std::uint32_t total = static_cast<std::uint32_t>(12 + 8 + text.size() + (bin.empty() ? 0 : 8 + bin.size()));
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write " + path);
    auto put = [&](std::uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    out.write("glTF", 4);
    put(2);
    put(total);
    put(static_cast<std::uint32_t>(text.size()));
    put(0x4E4F534A);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!bin.empty()) {
        put(static_cast<std::uint32_t>(bin.size()));
        put(0x004E4942);
        out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }
    if (!out) throw std::runtime_error("Writing " + path + " failed");
}

/// Append floats to the binary buffer as a new buffer view and accessor;
/// returns the accessor's index.
int addAccessor(Glb& g, const std::vector<float>& values, const char* type, int components,
                bool withBounds = false) {
    while (g.bin.size() % 4) g.bin.push_back(0);
    const std::size_t offset = g.bin.size();
    g.bin.resize(offset + values.size() * 4);
    std::memcpy(g.bin.data() + offset, values.data(), values.size() * 4);
    auto& views = g.document["bufferViews"];
    if (!views.is_array()) views = json::array();
    views.push_back({{"buffer", 0}, {"byteOffset", offset}, {"byteLength", values.size() * 4}});
    json accessor{{"bufferView", views.size() - 1},
                  {"componentType", 5126},
                  {"count", values.size() / static_cast<std::size_t>(components)},
                  {"type", type}};
    if (withBounds) {
        std::vector<float> lo(static_cast<std::size_t>(components), INFINITY), hi(static_cast<std::size_t>(components), -INFINITY);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto c = i % static_cast<std::size_t>(components);
            lo[c] = std::min(lo[c], values[i]);
            hi[c] = std::max(hi[c], values[i]);
        }
        accessor["min"] = lo;
        accessor["max"] = hi;
    }
    auto& accessors = g.document["accessors"];
    if (!accessors.is_array()) accessors = json::array();
    accessors.push_back(accessor);
    auto& buffers = g.document["buffers"];
    if (!buffers.is_array() || buffers.empty()) buffers = json::array({json::object()});
    buffers[0]["byteLength"] = g.bin.size();
    return static_cast<int>(accessors.size() - 1);
}

std::vector<float> readFloats(const Glb& g, int index) {
    const auto& a = g.document.at("accessors").at(static_cast<std::size_t>(index));
    if (a.at("componentType") != 5126 || !a.contains("bufferView"))
        throw std::runtime_error("Expected float data in accessor " + std::to_string(index));
    const auto& v = g.document.at("bufferViews").at(a.at("bufferView").get<std::size_t>());
    const std::size_t width = a.at("type") == "MAT4" ? 16 : a.at("type") == "VEC4" ? 4 : a.at("type") == "VEC3" ? 3 : 1;
    const std::size_t count = a.at("count").get<std::size_t>() * width;
    const std::size_t start = v.value("byteOffset", std::size_t{0}) + a.value("byteOffset", std::size_t{0});
    if (v.contains("byteStride") && v["byteStride"].get<std::size_t>() != width * 4)
        throw std::runtime_error("Interleaved accessors are not supported");
    if (start + count * 4 > g.bin.size()) throw std::runtime_error("Accessor runs past the binary buffer");
    std::vector<float> out(count);
    std::memcpy(out.data(), g.bin.data() + start, count * 4);
    return out;
}

Eigen::Matrix4d localMatrix(const json& node) {
    Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
    if (node.contains("matrix")) {
        const auto v = node["matrix"].get<std::vector<double>>();
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) m(r, c) = v[static_cast<std::size_t>(c * 4 + r)];
        return m;
    }
    const auto t = node.value("translation", std::vector<double>{0, 0, 0});
    const auto q = node.value("rotation", std::vector<double>{0, 0, 0, 1});
    const auto s = node.value("scale", std::vector<double>{1, 1, 1});
    m.block<3, 3>(0, 0) = Eigen::Quaterniond(q[3], q[0], q[1], q[2]).normalized().toRotationMatrix() *
                          Eigen::Vector3d(s[0], s[1], s[2]).asDiagonal();
    m.block<3, 1>(0, 3) = Eigen::Vector3d(t[0], t[1], t[2]);
    return m;
}

std::map<int, int> parentsOf(const json& nodes) {
    std::map<int, int> parent;
    for (std::size_t i = 0; i < nodes.size(); ++i)
        for (const auto& c : nodes[i].value("children", json::array())) parent[c.get<int>()] = static_cast<int>(i);
    return parent;
}

Eigen::Matrix4d globalMatrix(const json& nodes, const std::map<int, int>& parent, int node) {
    Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
    for (int n = node; n >= 0;) {
        m = localMatrix(nodes.at(static_cast<std::size_t>(n))) * m;
        const auto p = parent.find(n);
        n = p == parent.end() ? -1 : p->second;
    }
    return m;
}

const json& onlySkin(const Glb& g, const std::string& path) {
    if (!g.document.contains("skins") || g.document["skins"].size() != 1)
        throw std::runtime_error(path + " must have exactly one skin");
    return g.document["skins"][0];
}

bool finite(const Eigen::Quaterniond& q) { return q.coeffs().allFinite() && q.norm() > 1e-9; }

} // namespace

GltfSkeleton readGltfSkeleton(const std::string& glbPath) {
    const Glb g = readGlb(glbPath);
    const auto& skin = onlySkin(g, glbPath);
    const auto& nodes = g.document.at("nodes");
    const auto parent = parentsOf(nodes);
    GltfSkeleton s;
    std::map<int, int> slot;
    for (const auto& j : skin.at("joints")) slot[j.get<int>()] = static_cast<int>(slot.size());
    std::set<std::string> seen;
    for (const auto& j : skin.at("joints")) {
        const int n = j.get<int>();
        const auto& node = nodes.at(static_cast<std::size_t>(n));
        const std::string name = node.value("name", "");
        if (name.empty() || !seen.insert(name).second)
            throw std::runtime_error(glbPath + ": skin joints need unique names (" + name + ")");
        s.names.push_back(name);
        const auto p = parent.find(n);
        s.parents.push_back(p != parent.end() && slot.count(p->second) ? slot[p->second] : -1);
        const Eigen::Matrix4d m = localMatrix(node);
        s.translation.emplace_back(m.block<3, 1>(0, 3));
        s.rotation.emplace_back(Eigen::Quaterniond(Eigen::Matrix3d(m.block<3, 3>(0, 0))).normalized());
    }
    return s;
}

void writeAnimatedGlb(const std::string& inGlb, const std::string& outGlb, const std::vector<GltfClip>& clips,
                      const GltfExportOptions& options) {
    Glb g = readGlb(inGlb);
    auto& doc = g.document;
    auto& nodes = doc.at("nodes");
    if (!options.rootJoint.empty()) {
        auto& skin = doc.at("skins").at(0);
        if (doc["skins"].size() != 1) throw std::runtime_error(inGlb + " must have exactly one skin");
        const auto parent = parentsOf(nodes);
        std::set<int> joints;
        for (const auto& j : skin.at("joints")) joints.insert(j.get<int>());
        std::vector<int> tops;
        for (int j : joints) {
            const auto p = parent.find(j);
            if (p == parent.end() || !joints.count(p->second)) tops.push_back(j);
        }
        if (tops.size() != 1) throw std::runtime_error("The skeleton needs exactly one top joint to put a root above");
        for (const auto& n : nodes)
            if (n.value("name", "") == options.rootJoint)
                throw std::invalid_argument("The file already has a node named " + options.rootJoint);
        const int top = tops.front();
        const int root = static_cast<int>(nodes.size());
        nodes.push_back({{"name", options.rootJoint}, {"children", json::array({top})}});
        const auto up = parent.find(top);
        Eigen::Matrix4d bind = Eigen::Matrix4d::Identity();
        if (up != parent.end()) {
            for (auto& c : nodes[static_cast<std::size_t>(up->second)]["children"])
                if (c.get<int>() == top) c = root;
            bind = globalMatrix(nodes, parentsOf(nodes), up->second);
        } else {
            for (auto& sc : doc.at("scenes"))
                for (auto& n : sc["nodes"])
                    if (n.get<int>() == top) n = root;
        }
        // The new joint goes last, so the mesh's joint indices stay valid.
        std::vector<float> ibm;
        if (skin.contains("inverseBindMatrices")) ibm = readFloats(g, skin["inverseBindMatrices"].get<int>());
        else ibm.assign(16 * skin["joints"].size(), 0.f);
        if (!skin.contains("inverseBindMatrices"))
            for (std::size_t k = 0; k < skin["joints"].size(); ++k)
                for (int d = 0; d < 4; ++d) ibm[16 * k + static_cast<std::size_t>(d * 5)] = 1.f;
        const Eigen::Matrix4d inv = bind.inverse();
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) ibm.push_back(static_cast<float>(inv(r, c)));
        skin["joints"].push_back(root);
        skin["inverseBindMatrices"] = addAccessor(g, ibm, "MAT4", 16);
        skin["skeleton"] = root;
    }
    // Names are looked up among the skin's joints first (a mesh node may
    // share a joint's name, e.g. "Head"), then among all other nodes.
    std::map<std::string, int> byName;
    std::set<std::string> repeated;
    std::set<int> jointNodes;
    if (doc.contains("skins"))
        for (const auto& s : doc["skins"])
            for (const auto& j : s.value("joints", json::array())) jointNodes.insert(j.get<int>());
    for (int pass = 0; pass < 2; ++pass) {
        std::map<std::string, int> found;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            const std::string name = nodes[i].value("name", "");
            if (name.empty() || (jointNodes.count(static_cast<int>(i)) != 0) != (pass == 0) || byName.count(name) ||
                repeated.count(name))
                continue;
            if (!found.emplace(name, static_cast<int>(i)).second) repeated.insert(name);
        }
        for (const auto& [name, i] : found)
            if (!repeated.count(name)) byName.emplace(name, i);
    }
    auto& animations = doc["animations"];
    if (!animations.is_array()) animations = json::array();
    for (const auto& clip : clips) {
        const std::size_t n = clip.times.size();
        if (n == 0) throw std::invalid_argument("Clip " + clip.name + " has no frames");
        for (std::size_t i = 0; i < n; ++i)
            if (!std::isfinite(clip.times[i]) || (i && !(clip.times[i] > clip.times[i - 1])))
                throw std::invalid_argument("Clip " + clip.name + ": times must be finite and increase");
        std::vector<float> times(clip.times.begin(), clip.times.end());
        const int input = addAccessor(g, times, "SCALAR", 1, true);
        json samplers = json::array(), channels = json::array();
        std::set<std::string> animated;
        for (const auto& track : clip.tracks) {
            const auto found = byName.find(track.node);
            if (found == byName.end() && repeated.count(track.node))
                throw std::invalid_argument("More than one node is named " + track.node);
            if (found == byName.end()) throw std::invalid_argument("No node named " + track.node);
            if (!animated.insert(track.node).second) throw std::invalid_argument(track.node + " is animated twice");
            if (nodes[static_cast<std::size_t>(found->second)].contains("matrix"))
                throw std::invalid_argument(track.node + " stores a matrix; glTF cannot animate it");
            if (!track.rotation.empty()) {
                if (track.rotation.size() != n) throw std::invalid_argument(track.node + ": one rotation per time");
                std::vector<float> v;
                Eigen::Quaterniond last(1, 0, 0, 0);
                for (std::size_t i = 0; i < n; ++i) {
                    if (!finite(track.rotation[i])) throw std::invalid_argument(track.node + ": invalid rotation");
                    Eigen::Quaterniond q = track.rotation[i].normalized();
                    if (i && q.coeffs().dot(last.coeffs()) < 0) q.coeffs() = -q.coeffs();   // no long way round
                    last = q;
                    for (double c : {q.x(), q.y(), q.z(), q.w()}) v.push_back(static_cast<float>(c));
                }
                samplers.push_back({{"input", input}, {"output", addAccessor(g, v, "VEC4", 4)}, {"interpolation", "LINEAR"}});
                channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", found->second}, {"path", "rotation"}}}});
            }
            if (!track.translation.empty()) {
                if (track.translation.size() != n) throw std::invalid_argument(track.node + ": one translation per time");
                std::vector<float> v;
                for (const auto& p : track.translation) {
                    if (!p.allFinite()) throw std::invalid_argument(track.node + ": invalid translation");
                    for (double c : {p.x(), p.y(), p.z()}) v.push_back(static_cast<float>(c));
                }
                samplers.push_back({{"input", input}, {"output", addAccessor(g, v, "VEC3", 3)}, {"interpolation", "LINEAR"}});
                channels.push_back({{"sampler", samplers.size() - 1}, {"target", {{"node", found->second}, {"path", "translation"}}}});
            }
        }
        if (channels.empty()) throw std::invalid_argument("Clip " + clip.name + " animates nothing");
        json animation{{"name", clip.name}, {"samplers", samplers}, {"channels", channels}};
        if (!clip.extrasJson.empty()) animation["extras"] = json::parse(clip.extrasJson);
        animations.push_back(animation);
    }
    writeGlb(outGlb, g);
}

} // namespace hm::xport
