#include <gtest/gtest.h>

#include "Kinetica/export/GltfAnimation.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

using hm::xport::GltfClip;
using hm::xport::GltfExportOptions;
using hm::xport::GltfNodeTrack;
using json = nlohmann::json;

namespace {

namespace fs = std::filesystem;

struct Parsed {
    json doc;
    std::vector<std::uint8_t> bin;
};

void writeGlb(const fs::path& path, const json& doc, std::vector<std::uint8_t> bin) {
    std::string text = doc.dump();
    while (text.size() % 4) text.push_back(' ');
    while (bin.size() % 4) bin.push_back(0);
    std::ofstream out(path, std::ios::binary);
    auto put = [&](std::uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    out.write("glTF", 4);
    put(2);
    put(static_cast<std::uint32_t>(12 + 8 + text.size() + 8 + bin.size()));
    put(static_cast<std::uint32_t>(text.size()));
    put(0x4E4F534A);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    put(static_cast<std::uint32_t>(bin.size()));
    put(0x004E4942);
    out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
}

Parsed readGlb(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<std::uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u32 = [&](std::size_t at) { std::uint32_t v; std::memcpy(&v, b.data() + at, 4); return v; };
    EXPECT_EQ(std::memcmp(b.data(), "glTF", 4), 0);
    EXPECT_EQ(u32(8), b.size());
    Parsed p;
    const std::uint32_t jsonLength = u32(12);
    EXPECT_EQ(jsonLength % 4, 0u);
    p.doc = json::parse(b.begin() + 20, b.begin() + 20 + jsonLength);
    const std::size_t at = 20 + jsonLength;
    const std::uint32_t binLength = u32(at);
    EXPECT_EQ(binLength % 4, 0u);
    p.bin.assign(b.begin() + static_cast<std::ptrdiff_t>(at + 8), b.begin() + static_cast<std::ptrdiff_t>(at + 8 + binLength));
    return p;
}

std::vector<float> floats(const Parsed& p, int accessor) {
    const auto& a = p.doc["accessors"][static_cast<std::size_t>(accessor)];
    const auto& v = p.doc["bufferViews"][a["bufferView"].get<std::size_t>()];
    const std::size_t width = a["type"] == "MAT4" ? 16 : a["type"] == "VEC4" ? 4 : a["type"] == "VEC3" ? 3 : 1;
    std::vector<float> out(a["count"].get<std::size_t>() * width);
    std::memcpy(out.data(), p.bin.data() + v.value("byteOffset", std::size_t{0}), out.size() * 4);
    return out;
}

/// A tiny rig: a scene root "player" holding Hips (1 m up) and Spine above it.
fs::path tinyRig(const std::string& name, bool meshNamedLikeAJoint = false) {
    const fs::path path = fs::temp_directory_path() / name;
    std::vector<float> ibm;
    for (float y : {-1.f, -1.5f}) {
        const float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, y, 0, 1};
        ibm.insert(ibm.end(), m, m + 16);
    }
    std::vector<std::uint8_t> bin(ibm.size() * 4);
    std::memcpy(bin.data(), ibm.data(), bin.size());
    json doc = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", json::array({{{"nodes", json::array({0})}}})},
        {"nodes", json::array({{{"name", "player"}, {"children", json::array({1})}},
                               {{"name", "Hips"}, {"translation", {0, 1, 0}}, {"children", json::array({2})}},
                               {{"name", "Spine"}, {"translation", {0, 0.5, 0}}}})},
        {"skins", json::array({{{"joints", json::array({1, 2})}, {"inverseBindMatrices", 0}, {"skeleton", 1}}})},
        {"accessors", json::array({{{"bufferView", 0}, {"componentType", 5126}, {"count", 2}, {"type", "MAT4"}}})},
        {"bufferViews", json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", bin.size()}}})},
        {"buffers", json::array({{{"byteLength", bin.size()}}})}};
    if (meshNamedLikeAJoint) {
        doc["nodes"].push_back({{"name", "Hips"}});   // e.g. a mesh part called "Head"
        doc["nodes"][0]["children"].push_back(3);
    }
    writeGlb(path, doc, bin);
    return path;
}

GltfClip twoFrames() {
    GltfClip clip;
    clip.name = "test";
    clip.times = {0.0, 0.04};
    GltfNodeTrack hips{"Hips", {}, {}};
    hips.rotation = {Eigen::Quaterniond::Identity(),
                     Eigen::Quaterniond(Eigen::AngleAxisd(0.5, Eigen::Vector3d::UnitY()))};
    hips.translation = {{0, 1, 0}, {0.1, 0.9, 0}};
    clip.tracks.push_back(hips);
    clip.extrasJson = R"({"source":"unit test"})";
    return clip;
}

} // namespace

TEST(GltfAnimation, ReadsTheSkeleton) {
    const auto path = tinyRig("hm_gltf_read.glb");
    const auto s = hm::xport::readGltfSkeleton(path.string());
    ASSERT_EQ(s.names.size(), 2u);
    EXPECT_EQ(s.names[0], "Hips");
    EXPECT_EQ(s.parents[0], -1);
    EXPECT_EQ(s.parents[1], 0);
    EXPECT_NEAR(s.translation[1].y(), 0.5, 1e-12);
}

TEST(GltfAnimation, AddsAnAnimationWithTimesAndValues) {
    const auto in = tinyRig("hm_gltf_in.glb");
    const auto out = fs::temp_directory_path() / "hm_gltf_out.glb";
    hm::xport::writeAnimatedGlb(in.string(), out.string(), {twoFrames()});
    const auto p = readGlb(out);
    ASSERT_EQ(p.doc["animations"].size(), 1u);
    const auto& a = p.doc["animations"][0];
    EXPECT_EQ(a["name"], "test");
    EXPECT_EQ(a["extras"]["source"], "unit test");
    ASSERT_EQ(a["channels"].size(), 2u);
    const int input = a["samplers"][0]["input"];
    const auto t = floats(p, input);
    ASSERT_EQ(t.size(), 2u);
    EXPECT_FLOAT_EQ(t[1], 0.04f);
    EXPECT_FLOAT_EQ(p.doc["accessors"][input]["max"][0].get<float>(), 0.04f);   // the spec requires min/max here
    const auto q = floats(p, a["samplers"][0]["output"]);
    EXPECT_NEAR(q[4 + 1], std::sin(0.25), 1e-6);   // y of the second frame (xyzw)
    EXPECT_NEAR(q[4 + 3], std::cos(0.25), 1e-6);
    EXPECT_EQ(p.doc["buffers"][0]["byteLength"].get<std::size_t>(), p.bin.size());
    EXPECT_EQ(a["channels"][1]["target"]["path"], "translation");
    EXPECT_EQ(a["channels"][1]["target"]["node"], 1);
}

TEST(GltfAnimation, KeepsQuaternionSignsContinuous) {
    const auto in = tinyRig("hm_gltf_sign_in.glb");
    const auto out = fs::temp_directory_path() / "hm_gltf_sign_out.glb";
    GltfClip clip = twoFrames();
    clip.tracks[0].translation.clear();
    clip.tracks[0].rotation[1].coeffs() *= -1.0;   // same turn, other sign
    hm::xport::writeAnimatedGlb(in.string(), out.string(), {clip});
    const auto p = readGlb(out);
    const auto q = floats(p, p.doc["animations"][0]["samplers"][0]["output"]);
    EXPECT_GT(q[7], 0.f);   // flipped back so engines do not spin the long way round
}

TEST(GltfAnimation, InsertsARootJointWithoutMovingTheMesh) {
    const auto in = tinyRig("hm_gltf_root_in.glb");
    const auto out = fs::temp_directory_path() / "hm_gltf_root_out.glb";
    GltfExportOptions options;
    options.rootJoint = "root";
    GltfClip clip = twoFrames();
    clip.tracks.push_back({"root", {}, {{0, 0, 0}, {0.2, 0, 0}}});
    hm::xport::writeAnimatedGlb(in.string(), out.string(), {clip}, options);
    const auto p = readGlb(out);
    const auto& nodes = p.doc["nodes"];
    ASSERT_EQ(nodes.size(), 4u);
    EXPECT_EQ(nodes[3]["name"], "root");
    EXPECT_EQ(nodes[3]["children"][0], 1);
    EXPECT_EQ(nodes[0]["children"][0], 3);
    const auto& skin = p.doc["skins"][0];
    ASSERT_EQ(skin["joints"].size(), 3u);
    EXPECT_EQ(skin["joints"][0], 1);   // existing joint indices unchanged
    EXPECT_EQ(skin["joints"][2], 3);
    EXPECT_EQ(skin["skeleton"], 3);
    const auto ibm = floats(p, skin["inverseBindMatrices"]);
    ASSERT_EQ(ibm.size(), 48u);
    EXPECT_FLOAT_EQ(ibm[13], -1.f);    // the old matrices are kept
    EXPECT_FLOAT_EQ(ibm[32], 1.f);     // the root sits at the player's origin
    EXPECT_FLOAT_EQ(ibm[45], 0.f);
    const auto s = hm::xport::readGltfSkeleton(out.string());
    EXPECT_EQ(s.parents[0], 2);        // Hips now hangs from root
}

TEST(GltfAnimation, RefusesBadInput) {
    const auto in = tinyRig("hm_gltf_bad_in.glb");
    const auto out = fs::temp_directory_path() / "hm_gltf_bad_out.glb";
    fs::remove(out);
    auto bad = twoFrames();
    bad.tracks[0].node = "Nobody";
    EXPECT_THROW(hm::xport::writeAnimatedGlb(in.string(), out.string(), {bad}), std::invalid_argument);
    bad = twoFrames();
    bad.times = {0.0, 0.0};
    EXPECT_THROW(hm::xport::writeAnimatedGlb(in.string(), out.string(), {bad}), std::invalid_argument);
    bad = twoFrames();
    bad.tracks[0].translation.pop_back();
    EXPECT_THROW(hm::xport::writeAnimatedGlb(in.string(), out.string(), {bad}), std::invalid_argument);
    bad = twoFrames();
    bad.tracks[0].translation[1].x() = NAN;
    EXPECT_THROW(hm::xport::writeAnimatedGlb(in.string(), out.string(), {bad}), std::invalid_argument);
    bad = twoFrames();
    bad.tracks.push_back(bad.tracks[0]);
    EXPECT_THROW(hm::xport::writeAnimatedGlb(in.string(), out.string(), {bad}), std::invalid_argument);
    GltfExportOptions taken;
    taken.rootJoint = "Spine";
    EXPECT_THROW(hm::xport::writeAnimatedGlb(in.string(), out.string(), {twoFrames()}, taken), std::invalid_argument);
    EXPECT_FALSE(fs::exists(out));
    std::ofstream(fs::temp_directory_path() / "hm_not_a.glb") << "hello";
    EXPECT_THROW(hm::xport::readGltfSkeleton((fs::temp_directory_path() / "hm_not_a.glb").string()), std::runtime_error);
}

TEST(GltfAnimation, AnimatesTheJointWhenAMeshNodeSharesItsName) {
    const auto in = tinyRig("hm_gltf_shared_in.glb", true);
    const auto out = fs::temp_directory_path() / "hm_gltf_shared_out.glb";
    hm::xport::writeAnimatedGlb(in.string(), out.string(), {twoFrames()});
    const auto p = readGlb(out);
    EXPECT_EQ(p.doc["animations"][0]["channels"][0]["target"]["node"], 1);
}
