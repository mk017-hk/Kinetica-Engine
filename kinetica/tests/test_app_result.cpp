// The editor's result reader and --pick parser, on a small made-up result
// folder (no footage, no models).

#include "app/AppPipeline.h"
#include "app/AppResult.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <vector>

namespace fs = std::filesystem;
using hm::app::Result;

namespace {

fs::path freshDir(const char* name) {
    const fs::path d = fs::temp_directory_path() / name;
    fs::remove_all(d);
    fs::create_directories(d / "animation");
    return d;
}

void write(const fs::path& p, const std::string& text) { std::ofstream(p) << text; }

std::string frameRow(int frame, const char* left, const char* right, double shift) {
    nlohmann::json j;
    j["frame"] = frame;
    j["time_s"] = frame / 30.0;
    nlohmann::json p = nlohmann::json::array(), q = nlohmann::json::array();
    for (int k = 0; k < 22; ++k) {
        p.push_back({0.0, 0.0, 0.05 * k});
        q.push_back({1.0, 0.0, 0.0, 0.0});
    }
    j["rig_local_m"] = p;
    j["rig_rotations_wxyz"] = q;
    j["c6"]["state"] = {left, right};
    j["grounding"]["shift_m"] = shift;
    j["box_px"] = {10, 20, 110, 320};
    return j.dump() + "\n";
}

fs::path goodResult() {
    const fs::path d = freshDir("kinetica_app_result_test");
    write(d / "clip.glb", "glTF");
    write(d / "animation" / "frames.jsonl",
          frameRow(0, "stance", "airborne", 0.0) + frameRow(1, "toe_pivot", "release", -0.12) +
              "{\"frame\": 2}\n");   // a row with no body is skipped
    write(d / "motion.json",
          R"({"model": {"backbones": "ONNX Runtime int8"}, "rest_standing_height_m": 1.71,
              "diagnostics": {"reprojection_px_median": 5.5}, "video": {"fps": 29.97, "width": 720, "height": 1280}})");
    write(d / "animation.log",
          "Grounding: floor 3.97 cm; 1 of 2 frames lowered, most 12 cm; frames 101-119 airborne too long to be real, "
          "put back on the floor\n"
          "Foot planting (C6): 20 anchors over 2 frames\n"
          "Game export: 2 keys\n");
    write(d / "check.log", "{\n  \"keys\": 2,\n  \"root_mode\": \"in-place\"\n}\nOK: the file plays the preview's motion\n");
    return d;
}

} // namespace

TEST(AppResult, ReadsAFinishedResult) {
    std::string why;
    const auto r = Result::load(goodResult(), &why);
    ASSERT_TRUE(r) << why;
    ASSERT_EQ(r->frames.size(), 2u);
    EXPECT_EQ(r->video, "clip");
    EXPECT_DOUBLE_EQ(r->frames[1].joints[21][2], 0.05 * 21);
    EXPECT_DOUBLE_EQ(r->frames[1].groundShiftM, -0.12);
    EXPECT_DOUBLE_EQ(r->frames[0].box[3], 320);
    EXPECT_TRUE(r->planted(0, 0));     // stance
    EXPECT_FALSE(r->planted(0, 1));    // airborne
    EXPECT_TRUE(r->planted(1, 0));     // toe pivot counts as planted
    EXPECT_FALSE(r->planted(1, 1));    // release
    EXPECT_FALSE(r->planted(9, 0));    // past the end
    EXPECT_DOUBLE_EQ(r->fps, 29.97);
    EXPECT_EQ(r->clipHeight, 1280);
    EXPECT_DOUBLE_EQ(r->restHeightM, 1.71);
    EXPECT_DOUBLE_EQ(r->fitPxMedian, 5.5);
    ASSERT_TRUE(r->airborne);
    EXPECT_EQ((*r->airborne)[0], 101);
    EXPECT_EQ((*r->airborne)[1], 119);
    EXPECT_FALSE(r->planting.empty());
    EXPECT_FALSE(r->exportLine.empty());
    EXPECT_TRUE(r->checkPassed);
    EXPECT_EQ(r->rootMode, "in-place");
}

TEST(AppResult, CheckWithoutOkIsNotPassed) {
    const fs::path d = goodResult();
    write(d / "check.log", "{\"keys\": 2}\nFAILED: joint drift\n");
    const auto r = Result::load(d);
    ASSERT_TRUE(r);
    EXPECT_FALSE(r->checkPassed);
}

TEST(AppResult, RefusesWithAReasonInsteadOfThrowing) {
    std::string why;
    EXPECT_FALSE(Result::load(fs::temp_directory_path() / "kinetica_no_such_folder", &why));
    EXPECT_NE(why.find("not a folder"), std::string::npos);

    fs::path d = freshDir("kinetica_app_result_noglb");
    EXPECT_FALSE(Result::load(d, &why));
    EXPECT_NE(why.find(".glb"), std::string::npos);

    d = goodResult();
    fs::remove(d / "animation" / "frames.jsonl");
    EXPECT_FALSE(Result::load(d, &why));
    EXPECT_NE(why.find("frames.jsonl"), std::string::npos);

    d = goodResult();
    write(d / "animation" / "frames.jsonl", "{\"frame\": 0}\n");
    EXPECT_FALSE(Result::load(d, &why));
    EXPECT_NE(why.find("no frames"), std::string::npos);

    d = goodResult();
    write(d / "animation" / "frames.jsonl", "{not json\n");
    EXPECT_FALSE(Result::load(d, &why));
    EXPECT_NE(why.find("could not read"), std::string::npos);

    d = goodResult();
    write(d / "animation" / "frames.jsonl", "{\"frame\": 0, \"rig_local_m\": [], \"rig_rotations_wxyz\": []}\n");
    EXPECT_FALSE(Result::load(d, &why));
    EXPECT_NE(why.find("22-joint"), std::string::npos);
}

TEST(AppPick, ParsesFrameAndPoint) {
    const auto p = hm::app::parsePick("12:282.5,599");
    ASSERT_TRUE(p);
    EXPECT_EQ((*p)[0], 12);
    EXPECT_DOUBLE_EQ((*p)[1], 282.5);
    EXPECT_DOUBLE_EQ((*p)[2], 599);
    EXPECT_FALSE(hm::app::parsePick(""));
    EXPECT_FALSE(hm::app::parsePick("282,599"));
    EXPECT_FALSE(hm::app::parsePick("-1:2,3"));
    EXPECT_FALSE(hm::app::parsePick("0:2,3x"));
}

namespace {

// A minimal MP4: ftyp, a sound track, then a video track whose tkhd holds
// the rotation matrix, and some media data.
using Bytes = std::vector<unsigned char>;
void put32(Bytes& b, std::uint32_t v) {
    for (int s = 24; s >= 0; s -= 8) b.push_back(static_cast<unsigned char>(v >> s));
}
Bytes box(const char* type, const Bytes& body) {
    Bytes b;
    put32(b, static_cast<std::uint32_t>(8 + body.size()));
    b.insert(b.end(), type, type + 4);
    b.insert(b.end(), body.begin(), body.end());
    return b;
}
Bytes cat(std::initializer_list<Bytes> parts) {
    Bytes b;
    for (const auto& p : parts) b.insert(b.end(), p.begin(), p.end());
    return b;
}
Bytes tkhd(int version, int a, int bb, int c, int d, int w, int h) {
    Bytes t{static_cast<unsigned char>(version), 0, 0, 7};
    t.resize(t.size() + (version == 1 ? 32 : 20) + 16, 0);
    for (int v : {a, bb, 0, c, d, 0, 0, 0, 0x4000}) put32(t, static_cast<std::uint32_t>(v * (v == 0x4000 ? 1 : 65536)));
    put32(t, static_cast<std::uint32_t>(w) << 16);
    put32(t, static_cast<std::uint32_t>(h) << 16);
    return box("tkhd", t);
}
Bytes trak(const char* handler, const Bytes& header) {
    Bytes hdlr{0, 0, 0, 0, 0, 0, 0, 0};
    hdlr.insert(hdlr.end(), handler, handler + 4);
    hdlr.resize(hdlr.size() + 12, 0);
    return box("trak", cat({header, box("mdia", box("hdlr", hdlr))}));
}
fs::path writeMp4(const char* name, const Bytes& moov, bool moovLast = false) {
    const fs::path p = fs::temp_directory_path() / name;
    const Bytes ftyp = box("ftyp", Bytes{'i', 's', 'o', 'm', 0, 0, 2, 0});
    const Bytes mdat = box("mdat", Bytes(5000, 0x55));
    const Bytes all = moovLast ? cat({ftyp, mdat, moov}) : cat({ftyp, moov, mdat});
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(all.data()), std::streamsize(all.size()));
    return p;
}
fs::path phoneVideo(const char* name, int a, int b, int c, int d, int version = 0, bool moovLast = false) {
    return writeMp4(name,
                    box("moov", cat({trak("soun", tkhd(0, 1, 0, 0, 1, 0, 0)), trak("vide", tkhd(version, a, b, c, d, 1920, 1080))})),
                    moovLast);
}

} // namespace

TEST(AppVideoTurn, ReadsTheVideoTracksMatrix) {
    // (a b c d) as phones write them; degrees is the clockwise turn to upright.
    const auto t0 = hm::app::videoTurn(phoneVideo("kt0.mp4", 1, 0, 0, 1));
    const auto t90 = hm::app::videoTurn(phoneVideo("kt90.mov", 0, 1, -1, 0));
    const auto t180 = hm::app::videoTurn(phoneVideo("kt180.mp4", -1, 0, 0, -1));
    const auto t270 = hm::app::videoTurn(phoneVideo("kt270.mp4", 0, -1, 1, 0));
    ASSERT_TRUE(t0 && t90 && t180 && t270);
    EXPECT_EQ(t0->degrees, 0);
    EXPECT_EQ(t90->degrees, 90);
    EXPECT_EQ(t180->degrees, 180);
    EXPECT_EQ(t270->degrees, 270);
    EXPECT_EQ(t90->width, 1920);   // the video track's size, not the sound track's
    EXPECT_EQ(t90->height, 1080);
}

TEST(AppVideoTurn, Version1HeaderAndMoovAfterTheMedia) {
    const auto t = hm::app::videoTurn(phoneVideo("kt90v1.mp4", 0, 1, -1, 0, 1, true));
    ASSERT_TRUE(t);
    EXPECT_EQ(t->degrees, 90);
    EXPECT_EQ(t->width, 1920);
}

TEST(AppVideoTurn, NothingForOtherFiles) {
    EXPECT_FALSE(hm::app::videoTurn(fs::temp_directory_path() / "kinetica_no_such_video.mp4"));
    const fs::path text = fs::temp_directory_path() / "kinetica_not_video.mp4";
    write(text, "this is not an mp4 file at all");
    EXPECT_FALSE(hm::app::videoTurn(text));
    // An MP4 with only a sound track has no video turn.
    EXPECT_FALSE(hm::app::videoTurn(writeMp4("ksound.mp4", box("moov", trak("soun", tkhd(0, 1, 0, 0, 1, 0, 0))))));
}

TEST(AppJoints, ParentsComeBeforeChildren) {
    for (int k = 0; k < hm::app::kBodyJoints; ++k) EXPECT_LT(hm::app::kBodyJointParents[k], k);
    EXPECT_STREQ(hm::app::kBodyJointNames[16], "LeftFoot");
    EXPECT_EQ(hm::app::kBodyJointParents[16], 15);
}

TEST(AppGemxEngine, AppleGpuForNormalRunsOnAppleSilicon) {
    using hm::app::gemxEngine;
    // Fast mode: 8-bit ONNX everywhere it is installed.
    EXPECT_EQ(gemxEngine(true, true, true).args, " --backend onnx --onnx-precision int8");
    EXPECT_EQ(gemxEngine(true, true, false).args, " --backend onnx --onnx-precision int8");
    // Normal runs: ONNX on other machines, PyTorch (Apple GPU) on Apple Silicon.
    EXPECT_EQ(gemxEngine(true, false, false).args, " --backend onnx");
    EXPECT_EQ(gemxEngine(true, false, true).args, "");
    EXPECT_EQ(gemxEngine(true, false, true).label, "PyTorch, Apple GPU if available");
    // Without ONNX: PyTorch.
    EXPECT_EQ(gemxEngine(false, false, false).args, "");
    EXPECT_EQ(gemxEngine(false, false, false).label, "PyTorch");
    // KINETICA_GEMX_BACKEND overrides, but cannot force a missing ONNX install.
    EXPECT_EQ(gemxEngine(true, false, true, "onnx").args, " --backend onnx");
    EXPECT_EQ(gemxEngine(true, false, false, "torch").args, "");
    EXPECT_EQ(gemxEngine(false, false, false, "onnx").args, "");
}
