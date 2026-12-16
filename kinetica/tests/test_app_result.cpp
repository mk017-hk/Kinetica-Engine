// The editor's result reader and --pick parser, on a small made-up result
// folder (no footage, no models).

#include "app/AppPipeline.h"
#include "app/AppResult.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>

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

TEST(AppJoints, ParentsComeBeforeChildren) {
    for (int k = 0; k < hm::app::kBodyJoints; ++k) EXPECT_LT(hm::app::kBodyJointParents[k], k);
    EXPECT_STREQ(hm::app::kBodyJointNames[16], "LeftFoot");
    EXPECT_EQ(hm::app::kBodyJointParents[16], 15);
}
