#pragma once
// A finished Kinetica result folder (what the app writes next to a video),
// read back for the editor: the player's animated skeleton, each boot's
// planted state, grounding, the stage logs and the game file check. Every
// number shown in the editor comes from these files.

#include <nlohmann/json.hpp>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace hm::app {

/// Kinetica's 22-joint body (core/Types.h order).
constexpr int kBodyJoints = 22;
extern const std::array<const char*, kBodyJoints> kBodyJointNames;
extern const std::array<int, kBodyJoints> kBodyJointParents;

struct ResultFrame {
    int frame = 0;          ///< frame number in clip.mp4
    double time = 0;        ///< seconds
    std::array<std::array<double, 3>, kBodyJoints> joints{};      ///< metres, z up (rig_local_m)
    std::array<std::array<double, 4>, kBodyJoints> rotations{};   ///< w x y z (rig_rotations_wxyz)
    std::array<std::string, 2> foot;   ///< left, right: airborne, landing, stance, toe_pivot, release
    double groundShiftM = 0;           ///< how far grounding lowered this frame
    std::array<double, 4> box{};       ///< followed player's box in clip pixels (x0 y0 x1 y1)
};

struct Result {
    std::filesystem::path dir, clip, glb, anim;
    std::vector<ResultFrame> frames;
    double fps = 30;
    int clipWidth = 0, clipHeight = 0;
    std::string video;   ///< the source video's name, from the folder
    nlohmann::json model;            ///< motion.json "model" (which networks ran)
    double restHeightM = 0, fitPxMedian = 0;
    nlohmann::json check;            ///< check_gltf_animation.py's result
    bool checkPassed = false;
    std::string rootMode;
    /// Lines from animation.log, by what they report.
    std::string grounding, planting, smoothing, footLock, floor, exportLine;
    std::optional<std::array<int, 2>> airborne;   ///< frames grounding put back on the floor
    std::vector<std::string> logs;               ///< every stage log, in order

    /// True when that boot is planted (stance or toe pivot) on frame index k.
    bool planted(std::size_t k, int side) const;

    /// Reads a result folder. Refuses (nullopt, with the reason in why) when
    /// there is no .glb, no frames, or a file cannot be parsed; never throws.
    static std::optional<Result> load(const std::filesystem::path& dir, std::string* why = nullptr);

private:
    static std::optional<Result> loadOrThrow(const std::filesystem::path& dir, std::string* why);
};

} // namespace hm::app
