// The preview's player model loader refuses files it cannot use, with a reason.
#include "../tools/PlayerModel.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

namespace {

std::string writeFile(const std::string& name, const std::string& bytes) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path, std::ios::binary) << bytes;
    return path.string();
}

std::string refusal(const std::string& path) {
    try {
        preview::PlayerModel model(path);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

std::string glb(const std::string& json) {
    std::string body = json;
    while (body.size() % 4) body += ' ';
    std::string out = "glTF";
    auto u32 = [&](std::uint32_t v) { out.append(reinterpret_cast<const char*>(&v), 4); };
    u32(2);
    u32(static_cast<std::uint32_t>(12 + 8 + body.size()));
    u32(static_cast<std::uint32_t>(body.size()));
    out += "JSON";
    return out + body;
}

} // namespace

TEST(PlayerModel, RefusesMissingFile) {
    EXPECT_NE(refusal("/nonexistent/model.glb").find("cannot be opened"), std::string::npos);
}

TEST(PlayerModel, RefusesNonGlb) {
    EXPECT_NE(refusal(writeFile("kinetica_not_glb.glb", "hello, not a model")).find("not a glTF binary"),
              std::string::npos);
}

TEST(PlayerModel, RefusesModelWithoutSkeleton) {
    const auto path = writeFile("kinetica_no_skin.glb", glb(R"({"asset":{"version":"2.0"},"nodes":[]})"));
    EXPECT_NE(refusal(path).find("rig_player_model.py"), std::string::npos);
}

TEST(PlayerModel, RefusesSkeletonWithoutKineticaNames) {
    const auto path = writeFile("kinetica_bad_names.glb",
                                glb(R"({"asset":{"version":"2.0"},"nodes":[{"name":"pelvis"}],"skins":[{"joints":[0]}]})"));
    EXPECT_NE(refusal(path).find("no joint named Hips"), std::string::npos);
}
