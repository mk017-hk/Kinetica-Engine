#pragma once
// The Kinetica app's stages, run one after another on a background thread:
// open the video, find the people, pick the player, GEM-X, build the
// animation, check the game file. Each stage is one of Kinetica's own tools;
// nothing here fakes a result, and a failed stage stops the run.

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <array>
#include <condition_variable>
#include <functional>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace hm::app {

struct PipelineOptions {
    std::filesystem::path video;        ///< the owner's video
    std::filesystem::path out;          ///< result folder (must not exist yet)
    std::filesystem::path repo;         ///< holds tools/, models/ and assets/
    std::filesystem::path tools;        ///< holds the kinetica_preview program
    std::filesystem::path python;       ///< GEM-X's Python
    std::filesystem::path gemxModels;   ///< GEM-X weights (and onnx/)
    std::string root = "in-place";      ///< game file root: in-place or motion
    bool fast = false;                  ///< GEM-X 8-bit ONNX backbones
    std::string pick;                   ///< FRAME:X,Y to skip the click
};

struct StageInfo {
    std::string name, detail;
    enum State { Waiting, Running, Done, Failed } state = Waiting;
    double took = 0;
};

class Pipeline {
public:
    static constexpr int kStages = 6;
    enum StageId { Open = 0, People, Pick, Body, Build, Check };

    explicit Pipeline(PipelineOptions options);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    void start();
    /// Stop: the running tool is ended (on macOS and Linux) and no further
    /// stage starts.
    void cancel();

    struct Snapshot {
        std::vector<StageInfo> stages;
        int current = 0;
        double progress = 0;      ///< 0..1, or <0 when unknown
        double stageSeconds = 0;  ///< time in the running stage
        double totalSeconds = 0;
        std::string status;
        bool finished = false, failed = false, waitingForPick = false;
        std::size_t consoleLines = 0;
    };
    Snapshot snapshot() const;
    /// Console lines from `from` on (every tool's output, and the app's own).
    std::vector<std::string> console(std::size_t from = 0) const;

    /// The people found on every frame of the prepared clip (one JSON row per
    /// frame, from kinetica_preview); empty until stage 2 is done.
    std::vector<nlohmann::json> people() const;
    /// Confirm the player to follow: a pixel inside their box on `frame`.
    void choose(int frame, double x, double y);

    bool onnxAvailable() const;
    void setFast(bool fast);   ///< takes effect if GEM-X has not started
    bool fast() const { return fast_; }

    const PipelineOptions& options() const { return options_; }
    std::filesystem::path clip() const { return options_.out / "clip.mp4"; }
    std::filesystem::path glb() const;

private:
    void run();
    bool runTool(const std::string& command, const std::filesystem::path& log,
                 const std::function<double(const std::vector<std::string>&)>& progress);
    void startStage(int k);
    void finishStage(const std::string& detail);
    void fail(const std::string& why);
    void say(const std::string& line);

    PipelineOptions options_;
    std::atomic<bool> fast_{false}, cancelled_{false};
    std::thread thread_;
    mutable std::mutex mutex_;
    std::condition_variable picked_;
    std::vector<StageInfo> stages_;
    int current_ = 0;
    double progress_ = -1;
    std::string status_;
    std::vector<std::string> console_;
    std::vector<nlohmann::json> people_;
    std::optional<std::array<double, 3>> choice_;   // frame, x, y
    bool finished_ = false, failed_ = false, waiting_ = false;
    long childPid_ = 0;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now(), stageStart_ = start_,
                                          end_{};
};

/// "FRAME:X,Y" -> frame, x, y.
std::optional<std::array<double, 3>> parsePick(const std::string& text);
/// Where tools/kinetica_gemx.py is, searching upwards from `start`.
std::filesystem::path findRepo(const std::filesystem::path& start);

/// How a phone video must be turned to stand upright, read from the file
/// itself (the MP4/MOV video track's tkhd matrix), because OpenCV reports
/// this tag with opposite signs in different versions (4.6: 270, 4.13: 90
/// for the same file). degrees is clockwise: 0, 90, 180 or 270; width and
/// height are the track's stored (unturned) size. nullopt for files that
/// are not MP4/MOV or have no video track.
struct VideoTurn {
    int degrees = 0;
    int width = 0, height = 0;
};
std::optional<VideoTurn> videoTurn(const std::filesystem::path& video);

/// How the app runs GEM-X: the engine and its label for the status line.
/// Fast mode uses the 8-bit ONNX networks when they are installed. Otherwise
/// ONNX Runtime is used when installed, except on an Apple Silicon Mac, where
/// PyTorch runs the networks on the Apple GPU ("--device auto" picks it).
/// `force` ("torch" or "onnx", from KINETICA_GEMX_BACKEND) overrides the
/// choice for normal runs; ONNX is only forced when it is installed.
struct GemxEngine {
    std::string args;   ///< extra arguments for tools/kinetica_gemx.py
    std::string label;  ///< e.g. "PyTorch, Apple GPU if available"
};
GemxEngine gemxEngine(bool onnxInstalled, bool fast, bool appleSilicon, const std::string& force = {});
bool isAppleSilicon();

} // namespace hm::app
