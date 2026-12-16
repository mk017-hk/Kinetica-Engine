#include "AppPipeline.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#else
#include <csignal>
#include <sys/wait.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace hm::app {
namespace {

std::string quote(const fs::path& p) { return "\"" + p.string() + "\""; }

std::size_t countLines(const fs::path& file) {
    std::ifstream in(file);
    return static_cast<std::size_t>(
        std::count(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>(), '\n'));
}

} // namespace

std::optional<std::array<double, 3>> parsePick(const std::string& text) {
    int f = 0;
    double x = 0, y = 0;
    char tail = 0;
    if (std::sscanf(text.c_str(), "%d:%lf,%lf%c", &f, &x, &y, &tail) != 3 || f < 0) return std::nullopt;
    return std::array<double, 3>{double(f), x, y};
}

namespace {

/// One MP4/MOV box: its type and where its contents start and end.
struct Box {
    std::string type;
    std::uint64_t start = 0, end = 0;
};

std::uint32_t be32(const unsigned char* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}

std::uint64_t be64(const unsigned char* p) { return (std::uint64_t(be32(p)) << 32) | be32(p + 4); }

/// The boxes directly inside buf[start, end).
std::vector<Box> children(const std::vector<unsigned char>& buf, std::uint64_t start, std::uint64_t end) {
    std::vector<Box> out;
    for (std::uint64_t i = start; i + 8 <= end;) {
        std::uint64_t size = be32(&buf[i]), header = 8;
        if (size == 1 && i + 16 <= end) size = be64(&buf[i + 8]), header = 16;
        else if (size == 0) size = end - i;
        if (size < header || i + size > end) break;
        out.push_back({std::string(reinterpret_cast<const char*>(&buf[i + 4]), 4), i + header, i + size});
        i += size;
    }
    return out;
}

} // namespace

std::optional<VideoTurn> videoTurn(const fs::path& video) {
    std::ifstream in(video, std::ios::binary);
    if (!in) return std::nullopt;
    // Find the top-level moov box without reading the (large) media data.
    std::vector<unsigned char> moov;
    for (int guard = 0; guard < 64 && moov.empty(); ++guard) {
        unsigned char h[16];
        if (!in.read(reinterpret_cast<char*>(h), 8)) return std::nullopt;
        std::uint64_t size = be32(h), header = 8;
        if (size == 1) {
            if (!in.read(reinterpret_cast<char*>(h + 8), 8)) return std::nullopt;
            size = be64(h + 8), header = 16;
        }
        if (size != 0 && size < header) return std::nullopt;
        const std::string type(reinterpret_cast<char*>(h + 4), 4);
        if (type == "moov") {
            if (size == 0 || size - header > (std::uint64_t(256) << 20)) return std::nullopt;
            moov.resize(size - header);
            if (!in.read(reinterpret_cast<char*>(moov.data()), std::streamsize(moov.size()))) return std::nullopt;
        } else {
            if (size == 0) return std::nullopt;
            in.seekg(std::streamoff(size - header), std::ios::cur);
        }
    }
    for (const Box& trak : children(moov, 0, moov.size())) {
        if (trak.type != "trak") continue;
        std::optional<Box> tkhd;
        bool video = false;
        for (const Box& b : children(moov, trak.start, trak.end)) {
            if (b.type == "tkhd") tkhd = b;
            if (b.type == "mdia")
                for (const Box& m : children(moov, b.start, b.end))
                    if (m.type == "hdlr" && m.start + 12 <= m.end &&
                        std::string(reinterpret_cast<const char*>(&moov[m.start + 8]), 4) == "vide")
                        video = true;
        }
        if (!video || !tkhd) continue;
        // tkhd: version/flags, times and ids (20 bytes, or 32 in version 1),
        // 8 reserved, layer, group, volume, 2 reserved (8), then the matrix.
        const std::uint64_t at = tkhd->start + 4 + (moov[tkhd->start] == 1 ? 32 : 20) + 16;
        if (at + 44 > tkhd->end) return std::nullopt;
        const auto fixed = [&](std::uint64_t k) { return double(std::int32_t(be32(&moov[at + 4 * k]))) / 65536.0; };
        const double a = fixed(0), b = fixed(1);
        int degrees = int(std::lround(std::atan2(b, a) * 180.0 / 3.14159265358979323846));
        degrees = ((degrees % 360) + 360) % 360;
        degrees = (degrees + 45) / 90 * 90 % 360;
        return VideoTurn{degrees, int(be32(&moov[at + 36]) >> 16), int(be32(&moov[at + 40]) >> 16)};
    }
    return std::nullopt;
}

bool isAppleSilicon() {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    return true;
#else
    return false;
#endif
}

GemxEngine gemxEngine(bool onnxInstalled, bool fast, bool appleSilicon, const std::string& force) {
    if (onnxInstalled && fast) return {" --backend onnx --onnx-precision int8", "ONNX Runtime, 8-bit"};
    const bool onnx = onnxInstalled && (force == "onnx" || (force != "torch" && !appleSilicon));
    if (onnx) return {" --backend onnx", "ONNX Runtime, 32-bit"};
    return {"", appleSilicon ? "PyTorch, Apple GPU if available" : "PyTorch"};
}

fs::path findRepo(const fs::path& start) {
    for (fs::path p = fs::absolute(start); !p.empty(); p = p.parent_path()) {
        if (fs::exists(p / "tools" / "kinetica_gemx.py")) return p;
        if (p == p.parent_path()) break;
    }
    return {};
}

Pipeline::Pipeline(PipelineOptions options) : options_(std::move(options)), fast_(options_.fast) {
    for (const char* name : {"Open", "People", "Pick", "GEM-X", "Animate", "Check"}) stages_.push_back({name, ""});
}

Pipeline::~Pipeline() {
    cancel();
    if (thread_.joinable()) thread_.join();
}

void Pipeline::start() { thread_ = std::thread([this] { run(); }); }

void Pipeline::cancel() {
    cancelled_ = true;
    picked_.notify_all();
    std::lock_guard lock(mutex_);
#ifndef _WIN32
    if (childPid_ > 0) ::kill(static_cast<pid_t>(childPid_), SIGTERM);
#endif
}

bool Pipeline::onnxAvailable() const { return fs::exists(options_.gemxModels / "onnx" / "manifest.json"); }

void Pipeline::setFast(bool fast) { fast_ = fast && onnxAvailable(); }

fs::path Pipeline::glb() const { return options_.out / (options_.video.stem().string() + ".glb"); }

Pipeline::Snapshot Pipeline::snapshot() const {
    std::lock_guard lock(mutex_);
    Snapshot s;
    s.stages = stages_;
    s.current = current_;
    s.progress = progress_;
    const auto now = finished_ ? end_ : Clock::now();
    s.stageSeconds = std::chrono::duration<double>(now - stageStart_).count();
    s.totalSeconds = std::chrono::duration<double>(now - start_).count();
    s.status = status_;
    s.finished = finished_;
    s.failed = failed_;
    s.waitingForPick = waiting_;
    s.consoleLines = console_.size();
    return s;
}

std::vector<std::string> Pipeline::console(std::size_t from) const {
    std::lock_guard lock(mutex_);
    if (from >= console_.size()) return {};
    return {console_.begin() + static_cast<long>(from), console_.end()};
}

std::vector<json> Pipeline::people() const {
    std::lock_guard lock(mutex_);
    return people_;
}

void Pipeline::choose(int frame, double x, double y) {
    {
        std::lock_guard lock(mutex_);
        choice_ = std::array<double, 3>{double(frame), x, y};
    }
    picked_.notify_all();
}

void Pipeline::say(const std::string& line) {
    std::lock_guard lock(mutex_);
    console_.push_back(line);
}

void Pipeline::startStage(int k) {
    std::lock_guard lock(mutex_);
    current_ = k;
    stages_[static_cast<std::size_t>(k)].state = StageInfo::Running;
    stageStart_ = Clock::now();
    progress_ = -1;
    status_.clear();
}

void Pipeline::finishStage(const std::string& detail) {
    std::lock_guard lock(mutex_);
    auto& s = stages_[static_cast<std::size_t>(current_)];
    s.state = StageInfo::Done;
    s.detail = detail;
    s.took = std::chrono::duration<double>(Clock::now() - stageStart_).count();
    console_.push_back("== " + s.name + " done: " + detail);
}

void Pipeline::fail(const std::string& why) {
    std::lock_guard lock(mutex_);
    stages_[static_cast<std::size_t>(current_)].state = StageInfo::Failed;
    stages_[static_cast<std::size_t>(current_)].took =
        std::chrono::duration<double>(Clock::now() - stageStart_).count();
    status_ = why;
    failed_ = true;
    console_.push_back("Failed: " + stages_[static_cast<std::size_t>(current_)].name + ": " + why);
}

bool Pipeline::runTool(const std::string& command, const fs::path& log,
                       const std::function<double(const std::vector<std::string>&)>& progress) {
    if (cancelled_) {
        fail("Cancelled");
        return false;
    }
    say("> " + command);
    const std::size_t first = snapshot().consoleLines;
#ifdef _WIN32
    const std::string shell = command + " 2>&1";
    const fs::path pidFile;
#else
    // The shell writes its process id, then becomes the tool (exec), so
    // cancel() can end the tool itself.
    const fs::path pidFile = options_.out / ".running.pid";
    const std::string shell = "echo $$ > " + quote(pidFile) + "; exec " + command + " 2>&1";
#endif
    FILE* pipe = popen(shell.c_str(), "r");
    if (!pipe) {
        fail("cannot start " + command);
        return false;
    }
    std::vector<std::string> lines;
    std::string partial;
    char buffer[4096];
    auto lastProgress = Clock::now();
    while (std::fgets(buffer, sizeof buffer, pipe)) {
#ifndef _WIN32
        if (childPid_ == 0 && !pidFile.empty()) {
            std::ifstream in(pidFile);
            long pid = 0;
            if (in >> pid) {
                std::lock_guard lock(mutex_);
                childPid_ = pid;
                if (cancelled_) ::kill(static_cast<pid_t>(pid), SIGTERM);
            }
        }
#endif
        partial += buffer;
        if (partial.empty() || partial.back() != '\n') continue;
        partial.pop_back();
        if (!partial.empty() && partial.back() == '\r') partial.pop_back();
        lines.push_back(partial);
        {
            std::lock_guard lock(mutex_);
            console_.push_back(partial);
            status_ = partial.substr(0, 140);
        }
        partial.clear();
        if (Clock::now() - lastProgress > std::chrono::milliseconds(250)) {
            const double p = progress(lines);
            std::lock_guard lock(mutex_);
            progress_ = p;
            lastProgress = Clock::now();
        }
    }
    const int status = pclose(pipe);
    {
        std::lock_guard lock(mutex_);
        childPid_ = 0;
    }
#ifndef _WIN32
    if (!pidFile.empty()) fs::remove(pidFile);
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#else
    const int code = status;
#endif
    {
        std::ofstream out(log);
        for (const auto& l : lines) out << l << "\n";
    }
    (void)first;
    if (cancelled_) {
        fail("Cancelled");
        return false;
    }
    if (code != 0) {
        fail("exit code " + std::to_string(code) + "; full log in " + log.string());
        return false;
    }
    return true;
}

void Pipeline::run() {
    const auto& o = options_;
    const fs::path preview = o.tools / "kinetica_preview";
    const fs::path model = o.repo / "assets" / "player_model" / "player_rigged.glb";
    std::error_code ec;
    fs::create_directories(o.out, ec);
    if (ec) {
        startStage(Open);
        fail("cannot make " + o.out.string() + ": " + ec.message());
    }

    // 1. Open the video: upright, at most 1280 px, about 30 frames a second
    // (GEM-X's rate). OpenCV's rotation tag changed sign between versions,
    // so the tag is read from the file and the frames turned here.
    bool ok = !failed_;
    if (ok) {
        startStage(Open);
        // FFmpeg first: it is the backend that reports the rotation tag (on a
        // Mac, OpenCV would otherwise pick AVFoundation, which does not).
        cv::VideoCapture in;
        if (!in.open(o.video.string(), cv::CAP_FFMPEG)) in.open(o.video.string());
        in.set(cv::CAP_PROP_ORIENTATION_AUTO, 0);
        // The turn comes from the file, not from OpenCV (see videoTurn).
        const std::optional<VideoTurn> tag = videoTurn(o.video);
        int turn = tag ? tag->degrees : 0;
        bool checkedTurn = false;
        if (!in.isOpened()) {
            fail("cannot open the video");
        } else {
            const double fps = in.get(cv::CAP_PROP_FPS);
            const int total = int(in.get(cv::CAP_PROP_FRAME_COUNT));
            const int step = fps > 45 ? int(std::lround(fps / 30)) : 1;
            cv::VideoWriter writer;
            cv::Mat frame, small;
            int n = 0, kept = 0;
            while (!cancelled_ && in.read(frame)) {
                if (!checkedTurn) {
                    // If this OpenCV turned the frames itself despite being
                    // told not to, they no longer have the stored shape.
                    checkedTurn = true;
                    if (tag && (turn == 90 || turn == 270) && tag->width > 0 &&
                        (frame.cols > frame.rows) != (tag->width > tag->height))
                        turn = 0;
                }
                if (n++ % step) continue;
                if (turn == 90) cv::rotate(frame, frame, cv::ROTATE_90_CLOCKWISE);
                else if (turn == 180) cv::rotate(frame, frame, cv::ROTATE_180);
                else if (turn == 270) cv::rotate(frame, frame, cv::ROTATE_90_COUNTERCLOCKWISE);
                const double s = std::min(1.0, 1280.0 / std::max(frame.cols, frame.rows));
                cv::resize(frame, small, {int(frame.cols * s) / 2 * 2, int(frame.rows * s) / 2 * 2}, 0, 0,
                           cv::INTER_AREA);
                if (!writer.isOpened() &&
                    !writer.open(clip().string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps / step, small.size()))
                    break;
                writer.write(small);
                ++kept;
                std::lock_guard lock(mutex_);
                progress_ = total > 0 ? double(n) / total : -1;
                status_ = "frame " + std::to_string(n) + (total > 0 ? " of " + std::to_string(total) : "");
            }
            if (cancelled_) fail("Cancelled");
            else if (!kept) fail("the video has no frames we can read");
            else {
                std::ostringstream d;
                d << small.cols << "x" << small.rows << ", " << kept << " frames";
                if (turn) d << ", turned " << turn << " deg";
                finishStage(d.str());
            }
        }
    }

    // 2. Find the people (YOLOX), frame by frame.
    if (!failed_) {
        startStage(People);
        cv::VideoCapture c(clip().string());
        const int frames = int(c.get(cv::CAP_PROP_FRAME_COUNT));
        const fs::path dir = o.out / "people";
        if (runTool(quote(preview) + " " + quote(clip()) + " " + quote(dir) + " --measure body --video off --models " +
                        quote(o.repo / "models"),
                    o.out / "people.log",
                    [&](const auto&) { return frames ? double(countLines(dir / "frames.jsonl")) / frames : -1; })) {
            std::vector<json> rows;
            std::ifstream in(dir / "frames.jsonl");
            std::string line;
            int most = 0;
            while (std::getline(in, line)) rows.push_back(json::parse(line));
            for (const auto& r : rows) most = std::max(most, int(r.value("people_px", json::array()).size()));
            {
                std::lock_guard lock(mutex_);
                people_ = std::move(rows);
            }
            if (most == 0) fail("no people found in the video");
            else finishStage("up to " + std::to_string(most) + " in a frame");
        }
    }

    // 3. Pick the player: the window's click, or --pick.
    std::array<double, 3> seed{};
    if (!failed_) {
        startStage(Pick);
        if (!o.pick.empty()) {
            if (auto p = parsePick(o.pick)) choose(int((*p)[0]), (*p)[1], (*p)[2]);
            else fail("--pick is FRAME:X,Y");
        }
        if (!failed_) {
            std::unique_lock lock(mutex_);
            waiting_ = true;
            status_ = "Click the player to follow, then Follow (Enter)";
            picked_.wait(lock, [&] { return choice_.has_value() || cancelled_.load(); });
            waiting_ = false;
            if (choice_) seed = *choice_;
        }
        if (cancelled_) fail("Cancelled");
        else if (!failed_) {
            std::ostringstream d;
            d << "frame " << int(seed[0]) << " at " << int(seed[1]) << "," << int(seed[2]);
            finishStage(d.str());
        }
    }

    // 4. Read the body with GEM-X.
    const fs::path motion = o.out / "motion.json";
    if (!failed_) {
        startStage(Body);
        const char* force = std::getenv("KINETICA_GEMX_BACKEND");
        const GemxEngine engine = gemxEngine(onnxAvailable(), fast_, isAppleSilicon(), force ? force : "");
        const std::string& backend = engine.args;
        say("GEM-X on " + engine.label);
        std::ostringstream s;
        s << int(seed[0]) << ":" << int(seed[1]) << "," << int(seed[2]);
        if (runTool(quote(o.python) + " " + quote(o.repo / "tools" / "kinetica_gemx.py") + " " + quote(clip()) + " " +
                        quote(o.out / "people" / "frames.jsonl") + " " + quote(motion) + " --seed-px " + s.str() +
                        " --body-only --device auto --models " + quote(o.gemxModels) + backend,
                    o.out / "gemx.log", [](const std::vector<std::string>& lines) {
                        double p = 0.02;
                        for (const auto& l : lines) {
                            if (l.find("GEM-X 1/4") != std::string::npos) p = 0.05;
                            if (l.find("GEM-X 2/4") != std::string::npos) p = 0.55;
                            if (l.find("GEM-X 3/4") != std::string::npos) p = 0.58;
                            if (l.find("GEM-X 4/4") != std::string::npos) p = 0.95;
                            if (l.find("Reconstructing") != std::string::npos) p = 0.97;
                        }
                        return p;
                    })) {
            std::ifstream f(motion);
            const json m = json::parse(f);
            const auto& fr = m.at("frames");
            finishStage("frames " + std::to_string(fr.front().at("frame").get<int>()) + "-" +
                        std::to_string(fr.back().at("frame").get<int>()));
        }
    }

    // 5. Build the animation and save the game file.
    const fs::path anim = o.out / "animation";
    if (!failed_) {
        startStage(Build);
        std::size_t followed = 0;
        {
            std::ifstream f(motion);
            followed = json::parse(f).at("frames").size();
        }
        if (runTool(quote(preview) + " " + quote(clip()) + " " + quote(anim) + " --motion " + quote(motion) +
                        " --player-model " + quote(model) +
                        " --pose native --ground on --solve on --plant on --smooth on --mesh-views on --export " +
                        quote(glb()) + " --export-root " + o.root + " --models " + quote(o.repo / "models"),
                    o.out / "animation.log",
                    [&](const auto&) { return followed ? double(countLines(anim / "frames.jsonl")) / followed : -1; }))
            finishStage("saved " + glb().filename().string());
    }

    // 6. Check the game file: play it back and compare with the animation.
    if (!failed_) {
        startStage(Check);
        if (runTool(quote(o.python) + " " + quote(o.repo / "tools" / "check_gltf_animation.py") + " " + quote(glb()) +
                        " " + quote(anim) + " --motion " + quote(motion),
                    o.out / "check.log", [](const auto&) { return -1.0; })) {
            std::ifstream f(o.out / "check.log");
            const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const auto a = all.find('{'), b = all.rfind('}');
            const json r = json::parse(all.substr(a, b - a + 1));
            std::ostringstream d;
            d.precision(2);
            d << "within " << r.at("worst_joint_mm").get<double>() << " mm";
            finishStage(d.str());
        }
    }
    std::lock_guard lock(mutex_);
    finished_ = true;
    end_ = Clock::now();
    if (!failed_) status_ = "Done: " + glb().string();
}

} // namespace hm::app
