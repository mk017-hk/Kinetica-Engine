// kinetica: one program from a video to a game animation.
//
//   kinetica VIDEO            (or drag a video onto kinetica.exe)
//
// A window walks through every stage: the video is prepared, people are
// found, you click the player to follow, GEM-X reads the body, and the
// animation is built (grounded, whole-body solve, planted feet, smoothing)
// and saved as a game file (.glb) next to the video, then checked and
// played back. Each stage is one of Kinetica's own tools run in turn; if
// one fails the window says which and shows its last lines. Nothing is
// faked: there is no result without every stage succeeding.
//
// Options: --out DIR, --python PY (GEM-X's Python, default python3 /
// python, or KINETICA_PYTHON), --gemx-models DIR, --repo DIR (where tools/
// and models/ are), --pick FRAME:X,Y (choose the player without clicking),
// --root in-place|motion, --fast (GEM-X's 8-bit ONNX backbones: about twice
// as fast on a CPU, pose a few millimetres different; see STATUS.md).
// GEM-X runs on ONNX Runtime when tools/export_gemx_onnx.py has made the
// backbones (MODELS/onnx), otherwise on PyTorch; both give the same result.

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

const cv::Scalar kBack(23, 17, 13), kPanel(36, 29, 24), kLine(64, 54, 48), kText(235, 235, 235),
    kDim(150, 150, 150), kGreen(140, 220, 60), kYellow(40, 200, 255), kRed(80, 80, 235);
constexpr int W = 1280, H = 720;
const cv::Rect kView(380, 90, 880, 560);   // where pictures go

std::string quote(const fs::path& p) { return "\"" + p.string() + "\""; }

/// A tool running in the background; its output lines are collected.
struct Job {
    std::thread thread;
    std::mutex mutex;
    std::vector<std::string> lines;
    std::atomic<bool> done{false};
    int code = 0;
    void start(const std::string& command) {
        thread = std::thread([this, command] {
            FILE* pipe = popen((command + " 2>&1").c_str(), "r");
            if (!pipe) {
                code = -1;
                done = true;
                return;
            }
            std::array<char, 4096> buffer{};
            std::string line;
            while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) {
                line += buffer.data();
                if (!line.empty() && line.back() == '\n') {
                    line.pop_back();
                    std::lock_guard lock(mutex);
                    lines.push_back(line);
                    line.clear();
                }
            }
            const int status = pclose(pipe);
#ifdef _WIN32
            code = status;
#else
            code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
            done = true;
        });
    }
    std::vector<std::string> snapshot() {
        std::lock_guard lock(mutex);
        return lines;
    }
    ~Job() {
        if (thread.joinable()) thread.join();
    }
};

std::size_t countLines(const fs::path& file) {
    std::ifstream in(file);
    return static_cast<std::size_t>(std::count(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>(), '\n'));
}

void text(cv::Mat& m, const std::string& s, cv::Point at, double scale, cv::Scalar colour, int thickness = 1) {
    cv::putText(m, s, at, cv::FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv::LINE_AA);
}

/// Fit an image into the view area; returns the placement (for clicks).
cv::Rect place(cv::Mat& canvas, const cv::Mat& image, const cv::Rect& area) {
    const double s = std::min(double(area.width) / image.cols, double(area.height) / image.rows);
    const cv::Size size(int(image.cols * s), int(image.rows * s));
    const cv::Rect r(area.x + (area.width - size.width) / 2, area.y + (area.height - size.height) / 2, size.width,
                     size.height);
    cv::Mat scaled;
    cv::resize(image, scaled, size, 0, 0, cv::INTER_AREA);
    scaled.copyTo(canvas(r));
    return r;
}

std::string seconds(double s) {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(s < 10 ? 1 : 0);
    o << s << " s";
    return o.str();
}

struct Stage {
    std::string name, detail;
    enum State { Waiting, Running, Done, Failed } state = Waiting;
    double took = 0;
};

struct App {
    fs::path video, out, repo, python, gemxModels, tools, clip;
    std::string pick, root = "in-place";
    bool fast = false;
    std::vector<Stage> stages{{"Open the video", ""},       {"Find the people", ""},
                              {"Pick the player", ""},       {"Read the body (GEM-X)", ""},
                              {"Build the animation", ""},   {"Check the game file", ""}};
    int current = 0;
    double progress = 0;
    std::string status;
    std::vector<std::string> errorLines;
    Clock::time_point stageStart = Clock::now(), appStart = Clock::now();
    // Picking
    std::vector<json> frames;   // people boxes per frame
    int pickFrame = 0;
    std::optional<cv::Point2d> chosen;   // pixel in the prepared clip
    cv::Rect pictureAt;
    cv::Mat pickImage;
    cv::Mat working;   ///< shown while a long stage runs
    bool confirmed = false;
    // Result
    std::vector<std::string> summary;
    cv::VideoCapture player;
    bool showPreview = false;

    void startStage(int k) {
        current = k;
        stages[static_cast<std::size_t>(k)].state = Stage::Running;
        stageStart = Clock::now();
        progress = 0;
        status.clear();
    }
    void finishStage(const std::string& detail) {
        auto& s = stages[static_cast<std::size_t>(current)];
        s.state = Stage::Done;
        s.detail = detail;
        s.took = std::chrono::duration<double>(Clock::now() - stageStart).count();
    }
    void fail(const std::string& why, const std::vector<std::string>& lines = {}) {
        stages[static_cast<std::size_t>(current)].state = Stage::Failed;
        status = why;
        errorLines.assign(lines.size() > 8 ? lines.end() - 8 : lines.begin(), lines.end());
        std::cerr << "Failed: " << why << "\n";
        for (const auto& l : errorLines) std::cerr << "  " << l << "\n";
    }
    bool failed() const {
        return std::any_of(stages.begin(), stages.end(), [](const Stage& s) { return s.state == Stage::Failed; });
    }

    cv::Mat draw(const cv::Mat& picture = {}, const cv::Rect& area = kView) {
        cv::Mat c(H, W, CV_8UC3, kBack);
        text(c, "KINETICA", {28, 50}, 1.1, kGreen, 2);
        text(c, "video to game animation", {220, 50}, 0.7, kDim);
        text(c, video.filename().string(), {W - 28 - 9 * int(video.filename().string().size()), 50}, 0.55, kDim);
        cv::line(c, {28, 70}, {W - 28, 70}, kLine, 1);
        // Stage list
        for (std::size_t k = 0; k < stages.size(); ++k) {
            const auto& s = stages[k];
            const int y = 120 + int(k) * 78;
            const cv::Scalar colour = s.state == Stage::Done      ? kGreen
                                      : s.state == Stage::Running ? kYellow
                                      : s.state == Stage::Failed  ? kRed
                                                                  : kLine;
            cv::circle(c, {44, y - 6}, 10, colour, s.state == Stage::Waiting ? 2 : cv::FILLED, cv::LINE_AA);
            if (s.state == Stage::Done) {
                cv::line(c, {39, y - 6}, {43, y - 1}, kBack, 2, cv::LINE_AA);
                cv::line(c, {43, y - 1}, {50, y - 11}, kBack, 2, cv::LINE_AA);
            }
            text(c, std::to_string(k + 1) + "  " + s.name, {66, y}, 0.62, s.state == Stage::Waiting ? kDim : kText,
                 s.state == Stage::Running ? 2 : 1);
            std::string sub = s.detail;
            if (s.state == Stage::Done && s.took > 0.05) sub += (sub.empty() ? "" : "  ") + std::string("(") + seconds(s.took) + ")";
            if (s.state == Stage::Running)
                sub = seconds(std::chrono::duration<double>(Clock::now() - stageStart).count());
            if (!sub.empty()) text(c, sub, {86, y + 24}, 0.48, kDim);
        }
        cv::rectangle(c, kView, kPanel, cv::FILLED);
        if (!picture.empty()) pictureAt = place(c, picture, area);
        // Progress and status
        const double total = std::chrono::duration<double>(Clock::now() - appStart).count();
        if (stages[static_cast<std::size_t>(current)].state == Stage::Running) {
            const cv::Rect bar(kView.x, 668, kView.width, 10);
            cv::rectangle(c, bar, kLine, cv::FILLED);
            if (progress > 0) {
                cv::rectangle(c, {bar.x, bar.y, int(bar.width * std::min(progress, 1.0)), bar.height}, kYellow, cv::FILLED);
            } else {   // unknown length: a moving stripe
                const int x = int(std::fmod(total * 300.0, bar.width + 160)) - 160;
                cv::rectangle(c, cv::Rect(bar.x + std::max(0, x), bar.y, std::min(160, bar.width - std::max(0, x)), bar.height),
                              kYellow, cv::FILLED);
            }
        }
        text(c, status, {kView.x, 705}, 0.5, failed() ? kRed : kDim);
        text(c, "total " + seconds(total), {28, 705}, 0.5, kDim);
        if (failed()) {
            int y = kView.y + 40;
            text(c, "Stopped: " + stages[static_cast<std::size_t>(current)].name + " failed", {kView.x + 24, y}, 0.7, kRed, 2);
            for (const auto& l : errorLines) text(c, l.substr(0, 100), {kView.x + 24, y += 30}, 0.45, kText);
        }
        return c;
    }
};

App* g_app = nullptr;

void onMouse(int event, int x, int y, int, void*) {
    App& a = *g_app;
    if (a.current != 2 || a.confirmed || event != cv::EVENT_LBUTTONDOWN || a.pickImage.empty()) return;
    if (!a.pictureAt.contains({x, y})) return;
    const double sx = double(a.pickImage.cols) / a.pictureAt.width, sy = double(a.pickImage.rows) / a.pictureAt.height;
    const cv::Point2d p((x - a.pictureAt.x) * sx, (y - a.pictureAt.y) * sy);
    for (const auto& b : a.frames[static_cast<std::size_t>(a.pickFrame)].at("people_px"))
        if (p.x >= b[0].get<double>() && p.x <= b[2].get<double>() && p.y >= b[1].get<double>() && p.y <= b[3].get<double>()) {
            // The middle of the box's upper body: always on the player.
            a.chosen = cv::Point2d((b[0].get<double>() + b[2].get<double>()) / 2,
                                   b[1].get<double>() + 0.4 * (b[3].get<double>() - b[1].get<double>()));
            return;
        }
}

fs::path findRepo(const fs::path& start) {
    for (fs::path p = fs::absolute(start); !p.empty(); p = p.parent_path()) {
        if (fs::exists(p / "tools" / "kinetica_gemx.py")) return p;
        if (p == p.parent_path()) break;
    }
    return {};
}

} // namespace

int main(int argc, char** argv) {
    App a;
    g_app = &a;
    std::vector<std::string> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& f = args[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= args.size()) throw std::invalid_argument("Missing value for " + f);
            return args[++i];
        };
        if (f == "--out") a.out = next();
        else if (f == "--python") a.python = next();
        else if (f == "--gemx-models") a.gemxModels = next();
        else if (f == "--repo") a.repo = next();
        else if (f == "--pick") a.pick = next();
        else if (f == "--root") a.root = next();
        else if (f == "--fast") a.fast = true;
        else if (a.video.empty()) a.video = f;
        else {
            std::cerr << "Unknown option " << f << "\n";
            return 2;
        }
    }
    if (a.video.empty() || !fs::is_regular_file(a.video)) {
        std::cerr << "Usage: kinetica VIDEO [--out DIR] [--python PY] [--gemx-models DIR] [--pick FRAME:X,Y] [--fast]\n"
                     "On Windows you can also drag a video onto kinetica.exe.\n";
        return 2;
    }
    if (a.root != "in-place" && a.root != "motion") {
        std::cerr << "--root is in-place or motion\n";
        return 2;
    }
    a.video = fs::absolute(a.video);
    const fs::path self = fs::absolute(argv[0]).parent_path();
    if (a.repo.empty()) a.repo = findRepo(self);
    if (a.repo.empty()) a.repo = findRepo(fs::current_path());
    if (a.repo.empty()) {
        std::cerr << "Cannot find Kinetica's tools folder; pass --repo\n";
        return 2;
    }
    a.tools = self;
    if (a.python.empty()) {
        const char* env = std::getenv("KINETICA_PYTHON");
#ifdef _WIN32
        a.python = env ? env : "python";
#else
        a.python = env ? env : "python3";
#endif
    }
    if (a.gemxModels.empty()) a.gemxModels = a.repo / "models" / "gemx";
    const bool haveOnnx = fs::exists(a.gemxModels / "onnx" / "manifest.json");
    if (a.fast && !haveOnnx) {
        std::cerr << "--fast needs GEM-X's ONNX backbones in " << (a.gemxModels / "onnx")
                  << ". Make them with: python tools/export_gemx_onnx.py --models " << a.gemxModels << "\n";
        return 2;
    }
    const std::string gemxBackend = !haveOnnx ? "" : a.fast ? " --backend onnx --onnx-precision int8" : " --backend onnx";
    if (a.out.empty()) a.out = a.video.parent_path() / (a.video.stem().string() + "_kinetica");
    if (fs::exists(a.out)) {
        std::cerr << "Output folder " << a.out << " already exists. Move it or pass --out\n";
        return 2;
    }
    fs::create_directories(a.out);
    const fs::path preview = a.tools / "kinetica_preview";
    const fs::path model = a.repo / "assets" / "player_model" / "player_rigged.glb";
    const fs::path glb = a.out / (a.video.stem().string() + ".glb");
    a.clip = a.out / "clip.mp4";

    cv::namedWindow("Kinetica", cv::WINDOW_AUTOSIZE | cv::WINDOW_GUI_NORMAL);
    cv::moveWindow("Kinetica", 0, 0);
    cv::setMouseCallback("Kinetica", onMouse);
    auto show = [&](const cv::Mat& m) { cv::imshow("Kinetica", m); return cv::waitKey(15); };

    // 1. Open the video: upright, at most 1280 tall, about 30 frames a
    // second (GEM-X's rate).
    a.startStage(0);
    cv::VideoCapture in(a.video.string());
    // Phones store portrait video sideways with a rotation tag. OpenCV 4.6
    // turns some tags the wrong way (upside down), so read the tag and turn
    // the frames here.
    in.set(cv::CAP_PROP_ORIENTATION_AUTO, 0);
    const int turn = ((int(std::lround(in.get(cv::CAP_PROP_ORIENTATION_META))) % 360) + 360) % 360;
    if (!in.isOpened()) {
        a.fail("Cannot open the video");
    } else {
        const double fps = in.get(cv::CAP_PROP_FPS);
        const int total = int(in.get(cv::CAP_PROP_FRAME_COUNT));
        const int step = fps > 45 ? int(std::lround(fps / 30)) : 1;
        cv::VideoWriter writer;
        cv::Mat frame, small;
        int n = 0, kept = 0;
        while (in.read(frame)) {
            if (n++ % step) continue;
            if (turn == 90) cv::rotate(frame, frame, cv::ROTATE_90_COUNTERCLOCKWISE);
            else if (turn == 180) cv::rotate(frame, frame, cv::ROTATE_180);
            else if (turn == 270) cv::rotate(frame, frame, cv::ROTATE_90_CLOCKWISE);
            const double s = std::min(1.0, 1280.0 / std::max(frame.cols, frame.rows));
            cv::resize(frame, small, {int(frame.cols * s) / 2 * 2, int(frame.rows * s) / 2 * 2}, 0, 0, cv::INTER_AREA);
            if (!writer.isOpened() &&
                !writer.open(a.clip.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps / step, small.size()))
                break;
            writer.write(small);
            ++kept;
            a.progress = total > 0 ? double(n) / total : 0;
            a.status = "frame " + std::to_string(n) + (total > 0 ? " of " + std::to_string(total) : "");
            if (kept % 3 == 1) show(a.draw(small));
        }
        if (!kept) a.fail("The video has no frames we can read");
        else {
            std::ostringstream d;
            d.precision(3);
            d << small.cols << "x" << small.rows << ", " << kept << " frames";
            a.finishStage(d.str());
            cv::VideoCapture first(a.clip.string());
            first.read(a.working);
        }
    }

    // A stage that runs one of the tools, with progress from `progress`.
    auto runTool = [&](const std::string& command, auto&& progress, const fs::path& log) -> bool {
        Job job;
        std::cout << "> " << command << "\n";
        job.start(command);
        while (!job.done) {
            const auto lines = job.snapshot();
            a.progress = progress(lines);
            if (!lines.empty()) a.status = lines.back().substr(0, 110);
            if (show(a.draw(a.working)) == 27) {
                a.fail("Cancelled");
                std::exit(1);
            }
        }
        job.thread.join();
        const auto lines = job.snapshot();
        std::ofstream(log) << [&] {
            std::string s;
            for (const auto& l : lines) s += l + "\n";
            return s;
        }();
        if (job.code != 0) {
            a.fail("exit code " + std::to_string(job.code) + "; full log in " + log.string(), lines);
            return false;
        }
        return true;
    };

    // 2. Find the people (YOLOX detector), frame by frame.
    int clipFrames = 0;
    if (!a.failed()) {
        a.startStage(1);
        cv::VideoCapture c(a.clip.string());
        clipFrames = int(c.get(cv::CAP_PROP_FRAME_COUNT));
        const fs::path people = a.out / "people";
        if (runTool(quote(preview) + " " + quote(a.clip) + " " + quote(people) + " --measure body --video off --models " +
                        quote(a.repo / "models"),
                    [&](const auto&) { return clipFrames ? double(countLines(people / "frames.jsonl")) / clipFrames : 0; },
                    a.out / "people.log")) {
            std::ifstream rows(people / "frames.jsonl");
            std::string line;
            int most = 0;
            while (std::getline(rows, line)) a.frames.push_back(json::parse(line));
            for (const auto& f : a.frames) most = std::max(most, int(f.value("people_px", json::array()).size()));
            if (most == 0) a.fail("No people found in the video");
            else a.finishStage("up to " + std::to_string(most) + " people in a frame");
        }
    }

    // 3. Pick the player: click them (A / D step through frames, Enter
    // confirms), or --pick FRAME:X,Y.
    if (!a.failed()) {
        a.startStage(2);
        if (!a.pick.empty()) {
            int f;
            double x, y;
            if (std::sscanf(a.pick.c_str(), "%d:%lf,%lf", &f, &x, &y) != 3) {
                a.fail("--pick is FRAME:X,Y");
            } else {
                a.pickFrame = f;
                a.chosen = cv::Point2d(x, y);
                a.confirmed = true;
            }
        }
        while (!a.failed() && a.frames[static_cast<std::size_t>(a.pickFrame)].at("people_px").empty()) ++a.pickFrame;
        cv::VideoCapture c(a.clip.string());
        int shownFrame = -1;
        while (!a.failed()) {
            if (shownFrame != a.pickFrame) {
                c.set(cv::CAP_PROP_POS_FRAMES, a.pickFrame);
                c.read(a.pickImage);
                shownFrame = a.pickFrame;
            }
            cv::Mat view = a.pickImage.clone();
            int number = 0;
            const double thick = std::max(2.0, view.rows / 400.0);
            for (const auto& b : a.frames[static_cast<std::size_t>(a.pickFrame)].at("people_px")) {
                const cv::Rect r(cv::Point(int(b[0].get<double>()), int(b[1].get<double>())),
                                 cv::Point(int(b[2].get<double>()), int(b[3].get<double>())));
                const bool picked = a.chosen && r.contains(cv::Point(*a.chosen));
                cv::rectangle(view, r, picked ? kGreen : kYellow, int(thick * (picked ? 2 : 1)));
                text(view, std::to_string(++number), {r.x + 4, r.y - 8}, view.rows / 900.0, picked ? kGreen : kYellow, int(thick));
            }
            a.status = a.chosen ? "Player chosen. Press Enter to read their body."
                                : "Click the player to follow.  A / D: earlier / later frame (" +
                                      std::to_string(a.pickFrame) + ")";
            const int key = show(a.draw(view));
            if (a.confirmed) {
                show(a.draw(view));
                std::this_thread::sleep_for(std::chrono::milliseconds(600));
                break;
            }
            if ((key == 13 || key == 10) && a.chosen) a.confirmed = true;
            if (key == 'a' || key == 'A') a.pickFrame = std::max(0, a.pickFrame - 5);
            if (key == 'd' || key == 'D') a.pickFrame = std::min(int(a.frames.size()) - 1, a.pickFrame + 5);
            if (key == 27) return 1;
        }
        if (!a.failed()) {
            // Keep the chosen player in view while the body is read.
            a.working = a.pickImage.clone();
            cv::Mat shade(a.working.size(), a.working.type(), cv::Scalar(0, 0, 0));
            cv::addWeighted(a.working, 0.55, shade, 0.45, 0, a.working);
            for (const auto& b : a.frames[static_cast<std::size_t>(a.pickFrame)].at("people_px")) {
                const cv::Rect r(cv::Point(int(b[0].get<double>()), int(b[1].get<double>())),
                                 cv::Point(int(b[2].get<double>()), int(b[3].get<double>())));
                if (!r.contains(cv::Point(*a.chosen))) continue;
                const cv::Rect inside = r & cv::Rect(0, 0, a.working.cols, a.working.rows);
                a.pickImage(inside).copyTo(a.working(inside));
                cv::rectangle(a.working, r, kGreen, std::max(3, a.working.rows / 250));
                text(a.working, "Following", {r.x, r.y - 12}, a.working.rows / 800.0, kGreen, std::max(2, a.working.rows / 400));
            }
        }
        if (!a.failed())
            a.finishStage("frame " + std::to_string(a.pickFrame) + ", at " + std::to_string(int(a.chosen->x)) + "," +
                          std::to_string(int(a.chosen->y)));
    }

    // 4. Read the body with GEM-X.
    const fs::path motion = a.out / "motion.json";
    if (!a.failed()) {
        a.startStage(3);
        std::ostringstream seed;
        seed << a.pickFrame << ":" << int(a.chosen->x) << "," << int(a.chosen->y);
        const auto gemxProgress = [](const std::vector<std::string>& lines) {
            double p = 0.02;
            for (const auto& l : lines) {
                if (l.find("GEM-X 1/4") != std::string::npos) p = 0.05;
                if (l.find("GEM-X 2/4") != std::string::npos) p = 0.55;
                if (l.find("GEM-X 3/4") != std::string::npos) p = 0.58;
                if (l.find("GEM-X 4/4") != std::string::npos) p = 0.95;
                if (l.find("Reconstructing") != std::string::npos) p = 0.97;
            }
            return p;
        };
        if (runTool(quote(a.python) + " " + quote(a.repo / "tools" / "kinetica_gemx.py") + " " + quote(a.clip) + " " +
                        quote(a.out / "people" / "frames.jsonl") + " " + quote(motion) + " --seed-px " + seed.str() +
                        " --body-only --device auto --models " + quote(a.gemxModels) + gemxBackend,
                    gemxProgress, a.out / "gemx.log")) {
            std::ifstream f(motion);
            const json m = json::parse(f);
            const auto& fr = m.at("frames");
            a.finishStage("frames " + std::to_string(fr.front().at("frame").get<int>()) + "-" +
                          std::to_string(fr.back().at("frame").get<int>()) + " followed");
        }
    }

    // 5. Build the animation and save the game file.
    const fs::path anim = a.out / "animation";
    std::vector<std::string> buildLines;
    if (!a.failed()) {
        a.startStage(4);
        std::size_t followed = 0;
        {
            std::ifstream f(motion);
            followed = json::parse(f).at("frames").size();
        }
        if (runTool(quote(preview) + " " + quote(a.clip) + " " + quote(anim) + " --motion " + quote(motion) +
                        " --player-model " + quote(model) +
                        " --pose native --ground on --solve on --plant on --smooth on --mesh-views on --export " +
                        quote(glb) + " --export-root " + a.root + " --models " + quote(a.repo / "models"),
                    [&](const auto&) { return followed ? double(countLines(anim / "frames.jsonl")) / followed : 0; },
                    a.out / "animation.log")) {
            std::ifstream log(a.out / "animation.log");
            std::string l;
            while (std::getline(log, l))
                if (l.rfind("Grounding", 0) == 0 || l.rfind("Foot planting", 0) == 0 || l.rfind("Smoothing", 0) == 0 ||
                    l.rfind("Floor", 0) == 0)
                    buildLines.push_back(l);
            a.finishStage("saved " + glb.filename().string());
        }
    }

    // 6. Check the game file: play it back and compare with the animation.
    if (!a.failed()) {
        a.startStage(5);
        if (runTool(quote(a.python) + " " + quote(a.repo / "tools" / "check_gltf_animation.py") + " " + quote(glb) + " " +
                        quote(anim) + " --motion " + quote(motion),
                    [](const auto&) { return 0.0; }, a.out / "check.log")) {
            std::ifstream f(a.out / "check.log");
            std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const auto start = all.find('{'), end = all.rfind('}');
            const json r = json::parse(all.substr(start, end - start + 1));
            std::ostringstream d;
            d.precision(2);
            d << "plays back within " << r.at("worst_joint_mm").get<double>() << " mm";
            a.finishStage(d.str());
            std::ostringstream keys;
            keys.precision(2);
            keys << r.at("keys").get<int>() << " keys over " << r.at("seconds").get<double>()
                 << " s, every joint keyed; glTF 2.0 for Unreal, Unity, Godot and Blender";
            a.summary = {"Game file: " + glb.filename().string() + "   (in " + glb.parent_path().filename().string() + ")",
                         keys.str()};
            for (auto l : buildLines) {
                if (l.size() > 96) l = l.substr(0, 93) + "...";
                a.summary.push_back(l);
            }
        }
    }

    // Result: play the animation; P switches between the 3D views and the
    // video with the skeleton; Q or Esc quits.
    if (!a.failed()) {
        a.status = "Done.  P: switch views   Q: quit";
        std::cout << "Saved " << glb << "\n";
    }
    cv::VideoCapture playing;
    const auto clipFile = [&] { return anim / (a.showPreview ? "preview.mp4" : "mesh_views.mp4"); };
    if (!a.failed()) playing.open(clipFile().string());
    cv::Mat frame;
    while (true) {
        cv::Mat c;
        if (!a.failed()) {
            if (!playing.read(frame)) {
                playing.open(clipFile().string());
                playing.read(frame);
            }
            const int textHeight = 16 + 22 * int(a.summary.size());
            c = a.draw(frame, {kView.x, kView.y, kView.width, kView.height - textHeight});
            int y = kView.y + kView.height - textHeight + 20;
            for (std::size_t k = 0; k < a.summary.size(); ++k, y += 22)
                text(c, a.summary[k], {kView.x + 14, y}, 0.47, k == 0 ? kGreen : kText, k == 0 ? 2 : 1);
        } else {
            c = a.draw();
        }
        cv::imshow("Kinetica", c);
        const int key = cv::waitKey(33);
        if (key == 'q' || key == 'Q' || key == 27) break;
        if ((key == 'p' || key == 'P') && !a.failed()) {
            a.showPreview = !a.showPreview;
            playing.open(clipFile().string());
        }
        if (cv::getWindowProperty("Kinetica", cv::WND_PROP_VISIBLE) < 1) break;
    }
    return a.failed() ? 1 : 0;
}
