// kinetica: the Kinetica editor. One window, from a video to a checked game
// animation.
//
//   kinetica [VIDEO] [--open RESULT_FOLDER] [--out DIR] [--fast] [--pick FRAME:X,Y]
//            [--root in-place|motion] [--python PY] [--gemx-models DIR] [--repo DIR]
//            [--quit-when-done]
//
// Drop a video on the window (or pass it) and the stages run in turn: open
// the video, find the people, click the player to follow, GEM-X reads the
// body, the animation is built (grounded, whole-body solve, planted feet,
// smoothing) and saved as a .glb, then the game file is checked. The editor
// then shows the result: the player's skeleton in a 3D view you can turn,
// the source video, the rendered player, a timeline of planted boots, and
// every stage's numbers and logs. `--open` shows a result folder made
// earlier. Every stage is one of Kinetica's own tools; there is never a
// result without each of them succeeding.
//
// Dear ImGui (MIT) + GLFW (zlib) + OpenGL. Fonts: Inter and JetBrains Mono
// (SIL OFL 1.1), in assets/fonts.

#include "app/AppPipeline.h"
#include "app/AppResult.h"

#include <imgui.h>
#include <imgui_internal.h>   // ImRect
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <GLFW/glfw3.h>   // also brings the system's OpenGL 1.1 header

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;
using hm::app::Pipeline;
using hm::app::Result;

namespace {

// ---------------------------------------------------------------- look
constexpr ImU32 kBg = IM_COL32(0x1e, 0x1e, 0x1e, 255), kPanel = IM_COL32(0x38, 0x38, 0x38, 255),
                kHeader = IM_COL32(0x2b, 0x2b, 0x2b, 255), kEdge = IM_COL32(0x16, 0x16, 0x16, 255),
                kText = IM_COL32(0xd4, 0xd4, 0xd4, 255), kDim = IM_COL32(0xa3, 0xa3, 0xa3, 255),
                kAccent = IM_COL32(0x3d, 0x7f, 0xc4, 255), kSelect = IM_COL32(0x2c, 0x5d, 0x93, 255),
                kLeft = IM_COL32(0x5a, 0xa0, 0xe6, 255), kRight = IM_COL32(0xe6, 0x90, 0x5a, 255),
                kGreen = IM_COL32(0x6c, 0xc0, 0x70, 255), kRed = IM_COL32(0xe0, 0x60, 0x60, 255),
                kYellow = IM_COL32(0xe8, 0xc0, 0x4a, 255), kScene = IM_COL32(0x2e, 0x30, 0x33, 255),
                kGrid = IM_COL32(0x45, 0x4a, 0x50, 255), kTrack = IM_COL32(0x26, 0x26, 0x26, 255),
                kBone = IM_COL32(0xc9, 0xc9, 0xc9, 255);

ImFont* gMono = nullptr;
ImFont* gBold = nullptr;

ImVec4 col(ImU32 c) { return ImGui::ColorConvertU32ToFloat4(c); }

void applyStyle(float scale) {
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = s.ChildRounding = s.PopupRounding = s.ScrollbarRounding = 0;
    s.FrameRounding = s.GrabRounding = s.TabRounding = 3;
    s.WindowBorderSize = s.ChildBorderSize = 0;
    s.FrameBorderSize = 1;
    s.WindowPadding = {8, 6};
    s.FramePadding = {8, 4};
    s.ItemSpacing = {8, 5};
    s.CellPadding = {6, 3};
    s.IndentSpacing = 14;
    s.ScrollbarSize = 12;
    auto& c = s.Colors;
    c[ImGuiCol_Text] = col(kText);
    c[ImGuiCol_TextDisabled] = col(IM_COL32(0x80, 0x80, 0x80, 255));
    c[ImGuiCol_WindowBg] = col(kBg);
    c[ImGuiCol_ChildBg] = col(kPanel);
    c[ImGuiCol_PopupBg] = col(IM_COL32(0x30, 0x30, 0x30, 250));
    c[ImGuiCol_MenuBarBg] = col(kHeader);
    c[ImGuiCol_Border] = col(kEdge);
    c[ImGuiCol_FrameBg] = col(IM_COL32(0x26, 0x26, 0x26, 255));
    c[ImGuiCol_FrameBgHovered] = col(IM_COL32(0x30, 0x30, 0x30, 255));
    c[ImGuiCol_FrameBgActive] = col(IM_COL32(0x34, 0x34, 0x34, 255));
    c[ImGuiCol_Button] = col(IM_COL32(0x47, 0x47, 0x47, 255));
    c[ImGuiCol_ButtonHovered] = col(IM_COL32(0x52, 0x52, 0x52, 255));
    c[ImGuiCol_ButtonActive] = col(kSelect);
    c[ImGuiCol_Header] = col(kSelect);
    c[ImGuiCol_HeaderHovered] = col(IM_COL32(0x45, 0x45, 0x45, 255));
    c[ImGuiCol_HeaderActive] = col(kSelect);
    c[ImGuiCol_CheckMark] = col(IM_COL32(0xff, 0xff, 0xff, 255));
    c[ImGuiCol_SliderGrab] = col(kAccent);
    c[ImGuiCol_Tab] = col(kHeader);
    c[ImGuiCol_TabHovered] = col(IM_COL32(0x45, 0x45, 0x45, 255));
    c[ImGuiCol_TabSelected] = col(kPanel);
    c[ImGuiCol_TabSelectedOverline] = col(kAccent);
    c[ImGuiCol_TitleBg] = c[ImGuiCol_TitleBgActive] = col(kHeader);
    c[ImGuiCol_Separator] = col(kEdge);
    c[ImGuiCol_ScrollbarBg] = col(IM_COL32(0x2a, 0x2a, 0x2a, 255));
    c[ImGuiCol_ScrollbarGrab] = col(IM_COL32(0x55, 0x55, 0x55, 255));
    c[ImGuiCol_PlotHistogram] = col(kAccent);
    c[ImGuiCol_TableBorderLight] = col(IM_COL32(0x2e, 0x2e, 0x2e, 255));
    c[ImGuiCol_TableRowBgAlt] = col(IM_COL32(0x3c, 0x3c, 0x3c, 255));
    c[ImGuiCol_ModalWindowDimBg] = col(IM_COL32(0, 0, 0, 120));
    s.ScaleAllSizes(scale);
}

std::string fmt(double v, int decimals) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", decimals, v);
    return b;
}

std::string duration(double s) {
    char b[32];
    if (s < 60) std::snprintf(b, sizeof b, "%.1f s", s);
    else std::snprintf(b, sizeof b, "%d:%02d", int(s) / 60, int(s) % 60);
    return b;
}

void openInFileBrowser(const fs::path& p) {
#ifdef _WIN32
    std::string cmd = "explorer /select,\"" + p.string() + "\"";
#elif defined(__APPLE__)
    std::string cmd = "open -R \"" + p.string() + "\"";
#else
    std::string cmd = "xdg-open \"" + p.parent_path().string() + "\" >/dev/null 2>&1 &";
#endif
    std::system(cmd.c_str());
}

// ---------------------------------------------------------------- video frames
struct Texture {
    GLuint id = 0;
    int w = 0, h = 0;
    void upload(const cv::Mat& bgr) {
        if (bgr.empty()) return;
        cv::Mat rgba;
        cv::cvtColor(bgr, rgba, cv::COLOR_BGR2RGBA);
        if (!id) glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, rgba.cols, rgba.rows, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data);
        w = rgba.cols;
        h = rgba.rows;
    }
    ~Texture() {
        if (id) glDeleteTextures(1, &id);
    }
};

/// One video file, read frame by frame (sequential reads are cheap; a jump
/// seeks), shown as a texture.
class VideoSource {
public:
    void open(const fs::path& p) {
        if (p == path_) return;
        path_ = p;
        cap_.release();
        shown_ = next_ = -1;
        if (fs::exists(p) && cap_.open(p.string())) {
            next_ = 0;
            count_ = int(cap_.get(cv::CAP_PROP_FRAME_COUNT));
        }
    }
    bool ok() const { return cap_.isOpened(); }
    int count() const { return count_; }
    const fs::path& path() const { return path_; }
    /// The texture showing frame i (or the nearest earlier one read).
    Texture* frame(int i) {
        if (!ok() || i < 0) return nullptr;
        if (count_ > 0) i = std::min(i, count_ - 1);
        if (i != shown_) {
            if (i != next_) cap_.set(cv::CAP_PROP_POS_FRAMES, i);
            cv::Mat m;
            if (cap_.read(m)) {
                tex_.upload(m);
                shown_ = i;
                next_ = i + 1;
            } else {
                next_ = -1;
            }
        }
        return tex_.id ? &tex_ : nullptr;
    }

private:
    fs::path path_;
    cv::VideoCapture cap_;
    Texture tex_;
    int shown_ = -1, next_ = -1, count_ = 0;
};

/// Fit an image of w x h into `area`, centred.
ImRect fit(const ImRect& area, float w, float h) {
    const float s = std::min(area.GetWidth() / w, area.GetHeight() / h);
    const ImVec2 size(w * s, h * s);
    const ImVec2 at(area.Min.x + (area.GetWidth() - size.x) / 2, area.Min.y + (area.GetHeight() - size.y) / 2);
    return {at, {at.x + size.x, at.y + size.y}};
}

// ---------------------------------------------------------------- 3D view
struct V3 {
    double x = 0, y = 0, z = 0;
};
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 unit(V3 a) {
    const double n = std::sqrt(dot(a, a));
    return n > 0 ? a * (1 / n) : a;
}

struct OrbitCamera {
    double yaw = 0.6, pitch = 0.32, distance = 4.2;
    V3 target{0, 0, 0.9};
    ImRect area;
    V3 eye, f, r, u;
    double focal = 1;
    void setup(const ImRect& a) {
        area = a;
        eye = target + V3{std::cos(pitch) * std::sin(yaw), -std::cos(pitch) * std::cos(yaw), std::sin(pitch)} * distance;
        f = unit(target - eye);
        r = unit(cross(f, {0, 0, 1}));
        u = cross(r, f);
        focal = a.GetHeight() / (2 * std::tan(0.39));   // 45 degree view
    }
    bool project(V3 p, ImVec2& out) const {
        const V3 d = p - eye;
        const double z = dot(d, f);
        if (z < 0.05) return false;
        out = {float(area.GetCenter().x + dot(d, r) / z * focal), float(area.GetCenter().y - dot(d, u) / z * focal)};
        return true;
    }
};

V3 joint(const hm::app::ResultFrame& f, int k) { return {f.joints[k][0], f.joints[k][1], f.joints[k][2]}; }

ImU32 sideColour(int k) {
    if ((k >= 6 && k <= 9) || (k >= 14 && k <= 17)) return kLeft;
    if ((k >= 10 && k <= 13) || (k >= 18 && k <= 21)) return kRight;
    return kBone;
}

// ---------------------------------------------------------------- the editor
enum Selection { SelClip = -1, SelCamera = -2, SelFloor = -3, SelPlayer = -4 };

struct Options {
    fs::path video, open, out, repo, python, gemxModels, tools;
    std::string pick, root = "in-place";
    bool fast = false, quitWhenDone = false;
};

class Editor {
public:
    explicit Editor(Options o) : opt_(std::move(o)), fast_(opt_.fast) {}

    void start() {
        if (!opt_.open.empty()) openResult(opt_.open);
        else if (!opt_.video.empty()) startVideo(opt_.video);
    }
    void drop(const fs::path& p) { dropped_ = p; }
    bool wantsQuit() const { return quit_; }
    bool busy() const { return playing_ || (pipeline_ && !snap_.finished); }
    int exitCode() const { return exitCode_; }

    void frame();

private:
    // --- actions
    void startVideo(const fs::path& video);
    void openResult(const fs::path& dir);
    void tick();
    int firstFrame() const;
    int lastFrame() const;
    int resultIndex() const;   ///< index into result_->frames for frame_, or -1
    // --- panels
    void menuBar();
    void toolbar(float h);
    void pipelineStrip(float h);
    void hierarchy(const ImVec2& size);
    void viewport(const ImVec2& size);
    void sceneView(const ImRect& area);
    void sourceView(const ImRect& area, bool picking);
    void videoView(const ImRect& area, VideoSource& v, const char* missing);
    void inspector(const ImVec2& size);
    void bottom(const ImVec2& size);
    void timeline();
    void consoleView();
    void statusBar(float h);
    void openDialog();
    void aboutDialog();
    bool panelHeader(const char* title);

    Options opt_;
    bool fast_ = false, quit_ = false;
    int exitCode_ = 0;
    std::unique_ptr<Pipeline> pipeline_;
    Pipeline::Snapshot snap_;
    std::vector<std::string> console_;
    bool consoleFollow_ = true;
    std::vector<json> people_;
    std::optional<Result> result_;
    std::string resultError_;
    fs::path dropped_;
    // view state
    int frame_ = 0;
    double playClock_ = 0;
    bool playing_ = false;
    int selection_ = SelPlayer;
    int viewTab_ = 0;   // 0 scene, 1 player model, 2 preview
    int bottomTab_ = 0;
    bool showGrid_ = true, showSource_ = true, showLabels_ = true;
    OrbitCamera cam_;
    bool camFramed_ = false;
    // picking
    std::optional<ImVec2> chosen_;   // clip pixels
    int chosenFrame_ = -1;
    VideoSource clipVideo_, meshVideo_, previewVideo_;
    char openPath_[1024] = "";
    bool openPopup_ = false, aboutPopup_ = false;
};

void Editor::startVideo(const fs::path& videoIn) {
    const fs::path video = fs::absolute(videoIn);
    if (!fs::is_regular_file(video)) {
        resultError_ = "Not a file: " + video.string();
        return;
    }
    fs::path out = opt_.out;
    if (out.empty() || pipeline_ || result_) {
        out = video.parent_path() / (video.stem().string() + "_kinetica");
        // A finished result for this video: show it instead of redoing it.
        if (Result::load(out)) {
            openResult(out);
            return;
        }
        for (int n = 2; fs::exists(out); ++n)
            out = video.parent_path() / (video.stem().string() + "_kinetica_" + std::to_string(n));
    } else if (fs::exists(out)) {
        if (Result::load(out)) {
            openResult(out);
            return;
        }
        resultError_ = "Output folder " + out.string() + " already exists. Move it or pass --out";
        return;
    }
    hm::app::PipelineOptions p;
    p.video = video;
    p.out = out;
    p.repo = opt_.repo;
    p.tools = opt_.tools;
    p.python = opt_.python;
    p.gemxModels = opt_.gemxModels;
    p.root = opt_.root;
    p.fast = fast_;
    p.pick = opt_.pick;
    opt_.pick.clear();
    pipeline_ = std::make_unique<Pipeline>(p);
    pipeline_->setFast(fast_);
    result_.reset();
    resultError_.clear();
    console_.clear();
    people_.clear();
    chosen_.reset();
    if (auto pick = hm::app::parsePick(p.pick)) {   // show a --pick choice like a click
        chosenFrame_ = int((*pick)[0]);
        chosen_ = ImVec2(float((*pick)[1]), float((*pick)[2]));
    }
    frame_ = 0;
    playing_ = false;
    camFramed_ = false;
    pipeline_->start();
}

void Editor::openResult(const fs::path& dir) {
    std::string why;
    auto r = Result::load(dir, &why);
    if (!r) {
        resultError_ = "Cannot open " + dir.string() + ": " + why;
        return;
    }
    result_ = std::move(r);
    resultError_.clear();
    if (!pipeline_ || snap_.finished) {
        console_ = result_->logs;
    }
    clipVideo_.open(result_->clip);
    meshVideo_.open(result_->anim / "mesh_views.mp4");
    previewVideo_.open(result_->anim / "preview.mp4");
    frame_ = result_->frames.front().frame;
    camFramed_ = false;
    selection_ = SelPlayer;
}

int Editor::firstFrame() const { return result_ ? result_->frames.front().frame : 0; }
int Editor::lastFrame() const {
    if (result_) return result_->frames.back().frame;
    if (!people_.empty()) return int(people_.size()) - 1;
    return std::max(0, clipVideo_.count() - 1);
}
int Editor::resultIndex() const {
    if (!result_) return -1;
    const int k = frame_ - result_->frames.front().frame;
    if (k < 0 || k >= int(result_->frames.size()) || result_->frames[static_cast<std::size_t>(k)].frame != frame_) {
        for (std::size_t i = 0; i < result_->frames.size(); ++i)
            if (result_->frames[i].frame == frame_) return int(i);
        return -1;
    }
    return k;
}

void Editor::tick() {
    if (!dropped_.empty()) {
        const fs::path p = dropped_;
        dropped_.clear();
        if (fs::is_directory(p)) openResult(p);
        else if (pipeline_ && !snap_.finished) resultError_ = "A video is already being processed";
        else startVideo(p);
    }
    if (pipeline_) {
        const bool wasFinished = snap_.finished;
        snap_ = pipeline_->snapshot();
        auto fresh = pipeline_->console(console_.size());
        console_.insert(console_.end(), fresh.begin(), fresh.end());
        if (people_.empty() && snap_.stages[Pipeline::People].state == hm::app::StageInfo::Done) {
            people_ = pipeline_->people();
            clipVideo_.open(pipeline_->clip());
        }
        if (clipVideo_.path() != pipeline_->clip() && snap_.stages[Pipeline::Open].state == hm::app::StageInfo::Done)
            clipVideo_.open(pipeline_->clip());
        if (snap_.finished && !wasFinished) {
            if (!snap_.failed) {
                const auto keep = console_;
                openResult(pipeline_->options().out);
                console_ = keep;
            }
            if (opt_.quitWhenDone) {
                exitCode_ = snap_.failed ? 1 : 0;
                quit_ = true;
            }
        }
    }
    if (playing_ && result_) {
        playClock_ += ImGui::GetIO().DeltaTime * result_->fps;
        while (playClock_ >= 1) {
            playClock_ -= 1;
            frame_ = frame_ >= lastFrame() ? firstFrame() : frame_ + 1;
        }
    }
}

bool Editor::panelHeader(const char* title) {
    ImDrawList* d = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float h = ImGui::GetFrameHeight();
    const float w = ImGui::GetContentRegionAvail().x + ImGui::GetStyle().WindowPadding.x * 2;
    const ImVec2 o(p.x - ImGui::GetStyle().WindowPadding.x, p.y - ImGui::GetStyle().WindowPadding.y);
    d->AddRectFilled(o, {o.x + w, o.y + h}, kHeader);
    d->AddLine({o.x, o.y + h}, {o.x + w, o.y + h}, kEdge);
    ImGui::PushFont(gBold);
    d->AddText({o.x + 10, o.y + (h - ImGui::GetFontSize()) / 2}, kDim, title);
    ImGui::PopFont();
    ImGui::SetCursorScreenPos({p.x, o.y + h + 6});
    return true;
}

void Editor::menuBar() {
    if (!ImGui::BeginMainMenuBar()) return;
    ImGui::PushFont(gBold);
    ImGui::TextColored(col(IM_COL32(0xf0, 0xf0, 0xf0, 255)), "KINETICA");
    ImGui::PopFont();
    if (ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("Open video or result...", "Ctrl+O")) openPopup_ = true;
        const fs::path out = result_ ? result_->glb : pipeline_ ? pipeline_->options().out : fs::path();
        if (ImGui::MenuItem("Show game file in folder", nullptr, false, result_.has_value())) openInFileBrowser(result_->glb);
        if (ImGui::MenuItem("Show output folder", nullptr, false, !out.empty()))
            openInFileBrowser(result_ ? result_->glb : out / "clip.mp4");
        ImGui::Separator();
        if (ImGui::MenuItem("Quit", "Ctrl+Q")) quit_ = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Clip")) {
        if (ImGui::MenuItem("Play / pause", "Space", playing_, result_.has_value())) playing_ = !playing_;
        if (ImGui::MenuItem("First frame", "Home")) frame_ = firstFrame();
        if (ImGui::MenuItem("Last frame", "End")) frame_ = lastFrame();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Pipeline")) {
        const bool running = pipeline_ && !snap_.finished;
        const bool started = pipeline_ && snap_.stages.size() == Pipeline::kStages &&
                             snap_.stages[Pipeline::Body].state != hm::app::StageInfo::Waiting;
        if (ImGui::MenuItem("Fast GEM-X (8-bit)", nullptr, &fast_, !started) && pipeline_) pipeline_->setFast(fast_);
        if (ImGui::MenuItem("Stop", nullptr, false, running)) pipeline_->cancel();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("View")) {
        ImGui::MenuItem("Source video beside the scene", nullptr, &showSource_);
        ImGui::MenuItem("Floor grid", nullptr, &showGrid_);
        ImGui::MenuItem("Joint labels", nullptr, &showLabels_);
        if (ImGui::MenuItem("Reset 3D view", "F")) camFramed_ = false;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Help")) {
        if (ImGui::MenuItem("About Kinetica")) aboutPopup_ = true;
        ImGui::EndMenu();
    }
    std::string right;
    if (result_) {
        right = result_->video + "  ·  " + std::to_string(result_->clipWidth) + "x" + std::to_string(result_->clipHeight) +
                "  ·  " + fmt(result_->fps, 2) + " fps  ·  " + std::to_string(result_->frames.size()) + " frames";
    } else if (pipeline_) {
        right = pipeline_->options().video.filename().string();
    }
    ImGui::PushFont(gMono);
    const float w = ImGui::CalcTextSize(right.c_str()).x;
    ImGui::SameLine(ImGui::GetWindowWidth() - w - 14);
    ImGui::TextColored(col(kDim), "%s", right.c_str());
    ImGui::PopFont();
    ImGui::EndMainMenuBar();
}

void Editor::toolbar(float h) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, col(kPanel));
    ImGui::BeginChild("toolbar", {0, h}, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    ImGui::SetCursorPosY((h - ImGui::GetFrameHeight()) / 2);
    // Playback, in the middle.
    const bool canPlay = result_.has_value();
    const float bw = ImGui::GetFrameHeight() * 1.25f;
    const float groupW = bw * 3 + 12 + 210;
    ImGui::SetCursorPosX((ImGui::GetWindowWidth() - groupW) / 2);
    ImGui::BeginDisabled(!canPlay && people_.empty());
    // Buttons with drawn icons: step back, play / pause, step forward.
    auto icon = [&](const char* id, int kind, const char* tip) {
        const bool pressed = ImGui::Button(id, {bw, 0});
        const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax(), m((a.x + b.x) / 2, (a.y + b.y) / 2);
        ImDrawList* d = ImGui::GetWindowDrawList();
        const ImU32 c = ImGui::GetColorU32(ImGuiCol_Text);
        const float s = (b.y - a.y) * 0.22f;
        if (kind == 0) {   // step back
            d->AddRectFilled({m.x - s, m.y - s}, {m.x - s + 2, m.y + s}, c);
            d->AddTriangleFilled({m.x + s, m.y - s}, {m.x + s, m.y + s}, {m.x - s + 3, m.y}, c);
        } else if (kind == 1) {   // play
            d->AddTriangleFilled({m.x - s * 0.8f, m.y - s}, {m.x - s * 0.8f, m.y + s}, {m.x + s, m.y}, c);
        } else if (kind == 2) {   // pause
            d->AddRectFilled({m.x - s, m.y - s}, {m.x - s * 0.3f, m.y + s}, c);
            d->AddRectFilled({m.x + s * 0.3f, m.y - s}, {m.x + s, m.y + s}, c);
        } else {   // step forward
            d->AddRectFilled({m.x + s - 2, m.y - s}, {m.x + s, m.y + s}, c);
            d->AddTriangleFilled({m.x - s, m.y - s}, {m.x - s, m.y + s}, {m.x + s - 3, m.y}, c);
        }
        ImGui::SetItemTooltip("%s", tip);
        return pressed;
    };
    if (icon("##back", 0, "Previous frame (Left)")) frame_ = std::max(firstFrame(), frame_ - 1);
    ImGui::SameLine(0, 2);
    ImGui::BeginDisabled(!canPlay);
    if (playing_) ImGui::PushStyleColor(ImGuiCol_Button, col(IM_COL32(0x2f, 0x6d, 0xb0, 255)));
    if (icon("##play", playing_ ? 2 : 1, "Play / pause (Space)")) playing_ = !playing_;
    if (playing_) ImGui::PopStyleColor();
    ImGui::EndDisabled();
    ImGui::SameLine(0, 2);
    if (icon("##next", 3, "Next frame (Right)")) frame_ = std::min(lastFrame(), frame_ + 1);
    ImGui::EndDisabled();
    ImGui::SameLine(0, 10);
    ImGui::PushFont(gMono);
    const double fps = result_ ? result_->fps : 30;
    char counter[96];
    std::snprintf(counter, sizeof counter, "F %03d / %03d   %06.3f s", frame_, lastFrame(), frame_ / fps);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(col(IM_COL32(0xe2, 0xe2, 0xe2, 255)), "%s", counter);
    ImGui::PopFont();

    // Right: fast GEM-X and the game file.
    const float rightW = 360;
    ImGui::SameLine(ImGui::GetWindowWidth() - rightW);
    const bool gemxStarted =
        pipeline_ && snap_.stages.size() == Pipeline::kStages &&
        snap_.stages[Pipeline::Body].state != hm::app::StageInfo::Waiting;
    const bool onnx = fs::exists(opt_.gemxModels / "onnx" / "manifest.json");
    ImGui::BeginDisabled(gemxStarted || !onnx);
    if (ImGui::Checkbox("Fast GEM-X (8-bit)", &fast_) && pipeline_) pipeline_->setFast(fast_);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip(onnx ? "GEM-X's 8-bit ONNX backbones: about 2x faster on a CPU, pose a few mm different"
                               : "Needs GEM-X's ONNX backbones (tools/export_gemx_onnx.py)");
    ImGui::SameLine();
    ImGui::BeginDisabled(!result_);
    // Blue only once there is a game file to show; plain grey before that.
    ImGui::PushStyleColor(ImGuiCol_Button, result_ ? col(IM_COL32(0x2f, 0x6d, 0xb0, 255)) : ImGui::GetStyleColorVec4(ImGuiCol_Button));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, col(IM_COL32(0x3a, 0x7c, 0xc2, 255)));
    if (ImGui::Button("Show .glb in folder")) openInFileBrowser(result_->glb);
    ImGui::PopStyleColor(2);
    ImGui::EndDisabled();
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void Editor::pipelineStrip(float h) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, col(IM_COL32(0x2f, 0x2f, 0x2f, 255)));
    ImGui::BeginChild("strip", {0, h}, 0, ImGuiWindowFlags_NoScrollbar);
    ImDrawList* d = ImGui::GetWindowDrawList();
    const ImVec2 o = ImGui::GetWindowPos();
    const float w = ImGui::GetWindowWidth() / Pipeline::kStages;
    static const char* names[] = {"Open", "People", "Pick", "GEM-X", "Animate", "Check"};
    for (int k = 0; k < Pipeline::kStages; ++k) {
        const ImVec2 a(o.x + k * w, o.y), b(o.x + (k + 1) * w - 1, o.y + h);
        hm::app::StageInfo s{names[k], ""};
        if (pipeline_ && snap_.stages.size() == Pipeline::kStages) s = snap_.stages[static_cast<std::size_t>(k)];
        else if (result_) s.state = hm::app::StageInfo::Done;
        const bool running = s.state == hm::app::StageInfo::Running;
        if (running) {
            d->AddRectFilled(a, b, IM_COL32(0x33, 0x3a, 0x44, 255));
            if (snap_.progress > 0)
                d->AddRectFilled({a.x, b.y - 3}, {a.x + float((b.x - a.x) * std::min(1.0, snap_.progress)), b.y}, kAccent);
            else {
                const float t = float(std::fmod(ImGui::GetTime() * 0.6, 1.0));
                d->AddRectFilled({a.x + (b.x - a.x) * t * 0.8f, b.y - 3}, {a.x + (b.x - a.x) * (t * 0.8f + 0.2f), b.y}, kAccent);
            }
        }
        d->AddLine({b.x, a.y}, {b.x, b.y}, kEdge);
        const ImU32 dot = s.state == hm::app::StageInfo::Done      ? kGreen
                          : s.state == hm::app::StageInfo::Running ? kYellow
                          : s.state == hm::app::StageInfo::Failed  ? kRed
                                                                   : IM_COL32(0x60, 0x60, 0x60, 255);
        const float cy = a.y + h / 2;
        d->AddCircleFilled({a.x + 14, cy}, 3.5f, dot);
        d->AddText({a.x + 24, cy - ImGui::GetFontSize() / 2}, s.state == hm::app::StageInfo::Waiting ? kDim : kText,
                   names[k]);
        std::string t;
        if (pipeline_ && (s.state == hm::app::StageInfo::Done || s.state == hm::app::StageInfo::Failed)) t = duration(s.took);
        if (running) t = (snap_.waitingForPick ? std::string("waiting  ") : std::string()) + duration(snap_.stageSeconds);
        if (!t.empty()) {
            ImGui::PushFont(gMono);
            const float tw = ImGui::CalcTextSize(t.c_str()).x;
            d->AddText({b.x - tw - 10, cy - ImGui::GetFontSize() / 2}, kDim, t.c_str());
            ImGui::PopFont();
        }
        if (ImGui::IsMouseHoveringRect(a, b) && !s.detail.empty()) ImGui::SetTooltip("%s", s.detail.c_str());
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void Editor::hierarchy(const ImVec2& size) {
    ImGui::BeginChild("hierarchy", size, ImGuiChildFlags_AlwaysUseWindowPadding);
    panelHeader("HIERARCHY");
    // One row of the tree: returns true when its children should show.
    auto row = [&](const char* label, int id, ImU32 swatch, bool leaf, bool dim = false) {
        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_OpenOnArrow |
                                   ImGuiTreeNodeFlags_DefaultOpen | ImGuiTreeNodeFlags_FramePadding;
        if (leaf) flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
        if (selection_ == id) flags |= ImGuiTreeNodeFlags_Selected;
        if (dim) ImGui::PushStyleColor(ImGuiCol_Text, col(IM_COL32(0x88, 0x88, 0x88, 255)));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {4, 2});
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float toLabel = ImGui::GetTreeNodeToLabelSpacing();
        const bool open = ImGui::TreeNodeEx(reinterpret_cast<void*>(static_cast<intptr_t>(id + 1000)), flags, "     %s", label);
        ImGui::PopStyleVar();
        if (dim) ImGui::PopStyleColor();
        if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) selection_ = id;
        const float x = at.x + toLabel, y = at.y + ImGui::GetFontSize() / 2;
        ImGui::GetWindowDrawList()->AddRectFilled({x, y - 2}, {x + 8, y + 6}, swatch, 2);
        return open && !leaf;
    };
    const std::string clipName = result_ ? result_->video : pipeline_ ? pipeline_->options().video.filename().string() : "No video";
    if (row(clipName.c_str(), SelClip, IM_COL32(0x7a, 0x7a, 0x7a, 255), !(result_ || pipeline_))) {
        row("Camera (assumed lens)", SelCamera, IM_COL32(0x8a, 0x6f, 0xc4, 255), true);
        row("Floor", SelFloor, IM_COL32(0x6a, 0x6a, 0x6a, 255), true);
        if (result_ && row("Player (followed)", SelPlayer, kAccent, false)) {
            // The joint tree, in Kinetica's skeleton order.
            std::function<void(int)> walk = [&](int k) {
                bool hasChild = false;
                for (int c2 = 0; c2 < hm::app::kBodyJoints; ++c2) hasChild |= hm::app::kBodyJointParents[c2] == k;
                if (row(hm::app::kBodyJointNames[k], k, sideColour(k), !hasChild)) {
                    for (int c2 = 0; c2 < hm::app::kBodyJoints; ++c2)
                        if (hm::app::kBodyJointParents[c2] == k) walk(c2);
                    ImGui::TreePop();
                }
            };
            walk(0);
            ImGui::TreePop();
        }
        if (!people_.empty()) {
            const int k = std::clamp(frame_, 0, int(people_.size()) - 1);
            const int others = std::max(0, int(people_[static_cast<std::size_t>(k)].value("people_px", json::array()).size()) - 1);
            const std::string label = std::to_string(others) + (others == 1 ? " other person" : " other people") + " (ignored)";
            row(label.c_str(), -100, IM_COL32(0x55, 0x55, 0x55, 255), true, true);
        }
        ImGui::TreePop();
    }
    ImGui::EndChild();
}

void Editor::videoView(const ImRect& area, VideoSource& v, const char* missing) {
    ImDrawList* d = ImGui::GetWindowDrawList();
    d->AddRectFilled(area.Min, area.Max, IM_COL32(0x1b, 0x1b, 0x1b, 255));
    const int k = resultIndex();
    Texture* t = v.ok() && k >= 0 ? v.frame(k) : nullptr;
    if (!t) {
        const ImVec2 s = ImGui::CalcTextSize(missing);
        d->AddText({area.GetCenter().x - s.x / 2, area.GetCenter().y}, kDim, missing);
        return;
    }
    const ImRect r = fit(area, float(t->w), float(t->h));
    d->AddImage(ImTextureID(static_cast<intptr_t>(t->id)), r.Min, r.Max);
}

void Editor::sourceView(const ImRect& area, bool picking) {
    ImDrawList* d = ImGui::GetWindowDrawList();
    d->AddRectFilled(area.Min, area.Max, IM_COL32(0x1b, 0x1b, 0x1b, 255));
    Texture* t = clipVideo_.ok() ? clipVideo_.frame(frame_) : nullptr;
    if (!t) {
        const char* msg = pipeline_ && !snap_.finished ? "Preparing the video..." : "No video";
        const ImVec2 s = ImGui::CalcTextSize(msg);
        d->AddText({area.GetCenter().x - s.x / 2, area.GetCenter().y}, kDim, msg);
        return;
    }
    const ImRect r = fit({{area.Min.x + 8, area.Min.y + 8}, {area.Max.x - 8, area.Max.y - 26}}, float(t->w), float(t->h));
    d->AddImage(ImTextureID(static_cast<intptr_t>(t->id)), r.Min, r.Max);
    const float s = r.GetWidth() / float(t->w);
    auto toScreen = [&](double x, double y) { return ImVec2(r.Min.x + float(x) * s, r.Min.y + float(y) * s); };
    if (picking && frame_ < int(people_.size())) {
        // Every person's box; click one to follow them.
        ImGui::SetCursorScreenPos(r.Min);
        ImGui::InvisibleButton("pick", r.GetSize());
        const bool clicked = ImGui::IsItemClicked();
        const ImVec2 m = ImGui::GetMousePos();
        int n = 0;
        for (const auto& b : people_[static_cast<std::size_t>(frame_)].value("people_px", json::array())) {
            const ImVec2 a = toScreen(b[0], b[1]), c = toScreen(b[2], b[3]);
            const bool hover = m.x >= a.x && m.x <= c.x && m.y >= a.y && m.y <= c.y;
            const ImVec2 centre((b[0].get<float>() + b[2].get<float>()) / 2,
                                b[1].get<float>() + 0.4f * (b[3].get<float>() - b[1].get<float>()));
            const bool picked = chosen_ && chosenFrame_ == frame_ && chosen_->x >= b[0].get<float>() &&
                                chosen_->x <= b[2].get<float>() && chosen_->y >= b[1].get<float>() &&
                                chosen_->y <= b[3].get<float>();
            const ImU32 c0 = picked ? kGreen : hover ? IM_COL32(0xff, 0xff, 0xff, 255) : kYellow;
            d->AddRect(a, c, c0, 0, 0, picked ? 3.f : 1.5f);
            const std::string label = std::to_string(++n);
            d->AddText({a.x + 3, a.y - ImGui::GetFontSize() - 2}, c0, label.c_str());
            if (clicked && hover) {
                chosen_ = centre;
                chosenFrame_ = frame_;
            }
        }
        const char* hint = chosen_ ? "Player chosen. Press Follow (Enter) to read their body."
                                   : "Click the player to follow. Scrub the timeline to choose another frame.";
        d->AddText({area.Min.x + 10, area.Max.y - 20}, chosen_ ? kGreen : kYellow, hint);
        return;
    }
    // The followed player's box.
    const int k = resultIndex();
    if (k >= 0) {
        const auto& b = result_->frames[static_cast<std::size_t>(k)].box;
        if (b[2] > b[0]) {
            const ImVec2 a = toScreen(b[0], b[1]), c = toScreen(b[2], b[3]);
            d->AddRect(a, c, kGreen, 0, 0, 2);
            d->AddText({a.x, a.y - ImGui::GetFontSize() - 2}, kGreen, "Following");
            ImGui::PushFont(gMono);
            char box[96];
            std::snprintf(box, sizeof box, "box %d,%d - %d,%d  ·  fit %.1f px", int(b[0]), int(b[1]), int(b[2]),
                          int(b[3]), result_->fitPxMedian);
            d->AddText({area.Min.x + 10, area.Max.y - 20}, kDim, box);
            ImGui::PopFont();
        }
    } else if (frame_ < int(people_.size())) {
        // While GEM-X and the animation run: everyone found on this frame,
        // and on the pick frame the chosen player in green.
        for (const auto& b : people_[static_cast<std::size_t>(frame_)].value("people_px", json::array())) {
            const bool picked = chosen_ && chosenFrame_ == frame_ && chosen_->x >= b[0].get<float>() &&
                                chosen_->x <= b[2].get<float>() && chosen_->y >= b[1].get<float>() &&
                                chosen_->y <= b[3].get<float>();
            d->AddRect(toScreen(b[0], b[1]), toScreen(b[2], b[3]), picked ? kGreen : IM_COL32(0x80, 0x80, 0x80, 160), 0, 0,
                       picked ? 2.f : 1.f);
            if (picked) {
                const ImVec2 a = toScreen(b[0], b[1]);
                d->AddText({a.x, a.y - ImGui::GetFontSize() - 2}, kGreen, "Following");
            }
        }
        if (chosen_ && chosenFrame_ == frame_) d->AddCircleFilled(toScreen(chosen_->x, chosen_->y), 4, kGreen);
    }
}

void Editor::sceneView(const ImRect& area) {
    ImDrawList* d = ImGui::GetWindowDrawList();
    d->AddRectFilled(area.Min, area.Max, kScene);
    d->PushClipRect(area.Min, area.Max, true);
    const int k = resultIndex();
    if (!result_ || k < 0) {
        std::string msg = "The 3D player appears here once the animation is built.";
        if (pipeline_ && snap_.failed) msg = "Stopped: " + snap_.status;
        if (!pipeline_ && !result_) msg = "Drop a video on this window, or File > Open.";
        const ImVec2 s = ImGui::CalcTextSize(msg.c_str());
        d->AddText({area.GetCenter().x - s.x / 2, area.GetCenter().y - s.y / 2}, pipeline_ && snap_.failed ? kRed : kDim,
                   msg.c_str());
        if (!resultError_.empty()) {
            const ImVec2 e = ImGui::CalcTextSize(resultError_.c_str());
            d->AddText({area.GetCenter().x - e.x / 2, area.GetCenter().y + 20}, kRed, resultError_.c_str());
        }
        d->PopClipRect();
        return;
    }
    const auto& fr = result_->frames;
    if (!camFramed_) {
        V3 mean{};
        for (const auto& f : fr) mean = mean + joint(f, 0);
        mean = mean * (1.0 / double(fr.size()));
        cam_ = OrbitCamera{};
        cam_.target = {mean.x, mean.y, 0.9};
        camFramed_ = true;
    }
    // Mouse: left drag turns, right or middle drag moves, wheel zooms.
    ImGui::SetCursorScreenPos(area.Min);
    ImGui::InvisibleButton("scene", area.GetSize(), ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                                                        ImGuiButtonFlags_MouseButtonMiddle);
    const bool hovered = ImGui::IsItemHovered();
    ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
        cam_.yaw -= io.MouseDelta.x * 0.008;
        cam_.pitch = std::clamp(cam_.pitch + io.MouseDelta.y * 0.006, -0.2, 1.45);
    }
    if (ImGui::IsItemActive() &&
        (ImGui::IsMouseDragging(ImGuiMouseButton_Right) || ImGui::IsMouseDragging(ImGuiMouseButton_Middle))) {
        const double s = cam_.distance / cam_.focal;
        cam_.target = cam_.target - cam_.r * (io.MouseDelta.x * s) + cam_.u * (io.MouseDelta.y * s);
    }
    if (hovered && io.MouseWheel != 0) cam_.distance = std::clamp(cam_.distance * std::pow(0.88, io.MouseWheel), 0.8, 40.0);
    if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) camFramed_ = false;
    cam_.setup(area);

    auto line3 = [&](V3 a, V3 b, ImU32 c, float w) {
        ImVec2 p, q;
        if (cam_.project(a, p) && cam_.project(b, q)) d->AddLine(p, q, c, w);
    };
    // Floor grid (z = 0, metres), around the clip.
    if (showGrid_) {
        const double cx = std::round(cam_.target.x), cy = std::round(cam_.target.y);
        for (int i = -10; i <= 10; ++i) {
            const double t = i * 0.5;
            const ImU32 c = i % 2 == 0 ? IM_COL32(0x52, 0x57, 0x5e, 255) : kGrid;
            line3({cx + t, cy - 5, 0}, {cx + t, cy + 5, 0}, c, 1);
            line3({cx - 5, cy + t, 0}, {cx + 5, cy + t, 0}, c, 1);
        }
        line3({cx - 5, 0, 0}, {cx + 5, 0, 0}, IM_COL32(0x8a, 0x40, 0x40, 255), 1.4f);
        line3({0, cy - 5, 0}, {0, cy + 5, 0}, IM_COL32(0x45, 0x7a, 0x48, 255), 1.4f);
    }
    const auto& f = fr[static_cast<std::size_t>(k)];
    // Planted boots: a ring on the floor under the boot.
    for (int side = 0; side < 2; ++side) {
        if (!result_->planted(static_cast<std::size_t>(k), side)) continue;
        const V3 a = joint(f, side ? 20 : 16), b = joint(f, side ? 21 : 17);
        const V3 c{(a.x + b.x) / 2, (a.y + b.y) / 2, 0.0};
        ImVec2 pts[32];
        int n = 0;
        for (int i = 0; i < 32; ++i) {
            const double t = i * 2 * 3.14159265358979 / 32;
            if (cam_.project({c.x + 0.14 * std::cos(t), c.y + 0.14 * std::sin(t), 0.0}, pts[n])) ++n;
        }
        if (n == 32) d->AddPolyline(pts, n, IM_COL32(0xf0, 0xa2, 0x4a, 230), ImDrawFlags_Closed, 1.8f);
    }
    // Bones, then joints.
    for (int j = 1; j < hm::app::kBodyJoints; ++j) line3(joint(f, hm::app::kBodyJointParents[j]), joint(f, j), sideColour(j), 3.f);
    ImVec2 head;
    if (cam_.project(joint(f, 5) + V3{0, 0, 0.08}, head)) {
        ImVec2 edge;
        cam_.project(joint(f, 5) + V3{0, 0, 0.08} + cam_.r * 0.1, edge);
        d->AddCircle(head, std::max(4.f, std::fabs(edge.x - head.x)), kBone, 24, 2.5f);
    }
    int hoverJoint = -1;
    float best = 9;
    for (int j = 0; j < hm::app::kBodyJoints; ++j) {
        ImVec2 p;
        if (!cam_.project(joint(f, j), p)) continue;
        const bool sel = selection_ == j;
        d->AddCircleFilled(p, sel ? 5.5f : 3.2f, sel ? kAccent : IM_COL32(0xf2, 0xf2, 0xf2, 255));
        if (j == 0 || sel) d->AddCircle(p, 11, kAccent, 24, 1.5f);
        const float dist = std::hypot(io.MousePos.x - p.x, io.MousePos.y - p.y);
        if (hovered && dist < best) {
            best = dist;
            hoverJoint = j;
        }
        if (showLabels_ && (j == 0 || sel)) {
            ImGui::PushFont(gMono);
            d->AddText({p.x + 12, p.y - 8}, kText, hm::app::kBodyJointNames[j]);
            ImGui::PopFont();
        }
    }
    if (hoverJoint >= 0) {
        ImGui::SetTooltip("%s", hm::app::kBodyJointNames[hoverJoint]);
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && io.MouseDragMaxDistanceSqr[0] < 16) selection_ = hoverJoint;
    }
    // Axis gizmo.
    const ImVec2 g(area.Max.x - 42, area.Min.y + 44);
    auto axis = [&](V3 dir, ImU32 c, const char* name) {
        const ImVec2 e(g.x + float(dot(dir, cam_.r)) * 24, g.y - float(dot(dir, cam_.u)) * 24);
        d->AddLine(g, e, c, 2.5f);
        d->AddText({e.x + 2, e.y - 7}, c, name);
    };
    axis({1, 0, 0}, IM_COL32(0xd6, 0x5a, 0x5a, 255), "X");
    axis({0, 1, 0}, IM_COL32(0x6c, 0xc0, 0x70, 255), "Y");
    axis({0, 0, 1}, IM_COL32(0x5a, 0x8f, 0xd6, 255), "Z");
    // Footer.
    ImGui::PushFont(gMono);
    std::string foot = "metres, Z up  ·  root " + (result_->rootMode.empty() ? std::string("?") : result_->rootMode);
    double vary = 0;
    if (std::sscanf(result_->floor.c_str(), "Floor: planted boots vary %lf", &vary) == 1)
        foot += "  ·  boots vary " + fmt(vary, 1) + " cm";
    d->AddText({area.Min.x + 10, area.Max.y - 20}, kDim, foot.c_str());
    const char* help = "drag: turn   right-drag: move   wheel: zoom   double-click: reset";
    d->AddText({area.Min.x + 10, area.Min.y + 8}, IM_COL32(0x80, 0x80, 0x80, 255), help);
    ImGui::PopFont();
    d->PopClipRect();
}

void Editor::viewport(const ImVec2& size) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, col(IM_COL32(0x26, 0x26, 0x26, 255)));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    ImGui::BeginChild("viewport", size, 0, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    const bool picking = pipeline_ && snap_.waitingForPick;
    ImGui::SetCursorPos({6, 4});
    if (ImGui::BeginTabBar("views")) {
        if (ImGui::BeginTabItem("Scene")) {
            viewTab_ = 0;
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Player model")) {
            viewTab_ = 1;
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Video + skeleton")) {
            viewTab_ = 2;
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const ImRect area(p, {ImGui::GetWindowPos().x + size.x, ImGui::GetWindowPos().y + size.y});
    if (viewTab_ == 1) videoView(area, meshVideo_, "The rendered player model appears once the animation is built.");
    else if (viewTab_ == 2) videoView(area, previewVideo_, "The video with the skeleton appears once the animation is built.");
    else if (picking || !result_) {
        // Before a result: the source is the main picture.
        const float sw = picking || !result_ ? area.GetWidth() * (result_ ? 0.32f : 0.55f) : 0;
        sourceView({area.Min, {area.Min.x + sw, area.Max.y}}, picking);
        sceneView({{area.Min.x + sw + 1, area.Min.y}, area.Max});
    } else if (showSource_) {
        const float sw = std::min(area.GetWidth() * 0.3f, 300.f);
        sourceView({area.Min, {area.Min.x + sw, area.Max.y}}, false);
        sceneView({{area.Min.x + sw + 1, area.Min.y}, area.Max});
    } else {
        sceneView(area);
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// A row of the inspector: a name and a value.
void kv(const char* k, const std::string& v) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextColored(col(kDim), "%s", k);
    ImGui::TableNextColumn();
    ImGui::PushFont(gMono);
    const float w = ImGui::CalcTextSize(v.c_str()).x;
    const float avail = ImGui::GetContentRegionAvail().x;
    if (w < avail) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - w);
    ImGui::TextUnformatted(v.c_str());
    ImGui::PopFont();
}

bool section(const char* name, const std::string& tag, ImU32 tagColour = kDim) {
    ImGui::PushStyleColor(ImGuiCol_Header, col(IM_COL32(0x3f, 0x3f, 0x3f, 255)));
    ImGui::PushFont(gBold);
    const bool open = ImGui::CollapsingHeader(name, ImGuiTreeNodeFlags_DefaultOpen);
    ImGui::PopFont();
    ImGui::PopStyleColor();
    if (!tag.empty()) {
        ImGui::PushFont(gMono);
        const float w = ImGui::CalcTextSize(tag.c_str()).x;
        ImGui::SameLine(ImGui::GetWindowContentRegionMax().x - w - 4);
        ImGui::TextColored(col(tagColour), "%s", tag.c_str());
        ImGui::PopFont();
    }
    return open && ImGui::BeginTable(name, 2, ImGuiTableFlags_SizingStretchProp);
}

void wrapped(const std::string& s) {
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(col(kDim), "%s", s.c_str());
    ImGui::PopTextWrapPos();
}

void Editor::inspector(const ImVec2& size) {
    ImGui::BeginChild("inspector", size, ImGuiChildFlags_AlwaysUseWindowPadding);
    panelHeader("INSPECTOR");
    if (!result_) {
        if (pipeline_) {
            if (section("Run", snap_.finished ? (snap_.failed ? "failed" : "done") : "running",
                        snap_.failed ? kRed : snap_.finished ? kGreen : kYellow)) {
                kv("Video", pipeline_->options().video.filename().string());
                kv("Output", pipeline_->options().out.filename().string());
                kv("GEM-X", !pipeline_->onnxAvailable() ? "PyTorch" : fast_ ? "ONNX 8-bit" : "ONNX 32-bit");
                kv("Elapsed", duration(snap_.totalSeconds));
                ImGui::EndTable();
            }
            for (const auto& s : snap_.stages)
                if (!s.detail.empty()) {
                    ImGui::TextColored(col(kGreen), "%s", s.name.c_str());
                    ImGui::SameLine(0.f, ImGui::GetFontSize() * 0.5f);
                    wrapped(s.detail);
                }
            if (snap_.failed) {
                ImGui::Spacing();
                ImGui::PushTextWrapPos(0);
                ImGui::TextColored(col(kRed), "%s", snap_.status.c_str());
                ImGui::PopTextWrapPos();
                ImGui::TextColored(col(kDim), "The Console tab has the tool's last lines.");
            }
        } else {
            wrapped("Drop a video (your own recording, or one you have the right to use) on the window, or use "
                    "File > Open. A result folder made earlier opens the same way.");
        }
        ImGui::EndChild();
        return;
    }
    const Result& r = *result_;
    const int k = resultIndex();
    if (selection_ >= 0 && k >= 0) {
        // A joint.
        const auto& f = r.frames[static_cast<std::size_t>(k)];
        const int j = selection_;
        ImGui::PushFont(gBold);
        ImGui::TextUnformatted(hm::app::kBodyJointNames[j]);
        ImGui::PopFont();
        if (section("Transform", "frame " + std::to_string(frame_))) {
            const int parent = hm::app::kBodyJointParents[j];
            kv("Parent", parent < 0 ? "-" : hm::app::kBodyJointNames[parent]);
            kv("Position X", fmt(f.joints[j][0], 3) + " m");
            kv("Position Y", fmt(f.joints[j][1], 3) + " m");
            kv("Height (Z)", fmt(f.joints[j][2], 3) + " m");
            const auto& q = f.rotations[j];
            kv("Rotation w x y z", fmt(q[0], 3) + " " + fmt(q[1], 3) + " " + fmt(q[2], 3) + " " + fmt(q[3], 3));
            if (k > 0) {
                const auto& g = r.frames[static_cast<std::size_t>(k - 1)];
                const double dt = std::max(1e-6, f.time - g.time);
                const double v = std::sqrt(std::pow(f.joints[j][0] - g.joints[j][0], 2) +
                                           std::pow(f.joints[j][1] - g.joints[j][1], 2) +
                                           std::pow(f.joints[j][2] - g.joints[j][2], 2)) /
                                 dt;
                kv("Speed", fmt(v, 2) + " m/s");
            }
            ImGui::EndTable();
        }
        const int side = (j == 16 || j == 17) ? 0 : (j == 20 || j == 21) ? 1 : -1;
        if (side >= 0 && section("Boot", f.foot[static_cast<std::size_t>(side)],
                                 r.planted(static_cast<std::size_t>(k), side) ? kRight : kDim)) {
            kv("State (C6)", f.foot[static_cast<std::size_t>(side)].empty() ? "-" : f.foot[static_cast<std::size_t>(side)]);
            ImGui::EndTable();
        }
        ImGui::EndChild();
        return;
    }
    if (selection_ == SelClip) {
        if (section("Clip", "")) {
            kv("Video", r.video);
            kv("Size", std::to_string(r.clipWidth) + " x " + std::to_string(r.clipHeight));
            kv("Frame rate", fmt(r.fps, 2) + " fps");
            kv("Followed", std::to_string(r.frames.front().frame) + " - " + std::to_string(r.frames.back().frame));
            kv("Folder", r.dir.filename().string());
            ImGui::EndTable();
        }
        ImGui::EndChild();
        return;
    }
    if (selection_ == SelCamera) {
        if (section("Camera", "assumed")) {
            kv("Lens", "assumed (no pitch lines)");
            kv("Movement", "static, gravity estimated");
            ImGui::EndTable();
        }
        wrapped("Body-only clip: there is no pitch camera, so position on the pitch, speed and jump height are not "
                "measured. The body's own motion is.");
        ImGui::EndChild();
        return;
    }
    if (selection_ == SelFloor) {
        if (section("Floor", "")) {
            double floor = 0, vary = 0;
            if (std::sscanf(r.grounding.c_str(), "Grounding: floor %lf", &floor) == 1) kv("Floor found at", fmt(floor, 1) + " cm");
            if (std::sscanf(r.floor.c_str(), "Floor: planted boots vary %lf", &vary) == 1) kv("Planted boots vary", fmt(vary, 1) + " cm");
            ImGui::EndTable();
        }
        ImGui::EndChild();
        return;
    }
    // The player: every stage's numbers.
    ImGui::PushFont(gBold);
    ImGui::TextUnformatted("Player (followed)");
    ImGui::PopFont();
    ImGui::SameLine();
    ImGui::TextColored(col(kDim), "body only");
    const std::string backbones = r.model.value("backbones", std::string("PyTorch"));
    const bool eight = backbones.find("int8") != std::string::npos;
    if (section("Body capture", eight ? "GEM-X · ONNX 8-bit" : backbones.find("ONNX") != std::string::npos ? "GEM-X · ONNX" : "GEM-X",
                IM_COL32(0x9e, 0xc5, 0xee, 255))) {
        kv("Frames followed", std::to_string(r.frames.front().frame) + " - " + std::to_string(r.frames.back().frame));
        if (r.restHeightM > 0) kv("Rest height", fmt(r.restHeightM, 2) + " m");
        if (r.fitPxMedian > 0) kv("2D fit (median)", fmt(r.fitPxMedian, 1) + " px");
        ImGui::EndTable();
    }
    {
        double floor = 0, most = 0;
        int lowered = 0, of = 0;
        const bool parsed = std::sscanf(r.grounding.c_str(), "Grounding: floor %lf cm; %d of %d frames lowered, most %lf",
                                        &floor, &lowered, &of, &most) == 4;
        if (section("Grounding", r.grounding.empty() ? "off" : "on", r.grounding.empty() ? kDim : kGreen)) {
            if (parsed) {
                kv("Floor", fmt(floor, 1) + " cm");
                kv("Frames lowered", std::to_string(lowered) + " / " + std::to_string(of));
                kv("Most lowered", fmt(most, 0) + " cm");
            }
            if (r.airborne) kv("Flight put back", std::to_string((*r.airborne)[0]) + " - " + std::to_string((*r.airborne)[1]));
            ImGui::EndTable();
            if (!parsed && !r.grounding.empty()) wrapped(r.grounding);
        }
    }
    {
        int anchors = 0, frames = 0, held = 0;
        double root = 0;
        const bool parsed =
            std::sscanf(r.planting.c_str(), "Foot planting (C6): %d anchors over %d frames, %d foot-frames held; largest root change %lf",
                        &anchors, &frames, &held, &root) == 4;
        if (section("Foot planting", "C6")) {
            if (parsed) {
                kv("Anchors", std::to_string(anchors));
                kv("Foot-frames held", std::to_string(held));
                kv("Largest root change", fmt(root, 1) + " cm");
            }
            ImGui::EndTable();
            if (!parsed && !r.planting.empty()) wrapped(r.planting);
        }
    }
    {
        int bones = 0, frames = 0;
        double turn = 0, hips = 0, lock = 0;
        const bool parsed = std::sscanf(r.smoothing.c_str(),
                                        "Smoothing (C7) on: %d bones and the hips over %d frames; largest change %lf deg, hips %lf",
                                        &bones, &frames, &turn, &hips) == 4;
        const bool locked = std::sscanf(r.footLock.c_str(), "Foot lock after smoothing: largest joint move %lf", &lock) == 1;
        if (section("Smoothing", "C7")) {
            if (parsed) {
                kv("Largest change", fmt(turn, 1) + " deg");
                kv("Hips moved", fmt(hips, 1) + " cm");
            }
            if (locked) kv("Foot lock, largest move", fmt(lock, 1) + " cm");
            ImGui::EndTable();
            if (!parsed && !r.smoothing.empty()) wrapped(r.smoothing);
        }
    }
    if (section("Export", "glTF 2.0")) {
        if (r.check.is_object()) {
            kv("Keys", std::to_string(r.check.value("keys", 0)) + " · " + fmt(r.check.value("seconds", 0.0), 2) + " s");
            kv("Joints", std::to_string(r.check.value("joints", 0)));
            kv("Root", r.rootMode);
            char mm[48];
            std::snprintf(mm, sizeof mm, "%.2g mm", r.check.value("worst_joint_mm", 0.0));
            kv("Check (worst joint)", mm);
        }
        kv("File", r.glb.filename().string());
        ImGui::EndTable();
        if (r.checkPassed) ImGui::TextColored(col(kGreen), "Checked: the file plays the animation");
        else ImGui::TextColored(col(kRed), "The game file check did not pass");
        if (ImGui::Button("Show in folder")) openInFileBrowser(r.glb);
    }
    ImGui::EndChild();
}

void Editor::timeline() {
    const int first = firstFrame(), last = lastFrame();
    ImDrawList* d = ImGui::GetWindowDrawList();
    const float labelW = 150;
    const ImVec2 o = ImGui::GetCursorScreenPos();
    const float w = ImGui::GetContentRegionAvail().x - labelW - 8;
    const float x0 = o.x + labelW;
    const int span = std::max(1, last - first + 1);
    auto xOf = [&](double f) { return x0 + float((f - first) / span) * w; };
    // Ruler.
    ImGui::PushFont(gMono);
    for (int i = 0; i <= 4; ++i) {
        const int f = first + (span - 1) * i / 4;
        const std::string s = std::to_string(f);
        const float tx = std::min(xOf(f), x0 + w - ImGui::CalcTextSize(s.c_str()).x);
        d->AddText({tx, o.y}, kDim, s.c_str());
    }
    ImGui::PopFont();
    const float rulerH = 18;
    d->AddLine({x0, o.y + rulerH}, {x0 + w, o.y + rulerH}, IM_COL32(0x4a, 0x4a, 0x4a, 255));
    struct Track {
        const char* name;
        int kind;
    };
    std::vector<Track> tracks;
    if (result_) tracks = {{"Left boot planted", 0}, {"Right boot planted", 1}, {"Grounding", 2}, {"Keys · 22 bones", 3}};
    else tracks = {{"People found", 4}};
    float y = o.y + rulerH + 6;
    const float th = 18, gap = 5;
    for (const auto& t : tracks) {
        d->AddText({o.x + 4, y + 1}, kDim, t.name);
        d->AddRectFilled({x0, y}, {x0 + w, y + th}, kTrack, 2);
        if (t.kind <= 1 && result_) {
            const ImU32 c = t.kind == 0 ? kLeft : kRight;
            const auto& fr = result_->frames;
            for (std::size_t i = 0; i < fr.size();) {
                if (!result_->planted(i, t.kind)) {
                    ++i;
                    continue;
                }
                std::size_t e = i;
                while (e + 1 < fr.size() && result_->planted(e + 1, t.kind)) ++e;
                d->AddRectFilled({xOf(fr[i].frame), y + 3}, {xOf(fr[e].frame + 1), y + th - 3}, c, 2);
                i = e + 1;
            }
        } else if (t.kind == 2 && result_) {
            for (const auto& f : result_->frames)
                if (std::fabs(f.groundShiftM) > 0.005)
                    d->AddRectFilled({xOf(f.frame), y + 6}, {xOf(f.frame + 1), y + th - 6}, IM_COL32(0x7a, 0x7a, 0x7a, 255));
            if (result_->airborne)
                d->AddRectFilled({xOf((*result_->airborne)[0]), y + 3}, {xOf((*result_->airborne)[1] + 1), y + th - 3},
                                 IM_COL32(0xa3, 0xa3, 0xa3, 255), 2);
        } else if (t.kind == 3 && result_) {
            for (const auto& f : result_->frames) d->AddLine({xOf(f.frame), y + 4}, {xOf(f.frame), y + th - 4}, IM_COL32(0x6a, 0x6a, 0x6a, 255));
        } else if (t.kind == 4) {
            for (std::size_t i = 0; i < people_.size(); ++i) {
                const auto n = people_[i].value("people_px", json::array()).size();
                if (n) d->AddRectFilled({xOf(double(i)), y + 3 + float(std::max(0, 4 - int(n))) * 2.5f}, {xOf(double(i) + 1), y + th - 3}, kAccent);
            }
        }
        y += th + gap;
    }
    if (result_ && ImGui::IsMouseHoveringRect({x0, o.y + rulerH + 6}, {x0 + w, o.y + rulerH + 6 + 3 * (th + gap)})) {
        ImGui::SetTooltip("Blue / orange: boot planted (stance or toe pivot).\nGrounding: dark = frame lowered, light = flight "
                          "too long to be real, put back on the floor.");
    }
    // Playhead and scrubbing.
    const float px = xOf(frame_ + 0.5);
    d->AddLine({px, o.y}, {px, y - gap}, kAccent, 2);
    ImGui::SetCursorScreenPos({x0, o.y});
    ImGui::InvisibleButton("scrub", {std::max(1.f, w), std::max(1.f, y - o.y)});
    if (ImGui::IsItemActive()) {
        const double f = first + (ImGui::GetIO().MousePos.x - x0) / w * span;
        frame_ = std::clamp(int(f), first, last);
        playing_ = false;
    }
    if (result_) {
        // A short legend.
        ImGui::SetCursorScreenPos({o.x + 4, y + 2});
        ImGui::TextColored(col(IM_COL32(0x88, 0x88, 0x88, 255)), "Drag on the timeline to scrub. Space plays.");
    }
}

void Editor::consoleView() {
    ImGui::PushFont(gMono);
    ImGui::BeginChild("console", {0, 0}, 0, ImGuiWindowFlags_HorizontalScrollbar);
    ImGuiListClipper clip;
    clip.Begin(int(console_.size()));
    while (clip.Step())
        for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
            const auto& l = console_[static_cast<std::size_t>(i)];
            ImU32 c = kText;
            if (l.rfind("Failed", 0) == 0 || l.find("Error") != std::string::npos || l.find("Traceback") != std::string::npos) c = kRed;
            else if (l.rfind("OK", 0) == 0 || l.rfind("== ", 0) == 0) c = kGreen;
            else if (l.rfind("> ", 0) == 0) c = kDim;
            ImGui::TextColored(col(c), "%s", l.c_str());
        }
    if (consoleFollow_ && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 4) ImGui::SetScrollHereY(1);
    ImGui::EndChild();
    ImGui::PopFont();
}

void Editor::bottom(const ImVec2& size) {
    ImGui::BeginChild("bottom", size, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    if (ImGui::BeginTabBar("bottomTabs")) {
        if (ImGui::BeginTabItem("Timeline")) {
            bottomTab_ = 0;
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Console")) {
            bottomTab_ = 1;
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    if (bottomTab_ == 0) timeline();
    else consoleView();
    ImGui::EndChild();
}

void Editor::statusBar(float h) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, col(kHeader));
    ImGui::BeginChild("status", {0, h}, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    ImGui::SetCursorPosY((h - ImGui::GetFontSize()) / 2);
    std::string state = "Ready", msg;
    ImU32 c = kGreen;
    if (pipeline_ && !snap_.finished) {
        state = snap_.waitingForPick ? "Waiting for you" : "Working";
        c = kYellow;
        msg = snap_.status;
    } else if (pipeline_ && snap_.failed) {
        state = "Stopped";
        c = kRed;
        msg = snap_.status;
    } else if (result_) {
        msg = result_->checkPassed ? "Game file checked: " + result_->glb.filename().string() : "Game file not checked";
    } else if (!resultError_.empty()) {
        state = "Error";
        c = kRed;
        msg = resultError_;
    }
    {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::GetWindowDrawList()->AddCircleFilled({p.x + 4, p.y + ImGui::GetFontSize() / 2}, 3.5f, c);
        ImGui::SetCursorScreenPos({p.x + 14, p.y});
    }
    ImGui::TextColored(col(c), "%s", state.c_str());
    ImGui::SameLine(0, 16);
    ImGui::TextColored(col(kDim), "%s", msg.substr(0, 160).c_str());
    std::string right = "CPU · " + std::to_string(std::thread::hardware_concurrency()) + " threads";
    if (pipeline_) right += "  ·  total " + duration(snap_.totalSeconds);
    ImGui::PushFont(gMono);
    ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::CalcTextSize(right.c_str()).x - 12);
    ImGui::TextColored(col(kDim), "%s", right.c_str());
    ImGui::PopFont();
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

#ifdef __APPLE__
/// macOS's own file chooser (via AppleScript). Empty when cancelled.
fs::path chooseOnMac() {
    FILE* p = popen("osascript -e 'try' -e 'POSIX path of (choose file with prompt \"Open a video or a result\")' "
                    "-e 'end try' 2>/dev/null",
                    "r");
    if (!p) return {};
    std::string out;
    char buf[1024];
    while (std::fgets(buf, sizeof buf, p)) out += buf;
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}
#endif

void Editor::openDialog() {
    if (openPopup_) {
        openPopup_ = false;
#ifdef __APPLE__
        // The Mac's own chooser; a result folder can still be dropped on the window.
        if (const fs::path chosen = chooseOnMac(); !chosen.empty()) dropped_ = chosen;
        return;
#endif
        ImGui::OpenPopup("Open");
    }
    ImGui::SetNextWindowSize({560, 0});
    if (ImGui::BeginPopupModal("Open", nullptr, ImGuiWindowFlags_NoResize)) {
        ImGui::TextWrapped("A video to process (only footage you have the right to use), or a result folder made earlier. "
                           "You can also drop either on the window.");
        ImGui::SetNextItemWidth(-1);
        const bool enter = ImGui::InputText("##path", openPath_, sizeof openPath_, ImGuiInputTextFlags_EnterReturnsTrue);
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere(-1);
        if (ImGui::Button("Open") || enter) {
            dropped_ = openPath_;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

void Editor::aboutDialog() {
    if (aboutPopup_) {
        ImGui::OpenPopup("About Kinetica");
        aboutPopup_ = false;
    }
    ImGui::SetNextWindowSize({520, 0});
    if (ImGui::BeginPopupModal("About Kinetica", nullptr, ImGuiWindowFlags_NoResize)) {
        ImGui::TextWrapped("Kinetica turns football video into game-ready animation of one player: GEM-X reads the body, "
                           "then Kinetica grounds it, fits it to the player model, plants the boots, smooths it and saves "
                           "a glTF 2.0 file for Unreal, Unity, Godot and Blender.");
        ImGui::Spacing();
        ImGui::TextColored(col(kDim), "Built with Dear ImGui (MIT), GLFW (zlib), OpenCV (Apache-2.0).");
        ImGui::TextColored(col(kDim), "Fonts: Inter, JetBrains Mono (SIL Open Font Licence 1.1).");
        ImGui::TextColored(col(kDim), "Models and their licences: MODELS.md.");
        if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

void Editor::frame() {
    tick();
    ImGuiIO& io = ImGui::GetIO();
    // Keys.
    if (!io.WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false) && result_) playing_ = !playing_;
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) frame_ = std::max(firstFrame(), frame_ - 1), playing_ = false;
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) frame_ = std::min(lastFrame(), frame_ + 1), playing_ = false;
        if (ImGui::IsKeyPressed(ImGuiKey_Home)) frame_ = firstFrame();
        if (ImGui::IsKeyPressed(ImGuiKey_End)) frame_ = lastFrame();
        if (ImGui::IsKeyPressed(ImGuiKey_F, false)) camFramed_ = false;
        if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O, false)) openPopup_ = true;
        if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Q, false)) quit_ = true;
    }
    const bool picking = pipeline_ && snap_.waitingForPick;
    if (picking && chosen_ && !io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Enter, false))
        pipeline_->choose(chosenFrame_, chosen_->x, chosen_->y);

    menuBar();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {1, 1});
    ImGui::Begin("root", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus |
                     ImGuiWindowFlags_NoSavedSettings);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {8, 6});
    const float u = ImGui::GetFrameHeight();
    toolbar(u + 12);
    pipelineStrip(u + 4);
    const float statusH = u, bottomH = std::max(150.f, vp->WorkSize.y * 0.21f);
    const float bodyH = ImGui::GetContentRegionAvail().y - statusH - bottomH - 2;
    const float leftW = std::max(200.f, vp->WorkSize.x * 0.16f), rightW = std::max(280.f, vp->WorkSize.x * 0.22f);
    hierarchy({leftW, bodyH});
    ImGui::SameLine();
    viewport({ImGui::GetContentRegionAvail().x - rightW - 1, bodyH});
    ImGui::SameLine();
    inspector({rightW, bodyH});
    bottom({0, bottomH});
    statusBar(statusH);
    ImGui::PopStyleVar();
    // The Follow button, over the viewport, while picking.
    if (picking) {
        const ImVec2 at(vp->WorkPos.x + vp->WorkSize.x / 2 - 120, vp->WorkPos.y + u * 2 + 30);
        ImGui::SetNextWindowPos(at);
        ImGui::SetNextWindowBgAlpha(0.92f);
        ImGui::Begin("pickbar", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::BeginDisabled(!chosen_);
        ImGui::PushStyleColor(ImGuiCol_Button, col(IM_COL32(0x2f, 0x6d, 0xb0, 255)));
        if (ImGui::Button("Follow this player (Enter)")) pipeline_->choose(chosenFrame_, chosen_->x, chosen_->y);
        ImGui::PopStyleColor();
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextColored(col(kDim), "frame %d", frame_);
        ImGui::End();
    }
    openDialog();
    aboutDialog();
    ImGui::End();
    ImGui::PopStyleVar(2);
}

// ---------------------------------------------------------------- start-up
Editor* gEditor = nullptr;

void onDrop(GLFWwindow*, int count, const char** paths) {
    if (gEditor && count > 0) gEditor->drop(fs::u8path(paths[0]));
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    std::vector<std::string> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto& f = args[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= args.size()) {
                std::cerr << "Missing value for " << f << "\n";
                std::exit(2);
            }
            return args[++i];
        };
        if (f == "--out") o.out = next();
        else if (f == "--open") o.open = next();
        else if (f == "--python") o.python = next();
        else if (f == "--gemx-models") o.gemxModels = next();
        else if (f == "--repo") o.repo = next();
        else if (f == "--pick") o.pick = next();
        else if (f == "--root") o.root = next();
        else if (f == "--fast") o.fast = true;
        else if (f == "--quit-when-done") o.quitWhenDone = true;
        else if (f == "--help" || f == "-h") {
            std::cout << "kinetica [VIDEO] [--open RESULT_FOLDER] [--out DIR] [--fast] [--pick FRAME:X,Y]\n"
                         "         [--root in-place|motion] [--python PY] [--gemx-models DIR] [--repo DIR] [--quit-when-done]\n";
            return 0;
        } else if (!f.empty() && f[0] != '-' && o.video.empty()) o.video = f;
        else {
            std::cerr << "Unknown option " << f << "\n";
            return 2;
        }
    }
    if (o.root != "in-place" && o.root != "motion") {
        std::cerr << "--root is in-place or motion\n";
        return 2;
    }
    if (!o.video.empty() && fs::is_directory(o.video)) std::swap(o.video, o.open);
    const fs::path self = fs::absolute(argv[0]).parent_path();
    if (o.repo.empty()) o.repo = hm::app::findRepo(self);
    if (o.repo.empty()) o.repo = hm::app::findRepo(fs::current_path());
    if (o.repo.empty()) {
        std::cerr << "Cannot find Kinetica's tools folder; pass --repo\n";
        return 2;
    }
    o.tools = self;
    if (o.python.empty()) {
        const char* env = std::getenv("KINETICA_PYTHON");
#ifdef _WIN32
        o.python = env ? env : "python";
#else
        o.python = env ? env : "python3";
#endif
    }
    if (o.gemxModels.empty()) o.gemxModels = o.repo / "models" / "gemx";
    if (o.fast && !fs::exists(o.gemxModels / "onnx" / "manifest.json")) {
        std::cerr << "--fast needs GEM-X's ONNX backbones in " << (o.gemxModels / "onnx")
                  << ". Make them with: python tools/export_gemx_onnx.py --models " << o.gemxModels << "\n";
        return 2;
    }

    glfwSetErrorCallback([](int code, const char* what) { std::cerr << "GLFW error " << code << ": " << what << "\n"; });
    if (!glfwInit()) return 1;
#ifdef __APPLE__
    const char* glsl = "#version 150";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#else
    const char* glsl = "#version 130";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
#endif
    float scale = 1;
    if (GLFWmonitor* m = glfwGetPrimaryMonitor()) glfwGetMonitorContentScale(m, &scale, nullptr);
#ifdef __APPLE__
    const float uiScale = 1;   // macOS sizes windows in points already
#else
    const float uiScale = std::max(1.f, scale);
#endif
    GLFWwindow* window = glfwCreateWindow(int(1440 * uiScale), int(900 * uiScale), "Kinetica", nullptr, nullptr);
    if (!window) {
        std::cerr << "Cannot open a window (OpenGL 3 is needed)\n";
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    // Fonts at the screen's real pixel density.
    const float px = 15.f * uiScale, density = std::max(1.f, scale);
    ImFontConfig cfg;
    cfg.OversampleH = 2;
    // Latin, plus the punctuation, arrows and symbols the tools print
    // (en dash, bullet, degree, arrows, check marks).
    static const ImWchar glyphs[] = {0x0020, 0x00FF, 0x0100, 0x017F, 0x2000, 0x206F, 0x2190, 0x21FF,
                                     0x2200, 0x22FF, 0x25A0, 0x25FF, 0x2713, 0x2717, 0};
    cfg.GlyphRanges = glyphs;
    cfg.RasterizerDensity = density;
    const fs::path fonts = o.repo / "assets" / "fonts";
    ImFont* regular = nullptr;
    if (fs::exists(fonts / "Inter-Regular.otf")) {
        regular = io.Fonts->AddFontFromFileTTF((fonts / "Inter-Regular.otf").string().c_str(), px, &cfg);
        gBold = io.Fonts->AddFontFromFileTTF((fonts / "Inter-SemiBold.otf").string().c_str(), px, &cfg);
        gMono = io.Fonts->AddFontFromFileTTF((fonts / "JetBrainsMono-Regular.ttf").string().c_str(), px - 1.5f * uiScale, &cfg);
    }
    if (!regular) regular = io.Fonts->AddFontDefault();
    if (!gBold) gBold = regular;
    if (!gMono) gMono = regular;
    io.FontDefault = regular;
    applyStyle(uiScale);
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init(glsl);

    Editor editor(o);
    gEditor = &editor;
    glfwSetDropCallback(window, onDrop);
    editor.start();
    while (!glfwWindowShouldClose(window) && !editor.wantsQuit()) {
        // Sleep when nothing moves; wake for input or every 100 ms for progress.
        if (editor.busy()) glfwPollEvents();
        else glfwWaitEventsTimeout(0.1);
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        editor.frame();
        ImGui::Render();
        int w, h;
        glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.118f, 0.118f, 0.118f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }
    const int code = editor.exitCode();
    gEditor = nullptr;
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return code;
}
