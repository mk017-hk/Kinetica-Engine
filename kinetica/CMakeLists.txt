cmake_minimum_required(VERSION 3.20)
project(Kinetica VERSION 1.0.0 LANGUAGES CXX)

# With no build type, Makefile and Ninja builds compile Kinetica's own code
# (pitch camera, tracking, rendering) without optimisation. Default to Release.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    message(STATUS "No CMAKE_BUILD_TYPE given; building Release")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)

# Build options
option(HM_BUILD_TOOLS "Build CLI tools" ON)
option(HM_BUILD_GUI "Build GUI application (requires GLFW + Dear ImGui)" OFF)
option(HM_BUILD_TESTS "Build tests" OFF)
option(HM_DEMO_MODE "Build demo tool (no ML models required)" ON)

# GPU / ML feature flags (all OFF by default for CPU-only builds)
option(HM_ENABLE_CUDA "Enable CUDA acceleration" OFF)
option(HM_ENABLE_TENSORRT "Enable TensorRT backend" OFF)
option(HM_ENABLE_LIBTORCH "Enable LibTorch for training modules" OFF)

# Accept legacy cache variables from older scripts.  If someone passes
# -DHM_USE_CUDA=ON but did not set HM_ENABLE_CUDA, honour the legacy name.
if(DEFINED HM_USE_CUDA AND NOT HM_ENABLE_CUDA)
    set(HM_ENABLE_CUDA ${HM_USE_CUDA} CACHE BOOL "" FORCE)
endif()
if(DEFINED HM_USE_TENSORRT AND NOT HM_ENABLE_TENSORRT)
    set(HM_ENABLE_TENSORRT ${HM_USE_TENSORRT} CACHE BOOL "" FORCE)
endif()

# Canonical → internal aliases (used in conditionals below)
set(HM_USE_CUDA ${HM_ENABLE_CUDA})
set(HM_USE_TENSORRT ${HM_ENABLE_TENSORRT})

# -------------------------------------------------------------------
# Dependencies — try system packages first, fall back to FetchContent
# -------------------------------------------------------------------

# OpenCV (4.2+)
find_package(OpenCV 4.2 QUIET COMPONENTS core imgproc imgcodecs video videoio dnn highgui)
if(NOT OpenCV_FOUND)
    message(STATUS "OpenCV not found on system — fetching from source (minimal modules)...")
    set(BUILD_LIST "core,imgproc,imgcodecs,video,videoio,dnn,highgui" CACHE STRING "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_PERF_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_opencv_apps OFF CACHE BOOL "" FORCE)
    set(BUILD_opencv_python3 OFF CACHE BOOL "" FORCE)
    set(BUILD_opencv_python2 OFF CACHE BOOL "" FORCE)
    set(BUILD_opencv_java OFF CACHE BOOL "" FORCE)
    set(BUILD_opencv_js OFF CACHE BOOL "" FORCE)
    set(WITH_FFMPEG OFF CACHE BOOL "" FORCE)
    set(WITH_GSTREAMER OFF CACHE BOOL "" FORCE)
    set(WITH_GTK OFF CACHE BOOL "" FORCE)
    set(WITH_QT OFF CACHE BOOL "" FORCE)
    set(WITH_V4L OFF CACHE BOOL "" FORCE)
    set(WITH_PROTOBUF ON CACHE BOOL "" FORCE)
    set(BUILD_PROTOBUF ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        opencv
        GIT_REPOSITORY https://github.com/opencv/opencv.git
        GIT_TAG        4.10.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(opencv)
    set(OpenCV_LIBS opencv_core opencv_imgproc opencv_imgcodecs opencv_video opencv_videoio opencv_dnn opencv_highgui)
    # When built from source, include dirs may not propagate via targets.
    # Generated headers (opencv_modules.hpp, cvconfig.h) go to CMAKE_BINARY_DIR.
    set(OpenCV_INCLUDE_DIRS
        "${opencv_SOURCE_DIR}/modules/core/include"
        "${opencv_SOURCE_DIR}/modules/imgproc/include"
        "${opencv_SOURCE_DIR}/modules/imgcodecs/include"
        "${opencv_SOURCE_DIR}/modules/video/include"
        "${opencv_SOURCE_DIR}/modules/videoio/include"
        "${opencv_SOURCE_DIR}/modules/dnn/include"
        "${opencv_SOURCE_DIR}/modules/highgui/include"
        "${opencv_SOURCE_DIR}/modules/calib3d/include"
        "${opencv_SOURCE_DIR}/modules/features2d/include"
        "${opencv_SOURCE_DIR}/modules/flann/include"
        "${CMAKE_BINARY_DIR}"
    )
    set(HM_OPENCV_FROM_SOURCE TRUE)
    message(STATUS "OpenCV fetched and will be built from source")
else()
    message(STATUS "OpenCV ${OpenCV_VERSION} found on system")
endif()

# Eigen (3.4+) — header-only
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    find_package(Eigen3 QUIET)
endif()
if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found on system — fetching (header-only)...")
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG        3.4.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_Populate(eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}"
    )
    message(STATUS "Eigen3 fetched (header-only from ${eigen_SOURCE_DIR})")
else()
    message(STATUS "Eigen3 ${Eigen3_VERSION} found on system")
endif()

# nlohmann/json — header-only
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
    message(STATUS "nlohmann/json not found on system — fetching...")
    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG        v3.11.3
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)
    message(STATUS "nlohmann/json fetched")
else()
    message(STATUS "nlohmann/json ${nlohmann_json_VERSION} found on system")
endif()

# LibTorch (C++ PyTorch) — required for training (hm_train, hm_style),
# optional for inference-only builds.
if(HM_ENABLE_LIBTORCH)
    find_package(Torch QUIET)
    if(Torch_FOUND)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
        set(HM_HAS_TORCH TRUE)
        message(STATUS "LibTorch found — training modules enabled")
    else()
        message(STATUS "LibTorch requested but not found — training tools will not have ML support")
        set(HM_HAS_TORCH FALSE)
    endif()
else()
    set(HM_HAS_TORCH FALSE)
    message(STATUS "LibTorch disabled (HM_ENABLE_LIBTORCH=OFF)")
endif()

# ONNX Runtime — optional
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT}/include"
          "/usr/local/include/onnxruntime"
          "/usr/include/onnxruntime")
find_library(ONNXRUNTIME_LIB onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib"
          "/usr/local/lib"
          "/usr/lib")
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
    message(STATUS "ONNX Runtime found")
else()
    message(STATUS "ONNX Runtime not found — inference features will use stubs")
    set(ONNXRUNTIME_INCLUDE_DIR "")
    set(ONNXRUNTIME_LIB "")
endif()

# CUDA (enable CUDA language only when requested and available)
if(HM_USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit 12.0 REQUIRED)
        message(STATUS "CUDA enabled — GPU acceleration available")
    else()
        message(WARNING "CUDA requested but no CUDA compiler found — disabling CUDA")
        set(HM_USE_CUDA OFF)
    endif()
endif()

# TensorRT
if(HM_USE_TENSORRT)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        PATHS "${TENSORRT_ROOT}/include"
              "/usr/local/include"
              "/usr/include/x86_64-linux-gnu")
    find_library(TENSORRT_LIB nvinfer
        PATHS "${TENSORRT_ROOT}/lib"
              "/usr/local/lib"
              "/usr/lib/x86_64-linux-gnu")
    find_library(TENSORRT_ONNXPARSER_LIB nvonnxparser
        PATHS "${TENSORRT_ROOT}/lib"
              "/usr/local/lib"
              "/usr/lib/x86_64-linux-gnu")
    if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB OR NOT TENSORRT_ONNXPARSER_LIB)
        message(WARNING "TensorRT requested but not all components found — disabling TensorRT")
        set(HM_USE_TENSORRT OFF)
    else()
        message(STATUS "TensorRT found")
    endif()
endif()

# -------------------------------------------------------------------
# Configuration summary
# -------------------------------------------------------------------

message(STATUS "")
message(STATUS "=== Kinetica Build Configuration ===")
message(STATUS "  CUDA acceleration : ${HM_ENABLE_CUDA}")
message(STATUS "  TensorRT backend  : ${HM_ENABLE_TENSORRT}")
message(STATUS "  LibTorch training : ${HM_ENABLE_LIBTORCH}")
message(STATUS "  ONNX Runtime      : ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "  Demo mode         : ${HM_DEMO_MODE}")
message(STATUS "  GUI               : ${HM_BUILD_GUI}")
message(STATUS "  Tests             : ${HM_BUILD_TESTS}")
message(STATUS "========================================")
message(STATUS "")

# -------------------------------------------------------------------
# Output directories — ensure consistent binary paths regardless of
# whether OpenCV is fetched (sets EXECUTABLE_OUTPUT_PATH) or system.
# -------------------------------------------------------------------

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# -------------------------------------------------------------------
# Library: kinetica
# -------------------------------------------------------------------

set(HM_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

set(HM_CORE_SOURCES
    src/core/MathUtils.cpp
    src/core/Logger.cpp
    src/core/PipelineConfigIO.cpp
)

set(HM_POSE_SOURCES
    src/pose/PlayerDetector.cpp
    src/pose/SinglePoseEstimator.cpp
    src/pose/PoseTracker.cpp
    src/pose/DepthLifter.cpp
    src/pose/MultiPersonPoseEstimator.cpp
    src/pose/PoseEstimator.cpp
    src/pose/PoseBatchProcessor.cpp
    src/pose/PoseLifter.cpp
)

set(HM_SKELETON_SOURCES
    src/skeleton/SkeletonMapper.cpp
    src/skeleton/RotationSolver.cpp
    src/skeleton/SkeletonRetargeter.cpp
    src/skeleton/NativePose.cpp
    src/skeleton/RigProfile.cpp
    src/skeleton/BodySolver.cpp
)

set(HM_SIGNAL_SOURCES
    src/signal/OutlierFilter.cpp
    src/signal/SavitzkyGolay.cpp
    src/signal/ButterworthFilter.cpp
    src/signal/QuaternionSmoother.cpp
    src/signal/FootContactFilter.cpp
    src/signal/SignalPipeline.cpp
    src/signal/MotionSmoother.cpp
)

set(HM_SEGMENTER_SOURCES
    src/segmenter/MotionFeatureExtractor.cpp
    src/segmenter/TemporalConvNet.cpp
    src/segmenter/MotionSegmenter.cpp
)

set(HM_ML_SOURCES
    src/ml/OnnxInference.cpp
    src/ml/NoiseScheduler.cpp
    src/ml/ConditionEncoder.cpp
    src/ml/MotionTransformer.cpp
    src/ml/MotionDiffusionModel.cpp
    src/ml/MotionGenerator.cpp
)

set(HM_STYLE_SOURCES
    src/style/StyleEncoder.cpp
    src/style/ContrastiveLoss.cpp
    src/style/StyleTrainer.cpp
    src/style/StyleLibrary.cpp
)

set(HM_EXPORT_SOURCES
    src/export/BVHExporter.cpp
    src/export/JSONExporter.cpp
    src/export/AnimClipUtils.cpp
    src/export/GltfAnimation.cpp
)

set(HM_TRACKING_SOURCES
    src/tracking/PlayerIDManager.cpp
    src/tracking/MultiPlayerTracker.cpp
)

set(HM_ANALYSIS_SOURCES
    src/analysis/MotionEmbedder.cpp
    src/analysis/MotionSearch.cpp
    src/analysis/MotionInterpolator.cpp
    src/analysis/MotionFingerprint.cpp
)

set(HM_MOTION_SOURCES
    src/motion/FootContactDetector.cpp
    src/motion/FootPlanting.cpp
    src/motion/Grounding.cpp
    src/motion/TrajectoryExtractor.cpp
    src/motion/CanonicalMotionBuilder.cpp
)

set(HM_DATASET_SOURCES
    src/dataset/ClipExtractor.cpp
    src/dataset/ClipQualityFilter.cpp
    src/dataset/MotionClassifier.cpp
    src/dataset/AnimationDatabase.cpp
    src/dataset/MatchAnalyser.cpp
    src/dataset/MotionClusterer.cpp
)

set(HM_STREAMING_SOURCES
    src/streaming/StreamingPipeline.cpp
)

set(HM_PITCH_SOURCES
    src/pitch/PitchModel.cpp
    src/pitch/Homography.cpp
    src/pitch/PitchLineDetector.cpp
    src/pitch/CameraPose.cpp
    src/pitch/PitchCalibrator.cpp
    src/pitch/ShotCamera.cpp
    src/pitch/LineCorrespondences.cpp
    src/pitch/PlayerPositions.cpp
    src/pitch/GroundLifter.cpp
    src/pitch/BodyMotion.cpp
    src/pitch/BodyMotionLifter.cpp
)

set(HM_PIPELINE_SOURCES
    src/Pipeline.cpp
)

add_library(kinetica STATIC
    ${HM_CORE_SOURCES}
    ${HM_POSE_SOURCES}
    ${HM_SKELETON_SOURCES}
    ${HM_SIGNAL_SOURCES}
    ${HM_SEGMENTER_SOURCES}
    ${HM_ML_SOURCES}
    ${HM_STYLE_SOURCES}
    ${HM_EXPORT_SOURCES}
    ${HM_TRACKING_SOURCES}
    ${HM_ANALYSIS_SOURCES}
    ${HM_MOTION_SOURCES}
    ${HM_DATASET_SOURCES}
    ${HM_STREAMING_SOURCES}
    ${HM_PITCH_SOURCES}
    ${HM_PIPELINE_SOURCES}
)

target_include_directories(kinetica PUBLIC
    ${HM_INCLUDE_DIR}
)

if(HM_OPENCV_FROM_SOURCE)
    target_include_directories(kinetica PUBLIC ${OpenCV_INCLUDE_DIRS})
endif()

target_link_libraries(kinetica PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
)

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
    target_include_directories(kinetica PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(kinetica PUBLIC ${ONNXRUNTIME_LIB})
    target_compile_definitions(kinetica PUBLIC HM_HAS_ONNXRUNTIME=1)
endif()

# LibTorch — enables training modules (MotionTransformer, ConditionEncoder,
# StyleEncoder, TemporalConvNet, StyleTrainer, ContrastiveLoss, etc.)
if(HM_HAS_TORCH)
    target_link_libraries(kinetica PUBLIC ${TORCH_LIBRARIES})
    target_compile_definitions(kinetica PUBLIC HM_HAS_TORCH=1)
endif()

if(HM_USE_CUDA)
    target_link_libraries(kinetica PUBLIC CUDA::cudart)
    target_compile_definitions(kinetica PUBLIC HM_USE_CUDA=1)
endif()

if(HM_USE_TENSORRT)
    target_include_directories(kinetica PUBLIC ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(kinetica PUBLIC ${TENSORRT_LIB} ${TENSORRT_ONNXPARSER_LIB})
    target_compile_definitions(kinetica PUBLIC HM_USE_TENSORRT=1)
endif()

target_compile_definitions(kinetica PUBLIC
    HM_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    HM_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    HM_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)

# -------------------------------------------------------------------
# CLI Tools
# -------------------------------------------------------------------

if(HM_BUILD_TOOLS)
    add_executable(hm_extract tools/hm_extract.cpp)
    target_link_libraries(hm_extract PRIVATE kinetica)

    add_executable(hm_train tools/hm_train.cpp)
    target_link_libraries(hm_train PRIVATE kinetica)

    add_executable(hm_style tools/hm_style.cpp)
    target_link_libraries(hm_style PRIVATE kinetica)

    add_executable(hm_batch tools/hm_batch.cpp)
    target_link_libraries(hm_batch PRIVATE kinetica)

    add_executable(hm_config tools/hm_config.cpp)
    target_link_libraries(hm_config PRIVATE kinetica)

    add_executable(kinetica_analyse_match tools/kinetica_analyse_match.cpp)
    target_link_libraries(kinetica_analyse_match PRIVATE kinetica)

    # Detection + 2D pose overlay on real video (Milestone 2 evidence tool)
    add_executable(kinetica_overlay tools/kinetica_overlay.cpp)
    target_link_libraries(kinetica_overlay PRIVATE kinetica)

    add_executable(kinetica_pitch tools/kinetica_pitch.cpp)
    target_link_libraries(kinetica_pitch PRIVATE kinetica)

    add_executable(kinetica_preview tools/kinetica_preview.cpp tools/PreviewRenderer.cpp tools/BodyRenderer.cpp
                                    tools/PlayerModel.cpp)
    target_link_libraries(kinetica_preview PRIVATE kinetica)

    # The Kinetica editor: video in, checked game animation out, in one
    # window (Dear ImGui + GLFW + OpenGL). GLFW comes from the system when
    # it is installed, otherwise it is fetched like Dear ImGui.
    option(HM_BUILD_APP "Build the Kinetica editor (needs OpenGL; fetches Dear ImGui, and GLFW if missing)" ON)
    find_package(OpenGL QUIET)
    if(HM_BUILD_APP AND OpenGL_FOUND)
        include(FetchContent)
        find_package(glfw3 3.3 QUIET)
        if(NOT glfw3_FOUND)
            set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
            set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
            set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
            FetchContent_Declare(glfw GIT_REPOSITORY https://github.com/glfw/glfw.git GIT_TAG 3.4 GIT_SHALLOW TRUE)
            FetchContent_MakeAvailable(glfw)
        endif()
        FetchContent_Declare(imgui_app GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.8 GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(imgui_app)
        set(KINETICA_IMGUI ${imgui_app_SOURCE_DIR})
        add_executable(kinetica_app WIN32 MACOSX_BUNDLE
            tools/kinetica_app.cpp tools/app/AppPipeline.cpp tools/app/AppResult.cpp
            ${KINETICA_IMGUI}/imgui.cpp ${KINETICA_IMGUI}/imgui_draw.cpp ${KINETICA_IMGUI}/imgui_tables.cpp
            ${KINETICA_IMGUI}/imgui_widgets.cpp ${KINETICA_IMGUI}/backends/imgui_impl_glfw.cpp
            ${KINETICA_IMGUI}/backends/imgui_impl_opengl3.cpp)
        set_target_properties(kinetica_app PROPERTIES OUTPUT_NAME kinetica MACOSX_BUNDLE OFF)
        if(WIN32)
            target_link_options(kinetica_app PRIVATE "/ENTRY:mainCRTStartup")
        endif()
        target_include_directories(kinetica_app PRIVATE tools ${KINETICA_IMGUI} ${KINETICA_IMGUI}/backends)
        target_compile_definitions(kinetica_app PRIVATE GL_SILENCE_DEPRECATION)
        target_link_libraries(kinetica_app PRIVATE kinetica glfw OpenGL::GL)
    else()
        message(STATUS "Kinetica editor not built (HM_BUILD_APP off or no OpenGL)")
    endif()
endif()

# -------------------------------------------------------------------
# Demo Tool (always buildable — no ML models required)
# -------------------------------------------------------------------

if(HM_DEMO_MODE)
    add_executable(hm_demo tools/hm_demo.cpp)
    target_link_libraries(hm_demo PRIVATE kinetica)
    target_compile_definitions(hm_demo PRIVATE HM_DEMO_MODE=1)
endif()

# -------------------------------------------------------------------
# GUI Application (Dear ImGui + GLFW + OpenGL)
# Self-contained in gui/ — has its own CMakeLists.txt, resources,
# build scripts, and CPack packaging config.
# -------------------------------------------------------------------

if(HM_BUILD_GUI)
    add_subdirectory(gui)
endif()

# -------------------------------------------------------------------
# Install
# -------------------------------------------------------------------

install(TARGETS kinetica
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
)
install(DIRECTORY ${HM_INCLUDE_DIR}/Kinetica DESTINATION include)

if(HM_BUILD_TOOLS)
    install(TARGETS hm_extract hm_train hm_style hm_batch hm_config
                    kinetica_analyse_match kinetica_overlay kinetica_pitch kinetica_preview
        RUNTIME DESTINATION bin)
endif()

if(HM_DEMO_MODE)
    install(TARGETS hm_demo RUNTIME DESTINATION bin)
endif()

# -------------------------------------------------------------------
# Tests (GoogleTest)
# -------------------------------------------------------------------

if(HM_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()

    add_executable(hm_tests
        tests/test_types.cpp
        tests/test_mathutils.cpp
        tests/test_signal.cpp
        tests/test_export.cpp
        tests/test_noise_scheduler.cpp
        tests/test_skeleton.cpp
        tests/test_config.cpp
        tests/test_tracking.cpp
        tests/test_canonical_motion.cpp
        tests/test_segmentation.cpp
        tests/test_clip_quality.cpp
        tests/test_fingerprint.cpp
        tests/test_integration.cpp
        tests/test_hardening.cpp
        tests/test_pitch.cpp
        tests/test_pitch_lines.cpp
        tests/test_pitch_calibration.cpp
        tests/test_player_positions.cpp
    tests/test_ground_lifter.cpp
    tests/test_body_motion.cpp
    tests/test_native_pose.cpp
    tests/test_rig_profile.cpp
    tests/test_body_solver.cpp
    tests/test_foot_planting.cpp
    tests/test_hands.cpp
    tests/test_motion_smoother.cpp
    tests/test_gltf_animation.cpp
    tests/test_grounding.cpp
        tests/test_player_model.cpp
        tests/test_app_result.cpp
        tools/PlayerModel.cpp
        tools/app/AppPipeline.cpp
        tools/app/AppResult.cpp
    )
    target_link_libraries(hm_tests PRIVATE kinetica GTest::gtest_main)
    target_include_directories(hm_tests PRIVATE ${HM_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools)

    include(GoogleTest)
    gtest_discover_tests(hm_tests)
endif()
