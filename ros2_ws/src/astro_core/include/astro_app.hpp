/**
 * @file astro_app.hpp
 * @brief Shared perception application (sources, GPU pipeline, tracking, HUD, recording, reports).
 *
 * ASTROxOPTIMIZE (desktop GPU) and ASTROxDEPLOYMENT (Jetson) each provide a small main() that sets
 * device-specific defaults in an AppConfig, then call parseArgs() and runApp().
 */

#pragma once

#include <string>

namespace astro
{

    struct CameraSettings
    {
        int width{1280};
        int height{720};
        int fps{30};
    };

    struct AppConfig
    {
        std::string app_name{"ASTROx"}; // banner, HUD and window title
        std::string model_path;         // .engine (TensorRT) or .onnx (OpenCV DNN, CPU)
        std::string source_path;        // file | folder | camera (see --help)
        std::string output_dir;
        float conf_thresh{0.25f};
        float iou_thresh{0.50f};
        bool enable_clahe{true};
        bool enable_masks{true};
        bool show{false};
        bool clean_hud{false};
        bool record_video{true};
        int max_frames{0}; // 0 = all frames / unbounded for cameras
        int keyframes{4};  // pictures saved per video: the busiest frame of each equal time segment
        int views{1};      // frame = N camera views stacked vertically; each view is inferred separately
        CameraSettings cam;
        bool gpu_preprocess{true};         // CUDA CLAHE + letterbox (false: OpenCV on the CPU, for comparison)
        bool require_gpu{false};           // refuse anything that is not TensorRT + GPU preprocessing
        bool enable_spray{true};           // enable precision one-time spray controller
        float spray_line_ratio{0.65f};     // vertical trigger line ratio (0.0 to 1.0)
        float spray_lockout_radius{75.0f}; // spatial lockout radius in pixels
    };

    /**
     * @brief Parse command-line options on top of the defaults already in cfg.
     * @return -1 to continue, otherwise the exit code to return from main() (help / bad argument)
     */
    int parseArgs(int argc, char **argv, AppConfig &cfg);

    /**
     * @brief Run the full pipeline on cfg.source_path and write videos, keyframes and CSV/JSON reports.
     * @return process exit code
     */
    int runApp(const AppConfig &cfg);

} // namespace astro
