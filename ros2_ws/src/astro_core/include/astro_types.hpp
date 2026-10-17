// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_TYPES.HPP — CORE DATA STRUCTURES & DOMAIN PRIMITIVES ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Defines 2D root keypoint coordinates, multi-task detection records,
//           ByteTrack trajectories, letterbox geometry, and pipeline telemetry.
//  Goal   : Shared zero-copy data structures across CUDA preprocessor, TensorRT
//           engine, and edge robotics actuator controllers.
// ─────────────────────────────────────────────────────────────────────────────

#pragma once

#include <string>
#include <vector>
#include <memory>
#include <opencv2/core.hpp>

namespace astro
{

    /**
     * @brief 2D Sub-Pixel Stem-Root Insertion Point
     */
    struct RootPoint
    {
        float x{0.0f};          ///< X-coordinate in original image space (pixels)
        float y{0.0f};          ///< Y-coordinate in original image space (pixels)
        float confidence{0.0f}; ///< Keypoint regression confidence [0.0, 1.0]
        bool valid{false};      ///< True if detection passed confidence cutoff
    };

    /**
     * @brief Multi-Task Object Detection Result
     *
     * Unifies Bounding Box, Class ID, Semantic Mask Coefficients, and
     * Dedicated 4th Head Stem-Root Point.
     */
    struct Detection
    {
        cv::Rect2f box;                 ///< Bounding Box (x, y, width, height)
        int class_id{-1};               ///< Semantic class index of the loaded model (binary: 0 crop, 1 weed)
        std::string class_name;         ///< Human-readable semantic class string
        bool is_weed{false};            ///< Spray target (class name contains "weed"), independent of nc
        float score{0.0f};              ///< Classification confidence score [0.0, 1.0]
        RootPoint root;                 ///< Dedicated 4th Head Root Point coordinate
        std::vector<float> mask_coeffs; ///< 32 Prototype mask coefficients for instance segmentation
        cv::Mat mask;                   ///< Binary CV_8U instance mask cropped to `box` (if enabled)
    };

    /**
     * @brief Persistent Multi-Object Tracking Trajectory
     */
    enum class TrackState
    {
        New = 0,
        Tracked = 1,
        Lost = 2,
        Removed = 3
    };

    struct TrackedObject
    {
        int track_id{-1}; ///< Unique persistent trajectory identifier
        TrackState state{TrackState::New};
        cv::Rect2f box;           ///< Smoothed bounding box from Kalman state
        RootPoint root;           ///< Associated stem-root location
        int class_id{-1};         ///< Object class ID
        bool is_weed{false};      ///< Spray target flag carried from the matched detection
        float vx{0.0f};           ///< Smoothed image-space velocity (px / frame), used for ego-motion
        float vy{0.0f};
        float score{0.0f};        ///< Detection confidence
        int tracklet_len{0};      ///< Number of consecutive frames tracked
        int time_since_update{0}; ///< Frames elapsed since last detection match
        cv::Mat mask;             ///< Binary CV_8U instance mask aligned to the last matched detection box
    };

    /**
     * @brief Letterbox Affine Transformation Parameters
     *
     * Used to map inference tensor coordinates (model input, e.g. 640x640 or 960x960) back to original camera resolution.
     */
    struct LetterboxInfo
    {
        float scale{1.0f};      ///< Uniform scaling factor
        float pad_w{0.0f};      ///< Left padding actually applied (integer pixels, not the fractional half-gap)
        float pad_h{0.0f};      ///< Top padding actually applied (integer pixels)
        int original_width{0};  ///< Original input frame width
        int original_height{0}; ///< Original input frame height
        int target_width{640};  ///< Model tensor input width (InferenceEngine::getInputWidth)
        int target_height{640}; ///< Model tensor input height (InferenceEngine::getInputHeight)
    };

    /**
     * @brief Pipeline Telemetry & Hardware Profiling HUD
     */
    struct PipelineTelemetry
    {
        double preprocess_time_ms{0.0};  ///< CLAHE + Letterbox preprocessing latency
        double inference_time_ms{0.0};   ///< TensorRT engine execution latency (FP32 / FP16 / INT8)
        double postprocess_time_ms{0.0}; ///< NMS + Root Decoding latency
        double tracking_time_ms{0.0};    ///< ByteTrack Hungarian matching latency
        double total_latency_ms{0.0};    ///< End-to-end frame processing time
        double fps{0.0};                 ///< Instantaneous throughput (frames per second)
        int active_tracks{0};            ///< Number of active trajectories in current frame
        int cumulative_weeds{0};         ///< Total unique weeds cataloged for spraying
    };

} // namespace astro
