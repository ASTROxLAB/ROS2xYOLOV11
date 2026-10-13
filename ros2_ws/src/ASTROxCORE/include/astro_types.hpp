/**
 * @file astro_types.hpp
 * @brief Core Domain Data Structures for YOLO11s-Seg-Root Edge Perception.
 *
 * Standards & References:
 *   - NVIDIA TensorRT C++ Inference Guidelines (NVIDIA Corp.)
 *   - ByteTrack Multi-Object Tracking (ECCV 2022)
 *   - Agricultural Stem-Root Keypoint Specifications (PhenoRob / DC-LAB)
 */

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
        int class_id{-1};               ///< Semantic Class (0: CropSmall, 1: CropLarge, 2: WeedSmall, 3: WeedLarge)
        std::string class_name;         ///< Human-readable semantic class string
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
        float score{0.0f};        ///< Detection confidence
        int tracklet_len{0};      ///< Number of consecutive frames tracked
        int time_since_update{0}; ///< Frames elapsed since last detection match
        cv::Mat mask;             ///< Binary CV_8U instance mask aligned to the last matched detection box
    };

    /**
     * @brief Letterbox Affine Transformation Parameters
     *
     * Used to map inference tensor coordinates (640x640) back to original camera resolution.
     */
    struct LetterboxInfo
    {
        float scale{1.0f};      ///< Uniform scaling factor
        float pad_w{0.0f};      ///< Horizontal padding offset (pixels)
        float pad_h{0.0f};      ///< Vertical padding offset (pixels)
        int original_width{0};  ///< Original input frame width
        int original_height{0}; ///< Original input frame height
        int target_width{640};  ///< Model tensor input width
        int target_height{640}; ///< Model tensor input height
    };

    /**
     * @brief Pipeline Telemetry & Hardware Profiling HUD
     */
    struct PipelineTelemetry
    {
        double preprocess_time_ms{0.0};  ///< CLAHE + Letterbox preprocessing latency
        double inference_time_ms{0.0};   ///< Pure TensorRT FP16 kernel execution latency
        double postprocess_time_ms{0.0}; ///< NMS + Root Decoding latency
        double tracking_time_ms{0.0};    ///< ByteTrack Hungarian matching latency
        double total_latency_ms{0.0};    ///< End-to-end frame processing time
        double fps{0.0};                 ///< Instantaneous throughput (frames per second)
        int active_tracks{0};            ///< Number of active trajectories in current frame
        int cumulative_weeds{0};         ///< Total unique weeds cataloged for spraying
    };

} // namespace astro
