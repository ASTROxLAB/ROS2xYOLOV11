// Shared data structures for detection, tracking, and letterbox coordinate mapping.

#pragma once

#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace astro
{

    struct RootPoint
    {
        float x{0.0f};          // x in original image coordinates (px)
        float y{0.0f};          // y in original image coordinates (px)
        float confidence{0.0f};
        bool valid{false};
    };

    struct Detection
    {
        cv::Rect2f box;                 // bounding box in original image coordinates
        cv::Rect2f box_net;             // bounding box in letterboxed network coordinates
        int class_id{-1};               // binary: 0 crop, 1 weed
        std::string class_name;
        bool is_weed{false};
        float score{0.0f};
        RootPoint root;
        std::vector<float> mask_coeffs; // 32 prototype coefficients
        cv::Mat mask;                   // CV_8U mask cropped to `box` when enabled
    };

    enum class TrackState
    {
        New = 0,
        Tracked = 1,
        Lost = 2,
        Removed = 3
    };

    struct TrackedObject
    {
        int track_id{-1};
        TrackState state{TrackState::New};
        cv::Rect2f box;
        RootPoint root;
        int class_id{-1};
        bool is_weed{false};      // majority confidence vote across frames on this track
        int class_hits{0};        // frames observed with the winning crop/weed label
        float vx{0.0f};           // smoothed image velocity (px/frame)
        float vy{0.0f};
        float score{0.0f};
        int tracklet_len{0};
        int time_since_update{0};
        cv::Mat mask;
    };

    struct LetterboxInfo
    {
        float scale{1.0f};
        float pad_w{0.0f};      // integer left padding applied (px)
        float pad_h{0.0f};      // integer top padding applied (px)
        int original_width{0};
        int original_height{0};
        int target_width{640};
        int target_height{640};
    };

    struct PipelineTelemetry
    {
        double preprocess_time_ms{0.0};
        double inference_time_ms{0.0};
        double postprocess_time_ms{0.0};
        double tracking_time_ms{0.0};
        double total_latency_ms{0.0};
        double fps{0.0};
        int active_tracks{0};
        int cumulative_weeds{0};
    };

} // namespace astro
