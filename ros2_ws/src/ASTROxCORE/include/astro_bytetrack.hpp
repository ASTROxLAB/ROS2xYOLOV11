/**
 * @file astro_bytetrack.hpp
 * @brief High-Speed C++ ByteTrack Multi-Object Tracking Engine for Field Robotics.
 *
 * Standards & Reference:
 *   - "ByteTrack: Multi-Object Tracking by Associating Every Detection Box" (ECCV 2022)
 *   - Optimized for agricultural tractor vibration and intermittent motion blur
 */

#pragma once

#include "astro_types.hpp"
#include <vector>
#include <map>
#include <memory>

namespace astro
{

    class STrack
    {
    public:
        STrack(const Detection &det, int frame_id);
        ~STrack() = default;

        void predict();
        void update(const Detection &det, int frame_id);
        void markLost();
        void markRemoved();

        int track_id() const { return track_id_; }
        TrackState state() const { return state_; }
        const cv::Rect2f &box() const { return current_box_; }
        const RootPoint &root() const { return current_root_; }
        const cv::Mat &mask() const { return current_mask_; }
        int class_id() const { return class_id_; }
        float score() const { return score_; }
        int tracklet_len() const { return tracklet_len_; }
        int time_since_update() const { return time_since_update_; }

    private:
        static int next_id_;
        int track_id_{0};
        TrackState state_{TrackState::New};
        cv::Rect2f current_box_;
        RootPoint current_root_;
        cv::Mat current_mask_;
        int class_id_{0};
        float score_{0.0f};
        int tracklet_len_{0};
        int time_since_update_{0};
        int frame_id_{0};

        // 2D Constant Velocity Kalman State: [cx, cy, vx, vy, w, h]
        float cx_{0.0f}, cy_{0.0f};
        float vx_{0.0f}, vy_{0.0f};
        float w_{0.0f}, h_{0.0f};
        float prev_cx_{0.0f}, prev_cy_{0.0f};
        float last_observed_cx_{0.0f}, last_observed_cy_{0.0f};
    };

    class ByteTracker
    {
    public:
        /**
         * @brief Construct ByteTracker
         * @param frame_rate Camera FPS (default: 30)
         * @param track_buffer Max frames to keep lost track before removing (default: 60, ~2.0s)
         * @param track_thresh High-confidence threshold for Stage 1 matching (default: 0.25f)
         * @param high_thresh Activation cutoff for Stage 1 (default: 0.45f)
         * @param match_thresh Minimum IoU overlap threshold (default: 0.35f)
         */
        ByteTracker(int frame_rate = 30,
                    int track_buffer = 60,
                    float track_thresh = 0.25f,
                    float high_thresh = 0.45f,
                    float match_thresh = 0.35f);

        ~ByteTracker() = default;

        /**
         * @brief Update tracker state with current frame detections
         * @param detections Newly detected crops and weeds in current frame
         * @return List of active TrackedObject instances with persistent IDs
         */
        std::vector<TrackedObject> update(const std::vector<Detection> &detections);

        void reset();

    private:
        float track_thresh_;
        float high_thresh_;
        float match_thresh_;
        int max_time_lost_;
        int frame_id_{0};

        std::vector<std::shared_ptr<STrack>> tracked_stracks_;
        std::vector<std::shared_ptr<STrack>> lost_stracks_;
        std::vector<std::shared_ptr<STrack>> removed_stracks_;

        float computeIoU(const cv::Rect2f &a, const cv::Rect2f &b) const;
    };

} // namespace astro
