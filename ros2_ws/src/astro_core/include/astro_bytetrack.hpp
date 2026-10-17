// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_BYTETRACK.HPP — C++ BYTETRACK MULTI-OBJECT TRACKING ENGINE ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Two-stage Kalman ByteTrack associating both high and low score boxes
//           with smoothed velocity motion model and tracklet re-acquisition.
//  Goal   : Robust temporal track continuity despite field tractor vibration.
// ─────────────────────────────────────────────────────────────────────────────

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
        /** vx0 / vy0: initial velocity (the tracker's ego-motion estimate), so a new track is predicted
         *  where the moving camera will see it next frame instead of where it was born. */
        STrack(const Detection &det, int frame_id, float vx0 = 0.0f, float vy0 = 0.0f);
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
        bool is_weed() const { return is_weed_; }
        float vx() const { return vx_; }
        float vy() const { return vy_; }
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
        bool is_weed_{false};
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
         * @param low_thresh Floor of the Stage-2 low-score pool (default: 0.10f). The detector must
         *        emit boxes down to this score (postprocessor conf <= low_thresh) or Stage 2 is inert.
         */
        ByteTracker(int frame_rate = 30,
                    int track_buffer = 60,
                    float track_thresh = 0.25f,
                    float high_thresh = 0.45f,
                    float match_thresh = 0.35f,
                    float low_thresh = 0.10f);

        ~ByteTracker() = default;

        /**
         * @brief Update tracker state with current frame detections
         * @param detections Newly detected crops and weeds in current frame
         * @return List of active TrackedObject instances with persistent IDs
         */
        std::vector<TrackedObject> update(const std::vector<Detection> &detections);

        void reset();

        /** @brief Estimated camera (vehicle) motion in px/frame: median velocity of confirmed tracks. */
        float egoVx() const { return ego_vx_; }
        float egoVy() const { return ego_vy_; }

    private:
        float track_thresh_;
        float high_thresh_;
        float match_thresh_;
        float low_thresh_;
        int max_time_lost_;
        int frame_id_{0};
        float ego_vx_{0.0f}, ego_vy_{0.0f};

        std::vector<std::shared_ptr<STrack>> tracked_stracks_;
        std::vector<std::shared_ptr<STrack>> lost_stracks_;
        // Removed tracks are dropped immediately (keeping them grew memory without bound on long runs)

        float computeIoU(const cv::Rect2f &a, const cv::Rect2f &b) const;

        /** IoU of both boxes enlarged by 30 % per side and to at least kMinMatchSide (C-BIoU, Yang et al.,
         *  WACV 2023): a few pixels of prediction error no longer drop a tiny plant's IoU to zero. */
        float bufferedIoU(const cv::Rect2f &a, const cv::Rect2f &b) const;
    };

} // namespace astro
