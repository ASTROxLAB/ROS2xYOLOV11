// Two-stage ByteTrack multi-object tracker with buffered IoU matching and per-track class voting.

#pragma once

#include "vision_types.hpp"
#include <map>
#include <memory>
#include <utility>
#include <vector>
#include <opencv2/core.hpp>

namespace astro
{

    class STrack
    {
    public:
        STrack(const Detection &det, int frame_id, float vx0 = 0.0f, float vy0 = 0.0f);
        ~STrack() = default;

        void predict();
        void update(const Detection &det, int frame_id);
        void markLost();
        void markRemoved();
        void vote(const Detection &det);
        void applyMotion(const cv::Matx33d &m);

        int track_id() const { return track_id_; }
        TrackState state() const { return state_; }
        const cv::Rect2f &box() const { return current_box_; }
        const RootPoint &root() const { return current_root_; }
        const cv::Mat &mask() const { return current_mask_; }
        int class_id() const { return class_id_; }
        bool is_weed() const { return is_weed_; }
        int class_hits() const { return class_hits_[is_weed_ ? 1 : 0]; }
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
        std::vector<float> class_votes_;
        std::vector<char> class_weed_;
        int class_hits_[2]{0, 0};
        float score_{0.0f};
        int tracklet_len_{0};
        int time_since_update_{0};
        int frame_id_{0};

        float cx_{0.0f}, cy_{0.0f};
        float vx_{0.0f}, vy_{0.0f};
        float w_{0.0f}, h_{0.0f};
        float prev_cx_{0.0f}, prev_cy_{0.0f};
        float last_observed_cx_{0.0f}, last_observed_cy_{0.0f};
    };

    class ByteTracker
    {
    public:
        ByteTracker(int frame_rate = 30,
                    int track_buffer = 60,
                    float track_thresh = 0.25f,
                    float high_thresh = 0.45f,
                    float match_thresh = 0.35f,
                    float low_thresh = 0.10f);

        ~ByteTracker() = default;

        std::vector<TrackedObject> update(const std::vector<Detection> &detections);
        void reset();
        void applyMotion(const cv::Matx33d &m);
        bool removeLost(int track_id);
        std::pair<float, float> egoVelocity() const { return {ego_vx_, ego_vy_}; }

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

        float computeIoU(const cv::Rect2f &a, const cv::Rect2f &b) const;
        float bufferedIoU(const cv::Rect2f &a, const cv::Rect2f &b) const;
    };

} // namespace astro
