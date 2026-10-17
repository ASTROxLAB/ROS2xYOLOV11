// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_BYTETRACK.CPP — HIGH-SPEED C++ BYTETRACK ENGINE IMPLEMENTATION ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Implements two-stage box association, Kalman filter prediction, and
//           lost track pooling for stable multi-object tracking.
//  Goal   : 1:1 numerical parity with Python tracker and real-time execution.
// ─────────────────────────────────────────────────────────────────────────────

#include "astro_bytetrack.hpp"
#include <algorithm>
#include <cmath>

namespace astro
{

    int STrack::next_id_ = 1;

    namespace
    {
        constexpr float kBufferRatio = 0.30f;  // C-BIoU buffer: each side grows by 30 % of the box size
        constexpr float kMinMatchSide = 24.0f; // px; tiny plants are matched as if at least this large
        constexpr int kEgoMinTracklet = 3;     // tracks confirmed this long define the ego-motion

        float median(std::vector<float> v)
        {
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        }

        struct Pair
        {
            float score;
            size_t t, d;
        };
    }

    STrack::STrack(const Detection &det, int frame_id, float vx0, float vy0)
        : current_box_(det.box),
          current_root_(det.root),
          current_mask_(det.mask),
          class_id_(det.class_id),
          is_weed_(det.is_weed),
          score_(det.score),
          tracklet_len_(1),
          time_since_update_(0),
          frame_id_(frame_id)
    {
        track_id_ = next_id_++;
        state_ = TrackState::Tracked;

        cx_ = det.box.x + det.box.width * 0.5f;
        cy_ = det.box.y + det.box.height * 0.5f;
        prev_cx_ = cx_;
        prev_cy_ = cy_;
        last_observed_cx_ = cx_;
        last_observed_cy_ = cy_;
        w_ = det.box.width;
        h_ = det.box.height;
        vx_ = vx0;
        vy_ = vy0;
    }

    void STrack::predict()
    {
        // Cache unintegrated coordinates prior to prediction (Bug 1 resolution)
        prev_cx_ = cx_;
        prev_cy_ = cy_;

        // Constant velocity motion model
        cx_ += vx_;
        cy_ += vy_;
        time_since_update_++;

        current_box_.x = cx_ - w_ * 0.5f;
        current_box_.y = cy_ - h_ * 0.5f;
        current_box_.width = w_;
        current_box_.height = h_;

        // Continuous stem-root spatial propagation
        if (current_root_.valid)
        {
            current_root_.x += vx_;
            current_root_.y += vy_;
        }
    }

    void STrack::update(const Detection &det, int frame_id)
    {
        frame_id_ = frame_id;
        const int dt = std::max(1, time_since_update_);
        time_since_update_ = 0;
        tracklet_len_++;
        state_ = TrackState::Tracked;

        float new_cx = det.box.x + det.box.width * 0.5f;
        float new_cy = det.box.y + det.box.height * 0.5f;

        // True measured velocity across elapsed frames dt (prevents velocity decay)
        float measured_vx = (dt == 1) ? (new_cx - prev_cx_) : ((new_cx - last_observed_cx_) / static_cast<float>(dt));
        float measured_vy = (dt == 1) ? (new_cy - prev_cy_) : ((new_cy - last_observed_cy_) / static_cast<float>(dt));

        // Smoothed velocity estimate (alpha filter)
        constexpr float alpha = 0.6f;
        if (tracklet_len_ <= 2)
        {
            vx_ = measured_vx;
            vy_ = measured_vy;
        }
        else
        {
            vx_ = measured_vx * alpha + vx_ * (1.0f - alpha);
            vy_ = measured_vy * alpha + vy_ * (1.0f - alpha);
        }

        prev_cx_ = new_cx;
        prev_cy_ = new_cy;
        last_observed_cx_ = new_cx;
        last_observed_cy_ = new_cy;
        cx_ = new_cx;
        cy_ = new_cy;
        w_ = det.box.width;
        h_ = det.box.height;

        current_box_ = det.box;
        current_root_ = det.root;
        current_mask_ = det.mask;
        class_id_ = det.class_id;
        is_weed_ = det.is_weed;

        // Smoothed temporal confidence score (EMA filter)
        constexpr float kScoreAlpha = 0.40f;
        score_ = kScoreAlpha * det.score + (1.0f - kScoreAlpha) * score_;
    }

    void STrack::markLost()
    {
        state_ = TrackState::Lost;
    }

    void STrack::markRemoved()
    {
        state_ = TrackState::Removed;
    }

    ByteTracker::ByteTracker(int frame_rate,
                             int track_buffer,
                             float track_thresh,
                             float high_thresh,
                             float match_thresh,
                             float low_thresh)
        : track_thresh_(track_thresh),
          high_thresh_(high_thresh),
          match_thresh_(match_thresh),
          low_thresh_(low_thresh),
          max_time_lost_(track_buffer) {}

    void ByteTracker::reset()
    {
        tracked_stracks_.clear();
        lost_stracks_.clear();
        frame_id_ = 0;
        ego_vx_ = ego_vy_ = 0.0f;
    }

    float ByteTracker::computeIoU(const cv::Rect2f &a, const cv::Rect2f &b) const
    {
        float x1 = std::max(a.x, b.x);
        float y1 = std::max(a.y, b.y);
        float x2 = std::min(a.x + a.width, b.x + b.width);
        float y2 = std::min(a.y + a.height, b.y + b.height);

        float inter_w = std::max(0.0f, x2 - x1);
        float inter_h = std::max(0.0f, y2 - y1);
        float inter_area = inter_w * inter_h;

        float union_area = a.area() + b.area() - inter_area;
        if (union_area <= 0.0f)
            return 0.0f;

        return inter_area / union_area;
    }

    float ByteTracker::bufferedIoU(const cv::Rect2f &a, const cv::Rect2f &b) const
    {
        auto buffer = [](const cv::Rect2f &r)
        {
            const float ex = std::max(kBufferRatio * r.width, 0.5f * (kMinMatchSide - r.width));
            const float ey = std::max(kBufferRatio * r.height, 0.5f * (kMinMatchSide - r.height));
            return cv::Rect2f(r.x - ex, r.y - ey, r.width + 2.0f * ex, r.height + 2.0f * ey);
        };
        return computeIoU(buffer(a), buffer(b));
    }

    std::vector<TrackedObject> ByteTracker::update(const std::vector<Detection> &detections)
    {
        frame_id_++;

        // 🔮 Predict all existing active and lost tracks forward
        for (auto &track : tracked_stracks_)
        {
            track->predict();
        }
        for (auto &track : lost_stracks_)
        {
            track->predict();
        }

        // 🗂️ Separate detections into High-Score and Low-Score pools
        std::vector<Detection> det_high;
        std::vector<Detection> det_low;
        for (const auto &d : detections)
        {
            if (d.score >= track_thresh_)
            {
                det_high.push_back(d);
            }
            else if (d.score >= low_thresh_)
            {
                det_low.push_back(d);
            }
        }

        // 👥 Pool Candidate Tracks: active tracked + lost tracks (enables lost track re-acquisition!)
        const size_t num_tracked_orig = tracked_stracks_.size();
        std::vector<std::shared_ptr<STrack>> candidates;
        candidates.reserve(tracked_stracks_.size() + lost_stracks_.size());
        candidates.insert(candidates.end(), tracked_stracks_.begin(), tracked_stracks_.end());
        candidates.insert(candidates.end(), lost_stracks_.begin(), lost_stracks_.end());

        std::vector<bool> candidate_matched(candidates.size(), false);
        std::vector<bool> det_high_matched(det_high.size(), false);
        std::vector<bool> det_low_matched(det_low.size(), false);

        // Global best-first matching: every class-consistent (track, detection) pair with buffered IoU
        // >= match_thresh, assigned in descending IoU order (a track no longer takes a detection that
        // fits another track better just because it comes first in the list)
        auto associate = [&](size_t num_cands, const std::vector<Detection> &dets, std::vector<bool> &det_matched)
        {
            std::vector<Pair> pairs;
            for (size_t t = 0; t < num_cands; ++t)
            {
                if (candidate_matched[t])
                    continue;
                for (size_t d = 0; d < dets.size(); ++d)
                {
                    // CRITICAL: Prevent class swapping (crops must never match weeds)
                    if (candidates[t]->is_weed() != dets[d].is_weed)
                        continue;
                    const float iou = bufferedIoU(candidates[t]->box(), dets[d].box);
                    if (iou >= match_thresh_)
                        pairs.push_back({iou, t, d});
                }
            }
            std::sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b)
                      { return a.score > b.score; });
            for (const auto &p : pairs)
            {
                if (candidate_matched[p.t] || det_matched[p.d])
                    continue;
                candidates[p.t]->update(dets[p.d], frame_id_);
                candidate_matched[p.t] = true;
                det_matched[p.d] = true;
            }
        };

        // Stage 1: tracked + lost tracks with high-score detections
        associate(candidates.size(), det_high, det_high_matched);
        // Stage 2: remaining active tracks with low-score detections (vibration recovery)
        associate(num_tracked_orig, det_low, det_low_matched);

        // Ego-motion: median velocity of confirmed tracks matched this frame (coast on the last estimate)
        std::vector<float> evx, evy;
        for (size_t t = 0; t < candidates.size(); ++t)
        {
            if (candidate_matched[t] && candidates[t]->tracklet_len() >= kEgoMinTracklet)
            {
                evx.push_back(candidates[t]->vx());
                evy.push_back(candidates[t]->vy());
            }
        }
        if (!evx.empty())
        {
            ego_vx_ = median(evx);
            ego_vy_ = median(evy);
        }

        // 🔀 Partition candidates into new tracked and new lost
        std::vector<std::shared_ptr<STrack>> new_tracked;
        std::vector<std::shared_ptr<STrack>> new_lost;

        for (size_t t = 0; t < candidates.size(); ++t)
        {
            if (candidate_matched[t])
            {
                new_tracked.push_back(candidates[t]);
            }
            else
            {
                if (t < num_tracked_orig)
                {
                    // Was actively tracked -> now lost
                    candidates[t]->markLost();
                }
                new_lost.push_back(candidates[t]);
            }
        }

        // 🚀 Handle Unmatched High-Score Detections -> Initiate New Trajectories
        for (size_t d = 0; d < det_high.size(); ++d)
        {
            if (!det_high_matched[d] && det_high[d].score >= high_thresh_)
            {
                new_tracked.push_back(std::make_shared<STrack>(det_high[d], frame_id_, ego_vx_, ego_vy_));
            }
        }

        // 🧹 Cleanup Lost Tracks that exceed max_time_lost_ buffer
        std::vector<std::shared_ptr<STrack>> remaining_lost;
        for (auto &track : new_lost)
        {
            if (track->time_since_update() < max_time_lost_)
            {
                remaining_lost.push_back(track);
            }
            else
            {
                track->markRemoved();
            }
        }
        lost_stracks_ = std::move(remaining_lost);
        tracked_stracks_ = std::move(new_tracked);

        // 📦 Package output active tracks for robot control / telemetry
        std::vector<TrackedObject> output_tracks;
        output_tracks.reserve(tracked_stracks_.size());

        for (const auto &track : tracked_stracks_)
        {
            if (track->state() == TrackState::Tracked)
            {
                TrackedObject obj;
                obj.track_id = track->track_id();
                obj.state = track->state();
                obj.box = track->box();
                obj.root = track->root();
                obj.mask = track->mask();
                obj.class_id = track->class_id();
                obj.is_weed = track->is_weed();
                obj.vx = track->vx();
                obj.vy = track->vy();
                obj.score = track->score();
                obj.tracklet_len = track->tracklet_len();
                obj.time_since_update = track->time_since_update();
                output_tracks.push_back(obj);
            }
        }

        return output_tracks;
    }

} // namespace astro
