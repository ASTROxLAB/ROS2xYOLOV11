// Trigger-line crossing gate and ego-motion-compensated spatial lockout so each physical
// target plant triggers at most one actuation even if its track ID switches.

#pragma once

#include "vision_types.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace astro
{

    enum class SprayDecision
    {
        None = 0,
        Spray = 1,
        AlreadySprayed,
        SpatiallyLocked
    };

    struct SprayEvent
    {
        float x{0.0f};
        float y{0.0f};
        int64_t frame_index{0};
        int track_id{-1};
    };

    class PrecisionSprayController
    {
    public:
        struct Config
        {
            float trigger_y_ratio{0.65f};
            float band_height_px{45.0f};
            float lockout_radius_px{75.0f};
            int lockout_frame_window{90};
            bool weed_only{true};
            int min_tracklet_len{3};
            int min_class_hits{3};
            int view_idx{0}; // camera, named in the [spray] log line
            bool log_actuation{true};
        };

        PrecisionSprayController() = default;
        explicit PrecisionSprayController(const Config &cfg) : m_cfg(cfg) {}

        void init(int frame_width, int frame_height)
        {
            m_frame_w = frame_width;
            m_frame_h = frame_height;
            updateTriggerBand();
            m_sprayed_track_ids.clear();
            m_spray_history.clear();
            m_total_sprayed_count = 0;
            m_duplicate_suppressed_count = 0;
            m_motion = {0.0f, 0.0f};
        }

        // move the trigger line, keep the lockout history
        void setTriggerRatio(float ratio)
        {
            if (ratio == m_cfg.trigger_y_ratio)
                return;
            m_cfg.trigger_y_ratio = ratio;
            if (m_frame_h > 0)
                updateTriggerBand();
        }

        // Shift past spray coordinates by median confirmed-track motion so the lockout region moves
        // with previously sprayed plants rather than blocking incoming plants at the trigger line.
        void advanceFrame(const std::vector<TrackedObject> &tracks)
        {
            std::vector<float> vx, vy;
            for (const auto &t : tracks)
            {
                if (t.time_since_update == 0 && t.tracklet_len >= m_cfg.min_tracklet_len)
                {
                    vx.push_back(t.vx);
                    vy.push_back(t.vy);
                }
            }
            if (!vx.empty())
                m_motion = {median(vx), median(vy)};

            const float margin = m_cfg.lockout_radius_px;
            for (auto &ev : m_spray_history)
            {
                ev.x += m_motion.first;
                ev.y += m_motion.second;
            }
            m_spray_history.erase(
                std::remove_if(m_spray_history.begin(), m_spray_history.end(),
                               [&](const SprayEvent &ev)
                               {
                                   return ev.x < -margin || ev.y < -margin ||
                                          ev.x > m_frame_w + margin || ev.y > m_frame_h + margin;
                               }),
                m_spray_history.end());
        }

        std::pair<float, float> egoMotion() const { return m_motion; }

        SprayDecision evaluate(const TrackedObject &obj, int64_t frame_idx)
        {
            if (m_cfg.weed_only && !obj.is_weed)
                return SprayDecision::None;
            if (obj.class_hits < m_cfg.min_class_hits)
                return SprayDecision::None;

            float rx = obj.root.valid ? obj.root.x : (obj.box.x + obj.box.width * 0.5f);
            float ry = obj.root.valid ? obj.root.y : (obj.box.y + obj.box.height);

            if (obj.track_id >= 0 && m_sprayed_track_ids.count(obj.track_id) > 0)
                return SprayDecision::AlreadySprayed;

            cleanHistory(frame_idx);
            for (const auto &past : m_spray_history)
            {
                if (obj.tracklet_len > static_cast<int>(frame_idx - past.frame_index) + 1)
                    continue;
                float dx = rx - past.x;
                float dy = ry - past.y;
                if (std::sqrt(dx * dx + dy * dy) < m_cfg.lockout_radius_px)
                {
                    if (obj.track_id >= 0)
                        m_sprayed_track_ids.insert(obj.track_id);
                    m_duplicate_suppressed_count++;
                    return SprayDecision::SpatiallyLocked;
                }
            }

            const float prev_ry = ry - obj.vy;
            const bool in_band = ry >= m_trigger_y_min && ry <= m_trigger_y_max;
            const bool crossed = (prev_ry - m_trigger_y) * (ry - m_trigger_y) <= 0.0f;
            if (in_band || crossed)
            {
                if (obj.track_id >= 0)
                    m_sprayed_track_ids.insert(obj.track_id);

                SprayEvent ev;
                ev.x = rx;
                ev.y = ry;
                ev.frame_index = frame_idx;
                ev.track_id = obj.track_id;
                m_spray_history.push_back(ev);

                m_total_sprayed_count++;
                if (m_cfg.log_actuation) // the nozzle is chosen later, by sprayer_control
                {
                    std::ostringstream ss;
                    ss << "[spray] cam" << m_cfg.view_idx << " x=" << std::fixed << std::setprecision(1) << ev.x
                       << " y=" << ev.y << " track=" << ev.track_id << " frame=" << ev.frame_index;
                    std::cout << ss.str() << std::endl;
                }
                return SprayDecision::Spray;
            }

            return SprayDecision::None;
        }

        bool isSprayed(int track_id) const
        {
            return (track_id >= 0 && m_sprayed_track_ids.count(track_id) > 0);
        }

        int getTotalSprayedCount() const { return m_total_sprayed_count; }
        int getDuplicateSuppressedCount() const { return m_duplicate_suppressed_count; }

    private:
        void updateTriggerBand()
        {
            m_trigger_y = static_cast<float>(m_frame_h) * m_cfg.trigger_y_ratio;
            m_trigger_y_min = m_trigger_y - (m_cfg.band_height_px * 0.5f);
            m_trigger_y_max = m_trigger_y + (m_cfg.band_height_px * 0.5f);
        }

        static float median(std::vector<float> v)
        {
            const size_t mid = v.size() / 2;
            std::nth_element(v.begin(), v.begin() + mid, v.end());
            return v[mid];
        }

        void cleanHistory(int64_t current_frame)
        {
            m_spray_history.erase(
                std::remove_if(m_spray_history.begin(), m_spray_history.end(),
                               [&](const SprayEvent &ev)
                               {
                                   return (current_frame - ev.frame_index) > m_cfg.lockout_frame_window;
                               }),
                m_spray_history.end());
        }

        Config m_cfg;
        int m_frame_w{0};
        int m_frame_h{0};
        float m_trigger_y{0.0f};
        float m_trigger_y_min{0.0f};
        float m_trigger_y_max{0.0f};
        int m_total_sprayed_count{0};
        int m_duplicate_suppressed_count{0};
        std::pair<float, float> m_motion{0.0f, 0.0f};

        std::unordered_set<int> m_sprayed_track_ids;
        std::vector<SprayEvent> m_spray_history;
    };

} // namespace astro
