// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_SPRAY_CONTROLLER.HPP — PRECISION SPATIAL LOCKOUT CONTROLLER ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Gates nozzle actuation via virtual trigger line (y = 0.65) and 2D
//           Euclidean spatial lockout radius (R = 75px) around stem-root points.
//           Past spray points are moved with the estimated camera ego-motion (median
//           image velocity of tracked static plants, cf. camera-motion compensation in
//           BoT-SORT, Aharon et al. 2022), so the lockout follows the sprayed plant
//           instead of blocking the image region where new weeds arrive.
//  Goal   : One spray per weed, no duplicates across re-IDs, no missed neighbours.
// ─────────────────────────────────────────────────────────────────────────────

#pragma once

#include "astro_types.hpp"
#include <unordered_set>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <utility>
#include <iomanip>
#include <opencv2/imgproc.hpp>

namespace astro
{

    enum class SprayDecision
    {
        None = 0,       ///< Outside trigger zone or not a target
        Spray = 1,      ///< Qualified for spraying! Actuate once!
        AlreadySprayed, ///< Track ID was already sprayed
        SpatiallyLocked ///< Different ID, but physically the same plant (prevents respray)
    };

    struct SprayEvent
    {
        float x{0.0f};
        float y{0.0f};
        int64_t frame_index{0};
        int track_id{-1};
        int class_id{-1};
    };

    class PrecisionSprayController
    {
    public:
        struct Config
        {
            float trigger_y_ratio{0.65f};   ///< Virtual spray line (0.65 = 65% down image height)
            float band_height_px{45.0f};    ///< Thickness of the trigger band (+/- px)
            float lockout_radius_px{75.0f}; ///< Spatial suppression radius (prevents duplicate sprays)
            int lockout_frame_window{90};   ///< Memory window (~3.0 sec at 30 FPS)
            bool weed_only{true};           ///< Only spray detections flagged as weeds (crops are protected)
            int min_tracklet_len{3};        ///< Tracks seen this many frames drive the ego-motion estimate
        };

        PrecisionSprayController() = default;
        explicit PrecisionSprayController(const Config &cfg)
            : m_cfg(cfg) {}

        void init(int frame_width, int frame_height)
        {
            m_frame_w = frame_width;
            m_frame_h = frame_height;
            m_trigger_y = static_cast<float>(frame_height) * m_cfg.trigger_y_ratio;
            m_trigger_y_min = m_trigger_y - (m_cfg.band_height_px * 0.5f);
            m_trigger_y_max = m_trigger_y + (m_cfg.band_height_px * 0.5f);
            m_sprayed_track_ids.clear();
            m_spray_history.clear();
            m_total_sprayed_count = 0;
            m_duplicate_suppressed_count = 0;
            m_motion = {0.0f, 0.0f};
        }

        /**
         * @brief Call once per frame with all active tracks, before evaluate().
         * Estimates the camera ego-motion as the median velocity of confirmed tracks updated this
         * frame (plants do not move; their image motion is the vehicle's) and shifts every past
         * spray point by it. Without this the lockout stays at fixed image coordinates on the trigger
         * line and suppresses every new weed arriving there within the lockout window.
         */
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
                m_motion = {median(vx), median(vy)}; // otherwise coast on the last estimate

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
            {
                return SprayDecision::None;
            }

            // Priority: use the dedicated root keypoint head; fallback to bottom-center of bounding box
            float rx = obj.root.valid ? obj.root.x : (obj.box.x + obj.box.width * 0.5f);
            float ry = obj.root.valid ? obj.root.y : (obj.box.y + obj.box.height);

            // 🔍 Check if this track_id was already sprayed
            if (obj.track_id >= 0 && m_sprayed_track_ids.count(obj.track_id) > 0)
            {
                return SprayDecision::AlreadySprayed;
            }

            // 🛡️ Spatial Lockout (same physical plant under a new track ID; history points have been
            //    moved with the ego-motion in advanceFrame(), so they sit on the sprayed plant):
            cleanHistory(frame_idx);
            for (const auto &past : m_spray_history)
            {
                // A re-ID of the sprayed plant is born after the spray; a track already alive before
                // it is a different (neighbouring) weed and must not be locked out.
                if (obj.tracklet_len > static_cast<int>(frame_idx - past.frame_index) + 1)
                    continue;
                float dx = rx - past.x;
                float dy = ry - past.y;
                float dist = std::sqrt(dx * dx + dy * dy);
                if (dist < m_cfg.lockout_radius_px)
                {
                    // Match found: Same physical plant under a different track ID!
                    if (obj.track_id >= 0)
                    {
                        m_sprayed_track_ids.insert(obj.track_id);
                    }
                    m_duplicate_suppressed_count++;
                    return SprayDecision::SpatiallyLocked;
                }
            }

            // 📏 Trigger Line Check: Is the root crossing the virtual spray line?
            if (ry >= m_trigger_y_min && ry <= m_trigger_y_max)
            {
                // QUALIFIED FOR EXACTLY ONE SPRAY!
                if (obj.track_id >= 0)
                {
                    m_sprayed_track_ids.insert(obj.track_id);
                }

                SprayEvent ev;
                ev.x = rx;
                ev.y = ry;
                ev.frame_index = frame_idx;
                ev.track_id = obj.track_id;
                ev.class_id = obj.class_id;
                m_spray_history.push_back(ev);

                m_total_sprayed_count++;
                actuateNozzle(ev);
                return SprayDecision::Spray;
            }

            return SprayDecision::None;
        }

        bool isSprayed(int track_id) const
        {
            return (track_id >= 0 && m_sprayed_track_ids.count(track_id) > 0);
        }

        void actuateNozzle(const SprayEvent &ev)
        {
            // Hardware hook (can trigger GPIO pin, CAN frame, or serial packet)
        }

        int getTotalSprayedCount() const { return m_total_sprayed_count; }
        int getDuplicateSuppressedCount() const { return m_duplicate_suppressed_count; }

        /** Spray feedback at the root (box bottom-centre without one), same drawing as Python
         *  ASTROxTRACKER.PrecisionSprayController.draw_spray_marker. */
        void drawSprayMarker(cv::Mat &frame, const TrackedObject &obj, SprayDecision decision) const
        {
            cv::Point pt(static_cast<int>(std::round(obj.root.valid ? obj.root.x : obj.box.x + obj.box.width * 0.5f)),
                         static_cast<int>(std::round(obj.root.valid ? obj.root.y : obj.box.y + obj.box.height)));

            if (decision == SprayDecision::Spray)
            {
                // High-visibility Flashing Double Ring for current actuation moment
                cv::circle(frame, pt, 20, cv::Scalar(0, 255, 255), 3, cv::LINE_AA); // Yellow outer
                cv::circle(frame, pt, 12, cv::Scalar(255, 255, 0), 2, cv::LINE_AA); // Cyan inner
                cv::putText(frame, "SPRAY ACTUATED!", cv::Point(pt.x + 22, pt.y + 5),
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
            }
            else if (decision == SprayDecision::AlreadySprayed || decision == SprayDecision::SpatiallyLocked || isSprayed(obj.track_id))
            {
                // Cyan target reticle: already sprayed, locked out from duplicate spray
                cv::circle(frame, pt, 14, cv::Scalar(255, 255, 0), 2, cv::LINE_AA);
                cv::putText(frame, "SPRAYED [OK]", cv::Point(pt.x + 16, pt.y + 4),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
            }
        }

        void drawHUD(cv::Mat &frame) const
        {
            int y_line = static_cast<int>(m_trigger_y);
            // Draw Virtual Spray Trigger Line (Orange/Amber)
            cv::line(frame, cv::Point(0, y_line), cv::Point(frame.cols, y_line),
                     cv::Scalar(0, 165, 255), 2, cv::LINE_AA);

            // Draw HUD Banner for the Spray Line
            std::string text = "VIRTUAL SPRAY LINE | SPRAYED (1X): " + std::to_string(m_total_sprayed_count) +
                               " | DUPLICATES BLOCKED: " + std::to_string(m_duplicate_suppressed_count);
            cv::putText(frame, text, cv::Point(30, std::max(35, y_line - 10)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.60, cv::Scalar(0, 165, 255), 2, cv::LINE_AA);
        }

    private:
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
        std::pair<float, float> m_motion{0.0f, 0.0f}; ///< px / frame (ego-motion estimate)

        std::unordered_set<int> m_sprayed_track_ids;
        std::vector<SprayEvent> m_spray_history;
    };

} // namespace astro
