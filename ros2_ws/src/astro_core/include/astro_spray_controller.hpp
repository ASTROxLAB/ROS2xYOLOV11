/**
 * @file astro_spray_controller.hpp
 * @brief High-Precision One-Time Spray Actuator & Spatial Deduplication Engine.
 *
 * Solves the problem of ByteTrack ID switches (e.g. jumping from ID 1 to 1000)
 * causing multiple spray actuations on the same crop/weed plant.
 *
 * Guarantees that each physical crop root is sprayed EXACTLY ONCE:
 *   1. Virtual Spray Line: Gates actuation to a calibrated physical line.
 *   2. Spatial Lockout (Euclidean radius): Suppresses duplicate sprays even if
 *      the track ID changes or drops.
 *   3. Audited True Count: Reports the actual number of unique plants sprayed.
 */

#pragma once

#include "astro_types.hpp"
#include <unordered_set>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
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
            bool weed_only{false};          ///< If true, only spray weeds (class 2, 3)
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
        }

        SprayDecision evaluate(const TrackedObject &obj, int64_t frame_idx)
        {
            if (m_cfg.weed_only && (obj.class_id != 2 && obj.class_id != 3))
            {
                return SprayDecision::None;
            }

            // Priority: use the dedicated root keypoint head; fallback to bottom-center of bounding box
            float rx = obj.root.valid ? obj.root.x : (obj.box.x + obj.box.width * 0.5f);
            float ry = obj.root.valid ? obj.root.y : (obj.box.y + obj.box.height);

            // 1. Check if this track_id was already sprayed
            if (obj.track_id >= 0 && m_sprayed_track_ids.count(obj.track_id) > 0)
            {
                return SprayDecision::AlreadySprayed;
            }

            // 2. Spatial Lockout (Prevents double-spray when ID switches / jumps to 1000):
            cleanHistory(frame_idx);
            for (const auto &past : m_spray_history)
            {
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

            // 3. Trigger Line Check: Is the root crossing the virtual spray line?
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

        void drawSprayMarker(cv::Mat &frame, const TrackedObject &obj, SprayDecision decision) const
        {
            if (!obj.root.valid)
                return;

            cv::Point pt(static_cast<int>(std::round(obj.root.x)), static_cast<int>(std::round(obj.root.y)));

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

        std::unordered_set<int> m_sprayed_track_ids;
        std::vector<SprayEvent> m_spray_history;
    };

} // namespace astro
