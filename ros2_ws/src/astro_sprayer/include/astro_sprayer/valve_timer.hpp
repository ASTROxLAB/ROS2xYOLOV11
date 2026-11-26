/**
 * @file valve_timer.hpp
 * @brief Nozzle choice and valve timing for one tractor, without ROS (unit-tested on its own).
 *
 * A target is a stem point seen at pixel x in camera c at capture time t0. The scheduler
 *   1. picks every nozzle whose image strip contains x (strip = [x_start, x_start + width) of camera c),
 *   2. plans the valve window so the spray covers spray_length_m of ground centred on the stem:
 *        open  = t0 + (d - L/2) / v - latency
 *        close = t0 + (d + L/2) / v - latency
 *      d = ground distance from the trigger line to the nozzle line (camera_to_nozzle_m[c]), v = speed,
 *      L = spray_length_m, latency = camera_latency_s + valve_latency_s,
 *      then clamps the open time to [min_open_s, max_open_s] around the same centre,
 *   3. merges overlapping windows on the same channel, and answers "which channels are open now?".
 * Times are int64 nanoseconds of one clock (the ROS node clock).
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace astro_sprayer
{
    constexpr int kMaxChannels = 24; ///< solenoid controller channels 1..24 (bits 0..23)

    /** One nozzle: the image strip it covers and the valve channel that drives it. */
    struct Nozzle
    {
        int id{0};             ///< nozzle number, 1..24
        int camera_id{0};      ///< camera whose image the strip belongs to
        double x_start_px{0};  ///< left edge of the strip, pixels of the captured image
        double width_px{0};    ///< strip width, pixels
        int channel{0};        ///< solenoid channel 1..24; 0 = not wired (the nozzle never fires)
        bool enabled{true};    ///< false = keep this nozzle closed
    };

    /** Spray timing of one tractor. */
    struct TimingConfig
    {
        std::vector<double> camera_to_nozzle_m; ///< per camera: trigger line -> nozzle line, metres along travel
        double camera_latency_s{0.0};           ///< picture taken -> frame stamped (USB, decode)
        double valve_latency_s{0.03};           ///< command sent -> spray reaches the ground
        double spray_length_m{0.10};            ///< ground length sprayed, centred on the stem
        double min_open_s{0.03};                ///< shortest valve pulse
        double max_open_s{1.0};                 ///< longest valve pulse (slow driving)
        double min_speed_mps{0.05};             ///< below this speed no spray is planned
    };

    /** What happened to one target (a target can map to several nozzles; the best outcome is returned). */
    enum class ScheduleResult
    {
        Scheduled, ///< window planned in the future
        Late,      ///< open time already passed: opened now, part of the spray is missing
        Missed,    ///< close time already passed: nothing sprayed
        NoNozzle,  ///< x is outside every nozzle strip of that camera
        NoChannel, ///< nozzles found, but all are disabled or not wired
        TooSlow,   ///< speed below min_speed_mps (or not a number)
        BadCamera  ///< camera id without a camera_to_nozzle_m entry
    };

    const char *toString(ScheduleResult r);

    /** A valve open window on one channel. */
    struct Window
    {
        int64_t open_ns{0};
        int64_t close_ns{0};
    };

    /** Checks a nozzle layout. @return empty when valid, else a sentence naming the first problem. */
    std::string validateNozzles(const std::vector<Nozzle> &nozzles, int num_cameras, double image_width_px);

    /** Checks timing settings. @return empty when valid, else a sentence naming the first problem. */
    std::string validateTiming(const TimingConfig &t, int num_cameras);

    class SprayScheduler
    {
    public:
        /** Replaces the nozzle layout. @return error text (layout unchanged) or empty (accepted, pending windows dropped). */
        std::string setNozzles(std::vector<Nozzle> nozzles, int num_cameras, double image_width_px);

        /** Replaces the timing settings. @return error text (unchanged) or empty (accepted). */
        std::string setTiming(TimingConfig timing, int num_cameras);

        const std::vector<Nozzle> &nozzles() const { return nozzles_; }
        const TimingConfig &timing() const { return timing_; }

        /** Nozzles whose strip in this camera contains x (enabled or not). */
        std::vector<const Nozzle *> nozzlesAt(int camera_id, double x_px) const;

        /**
         * Plans the valve windows of one target.
         * @param channels_out if not null, receives the channels that got a window
         */
        ScheduleResult schedule(int camera_id, double x_px, int64_t capture_ns, double speed_mps, int64_t now_ns,
                                std::vector<int> *channels_out = nullptr);

        /** Channels open at now_ns as a bit mask (bit k = channel k + 1); forgets windows that have closed. */
        uint32_t maskAt(int64_t now_ns);

        /** Drops every planned window (all valves closed from now on). */
        void clear();

        /** Number of planned windows not yet closed. */
        std::size_t pendingWindows() const;

    private:
        void addWindow(int channel, Window w);

        std::vector<Nozzle> nozzles_;
        TimingConfig timing_;
        std::vector<std::vector<Window>> windows_ = std::vector<std::vector<Window>>(kMaxChannels);
    };

} // namespace astro_sprayer
