// Nozzle choice and valve timing, no ROS (tested in test_valves.cpp).
//
// A stem seen at pixel x of camera c at time t0 fires every nozzle whose strip contains x, for
//   open  = t0 + (d - L/2) / v - latency
//   close = t0 + (d + L/2) / v - latency
// with d = camera_to_nozzle_m[c], L = spray_length_m and v = speed, clamped to [min_open_s, max_open_s].
// Windows on the same channel are merged. Times are int64 ns of the ROS clock.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace astro_sprayer
{
    constexpr int kMaxChannels = 24; // valve board channels 1..24 = bits 0..23

    struct Nozzle
    {
        int id{0};            // 1..24
        int camera_id{0};
        double x_start_px{0}; // strip in the captured image
        double width_px{0};
        int channel{0};       // 1..24, 0 = not wired
        bool enabled{true};
    };

    struct TimingConfig
    {
        std::vector<double> camera_to_nozzle_m; // per camera, trigger line to nozzle line
        double camera_latency_s{0.0};           // picture taken -> frame stamped
        double valve_latency_s{0.03};           // command sent -> spray on the ground
        double spray_length_m{0.10};            // ground length sprayed around the stem
        double min_open_s{0.03};
        double max_open_s{1.0};
        double min_speed_mps{0.05};             // slower than this: no spray
    };

    // result for one target (the best one when it hits several nozzles)
    enum class ScheduleResult
    {
        Scheduled,
        Late,      // opened now, part of the spray is missing
        Missed,    // too late, nothing sprayed
        NoNozzle,  // x is outside every strip
        NoChannel, // nozzles disabled or not wired
        TooSlow,
        BadCamera
    };

    const char *toString(ScheduleResult r);

    struct Window
    {
        int64_t open_ns{0};
        int64_t close_ns{0};
    };

    // both return "" when ok, otherwise the first problem found
    std::string validateNozzles(const std::vector<Nozzle> &nozzles, int num_cameras, double image_width_px);
    std::string validateTiming(const TimingConfig &t, int num_cameras);

    class SprayScheduler
    {
    public:
        // a rejected layout or timing leaves the old one in place
        std::string setNozzles(std::vector<Nozzle> nozzles, int num_cameras, double image_width_px);
        std::string setTiming(TimingConfig timing, int num_cameras);

        const std::vector<Nozzle> &nozzles() const { return nozzles_; }
        const TimingConfig &timing() const { return timing_; }

        std::vector<const Nozzle *> nozzlesAt(int camera_id, double x_px) const;

        ScheduleResult schedule(int camera_id, double x_px, int64_t capture_ns, double speed_mps, int64_t now_ns,
                                std::vector<int> *channels_out = nullptr);

        // channels open at now_ns (bit k = channel k + 1), drops closed windows
        uint32_t maskAt(int64_t now_ns);

        void clear();
        std::size_t pendingWindows() const;

    private:
        void addWindow(int channel, Window w);

        std::vector<Nozzle> nozzles_;
        TimingConfig timing_;
        std::vector<std::vector<Window>> windows_ = std::vector<std::vector<Window>>(kMaxChannels);
    };

} // namespace astro_sprayer
