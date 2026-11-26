#include "astro_sprayer/valve_timer.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>

namespace astro_sprayer
{
    const char *toString(ScheduleResult r)
    {
        switch (r)
        {
        case ScheduleResult::Scheduled: return "scheduled";
        case ScheduleResult::Late: return "late";
        case ScheduleResult::Missed: return "missed";
        case ScheduleResult::NoNozzle: return "no_nozzle";
        case ScheduleResult::NoChannel: return "no_channel";
        case ScheduleResult::TooSlow: return "too_slow";
        case ScheduleResult::BadCamera: return "bad_camera";
        }
        return "unknown";
    }

    std::string validateNozzles(const std::vector<Nozzle> &nozzles, int num_cameras, double image_width_px)
    {
        if (nozzles.empty())
            return "no nozzles configured";
        if (nozzles.size() > static_cast<std::size_t>(kMaxChannels))
            return "more than 24 nozzles";
        std::set<int> ids, channels;
        for (const auto &n : nozzles)
        {
            std::ostringstream who;
            who << "nozzle " << n.id << ": ";
            if (n.id < 1 || n.id > kMaxChannels)
                return who.str() + "id must be 1..24";
            if (!ids.insert(n.id).second)
                return who.str() + "id used twice";
            if (n.camera_id < 0 || n.camera_id >= num_cameras)
                return who.str() + "camera_id must be 0.." + std::to_string(num_cameras - 1);
            if (!std::isfinite(n.x_start_px) || !std::isfinite(n.width_px) || n.width_px <= 0.0)
                return who.str() + "width must be > 0";
            if (n.x_start_px < 0.0 || n.x_start_px + n.width_px > image_width_px + 0.5)
                return who.str() + "strip leaves the image (0.." + std::to_string(static_cast<int>(image_width_px)) + " px)";
            if (n.channel < 0 || n.channel > kMaxChannels)
                return who.str() + "channel must be 1..24 (0 = not wired)";
            if (n.channel > 0 && !channels.insert(n.channel).second)
                return who.str() + "channel " + std::to_string(n.channel) + " is used by two nozzles";
        }
        return "";
    }

    std::string validateTiming(const TimingConfig &t, int num_cameras)
    {
        if (static_cast<int>(t.camera_to_nozzle_m.size()) != num_cameras)
            return "camera_to_nozzle_m needs one value per camera (" + std::to_string(num_cameras) + ")";
        for (double d : t.camera_to_nozzle_m)
        {
            if (!std::isfinite(d) || d <= 0.0 || d > 10.0)
                return "camera_to_nozzle_m values must be in (0, 10] m";
            if (d <= t.spray_length_m / 2.0)
                return "camera_to_nozzle_m must be longer than half of spray_length_m";
        }
        if (!(t.camera_latency_s >= 0.0 && t.camera_latency_s < 1.0))
            return "camera_latency_s must be in [0, 1) s";
        if (!(t.valve_latency_s >= 0.0 && t.valve_latency_s < 1.0))
            return "valve_latency_s must be in [0, 1) s";
        if (!(t.spray_length_m > 0.0 && t.spray_length_m <= 2.0))
            return "spray_length_m must be in (0, 2] m";
        if (!(t.min_open_s > 0.0 && t.min_open_s <= t.max_open_s && t.max_open_s <= 10.0))
            return "need 0 < min_open_s <= max_open_s <= 10 s";
        if (!(t.min_speed_mps > 0.0 && t.min_speed_mps < 5.0))
            return "min_speed_mps must be in (0, 5) m/s";
        return "";
    }

    std::string SprayScheduler::setNozzles(std::vector<Nozzle> nozzles, int num_cameras, double image_width_px)
    {
        std::string err = validateNozzles(nozzles, num_cameras, image_width_px);
        if (!err.empty())
            return err;
        nozzles_ = std::move(nozzles);
        clear(); // windows of the old layout may sit on channels that changed meaning
        return "";
    }

    std::string SprayScheduler::setTiming(TimingConfig timing, int num_cameras)
    {
        std::string err = validateTiming(timing, num_cameras);
        if (!err.empty())
            return err;
        timing_ = std::move(timing);
        return "";
    }

    std::vector<const Nozzle *> SprayScheduler::nozzlesAt(int camera_id, double x_px) const
    {
        std::vector<const Nozzle *> out;
        for (const auto &n : nozzles_)
            if (n.camera_id == camera_id && x_px >= n.x_start_px && x_px < n.x_start_px + n.width_px)
                out.push_back(&n);
        return out;
    }

    ScheduleResult SprayScheduler::schedule(int camera_id, double x_px, int64_t capture_ns, double speed_mps,
                                            int64_t now_ns, std::vector<int> *channels_out)
    {
        if (channels_out)
            channels_out->clear();
        if (camera_id < 0 || camera_id >= static_cast<int>(timing_.camera_to_nozzle_m.size()))
            return ScheduleResult::BadCamera;
        const auto hits = nozzlesAt(camera_id, x_px);
        if (hits.empty())
            return ScheduleResult::NoNozzle;
        std::vector<int> channels;
        for (const auto *n : hits)
            if (n->enabled && n->channel > 0)
                channels.push_back(n->channel);
        if (channels.empty())
            return ScheduleResult::NoChannel;
        if (!std::isfinite(speed_mps) || speed_mps < timing_.min_speed_mps)
            return ScheduleResult::TooSlow;

        const double d = timing_.camera_to_nozzle_m[camera_id];
        const double half = timing_.spray_length_m / 2.0;
        const double latency = timing_.camera_latency_s + timing_.valve_latency_s;
        double t_open = (d - half) / speed_mps - latency; // seconds after capture
        double t_close = (d + half) / speed_mps - latency;
        const double mid = 0.5 * (t_open + t_close);
        const double dur = std::clamp(t_close - t_open, timing_.min_open_s, timing_.max_open_s);
        t_open = mid - dur / 2.0;
        t_close = mid + dur / 2.0;

        Window w{capture_ns + static_cast<int64_t>(std::llround(t_open * 1e9)),
                 capture_ns + static_cast<int64_t>(std::llround(t_close * 1e9))};
        if (w.close_ns <= now_ns)
            return ScheduleResult::Missed;
        ScheduleResult result = ScheduleResult::Scheduled;
        if (w.open_ns < now_ns)
        {
            w.open_ns = now_ns;
            result = ScheduleResult::Late;
        }
        for (int ch : channels)
            addWindow(ch, w);
        if (channels_out)
            *channels_out = std::move(channels);
        return result;
    }

    void SprayScheduler::addWindow(int channel, Window w)
    {
        auto &list = windows_[static_cast<std::size_t>(channel - 1)];
        // Merge every window that overlaps or touches w, keep the list sorted by open time.
        auto it = list.begin();
        while (it != list.end())
        {
            if (it->open_ns <= w.close_ns && w.open_ns <= it->close_ns)
            {
                w.open_ns = std::min(w.open_ns, it->open_ns);
                w.close_ns = std::max(w.close_ns, it->close_ns);
                it = list.erase(it);
            }
            else
                ++it;
        }
        list.insert(std::upper_bound(list.begin(), list.end(), w,
                                     [](const Window &a, const Window &b) { return a.open_ns < b.open_ns; }),
                    w);
    }

    uint32_t SprayScheduler::maskAt(int64_t now_ns)
    {
        uint32_t mask = 0;
        for (int k = 0; k < kMaxChannels; ++k)
        {
            auto &list = windows_[static_cast<std::size_t>(k)];
            list.erase(std::remove_if(list.begin(), list.end(), [&](const Window &w) { return w.close_ns <= now_ns; }),
                       list.end());
            for (const auto &w : list)
                if (w.open_ns <= now_ns && now_ns < w.close_ns)
                {
                    mask |= (1u << k);
                    break;
                }
        }
        return mask;
    }

    void SprayScheduler::clear()
    {
        for (auto &list : windows_)
            list.clear();
    }

    std::size_t SprayScheduler::pendingWindows() const
    {
        std::size_t n = 0;
        for (const auto &list : windows_)
            n += list.size();
        return n;
    }

} // namespace astro_sprayer
