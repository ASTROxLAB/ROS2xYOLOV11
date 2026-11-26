// Unit tests of the nozzle choice and valve timing (no ROS).
#include <gtest/gtest.h>

#include "astro_sprayer/valve_timer.hpp"

#include <cmath>
#include <limits>

using namespace astro_sprayer;

namespace
{
    constexpr int64_t S = 1000000000LL; // one second in ns

    int64_t ns(double s) { return static_cast<int64_t>(std::llround(s * 1e9)); }

    // RUA layout: 3 strips per camera, channels 1..6.
    std::vector<Nozzle> ruaLayout()
    {
        return {{1, 0, 0.0, 426.7, 1, true},   {2, 0, 426.7, 426.6, 2, true}, {3, 0, 853.3, 426.7, 3, true},
                {4, 1, 0.0, 426.7, 4, true},   {5, 1, 426.7, 426.6, 5, true}, {6, 1, 853.3, 426.7, 6, true}};
    }

    TimingConfig timing()
    {
        TimingConfig t;
        t.camera_to_nozzle_m = {0.60, 0.60};
        t.camera_latency_s = 0.0;
        t.valve_latency_s = 0.03;
        t.spray_length_m = 0.10;
        t.min_open_s = 0.03;
        t.max_open_s = 1.0;
        t.min_speed_mps = 0.05;
        return t;
    }

    SprayScheduler ready()
    {
        SprayScheduler s;
        EXPECT_EQ(s.setTiming(timing(), 2), "");
        EXPECT_EQ(s.setNozzles(ruaLayout(), 2, 1280.0), "");
        return s;
    }

    uint32_t bit(int channel) { return 1u << (channel - 1); }
} // namespace

TEST(NozzleLookup, StripEdges)
{
    auto s = ready();
    ASSERT_EQ(s.nozzlesAt(0, 0.0).size(), 1u);
    EXPECT_EQ(s.nozzlesAt(0, 0.0)[0]->id, 1);
    EXPECT_EQ(s.nozzlesAt(0, 426.6)[0]->id, 1);
    EXPECT_EQ(s.nozzlesAt(0, 426.7)[0]->id, 2); // strip = [start, start + width)
    EXPECT_EQ(s.nozzlesAt(0, 1279.9)[0]->id, 3);
    EXPECT_TRUE(s.nozzlesAt(0, 1280.0).empty());
    EXPECT_TRUE(s.nozzlesAt(0, -1.0).empty());
    EXPECT_EQ(s.nozzlesAt(1, 500.0)[0]->id, 5); // same x, other camera
}

TEST(Timing, WindowCentredOnStem)
{
    // d 0.6 m, L 0.1 m, v 0.5 m/s, latency 0.03 s: open 0.55/0.5 - 0.03 = 1.07 s, close 0.65/0.5 - 0.03 = 1.27 s
    auto s = ready();
    std::vector<int> ch;
    EXPECT_EQ(s.schedule(0, 500.0, 0, 0.5, 0, &ch), ScheduleResult::Scheduled);
    ASSERT_EQ(ch, std::vector<int>{2});
    EXPECT_EQ(s.maskAt(ns(1.06)), 0u);
    EXPECT_EQ(s.maskAt(ns(1.08)), bit(2));
    EXPECT_EQ(s.maskAt(ns(1.26)), bit(2));
    EXPECT_EQ(s.maskAt(ns(1.27)), 0u); // close time is exclusive
    EXPECT_EQ(s.pendingWindows(), 0u);
}

TEST(Timing, CaptureTimeIsTheReference)
{
    auto s = ready();
    const int64_t capture = 100 * S;
    EXPECT_EQ(s.schedule(1, 1000.0, capture, 0.5, capture + ns(0.2), nullptr), ScheduleResult::Scheduled);
    EXPECT_EQ(s.maskAt(capture + ns(1.10)), bit(6));
}

TEST(Timing, LateOpensNow)
{
    auto s = ready();
    EXPECT_EQ(s.schedule(0, 10.0, 0, 0.5, ns(1.10), nullptr), ScheduleResult::Late);
    EXPECT_EQ(s.maskAt(ns(1.10)), bit(1));
    EXPECT_EQ(s.maskAt(ns(1.27)), 0u);
}

TEST(Timing, MissedPlansNothing)
{
    auto s = ready();
    EXPECT_EQ(s.schedule(0, 10.0, 0, 0.5, ns(1.30), nullptr), ScheduleResult::Missed);
    EXPECT_EQ(s.pendingWindows(), 0u);
}

TEST(Timing, ShortPulseIsStretchedToMinOpen)
{
    // v 4 m/s: 0.1 m takes 0.025 s < min 0.03 s -> 0.03 s around mid = 0.6/4 - 0.03 = 0.12 s
    auto s = ready();
    EXPECT_EQ(s.schedule(0, 10.0, 0, 4.0, 0, nullptr), ScheduleResult::Scheduled);
    EXPECT_EQ(s.maskAt(ns(0.104)), 0u);
    EXPECT_EQ(s.maskAt(ns(0.106)), bit(1));
    EXPECT_EQ(s.maskAt(ns(0.134)), bit(1));
    EXPECT_EQ(s.maskAt(ns(0.136)), 0u);
}

TEST(Timing, LongPulseIsCutToMaxOpen)
{
    // v 0.06 m/s: 0.1 m takes 1.67 s > max 1.0 s -> 1.0 s around mid = 0.6/0.06 - 0.03 = 9.97 s
    auto s = ready();
    EXPECT_EQ(s.schedule(0, 10.0, 0, 0.06, 0, nullptr), ScheduleResult::Scheduled);
    EXPECT_EQ(s.maskAt(ns(9.46)), 0u);
    EXPECT_EQ(s.maskAt(ns(9.48)), bit(1));
    EXPECT_EQ(s.maskAt(ns(10.46)), bit(1));
    EXPECT_EQ(s.maskAt(ns(10.48)), 0u);
}

TEST(Timing, TooSlowOrNoSpeed)
{
    auto s = ready();
    EXPECT_EQ(s.schedule(0, 10.0, 0, 0.01, 0, nullptr), ScheduleResult::TooSlow);
    EXPECT_EQ(s.schedule(0, 10.0, 0, std::numeric_limits<double>::quiet_NaN(), 0, nullptr), ScheduleResult::TooSlow);
    EXPECT_EQ(s.pendingWindows(), 0u);
}

TEST(Schedule, OutsideStripsAndBadCamera)
{
    auto s = ready();
    EXPECT_EQ(s.schedule(0, 1300.0, 0, 0.5, 0, nullptr), ScheduleResult::NoNozzle);
    EXPECT_EQ(s.schedule(2, 100.0, 0, 0.5, 0, nullptr), ScheduleResult::BadCamera);
}

TEST(Schedule, DisabledOrUnwiredNozzleNeverFires)
{
    SprayScheduler s;
    ASSERT_EQ(s.setTiming(timing(), 2), "");
    auto layout = ruaLayout();
    layout[0].enabled = false; // nozzle 1 off
    layout[1].channel = 0;     // nozzle 2 not wired
    ASSERT_EQ(s.setNozzles(layout, 2, 1280.0), "");
    EXPECT_EQ(s.schedule(0, 10.0, 0, 0.5, 0, nullptr), ScheduleResult::NoChannel);
    EXPECT_EQ(s.schedule(0, 500.0, 0, 0.5, 0, nullptr), ScheduleResult::NoChannel);
    EXPECT_EQ(s.schedule(0, 900.0, 0, 0.5, 0, nullptr), ScheduleResult::Scheduled);
}

TEST(Schedule, OverlappingWindowsMerge)
{
    // Two weeds 0.05 s apart under the same nozzle: one continuous spray from the first open to the last close.
    auto s = ready();
    EXPECT_EQ(s.schedule(0, 10.0, 0, 0.5, 0, nullptr), ScheduleResult::Scheduled);
    EXPECT_EQ(s.schedule(0, 20.0, ns(0.05), 0.5, 0, nullptr), ScheduleResult::Scheduled);
    EXPECT_EQ(s.pendingWindows(), 1u);
    EXPECT_EQ(s.maskAt(ns(1.20)), bit(1));
    EXPECT_EQ(s.maskAt(ns(1.31)), bit(1));
    EXPECT_EQ(s.maskAt(ns(1.33)), 0u);
}

TEST(Schedule, OverlappingStripsFireBothNozzles)
{
    SprayScheduler s;
    ASSERT_EQ(s.setTiming(timing(), 2), "");
    std::vector<Nozzle> layout = {{1, 0, 0.0, 700.0, 1, true}, {2, 0, 600.0, 680.0, 24, true}};
    ASSERT_EQ(s.setNozzles(layout, 2, 1280.0), "");
    std::vector<int> ch;
    EXPECT_EQ(s.schedule(0, 650.0, 0, 0.5, 0, &ch), ScheduleResult::Scheduled);
    EXPECT_EQ(ch.size(), 2u);
    EXPECT_EQ(s.maskAt(ns(1.1)), bit(1) | bit(24)); // channel 24 = bit 23
}

TEST(Schedule, ClearClosesEverything)
{
    auto s = ready();
    s.schedule(0, 10.0, 0, 0.5, 0, nullptr);
    s.schedule(1, 10.0, 0, 0.5, 0, nullptr);
    s.clear();
    EXPECT_EQ(s.pendingWindows(), 0u);
    EXPECT_EQ(s.maskAt(ns(1.1)), 0u);
}

TEST(Validation, BadLayoutsAreRejectedAndOldLayoutKept)
{
    auto s = ready();
    auto dup_id = ruaLayout();
    dup_id[1].id = 1;
    EXPECT_NE(s.setNozzles(dup_id, 2, 1280.0), "");
    auto bad_channel = ruaLayout();
    bad_channel[0].channel = 25;
    EXPECT_NE(s.setNozzles(bad_channel, 2, 1280.0), "");
    auto dup_channel = ruaLayout();
    dup_channel[1].channel = 1;
    EXPECT_NE(s.setNozzles(dup_channel, 2, 1280.0), "");
    auto outside = ruaLayout();
    outside[2].width_px = 500.0; // 853.3 + 500 > 1280
    EXPECT_NE(s.setNozzles(outside, 2, 1280.0), "");
    auto bad_cam = ruaLayout();
    bad_cam[0].camera_id = 2;
    EXPECT_NE(s.setNozzles(bad_cam, 2, 1280.0), "");
    EXPECT_NE(s.setNozzles({}, 2, 1280.0), "");
    EXPECT_EQ(s.nozzles().size(), 6u); // still the good layout
    EXPECT_EQ(s.schedule(0, 500.0, 0, 0.5, 0, nullptr), ScheduleResult::Scheduled);
}

TEST(Validation, BadTimingIsRejected)
{
    TimingConfig t = timing();
    EXPECT_EQ(validateTiming(t, 2), "");
    t.camera_to_nozzle_m = {0.6};
    EXPECT_NE(validateTiming(t, 2), ""); // one value per camera
    t = timing();
    t.camera_to_nozzle_m = {0.04, 0.6};
    EXPECT_NE(validateTiming(t, 2), ""); // shorter than half the spray length
    t = timing();
    t.max_open_s = 0.01;
    EXPECT_NE(validateTiming(t, 2), "");
    t = timing();
    t.valve_latency_s = -0.1;
    EXPECT_NE(validateTiming(t, 2), "");
}
