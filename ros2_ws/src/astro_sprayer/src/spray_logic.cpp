/**
 * @file spray_logic.cpp
 * @brief Spray decision node: vision targets and Spraying App commands in, valve and boom commands out.
 *
 * Topics (interface v0.2, README.md):
 *   in   /sprayer/targets              sprayer_msgs/SprayTargetArray    vision, every frame (also the vision heartbeat)
 *   in   /sprayer/enable               std_msgs/Bool                    app; subscribed Volatile on purpose, so a
 *                                                                       restarted node waits for a fresh "on"
 *   in   /sprayer/boom/command         std_msgs/UInt8                   app; 0 STOP, 1 RAISE, 2 LOWER (momentary)
 *   in   /sprayer/target_mode          std_msgs/UInt8                   app; 0 WEED, 1 CROP (Transient Local)
 *   in   /sprayer/config/solenoid_map  sprayer_msgs/SolenoidMap         app (Transient Local)
 *   in   /sprayer/config/nozzle_zones  sprayer_msgs/NozzleZoneArray     app (Transient Local)
 *   in   /sprayer/config/trigger_lines sprayer_msgs/TriggerLineArray    app (Transient Local), sets camera_to_nozzle_m
 *   in   /sprayer/record/enable        std_msgs/Bool                    app
 *   in   /sprayer/test_nozzle          std_msgs/UInt8                   app; nozzle id: open it for test_open_s
 *                                                                       (only while spraying is OFF, board OK, no e-stop)
 *   in   /sprayer/speed                std_msgs/Float32                 speed sensor, m/s (speed_source: topic)
 *   in   /sprayer/hw/status            sprayer_msgs/HardwareStatus      hardware bridge
 *   out  /sprayer/hw/valve_cmd         sprayer_msgs/ValveCommand        hardware bridge, on change + heartbeat_hz
 *   out  /sprayer/hw/boom_cmd          sprayer_msgs/BoomCommand         hardware bridge
 *   out  /sprayer/enable_state         std_msgs/Bool                    true = valves may open now (Transient Local)
 *   out  /sprayer/status_text          std_msgs/String                  "Spraying" / "Off" / "Blocked: ..." (Transient Local)
 *   out  /sprayer/boom/state           std_msgs/UInt8                   HardwareStatus.BOOM_* (Transient Local)
 *   out  /sprayer/solenoid/state       std_msgs/UInt32                  channels open, as the board reports them
 *   out  /sprayer/record/data          sprayer_msgs/SprayRecord         record_rate_hz while recording
 *   out  /sprayer/record/status        std_msgs/String                  session folder while recording, else "idle"
 *   out  /diagnostics                  diagnostic_msgs/DiagnosticArray  1 Hz
 *
 * Safety: valves open only while spraying is switched on AND the board answers with no fault and no emergency
 * stop AND the vision stream is fresh AND the speed is known AND (require_boom_lowered) the boom is down.
 * Anything else closes all valves at once and drops the planned sprays. An emergency stop also switches
 * spraying off, so the operator must switch it on again after the release.
 * All callbacks share the node's default (mutually exclusive) callback group, so no locks are needed.
 */

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sprayer_msgs/msg/boom_command.hpp>
#include <sprayer_msgs/msg/hardware_status.hpp>
#include <sprayer_msgs/msg/nozzle_zone_array.hpp>
#include <sprayer_msgs/msg/solenoid_map.hpp>
#include <sprayer_msgs/msg/spray_record.hpp>
#include <sprayer_msgs/msg/spray_target_array.hpp>
#include <sprayer_msgs/msg/trigger_line_array.hpp>
#include <sprayer_msgs/msg/valve_command.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/u_int32.hpp>
#include <std_msgs/msg/u_int8.hpp>

#include "astro_sprayer/valve_timer.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace astro_sprayer
{
    namespace fs = std::filesystem;
    using sprayer_msgs::msg::BoomCommand;
    using sprayer_msgs::msg::HardwareStatus;
    using sprayer_msgs::msg::SprayRecord;

    namespace
    {
        constexpr int64_t kNsPerSec = 1000000000LL;

        int64_t toNs(double seconds) { return static_cast<int64_t>(std::llround(seconds * 1e9)); }

        std::string expandHome(const std::string &p)
        {
            if (!p.empty() && p[0] == '~')
                if (const char *home = std::getenv("HOME"))
                    return std::string(home) + p.substr(1);
            return p;
        }

        std::string channelList(uint32_t mask)
        {
            std::string s;
            for (int k = 0; k < kMaxChannels; ++k)
                if (mask & (1u << k))
                    s += (s.empty() ? "" : " ") + std::to_string(k + 1);
            return s.empty() ? "none" : s;
        }

        std::string localTimeTag()
        {
            const std::time_t t = std::time(nullptr);
            std::tm tm{};
            localtime_r(&t, &tm);
            std::ostringstream ss;
            ss << std::put_time(&tm, "%Y-%m-%d_%H-%M-%S");
            return ss.str();
        }

        /** Model class name matches the target word exactly or as a part ("weed" matches "weed_small_leaf"). */
        bool classMatches(const std::string &class_name, const std::string &target)
        {
            return class_name == target || class_name.find(target) != std::string::npos;
        }

        std::string join(const std::vector<std::string> &parts, const char *sep)
        {
            std::string s;
            for (const auto &p : parts)
                s += (s.empty() ? "" : sep) + p;
            return s;
        }
    } // namespace

    class SprayerControl : public rclcpp::Node
    {
    public:
        explicit SprayerControl(const rclcpp::NodeOptions &options) : Node("sprayer_control", options)
        {
            loadParameters(); // throws: the node refuses to start with a bad tractor profile
            createInterfaces();
            RCLCPP_INFO(get_logger(), "Sprayer ready for '%s': %zu nozzles, %d camera(s), speed %s, target %s. "
                                      "Spraying is OFF until the app switches it on.",
                        tractor_name_.c_str(), scheduler_.nozzles().size(), num_cameras_,
                        speed_source_ == "fixed" ? (std::to_string(speed_mps_) + " m/s (fixed)").c_str() : "from /sprayer/speed",
                        target_mode_ == SprayRecord::TARGET_CROP ? "CROP" : "WEED");
            if (!profile_measured_)
                RCLCPP_WARN(get_logger(), "Tractor profile '%s' is not measured yet (profile_measured: false): "
                                          "camera_to_nozzle_m, latencies and nozzle strips are placeholders, so sprays "
                                          "will land in the wrong place on a real tractor.",
                            tractor_name_.c_str());
        }

        ~SprayerControl() override
        {
            try
            {
                if (valve_pub_)
                    sendValves(0, now().nanoseconds(), true);
                if (boom_pub_ && boom_cmd_active_ != BoomCommand::STOP)
                    sendBoom(BoomCommand::STOP);
            }
            catch (...)
            {
                // context already shut down: the board's own watchdog closes the valves
            }
            stopRecording();
        }

    private:
        // Setup

        void loadParameters()
        {
            tractor_name_ = declare_parameter<std::string>("tractor_name", "unnamed tractor");
            profile_measured_ = declare_parameter<bool>("profile_measured", false);
            num_cameras_ = static_cast<int>(declare_parameter<int64_t>("num_cameras", 2));
            image_width_px_ = declare_parameter<double>("image_width_px", 1280.0);
            if (num_cameras_ < 1 || num_cameras_ > 8)
                throw std::runtime_error("num_cameras must be 1..8");
            if (!(image_width_px_ > 0.0))
                throw std::runtime_error("image_width_px must be > 0");

            const auto ids = declare_parameter<std::vector<int64_t>>("nozzle_ids", std::vector<int64_t>{});
            const auto cams = declare_parameter<std::vector<int64_t>>("nozzle_camera", std::vector<int64_t>{});
            const auto xs = declare_parameter<std::vector<double>>("nozzle_x_start_px", std::vector<double>{});
            const auto ws = declare_parameter<std::vector<double>>("nozzle_width_px", std::vector<double>{});
            const auto chs = declare_parameter<std::vector<int64_t>>("nozzle_channel", std::vector<int64_t>{});
            if (ids.empty() || cams.size() != ids.size() || xs.size() != ids.size() || ws.size() != ids.size() ||
                chs.size() != ids.size())
                throw std::runtime_error("nozzle_ids, nozzle_camera, nozzle_x_start_px, nozzle_width_px and "
                                         "nozzle_channel must be non-empty lists of the same length");
            for (std::size_t i = 0; i < ids.size(); ++i)
                profile_nozzles_.push_back({static_cast<int>(ids[i]), static_cast<int>(cams[i]), xs[i], ws[i],
                                            static_cast<int>(chs[i]), true});

            TimingConfig t;
            t.camera_to_nozzle_m = declare_parameter<std::vector<double>>("camera_to_nozzle_m", std::vector<double>{});
            t.camera_latency_s = declare_parameter<double>("camera_latency_s", 0.0);
            t.valve_latency_s = declare_parameter<double>("valve_latency_s", 0.03);
            t.spray_length_m = declare_parameter<double>("spray_length_m", 0.10);
            t.min_open_s = declare_parameter<double>("min_open_s", 0.03);
            t.max_open_s = declare_parameter<double>("max_open_s", 1.0);
            t.min_speed_mps = declare_parameter<double>("min_speed_mps", 0.05);
            if (auto err = scheduler_.setTiming(t, num_cameras_); !err.empty())
                throw std::runtime_error("timing: " + err);
            if (auto err = scheduler_.setNozzles(profile_nozzles_, num_cameras_, image_width_px_); !err.empty())
                throw std::runtime_error("nozzles: " + err);

            speed_source_ = declare_parameter<std::string>("speed_source", "fixed");
            speed_mps_ = declare_parameter<double>("speed_mps", 0.5);
            speed_timeout_s_ = declare_parameter<double>("speed_timeout_s", 1.0);
            if (speed_source_ != "fixed" && speed_source_ != "topic")
                throw std::runtime_error("speed_source must be 'fixed' or 'topic'");
            if (speed_source_ == "fixed" && !(speed_mps_ >= t.min_speed_mps && speed_mps_ < 5.0))
                throw std::runtime_error("speed_mps must be in [min_speed_mps, 5) m/s");

            require_boom_lowered_ = declare_parameter<bool>("require_boom_lowered", true);
            perception_timeout_s_ = declare_parameter<double>("perception_timeout_s", 0.5);
            hardware_timeout_s_ = declare_parameter<double>("hardware_timeout_s", 0.5);
            tick_hz_ = declare_parameter<double>("tick_hz", 200.0);
            heartbeat_hz_ = declare_parameter<double>("heartbeat_hz", 50.0);
            boom_max_move_s_ = declare_parameter<double>("boom_max_move_s", 15.0);
            record_dir_ = declare_parameter<std::string>("record_dir", "~/sprayer_logs");
            record_rate_hz_ = declare_parameter<double>("record_rate_hz", 10.0);
            accept_app_config_ = declare_parameter<bool>("accept_app_config", true);
            test_open_s_ = declare_parameter<double>("test_open_s", 0.5);
            if (!(test_open_s_ > 0.0 && test_open_s_ <= 5.0))
                throw std::runtime_error("test_open_s must be in (0, 5] s");
            const auto mode = declare_parameter<int64_t>("default_target_mode", SprayRecord::TARGET_WEED);
            if (mode != SprayRecord::TARGET_WEED && mode != SprayRecord::TARGET_CROP)
                throw std::runtime_error("default_target_mode must be 0 (weed) or 1 (crop)");
            target_mode_ = static_cast<uint8_t>(mode);

            if (!(perception_timeout_s_ > 0.0 && hardware_timeout_s_ > 0.0 && speed_timeout_s_ > 0.0))
                throw std::runtime_error("timeouts must be > 0");
            if (!(tick_hz_ >= 20.0 && tick_hz_ <= 1000.0))
                throw std::runtime_error("tick_hz must be 20..1000");
            if (!(heartbeat_hz_ >= 5.0 && heartbeat_hz_ <= tick_hz_))
                throw std::runtime_error("heartbeat_hz must be 5..tick_hz");
            if (!(boom_max_move_s_ > 0.0))
                throw std::runtime_error("boom_max_move_s must be > 0");
            if (!(record_rate_hz_ > 0.0 && record_rate_hz_ <= 100.0))
                throw std::runtime_error("record_rate_hz must be in (0, 100]");
            heartbeat_ns_ = toNs(1.0 / heartbeat_hz_);
        }

        void createInterfaces()
        {
            const auto latched = rclcpp::QoS(1).reliable().transient_local();
            const auto command = rclcpp::QoS(10).reliable();
            const auto sensor = rclcpp::QoS(5).best_effort();

            valve_pub_ = create_publisher<sprayer_msgs::msg::ValveCommand>("/sprayer/hw/valve_cmd", command);
            boom_pub_ = create_publisher<BoomCommand>("/sprayer/hw/boom_cmd", command);
            enable_state_pub_ = create_publisher<std_msgs::msg::Bool>("/sprayer/enable_state", latched);
            status_text_pub_ = create_publisher<std_msgs::msg::String>("/sprayer/status_text", latched);
            boom_state_pub_ = create_publisher<std_msgs::msg::UInt8>("/sprayer/boom/state", latched);
            solenoid_state_pub_ = create_publisher<std_msgs::msg::UInt32>("/sprayer/solenoid/state", sensor);
            record_pub_ = create_publisher<SprayRecord>("/sprayer/record/data", command);
            record_status_pub_ = create_publisher<std_msgs::msg::String>("/sprayer/record/status", latched);
            diag_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", rclcpp::QoS(10));

            targets_sub_ = create_subscription<sprayer_msgs::msg::SprayTargetArray>(
                "/sprayer/targets", rclcpp::QoS(50).reliable(), [this](const sprayer_msgs::msg::SprayTargetArray &m) { onTargets(m); });
            // Volatile: a "true" kept by the app from before a restart must not switch spraying on by itself.
            enable_sub_ = create_subscription<std_msgs::msg::Bool>(
                "/sprayer/enable", command, [this](const std_msgs::msg::Bool &m) { onEnable(m.data); });
            boom_sub_ = create_subscription<std_msgs::msg::UInt8>(
                "/sprayer/boom/command", command, [this](const std_msgs::msg::UInt8 &m) { onBoomCommand(m.data); });
            mode_sub_ = create_subscription<std_msgs::msg::UInt8>(
                "/sprayer/target_mode", latched, [this](const std_msgs::msg::UInt8 &m) { onTargetMode(m.data); });
            map_sub_ = create_subscription<sprayer_msgs::msg::SolenoidMap>(
                "/sprayer/config/solenoid_map", latched, [this](const sprayer_msgs::msg::SolenoidMap &m) { onSolenoidMap(m); });
            zones_sub_ = create_subscription<sprayer_msgs::msg::NozzleZoneArray>(
                "/sprayer/config/nozzle_zones", latched, [this](const sprayer_msgs::msg::NozzleZoneArray &m) { onNozzleZones(m); });
            lines_sub_ = create_subscription<sprayer_msgs::msg::TriggerLineArray>(
                "/sprayer/config/trigger_lines", latched, [this](const sprayer_msgs::msg::TriggerLineArray &m) { onTriggerLines(m); });
            record_sub_ = create_subscription<std_msgs::msg::Bool>(
                "/sprayer/record/enable", command, [this](const std_msgs::msg::Bool &m) { m.data ? startRecording() : stopRecording(); });
            test_sub_ = create_subscription<std_msgs::msg::UInt8>(
                "/sprayer/test_nozzle", command, [this](const std_msgs::msg::UInt8 &m) { onTestNozzle(m.data); });
            if (speed_source_ == "topic")
                speed_sub_ = create_subscription<std_msgs::msg::Float32>(
                    "/sprayer/speed", sensor, [this](const std_msgs::msg::Float32 &m) { onSpeed(m.data); });
            hw_sub_ = create_subscription<HardwareStatus>(
                "/sprayer/hw/status", sensor, [this](const HardwareStatus &m) { onHardwareStatus(m); });

            tick_timer_ = create_wall_timer(std::chrono::nanoseconds(toNs(1.0 / tick_hz_)), [this] { update(false); });
            record_timer_ = create_wall_timer(std::chrono::nanoseconds(toNs(1.0 / record_rate_hz_)), [this] { onRecordTick(); });
            diag_timer_ = create_wall_timer(std::chrono::seconds(1), [this] { publishDiagnostics(); });

            publishState({});
            publishString(record_status_pub_, "idle");
            publishBoomState(HardwareStatus::BOOM_UNKNOWN);
        }

        // Inputs

        void onTargets(const sprayer_msgs::msg::SprayTargetArray &m)
        {
            const int64_t now_ns = now().nanoseconds();
            last_targets_ns_ = now_ns;
            const int64_t stamp_ns = rclcpp::Time(m.header.stamp).nanoseconds();
            if (stamp_ns > 0)
                vision_age_ms_ = static_cast<double>(now_ns - stamp_ns) / 1e6;
            targets_since_record_ += static_cast<uint32_t>(m.targets.size());
            for (const auto &t : m.targets)
                handleTarget(t, now_ns);
        }

        void handleTarget(const sprayer_msgs::msg::SprayTarget &t, int64_t now_ns)
        {
            ++count_["received"];
            const char *target = target_mode_ == SprayRecord::TARGET_CROP ? "crop" : "weed";
            std::string result;
            std::vector<int> channels;
            const int64_t capture_ns = rclcpp::Time(t.capture_stamp).nanoseconds();
            const auto speed = currentSpeed(now_ns);
            if (!active_)
                result = "dropped_not_spraying";
            else if (!classMatches(t.class_name, target))
            {
                result = "dropped_wrong_class";
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                     "Target mode is %s but the vision program sent a '%s': check its target mode.",
                                     target, t.class_name.c_str());
            }
            else if (capture_ns <= 0 || capture_ns > now_ns + toNs(0.05) || now_ns - capture_ns > 2 * kNsPerSec)
            {
                result = "dropped_bad_stamp";
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                     "Target capture time is %.3f s away from now: are vision and sprayer on the same clock?",
                                     static_cast<double>(now_ns - capture_ns) / 1e9);
            }
            else
            {
                const auto r = scheduler_.schedule(t.camera_id, t.x_px, capture_ns, speed.value_or(0.0), now_ns, &channels);
                result = toString(r);
                if (r == ScheduleResult::Late || r == ScheduleResult::Missed)
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                         "Spray %s: the target arrived %.0f ms after capture. Vision is too slow for "
                                         "this speed, or camera_to_nozzle_m is too short.",
                                         result.c_str(), static_cast<double>(now_ns - capture_ns) / 1e6);
                else if (r == ScheduleResult::NoNozzle)
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                         "Camera %u x = %.0f px is outside every nozzle strip.", t.camera_id, t.x_px);
                RCLCPP_DEBUG(get_logger(), "target %d cam %u x %.0f -> %s (channels %zu)", t.track_id, t.camera_id,
                             t.x_px, result.c_str(), channels.size());
            }
            ++count_[result];
            if (events_csv_.is_open())
            {
                std::string ch;
                for (int c : channels)
                    ch += (ch.empty() ? "" : " ") + std::to_string(c);
                events_csv_ << now_ns << "," << capture_ns << "," << static_cast<int>(t.camera_id) << "," << t.track_id
                            << "," << t.class_name << "," << std::setprecision(4) << t.score << "," << std::fixed
                            << std::setprecision(1) << t.x_px << "," << t.y_px << "," << result << "," << ch << ","
                            << std::setprecision(3) << speed.value_or(0.0) << "," << (target_mode_ ? "crop" : "weed")
                            << "\n";
                events_csv_.unsetf(std::ios::fixed);
            }
        }

        void onEnable(bool on)
        {
            const int64_t now_ns = now().nanoseconds();
            if (on && hardwareFresh(now_ns) && hw_.estop_pressed)
            {
                RCLCPP_WARN(get_logger(), "Spraying stays OFF: release the emergency stop first.");
                update(true);
                return;
            }
            if (on != enabled_)
                RCLCPP_INFO(get_logger(), "Spraying switched %s by the app.", on ? "ON" : "OFF");
            enabled_ = on;
            if (!on)
                scheduler_.clear();
            update(true);
        }

        void onBoomCommand(uint8_t cmd)
        {
            if (cmd > BoomCommand::LOWER)
            {
                RCLCPP_WARN(get_logger(), "Boom command %u ignored (0 STOP, 1 RAISE, 2 LOWER).", cmd);
                return;
            }
            if (cmd != BoomCommand::STOP && hardwareFresh(now().nanoseconds()) && hw_.estop_pressed)
            {
                RCLCPP_WARN(get_logger(), "Boom does not move while the emergency stop is pressed.");
                return;
            }
            sendBoom(cmd);
            boom_cmd_active_ = cmd;
            boom_cmd_start_ns_ = now().nanoseconds();
        }

        void onTargetMode(uint8_t mode)
        {
            if (mode != SprayRecord::TARGET_WEED && mode != SprayRecord::TARGET_CROP)
            {
                RCLCPP_WARN(get_logger(), "Target mode %u ignored (0 WEED, 1 CROP).", mode);
                return;
            }
            if (mode != target_mode_)
                RCLCPP_INFO(get_logger(), "Target mode: %s.", mode == SprayRecord::TARGET_CROP ? "CROP" : "WEED");
            target_mode_ = mode;
        }

        /** Nozzle test (daily check, calibration): one valve open for test_open_s while spraying is OFF. */
        void onTestNozzle(uint8_t nozzle_id)
        {
            const int64_t now_ns = now().nanoseconds();
            int channel = 0;
            for (const auto &n : scheduler_.nozzles())
                if (n.id == nozzle_id && n.enabled)
                    channel = n.channel;
            if (channel == 0)
                RCLCPP_WARN(get_logger(), "Nozzle test %u ignored: no such nozzle, or it is disabled / not wired.", nozzle_id);
            else if (enabled_)
                RCLCPP_WARN(get_logger(), "Nozzle test ignored: switch spraying OFF first.");
            else if (!hardwareFresh(now_ns) || !hw_.board_alive)
                RCLCPP_WARN(get_logger(), "Nozzle test ignored: valve board not answering.");
            else if (hw_.estop_pressed)
                RCLCPP_WARN(get_logger(), "Nozzle test ignored: emergency stop pressed.");
            else
            {
                test_channel_ = channel;
                test_until_ns_ = now_ns + toNs(test_open_s_);
                ++count_["nozzle_tests"];
                RCLCPP_INFO(get_logger(), "Nozzle test: nozzle %u (channel %d) open for %.2f s.", nozzle_id, channel, test_open_s_);
                update(true);
            }
        }

        void onSolenoidMap(const sprayer_msgs::msg::SolenoidMap &m)
        {
            if (!accept_app_config_)
            {
                RCLCPP_WARN(get_logger(), "Solenoid map from the app ignored (accept_app_config: false).");
                return;
            }
            app_map_ = m;
            applyLayout("solenoid map");
        }

        void onNozzleZones(const sprayer_msgs::msg::NozzleZoneArray &m)
        {
            if (!accept_app_config_)
            {
                RCLCPP_WARN(get_logger(), "Nozzle zones from the app ignored (accept_app_config: false).");
                return;
            }
            app_zones_ = m;
            applyLayout("nozzle zones");
        }

        // camera_to_nozzle_m from the app's trigger lines (the line height is used by the vision node)
        void onTriggerLines(const sprayer_msgs::msg::TriggerLineArray &m)
        {
            if (!accept_app_config_)
            {
                RCLCPP_WARN(get_logger(), "Trigger line distances from the app ignored (accept_app_config: false).");
                return;
            }
            TimingConfig t = scheduler_.timing();
            for (const auto &line : m.lines)
            {
                if (line.camera_id >= t.camera_to_nozzle_m.size())
                {
                    RCLCPP_WARN(get_logger(), "Trigger line for camera %u ignored, only %d camera(s)",
                                line.camera_id, num_cameras_);
                    continue;
                }
                t.camera_to_nozzle_m[line.camera_id] = line.distance_to_nozzle_m;
            }
            if (const std::string err = scheduler_.setTiming(t, num_cameras_); !err.empty())
            {
                RCLCPP_ERROR(get_logger(), "Trigger line distances rejected: %s", err.c_str());
                timing_error_ = "trigger line distances rejected: " + err;
                return;
            }
            timing_error_.clear();
            RCLCPP_INFO(get_logger(), "Trigger line distances from the app: %s m", distanceList().c_str());
        }

        // e.g. "0.600 0.600"
        std::string distanceList() const
        {
            std::ostringstream ss;
            ss << std::fixed << std::setprecision(3);
            for (std::size_t c = 0; c < scheduler_.timing().camera_to_nozzle_m.size(); ++c)
                ss << (c ? " " : "") << scheduler_.timing().camera_to_nozzle_m[c];
            return ss.str();
        }

        /** Layout = zones (app, else profile) + channels (app map, else profile). Rejected layouts change nothing. */
        void applyLayout(const char *what)
        {
            std::vector<Nozzle> layout;
            if (app_zones_)
                for (const auto &z : app_zones_->zones)
                    layout.push_back({z.nozzle_id, z.camera_id, z.zone_start_x, z.zone_width, 0, true});
            else
                layout = profile_nozzles_;
            if (app_map_)
            {
                for (auto &n : layout)
                {
                    n.channel = 0;
                    n.enabled = false;
                    for (const auto &c : app_map_->channels)
                        if (c.nozzle_id == n.id)
                        {
                            n.channel = c.channel;
                            n.enabled = c.enabled;
                        }
                }
            }
            else if (app_zones_)
                for (auto &n : layout) // zones from the app, channels from the profile
                    for (const auto &p : profile_nozzles_)
                        if (p.id == n.id)
                            n.channel = p.channel;

            const std::string err = scheduler_.setNozzles(layout, num_cameras_, image_width_px_);
            if (!err.empty())
            {
                RCLCPP_ERROR(get_logger(), "App %s rejected, previous layout kept: %s", what, err.c_str());
                layout_error_ = std::string("app ") + what + " rejected: " + err;
                return;
            }
            layout_error_.clear();
            std::string unwired;
            for (const auto &n : layout)
                if (n.channel == 0 || !n.enabled)
                    unwired += (unwired.empty() ? "" : " ") + std::to_string(n.id);
            RCLCPP_INFO(get_logger(), "Nozzle layout updated from the app %s: %zu nozzles%s.", what, layout.size(),
                        unwired.empty() ? "" : (", not firing: " + unwired).c_str());
        }

        void onSpeed(float v)
        {
            if (!std::isfinite(v) || v < 0.0f || v > 10.0f)
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Speed %.3f m/s ignored.", v);
                return;
            }
            speed_topic_mps_ = v;
            last_speed_ns_ = now().nanoseconds();
        }

        void onHardwareStatus(const HardwareStatus &m)
        {
            const int64_t now_ns = now().nanoseconds();
            const bool estop_pressed_now = m.estop_pressed && !(hardwareFresh(now_ns) && hw_.estop_pressed);
            hw_ = m;
            last_hw_ns_ = now_ns;
            if (estop_pressed_now)
            {
                RCLCPP_ERROR(get_logger(), "EMERGENCY STOP pressed: spraying switched OFF. Release it, then switch spraying on again.");
                enabled_ = false;
                scheduler_.clear();
                if (boom_cmd_active_ != BoomCommand::STOP)
                {
                    sendBoom(BoomCommand::STOP);
                    boom_cmd_active_ = BoomCommand::STOP;
                }
            }
            if ((boom_cmd_active_ == BoomCommand::RAISE && m.boom_state == HardwareStatus::BOOM_RAISED) ||
                (boom_cmd_active_ == BoomCommand::LOWER && m.boom_state == HardwareStatus::BOOM_LOWERED))
            {
                sendBoom(BoomCommand::STOP);
                boom_cmd_active_ = BoomCommand::STOP;
            }
            publishBoomState(m.boom_state);
            std_msgs::msg::UInt32 s;
            s.data = m.open_mask;
            solenoid_state_pub_->publish(s);
            if (estop_pressed_now)
                update(true);
        }

        // Control loop

        bool hardwareFresh(int64_t now_ns) const
        {
            return last_hw_ns_ > 0 && now_ns - last_hw_ns_ <= toNs(hardware_timeout_s_);
        }

        std::optional<double> currentSpeed(int64_t now_ns) const
        {
            if (speed_source_ == "fixed")
                return speed_mps_;
            if (last_speed_ns_ > 0 && now_ns - last_speed_ns_ <= toNs(speed_timeout_s_))
                return speed_topic_mps_;
            return std::nullopt;
        }

        /** Everything that keeps the valves closed now (apart from spraying being switched off). */
        std::vector<std::string> blockReasons(int64_t now_ns) const
        {
            std::vector<std::string> r;
            const bool hw = hardwareFresh(now_ns);
            if (!hw)
                r.push_back("valve board not answering");
            else
            {
                if (!hw_.board_alive)
                    r.push_back("valve board not answering (no CAN heartbeat)");
                if (hw_.estop_pressed)
                    r.push_back("emergency stop pressed");
                if (hw_.fault_code != 0)
                    r.push_back("valve board fault " + std::to_string(hw_.fault_code) +
                                (hw_.fault_text.empty() ? "" : ": " + hw_.fault_text));
            }
            if (require_boom_lowered_ && (!hw || hw_.boom_state != HardwareStatus::BOOM_LOWERED))
                r.push_back("boom is not lowered");
            if (last_targets_ns_ == 0 || now_ns - last_targets_ns_ > toNs(perception_timeout_s_))
                r.push_back("vision program not running");
            if (!currentSpeed(now_ns))
                r.push_back("no speed signal");
            return r;
        }

        void update(bool force_send)
        {
            const int64_t now_ns = now().nanoseconds();
            const auto reasons = blockReasons(now_ns);
            const bool active = enabled_ && reasons.empty();
            if (active != active_ || reasons != last_reasons_ || enabled_ != state_enabled_)
            {
                if (active_ && !active)
                {
                    scheduler_.clear();
                    if (enabled_)
                        RCLCPP_WARN(get_logger(), "Spraying blocked: %s.", join(reasons, "; ").c_str());
                }
                else if (!active_ && active)
                    RCLCPP_INFO(get_logger(), "Spraying active.");
                active_ = active;
                last_reasons_ = reasons;
                state_enabled_ = enabled_;
                publishState(reasons);
            }
            uint32_t mask = active_ ? scheduler_.maskAt(now_ns) : 0u;
            if (test_until_ns_ > now_ns && !enabled_ && hardwareFresh(now_ns) && !hw_.estop_pressed)
                mask |= 1u << (test_channel_ - 1);
            else
                test_until_ns_ = 0; // finished, or cancelled by switching on / board loss / e-stop
            sendValves(mask, now_ns, force_send);

            if (boom_cmd_active_ != BoomCommand::STOP && now_ns - boom_cmd_start_ns_ > toNs(boom_max_move_s_))
            {
                RCLCPP_WARN(get_logger(), "Boom moved for %.0f s without reaching its end: STOP sent. Check the limit switch.",
                            boom_max_move_s_);
                sendBoom(BoomCommand::STOP);
                boom_cmd_active_ = BoomCommand::STOP;
            }
            if (!hardwareFresh(now_ns))
                publishBoomState(HardwareStatus::BOOM_UNKNOWN);

            // Valve feedback: the board should report what we command within ~0.25 s.
            if (hardwareFresh(now_ns) && hw_.open_mask != last_cmd_mask_)
            {
                if (mismatch_since_ns_ == 0)
                    mismatch_since_ns_ = now_ns;
                else if (!mismatch_counted_ && now_ns - mismatch_since_ns_ > toNs(0.25))
                {
                    ++count_["feedback_mismatch"];
                    mismatch_counted_ = true;
                    RCLCPP_WARN(get_logger(), "Valve feedback differs from the command for 0.25 s: commanded %s, board reports %s.",
                                channelList(last_cmd_mask_).c_str(), channelList(hw_.open_mask).c_str());
                }
            }
            else
            {
                mismatch_since_ns_ = 0;
                mismatch_counted_ = false;
            }
        }

        void sendValves(uint32_t mask, int64_t now_ns, bool force)
        {
            if (!force && mask == last_cmd_mask_ && now_ns - last_cmd_ns_ < heartbeat_ns_)
                return;
            sprayer_msgs::msg::ValveCommand m;
            m.header.stamp = rclcpp::Time(now_ns, get_clock()->get_clock_type());
            m.header.frame_id = "sprayer";
            m.seq = ++valve_seq_;
            m.open_mask = mask;
            valve_pub_->publish(m);
            if (mask != last_cmd_mask_)
                RCLCPP_DEBUG(get_logger(), "valves open: %s", channelList(mask).c_str());
            last_cmd_mask_ = mask;
            last_cmd_ns_ = now_ns;
        }

        void sendBoom(uint8_t cmd)
        {
            BoomCommand m;
            m.header.stamp = now();
            m.command = cmd;
            boom_pub_->publish(m);
        }

        // App outputs

        void publishState(const std::vector<std::string> &reasons)
        {
            std_msgs::msg::Bool b;
            b.data = active_;
            enable_state_pub_->publish(b);
            status_text_ = active_ ? "Spraying" : (!enabled_ ? "Off" : "Blocked: " + join(reasons, "; "));
            publishString(status_text_pub_, status_text_);
        }

        void publishBoomState(uint8_t state)
        {
            if (state == boom_state_sent_)
                return;
            boom_state_sent_ = state;
            std_msgs::msg::UInt8 m;
            m.data = state;
            boom_state_pub_->publish(m);
        }

        void publishString(const rclcpp::Publisher<std_msgs::msg::String>::SharedPtr &pub, const std::string &text)
        {
            std_msgs::msg::String m;
            m.data = text;
            pub->publish(m);
        }

        // Recording

        void startRecording()
        {
            if (status_csv_.is_open())
                return;
            const fs::path dir = fs::path(expandHome(record_dir_)) / ("session_" + localTimeTag());
            std::error_code ec;
            fs::create_directories(dir, ec);
            events_csv_.open(dir / "events.csv");
            status_csv_.open(dir / "status.csv");
            if (ec || !events_csv_.is_open() || !status_csv_.is_open())
            {
                RCLCPP_ERROR(get_logger(), "Cannot record into %s: %s", dir.c_str(), ec ? ec.message().c_str() : "file not writable");
                events_csv_.close();
                status_csv_.close();
                publishString(record_status_pub_, "error: cannot write " + dir.string());
                return;
            }
            events_csv_ << "time_ns,capture_ns,camera_id,track_id,class_name,score,x_px,y_px,result,channels,speed_mps,target_mode\n";
            status_csv_ << "time_ns,target_mode,spraying_enabled,boom_state,solenoid_bitmask,speed_mps,detection_count,status_text\n";
            record_path_ = dir.string();
            publishString(record_status_pub_, record_path_);
            RCLCPP_INFO(get_logger(), "Recording into %s", record_path_.c_str());
        }

        void stopRecording()
        {
            if (!status_csv_.is_open())
                return;
            events_csv_.close();
            status_csv_.close();
            if (record_status_pub_)
                publishString(record_status_pub_, "idle");
            RCLCPP_INFO(get_logger(), "Recording stopped: %s", record_path_.c_str());
        }

        void onRecordTick()
        {
            if (!status_csv_.is_open())
                return;
            const int64_t now_ns = now().nanoseconds();
            SprayRecord r;
            r.header.stamp = rclcpp::Time(now_ns, get_clock()->get_clock_type());
            r.header.frame_id = "sprayer";
            r.target_mode = target_mode_;
            r.spraying_enabled = active_;
            r.boom_state = hardwareFresh(now_ns) ? hw_.boom_state : HardwareStatus::BOOM_UNKNOWN;
            r.solenoid_bitmask = hardwareFresh(now_ns) ? hw_.open_mask : last_cmd_mask_;
            r.speed_mps = static_cast<float>(currentSpeed(now_ns).value_or(0.0));
            r.detection_count = static_cast<uint16_t>(std::min<uint32_t>(targets_since_record_, 65535u));
            targets_since_record_ = 0;
            record_pub_->publish(r);
            status_csv_ << now_ns << "," << static_cast<int>(r.target_mode) << "," << (r.spraying_enabled ? 1 : 0) << ","
                        << static_cast<int>(r.boom_state) << "," << r.solenoid_bitmask << "," << r.speed_mps << ","
                        << r.detection_count << ",\"" << status_text_ << "\"\n";
        }

        // Diagnostics

        void publishDiagnostics()
        {
            using diagnostic_msgs::msg::DiagnosticStatus;
            const int64_t now_ns = now().nanoseconds();
            const auto reasons = blockReasons(now_ns);
            DiagnosticStatus s;
            s.name = "sprayer_control";
            s.hardware_id = tractor_name_;
            s.level = DiagnosticStatus::OK;
            auto raise = [&](uint8_t level) { s.level = std::max(s.level, level); };
            for (const auto &r : reasons)
            {
                const bool hw_problem = r.rfind("valve board", 0) == 0 || r.rfind("emergency", 0) == 0;
                raise(hw_problem || (enabled_ && r.rfind("vision", 0) == 0) ? DiagnosticStatus::ERROR : DiagnosticStatus::WARN);
            }
            const auto late = count_["late"], missed = count_["missed"];
            if (late + missed > diag_late_missed_)
                raise(DiagnosticStatus::WARN);
            diag_late_missed_ = late + missed;
            if (!profile_measured_ || !layout_error_.empty() || !timing_error_.empty())
                raise(DiagnosticStatus::WARN);
            s.message = status_text_ + (layout_error_.empty() ? "" : " | " + layout_error_) +
                        (timing_error_.empty() ? "" : " | " + timing_error_) +
                        (profile_measured_ ? "" : " | tractor profile not measured");

            auto kv = [&](const std::string &k, const std::string &v) {
                diagnostic_msgs::msg::KeyValue p;
                p.key = k;
                p.value = v;
                s.values.push_back(p);
            };
            kv("switched_on", enabled_ ? "true" : "false");
            kv("spraying", active_ ? "true" : "false");
            kv("blocked_by", reasons.empty() ? "-" : join(reasons, "; "));
            kv("target_mode", target_mode_ == SprayRecord::TARGET_CROP ? "crop" : "weed");
            const auto speed = currentSpeed(now_ns);
            kv("speed_mps", speed ? std::to_string(*speed) : "unknown");
            kv("vision_age_ms", last_targets_ns_ ? std::to_string(static_cast<int>(vision_age_ms_)) : "never");
            kv("hardware_last_status_ms",
               last_hw_ns_ ? std::to_string(static_cast<int>((now_ns - last_hw_ns_) / 1000000)) : "never");
            kv("valves_commanded", channelList(last_cmd_mask_));
            kv("valves_reported", hardwareFresh(now_ns) ? channelList(hw_.open_mask) : "unknown");
            kv("pending_sprays", std::to_string(scheduler_.pendingWindows()));
            kv("camera_to_nozzle_m", distanceList());
            for (const auto &[k, v] : count_)
                kv("count_" + k, std::to_string(v));
            diagnostic_msgs::msg::DiagnosticArray a;
            a.header.stamp = now();
            a.status.push_back(s);
            diag_pub_->publish(a);
        }

        // State

        // Profile
        std::string tractor_name_, speed_source_, record_dir_;
        bool profile_measured_{false}, require_boom_lowered_{true}, accept_app_config_{true};
        int num_cameras_{2};
        double image_width_px_{1280.0}, speed_mps_{0.5}, speed_timeout_s_{1.0}, perception_timeout_s_{0.5};
        double hardware_timeout_s_{0.5}, tick_hz_{200.0}, heartbeat_hz_{50.0}, boom_max_move_s_{15.0}, record_rate_hz_{10.0};
        int64_t heartbeat_ns_{20000000};
        std::vector<Nozzle> profile_nozzles_;
        std::optional<sprayer_msgs::msg::SolenoidMap> app_map_;
        std::optional<sprayer_msgs::msg::NozzleZoneArray> app_zones_;
        std::string layout_error_, timing_error_;
        SprayScheduler scheduler_;

        // Live state
        bool enabled_{false}, active_{false}, state_enabled_{false};
        std::vector<std::string> last_reasons_{"(start)"};
        std::string status_text_{"Off"};
        uint8_t target_mode_{SprayRecord::TARGET_WEED};
        HardwareStatus hw_;
        int64_t last_hw_ns_{0}, last_targets_ns_{0}, last_speed_ns_{0}, last_cmd_ns_{0};
        double vision_age_ms_{0.0};
        float speed_topic_mps_{0.0f};
        uint32_t last_cmd_mask_{0}, valve_seq_{0}, targets_since_record_{0};
        uint8_t boom_cmd_active_{BoomCommand::STOP}, boom_state_sent_{255};
        int64_t boom_cmd_start_ns_{0}, mismatch_since_ns_{0};
        bool mismatch_counted_{false};
        double test_open_s_{0.5};
        int test_channel_{0};
        int64_t test_until_ns_{0};
        std::map<std::string, uint64_t> count_;
        uint64_t diag_late_missed_{0};

        // Recording
        std::ofstream events_csv_, status_csv_;
        std::string record_path_;

        // ROS
        rclcpp::Publisher<sprayer_msgs::msg::ValveCommand>::SharedPtr valve_pub_;
        rclcpp::Publisher<BoomCommand>::SharedPtr boom_pub_;
        rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr enable_state_pub_;
        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_text_pub_, record_status_pub_;
        rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr boom_state_pub_;
        rclcpp::Publisher<std_msgs::msg::UInt32>::SharedPtr solenoid_state_pub_;
        rclcpp::Publisher<SprayRecord>::SharedPtr record_pub_;
        rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
        rclcpp::Subscription<sprayer_msgs::msg::SprayTargetArray>::SharedPtr targets_sub_;
        rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enable_sub_, record_sub_;
        rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr boom_sub_, mode_sub_, test_sub_;
        rclcpp::Subscription<sprayer_msgs::msg::SolenoidMap>::SharedPtr map_sub_;
        rclcpp::Subscription<sprayer_msgs::msg::NozzleZoneArray>::SharedPtr zones_sub_;
        rclcpp::Subscription<sprayer_msgs::msg::TriggerLineArray>::SharedPtr lines_sub_;
        rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr speed_sub_;
        rclcpp::Subscription<HardwareStatus>::SharedPtr hw_sub_;
        rclcpp::TimerBase::SharedPtr tick_timer_, record_timer_, diag_timer_;
    };

} // namespace astro_sprayer

RCLCPP_COMPONENTS_REGISTER_NODE(astro_sprayer::SprayerControl)
