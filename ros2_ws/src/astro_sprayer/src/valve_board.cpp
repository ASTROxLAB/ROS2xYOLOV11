/**
 * @file valve_board.cpp
 * @brief Stand-in for the hardware bridge + valve board, for tests without hardware.
 *
 * It behaves the way the real bridge and board must behave (the contract in README.md):
 *   - listens to /sprayer/hw/valve_cmd and /sprayer/hw/boom_cmd,
 *   - publishes /sprayer/hw/status at status_hz,
 *   - closes every valve when no valve command arrives for watchdog_s (and reports fault 1 meanwhile),
 *   - moves the boom in boom_travel_s, stops on STOP, keeps everything closed while the emergency stop is pressed.
 * Simulate problems at runtime:
 *   ros2 param set /fake_valve_board estop true          # emergency stop
 *   ros2 param set /fake_valve_board fault_code 7        # board fault
 *   ros2 param set /fake_valve_board silent true         # board unplugged: no status at all
 */

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sprayer_msgs/msg/boom_command.hpp>
#include <sprayer_msgs/msg/hardware_status.hpp>
#include <sprayer_msgs/msg/valve_command.hpp>

#include <chrono>
#include <cmath>
#include <string>

namespace astro_sprayer
{
    using sprayer_msgs::msg::BoomCommand;
    using sprayer_msgs::msg::HardwareStatus;

    class FakeValveBoard : public rclcpp::Node
    {
    public:
        explicit FakeValveBoard(const rclcpp::NodeOptions &options) : Node("fake_valve_board", options)
        {
            watchdog_s_ = declare_parameter<double>("watchdog_s", 0.2);
            boom_travel_s_ = declare_parameter<double>("boom_travel_s", 2.0);
            const double status_hz = declare_parameter<double>("status_hz", 20.0);
            const std::string boom = declare_parameter<std::string>("initial_boom", "lowered");
            declare_parameter<bool>("estop", false);
            declare_parameter<int64_t>("fault_code", 0);
            declare_parameter<bool>("silent", false);
            if (!(watchdog_s_ > 0.0 && boom_travel_s_ > 0.0 && status_hz > 0.0))
                throw std::runtime_error("watchdog_s, boom_travel_s and status_hz must be > 0");
            boom_state_ = boom == "raised" ? HardwareStatus::BOOM_RAISED
                        : boom == "lowered" ? HardwareStatus::BOOM_LOWERED
                                            : HardwareStatus::BOOM_UNKNOWN;

            status_pub_ = create_publisher<HardwareStatus>("/sprayer/hw/status", rclcpp::QoS(10).reliable());
            valve_sub_ = create_subscription<sprayer_msgs::msg::ValveCommand>(
                "/sprayer/hw/valve_cmd", rclcpp::QoS(10).reliable(),
                [this](const sprayer_msgs::msg::ValveCommand &m) { onValves(m); });
            boom_sub_ = create_subscription<BoomCommand>(
                "/sprayer/hw/boom_cmd", rclcpp::QoS(10).reliable(), [this](const BoomCommand &m) { onBoom(m.command); });
            timer_ = create_wall_timer(std::chrono::nanoseconds(static_cast<int64_t>(1e9 / status_hz)), [this] { tick(); });
            RCLCPP_INFO(get_logger(), "FAKE valve board running (no hardware). Watchdog %.2f s, boom %s.", watchdog_s_,
                        boom.c_str());
        }

    private:
        void onValves(const sprayer_msgs::msg::ValveCommand &m)
        {
            if (have_cmd_ && m.seq != last_seq_ + 1)
                RCLCPP_WARN(get_logger(), "Valve command seq jumped %u -> %u (%u lost).", last_seq_, m.seq,
                            m.seq - last_seq_ - 1);
            have_cmd_ = true;
            last_seq_ = m.seq;
            last_cmd_ = now();
            cmd_mask_ = m.open_mask & 0x00FFFFFFu;
        }

        void onBoom(uint8_t cmd)
        {
            if (get_parameter("estop").as_bool() && cmd != BoomCommand::STOP)
                return;
            if (cmd == BoomCommand::STOP)
            {
                if (boom_state_ == HardwareStatus::BOOM_MOVING)
                    boom_state_ = HardwareStatus::BOOM_UNKNOWN; // stopped half way
                boom_target_ = 0;
                return;
            }
            const uint8_t target = cmd == BoomCommand::RAISE ? HardwareStatus::BOOM_RAISED : HardwareStatus::BOOM_LOWERED;
            if (boom_state_ == target)
                return;
            boom_target_ = target;
            boom_state_ = HardwareStatus::BOOM_MOVING;
            boom_start_ = now();
            RCLCPP_INFO(get_logger(), "Boom %s...", cmd == BoomCommand::RAISE ? "raising" : "lowering");
        }

        void tick()
        {
            const rclcpp::Time t = now();
            const bool estop = get_parameter("estop").as_bool();
            const auto fault = static_cast<uint16_t>(get_parameter("fault_code").as_int());
            const bool watchdog = !have_cmd_ || (t - last_cmd_).seconds() > watchdog_s_;

            uint32_t open = (estop || watchdog) ? 0u : cmd_mask_;
            if (open != open_mask_)
                RCLCPP_INFO(get_logger(), "valves open: %s", list(open).c_str());
            open_mask_ = open;

            if (estop && boom_state_ == HardwareStatus::BOOM_MOVING)
            {
                boom_state_ = HardwareStatus::BOOM_UNKNOWN;
                boom_target_ = 0;
            }
            if (boom_state_ == HardwareStatus::BOOM_MOVING && (t - boom_start_).seconds() >= boom_travel_s_)
            {
                boom_state_ = boom_target_;
                boom_target_ = 0;
                RCLCPP_INFO(get_logger(), "Boom %s.", boom_state_ == HardwareStatus::BOOM_RAISED ? "raised" : "lowered");
            }

            if (get_parameter("silent").as_bool())
                return;
            HardwareStatus s;
            s.header.stamp = t;
            s.header.frame_id = "fake_valve_board";
            s.board_alive = true;
            s.estop_pressed = estop;
            s.open_mask = open_mask_;
            s.boom_state = boom_state_;
            if (fault != 0)
            {
                s.fault_code = fault;
                s.fault_text = "simulated fault";
            }
            else if (watchdog && have_cmd_)
            {
                s.fault_code = 1;
                s.fault_text = "no valve command (watchdog)";
            }
            status_pub_->publish(s);
        }

        static std::string list(uint32_t mask)
        {
            std::string s;
            for (int k = 0; k < 24; ++k)
                if (mask & (1u << k))
                    s += (s.empty() ? "" : " ") + std::to_string(k + 1);
            return s.empty() ? "none" : s;
        }

        double watchdog_s_{0.2}, boom_travel_s_{2.0};
        bool have_cmd_{false};
        uint32_t last_seq_{0}, cmd_mask_{0}, open_mask_{0};
        rclcpp::Time last_cmd_{0, 0, RCL_ROS_TIME}, boom_start_{0, 0, RCL_ROS_TIME};
        uint8_t boom_state_{HardwareStatus::BOOM_UNKNOWN}, boom_target_{0};
        rclcpp::Publisher<HardwareStatus>::SharedPtr status_pub_;
        rclcpp::Subscription<sprayer_msgs::msg::ValveCommand>::SharedPtr valve_sub_;
        rclcpp::Subscription<BoomCommand>::SharedPtr boom_sub_;
        rclcpp::TimerBase::SharedPtr timer_;
    };

} // namespace astro_sprayer

RCLCPP_COMPONENTS_REGISTER_NODE(astro_sprayer::FakeValveBoard)
