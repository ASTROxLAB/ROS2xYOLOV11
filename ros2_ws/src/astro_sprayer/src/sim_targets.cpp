/**
 * @file sim_targets.cpp
 * @brief Fake vision for bench tests: a steady /sprayer/targets stream with one target every period_s,
 *        walking across the nozzles (1, 2, 3, ...), so each valve clicks in turn. No camera or GPU needed.
 *
 * Reads the same nozzle_* parameters as sprayer_control (load the tractor profile into both nodes) and puts each
 * target in the middle of the next nozzle's strip.
 */

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sprayer_msgs/msg/spray_target_array.hpp>

#include <chrono>
#include <string>
#include <vector>

namespace astro_sprayer
{
    class BenchTargets : public rclcpp::Node
    {
    public:
        explicit BenchTargets(const rclcpp::NodeOptions &options) : Node("bench_targets", options)
        {
            const auto cams = declare_parameter<std::vector<int64_t>>("nozzle_camera", std::vector<int64_t>{});
            const auto xs = declare_parameter<std::vector<double>>("nozzle_x_start_px", std::vector<double>{});
            const auto ws = declare_parameter<std::vector<double>>("nozzle_width_px", std::vector<double>{});
            period_s_ = declare_parameter<double>("period_s", 1.0);
            class_name_ = declare_parameter<std::string>("class_name", "weed");
            const double frame_hz = declare_parameter<double>("frame_hz", 30.0);
            if (cams.empty() || xs.size() != cams.size() || ws.size() != cams.size())
                throw std::runtime_error("bench_targets needs nozzle_camera, nozzle_x_start_px and nozzle_width_px "
                                         "(load the tractor profile)");
            if (!(period_s_ > 0.0 && frame_hz > 0.0))
                throw std::runtime_error("period_s and frame_hz must be > 0");
            for (std::size_t i = 0; i < cams.size(); ++i)
                spots_.push_back({static_cast<int>(cams[i]), xs[i] + ws[i] / 2.0});

            pub_ = create_publisher<sprayer_msgs::msg::SprayTargetArray>("/sprayer/targets", rclcpp::QoS(50).reliable());
            timer_ = create_wall_timer(std::chrono::nanoseconds(static_cast<int64_t>(1e9 / frame_hz)), [this] { tick(); });
            RCLCPP_INFO(get_logger(), "Bench targets: one '%s' every %.2f s over %zu nozzle strips.", class_name_.c_str(),
                        period_s_, spots_.size());
        }

    private:
        struct Spot
        {
            int camera_id;
            double x_px;
        };

        void tick()
        {
            const rclcpp::Time t = now();
            sprayer_msgs::msg::SprayTargetArray msg;
            msg.header.stamp = t;
            msg.header.frame_id = "bench";
            if (last_target_.nanoseconds() == 0 || (t - last_target_).seconds() >= period_s_)
            {
                const Spot &s = spots_[next_ % spots_.size()];
                sprayer_msgs::msg::SprayTarget target;
                target.capture_stamp = t;
                target.camera_id = static_cast<uint8_t>(s.camera_id);
                target.track_id = static_cast<int32_t>(next_);
                target.class_name = class_name_;
                target.score = 0.9f;
                target.x_px = static_cast<float>(s.x_px);
                target.y_px = 0.0f;
                msg.targets.push_back(target);
                ++next_;
                last_target_ = t;
            }
            pub_->publish(msg);
        }

        std::vector<Spot> spots_;
        double period_s_{1.0};
        std::string class_name_;
        std::size_t next_{0};
        rclcpp::Time last_target_{0, 0, RCL_ROS_TIME};
        rclcpp::Publisher<sprayer_msgs::msg::SprayTargetArray>::SharedPtr pub_;
        rclcpp::TimerBase::SharedPtr timer_;
    };

} // namespace astro_sprayer

RCLCPP_COMPONENTS_REGISTER_NODE(astro_sprayer::BenchTargets)
