/**
 * @file astro_perception_node.cpp
 * @brief Standalone ROS 2 Execution Entry Point for ASTROx Perception Component.
 */

#include <rclcpp/rclcpp.hpp>
#include "astro_perception/astro_perception_component.hpp"

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    rclcpp::NodeOptions options;
    // CRITICAL REQUIREMENT: Enable Zero-Copy Intra-Process Communications
    options.use_intra_process_comms(true);

    auto node = std::make_shared<astro::AstroPerceptionComponent>(options);

    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
