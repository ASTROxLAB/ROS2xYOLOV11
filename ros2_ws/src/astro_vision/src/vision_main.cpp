// Standalone executable wrapper for astro::VisionNode.

#include <rclcpp/rclcpp.hpp>
#include "astro_vision/vision_node.hpp"

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    rclcpp::NodeOptions options;
    options.use_intra_process_comms(true);

    auto node = std::make_shared<astro::VisionNode>(options);
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
