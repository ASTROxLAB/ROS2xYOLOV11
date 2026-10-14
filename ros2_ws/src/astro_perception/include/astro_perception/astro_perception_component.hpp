/**
 * @file astro_perception_component.hpp
 * @brief High-Performance C++ ROS 2 Component Node for YOLO11s-Seg-Root.
 *
 * Fully supports:
 *   - NVIDIA Jetson Real Cameras: Single/Dual CSI (nvarguscamerasrc) & USB (v4l2src)
 *   - Batch Size 1 (Sequential) and Batch Size 2 (Parallel Batched) execution
 *   - Public ROS 2 Topics:
 *       /astro/detections       (astro_perception/msg/PlantDetectionArray)
 *       /astro/annotated_image  (sensor_msgs/msg/Image - RViz2 HUD overlay)
 *       /astro/telemetry        (std_msgs/msg/String - JSON performance status)
 *   - Zero-copy intra-process communication (.use_intra_process_comms(true))
 *   - Dedicated 4th Head stem-root point extraction & Dual ByteTrack tracking
 *   - PrecisionSprayController spatial lockout (R = 75 px)
 */

#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/region_of_interest.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/string.hpp>

#include "astro_perception/msg/stem_root_point.hpp"
#include "astro_perception/msg/plant_detection.hpp"
#include "astro_perception/msg/plant_detection_array.hpp"

#include "astro_types.hpp"
#include "astro_engine.hpp"
#include "astro_gpu_preprocessor.hpp"
#include "astro_preprocessor.hpp"
#include "astro_postprocessor.hpp"
#include "astro_bytetrack.hpp"
#include "astro_spray_controller.hpp"

#include <opencv2/opencv.hpp>
#include <memory>
#include <string>
#include <vector>
#include <chrono>

namespace astro
{

    class AstroPerceptionComponent : public rclcpp::Node
    {
    public:
        explicit AstroPerceptionComponent(const rclcpp::NodeOptions &options);
        virtual ~AstroPerceptionComponent();

    private:
        void initPipeline();
        void processFrame();

        // Helper capture initializers
        bool openCamera(cv::VideoCapture &cap, const std::string &uri, int dev_index, bool is_csi);
        void renderHudOverlay(cv::Mat &display_frame,
                              const std::vector<TrackedObject> &tracks,
                              int cam_id,
                              double infer_ms,
                              double fps);

        // ROS 2 Publishers
        rclcpp::Publisher<astro_perception::msg::PlantDetectionArray>::SharedPtr pub_detections_;
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_;
        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_telemetry_;
        rclcpp::TimerBase::SharedPtr timer_;

        // Node Parameters
        std::string model_path_;
        std::string camera_mode_{"stacked"}; // "single", "dual_csi", "dual_usb", "stacked", "video"
        std::string source_uri_{"0"};
        std::string source2_uri_{"1"};
        int camera_width_{1280};
        int camera_height_{720};
        double camera_fps_{30.0};
        int batch_size_{1}; // 1 = sequential, 2 = batched parallel
        float conf_thresh_{0.25f};
        float iou_thresh_{0.50f};
        bool enable_clahe_{true};
        bool enable_masks_{true};
        bool use_gpu_preprocess_{true};
        float spray_line_ratio_{0.65f};
        float spray_lockout_radius_{75.0f};
        bool publish_annotated_image_{true};
        double target_fps_{30.0};

        // ASTROx Perception Pipeline Engine
        std::unique_ptr<InferenceEngine> engine_;
        std::unique_ptr<GpuPreprocessor> gpu_pre_;
        std::unique_ptr<ImagePreprocessor> cpu_pre_;
        std::unique_ptr<MultiTaskPostprocessor> post_;

        // Dual Trackers & Spray Controllers for independent camera management
        std::unique_ptr<ByteTracker> tracker1_;
        std::unique_ptr<ByteTracker> tracker2_;
        std::unique_ptr<PrecisionSprayController> spray_controller1_;
        std::unique_ptr<PrecisionSprayController> spray_controller2_;

        cv::VideoCapture cap1_;
        cv::VideoCapture cap2_;
        int64_t frame_index_{0};
        int frame_w_{1280};
        int frame_h_{720};
        bool synthetic_source_{false};
        std::vector<float> cpu_input_buffer_;

        // Telemetry counters
        int total_sprayed_count_{0};
        int total_blocked_count_{0};
        std::chrono::steady_clock::time_point last_fps_time_;
        int fps_counter_{0};
        double current_fps_{0.0};
    };

} // namespace astro
