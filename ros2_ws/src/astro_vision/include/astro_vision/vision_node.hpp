// ROS 2 vision component for single or dual-camera crop/weed segmentation and root localization.
//
// Threads:
//   - camera worker(s): keep newest live frame (or step through video files) without blocking inference
//   - processing loop : preprocess + batched inference (OpenVINO / TensorRT / OpenCV) + NMS + ByteTrack + gating
//   - drawing loop    : render debug / console JPEGs at viz_rate_hz off the critical path
//   - frame recorders : optional background MJPEG + timestamp recording

#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <sprayer_msgs/msg/spray_target_array.hpp>
#include <sprayer_msgs/msg/trigger_line_array.hpp>

#include "astro_vision/msg/actuation_event.hpp"
#include "astro_vision/msg/plant_detection.hpp"
#include "astro_vision/msg/plant_detection_array.hpp"
#include "astro_vision/msg/stem_root_point.hpp"

#include "byte_tracker.hpp"
#include "cpu_prep_ops.hpp"
#include "gpu_prep_ops.hpp"
#include "infer_engine.hpp"
#include "spray_filter.hpp"
#include "vision_types.hpp"
#include "yolo_decoder.hpp"

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace astro
{
    struct CameraFrame
    {
        cv::Mat image;
        rclcpp::Time stamp;
        std::chrono::steady_clock::time_point t_capture;
        uint64_t seq{0};
    };

    class CameraWorker
    {
    public:
        CameraWorker(std::string name, std::string open_spec, bool is_file, bool realtime,
                     rclcpp::Clock::SharedPtr clock, rclcpp::Logger logger);
        ~CameraWorker();
        bool start();
        void stop();
        bool next(uint64_t after_seq, std::chrono::milliseconds timeout, CameraFrame &out);
        bool finished() const { return finished_; }
        void setLoop(bool loop) { loop_ = loop; }
        double fps() const { return fps_; }
        const std::string &name() const { return name_; }
        cv::Size size() const { return size_; }

    private:
        void loop();
        std::string name_, spec_;
        bool is_file_, realtime_;
        rclcpp::Clock::SharedPtr clock_;
        rclcpp::Logger logger_;
        cv::VideoCapture cap_;
        std::thread thread_;
        std::mutex mtx_;
        std::condition_variable cv_new_, cv_taken_;
        CameraFrame latest_;
        uint64_t taken_seq_{0};
        std::atomic<bool> running_{false}, finished_{false};
        bool loop_{false};
        std::atomic<double> fps_{0.0};
        double file_fps_{30.0};
        cv::Size size_;
    };

    class FrameRecorder
    {
    public:
        FrameRecorder(const std::string &dir, const std::string &name, double fps);
        ~FrameRecorder();
        void push(const CameraFrame &f);
        uint64_t dropped() const { return dropped_; }
        uint64_t written() const { return written_; }

    private:
        void loop();
        std::string dir_, name_;
        double fps_;
        cv::VideoWriter writer_;
        std::ofstream csv_;
        std::thread thread_;
        std::mutex mtx_;
        std::condition_variable cv_;
        std::deque<CameraFrame> queue_;
        std::atomic<bool> running_{true};
        std::atomic<uint64_t> dropped_{0}, written_{0};
    };

    class VisionNode : public rclcpp::Node
    {
    public:
        explicit VisionNode(const rclcpp::NodeOptions &options);
        ~VisionNode() override;

    private:
        struct View
        {
            int cam{0};
            cv::Mat image;
            rclcpp::Time stamp;
            std::chrono::steady_clock::time_point t_capture;
            LetterboxInfo info;
            std::map<std::string, std::vector<float>> outputs;
            std::vector<TrackedObject> tracks;
            std::vector<SprayDecision> decisions;
            std::vector<bool> done;
            float trigger_ratio{0.65f}; // trigger line used for this frame
        };

        void declareAndReadParameters();
        bool initEngine();
        bool initCameras();
        std::string openSpec(const std::string &source, int index, bool &is_file) const;
        std::string resolvePath(const std::string &p) const;
        void processingLoop();
        void runInference(std::vector<View> &views, double &pre_ms, double &infer_ms);
        void drawingLoop();
        bool isTarget(int class_id) const;
        void onTargetMode(uint8_t mode);
        void onTriggerLines(const sprayer_msgs::msg::TriggerLineArray &m);
        float triggerRatio(int cam) const;
        std::optional<cv::Point2d> toGround(int cam, float x, float y) const;
        void publishTelemetry();

        std::string model_path_, workspace_root_, backend_, ov_device_, ov_cache_dir_;
        std::string camera_mode_, source_, source2_, camera_format_, hw_decode_;
        int camera_width_{1280}, camera_height_{720}, batch_size_{0};
        double camera_fps_{30.0};
        bool video_realtime_{false}, video_loop_{false}, use_gpu_preprocess_{true}, enable_masks_{false};
        bool publish_contours_{false}, enable_task_{true};
        float conf_thresh_{0.25f}, iou_thresh_{0.60f}, track_low_thresh_{0.10f};
        std::vector<std::string> target_classes_;
        mutable std::mutex target_mtx_;
        bool follow_app_target_mode_{true};
        PrecisionSprayController::Config task_cfg_;
        // trigger line per camera, can be changed from the app
        bool follow_app_trigger_lines_{true};
        mutable std::mutex trigger_mtx_;
        std::vector<float> trigger_ratio_;
        std::vector<std::vector<double>> homography_;
        double viz_rate_hz_{5.0}, viz_scale_{0.5};
        std::string timing_csv_, record_dir_, frame_id_prefix_;

        std::unique_ptr<InferenceEngine> engine_;
        std::vector<std::unique_ptr<GpuPreprocessor>> gpu_pre_;
        std::unique_ptr<ImagePreprocessor> cpu_pre_;
        std::unique_ptr<MultiTaskPostprocessor> post_;
        std::vector<std::unique_ptr<ByteTracker>> trackers_;
        std::vector<std::unique_ptr<PrecisionSprayController>> tasks_;
        std::vector<bool> task_ready_;
        std::vector<std::unique_ptr<CameraWorker>> cameras_;
        std::vector<std::unique_ptr<FrameRecorder>> recorders_;
        int n_views_{1};
        bool stacked_{false}, use_batch2_{false}, use_gpu_masks_{false};
        std::vector<float> cpu_input_, cpu_batch_input_;
        std::vector<float> cpu_slot_[2];

        std::thread proc_thread_, draw_thread_;
        std::atomic<bool> running_{false};
        std::mutex viz_mtx_;
        std::condition_variable viz_cv_;
        std::vector<View> viz_views_;
        bool viz_pending_{false};
        std::chrono::steady_clock::time_point last_viz_{};

        rclcpp::Publisher<astro_vision::msg::PlantDetectionArray>::SharedPtr pub_detections_;
        rclcpp::Publisher<astro_vision::msg::ActuationEvent>::SharedPtr pub_actuation_;
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_;
        rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr pub_view_;
        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_telemetry_;
        rclcpp::Publisher<sprayer_msgs::msg::SprayTargetArray>::SharedPtr pub_spray_targets_;
        rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr sub_target_mode_;
        rclcpp::Subscription<sprayer_msgs::msg::TriggerLineArray>::SharedPtr sub_trigger_lines_;
        rclcpp::TimerBase::SharedPtr telemetry_timer_;
        std::ofstream timing_file_;
        std::mutex stats_mtx_;
        uint64_t steps_{0}, steps_window_{0};
        double last_total_ms_{0.0}, last_infer_ms_{0.0}, last_age_ms_{0.0};
        int total_sprayed_{0}, total_blocked_{0};
        std::chrono::steady_clock::time_point window_start_{std::chrono::steady_clock::now()};
        double step_rate_hz_{0.0};
    };

} // namespace astro
