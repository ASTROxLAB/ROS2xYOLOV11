/**
 * @file astro_perception_component.hpp
 * @brief Real-time ROS 2 component for YOLO11-Seg-Root (crop / weed instance segmentation + stem-root point)
 *        with one or two cameras on NVIDIA Jetson or a desktop GPU.
 *
 * Pipeline (threads):
 *   camera thread(s)  newest frame + capture timestamp (hardware MJPEG decode on Jetson); never block processing
 *   processing thread both views -> GPU letterbox into the batch slots -> ONE TensorRT pass (batch 2) -> decode
 *                     -> ByteTrack per camera -> task (target classes, trigger band, spatial lockout) -> publish
 *   drawing thread    annotated image at viz_rate_hz (off the critical path)
 *   recorder threads  optional raw video + capture timestamps per camera (field data collection)
 *
 * Topics:
 *   /astro/detections       astro_perception/msg/PlantDetectionArray   every processed step
 *   /astro/actuation        astro_perception/msg/ActuationEvent        one per target plant at the trigger band
 *   /astro/annotated_image  sensor_msgs/msg/Image                      viz_rate_hz (0 = off)
 *   /astro/telemetry        std_msgs/msg/String (JSON)                 1 Hz
 * The model is generic (class names come from the engine); what is a target is the parameter target_classes,
 * so the same node serves weed spraying, crop treatment or other end-effectors.
 */

#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

#include "astro_perception/msg/actuation_event.hpp"
#include "astro_perception/msg/plant_detection.hpp"
#include "astro_perception/msg/plant_detection_array.hpp"
#include "astro_perception/msg/stem_root_point.hpp"

#include "astro_bytetrack.hpp"
#include "astro_engine.hpp"
#include "astro_gpu_preprocessor.hpp"
#include "astro_postprocessor.hpp"
#include "astro_preprocessor.hpp"
#include "astro_spray_controller.hpp"
#include "astro_types.hpp"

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
    /** Newest frame of one camera. */
    struct CameraFrame
    {
        cv::Mat image;
        rclcpp::Time stamp;                              ///< capture time (ROS clock)
        std::chrono::steady_clock::time_point t_capture; ///< capture time (steady clock, latency)
        uint64_t seq{0};
    };

    /**
     * One capture thread per source. Live cameras keep only the newest frame (processing never waits on USB);
     * video files are delivered frame by frame (lockstep) so offline benchmarks see every frame, or paced at
     * the file's FPS with realtime = true.
     */
    class CameraWorker
    {
    public:
        CameraWorker(std::string name, std::string open_spec, bool is_file, bool realtime,
                     rclcpp::Clock::SharedPtr clock, rclcpp::Logger logger);
        ~CameraWorker();
        bool start();
        void stop();
        /** Copy the newest frame if its seq > after_seq; waits up to timeout for one. */
        bool next(uint64_t after_seq, std::chrono::milliseconds timeout, CameraFrame &out);
        bool finished() const { return finished_; }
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
        std::atomic<double> fps_{0.0};
        double file_fps_{30.0};
        cv::Size size_;
    };

    /** Background raw-video recorder (MJPG .avi + capture timestamps CSV); drops frames rather than blocking. */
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

    class AstroPerceptionComponent : public rclcpp::Node
    {
    public:
        explicit AstroPerceptionComponent(const rclcpp::NodeOptions &options);
        ~AstroPerceptionComponent() override;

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
            std::vector<bool> done; ///< target already actuated (snapshot for the drawing thread)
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
        std::optional<cv::Point2d> toGround(int cam, float x, float y) const;
        void publishTelemetry();

        // Parameters
        std::string model_path_, workspace_root_, camera_mode_, source_, source2_, camera_format_, hw_decode_;
        int camera_width_{1280}, camera_height_{720}, batch_size_{0};
        double camera_fps_{30.0};
        bool video_realtime_{false}, use_gpu_preprocess_{true}, enable_clahe_{false}, enable_masks_{false};
        bool publish_contours_{false}, enable_task_{true};
        float conf_thresh_{0.25f}, iou_thresh_{0.60f}, track_low_thresh_{0.10f};
        std::vector<std::string> target_classes_;
        PrecisionSprayController::Config task_cfg_;
        std::vector<std::vector<double>> homography_;
        double viz_rate_hz_{5.0}, viz_scale_{0.5};
        std::string timing_csv_, record_dir_, frame_id_prefix_;

        // Pipeline
        std::unique_ptr<InferenceEngine> engine_;
        std::vector<std::unique_ptr<GpuPreprocessor>> gpu_pre_; ///< one per camera: own staging buffers, shared stream
        std::unique_ptr<ImagePreprocessor> cpu_pre_;
        std::unique_ptr<MultiTaskPostprocessor> post_;
        std::vector<std::unique_ptr<ByteTracker>> trackers_;
        std::vector<std::unique_ptr<PrecisionSprayController>> tasks_;
        std::vector<bool> task_ready_;
        std::vector<std::unique_ptr<CameraWorker>> cameras_;
        std::vector<std::unique_ptr<FrameRecorder>> recorders_;
        int n_views_{1};
        bool stacked_{false}, use_batch2_{false}, use_gpu_masks_{false};
        std::vector<float> cpu_input_;

        // Threads
        std::thread proc_thread_, draw_thread_;
        std::atomic<bool> running_{false};
        std::mutex viz_mtx_;
        std::condition_variable viz_cv_;
        std::vector<View> viz_views_;
        bool viz_pending_{false};
        std::chrono::steady_clock::time_point last_viz_{};

        // Publishers / telemetry
        rclcpp::Publisher<astro_perception::msg::PlantDetectionArray>::SharedPtr pub_detections_;
        rclcpp::Publisher<astro_perception::msg::ActuationEvent>::SharedPtr pub_actuation_;
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_;
        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_telemetry_;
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
