/**
 * @file astro_perception_component.cpp
 * @brief High-Performance C++ ROS 2 Component Node Implementation for YOLO11s-Seg-Root.
 */

#include "astro_perception/astro_perception_component.hpp"
#include <rclcpp_components/register_node_macro.hpp>

#include <filesystem>
#include <chrono>
#include <sstream>
#include <iomanip>

namespace fs = std::filesystem;

namespace astro
{

    AstroPerceptionComponent::AstroPerceptionComponent(const rclcpp::NodeOptions &options)
        : rclcpp::Node("astro_perception_node", options)
    {
        RCLCPP_INFO(this->get_logger(), "==================================================================");
        RCLCPP_INFO(this->get_logger(), "  🚜 ASTROx Perception ROS 2 Component Node (NVIDIA Jetson / Edge)");
        RCLCPP_INFO(this->get_logger(), "==================================================================");

        // 1. Declare and retrieve ROS 2 parameters
        rcl_interfaces::msg::ParameterDescriptor desc_dynamic;
        desc_dynamic.dynamic_typing = true;

        this->declare_parameter<std::string>("model_path", "WEIGHTSxLAB/MODELxLAB/best.engine");
        this->declare_parameter<std::string>("camera_mode", "stacked"); // "single", "dual_csi", "dual_usb", "stacked", "video"
        this->declare_parameter("source", rclcpp::ParameterValue("MEDIAxLAB/videos/TRACTOR_ITC/RUA_Record_October_7.mp4"), desc_dynamic);
        this->declare_parameter("source2", rclcpp::ParameterValue("1"), desc_dynamic);
        this->declare_parameter("camera_width", rclcpp::ParameterValue(1280), desc_dynamic);
        this->declare_parameter("camera_height", rclcpp::ParameterValue(720), desc_dynamic);
        this->declare_parameter("camera_fps", rclcpp::ParameterValue(30.0), desc_dynamic);
        this->declare_parameter("batch_size", rclcpp::ParameterValue(1), desc_dynamic); // 1 = sequential, 2 = batched parallel
        this->declare_parameter<float>("conf_thresh", 0.25f);
        this->declare_parameter<float>("iou_thresh", 0.50f);
        this->declare_parameter<bool>("enable_clahe", true);
        this->declare_parameter<bool>("enable_masks", true);
        this->declare_parameter<bool>("use_gpu_preprocess", true);
        this->declare_parameter<float>("spray_line_ratio", 0.65f);
        this->declare_parameter<float>("spray_lockout_radius", 75.0f);
        this->declare_parameter<bool>("publish_annotated_image", true);
        this->declare_parameter("target_fps", rclcpp::ParameterValue(30.0), desc_dynamic);

        auto get_num_double = [](const rclcpp::Parameter &p, double default_val) -> double
        {
            if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
                return p.as_double();
            if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER)
                return static_cast<double>(p.as_int());
            if (p.get_type() == rclcpp::ParameterType::PARAMETER_STRING)
            {
                try
                {
                    return std::stod(p.as_string());
                }
                catch (...)
                {
                    return default_val;
                }
            }
            return default_val;
        };

        auto get_num_int = [](const rclcpp::Parameter &p, int default_val) -> int
        {
            if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER)
                return static_cast<int>(p.as_int());
            if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
                return static_cast<int>(p.as_double());
            if (p.get_type() == rclcpp::ParameterType::PARAMETER_STRING)
            {
                try
                {
                    return std::stoi(p.as_string());
                }
                catch (...)
                {
                    return default_val;
                }
            }
            return default_val;
        };

        model_path_ = this->get_parameter("model_path").as_string();
        camera_mode_ = this->get_parameter("camera_mode").as_string();

        auto p_src = this->get_parameter("source");
        source_uri_ = (p_src.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) ? std::to_string(p_src.as_int()) : p_src.as_string();

        auto p_src2 = this->get_parameter("source2");
        source2_uri_ = (p_src2.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) ? std::to_string(p_src2.as_int()) : p_src2.as_string();
        camera_width_ = get_num_int(this->get_parameter("camera_width"), 1280);
        camera_height_ = get_num_int(this->get_parameter("camera_height"), 720);
        camera_fps_ = get_num_double(this->get_parameter("camera_fps"), 30.0);
        batch_size_ = get_num_int(this->get_parameter("batch_size"), 1);
        conf_thresh_ = static_cast<float>(this->get_parameter("conf_thresh").as_double());
        iou_thresh_ = static_cast<float>(this->get_parameter("iou_thresh").as_double());
        enable_clahe_ = this->get_parameter("enable_clahe").as_bool();
        enable_masks_ = this->get_parameter("enable_masks").as_bool();
        use_gpu_preprocess_ = this->get_parameter("use_gpu_preprocess").as_bool();
        spray_line_ratio_ = static_cast<float>(this->get_parameter("spray_line_ratio").as_double());
        spray_lockout_radius_ = static_cast<float>(this->get_parameter("spray_lockout_radius").as_double());
        publish_annotated_image_ = this->get_parameter("publish_annotated_image").as_bool();
        target_fps_ = get_num_double(this->get_parameter("target_fps"), 30.0);

        RCLCPP_INFO(this->get_logger(), "  Camera Mode   : %s", camera_mode_.c_str());
        RCLCPP_INFO(this->get_logger(), "  Batch Size    : %d", batch_size_);
        RCLCPP_INFO(this->get_logger(), "  Source 1      : %s", source_uri_.c_str());
        if (camera_mode_ == "dual_csi" || camera_mode_ == "dual_usb")
        {
            RCLCPP_INFO(this->get_logger(), "  Source 2      : %s", source2_uri_.c_str());
        }

        // 2. Configure Public Publishers
        pub_detections_ = this->create_publisher<astro_perception::msg::PlantDetectionArray>(
            "/astro/detections", rclcpp::QoS(10));
        pub_image_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/astro/annotated_image", rclcpp::QoS(5));
        pub_telemetry_ = this->create_publisher<std_msgs::msg::String>(
            "/astro/telemetry", rclcpp::QoS(10));

        // 3. Initialize perception pipeline and cameras
        initPipeline();

        // 4. Create high-frequency processing timer
        last_fps_time_ = std::chrono::steady_clock::now();
        auto timer_period = std::chrono::duration<double>(1.0 / target_fps_);
        timer_ = this->create_wall_timer(
            std::chrono::duration_cast<std::chrono::nanoseconds>(timer_period),
            std::bind(&AstroPerceptionComponent::processFrame, this));

        RCLCPP_INFO(this->get_logger(), "ASTROx Perception Node active. Publishing on /astro/detections, /astro/annotated_image, /astro/telemetry");
    }

    AstroPerceptionComponent::~AstroPerceptionComponent()
    {
        if (cap1_.isOpened())
            cap1_.release();
        if (cap2_.isOpened())
            cap2_.release();
    }

    bool AstroPerceptionComponent::openCamera(cv::VideoCapture &cap, const std::string &uri, int dev_index, bool is_csi)
    {
        if (is_csi)
        {
            // Hardware-accelerated GStreamer nvarguscamerasrc for Jetson CSI sensors
            std::string gst_pipe = "nvarguscamerasrc sensor-id=" + std::to_string(dev_index) +
                                   " ! video/x-raw(memory:NVMM), width=" + std::to_string(camera_width_) +
                                   ", height=" + std::to_string(camera_height_) +
                                   ", framerate=" + std::to_string(static_cast<int>(camera_fps_)) + "/1, format=NV12" +
                                   " ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR" +
                                   " ! appsink drop=true max-buffers=1";
            RCLCPP_INFO(this->get_logger(), "Opening CSI camera %d via GStreamer: %s", dev_index, gst_pipe.c_str());
            if (cap.open(gst_pipe, cv::CAP_GSTREAMER))
                return true;
            RCLCPP_WARN(this->get_logger(), "GStreamer CSI open failed for sensor %d, falling back to V4L2 device index", dev_index);
        }

        // USB / V4L2 device opening
        int v4l2_idx = dev_index;
        if (!uri.empty() && std::isdigit(uri[0]))
        {
            v4l2_idx = std::stoi(uri);
        }
        else if (uri.rfind("/dev/video", 0) == 0)
        {
            v4l2_idx = std::stoi(uri.substr(10));
        }

        std::string gst_usb = "v4l2src device=/dev/video" + std::to_string(v4l2_idx) +
                              " ! image/jpeg, width=" + std::to_string(camera_width_) +
                              ", height=" + std::to_string(camera_height_) +
                              ", framerate=" + std::to_string(static_cast<int>(camera_fps_)) + "/1" +
                              " ! jpegdec ! videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1";
        if (cap.open(gst_usb, cv::CAP_GSTREAMER))
        {
            RCLCPP_INFO(this->get_logger(), "Opened USB camera %d via GStreamer MJPEG: %s", v4l2_idx, gst_usb.c_str());
            return true;
        }

        RCLCPP_WARN(this->get_logger(), "GStreamer MJPEG open failed for /dev/video%d, falling back to V4L2 MJPEG direct capture", v4l2_idx);
        if (cap.open(v4l2_idx, cv::CAP_V4L2))
        {
            cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            cap.set(cv::CAP_PROP_FRAME_WIDTH, camera_width_);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, camera_height_);
            cap.set(cv::CAP_PROP_FPS, camera_fps_);
            return true;
        }

        return false;
    }

    void AstroPerceptionComponent::initPipeline()
    {
        // A. Load TensorRT Engine
        engine_ = std::make_unique<InferenceEngine>();
        bool engine_loaded = false;
        std::string resolved_path = model_path_;
        if (!fs::exists(resolved_path))
        {
            resolved_path = "/home/astrox/Documents/MASTER_DEGREE/YOLOxLAB/NVIDIAxLAB/" + model_path_;
        }

        if (fs::exists(resolved_path))
        {
            engine_loaded = engine_->init(resolved_path, EngineBackend::TensorRT) && engine_->isTensorRTScaled();
        }

        if (engine_loaded)
        {
            RCLCPP_INFO(this->get_logger(), "TensorRT FP16 Engine loaded from: %s", resolved_path.c_str());
        }
        else
        {
            RCLCPP_WARN(this->get_logger(), "Engine file not found or invalid at %s. Running in synthetic test mode.", resolved_path.c_str());
        }

        // B. Initialize Preprocessors
        gpu_pre_ = std::make_unique<GpuPreprocessor>(640, 640, enable_clahe_, 2.5f);
        cpu_pre_ = std::make_unique<ImagePreprocessor>(640, 640, enable_clahe_, 2.5f);
        if (engine_loaded && use_gpu_preprocess_)
        {
            if (gpu_pre_->init(engine_->cudaStream()))
            {
                RCLCPP_INFO(this->get_logger(), "[Preprocess] CUDA Preprocessor: %s", gpu_pre_->selfTestReport().c_str());
            }
            else
            {
                RCLCPP_WARN(this->get_logger(), "[Preprocess] CUDA init failed, falling back to CPU: %s", gpu_pre_->lastError().c_str());
                use_gpu_preprocess_ = false;
            }
        }

        // C. Initialize Postprocessors & Dual Trackers / Spray Controllers
        post_ = std::make_unique<MultiTaskPostprocessor>(conf_thresh_, iou_thresh_, enable_masks_);
        tracker1_ = std::make_unique<ByteTracker>(30, 60, conf_thresh_, 0.45f, 0.35f);
        tracker2_ = std::make_unique<ByteTracker>(30, 60, conf_thresh_, 0.45f, 0.35f);

        PrecisionSprayController::Config spray_cfg;
        spray_cfg.trigger_y_ratio = spray_line_ratio_;
        spray_cfg.band_height_px = 45.0f;
        spray_cfg.lockout_radius_px = spray_lockout_radius_;
        spray_cfg.lockout_frame_window = 90;
        spray_cfg.weed_only = false;

        spray_controller1_ = std::make_unique<PrecisionSprayController>(spray_cfg);
        spray_controller2_ = std::make_unique<PrecisionSprayController>(spray_cfg);

        // D. Open Video/Camera Streams based on Camera Mode
        if (camera_mode_ == "dual_csi")
        {
            openCamera(cap1_, source_uri_, 0, true);
            openCamera(cap2_, source2_uri_, 1, true);
        }
        else if (camera_mode_ == "dual_usb")
        {
            openCamera(cap1_, source_uri_, 0, false);
            openCamera(cap2_, source2_uri_, 1, false);
        }
        else if (camera_mode_ == "stacked" || camera_mode_ == "single" || camera_mode_ == "video")
        {
            std::string vpath = source_uri_;
            if (!fs::exists(vpath))
            {
                vpath = "/home/astrox/Documents/MASTER_DEGREE/YOLOxLAB/NVIDIAxLAB/" + source_uri_;
            }
            if (fs::exists(vpath))
            {
                cap1_.open(vpath);
                RCLCPP_INFO(this->get_logger(), "Opened media source: %s", vpath.c_str());
            }
            else
            {
                // Fallback to default webcam
                openCamera(cap1_, source_uri_, 0, false);
            }
        }

        if (cap1_.isOpened())
        {
            frame_w_ = static_cast<int>(cap1_.get(cv::CAP_PROP_FRAME_WIDTH));
            frame_h_ = static_cast<int>(cap1_.get(cv::CAP_PROP_FRAME_HEIGHT));
            if (frame_w_ <= 0 || frame_h_ <= 0)
            {
                frame_w_ = camera_width_;
                frame_h_ = camera_height_;
            }
            RCLCPP_INFO(this->get_logger(), "Stream 1 active: %dx%d", frame_w_, frame_h_);
        }
        else
        {
            RCLCPP_WARN(this->get_logger(), "Stream 1 failed to open. Operating with synthetic video generator.");
            synthetic_source_ = true;
            frame_w_ = camera_width_;
            frame_h_ = camera_height_;
        }

        int view_h = (camera_mode_ == "stacked") ? (frame_h_ / 2) : frame_h_;
        spray_controller1_->init(frame_w_, view_h);
        spray_controller2_->init(frame_w_, view_h);
    }

    void AstroPerceptionComponent::renderHudOverlay(cv::Mat &display_frame,
                                                    const std::vector<TrackedObject> &tracks,
                                                    int cam_id,
                                                    double infer_ms,
                                                    double fps)
    {
        // Draw Virtual Spray Trigger Line
        int spray_y = static_cast<int>(spray_line_ratio_ * display_frame.rows);
        cv::line(display_frame, cv::Point(0, spray_y), cv::Point(display_frame.cols, spray_y),
                 cv::Scalar(0, 165, 255), 2, cv::LINE_AA);

        // Draw Instance Segmentation Masks
        if (enable_masks_)
        {
            for (const auto &obj : tracks)
            {
                if (obj.mask.empty())
                    continue;

                int bx = static_cast<int>(obj.box.x);
                int by = static_cast<int>(obj.box.y);
                cv::Rect roi(bx, by, obj.mask.cols, obj.mask.rows);
                cv::Rect frame_rect(0, 0, display_frame.cols, display_frame.rows);
                cv::Rect valid_roi = roi & frame_rect;
                if (valid_roi.area() <= 0)
                    continue;

                cv::Rect mask_sub(valid_roi.x - bx, valid_roi.y - by, valid_roi.width, valid_roi.height);
                cv::Mat mask_roi = obj.mask(mask_sub);
                cv::Mat frame_roi = display_frame(valid_roi);

                cv::Scalar tint = (obj.class_id == 2 || obj.class_id == 3) ? cv::Scalar(0, 0, 200) : cv::Scalar(0, 200, 0);

                for (int r = 0; r < valid_roi.height; ++r)
                {
                    const uint8_t *m_ptr = mask_roi.ptr<uint8_t>(r);
                    cv::Vec3b *f_ptr = frame_roi.ptr<cv::Vec3b>(r);
                    for (int c = 0; c < valid_roi.width; ++c)
                    {
                        if (m_ptr[c] > 0)
                        {
                            f_ptr[c][0] = static_cast<uint8_t>(f_ptr[c][0] * 0.65 + tint[0] * 0.35);
                            f_ptr[c][1] = static_cast<uint8_t>(f_ptr[c][1] * 0.65 + tint[1] * 0.35);
                            f_ptr[c][2] = static_cast<uint8_t>(f_ptr[c][2] * 0.65 + tint[2] * 0.35);
                        }
                    }
                }

                std::vector<std::vector<cv::Point>> contours;
                cv::findContours(mask_roi, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, cv::Point(valid_roi.x, valid_roi.y));
                cv::drawContours(display_frame, contours, -1, tint, 1, cv::LINE_AA);
            }
        }

        // Draw Detections & Sub-Pixel Reticles
        for (const auto &obj : tracks)
        {
            cv::Scalar color = (obj.class_id == 2 || obj.class_id == 3) ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 180, 0);
            cv::Rect bbox(static_cast<int>(obj.box.x), static_cast<int>(obj.box.y),
                          static_cast<int>(obj.box.width), static_cast<int>(obj.box.height));
            cv::rectangle(display_frame, bbox, color, 2);

            std::string label = "#" + std::to_string(obj.track_id) + " " +
                                (obj.class_id == 2 || obj.class_id == 3 ? "WEED" : "CROP") +
                                " " + std::to_string(static_cast<int>(obj.score * 100)) + "%";
            cv::putText(display_frame, label, cv::Point(bbox.x, std::max(15, bbox.y - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);

            if (obj.root.valid)
            {
                cv::Point root_pt(static_cast<int>(obj.root.x), static_cast<int>(obj.root.y));
                cv::circle(display_frame, root_pt, 4, cv::Scalar(0, 255, 0), -1);
                cv::circle(display_frame, root_pt, static_cast<int>(spray_lockout_radius_), cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
                cv::drawMarker(display_frame, root_pt, cv::Scalar(0, 255, 255), cv::MARKER_CROSS, 8, 1);
            }
        }

        // HUD Banner
        std::string hud = "CAM " + std::to_string(cam_id) + " | Batch " + std::to_string(batch_size_) +
                          " | Infer: " + std::to_string(infer_ms).substr(0, 4) + " ms | " +
                          std::to_string(fps).substr(0, 4) + " FPS | Sprayed: " +
                          std::to_string(total_sprayed_count_) + " | Blocked: " +
                          std::to_string(total_blocked_count_);
        cv::rectangle(display_frame, cv::Point(0, 0), cv::Point(display_frame.cols, 24), cv::Scalar(20, 20, 20), -1);
        cv::putText(display_frame, hud, cv::Point(10, 17), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    }

    void AstroPerceptionComponent::processFrame()
    {
        auto t_start = std::chrono::steady_clock::now();
        frame_index_++;
        fps_counter_++;

        auto now_time = std::chrono::steady_clock::now();
        double elapsed_sec = std::chrono::duration<double>(now_time - last_fps_time_).count();
        if (elapsed_sec >= 1.0)
        {
            current_fps_ = fps_counter_ / elapsed_sec;
            fps_counter_ = 0;
            last_fps_time_ = now_time;
        }

        // 1. Grab Frame(s) according to Camera Mode
        cv::Mat view1, view2;
        bool has_dual = false;

        if (camera_mode_ == "stacked")
        {
            cv::Mat full_frame;
            if (cap1_.isOpened())
            {
                if (!cap1_.read(full_frame) || full_frame.empty())
                {
                    cap1_.set(cv::CAP_PROP_POS_FRAMES, 0);
                    cap1_.read(full_frame);
                }
            }
            if (!full_frame.empty())
            {
                int v_h = full_frame.rows / 2;
                view1 = full_frame.rowRange(0, v_h).clone();
                view2 = full_frame.rowRange(v_h, full_frame.rows).clone();
                has_dual = true;
            }
        }
        else if (camera_mode_ == "dual_csi" || camera_mode_ == "dual_usb")
        {
            bool g1 = cap1_.isOpened() && cap1_.grab();
            bool g2 = cap2_.isOpened() && cap2_.grab();
            if (g1)
                cap1_.retrieve(view1);
            if (g2)
                cap2_.retrieve(view2);
            has_dual = (!view1.empty() && !view2.empty());
        }
        else // "single" or "video"
        {
            if (cap1_.isOpened())
            {
                if (!cap1_.read(view1) || view1.empty())
                {
                    cap1_.set(cv::CAP_PROP_POS_FRAMES, 0);
                    cap1_.read(view1);
                }
            }
            has_dual = false;
        }

        if (view1.empty())
        {
            view1 = cv::Mat(camera_height_, camera_width_, CV_8UC3, cv::Scalar(40, 90, 45));
        }

        std::vector<cv::Mat> views_to_process;
        views_to_process.push_back(view1);
        if (has_dual && !view2.empty())
        {
            views_to_process.push_back(view2);
        }

        // 2. Preprocess & Forward Inference (True Batch 1 or Batch 2)
        const size_t num_views = views_to_process.size();
        const bool do_batch2 = (num_views == 2 && batch_size_ == 2 &&
                                engine_ && engine_->isTensorRTScaled() && engine_->maxBatchSize() >= 2);

        std::vector<LetterboxInfo> letterbox_infos(num_views);
        std::vector<std::map<std::string, std::vector<float>>> view_outputs(num_views);
        double total_infer_ms = 0.0;

        if (do_batch2)
        {
            // True Batch-2 Parallel Single-Pass GPU Execution
            if (use_gpu_preprocess_)
            {
                gpu_pre_->process(views_to_process[0], engine_->inputDeviceBuffer(0), letterbox_infos[0]);
                gpu_pre_->process(views_to_process[1], engine_->inputDeviceBuffer(1), letterbox_infos[1]);
            }
            else
            {
                std::vector<float> cpu_buf0, cpu_buf1;
                cpu_pre_->process(views_to_process[0], cpu_buf0, letterbox_infos[0]);
                cpu_pre_->process(views_to_process[1], cpu_buf1, letterbox_infos[1]);
                engine_->copyToInputDeviceBuffer(0, cpu_buf0);
                engine_->copyToInputDeviceBuffer(1, cpu_buf1);
            }

            total_infer_ms = engine_->forwardBatchFromDevice(2, view_outputs);
        }
        else
        {
            // Sequential passes (Batch Size 1 per pass)
            for (size_t v = 0; v < num_views; ++v)
            {
                double infer_ms = 0.0;
                if (engine_ && engine_->isTensorRTScaled())
                {
                    if (use_gpu_preprocess_)
                    {
                        gpu_pre_->process(views_to_process[v], engine_->inputDeviceBuffer(0), letterbox_infos[v]);
                        infer_ms = engine_->forwardFromDevice(view_outputs[v]);
                    }
                    else
                    {
                        cpu_pre_->process(views_to_process[v], cpu_input_buffer_, letterbox_infos[v]);
                        infer_ms = engine_->forward(cpu_input_buffer_, view_outputs[v]);
                    }
                }
                else if (engine_)
                {
                    cpu_pre_->process(views_to_process[v], cpu_input_buffer_, letterbox_infos[v]);
                    infer_ms = engine_->forward(cpu_input_buffer_, view_outputs[v]);
                }
                total_infer_ms += infer_ms;
            }
        }

        auto array_msg = std::make_unique<astro_perception::msg::PlantDetectionArray>();

        for (size_t v = 0; v < num_views; ++v)
        {
            const auto &info = letterbox_infos[v];
            const auto &outputs = view_outputs[v];

            // 3. Multi-Task Decoding
            std::vector<Detection> raw_detections;
            if (!outputs.empty())
            {
                post_->decode(outputs, info, raw_detections);
            }

            // 4. ByteTrack Multi-Object Tracking
            ByteTracker *cur_tracker = (v == 0) ? tracker1_.get() : tracker2_.get();
            PrecisionSprayController *cur_spray = (v == 0) ? spray_controller1_.get() : spray_controller2_.get();

            std::vector<TrackedObject> tracked_objs = cur_tracker->update(raw_detections);

            // 5. Precision Spray Evaluation & Actuation Status
            for (auto &obj : tracked_objs)
            {
                SprayDecision decision = cur_spray->evaluate(obj, frame_index_);
                bool triggered = (decision == SprayDecision::Spray);
                bool blocked = (decision == SprayDecision::SpatiallyLocked);

                astro_perception::msg::PlantDetection det;
                det.track_id = obj.track_id;
                det.camera_id = static_cast<int32_t>(v);
                det.class_id = obj.class_id;
                det.score = obj.score;
                det.spray_triggered = triggered;
                det.lockout_blocked = blocked;

                det.bbox.x_offset = static_cast<uint32_t>(std::max(0.0f, obj.box.x));
                det.bbox.y_offset = static_cast<uint32_t>(std::max(0.0f, obj.box.y));
                det.bbox.width = static_cast<uint32_t>(std::max(0.0f, obj.box.width));
                det.bbox.height = static_cast<uint32_t>(std::max(0.0f, obj.box.height));
                det.bbox.do_rectify = false;

                det.root.x = obj.root.x;
                det.root.y = obj.root.y;
                det.root.confidence = obj.root.confidence;
                det.root.valid = obj.root.valid;

                // Extract mask contour
                if (enable_masks_ && !obj.mask.empty())
                {
                    std::vector<std::vector<cv::Point>> contours;
                    cv::findContours(obj.mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                    if (!contours.empty())
                    {
                        auto max_it = std::max_element(contours.begin(), contours.end(),
                            [](const std::vector<cv::Point> &c1, const std::vector<cv::Point> &c2) {
                                return cv::contourArea(c1) < cv::contourArea(c2);
                            });
                        const auto &cnt = *max_it;
                        int bx = static_cast<int>(obj.box.x);
                        int by = static_cast<int>(obj.box.y);
                        det.mask_contour.reserve(cnt.size() * 4);
                        for (const auto &pt : cnt)
                        {
                            uint16_t gx = static_cast<uint16_t>(std::clamp(bx + pt.x, 0, 65535));
                            uint16_t gy = static_cast<uint16_t>(std::clamp(by + pt.y, 0, 65535));
                            det.mask_contour.push_back(static_cast<uint8_t>(gx & 0xFF));
                            det.mask_contour.push_back(static_cast<uint8_t>((gx >> 8) & 0xFF));
                            det.mask_contour.push_back(static_cast<uint8_t>(gy & 0xFF));
                            det.mask_contour.push_back(static_cast<uint8_t>((gy >> 8) & 0xFF));
                        }
                    }
                }

                array_msg->detections.push_back(det);
            }

            // Render HUD overlay if requested
            if (publish_annotated_image_)
            {
                double view_infer = do_batch2 ? (total_infer_ms / 2.0) : total_infer_ms;
                renderHudOverlay(views_to_process[v], tracked_objs, static_cast<int>(v), view_infer, current_fps_);
            }
        }

        auto t_end = std::chrono::steady_clock::now();
        float total_pipeline_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();

        // Sync audited true spray counts from controllers
        total_sprayed_count_ = spray_controller1_->getTotalSprayedCount() + spray_controller2_->getTotalSprayedCount();
        total_blocked_count_ = spray_controller1_->getDuplicateSuppressedCount() + spray_controller2_->getDuplicateSuppressedCount();

        // 6. Publish /astro/detections Topic
        array_msg->header.stamp = this->now();
        array_msg->header.frame_id = "camera_optical_frame";
        array_msg->inference_ms = static_cast<float>(total_infer_ms);
        array_msg->total_pipeline_ms = total_pipeline_ms;
        int32_t active_tracks_count = static_cast<int32_t>(array_msg->detections.size());
        array_msg->active_tracks = active_tracks_count;
        array_msg->unique_sprayed = total_sprayed_count_;
        array_msg->duplicates_blocked = total_blocked_count_;

        pub_detections_->publish(std::move(array_msg));

        // 7. Publish /astro/annotated_image Topic (RViz2 / Web Monitoring)
        if (publish_annotated_image_)
        {
            cv::Mat final_annotated;
            if (views_to_process.size() == 2)
            {
                // Stack vertically for dual display
                cv::vconcat(views_to_process[0], views_to_process[1], final_annotated);
            }
            else
            {
                final_annotated = views_to_process[0];
            }

            auto img_msg = std::make_unique<sensor_msgs::msg::Image>();
            img_msg->header.stamp = this->now();
            img_msg->header.frame_id = "camera_optical_frame";
            img_msg->height = final_annotated.rows;
            img_msg->width = final_annotated.cols;
            img_msg->encoding = "bgr8";
            img_msg->is_bigendian = false;
            img_msg->step = static_cast<sensor_msgs::msg::Image::_step_type>(final_annotated.cols * 3);
            size_t img_bytes = static_cast<size_t>(final_annotated.rows * img_msg->step);
            img_msg->data.resize(img_bytes);
            std::memcpy(img_msg->data.data(), final_annotated.data, img_bytes);

            pub_image_->publish(std::move(img_msg));
        }

        // 8. Publish /astro/telemetry Topic (JSON format)
        auto telem_msg = std::make_unique<std_msgs::msg::String>();
        std::ostringstream ss;
        ss << "{"
           << "\"frame\":" << frame_index_ << ","
           << "\"fps\":" << std::fixed << std::setprecision(1) << current_fps_ << ","
           << "\"infer_ms\":" << std::setprecision(2) << total_infer_ms << ","
           << "\"pipeline_ms\":" << std::setprecision(2) << total_pipeline_ms << ","
           << "\"mode\":\"" << camera_mode_ << "\","
           << "\"batch_size\":" << batch_size_ << ","
           << "\"active_tracks\":" << active_tracks_count << ","
           << "\"sprayed\":" << total_sprayed_count_ << ","
           << "\"blocked\":" << total_blocked_count_
           << "}";
        telem_msg->data = ss.str();
        pub_telemetry_->publish(std::move(telem_msg));
    }

} // namespace astro

RCLCPP_COMPONENTS_REGISTER_NODE(astro::AstroPerceptionComponent)
