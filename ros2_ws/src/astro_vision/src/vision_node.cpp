// Threaded single and dual-camera vision node implementation.

#include "astro_vision/vision_node.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <pwd.h>
#include <sstream>
#include <unistd.h>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace astro
{
    static double msSince(Clock::time_point t0, Clock::time_point t1 = Clock::now())
    {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    static int64_t steadyNs(Clock::time_point t)
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    }

    // limits for trigger lines sent by the app
    constexpr float kMinTriggerRatio = 0.10f;
    constexpr float kMaxTriggerRatio = 0.95f;
    constexpr std::size_t kMaxCameras = 8;
    constexpr int kStartRetryS = 3; // a missing model or camera is tried again this often (USB cameras can appear late)
    constexpr double kFpsStaleMs = 1000.0; // fps() reports 0 once a camera has sent nothing for this long
    constexpr auto kReopenAfter = std::chrono::seconds(2); // a silent live camera is opened again this often
    // A camera without a new frame for this long pauses /sprayer/targets, which is also the spray control's
    // vision heartbeat: spraying stops instead of going on with one side of the boom blind.
    constexpr double kCameraTimeoutMs = 500.0;

    // CameraWorker

    CameraWorker::CameraWorker(std::string name, std::string open_spec, bool is_file, bool realtime,
                               rclcpp::Clock::SharedPtr clock, rclcpp::Logger logger)
        : name_(std::move(name)), spec_(std::move(open_spec)), is_file_(is_file), realtime_(realtime),
          clock_(std::move(clock)), logger_(std::move(logger)) {}

    CameraWorker::~CameraWorker() { stop(); }

    bool CameraWorker::start()
    {
        if (!open(false))
            return false;
        if (is_file_)
        {
            double f = cap_.get(cv::CAP_PROP_FPS);
            file_fps_ = (f > 1.0 && f < 1000.0) ? f : 30.0;
        }
        running_ = true;
        thread_ = std::thread(&CameraWorker::loop, this);
        return true;
    }

    bool CameraWorker::open(bool quiet)
    {
        // spec_: candidates separated by '\n', tried in order. "v4l2:<idx>|<w>|<h>|<fps>" = direct V4L2 MJPG,
        // a file path for files, anything else = GStreamer pipeline.
        std::stringstream ss(spec_);
        std::string cand;
        while (std::getline(ss, cand))
        {
            if (cand.empty())
                continue;
            bool ok = false;
            if (is_file_)
                ok = cap_.open(cand);
            else if (cand.rfind("v4l2:", 0) == 0)
            {
                std::stringstream p(cand.substr(5));
                std::string dev_tok, tok;
                std::getline(p, dev_tok, '|');
                std::vector<int> v;
                while (std::getline(p, tok, '|'))
                    v.push_back(std::stoi(tok));
                const bool is_idx = !dev_tok.empty() && std::all_of(dev_tok.begin(), dev_tok.end(), ::isdigit);
                ok = is_idx ? cap_.open(std::stoi(dev_tok), cv::CAP_V4L2) : cap_.open(dev_tok, cv::CAP_V4L2);
                if (ok)
                {
                    cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
                    cap_.set(cv::CAP_PROP_FRAME_WIDTH, v.at(0));
                    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, v.at(1));
                    cap_.set(cv::CAP_PROP_FPS, v.at(2));
                    cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
                }
            }
            else
                ok = cap_.open(cand, cv::CAP_GSTREAMER);
            if (ok && cap_.isOpened())
            {
                RCLCPP_INFO(logger_, "[%s] opened: %s", name_.c_str(), cand.c_str());
                return true;
            }
            if (!quiet)
                RCLCPP_WARN(logger_, "[%s] could not open: %s", name_.c_str(), cand.c_str());
        }
        return false;
    }

    void CameraWorker::stop()
    {
        running_ = false;
        cv_taken_.notify_all();
        cv_new_.notify_all();
        if (thread_.joinable())
            thread_.join();
        if (cap_.isOpened())
            cap_.release();
    }

    void CameraWorker::loop()
    {
        uint64_t seq = 0, frames_since_open = 0;
        auto t_prev = Clock::now();
        auto next_due = Clock::now();
        auto last_alive = Clock::now(); // newest frame or (re)open
        bool lost = false;
        while (running_)
        {
            cv::Mat frame; // fresh buffer per frame: consumers keep shallow copies safely
            if (!cap_.read(frame) || frame.empty())
            {
                if (is_file_ && loop_ && frames_since_open > 0 && cap_.set(cv::CAP_PROP_POS_FRAMES, 0))
                {
                    RCLCPP_INFO(logger_, "%s: end of video, starting again (video_loop).", name_.c_str());
                    frames_since_open = 0;
                    next_due = Clock::now();
                    continue;
                }
                if (is_file_)
                    break;
                if (Clock::now() - last_alive >= kReopenAfter) // live camera silent: cable, USB reset, stream ended
                {
                    if (!lost)
                        RCLCPP_WARN(logger_, "[%s] no picture: opening the camera again every %ld s", name_.c_str(),
                                    static_cast<long>(kReopenAfter.count()));
                    lost = true;
                    cap_.release();
                    open(true);
                    last_alive = Clock::now();
                    continue;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            if (lost)
                RCLCPP_INFO(logger_, "[%s] picture is back", name_.c_str());
            lost = false;
            last_alive = Clock::now();
            ++frames_since_open;
            if (is_file_ && realtime_)
            {
                next_due += std::chrono::microseconds(static_cast<int64_t>(1e6 / file_fps_));
                std::this_thread::sleep_until(next_due);
            }
            CameraFrame f{frame, clock_->now(), Clock::now(), ++seq};
            {
                std::unique_lock<std::mutex> lk(mtx_);
                if (is_file_ && !realtime_) // lockstep: offline runs process every frame
                {
                    cv_taken_.wait(lk, [&] { return !running_ || taken_seq_ >= latest_.seq; });
                    f.stamp = clock_->now(); // a file frame is "captured" when handed over, not when pre-read
                    f.t_capture = Clock::now();
                }
                latest_ = f;
            }
            last_frame_ns_ = steadyNs(f.t_capture);
            cv_new_.notify_all();
            const double dt = msSince(t_prev, f.t_capture);
            t_prev = f.t_capture;
            if (dt > 0.0)
                fps_ = 0.9 * fps_ + 0.1 * (1000.0 / dt);
        }
        finished_ = true;
        cv_new_.notify_all();
    }

    double CameraWorker::msSinceFrame() const
    {
        const int64_t t = last_frame_ns_;
        return t == 0 ? std::numeric_limits<double>::infinity() : (steadyNs(Clock::now()) - t) / 1e6;
    }

    double CameraWorker::fps() const { return msSinceFrame() < kFpsStaleMs ? fps_.load() : 0.0; }

    bool CameraWorker::next(uint64_t after_seq, std::chrono::milliseconds timeout, CameraFrame &out)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_new_.wait_for(lk, timeout, [&] { return latest_.seq > after_seq || finished_ || !running_; });
        if (latest_.seq <= after_seq)
            return false;
        out = latest_;
        taken_seq_ = latest_.seq;
        lk.unlock();
        cv_taken_.notify_all();
        return true;
    }

    // FrameRecorder

    FrameRecorder::FrameRecorder(const std::string &dir, const std::string &name, double fps)
        : dir_(dir), name_(name), fps_(fps)
    {
        fs::create_directories(dir_);
        csv_.open(fs::path(dir_) / (name_ + "_timestamps.csv"));
        csv_ << "frame,seq,ros_stamp_ns\n";
        thread_ = std::thread(&FrameRecorder::loop, this);
    }

    FrameRecorder::~FrameRecorder()
    {
        running_ = false;
        cv_.notify_all();
        if (thread_.joinable())
            thread_.join();
        if (writer_.isOpened())
            writer_.release();
    }

    void FrameRecorder::push(const CameraFrame &f)
    {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (queue_.size() >= 8) // encoder behind: drop instead of stalling perception
            {
                ++dropped_;
                return;
            }
            queue_.push_back(f);
        }
        cv_.notify_one();
    }

    void FrameRecorder::loop()
    {
        while (true)
        {
            CameraFrame f;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&] { return !queue_.empty() || !running_; });
                if (queue_.empty())
                    return; // stopped and drained
                f = queue_.front();
                queue_.pop_front();
            }
            if (!writer_.isOpened())
                writer_.open((fs::path(dir_) / (name_ + ".avi")).string(), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                             fps_, f.image.size());
            writer_.write(f.image);
            csv_ << written_ << "," << f.seq << "," << f.stamp.nanoseconds() << "\n";
            ++written_;
        }
    }

    // VisionNode

    VisionNode::VisionNode(const rclcpp::NodeOptions &options)
        : Node("astro_vision_node", options)
    {
        declareAndReadParameters();

        pub_detections_ = create_publisher<astro_vision::msg::PlantDetectionArray>("/astro/detections", rclcpp::QoS(10));
        pub_actuation_ = create_publisher<astro_vision::msg::ActuationEvent>("/astro/actuation", rclcpp::QoS(50).reliable());
        pub_image_ = create_publisher<sensor_msgs::msg::Image>("/astro/annotated_image", rclcpp::SensorDataQoS());
        pub_view_ = create_publisher<sensor_msgs::msg::CompressedImage>("/astro/camera_view/compressed",
                                                                         rclcpp::SensorDataQoS());
        pub_telemetry_ = create_publisher<std_msgs::msg::String>("/astro/telemetry", rclcpp::QoS(10));
        pub_spray_targets_ = create_publisher<sprayer_msgs::msg::SprayTargetArray>("/sprayer/targets", rclcpp::QoS(50).reliable());
        rclcpp::SubscriptionOptions latched_opts;
        latched_opts.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable; // Humble forbids intra-process + transient_local
        if (follow_app_target_mode_)
            sub_target_mode_ = create_subscription<std_msgs::msg::UInt8>(
                "/sprayer/target_mode", rclcpp::QoS(1).reliable().transient_local(),
                [this](const std_msgs::msg::UInt8 &m) { onTargetMode(m.data); }, latched_opts);
        if (follow_app_trigger_lines_)
            sub_trigger_lines_ = create_subscription<sprayer_msgs::msg::TriggerLineArray>(
                "/sprayer/config/trigger_lines", rclcpp::QoS(1).reliable().transient_local(),
                [this](const sprayer_msgs::msg::TriggerLineArray &m) { onTriggerLines(m); }, latched_opts);

        if (!startPipeline())
        {
            RCLCPP_ERROR(get_logger(), "Vision pipeline failed to start: trying again every %d s.", kStartRetryS);
            retry_timer_ = create_wall_timer(std::chrono::seconds(kStartRetryS), [this] {
                if (startPipeline())
                    retry_timer_->cancel();
            });
        }
    }

    bool VisionNode::startPipeline()
    {
        if ((!engine_ && !initEngine()) || !initCameras())
            return false;
        if (!timing_csv_.empty())
        {
            const std::string path = resolvePath(timing_csv_);
            fs::create_directories(fs::path(path).parent_path());
            timing_file_.open(path);
            timing_file_ << "seq,stamp_ns,views,capture_age_ms,preprocess_ms,inference_ms,postprocess_ms,total_ms,"
                            "detections,tracks,actuations,cam0_fps,cam1_fps\n";
            RCLCPP_INFO(get_logger(), "Logging step timings to %s", path.c_str());
        }

        running_ = true;
        proc_thread_ = std::thread(&VisionNode::processingLoop, this);
        if (viz_rate_hz_ > 0.0)
            draw_thread_ = std::thread(&VisionNode::drawingLoop, this);
        telemetry_timer_ = create_wall_timer(std::chrono::seconds(1), [this] { publishTelemetry(); });
        const std::string backend_desc = std::string(engine_->backendName()) + " [" + engine_->deviceName() + "]";
        const std::string pass_desc = use_batch2_ ? ("one batch-2 " + backend_desc + " pass per step")
                                                  : ("one " + backend_desc + " pass per view");
        RCLCPP_INFO(get_logger(), "Vision node running: %d view(s), %s, targets=[%s]", n_views_,
                    pass_desc.c_str(),
                    [&] { std::string s; for (auto &t : target_classes_) s += (s.empty() ? "" : ",") + t; return s; }().c_str());
        return true;
    }

    VisionNode::~VisionNode()
    {
        running_ = false;
        viz_cv_.notify_all();
        for (auto &c : cameras_)
            c->stop();
        if (proc_thread_.joinable())
            proc_thread_.join();
        if (draw_thread_.joinable())
            draw_thread_.join();
        recorders_.clear(); // flush videos
    }

    void VisionNode::declareAndReadParameters()
    {
        const char *env_root = std::getenv("ASTRO_WORKSPACE");
        workspace_root_ = declare_parameter<std::string>("workspace_root", env_root ? env_root : "");
        model_path_ = declare_parameter<std::string>("model_path", "weights/ASTROx_b2.fp16.xml");
        backend_ = declare_parameter<std::string>("backend", "auto");               // auto | tensorrt | openvino | opencv
        ov_device_ = declare_parameter<std::string>("ov_device", "GPU");            // GPU | NPU | CPU | AUTO
        ov_cache_dir_ = declare_parameter<std::string>("ov_cache_dir", "~/.cache/astro_ov");
        camera_mode_ = declare_parameter<std::string>("camera_mode", "single"); // single | dual | stacked
        source_ = declare_parameter<std::string>("source", "0");
        source2_ = declare_parameter<std::string>("source2", "1");
        camera_width_ = declare_parameter<int>("camera_width", 1280);
        camera_height_ = declare_parameter<int>("camera_height", 720);
        camera_fps_ = declare_parameter<double>("camera_fps", 30.0);
        camera_format_ = declare_parameter<std::string>("camera_format", "mjpeg"); // mjpeg | yuyv
        hw_decode_ = declare_parameter<std::string>("hw_decode", "auto");          // auto | on | off (Jetson MJPEG)
        video_realtime_ = declare_parameter<bool>("video_realtime", false);
        video_loop_ = declare_parameter<bool>("video_loop", false); // files only: play again from the start
        batch_size_ = declare_parameter<int>("batch_size", 0); // 0 = auto (batch 2 when the engine allows), 1, 2
        use_gpu_preprocess_ = declare_parameter<bool>("use_gpu_preprocess", true);
        enable_masks_ = declare_parameter<bool>("enable_masks", false); // roots + boxes need no masks
        publish_contours_ = declare_parameter<bool>("publish_contours", false);
        conf_thresh_ = static_cast<float>(declare_parameter<double>("conf_thresh", 0.25));
        iou_thresh_ = static_cast<float>(declare_parameter<double>("iou_thresh", 0.60));
        track_low_thresh_ = static_cast<float>(declare_parameter<double>("track_low_thresh", 0.10));
        enable_task_ = declare_parameter<bool>("enable_task", true);
        target_classes_ = declare_parameter<std::vector<std::string>>("target_classes", std::vector<std::string>{"weed"});
        follow_app_target_mode_ = declare_parameter<bool>("follow_app_target_mode", true); // /sprayer/target_mode
        task_cfg_.trigger_y_ratio = static_cast<float>(declare_parameter<double>("trigger_line_ratio", 0.65));
        follow_app_trigger_lines_ = declare_parameter<bool>("follow_app_trigger_lines", true); // /sprayer/config/trigger_lines
        trigger_ratio_.assign(kMaxCameras, task_cfg_.trigger_y_ratio);
        task_cfg_.band_height_px = static_cast<float>(declare_parameter<double>("trigger_band_px", 45.0));
        task_cfg_.lockout_radius_px = static_cast<float>(declare_parameter<double>("lockout_radius_px", 75.0));
        task_cfg_.lockout_frame_window = declare_parameter<int>("lockout_frames", 90);
        task_cfg_.weed_only = true; // the node maps target_classes onto the controller's target flag
        for (int c = 0; c < 2; ++c)
            homography_.push_back(declare_parameter<std::vector<double>>(
                "cam" + std::to_string(c) + "_homography", std::vector<double>{0.0}));
        viz_rate_hz_ = declare_parameter<double>("viz_rate_hz", 5.0);
        viz_scale_ = declare_parameter<double>("viz_scale", 0.5);
        timing_csv_ = declare_parameter<std::string>("timing_csv", "");
        record_dir_ = declare_parameter<std::string>("record_dir", "");
        frame_id_prefix_ = declare_parameter<std::string>("frame_id_prefix", "astro_cam");

        // Legacy mode names
        if (camera_mode_ == "dual_usb" || camera_mode_ == "dual_csi")
            camera_mode_ = "dual";
        if (camera_mode_ == "video")
            camera_mode_ = "single";
        for (auto &h : homography_) // YAML cannot type an empty list: [0.0] (or []) means "not calibrated"
        {
            if (h.size() == 9)
                continue;
            if (h.size() > 1)
                RCLCPP_WARN(get_logger(), "camN_homography needs 9 values (row-major 3x3); ignoring");
            h.clear();
        }
    }

    std::string VisionNode::resolvePath(const std::string &p) const
    {
        if (p.empty())
            return p;
        if (p[0] == '~' && (p.size() == 1 || p[1] == '/'))
        {
            const char *home = std::getenv("HOME");
            if (!home || !*home)
            {
                if (const struct passwd *pw = ::getpwuid(::getuid()))
                    home = pw->pw_dir;
            }
            if (home && *home)
                return (fs::path(home) / p.substr(p.size() == 1 ? 1 : 2)).string();
        }
        if (fs::path(p).is_absolute() || workspace_root_.empty())
            return p;
        return (fs::path(workspace_root_) / p).string();
    }

    bool VisionNode::initEngine()
    {
        std::string path = resolvePath(model_path_);
        if (!fs::exists(path))
        {
            RCLCPP_ERROR(get_logger(), "Model not found: %s (set model_path / workspace_root)", path.c_str());
            return false;
        }

        auto to_lower = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        };
        const std::string backend_req = to_lower(backend_);
        const std::string ext = to_lower(fs::path(path).extension().string());

        EngineBackend selected = EngineBackend::TensorRT;
        if (backend_req == "auto" || backend_req.empty())
        {
            if (ext == ".engine")
                selected = EngineBackend::TensorRT;
            else if (ext == ".xml")
            {
#if defined(HAS_OPENVINO)
                selected = EngineBackend::OpenVINO;
#else
                const fs::path p(path);
                std::string onnx_fallback;
                for (const auto &cand : {p.parent_path() / "ASTROx.onnx",
                                         p.parent_path() / ".." / "weights" / "ASTROx.onnx",
                                         fs::path(resolvePath("weights/ASTROx.onnx"))})
                {
                    if (!cand.empty() && fs::exists(cand))
                    {
                        onnx_fallback = cand.lexically_normal().string();
                        break;
                    }
                }
                if (!onnx_fallback.empty())
                {
                    RCLCPP_WARN(get_logger(),
                                "Binary built without OpenVINO; falling back to OpenCV_ONNX CPU with %s "
                                "(run ./deploy.sh setup && ./deploy.sh build for OpenVINO GPU/NPU/CPU)",
                                onnx_fallback.c_str());
                    path = onnx_fallback;
                    selected = EngineBackend::OpenCV_ONNX;
                }
                else
                {
                    selected = EngineBackend::OpenVINO;
                }
#endif
            }
            else if (ext == ".onnx")
            {
#if defined(HAS_OPENVINO)
                selected = EngineBackend::OpenVINO;
#else
                selected = EngineBackend::OpenCV_ONNX;
#endif
            }
            else
            {
                RCLCPP_ERROR(get_logger(), "Unsupported model extension '%s' for backend='auto' (expected .engine, .xml, or .onnx)",
                             ext.c_str());
                return false;
            }
        }
        else if (backend_req == "tensorrt")
            selected = EngineBackend::TensorRT;
        else if (backend_req == "openvino")
            selected = EngineBackend::OpenVINO;
        else if (backend_req == "opencv" || backend_req == "opencv_onnx" || backend_req == "opencv_dnn")
            selected = EngineBackend::OpenCV_ONNX;
        else
        {
            RCLCPP_ERROR(get_logger(), "Unknown backend '%s' (expected: auto | tensorrt | openvino | opencv)",
                         backend_.c_str());
            return false;
        }

        const std::string cache_dir = resolvePath(ov_cache_dir_);
        engine_ = std::make_unique<InferenceEngine>();
        if (!engine_->init(path, selected, ov_device_, cache_dir))
        {
            RCLCPP_ERROR(get_logger(), "Failed to load model: %s (backend=%s, ov_device=%s)",
                         path.c_str(), backend_.c_str(), ov_device_.c_str());
            engine_.reset(); // the next start tries again
            return false;
        }
        engine_->setDownloadMasks(enable_masks_);
        const int nc = engine_->numClasses();
        post_ = std::make_unique<MultiTaskPostprocessor>(std::min(conf_thresh_, track_low_thresh_), iou_thresh_,
                                                         enable_masks_, nc);
        std::string names;
        for (int c = 0; c < nc; ++c)
            names += (c ? ", " : "") + post_->classNames()[c] + (isTarget(c) ? " (target)" : "");
        RCLCPP_INFO(get_logger(), "Model %s: %s (%s), input %dx%d, max batch %d, classes: %s", path.c_str(),
                    engine_->backendName(), engine_->deviceName().c_str(), engine_->getInputWidth(),
                    engine_->getInputHeight(), engine_->maxBatchSize(), names.c_str());
        return true;
    }

    std::string VisionNode::openSpec(const std::string &source, int index, bool &is_file) const
    {
        is_file = false;
        const std::string W = std::to_string(camera_width_), H = std::to_string(camera_height_),
                          F = std::to_string(static_cast<int>(camera_fps_));
        const std::string sink = " ! appsink drop=true max-buffers=1 sync=false";
        if (source.rfind("gst:", 0) == 0)
            return source.substr(4);
        const std::string file = resolvePath(source);
        if (!file.empty() && fs::exists(file) && fs::is_regular_file(file))
        {
            is_file = true;
            return file;
        }
        if (source.rfind("csi:", 0) == 0)
            return "nvarguscamerasrc sensor-id=" + source.substr(4) + " ! video/x-raw(memory:NVMM), width=" + W +
                   ", height=" + H + ", framerate=" + F + "/1, format=NV12 ! nvvidconv ! video/x-raw, format=BGRx"
                   " ! videoconvert ! video/x-raw, format=BGR" + sink;

        std::string dev_spec = std::to_string(index);
        std::string dev_path = "/dev/video" + dev_spec;
        if (!source.empty() && std::all_of(source.begin(), source.end(), ::isdigit))
        {
            dev_spec = source;
            dev_path = "/dev/video" + source;
        }
        else if (source.rfind("/dev/", 0) == 0) // /dev/videoN, /dev/v4l/by-path/*, /dev/v4l/by-id/*
        {
            dev_spec = source;
            dev_path = source;
        }
        const std::string src = "v4l2src device=" + dev_path + " io-mode=2";
        std::vector<std::string> c;
#if defined(__aarch64__)
        const bool jetson = true;
#else
        const bool jetson = false;
#endif
        if (camera_format_ == "yuyv")
            c.push_back(src + " ! video/x-raw, format=YUY2, width=" + W + ", height=" + H + ", framerate=" + F +
                        "/1 ! videoconvert ! video/x-raw, format=BGR" + sink);
        else
        {
            const std::string caps = " ! image/jpeg, width=" + W + ", height=" + H + ", framerate=" + F + "/1";
            if (jetson && hw_decode_ != "off") // NVJPG hardware decoder: frees the ARM cores
                c.push_back(src + caps + " ! nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw, format=BGRx"
                                         " ! videoconvert ! video/x-raw, format=BGR" + sink);
            if (hw_decode_ != "on")
                c.push_back(src + caps + " ! jpegdec ! videoconvert ! video/x-raw, format=BGR" + sink);
        }
        c.push_back("v4l2:" + dev_spec + "|" + W + "|" + H + "|" + F);
        std::string spec;
        for (auto &s : c)
            spec += s + "\n";
        return spec;
    }

    bool VisionNode::initCameras()
    {
        stacked_ = (camera_mode_ == "stacked");
        const int n_sources = (camera_mode_ == "dual") ? 2 : 1;
        n_views_ = (camera_mode_ == "single") ? 1 : 2;
        const std::vector<std::string> sources = {source_, source2_};
        std::vector<std::unique_ptr<CameraWorker>> cams; // all or none: leaving early closes the ones already open
        std::vector<bool> is_file(n_sources, false);
        for (int i = 0; i < n_sources; ++i)
        {
            bool file = false;
            const std::string spec = openSpec(sources[i], i, file);
            auto w = std::make_unique<CameraWorker>("cam" + std::to_string(i), spec, file, video_realtime_,
                                                    get_clock(), get_logger());
            w->setLoop(video_loop_ && file); // before start(): the capture thread reads it
            if (!w->start())
            {
                RCLCPP_ERROR(get_logger(), "Camera/source %d could not be opened: %s", i, sources[i].c_str());
                return false;
            }
            is_file[i] = file;
            cams.push_back(std::move(w));
        }
        cameras_ = std::move(cams);
        for (int i = 0; i < n_sources && !record_dir_.empty(); ++i)
            recorders_.push_back(std::make_unique<FrameRecorder>(resolvePath(record_dir_), "cam" + std::to_string(i),
                                                                 is_file[i] ? 30.0 : camera_fps_));

        const int net_w = engine_->getInputWidth(), net_h = engine_->getInputHeight();
        cpu_pre_ = std::make_unique<ImagePreprocessor>(net_w, net_h);
        if (use_gpu_preprocess_ && engine_->isTensorRTScaled())
        {
            for (int v = 0; v < n_views_; ++v)
            {
                auto g = std::make_unique<GpuPreprocessor>(net_w, net_h);
                if (!g->init(engine_->cudaStream()))
                {
                    RCLCPP_WARN(get_logger(), "CUDA preprocessing unavailable (%s): CPU letterbox", g->lastError().c_str());
                    gpu_pre_.clear();
                    break;
                }
                gpu_pre_.push_back(std::move(g));
            }
            if (!gpu_pre_.empty())
                RCLCPP_INFO(get_logger(), "CUDA preprocessing: %s", gpu_pre_[0]->selfTestReport().c_str());
        }
        const bool batch_capable = engine_->isTensorRTScaled() || engine_->isOpenVINO();
        use_batch2_ = n_views_ == 2 && batch_capable && engine_->maxBatchSize() >= 2 && batch_size_ != 1;
        if (n_views_ == 2 && !use_batch2_ && batch_size_ == 2)
            RCLCPP_WARN(get_logger(), "batch_size 2 requested but the model's max batch is %d: export with --batch 2",
                        engine_->maxBatchSize());

        // masks on the GPU only with TensorRT, while the proto is still on the device
        use_gpu_masks_ = enable_masks_ && engine_->isTensorRTScaled() && !gpu_pre_.empty() &&
                         (use_batch2_ || (n_views_ == 1 && !stacked_));
        if (use_gpu_masks_)
        {
            post_->setGpuMasks(true);          // store coeffs on dets, skip the CPU mask build
            engine_->setDownloadMasks(false);  // proto stays on device; no D2H
            RCLCPP_INFO(get_logger(), "GPU instance-mask decode enabled (device proto).");
        }

        for (int v = 0; v < n_views_; ++v)
        {
            trackers_.push_back(std::make_unique<ByteTracker>(60, conf_thresh_, 0.45f, 0.35f, track_low_thresh_));
            auto cfg = task_cfg_;
            cfg.view_idx = v; // names the camera in the [spray] log line
            tasks_.push_back(std::make_unique<PrecisionSprayController>(cfg));
            task_ready_.push_back(false);
        }
        return true;
    }

    bool VisionNode::isTarget(int class_id) const
    {
        if (!post_ || class_id < 0 || class_id >= post_->numClasses())
            return false;
        const std::string &n = post_->classNames()[class_id];
        std::lock_guard<std::mutex> lk(target_mtx_);
        for (const auto &t : target_classes_) // exact or substring ("weed" matches legacy "weed_small_leaf")
            if (!t.empty() && (n == t || n.find(t) != std::string::npos))
                return true;
        return false;
    }

    void VisionNode::onTargetMode(uint8_t mode)
    {
        if (mode > 1)
        {
            RCLCPP_WARN(get_logger(), "/sprayer/target_mode %u ignored (0 weed, 1 crop).", mode);
            return;
        }
        const std::string target = mode == 1 ? "crop" : "weed";
        std::lock_guard<std::mutex> lk(target_mtx_);
        if (target_classes_.size() == 1 && target_classes_[0] == target)
            return;
        target_classes_ = {target};
        RCLCPP_INFO(get_logger(), "Target classes set by the app: [%s]", target.c_str());
    }

    void VisionNode::onTriggerLines(const sprayer_msgs::msg::TriggerLineArray &m)
    {
        std::lock_guard<std::mutex> lk(trigger_mtx_);
        for (const auto &line : m.lines)
        {
            if (line.camera_id >= trigger_ratio_.size() || !std::isfinite(line.y_ratio) ||
                line.y_ratio < kMinTriggerRatio || line.y_ratio > kMaxTriggerRatio)
            {
                RCLCPP_WARN(get_logger(), "Trigger line for camera %u ignored: %.3f is out of range (%.2f - %.2f)",
                            line.camera_id, line.y_ratio, kMinTriggerRatio, kMaxTriggerRatio);
                continue;
            }
            if (trigger_ratio_[line.camera_id] != line.y_ratio)
                RCLCPP_INFO(get_logger(), "Trigger line for camera %u set to %.2f", line.camera_id, line.y_ratio);
            trigger_ratio_[line.camera_id] = line.y_ratio;
        }
    }

    float VisionNode::triggerRatio(int cam) const
    {
        std::lock_guard<std::mutex> lk(trigger_mtx_);
        return cam >= 0 && cam < static_cast<int>(trigger_ratio_.size()) ? trigger_ratio_[cam] : task_cfg_.trigger_y_ratio;
    }

    std::optional<cv::Point2d> VisionNode::toGround(int cam, float x, float y) const
    {
        if (cam < 0 || cam >= static_cast<int>(homography_.size()) || homography_[cam].size() != 9)
            return std::nullopt;
        const auto &h = homography_[cam];
        const double w = h[6] * x + h[7] * y + h[8];
        if (std::abs(w) < 1e-12)
            return std::nullopt;
        return cv::Point2d((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w);
    }

    void VisionNode::runInference(std::vector<View> &views, double &pre_ms, double &infer_ms)
    {
        pre_ms = infer_ms = 0.0;
        const bool trt = engine_->isTensorRTScaled();
        if (trt && !gpu_pre_.empty())
        {
            if (views.size() == 2 && use_batch2_)
            {
                auto t0 = Clock::now();
                bool ok = true;
                for (size_t i = 0; i < 2; ++i) // enqueue both letterboxes into the batch slots, no sync
                    ok = ok && gpu_pre_[i]->process(views[i].image, engine_->inputDeviceBuffer(static_cast<int>(i)),
                                                    views[i].info, false);
                pre_ms = msSince(t0);
                if (!ok)
                    throw std::runtime_error("GPU preprocessing failed: " + gpu_pre_[0]->lastError());
                std::vector<std::map<std::string, std::vector<float>>> outs;
                auto t1 = Clock::now();
                engine_->forwardBatchFromDevice(2, outs); // one sync: preprocessing + TensorRT + download
                infer_ms = msSince(t1);
                for (size_t i = 0; i < 2; ++i)
                    views[i].outputs = std::move(outs[i]);
                return;
            }
            for (auto &v : views)
            {
                auto t0 = Clock::now();
                if (!gpu_pre_[std::min<size_t>(v.cam, gpu_pre_.size() - 1)]->process(v.image, engine_->inputDeviceBuffer(0),
                                                                                       v.info, false))
                    throw std::runtime_error("GPU preprocessing failed");
                pre_ms += msSince(t0);
                auto t1 = Clock::now();
                engine_->forwardFromDevice(v.outputs);
                infer_ms += msSince(t1);
            }
            return;
        }
        if (views.size() == 2 && use_batch2_) // OpenVINO (or CPU-preprocessed TensorRT) batch-2 pass
        {
            const size_t in_floats = static_cast<size_t>(3) * engine_->getInputHeight() * engine_->getInputWidth();
            cpu_batch_input_.resize(2 * in_floats);
            auto t0 = Clock::now();
            for (size_t i = 0; i < 2; ++i)
            {
                cpu_pre_->process(views[i].image, cpu_slot_[i], views[i].info);
                std::memcpy(cpu_batch_input_.data() + i * in_floats, cpu_slot_[i].data(), in_floats * sizeof(float));
            }
            pre_ms = msSince(t0);
            std::vector<std::map<std::string, std::vector<float>>> outs;
            auto t1 = Clock::now();
            engine_->forwardBatch(cpu_batch_input_, 2, outs);
            infer_ms = msSince(t1);
            for (size_t i = 0; i < 2; ++i)
                views[i].outputs = std::move(outs[i]);
            return;
        }
        for (auto &v : views) // CPU letterbox (+ OpenVINO, TensorRT or OpenCV DNN)
        {
            auto t0 = Clock::now();
            cpu_pre_->process(v.image, cpu_input_, v.info);
            pre_ms += msSince(t0);
            auto t1 = Clock::now();
            engine_->forward(cpu_input_, v.outputs);
            infer_ms += msSince(t1);
        }
    }

    void VisionNode::processingLoop()
    {
        std::vector<uint64_t> last_seq(cameras_.size(), 0);
        std::vector<int64_t> view_frame(n_views_, 0);
        const auto frame_period = std::chrono::milliseconds(static_cast<int>(1000.0 / std::max(1.0, camera_fps_)));
        uint64_t seq = 0;

        while (running_ && rclcpp::ok())
        {
            std::vector<View> views;
            std::vector<CameraFrame> frames(cameras_.size());
            std::vector<bool> got(cameras_.size(), false);
            for (size_t c = 0; c < cameras_.size(); ++c)
            {
                const auto timeout = (c == 0) ? std::chrono::milliseconds(200) : frame_period / 2;
                got[c] = cameras_[c]->next(last_seq[c], timeout, frames[c]);
                if (got[c])
                    last_seq[c] = frames[c].seq;
            }
            if (std::none_of(got.begin(), got.end(), [](bool g) { return g; }))
            {
                if (std::all_of(cameras_.begin(), cameras_.end(), [](auto &c) { return c->finished(); }))
                {
                    RCLCPP_INFO(get_logger(), "All sources finished after %lu steps.", static_cast<unsigned long>(seq));
                    break;
                }
                continue;
            }
            const auto t_step = Clock::now();
            for (size_t c = 0; c < cameras_.size(); ++c)
            {
                if (!got[c])
                    continue;
                if (c < recorders_.size())
                    recorders_[c]->push(frames[c]);
                if (stacked_) // one frame holding two vertically stacked views
                {
                    const int h = frames[c].image.rows / 2;
                    for (int v = 0; v < 2; ++v)
                        views.push_back({v, frames[c].image.rowRange(v * h, (v + 1) * h), frames[c].stamp,
                                         frames[c].t_capture, {}, {}, {}, {}, {}});
                }
                else
                    views.push_back({static_cast<int>(c), frames[c].image, frames[c].stamp, frames[c].t_capture,
                                     {}, {}, {}, {}, {}});
            }

            double pre_ms = 0.0, infer_ms = 0.0;
            try
            {
                runInference(views, pre_ms, infer_ms);
            }
            catch (const std::exception &e)
            {
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Inference failed: %s", e.what());
                continue;
            }

            const auto t_post = Clock::now();
            auto msg = std::make_unique<astro_vision::msg::PlantDetectionArray>();
            int n_dets = 0, n_act = 0;
            sprayer_msgs::msg::SprayTargetArray spray_targets; // published every step, usually empty
            rclcpp::Time newest = views.front().stamp;
            auto oldest_capture = views.front().t_capture;
            for (auto &v : views)
            {
                std::vector<Detection> dets;
                if (!v.outputs.empty())
                {
                    post_->decode(v.outputs, v.info, dets);
                    if (use_gpu_masks_ && !dets.empty()) // masks from the device proto for this view's batch slot
                        gpu_pre_[0]->decodeMasks(engine_->outputDeviceBuffer1(static_cast<int>(&v - views.data())),
                                                 engine_->getInputHeight() / 4, engine_->getInputWidth() / 4,
                                                 v.info, dets);
                }
                v.outputs.clear();
                n_dets += static_cast<int>(dets.size());
                v.tracks = trackers_[v.cam]->update(dets);
                for (auto &t : v.tracks) // the controller's target flag = this node's target classes
                    t.is_weed = isTarget(t.class_id);

                v.decisions.assign(v.tracks.size(), SprayDecision::None);
                v.done.assign(v.tracks.size(), false);
                v.trigger_ratio = triggerRatio(v.cam);
                if (enable_task_)
                {
                    auto &task = *tasks_[v.cam];
                    task.setTriggerRatio(v.trigger_ratio);
                    if (!task_ready_[v.cam])
                    {
                        task.init(v.image.cols, v.image.rows);
                        task_ready_[v.cam] = true;
                    }
                    task.advanceFrame(v.tracks);
                    for (size_t k = 0; k < v.tracks.size(); ++k)
                    {
                        v.decisions[k] = task.evaluate(v.tracks[k], view_frame[v.cam]);
                        v.done[k] = v.decisions[k] != SprayDecision::None || task.isSprayed(v.tracks[k].track_id);
                    }
                }
                ++view_frame[v.cam];
                if (v.stamp > newest)
                    newest = v.stamp;
                oldest_capture = std::min(oldest_capture, v.t_capture);

                const std::string frame_id = frame_id_prefix_ + std::to_string(v.cam);
                for (size_t k = 0; k < v.tracks.size(); ++k)
                {
                    const auto &t = v.tracks[k];
                    astro_vision::msg::PlantDetection d;
                    d.capture_stamp = v.stamp;
                    d.camera_id = v.cam;
                    d.track_id = t.track_id;
                    d.class_id = t.class_id;
                    d.class_name = (t.class_id >= 0 && t.class_id < post_->numClasses()) ? post_->classNames()[t.class_id] : "";
                    d.score = t.score;
                    d.is_target = t.is_weed;
                    d.bbox.x_offset = static_cast<uint32_t>(std::max(0.0f, t.box.x));
                    d.bbox.y_offset = static_cast<uint32_t>(std::max(0.0f, t.box.y));
                    d.bbox.width = static_cast<uint32_t>(std::max(0.0f, t.box.width));
                    d.bbox.height = static_cast<uint32_t>(std::max(0.0f, t.box.height));
                    d.root.x = t.root.x;
                    d.root.y = t.root.y;
                    d.root.confidence = t.root.confidence;
                    d.root.valid = t.root.valid;
                    d.vx_px = t.vx;
                    d.vy_px = t.vy;
                    if (auto g = toGround(v.cam, t.root.x, t.root.y); g && t.root.valid)
                    {
                        d.ground_valid = true;
                        d.ground_x_mm = static_cast<float>(g->x);
                        d.ground_y_mm = static_cast<float>(g->y);
                    }
                    if (publish_contours_ && enable_masks_ && !t.mask.empty())
                    {
                        std::vector<std::vector<cv::Point>> contours;
                        cv::findContours(t.mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                        if (!contours.empty())
                        {
                            const auto &cnt = *std::max_element(contours.begin(), contours.end(), [](auto &a, auto &b) {
                                return cv::contourArea(a) < cv::contourArea(b);
                            });
                            d.mask_contour.reserve(cnt.size() * 4);
                            for (const auto &p : cnt)
                            {
                                const auto gx = static_cast<uint16_t>(std::clamp(static_cast<int>(t.box.x) + p.x, 0, 65535));
                                const auto gy = static_cast<uint16_t>(std::clamp(static_cast<int>(t.box.y) + p.y, 0, 65535));
                                for (uint16_t val : {gx, gy})
                                {
                                    d.mask_contour.push_back(static_cast<uint8_t>(val & 0xFF));
                                    d.mask_contour.push_back(static_cast<uint8_t>(val >> 8));
                                }
                            }
                        }
                    }
                    d.spray_triggered = v.decisions[k] == SprayDecision::Spray;
                    d.lockout_blocked = v.decisions[k] == SprayDecision::SpatiallyLocked;
                    if (d.spray_triggered)
                    {
                        astro_vision::msg::ActuationEvent ev;
                        ev.header.stamp = v.stamp;
                        ev.header.frame_id = frame_id;
                        ev.camera_id = v.cam;
                        ev.track_id = t.track_id;
                        ev.class_name = d.class_name;
                        ev.score = t.score;
                        ev.root_x_px = t.root.x;
                        ev.root_y_px = t.root.y;
                        ev.ground_valid = d.ground_valid;
                        ev.ground_x_mm = d.ground_x_mm;
                        ev.ground_y_mm = d.ground_y_mm;
                        ev.vx_px = t.vx;
                        ev.vy_px = t.vy;
                        pub_actuation_->publish(ev);
                        ++n_act;
                        sprayer_msgs::msg::SprayTarget st;
                        st.capture_stamp = v.stamp;
                        st.camera_id = static_cast<uint8_t>(v.cam);
                        st.track_id = t.track_id;
                        st.class_name = d.class_name;
                        st.score = t.score;
                        st.x_px = t.root.valid ? t.root.x : t.box.x + 0.5f * t.box.width; // no root: box bottom-centre
                        st.y_px = t.root.valid ? t.root.y : t.box.y + t.box.height;
                        spray_targets.targets.push_back(std::move(st));
                    }
                    msg->detections.push_back(std::move(d));
                }
            }
            const double post_ms = msSince(t_post);
            const double total_ms = msSince(t_step);
            const double age_ms = msSince(oldest_capture);

            int sprayed = 0, blocked = 0;
            for (auto &t : tasks_)
            {
                sprayed += t->getTotalSprayedCount();
                blocked += t->getDuplicateSuppressedCount();
            }
            msg->header.stamp = newest;
            msg->header.frame_id = frame_id_prefix_;
            msg->frame_seq = ++seq;
            msg->capture_age_ms = static_cast<float>(age_ms);
            msg->preprocess_ms = static_cast<float>(pre_ms);
            msg->inference_ms = static_cast<float>(infer_ms);
            msg->postprocess_ms = static_cast<float>(post_ms);
            msg->total_pipeline_ms = static_cast<float>(total_ms);
            msg->active_tracks = static_cast<int32_t>(msg->detections.size());
            msg->unique_sprayed = sprayed;
            msg->duplicates_blocked = blocked;
            const int n_tracks = msg->active_tracks;
            pub_detections_->publish(std::move(msg));
            spray_targets.header.stamp = newest;
            spray_targets.header.frame_id = frame_id_prefix_;
            const auto silent = std::find_if(cameras_.begin(), cameras_.end(),
                                             [](const auto &c) { return c->msSinceFrame() > kCameraTimeoutMs; });
            if (silent == cameras_.end())
                pub_spray_targets_->publish(spray_targets);
            else
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                     "cam%ld sends no picture: no spray targets (spraying blocked) until it is back",
                                     static_cast<long>(silent - cameras_.begin()));

            if (timing_file_.is_open())
                timing_file_ << seq << "," << newest.nanoseconds() << "," << views.size() << "," << std::fixed
                             << std::setprecision(3) << age_ms << "," << pre_ms << "," << infer_ms << "," << post_ms << ","
                             << total_ms << "," << n_dets << "," << n_tracks << "," << n_act << ","
                             << std::setprecision(1) << cameras_[0]->fps() << ","
                             << (cameras_.size() > 1 ? cameras_[1]->fps() : 0.0) << "\n";
            {
                std::lock_guard<std::mutex> lk(stats_mtx_);
                ++steps_;
                ++steps_window_;
                last_total_ms_ = total_ms;
                last_infer_ms_ = infer_ms;
                last_age_ms_ = age_ms;
                total_sprayed_ = sprayed;
                total_blocked_ = blocked;
            }

            if (viz_rate_hz_ > 0.0 && msSince(last_viz_) >= 1000.0 / viz_rate_hz_)
            {
                std::lock_guard<std::mutex> lk(viz_mtx_);
                if (!viz_pending_)
                {
                    viz_views_ = std::move(views);
                    viz_pending_ = true;
                    last_viz_ = Clock::now();
                    viz_cv_.notify_one();
                }
            }
        }
        if (timing_file_.is_open())
            timing_file_.flush();
    }

    void VisionNode::drawingLoop()
    {
        while (running_)
        {
            std::vector<View> views;
            {
                std::unique_lock<std::mutex> lk(viz_mtx_);
                viz_cv_.wait(lk, [&] { return viz_pending_ || !running_; });
                if (!running_)
                    return;
                views = std::move(viz_views_);
                viz_pending_ = false;
            }
            std::vector<cv::Mat> panels;
            for (auto &v : views)
            {
                cv::Mat img = v.image.clone();
                const int line_y = static_cast<int>(v.trigger_ratio * img.rows);
                if (enable_task_)
                    cv::line(img, {0, line_y}, {img.cols, line_y}, cv::Scalar(0, 165, 255), 2, cv::LINE_AA);
                for (size_t k = 0; k < v.tracks.size(); ++k)
                {
                    const auto &t = v.tracks[k];
                    const cv::Scalar col = t.is_weed ? cv::Scalar(0, 0, 230) : cv::Scalar(0, 200, 0);
                    if (!t.mask.empty())
                    {
                        cv::Rect r = cv::Rect(cv::Point(static_cast<int>(t.box.x), static_cast<int>(t.box.y)), t.mask.size()) &
                                     cv::Rect(0, 0, img.cols, img.rows);
                        if (r.area() > 0)
                        {
                            cv::Mat roi = img(r), tint(roi.size(), roi.type(), col);
                            cv::Mat m = t.mask(cv::Rect(r.x - static_cast<int>(t.box.x), r.y - static_cast<int>(t.box.y),
                                                        r.width, r.height));
                            cv::Mat blended;
                            cv::addWeighted(roi, 0.6, tint, 0.4, 0.0, blended);
                            blended.copyTo(roi, m);
                        }
                    }
                    cv::rectangle(img, t.box, col, 2);
                    const std::string name = (t.class_id >= 0 && t.class_id < post_->numClasses()) ? post_->classNames()[t.class_id] : "?";
                    cv::putText(img, "#" + std::to_string(t.track_id) + " " + name + " " + std::to_string(static_cast<int>(t.score * 100)),
                                cv::Point(static_cast<int>(t.box.x), std::max(14, static_cast<int>(t.box.y) - 4)),
                                cv::FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv::LINE_AA);
                    if (t.root.valid)
                    {
                        const cv::Point p(static_cast<int>(t.root.x), static_cast<int>(t.root.y));
                        cv::circle(img, p, 6, cv::Scalar(255, 0, 255), -1, cv::LINE_AA);
                        cv::circle(img, p, 8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
                    }
                    if (enable_task_ && k < v.decisions.size() && t.root.valid) // two rings when fired, one once sprayed
                    {
                        const cv::Point p(static_cast<int>(t.root.x), static_cast<int>(t.root.y));
                        if (v.decisions[k] == SprayDecision::Spray)
                        {
                            cv::circle(img, p, 20, cv::Scalar(0, 255, 255), 3, cv::LINE_AA);
                            cv::circle(img, p, 12, cv::Scalar(255, 255, 0), 2, cv::LINE_AA);
                            cv::putText(img, "ACTUATE", p + cv::Point(22, 5), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                                        cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
                        }
                        else if (v.done[k])
                            cv::circle(img, p, 14, cv::Scalar(255, 255, 0), 2, cv::LINE_AA);
                    }
                }
                cv::putText(img, "CAM " + std::to_string(v.cam + 1), {10, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.9,
                            cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
                panels.push_back(img);
            }
            if (panels.empty())
                continue;

            // one small JPEG per camera for the app (a raw image is ~1.8 MB)
            if (pub_view_->get_subscription_count() > 0)
                for (size_t i = 0; i < panels.size(); ++i)
                {
                    cv::Mat small = panels[i];
                    if (viz_scale_ > 0.0 && viz_scale_ != 1.0)
                        cv::resize(panels[i], small, cv::Size(), viz_scale_, viz_scale_, cv::INTER_AREA);
                    auto jpg = std::make_unique<sensor_msgs::msg::CompressedImage>();
                    jpg->header.stamp = views[i].stamp;
                    jpg->header.frame_id = frame_id_prefix_ + std::to_string(views[i].cam);
                    jpg->format = "jpeg";
                    cv::imencode(".jpg", small, jpg->data, {cv::IMWRITE_JPEG_QUALITY, 75});
                    pub_view_->publish(std::move(jpg));
                }
            if (pub_image_->get_subscription_count() == 0)
                continue; // nobody needs the raw image: skip the 1.8 MB copy
            for (auto &p : panels) // vconcat needs equal widths
                if (p.cols != panels[0].cols)
                    cv::resize(p, p, cv::Size(panels[0].cols, p.rows * panels[0].cols / std::max(1, p.cols)));
            cv::Mat out;
            cv::vconcat(panels, out);
            if (viz_scale_ > 0.0 && viz_scale_ != 1.0)
                cv::resize(out, out, cv::Size(), viz_scale_, viz_scale_, cv::INTER_AREA);

            auto img = std::make_unique<sensor_msgs::msg::Image>();
            img->header.stamp = views.front().stamp;
            img->header.frame_id = frame_id_prefix_;
            img->height = out.rows;
            img->width = out.cols;
            img->encoding = "bgr8";
            img->step = static_cast<uint32_t>(out.cols * 3);
            img->data.assign(out.data, out.data + out.total() * out.elemSize());
            pub_image_->publish(std::move(img));
        }
    }

    void VisionNode::publishTelemetry()
    {
        std::ostringstream ss;
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            const double sec = msSince(window_start_) / 1000.0;
            step_rate_hz_ = sec > 0 ? steps_window_ / sec : 0.0;
            steps_window_ = 0;
            window_start_ = Clock::now();
            ss << std::fixed << std::setprecision(2) << "{\"backend\":\"" << engine_->backendName()
               << "\",\"device\":\"" << engine_->deviceName() << "\",\"steps\":" << steps_
               << ",\"step_rate_hz\":" << step_rate_hz_ << ",\"views\":" << n_views_
               << ",\"batch2\":" << (use_batch2_ ? "true" : "false") << ",\"total_ms\":" << last_total_ms_
               << ",\"inference_ms\":" << last_infer_ms_ << ",\"capture_age_ms\":" << last_age_ms_
               << ",\"sprayed\":" << total_sprayed_ << ",\"blocked\":" << total_blocked_;
        }
        for (size_t c = 0; c < cameras_.size(); ++c)
            ss << ",\"cam" << c << "_fps\":" << cameras_[c]->fps();
        for (size_t c = 0; c < recorders_.size(); ++c)
            ss << ",\"rec" << c << "_dropped\":" << recorders_[c]->dropped();
        for (size_t v = 0; v < tasks_.size(); ++v)
        {
            auto m = tasks_[v]->egoMotion();
            ss << ",\"ego" << v << "_px_per_frame\":[" << m.first << "," << m.second << "]";
        }
        for (int v = 0; v < n_views_; ++v)
            ss << ",\"trigger" << v << "_ratio\":" << std::setprecision(3) << triggerRatio(v);
        ss << "}";
        std_msgs::msg::String msg;
        msg.data = ss.str();
        pub_telemetry_->publish(msg);
    }

} // namespace astro

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(astro::VisionNode)
