// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_APP.CPP — SHARED REAL-TIME PERCEPTION PIPELINE RUNNER ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Implements frame ingestion, CUDA CLAHE letterbox preprocessing,
//           TensorRT forward inference, ByteTrack temporal association, spatial
//           lockout spray triggering, and live HUD rendering.
//  Goal   : 577+ FPS production execution pipeline across Jetson and RTX hosts.
// ─────────────────────────────────────────────────────────────────────────────

#include "astro_app.hpp"
#include "astro_engine.hpp"
#include "astro_gpu_preprocessor.hpp"
#include "astro_preprocessor.hpp"
#include "astro_postprocessor.hpp"
#include "astro_bytetrack.hpp"
#include "astro_spray_controller.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <chrono>
#include <vector>
#include <set>
#include <algorithm>
#include <filesystem>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <atomic>
#include <csignal>
#include <cctype>
#include <ctime>
#include <memory>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;
using astro::CameraSettings;

static std::string g_app_name = "ASTROx"; // banner / HUD / window title, set by runApp()

// Set by SIGINT/SIGTERM so live runs (and systemd stops) still flush videos and write the reports.
static std::atomic<bool> g_stop{false};
static void onStopSignal(int) { g_stop = true; }

enum class SourceKind
{
    File,
    V4L2,     // USB camera: index ("0") or device path ("/dev/video0")
    GStreamer // CSI camera ("csi", "csi:1") or a raw pipeline containing '!'
};

struct InputSource
{
    SourceKind kind{SourceKind::File};
    std::string uri;    // file path, V4L2 index/path, or GStreamer pipeline
    std::string name;   // file name, or live_<camera>_<timestamp>
    std::string stem;   // name without extension
    std::string camera; // folder name of the video (TRACTOR_CAM, PHONE_CAM, TRACTOR_ITC, ...) or LIVE_CAM
    bool live() const { return kind != SourceKind::File; }
};

static bool isDigits(const std::string &s)
{
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c)
                                     { return std::isdigit(c) != 0; });
}

static std::string timestampNow()
{
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", std::localtime(&t));
    return buf;
}

// Returns true and fills `out` when `spec` names a live camera rather than a file or folder.
static bool parseLiveSource(const std::string &spec, const CameraSettings &cam, InputSource &out)
{
    std::string id;
    if (isDigits(spec) || spec.rfind("/dev/video", 0) == 0)
    {
        out.kind = SourceKind::V4L2;
        out.uri = spec;
        id = "usb" + (isDigits(spec) ? spec : spec.substr(10));
    }
    else if (spec == "csi" || spec.rfind("csi:", 0) == 0)
    {
        std::string sensor = (spec == "csi") ? "0" : spec.substr(4);
        out.kind = SourceKind::GStreamer;
        out.uri = "nvarguscamerasrc sensor-id=" + sensor +
                  " ! video/x-raw(memory:NVMM), width=" + std::to_string(cam.width) +
                  ", height=" + std::to_string(cam.height) +
                  ", framerate=" + std::to_string(cam.fps) + "/1, format=NV12" +
                  " ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR" +
                  " ! appsink drop=true max-buffers=1";
        id = "csi" + sensor;
    }
    else if (spec.find('!') != std::string::npos)
    {
        out.kind = SourceKind::GStreamer;
        out.uri = spec;
        id = "gst";
    }
    else
    {
        return false;
    }
    out.stem = "live_" + id + "_" + timestampNow();
    out.name = out.stem;
    out.camera = "LIVE_CAM";
    return true;
}

static InputSource fileSource(const fs::path &path)
{
    InputSource src;
    src.kind = SourceKind::File;
    src.uri = path.string();
    src.name = path.filename().string();
    src.stem = path.stem().string();
    std::string parent = path.parent_path().filename().string();
    src.camera = parent.empty() ? "VIDEO" : parent; // also names the output sub-folders
    return src;
}

static bool openCapture(const InputSource &src, const CameraSettings &cam, cv::VideoCapture &cap)
{
    switch (src.kind)
    {
    case SourceKind::V4L2:
        if (isDigits(src.uri))
            cap.open(std::stoi(src.uri), cv::CAP_V4L2);
        else
            cap.open(src.uri, cv::CAP_V4L2);
        if (cap.isOpened())
        {
            cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G')); // most USB cams need MJPG for 720p30+
            cap.set(cv::CAP_PROP_FRAME_WIDTH, cam.width);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, cam.height);
            cap.set(cv::CAP_PROP_FPS, cam.fps);
        }
        break;
    case SourceKind::GStreamer:
        cap.open(src.uri, cv::CAP_GSTREAMER);
        break;
    case SourceKind::File:
        cap.open(src.uri);
        break;
    }
    return cap.isOpened();
}

struct VideoBenchmarkResult
{
    std::string video_name;
    std::string video_stem;
    std::string camera;
    std::string resolution;
    int width{0};
    int height{0};
    double input_fps{0.0};
    int processed_frames{0};
    double mean_pre_ms{0.0};
    double mean_infer_ms{0.0};
    double p95_infer_ms{0.0};
    double infer_fps{0.0};
    double pipeline_fps{0.0};
    int total_detections{0};
    int total_roots{0};
    int crop_detections{0};
    int weed_detections{0};
    int unique_tracks{0};
    int unique_sprayed{0};
    int duplicates_suppressed{0};
    std::string output_video;
    std::vector<std::string> keyframes;
};

/**
 * Threaded video writer (same idea as AsyncVideoWriter in the Python suite) so MP4 encoding
 * runs off the inference loop. Frames are handed over by ownership; the queue is bounded.
 */
class AsyncVideoWriter
{
public:
    AsyncVideoWriter(const std::string &path, int fourcc, double fps, cv::Size size,
                     int api_preference = cv::CAP_ANY, size_t max_queue = 256)
        : writer_(path, api_preference, fourcc, fps, size), max_queue_(max_queue), worker_([this]
                                                                                           { run(); }) {}

    ~AsyncVideoWriter() { release(); }

    bool isOpened() const { return writer_.isOpened(); }

    void write(cv::Mat &&frame)
    {
        std::unique_lock<std::mutex> lock(mtx_);
        not_full_.wait(lock, [this]
                       { return queue_.size() < max_queue_; });
        queue_.push_back(std::move(frame));
        not_empty_.notify_one();
    }

    void release()
    {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (stopped_)
                return;
            stopped_ = true;
        }
        not_empty_.notify_one();
        if (worker_.joinable())
            worker_.join();
        writer_.release();
    }

private:
    void run()
    {
        while (true)
        {
            cv::Mat frame;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                not_empty_.wait(lock, [this]
                                { return stopped_ || !queue_.empty(); });
                if (queue_.empty())
                    return; // stopped and drained
                frame = std::move(queue_.front());
                queue_.pop_front();
                not_full_.notify_one();
            }
            writer_.write(frame);
        }
    }

    cv::VideoWriter writer_;
    size_t max_queue_;
    std::deque<cv::Mat> queue_;
    std::mutex mtx_;
    std::condition_variable not_empty_, not_full_;
    bool stopped_{false};
    std::thread worker_;
};

// BGR class colors matching ASTROxCONFIG.py (CLASS_COLORS)
static const cv::Scalar kRootColor(255, 0, 0); // Blue root dot (distinct from green crop / red weed classes)

static cv::Scalar classColor(int class_id, int num_classes, bool is_weed)
{
    static const cv::Scalar kColors4[4] = {
        cv::Scalar(0, 220, 0),   // crop_small_leaf: Bright Green
        cv::Scalar(0, 140, 0),   // crop_large_leaf: Forest Green
        cv::Scalar(0, 0, 240),   // weed_small_leaf: Crimson Red
        cv::Scalar(0, 100, 200), // weed_large_leaf: Dark Amber/Orange
    };
    if (num_classes == 4 && class_id >= 0 && class_id < 4)
        return kColors4[class_id];
    return is_weed ? cv::Scalar(0, 0, 240) : cv::Scalar(0, 220, 0); // binary: weed red, crop green
}

static void printBanner()
{
    std::cout << "\n"
              << "====================================================================\n"
              << "  🚜 " << g_app_name << " — Real-Time C++ Agricultural Perception Node\n"
              << "  YOLO11s-Seg-Root + Dedicated 4th Head + ByteTrack + CLAHE         \n"
              << "====================================================================\n"
              << std::endl;
}

void drawHUD(cv::Mat &frame,
             const std::string &cam_label,
             const std::string &video_stem,
             const std::vector<astro::TrackedObject> &tracks,
             double pipe_fps,
             double infer_ms,
             int total_plants,
             int total_roots,
             bool clean_hud = false,
             const astro::PrecisionSprayController *spray_ctrl = nullptr,
             const astro::MultiTaskPostprocessor *post = nullptr)
{
    int ih = frame.rows;
    int iw = frame.cols;

    double font_scale = std::max(0.48, std::min(iw, ih) / 1900.0);
    int thickness = 1;
    double inf_fps = (infer_ms > 0.0) ? (1000.0 / infer_ms) : 0.0;
    int root_radius = std::max(3, static_cast<int>(std::round(std::min(iw, ih) / 240.0))); // 720p: 3px, 1080p: 5px

    // 📊 Top HUD Banner
    if (clean_hud)
    {
        // Header: ONLY "PHONE_CAM" or "TRACTOR_CAM" (no telemetry/FPS/model text),
        // same style as ASTROxBENCHMARK.py
        double cam_scale = std::max(0.85, std::min(iw, ih) / 1000.0);
        cv::Point cam_pos(25, static_cast<int>(cam_scale * 45));
        cv::putText(frame, cam_label, cam_pos, cv::FONT_HERSHEY_SIMPLEX, cam_scale, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
        cv::putText(frame, cam_label, cam_pos, cv::FONT_HERSHEY_SIMPLEX, cam_scale, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    }
    else
    {
        std::stringstream ss;
        ss << "[" << g_app_name << " C++] [" << cam_label << "] " << video_stem << " | "
           << "Inf: " << std::fixed << std::setprecision(1) << infer_ms << "ms (" << inf_fps << " FPS) | "
           << "Pipe: " << pipe_fps << " FPS | "
           << "Plants: " << total_plants << " | Roots: " << total_roots;

        if (spray_ctrl != nullptr)
        {
            ss << " | Sprayed(1x): " << spray_ctrl->getTotalSprayedCount();
        }

        std::string hud_text = ss.str();
        int baseLine = 0;
        cv::Size text_size = cv::getTextSize(hud_text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseLine);
        if (text_size.width > iw - 54) // shrink to fit narrow / portrait frames
        {
            font_scale *= static_cast<double>(iw - 54) / text_size.width;
            text_size = cv::getTextSize(hud_text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseLine);
        }

        int x_pad = 12, y_pad = 8;
        int x1 = 15, y1 = 12;
        int x2 = std::min(iw - 10, x1 + text_size.width + x_pad * 2);
        int y2 = std::min(ih - 10, y1 + text_size.height + y_pad * 2);

        if (y2 > y1 && x2 > x1)
        {
            cv::Rect roi_rect(x1, y1, x2 - x1, y2 - y1);
            cv::Mat roi = frame(roi_rect);
            cv::Mat dark_box = cv::Mat::zeros(roi.size(), roi.type());
            cv::addWeighted(roi, 0.25, dark_box, 0.75, 0, roi);
            cv::rectangle(frame, roi_rect, cv::Scalar(0, 255, 255), 1);
        }

        cv::putText(frame, hud_text, cv::Point(x1 + x_pad, y1 + text_size.height + y_pad - 1),
                    cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
    }

    // 🎨 Render Detections (mask + box + tag + root), mirroring Python draw_prediction()
    for (const auto &obj : tracks)
    {
        const int nc = post ? post->numClasses() : 2;
        cv::Scalar color = classColor(obj.class_id, nc, obj.is_weed);

        int x1 = std::max(0, std::min(iw - 1, static_cast<int>(obj.box.x)));
        int y1 = std::max(0, std::min(ih - 1, static_cast<int>(obj.box.y)));
        int x2 = std::max(0, std::min(iw - 1, static_cast<int>(obj.box.x + obj.box.width)));
        int y2 = std::max(0, std::min(ih - 1, static_cast<int>(obj.box.y + obj.box.height)));

        // 2a. Transparent instance mask (40% class color), resized onto the current track box
        if (!obj.mask.empty() && x2 > x1 && y2 > y1)
        {
            cv::Rect roi_rect(x1, y1, x2 - x1, y2 - y1);
            cv::Mat roi_mask;
            cv::resize(obj.mask, roi_mask, roi_rect.size(), 0, 0, cv::INTER_NEAREST);
            if (cv::countNonZero(roi_mask) > 0)
            {
                cv::Mat roi = frame(roi_rect);
                cv::Mat overlay = roi.clone();
                overlay.setTo(color, roi_mask);
                cv::addWeighted(overlay, 0.40, roi, 0.60, 0, roi);
            }
        }

        // 2b. Bounding box + label tag
        cv::rectangle(frame, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

        std::string class_str = (post && obj.class_id >= 0 && obj.class_id < nc)
                                    ? post->classNames()[obj.class_id]
                                    : "obj";
        std::stringstream ss_lbl;
        ss_lbl << "#" << obj.track_id << " " << class_str << " " << std::fixed << std::setprecision(2) << obj.score;
        std::string label_str = ss_lbl.str();

        int tagBaseLine = 0;
        double tagFontScale = std::max(0.45, std::min(iw, ih) / 1600.0);
        cv::Size tagSize = cv::getTextSize(label_str, cv::FONT_HERSHEY_SIMPLEX, tagFontScale, 1, &tagBaseLine);
        int y_tag = std::max(tagSize.height + 6, y1);
        cv::rectangle(frame, cv::Point(x1, y_tag - tagSize.height - 6), cv::Point(x1 + tagSize.width + 4, y_tag), color, -1);
        cv::putText(frame, label_str, cv::Point(x1 + 2, y_tag - 4),
                    cv::FONT_HERSHEY_SIMPLEX, tagFontScale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        // 2c. Stem-root point: small solid dot at the exact predicted location (no clamping),
        //     so the localization accuracy is visible
        if (obj.root.valid)
        {
            cv::Point pt(static_cast<int>(std::round(obj.root.x)), static_cast<int>(std::round(obj.root.y)));
            cv::circle(frame, pt, root_radius, kRootColor, -1, cv::LINE_AA);

            // If sprayed, draw Cyan reticle tag
            if (spray_ctrl != nullptr && spray_ctrl->isSprayed(obj.track_id))
            {
                cv::circle(frame, pt, root_radius + 9, cv::Scalar(255, 255, 0), 2, cv::LINE_AA);
                cv::putText(frame, "SPRAYED", cv::Point(pt.x + root_radius + 11, pt.y + 4),
                            cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
            }
        }
    }

    // 🌿 Draw Virtual Spray Line & Spray HUD Overlay
    if (spray_ctrl != nullptr)
    {
        spray_ctrl->drawHUD(frame);
    }
}

VideoBenchmarkResult processVideo(
    const InputSource &src,
    const CameraSettings &cam,
    astro::InferenceEngine &engine,
    astro::ImagePreprocessor &preprocessor,
    astro::GpuPreprocessor *gpu_pre, // non-null: CUDA preprocessing into the TensorRT input buffer
    astro::MultiTaskPostprocessor &postprocessor,
    const fs::path &out_video_path, // empty = do not record
    const fs::path &out_keyframes_dir,
    int max_frames = 0,
    bool show = false,
    bool clean_hud = false,
    int num_segments = 4,
    int num_views = 1,
    bool enable_spray = true,
    float spray_line_ratio = 0.65f,
    float spray_lockout_radius = 75.0f,
    float track_thresh = 0.25f,
    float track_low_thresh = 0.10f,
    bool spray_weeds_only = true)
{
    VideoBenchmarkResult res;
    res.video_name = src.name;
    res.video_stem = src.stem;
    res.camera = src.camera;
    res.output_video = out_video_path.string();

    cv::VideoCapture cap;
    if (!openCapture(src, cam, cap))
    {
        std::cerr << "  [ERROR] Cannot open source: " << src.uri << std::endl;
        return res;
    }

    int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double cap_fps = cap.get(cv::CAP_PROP_FPS);
    if (cap_fps <= 0.0)
        cap_fps = 30.0;
    // Live cameras report no frame count: run until --max-frames, Ctrl+C or SIGTERM.
    int total_frames = src.live() ? 0 : static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    int target_frames = (total_frames > 0)
                            ? ((max_frames > 0) ? std::min(total_frames, max_frames) : total_frames)
                            : max_frames; // 0 = unbounded

    res.width = width;
    res.height = height;
    res.resolution = std::to_string(width) + "x" + std::to_string(height);
    res.input_fps = cap_fps;

    fs::create_directories(out_keyframes_dir);

    std::unique_ptr<AsyncVideoWriter> writer;
    if (!out_video_path.empty())
    {
        fs::create_directories(out_video_path.parent_path());
        writer = std::make_unique<AsyncVideoWriter>(out_video_path.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                                                    cap_fps, cv::Size(width, height));
        if (!writer->isOpened())
        {
            // JetPack's OpenCV may be built without FFmpeg; OpenCV's built-in MJPG/AVI writer always exists.
            fs::path avi_path = out_video_path;
            avi_path.replace_extension(".avi");
            writer = std::make_unique<AsyncVideoWriter>(avi_path.string(), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                                                        cap_fps, cv::Size(width, height), cv::CAP_OPENCV_MJPEG);
            if (writer->isOpened())
            {
                std::cout << "  [WARN] mp4v encoder unavailable; recording MJPG AVI instead: " << avi_path << std::endl;
                res.output_video = avi_path.string();
            }
            else
            {
                std::cerr << "  [WARN] No usable video writer; continuing without recording." << std::endl;
                writer.reset();
                res.output_video.clear();
            }
        }
    }

    // Stacked multi-camera recordings: each view is preprocessed, inferred and tracked on its own
    // (full resolution per view) and drawn back at its offset in the original frame.
    num_views = std::max(1, num_views);
    const int view_h = height / num_views;
    std::vector<std::unique_ptr<astro::ByteTracker>> trackers;
    for (int v = 0; v < num_views; ++v)
        trackers.push_back(std::make_unique<astro::ByteTracker>(30, 60, track_thresh, std::max(0.45f, track_thresh),
                                                                0.35f, track_low_thresh));

    cv::Mat frame;
    std::vector<float> input_tensor;
    astro::LetterboxInfo letterbox_info;
    std::map<std::string, std::vector<float>> outputs;
    std::vector<astro::Detection> detections;

    std::vector<double> infer_latencies;
    std::vector<double> pipe_latencies;
    std::vector<double> pre_latencies;
    std::set<int> unique_track_ids;
    astro::PrecisionSprayController::Config spray_cfg;
    spray_cfg.trigger_y_ratio = spray_line_ratio;
    spray_cfg.lockout_radius_px = spray_lockout_radius;
    spray_cfg.weed_only = spray_weeds_only;
    astro::PrecisionSprayController spray_controller(spray_cfg);
    spray_controller.init(width, height);

    // Keyframe candidate tracking (num_segments temporal segments, busiest frame of each)
    num_segments = std::max(1, num_segments);
    int seg_size = (target_frames > 0) ? std::max(1, (target_frames + num_segments - 1) / num_segments) : 300; // live: one segment per 300 frames
    struct KeyframeCandidate
    {
        int best_dets{-1};
        int frame_num{-1};
        cv::Mat img;
    };
    std::vector<KeyframeCandidate> best_keyframes(num_segments);

    double rolling_pipe_fps = cap_fps;
    auto t_video_start = std::chrono::high_resolution_clock::now();

    int frame_idx = 0;
    while (!g_stop && cap.read(frame))
    {
        if (frame.empty())
            break;
        if (target_frames > 0 && frame_idx >= target_frames)
            break;

        auto t0 = std::chrono::high_resolution_clock::now();

        double infer_ms = 0.0, pre_ms = 0.0;
        std::vector<astro::TrackedObject> active_tracks;
        bool failed = false;
        for (int v = 0; v < num_views && !failed; ++v)
        {
            // Full rows of a continuous frame: the view is itself continuous (no copy)
            cv::Mat view = (num_views == 1) ? frame : frame.rowRange(v * view_h, (v + 1) * view_h);
            auto tp = std::chrono::high_resolution_clock::now();

            // ⚡ Preprocessing (CLAHE + Letterbox + Normalization) & Forward Inference Pass
            //    GPU path: the view is uploaded once and the kernels write the TensorRT input directly.
            if (gpu_pre)
            {
                if (!gpu_pre->process(view, engine.inputDeviceBuffer(), letterbox_info))
                {
                    std::cerr << "\n  [ERROR] GPU preprocessing failed: " << gpu_pre->lastError() << std::endl;
                    failed = true;
                    break;
                }
                pre_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp).count();
                infer_ms += engine.forwardFromDevice(outputs);
            }
            else
            {
                preprocessor.process(view, input_tensor, letterbox_info);
                pre_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp).count();
                infer_ms += engine.forward(input_tensor, outputs);
            }

            // 🧠 Multi-Task Decoding (Bounding Box + Dedicated Root Head), in view coordinates
            postprocessor.decode(outputs, letterbox_info, detections);

            // 🎭 GPU mask decode from the device proto (output1) — no CPU cv::resize, no proto D2H
            if (gpu_pre && postprocessor.gpuMasks())
                gpu_pre->decodeMasks(engine.outputDeviceBuffer1(0),
                                     engine.getInputHeight() / 4, engine.getInputWidth() / 4,
                                     letterbox_info, detections);

            // 🔄 ByteTrack Trajectory Association (one tracker per view), then shift into frame coordinates
            for (auto trk : trackers[v]->update(detections))
            {
                if (num_views > 1)
                {
                    trk.box.y += static_cast<float>(v * view_h);
                    trk.root.y += static_cast<float>(v * view_h);
                    trk.track_id += v * 10000; // view 2 -> #1xxxx, view 3 -> #2xxxx
                }
                active_tracks.push_back(std::move(trk));
            }
        }
        if (failed)
            break;
        pre_latencies.push_back(pre_ms);
        infer_latencies.push_back(infer_ms);

        int n_plants = static_cast<int>(active_tracks.size());
        int n_roots = 0;
        if (enable_spray)
            spray_controller.advanceFrame(active_tracks); // move past spray points with the vehicle
        for (const auto &trk : active_tracks)
        {
            unique_track_ids.insert(trk.track_id);
            if (trk.root.valid)
                n_roots++;
            if (trk.is_weed)
                res.weed_detections++;
            else
                res.crop_detections++;

            if (enable_spray)
                spray_controller.drawSprayMarker(frame, trk, spray_controller.evaluate(trk, frame_idx));
        }
        res.total_detections += n_plants;
        res.total_roots += n_roots;

        auto t1 = std::chrono::high_resolution_clock::now();
        double frame_pipe_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        pipe_latencies.push_back(frame_pipe_ms);

        double instant_fps = (frame_pipe_ms > 0.0) ? (1000.0 / frame_pipe_ms) : cap_fps;
        rolling_pipe_fps = 0.90 * rolling_pipe_fps + 0.10 * instant_fps;

        // 🎨 Draw HUD and Annotations
        drawHUD(frame, res.camera, res.video_stem, active_tracks, rolling_pipe_fps, infer_ms, n_plants, n_roots, clean_hud, enable_spray ? &spray_controller : nullptr, &postprocessor);

        if (show)
        {
            cv::imshow(g_app_name, frame);
            int key = cv::waitKey(1) & 0xFF;
            if (key == 'q' || key == 27)
            {
                std::cout << "\n  [INFO] Stopped by user." << std::endl;
                break;
            }
        }

        // 🖼️ Keyframe candidate evaluation
        int s_idx = std::min(num_segments - 1, frame_idx / seg_size);
        if (n_plants > best_keyframes[s_idx].best_dets || (best_keyframes[s_idx].best_dets == -1 && frame_idx % seg_size == seg_size / 2))
        {
            best_keyframes[s_idx].best_dets = n_plants;
            best_keyframes[s_idx].frame_num = frame_idx;
            best_keyframes[s_idx].img = frame.clone();
        }

        // 💾 Hand the frame to the encoder thread (cap.read() allocates a fresh buffer next loop)
        if (writer)
            writer->write(std::move(frame));
        frame = cv::Mat();

        frame_idx++;
        if (frame_idx % 50 == 0 || frame_idx == target_frames)
        {
            std::cout << "\r  [" << res.camera.substr(0, 7) << "] " << res.video_stem.substr(0, 15)
                      << " | Frame " << frame_idx << (target_frames > 0 ? "/" + std::to_string(target_frames) : std::string())
                      << " | Latency: " << std::fixed << std::setprecision(1) << infer_ms << "ms"
                      << " | Pipe FPS: " << rolling_pipe_fps << std::flush;
        }
    }
    std::cout << std::endl;

    cap.release();
    if (writer)
        writer->release();

    auto t_video_end = std::chrono::high_resolution_clock::now();
    double total_pipe_time_sec = std::chrono::duration<double>(t_video_end - t_video_start).count();

    // Save keyframes
    for (int s = 0; s < num_segments; ++s)
    {
        if (!best_keyframes[s].img.empty())
        {
            std::stringstream ss_kf;
            ss_kf << res.video_stem << "_seg" << (s + 1) << "_f" << std::setfill('0') << std::setw(4) << best_keyframes[s].frame_num
                  << "_d" << std::max(0, best_keyframes[s].best_dets) << ".jpg";
            fs::path kf_path = out_keyframes_dir / ss_kf.str();
            cv::imwrite(kf_path.string(), best_keyframes[s].img);
            res.keyframes.push_back(kf_path.string());
        }
    }

    // Compute summary metrics
    res.processed_frames = frame_idx;
    res.unique_tracks = static_cast<int>(unique_track_ids.size());
    res.unique_sprayed = spray_controller.getTotalSprayedCount();
    res.duplicates_suppressed = spray_controller.getDuplicateSuppressedCount();

    if (!pre_latencies.empty())
    {
        double sum_pre = 0.0;
        for (double val : pre_latencies)
            sum_pre += val;
        res.mean_pre_ms = sum_pre / pre_latencies.size();
    }

    if (!infer_latencies.empty())
    {
        double sum_infer = 0.0;
        for (double val : infer_latencies)
            sum_infer += val;
        res.mean_infer_ms = sum_infer / infer_latencies.size();

        std::sort(infer_latencies.begin(), infer_latencies.end());
        size_t p95_idx = static_cast<size_t>(0.95 * (infer_latencies.size() - 1));
        res.p95_infer_ms = infer_latencies[p95_idx];
        res.infer_fps = (res.mean_infer_ms > 0.0) ? (1000.0 / res.mean_infer_ms) : 0.0;
    }

    res.pipeline_fps = (total_pipe_time_sec > 0.0) ? (frame_idx / total_pipe_time_sec) : 0.0;

    std::cout << "  ✅ [DONE] " << (res.output_video.empty() ? res.video_name : "Video saved: " + fs::path(res.output_video).filename().string())
              << " (" << frame_idx << " frames, " << std::fixed << std::setprecision(1) << res.pipeline_fps
              << " FPS, " << res.total_roots << " roots, " << res.keyframes.size() << " keyframes)" << std::endl;

    return res;
}

static void printUsage(const char *prog, const astro::AppConfig &d)
{
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --model PATH        .engine (TensorRT)" << (d.require_gpu ? "" : " or .onnx (OpenCV DNN, CPU)") << "  [" << d.model_path << "]\n"
              << "  --source SRC        video file | folder (recursive) | camera:              [" << d.source_path << "]\n"
              << "                        0, /dev/video0  USB camera (V4L2)\n"
              << "                        csi, csi:1      Jetson CSI camera (nvarguscamerasrc)\n"
              << "                        '... ! appsink' custom GStreamer pipeline\n"
              << "  --width/--height/--fps N   camera capture mode                          [" << d.cam.width << " " << d.cam.height << " " << d.cam.fps << "]\n"
              << "  --output-dir DIR    annotated videos, keyframes, CSV/JSON              [" << d.output_dir << "]\n"
              << "  --conf F --iou F    detection thresholds                              [" << d.conf_thresh << " " << d.iou_thresh << "]\n"
              << "  --max-frames N      stop each source after N frames (0 = all)\n"
              << "  --keyframes N       pictures saved per video (busiest frame per segment)  [" << d.keyframes << "]\n"
              << "  --views N           frame holds N camera views stacked vertically (inferred separately)  [" << d.views << "]\n"
              << "  --clahe             enable LAB CLAHE (the model was not trained with it; default off)\n"
              << "  --no-clahe          disable LAB CLAHE preprocessing (default)\n"
              << "  --no-masks          skip mask decoding (faster)\n"
              << "  --no-video          do not record annotated video (saves CPU)\n"
              << (d.require_gpu ? "" : "  --cpu-preprocess    OpenCV CLAHE/letterbox on the CPU instead of CUDA (comparison)\n")
              << "  --show              display window (needs a desktop session)\n"
              << "  --clean-hud         camera label only, no telemetry overlay\n"
              << "  --no-spray          disable precision one-time spray controller\n"
              << "  --spray-line F      vertical spray line ratio (0.0 to 1.0)              [" << d.spray_line_ratio << "]\n"
              << "  --spray-lockout F   spatial lockout radius in pixels                   [" << d.spray_lockout_radius << "]\n"
              << "  --spray-all         also spray crops (default: weeds only)\n";
}

namespace astro
{

    int parseArgs(int argc, char **argv, AppConfig &cfg)
    {
        const AppConfig defaults = cfg;
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h")
            {
                printUsage(argv[0], defaults);
                return 0;
            }
            else if (arg == "--model" && i + 1 < argc)
                cfg.model_path = argv[++i];
            else if (arg == "--source" && i + 1 < argc)
                cfg.source_path = argv[++i];
            else if (arg == "--output-dir" && i + 1 < argc)
                cfg.output_dir = argv[++i];
            else if (arg == "--conf" && i + 1 < argc)
                cfg.conf_thresh = std::stof(argv[++i]);
            else if (arg == "--iou" && i + 1 < argc)
                cfg.iou_thresh = std::stof(argv[++i]);
            else if (arg == "--max-frames" && i + 1 < argc)
                cfg.max_frames = std::stoi(argv[++i]);
            else if (arg == "--keyframes" && i + 1 < argc)
                cfg.keyframes = std::stoi(argv[++i]);
            else if (arg == "--views" && i + 1 < argc)
                cfg.views = std::stoi(argv[++i]);
            else if (arg == "--no-clahe")
                cfg.enable_clahe = false;
            else if (arg == "--clahe")
                cfg.enable_clahe = true;
            else if (arg == "--spray-all")
                cfg.spray_all = true;
            else if (arg == "--no-masks")
                cfg.enable_masks = false;
            else if (arg == "--show")
                cfg.show = true;
            else if (arg == "--clean-hud")
                cfg.clean_hud = true;
            else if (arg == "--no-video")
                cfg.record_video = false;
            else if (arg == "--no-spray")
                cfg.enable_spray = false;
            else if (arg == "--spray-line" && i + 1 < argc)
                cfg.spray_line_ratio = std::stof(argv[++i]);
            else if (arg == "--spray-lockout" && i + 1 < argc)
                cfg.spray_lockout_radius = std::stof(argv[++i]);
            else if (arg == "--cpu-preprocess" && !cfg.require_gpu)
                cfg.gpu_preprocess = false;
            else if (arg == "--width" && i + 1 < argc)
                cfg.cam.width = std::stoi(argv[++i]);
            else if (arg == "--height" && i + 1 < argc)
                cfg.cam.height = std::stoi(argv[++i]);
            else if (arg == "--fps" && i + 1 < argc)
                cfg.cam.fps = std::stoi(argv[++i]);
            else
            {
                std::cerr << "[Error] Unknown or incomplete argument: " << arg << "\n\n";
                printUsage(argv[0], defaults);
                return 2;
            }
        }
        return -1;
    }

    int runApp(const AppConfig &cfg)
    {
        g_app_name = cfg.app_name;
        printBanner();

        const std::string &model_path = cfg.model_path;
        const std::string &source_path = cfg.source_path;
        const std::string &output_dir = cfg.output_dir;
        const float conf_thresh = cfg.conf_thresh;
        const float iou_thresh = cfg.iou_thresh;
        const bool enable_clahe = cfg.enable_clahe;
        const int max_frames = cfg.max_frames;
        const bool enable_masks = cfg.enable_masks;
        const bool show = cfg.show;
        const bool clean_hud = cfg.clean_hud;
        const bool record_video = cfg.record_video;
        const CameraSettings &cam = cfg.cam;

        std::signal(SIGINT, onStopSignal);
        std::signal(SIGTERM, onStopSignal);

        std::cout << "  Model File       : " << model_path << "\n"
                  << "  Source Location  : " << source_path << "\n"
                  << "  Output Directory : " << output_dir << "\n"
                  << "  Conf Threshold   : " << conf_thresh << "\n"
                  << "  IoU Threshold    : " << iou_thresh << "\n"
                  << "  Max Frames/Vid   : " << (max_frames > 0 ? std::to_string(max_frames) : "All Frames") << "\n"
                  << "  CLAHE Adaptation : " << (enable_clahe ? "Enabled (not used in training!)" : "Disabled (matches training)") << "\n"
                  << "  Spray Targets    : " << (cfg.spray_all ? "ALL plants (--spray-all)" : "Weeds only") << "\n"
                  << "  Instance Masks   : " << (enable_masks ? "Enabled" : "Disabled") << "\n"
                  << "  HUD Overlay      : " << (clean_hud ? "Camera label only" : "Full telemetry") << "\n"
                  << "  Record Video     : " << (record_video ? "Yes" : "No") << "\n"
                  << "  Views per Frame  : " << cfg.views << (cfg.views > 1 ? " (stacked vertically)" : "") << "\n"
                  << "  Preprocessing    : " << (cfg.gpu_preprocess ? "GPU (CUDA)" : "CPU (OpenCV)") << "\n"
                  << "--------------------------------------------------------------------\n"
                  << std::endl;

        // 🧠 Initialize Inference Modules
        astro::InferenceEngine engine;
        astro::EngineBackend backend = (model_path.find(".engine") != std::string::npos)
                                           ? astro::EngineBackend::TensorRT
                                           : astro::EngineBackend::OpenCV_ONNX;

        if (cfg.require_gpu && backend != astro::EngineBackend::TensorRT)
        {
            std::cerr << "[Error] " << g_app_name << " runs on the GPU only: --model must be a TensorRT .engine." << std::endl;
            return 1;
        }
        if (!engine.init(model_path, backend))
        {
            std::cerr << "[Error] Failed to initialize inference engine from: " << model_path << std::endl;
            return 1;
        }
        engine.setDownloadMasks(enable_masks); // without masks only output0 (boxes, classes, roots) is copied back

        // Preprocessing resolution = the model's own input size (640 / 800 / 960 ... per device engine)
        const int net_w = engine.getInputWidth();
        const int net_h = engine.getInputHeight();
        astro::ImagePreprocessor preprocessor(net_w, net_h, enable_clahe, 2.5f);

        // CUDA preprocessing needs the TensorRT input buffer; the OpenCV DNN (.onnx) path stays on the CPU.
        std::unique_ptr<astro::GpuPreprocessor> gpu_pre;
        if (cfg.gpu_preprocess)
        {
            if (!engine.isTensorRTScaled())
            {
                std::cout << "[Preprocess] .onnx model runs on the CPU (OpenCV DNN); using CPU preprocessing." << std::endl;
            }
            else
            {
                gpu_pre = std::make_unique<astro::GpuPreprocessor>(net_w, net_h, enable_clahe, 2.5f);
                std::cout << "[Preprocess] Initializing CUDA preprocessing (NVRTC compile + self-test)..." << std::endl;
                if (!gpu_pre->init(engine.cudaStream()))
                {
                    std::cerr << "[Preprocess] GPU preprocessing unavailable: " << gpu_pre->lastError() << std::endl;
                    if (cfg.require_gpu)
                        return 1;
                    std::cerr << "[Preprocess] Falling back to CPU (OpenCV) preprocessing." << std::endl;
                    gpu_pre.reset();
                }
                else
                {
                    std::cout << "[Preprocess] GPU: " << gpu_pre->selfTestReport() << std::endl;
                }
            }
        }
        const std::string preprocess_name = gpu_pre ? "gpu" : "cpu";
        // The decoder keeps boxes down to the ByteTrack Stage-2 floor; the tracker's high-score pool
        // (conf_thresh) decides what is tracked, drawn, counted and sprayed.
        astro::MultiTaskPostprocessor postprocessor(std::min(conf_thresh, cfg.track_low_thresh), iou_thresh,
                                                    enable_masks, engine.numClasses());

        // GPU mask decode: with CUDA preprocessing active and masks wanted, reconstruct masks on-device
        // from the proto (output1) instead of the per-detection CPU cv::resize — and skip the proto D2H.
        const bool gpu_masks = (gpu_pre != nullptr) && enable_masks;
        postprocessor.setGpuMasks(gpu_masks);
        engine.setDownloadMasks(enable_masks && !gpu_masks); // CPU path still needs proto on the host
        if (gpu_masks)
            std::cout << "[Masks] GPU instance-mask decode (device proto, no CPU resize, no proto download)." << std::endl;

        std::cout << "[Model] " << engine.numClasses() << " classes:";
        for (int c = 0; c < postprocessor.numClasses(); ++c)
            std::cout << " " << c << "=" << postprocessor.classNames()[c] << (postprocessor.isWeed(c) ? "(weed)" : "");
        std::cout << std::endl;

        // 🔍 Discover Sources (live camera, single file, or recursive folder)
        std::vector<InputSource> sources;
        InputSource live_src;
        fs::path src_p(source_path);
        if (parseLiveSource(source_path, cam, live_src))
        {
            sources.push_back(live_src);
        }
        else if (fs::is_directory(src_p))
        {
            std::vector<fs::path> video_files;
            for (const auto &entry : fs::recursive_directory_iterator(src_p))
            {
                if (entry.is_regular_file())
                {
                    std::string ext = entry.path().extension().string();
                    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                    if (ext == ".avi" || ext == ".mp4" || ext == ".mov" || ext == ".mkv")
                    {
                        video_files.push_back(entry.path());
                    }
                }
            }
            std::sort(video_files.begin(), video_files.end());
            for (const auto &vp : video_files)
                sources.push_back(fileSource(vp));
        }
        else if (fs::is_regular_file(src_p))
        {
            sources.push_back(fileSource(src_p));
        }
        else
        {
            std::cerr << "[Error] Invalid source path: " << source_path << std::endl;
            return 1;
        }

        std::cout << "[Pipeline] " << (sources.size() == 1 && sources[0].live() ? "Live camera: " + sources[0].uri : "Discovered " + std::to_string(sources.size()) + " target video(s).")
                  << (sources.size() == 1 && sources[0].live() ? "\n  Press Ctrl+C to stop." : "") << "\n"
                  << std::endl;

        fs::path out_base(output_dir);
        fs::path out_vid_dir = out_base / "annotated_videos";
        fs::path out_kf_dir = out_base / "extracted_keyframes";
        fs::create_directories(out_vid_dir);
        fs::create_directories(out_kf_dir);

        std::vector<VideoBenchmarkResult> all_results;

        for (const auto &src : sources)
        {
            if (g_stop)
                break;
            fs::path vid_out = record_video ? out_vid_dir / src.camera / (src.stem + "_cpp_annotated.mp4") : fs::path();
            fs::path kf_out = out_kf_dir / src.camera;

            auto res = processVideo(src, cam, engine, preprocessor, gpu_pre.get(), postprocessor, vid_out, kf_out, max_frames, show, clean_hud, cfg.keyframes, cfg.views, cfg.enable_spray, cfg.spray_line_ratio, cfg.spray_lockout_radius,
                                    conf_thresh, cfg.track_low_thresh, !cfg.spray_all);
            if (res.processed_frames > 0)
            {
                all_results.push_back(res);
            }
        }

        // Run settings recorded with every result row, so each benchmark can be traced to its model.
        const std::string backend_name = engine.isTensorRTScaled() ? "tensorrt" : "opencv_dnn";

        // 📊 Export CSV Report
        fs::path csv_path = out_base / "fps_benchmark_cpp_summary.csv";
        std::ofstream csv_file(csv_path);
        if (csv_file.is_open())
        {
            csv_file << "Video Name,Camera,Resolution,Input FPS,Frames Processed,Mean Infer Latency (ms),P95 Infer Latency (ms),Pure Infer FPS,Pipeline FPS,Total Plants Detected,Total Roots Localized,Crop Detections,Weed Detections,Unique ByteTracks,Unique Sprayed (1x),Blocked Resprays,Model,Backend,CLAHE,Conf,IoU,Preprocess,Mean Preprocess (ms)\n";
            for (const auto &r : all_results)
            {
                csv_file << r.video_name << ","
                         << r.camera << ","
                         << r.resolution << ","
                         << r.input_fps << ","
                         << r.processed_frames << ","
                         << std::fixed << std::setprecision(2) << r.mean_infer_ms << ","
                         << r.p95_infer_ms << ","
                         << r.infer_fps << ","
                         << r.pipeline_fps << ","
                         << r.total_detections << ","
                         << r.total_roots << ","
                         << r.crop_detections << ","
                         << r.weed_detections << ","
                         << r.unique_tracks << ","
                         << r.unique_sprayed << ","
                         << r.duplicates_suppressed << ","
                         << model_path << ","
                         << backend_name << ","
                         << (enable_clahe ? "on" : "off") << ","
                         << conf_thresh << ","
                         << iou_thresh << ","
                         << preprocess_name << ","
                         << r.mean_pre_ms << "\n";
            }
            csv_file.close();
        }

        // 📋 Export JSON Report
        fs::path json_path = out_base / "fps_benchmark_cpp_summary.json";
        std::ofstream json_file(json_path);
        if (json_file.is_open())
        {
            json_file << "[\n";
            for (size_t i = 0; i < all_results.size(); ++i)
            {
                const auto &r = all_results[i];
                json_file << "  {\n"
                          << "    \"video_name\": \"" << r.video_name << "\",\n"
                          << "    \"video_stem\": \"" << r.video_stem << "\",\n"
                          << "    \"camera\": \"" << r.camera << "\",\n"
                          << "    \"resolution\": \"" << r.resolution << "\",\n"
                          << "    \"input_fps\": " << r.input_fps << ",\n"
                          << "    \"processed_frames\": " << r.processed_frames << ",\n"
                          << "    \"mean_infer_ms\": " << r.mean_infer_ms << ",\n"
                          << "    \"p95_infer_ms\": " << r.p95_infer_ms << ",\n"
                          << "    \"infer_fps\": " << r.infer_fps << ",\n"
                          << "    \"pipeline_fps\": " << r.pipeline_fps << ",\n"
                          << "    \"total_detections\": " << r.total_detections << ",\n"
                          << "    \"total_roots\": " << r.total_roots << ",\n"
                          << "    \"crop_detections\": " << r.crop_detections << ",\n"
                          << "    \"weed_detections\": " << r.weed_detections << ",\n"
                          << "    \"unique_tracks\": " << r.unique_tracks << ",\n"
                          << "    \"unique_sprayed\": " << r.unique_sprayed << ",\n"
                          << "    \"duplicates_suppressed\": " << r.duplicates_suppressed << ",\n"
                          << "    \"output_video\": \"" << r.output_video << "\",\n"
                          << "    \"model\": \"" << model_path << "\",\n"
                          << "    \"backend\": \"" << backend_name << "\",\n"
                          << "    \"clahe\": " << (enable_clahe ? "true" : "false") << ",\n"
                          << "    \"conf\": " << conf_thresh << ",\n"
                          << "    \"iou\": " << iou_thresh << ",\n"
                          << "    \"preprocess\": \"" << preprocess_name << "\",\n"
                          << "    \"mean_pre_ms\": " << r.mean_pre_ms << "\n"
                          << "  }" << (i + 1 < all_results.size() ? "," : "") << "\n";
            }
            json_file << "]\n";
            json_file.close();
        }

        // 📈 Terminal Benchmark Summary Table
        std::cout << "\n"
                  << std::string(125, '=') << "\n"
                  << " 📊 FINAL C++ BENCHMARK AUDIT SUMMARY: ALL SOURCES (" << g_app_name << ")\n"
                  << std::string(125, '=') << "\n";
        std::cout << " " << std::left << std::setw(13) << "Camera"
                  << " | " << std::setw(16) << "Video File"
                  << " | " << std::setw(9) << "Resolution"
                  << " | " << std::setw(7) << "Frames"
                  << " | " << std::setw(18) << "Infer Latency"
                  << " | " << std::setw(11) << "Infer FPS"
                  << " | " << std::setw(10) << "Pipe FPS"
                  << " | " << std::setw(6) << "Roots"
                  << " | " << std::setw(10) << "ByteTracks"
                  << " | " << std::setw(12) << "Sprayed(1x)"
                  << " | " << std::setw(9) << "Blocked" << "\n";
        std::cout << std::string(125, '-') << "\n";

        int total_all_frames = 0;
        int total_all_roots = 0;
        int total_all_sprayed = 0;
        int total_all_blocked = 0;
        double sum_inf_fps = 0.0;
        double sum_pipe_fps = 0.0;

        for (const auto &r : all_results)
        {
            total_all_frames += r.processed_frames;
            total_all_roots += r.total_roots;
            total_all_sprayed += r.unique_sprayed;
            total_all_blocked += r.duplicates_suppressed;
            sum_inf_fps += r.infer_fps;
            sum_pipe_fps += r.pipeline_fps;

            std::stringstream ss_lat;
            ss_lat << std::fixed << std::setprecision(1) << r.mean_infer_ms << "ms (P95:" << r.p95_infer_ms << ")";

            std::cout << " " << std::left << std::setw(13) << r.camera
                      << " | " << std::setw(16) << r.video_name.substr(0, 16)
                      << " | " << std::setw(9) << r.resolution
                      << " | " << std::setw(7) << r.processed_frames
                      << " | " << std::setw(18) << ss_lat.str()
                      << " | " << std::setw(7) << std::fixed << std::setprecision(1) << r.infer_fps << " FPS"
                      << " | " << std::setw(6) << std::fixed << std::setprecision(1) << r.pipeline_fps << " FPS"
                      << " | " << std::setw(6) << r.total_roots
                      << " | " << std::setw(10) << r.unique_tracks
                      << " | " << std::setw(12) << r.unique_sprayed
                      << " | " << std::setw(9) << r.duplicates_suppressed << "\n";
        }
        std::cout << std::string(125, '=') << "\n";

        double avg_inf_fps = all_results.empty() ? 0.0 : (sum_inf_fps / all_results.size());
        double avg_pipe_fps = all_results.empty() ? 0.0 : (sum_pipe_fps / all_results.size());

        std::cout << "\n  🎯 C++ BENCHMARK HIGHLIGHTS:\n"
                  << "     • Total Frames Audited   : " << total_all_frames << " frames across " << all_results.size() << " field videos\n"
                  << "     • Total Roots Localized  : " << total_all_roots << " precision root reticles\n"
                  << "     • Preprocessing          : " << (gpu_pre ? "GPU (CUDA)" : "CPU (OpenCV)") << "\n"
                  << "     • Average Infer Speed    : " << std::fixed << std::setprecision(1) << avg_inf_fps << " FPS\n"
                  << "     • Average Pipeline Speed : " << avg_pipe_fps << " FPS\n"
                  << "     • Summary CSV Export     : " << csv_path.string() << "\n"
                  << "     • Summary JSON Export    : " << json_path.string() << "\n"
                  << "     • Output Videos Dir      : " << out_vid_dir.string() << "\n\n";

        return 0;
    }

} // namespace astro
