// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_ENGINE.CPP — NEURAL EXECUTION ENGINE RUNTIME IMPLEMENTATION ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Deserializes TensorRT engine, manages CUDA stream memory bindings,
//           supports dynamic/static batching, and provides CPU fallback inference.
//  Goal   : Sub-2ms forward execution with deterministic bit-accuracy.
// ─────────────────────────────────────────────────────────────────────────────

#include "astro_engine.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <chrono>
#include <cstring>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <opencv2/dnn.hpp>

#if defined(HAS_TENSORRT)
#include <NvInfer.h>
#include <cuda_runtime_api.h>

// Name-based I/O (getIOTensorName / setTensorAddress / enqueueV3) exists since TensorRT 8.5:
// JetPack 5.1 (Xavier, TRT 8.5), JetPack 6 (Orin, TRT 10.x) and desktop TRT 10/11 all use it.
// Only TensorRT < 8.5 (JetPack 4.x) falls back to the index-based enqueueV2 bindings.
#define ASTRO_TRT_NAMED_IO (NV_TENSORRT_MAJOR > 8 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR >= 5))

static bool cudaOk(cudaError_t err, const char *what)
{
    if (err == cudaSuccess)
        return true;
    std::cerr << "[InferenceEngine] CUDA error in " << what << ": " << cudaGetErrorString(err) << std::endl;
    return false;
}

class Logger : public nvinfer1::ILogger
{
    void log(Severity severity, const char *msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
} gLogger;
#endif

namespace astro
{

    struct InferenceEngine::Impl
    {
        EngineBackend backend{EngineBackend::OpenCV_ONNX};
        cv::dnn::Net dnn_net;
        int max_batch_size{1};
        bool is_dynamic{false};
        // Input resolution read from the model (TensorRT engine shape / ONNX probe), never assumed
        int input_w{640};
        int input_h{640};
        size_t in_floats{3 * 640 * 640}; ///< per frame
        // Output geometry read from the model: output0 [B, C, A], output1 [B, 32, H/4, W/4]
        int out0_channels{0};
        int num_anchors{0};
        size_t out0_floats{0}; ///< per frame
        size_t out1_floats{0}; ///< per frame

#if defined(HAS_TENSORRT)
        nvinfer1::IRuntime *runtime{nullptr};
        nvinfer1::ICudaEngine *engine{nullptr};
        nvinfer1::IExecutionContext *context{nullptr};
        cudaStream_t stream{nullptr};
        std::string input_name{"images"};
        std::string output0_name{"output0"};
        std::string output1_name{"output1"};
        void *d_input{nullptr};
        void *d_output0{nullptr};
        void *d_output1{nullptr};
        size_t input_size{0};
        size_t output0_size{0};
        size_t output1_size{0};
#endif

        ~Impl()
        {
#if defined(HAS_TENSORRT)
            if (d_input)
                cudaFree(d_input);
            if (d_output0)
                cudaFree(d_output0);
            if (d_output1)
                cudaFree(d_output1);
            if (stream)
                cudaStreamDestroy(stream);
            if (context)
                delete context;
            if (engine)
                delete engine;
            if (runtime)
                delete runtime;
#endif
        }
    };

    InferenceEngine::InferenceEngine() : pimpl_(std::make_unique<Impl>()), backend_(EngineBackend::OpenCV_ONNX) {}

    InferenceEngine::~InferenceEngine() = default;

    int InferenceEngine::maxBatchSize() const
    {
        return pimpl_ ? pimpl_->max_batch_size : 1;
    }

    int InferenceEngine::numOutputChannels() const
    {
        return pimpl_ ? pimpl_->out0_channels : 0;
    }

    int InferenceEngine::numAnchors() const
    {
        return pimpl_ ? pimpl_->num_anchors : 0;
    }

    int InferenceEngine::getInputWidth() const
    {
        return pimpl_ ? pimpl_->input_w : 640;
    }

    int InferenceEngine::getInputHeight() const
    {
        return pimpl_ ? pimpl_->input_h : 640;
    }

    /** Anchor count of a YOLO11 head: one anchor per cell at strides 8, 16, 32 (P3-P5), plus stride 4
     *  for the P2 variant (YOLO_SEG_BINARY_P2.yaml). Boxes and roots are decoded inside the exported graph,
     *  so the C++ side only needs the count. */
    static int expectedAnchors(int h, int w, bool p2 = false)
    {
        int a = p2 ? (h / 4) * (w / 4) : 0;
        for (int s : {8, 16, 32})
            a += (h / s) * (w / s);
        return a;
    }

    /** Validate output geometry for an HxW input: [box 4 | cls nc | mask 32 | root 2] x anchors,
     *  proto 32 x H/4 x W/4. */
    static bool checkOutputGeometry(int channels, int anchors, size_t out1_floats, int h, int w, bool verbose = true)
    {
        const int nc = channels - 4 - 32 - 2;
        const size_t proto = static_cast<size_t>(32) * (h / 4) * (w / 4);
        const bool p2 = anchors == expectedAnchors(h, w, true);
        if (nc < 1 || (anchors != expectedAnchors(h, w) && !p2) || out1_floats != proto)
        {
            if (verbose)
                std::cerr << "[InferenceEngine] Error: unexpected output geometry for a " << w << "x" << h
                          << " input (output0 channels=" << channels << ", anchors=" << anchors
                          << ", output1 floats=" << out1_floats << "). Expected [4 + nc + 32 + 2, "
                          << expectedAnchors(h, w) << " (or " << expectedAnchors(h, w, true) << " with P2)] and [32, "
                          << h / 4 << ", " << w / 4 << "] (YOLO11-Seg-Root export)." << std::endl;
            return false;
        }
        if (verbose)
            std::cout << "[InferenceEngine] Input " << w << "x" << h << " | output geometry: " << channels << " x "
                      << anchors << (p2 ? " (P2-P5)" : "") << " → nc = " << nc << " classes" << std::endl;
        return true;
    }

    /** Export sidecar '<model>.json' (ASTROxEXPORT_ONNX.py) → "imgsz", or 0 when absent. */
    static int sidecarImgsz(const std::string &model_path)
    {
        const size_t dot = model_path.find_last_of('.');
        std::string base = dot == std::string::npos ? model_path : model_path.substr(0, dot);
        for (const char *suffix : {".fp16", ".int8"}) // best_960.fp16.onnx shares best_960.json
            if (base.size() > 5 && base.compare(base.size() - 5, 5, suffix) == 0)
                base.resize(base.size() - 5);
        std::ifstream f(base + ".json");
        if (!f.good())
            return 0;
        std::stringstream ss;
        ss << f.rdbuf();
        std::smatch m;
        const std::string text = ss.str();
        if (std::regex_search(text, m, std::regex("\"imgsz\"\\s*:\\s*(\\d+)")))
            return std::stoi(m[1]);
        return 0;
    }

    void *InferenceEngine::cudaStream() const
    {
#if defined(HAS_TENSORRT)
        return pimpl_->stream;
#else
        return nullptr;
#endif
    }

    void *InferenceEngine::inputDeviceBuffer(int batch_idx) const
    {
#if defined(HAS_TENSORRT)
        if (!pimpl_ || !pimpl_->d_input)
            return nullptr;
        if (batch_idx < 0 || batch_idx >= pimpl_->max_batch_size)
        {
            std::cerr << "[InferenceEngine] Warning: batch_idx " << batch_idx
                      << " exceeds maxBatchSize " << pimpl_->max_batch_size << std::endl;
            return nullptr;
        }
        return static_cast<float *>(pimpl_->d_input) + (batch_idx * pimpl_->in_floats);
#else
        (void)batch_idx;
        return nullptr;
#endif
    }

    const void *InferenceEngine::outputDeviceBuffer1(int batch_idx) const
    {
#if defined(HAS_TENSORRT)
        if (!pimpl_ || !pimpl_->d_output1)
            return nullptr;
        if (batch_idx < 0 || batch_idx >= pimpl_->max_batch_size)
            return nullptr;
        return static_cast<const float *>(pimpl_->d_output1) + (static_cast<size_t>(batch_idx) * pimpl_->out1_floats);
#else
        (void)batch_idx;
        return nullptr;
#endif
    }

    void InferenceEngine::copyToInputDeviceBuffer(int batch_idx, const std::vector<float> &host_tensor)
    {
#if defined(HAS_TENSORRT)
        if (pimpl_ && pimpl_->d_input && batch_idx >= 0 && batch_idx < pimpl_->max_batch_size)
        {
            size_t count = std::min(host_tensor.size(), pimpl_->in_floats);
            float *dst = static_cast<float *>(pimpl_->d_input) + (batch_idx * pimpl_->in_floats);
            cudaMemcpyAsync(dst, host_tensor.data(), count * sizeof(float),
                            cudaMemcpyHostToDevice, pimpl_->stream);
        }
#else
        (void)batch_idx;
        (void)host_tensor;
#endif
    }

    bool InferenceEngine::init(const std::string &model_path, EngineBackend backend)
    {
        model_path_ = model_path;
        backend_ = backend;
        pimpl_->backend = backend;

        std::cout << "[InferenceEngine] Initializing model from: " << model_path << std::endl;

#if !defined(HAS_TENSORRT)
        if (backend == EngineBackend::TensorRT || model_path.find(".engine") != std::string::npos)
        {
            std::cerr << "[InferenceEngine] Error: TensorRT backend requested, but this binary was built without HAS_TENSORRT=1." << std::endl;
            std::cerr << "[InferenceEngine] Reconfigure CMake with TensorRT + CUDA runtime headers/libs, then rebuild ASTROxDEPLOYMENT." << std::endl;
            return false;
        }
#endif

#if defined(HAS_TENSORRT)
        if (backend == EngineBackend::TensorRT && model_path.find(".engine") != std::string::npos)
        {
            std::ifstream file(model_path, std::ios::binary);
            if (!file.good())
            {
                std::cerr << "[InferenceEngine] Error: Cannot open engine file: " << model_path << std::endl;
                return false;
            }

            file.seekg(0, file.end);
            size_t size = file.tellg();
            file.seekg(0, file.beg);

            std::vector<char> engine_data(size);
            file.read(engine_data.data(), size);
            file.close();

            size_t engine_offset = 0;
            if (size > sizeof(uint32_t) + 2)
            {
                // Ultralytics .engine files prepend: [uint32 metadata_len][json metadata][raw TRT plan].
                uint32_t meta_len = 0;
                std::memcpy(&meta_len, engine_data.data(), sizeof(uint32_t));
                size_t candidate = sizeof(uint32_t) + static_cast<size_t>(meta_len);
                if (candidate < size && engine_data[sizeof(uint32_t)] == '{')
                {
                    engine_offset = candidate;
                    std::cout << "[InferenceEngine] Detected Ultralytics metadata wrapper; loading embedded TensorRT engine."
                              << std::endl;
                }
            }

            pimpl_->runtime = nvinfer1::createInferRuntime(gLogger);
            pimpl_->engine = pimpl_->runtime->deserializeCudaEngine(engine_data.data() + engine_offset, size - engine_offset);
            if (!pimpl_->engine)
            {
                std::cerr << "[InferenceEngine] Error: Failed to deserialize TensorRT engine.\n"
                          << "  An .engine only runs on the TensorRT version and GPU it was built with\n"
                          << "  (this binary: TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "." << NV_TENSORRT_PATCH << ").\n"
                          << "  Rebuild it on this device from the ONNX: ASTROxDEPLOYMENT/scripts/build_engine.sh" << std::endl;
                return false;
            }

            pimpl_->context = pimpl_->engine->createExecutionContext();
            if (!pimpl_->context)
            {
                std::cerr << "[InferenceEngine] Error: Failed to create TensorRT execution context." << std::endl;
                return false;
            }

#if ASTRO_TRT_NAMED_IO
            std::vector<std::string> output_names;
            int32_t io_count = pimpl_->engine->getNbIOTensors();
            for (int32_t i = 0; i < io_count; ++i)
            {
                const char *tensor_name = pimpl_->engine->getIOTensorName(i);
                if (!tensor_name)
                    continue;

                auto io_mode = pimpl_->engine->getTensorIOMode(tensor_name);
                if (io_mode == nvinfer1::TensorIOMode::kINPUT)
                {
                    pimpl_->input_name = tensor_name;
                }
                else if (io_mode == nvinfer1::TensorIOMode::kOUTPUT)
                {
                    output_names.emplace_back(tensor_name);
                }
            }

            if (pimpl_->input_name.empty() || output_names.size() < 2)
            {
                std::cerr << "[InferenceEngine] Error: Unable to discover required TensorRT input/output tensors." << std::endl;
                return false;
            }

            auto pick_output_name = [&output_names](const std::string &preferred, size_t fallback_index) -> std::string
            {
                auto it = std::find(output_names.begin(), output_names.end(), preferred);
                if (it != output_names.end())
                    return *it;
                return fallback_index < output_names.size() ? output_names[fallback_index] : std::string{};
            };

            pimpl_->output0_name = pick_output_name("output0", 0);
            pimpl_->output1_name = pick_output_name("output1", 1);
            if (pimpl_->output0_name.empty() || pimpl_->output1_name.empty())
            {
                std::cerr << "[InferenceEngine] Error: Failed to map TensorRT output tensors." << std::endl;
                return false;
            }

            // Input shape [B, 3, H, W]: batch and/or spatial dims may be dynamic (-1)
            nvinfer1::Dims in_dims = pimpl_->engine->getTensorShape(pimpl_->input_name.c_str());
            if (in_dims.nbDims != 4 || (in_dims.d[1] != 3 && in_dims.d[1] != -1))
            {
                std::cerr << "[InferenceEngine] Error: expected input shape [B, 3, H, W]." << std::endl;
                return false;
            }
            pimpl_->is_dynamic = (in_dims.d[0] == -1 || in_dims.d[2] == -1 || in_dims.d[3] == -1);
            if (pimpl_->is_dynamic)
            {
                // Batch: profile max; spatial size: profile opt (the export resolution)
                nvinfer1::Dims max_dims = pimpl_->engine->getProfileShape(
                    pimpl_->input_name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
                nvinfer1::Dims opt_dims = pimpl_->engine->getProfileShape(
                    pimpl_->input_name.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
                pimpl_->max_batch_size = in_dims.d[0] > 0 ? static_cast<int>(in_dims.d[0])
                                                          : ((max_dims.nbDims > 0 && max_dims.d[0] > 0) ? max_dims.d[0] : 2);
                pimpl_->input_h = in_dims.d[2] > 0 ? static_cast<int>(in_dims.d[2]) : static_cast<int>(opt_dims.d[2]);
                pimpl_->input_w = in_dims.d[3] > 0 ? static_cast<int>(in_dims.d[3]) : static_cast<int>(opt_dims.d[3]);
                std::cout << "[InferenceEngine] Dynamic engine detected. Max batch size: "
                          << pimpl_->max_batch_size << std::endl;
            }
            else
            {
                pimpl_->max_batch_size = std::max(1, static_cast<int>(in_dims.d[0]));
                pimpl_->input_h = static_cast<int>(in_dims.d[2]);
                pimpl_->input_w = static_cast<int>(in_dims.d[3]);
                std::cout << "[InferenceEngine] Static batch engine detected. Batch size: "
                          << pimpl_->max_batch_size << std::endl;
            }
            if (pimpl_->input_h <= 0 || pimpl_->input_w <= 0 || pimpl_->input_h % 32 || pimpl_->input_w % 32)
            {
                std::cerr << "[InferenceEngine] Error: input size " << pimpl_->input_w << "x" << pimpl_->input_h
                          << " must be positive multiples of 32." << std::endl;
                return false;
            }
            pimpl_->in_floats = static_cast<size_t>(3) * pimpl_->input_h * pimpl_->input_w;

            // Verify data types
            if (pimpl_->engine->getTensorDataType(pimpl_->input_name.c_str()) != nvinfer1::DataType::kFLOAT ||
                pimpl_->engine->getTensorDataType(pimpl_->output0_name.c_str()) != nvinfer1::DataType::kFLOAT ||
                pimpl_->engine->getTensorDataType(pimpl_->output1_name.c_str()) != nvinfer1::DataType::kFLOAT)
            {
                std::cerr << "[InferenceEngine] Error: Model tensors must be float32 data type." << std::endl;
                return false;
            }

            // Output geometry (binary model: 40 channels, legacy 4-class: 42). Dynamic engines only know
            // their output shapes once the input shape is set on the context.
            nvinfer1::Dims o0, o1;
            if (pimpl_->is_dynamic)
            {
                if (!pimpl_->context->setInputShape(pimpl_->input_name.c_str(),
                                                    nvinfer1::Dims4{1, 3, pimpl_->input_h, pimpl_->input_w}))
                {
                    std::cerr << "[InferenceEngine] Error: setInputShape failed for "
                              << pimpl_->input_w << "x" << pimpl_->input_h << "." << std::endl;
                    return false;
                }
                o0 = pimpl_->context->getTensorShape(pimpl_->output0_name.c_str());
                o1 = pimpl_->context->getTensorShape(pimpl_->output1_name.c_str());
            }
            else
            {
                o0 = pimpl_->engine->getTensorShape(pimpl_->output0_name.c_str());
                o1 = pimpl_->engine->getTensorShape(pimpl_->output1_name.c_str());
            }
            if (o0.nbDims < 2)
            {
                std::cerr << "[InferenceEngine] Error: output0 must be [B, C, A]." << std::endl;
                return false;
            }
            pimpl_->out0_channels = static_cast<int>(o0.d[o0.nbDims - 2]);
            pimpl_->num_anchors = static_cast<int>(o0.d[o0.nbDims - 1]);
            pimpl_->out1_floats = 1;
            for (int i = 1; i < o1.nbDims; ++i)
                pimpl_->out1_floats *= static_cast<size_t>(o1.d[i]);
#else
            pimpl_->input_name = "images";
            pimpl_->output0_name = "output0";
            pimpl_->output1_name = "output1";
            pimpl_->max_batch_size = 1;
            nvinfer1::Dims in_dims = pimpl_->engine->getBindingDimensions(0);
            pimpl_->input_h = static_cast<int>(in_dims.d[in_dims.nbDims - 2]);
            pimpl_->input_w = static_cast<int>(in_dims.d[in_dims.nbDims - 1]);
            pimpl_->in_floats = static_cast<size_t>(3) * pimpl_->input_h * pimpl_->input_w;
            nvinfer1::Dims o0 = pimpl_->engine->getBindingDimensions(1);
            nvinfer1::Dims o1 = pimpl_->engine->getBindingDimensions(2);
            pimpl_->out0_channels = static_cast<int>(o0.d[o0.nbDims - 2]);
            pimpl_->num_anchors = static_cast<int>(o0.d[o0.nbDims - 1]);
            pimpl_->out1_floats = 1;
            for (int i = 1; i < o1.nbDims; ++i)
                pimpl_->out1_floats *= static_cast<size_t>(o1.d[i]);
#endif
            pimpl_->out0_floats = static_cast<size_t>(pimpl_->out0_channels) * pimpl_->num_anchors;
            if (!checkOutputGeometry(pimpl_->out0_channels, pimpl_->num_anchors, pimpl_->out1_floats,
                                     pimpl_->input_h, pimpl_->input_w))
                return false;

            // Allocate device memory accommodating up to max_batch_size
            pimpl_->input_size = pimpl_->max_batch_size * pimpl_->in_floats * sizeof(float);
            pimpl_->output0_size = pimpl_->max_batch_size * pimpl_->out0_floats * sizeof(float);
            pimpl_->output1_size = pimpl_->max_batch_size * pimpl_->out1_floats * sizeof(float);

            if (!cudaOk(cudaStreamCreate(&pimpl_->stream), "cudaStreamCreate") ||
                !cudaOk(cudaMalloc(&pimpl_->d_input, pimpl_->input_size), "cudaMalloc(input)") ||
                !cudaOk(cudaMalloc(&pimpl_->d_output0, pimpl_->output0_size), "cudaMalloc(output0)") ||
                !cudaOk(cudaMalloc(&pimpl_->d_output1, pimpl_->output1_size), "cudaMalloc(output1)"))
                return false;

            std::cout << "[InferenceEngine] TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR
                      << " engine loaded. Max batch: " << pimpl_->max_batch_size
                      << ", GPU buffers allocated." << std::endl;
            return true;
        }
#endif

        // Fallback or explicit OpenCV DNN / ONNX Backend
        try
        {
            pimpl_->dnn_net = cv::dnn::readNetFromONNX(model_path);
            pimpl_->dnn_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            pimpl_->dnn_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            pimpl_->backend = EngineBackend::OpenCV_ONNX;
            pimpl_->max_batch_size = 1;
            pimpl_->is_dynamic = false;
            backend_ = EngineBackend::OpenCV_ONNX;

            // OpenCV DNN exposes no static input shape: the export sidecar gives the resolution; without it,
            // common export sizes are probed and accepted only when the output geometry matches that size.
            std::vector<int> candidates;
            if (int s = sidecarImgsz(model_path); s > 0)
                candidates.push_back(s);
            for (int s : {640, 960, 800, 1280, 1024, 512, 736, 832, 896})
                if (std::find(candidates.begin(), candidates.end(), s) == candidates.end())
                    candidates.push_back(s);
            for (int s : candidates)
            {
                std::vector<cv::Mat> outs;
                try
                {
                    std::vector<float> zeros(static_cast<size_t>(3) * s * s, 0.0f);
                    cv::Mat blob(4, std::vector<int>{1, 3, s, s}.data(), CV_32F, zeros.data());
                    pimpl_->dnn_net.setInput(blob, "images");
                    pimpl_->dnn_net.forward(outs, std::vector<std::string>{"output0", "output1"});
                }
                catch (const cv::Exception &)
                {
                    continue; // static graph exported for another size
                }
                if (outs.size() < 2 || outs[0].dims < 3 ||
                    !checkOutputGeometry(outs[0].size[1], outs[0].size[2], outs[1].total(), s, s, false))
                    continue;
                pimpl_->input_h = pimpl_->input_w = s;
                pimpl_->in_floats = static_cast<size_t>(3) * s * s;
                pimpl_->out0_channels = outs[0].size[1];
                pimpl_->num_anchors = outs[0].size[2];
                pimpl_->out0_floats = outs[0].total();
                pimpl_->out1_floats = outs[1].total();
                checkOutputGeometry(pimpl_->out0_channels, pimpl_->num_anchors, pimpl_->out1_floats, s, s);
                std::cout << "[InferenceEngine] Loaded ONNX model with OpenCV DNN runtime." << std::endl;
                return true;
            }
            std::cerr << "[InferenceEngine] Error: could not determine the ONNX input size (no '<model>.json' "
                         "sidecar and no probed size matched output0 [1, C, A] / output1 [1, 32, H/4, W/4])." << std::endl;
            return false;
        }
        catch (const cv::Exception &e)
        {
            std::cerr << "[InferenceEngine] OpenCV DNN initialization failed: " << e.what() << std::endl;
            return false;
        }
    }

    double InferenceEngine::forward(const std::vector<float> &input_tensor,
                                    std::map<std::string, std::vector<float>> &output_tensors)
    {
        auto t_start = std::chrono::high_resolution_clock::now();

#if defined(HAS_TENSORRT)
        if (backend_ == EngineBackend::TensorRT && pimpl_->context)
        {
            if (input_tensor.size() != pimpl_->in_floats)
                throw std::runtime_error("[InferenceEngine] input tensor has " + std::to_string(input_tensor.size()) +
                                         " floats, engine expects " + std::to_string(pimpl_->in_floats));
            cudaMemcpyAsync(pimpl_->d_input, input_tensor.data(), pimpl_->in_floats * sizeof(float),
                            cudaMemcpyHostToDevice, pimpl_->stream);
            return forwardFromDevice(output_tensors);
        }
#endif

        return forwardOpenCV(input_tensor, output_tensors, t_start);
    }

    double InferenceEngine::forwardFromDevice(std::map<std::string, std::vector<float>> &output_tensors)
    {
        std::vector<std::map<std::string, std::vector<float>>> batch_outs;
        double lat = forwardBatchFromDevice(1, batch_outs);
        if (!batch_outs.empty())
        {
            output_tensors = std::move(batch_outs[0]);
        }
        return lat;
    }

    double InferenceEngine::forwardBatchFromDevice(int batch_size,
                                                   std::vector<std::map<std::string, std::vector<float>>> &batch_outputs)
    {
#if defined(HAS_TENSORRT)
        if (backend_ == EngineBackend::TensorRT && pimpl_->context)
        {
            if (batch_size < 1 || batch_size > pimpl_->max_batch_size)
            {
                throw std::runtime_error("[InferenceEngine] batch_size " + std::to_string(batch_size) +
                                         " exceeds max supported " + std::to_string(pimpl_->max_batch_size));
            }

            auto t_start = std::chrono::high_resolution_clock::now();

            // Set dynamic input dimensions if engine is dynamic
            if (pimpl_->is_dynamic)
            {
#if NV_TENSORRT_MAJOR >= 10 || ASTRO_TRT_NAMED_IO
                nvinfer1::Dims4 in_dims{batch_size, 3, pimpl_->input_h, pimpl_->input_w};
                if (!pimpl_->context->setInputShape(pimpl_->input_name.c_str(), in_dims))
                {
                    throw std::runtime_error("[InferenceEngine] TensorRT setInputShape failed for batch size " +
                                             std::to_string(batch_size));
                }
#endif
            }

            // Set tensor addresses
#if NV_TENSORRT_MAJOR >= 10
            if (!pimpl_->context->setInputTensorAddress(pimpl_->input_name.c_str(), pimpl_->d_input) ||
                !pimpl_->context->setOutputTensorAddress(pimpl_->output0_name.c_str(), pimpl_->d_output0) ||
                !pimpl_->context->setOutputTensorAddress(pimpl_->output1_name.c_str(), pimpl_->d_output1))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT setInput/OutputTensorAddress failed.");
            }
            if (!pimpl_->context->enqueueV3(pimpl_->stream))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT enqueueV3 failed.");
            }
#elif ASTRO_TRT_NAMED_IO
            if (!pimpl_->context->setTensorAddress(pimpl_->input_name.c_str(), pimpl_->d_input) ||
                !pimpl_->context->setTensorAddress(pimpl_->output0_name.c_str(), pimpl_->d_output0) ||
                !pimpl_->context->setTensorAddress(pimpl_->output1_name.c_str(), pimpl_->d_output1))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT setTensorAddress failed.");
            }
            if (!pimpl_->context->enqueueV3(pimpl_->stream))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT enqueueV3 failed.");
            }
#else
            void *bindings[3] = {pimpl_->d_input, pimpl_->d_output0, pimpl_->d_output1};
            if (!pimpl_->context->enqueueV2(bindings, pimpl_->stream, nullptr))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT enqueueV2 failed.");
            }
#endif

            // Download outputs (per-frame sizes read from the engine at init)
            const size_t kSingleOutput0Floats = pimpl_->out0_floats;
            const size_t kSingleOutput1Floats = pimpl_->out1_floats;

            std::vector<float> host_out0(batch_size * kSingleOutput0Floats);
            std::vector<float> host_out1(download_masks_ ? batch_size * kSingleOutput1Floats : 0);

            cudaMemcpyAsync(host_out0.data(), pimpl_->d_output0,
                            batch_size * kSingleOutput0Floats * sizeof(float),
                            cudaMemcpyDeviceToHost, pimpl_->stream);
            if (download_masks_)
                cudaMemcpyAsync(host_out1.data(), pimpl_->d_output1,
                                batch_size * kSingleOutput1Floats * sizeof(float),
                                cudaMemcpyDeviceToHost, pimpl_->stream);

            if (!cudaOk(cudaStreamSynchronize(pimpl_->stream), "inference sync"))
                throw std::runtime_error("[InferenceEngine] CUDA error during inference.");

            // Slice output to each batch slot
            batch_outputs.resize(batch_size);
            for (int b = 0; b < batch_size; ++b)
            {
                batch_outputs[b]["output0"].assign(
                    host_out0.begin() + b * kSingleOutput0Floats,
                    host_out0.begin() + (b + 1) * kSingleOutput0Floats);
                if (download_masks_)
                    batch_outputs[b]["output1"].assign(
                        host_out1.begin() + b * kSingleOutput1Floats,
                        host_out1.begin() + (b + 1) * kSingleOutput1Floats);
            }

            auto t_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
#endif
        (void)batch_size;
        (void)batch_outputs;
        throw std::runtime_error("[InferenceEngine] forwardBatchFromDevice() requires a TensorRT engine.");
    }

    double InferenceEngine::forwardOpenCV(const std::vector<float> &input_tensor,
                                          std::map<std::string, std::vector<float>> &output_tensors,
                                          std::chrono::high_resolution_clock::time_point t_start)
    {
        if (input_tensor.size() != pimpl_->in_floats)
            throw std::runtime_error("[InferenceEngine] input tensor has " + std::to_string(input_tensor.size()) +
                                     " floats, model expects " + std::to_string(pimpl_->in_floats));
        cv::Mat input_blob(4, std::vector<int>{1, 3, pimpl_->input_h, pimpl_->input_w}.data(), CV_32F,
                           const_cast<float *>(input_tensor.data()));
        pimpl_->dnn_net.setInput(input_blob, "images");

        std::vector<cv::Mat> net_outputs;
        std::vector<std::string> out_names = {"output0", "output1"};
        pimpl_->dnn_net.forward(net_outputs, out_names);

        // Extract output0 [1, 4 + nc + 32 + 2, A]
        if (net_outputs.size() >= 1)
        {
            const cv::Mat &out0 = net_outputs[0];
            output_tensors["output0"].assign((float *)out0.data, (float *)out0.data + out0.total());
        }
        // Extract output1 [1, 32, H/4, W/4]
        if (net_outputs.size() >= 2)
        {
            const cv::Mat &out1 = net_outputs[1];
            output_tensors["output1"].assign((float *)out1.data, (float *)out1.data + out1.total());
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }

} // namespace astro
