/**
 * @file astro_engine.cpp
 * @brief High-Performance Neural Execution Engine Implementation.
 */

#include "astro_engine.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <chrono>
#include <cstring>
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

#if defined(HAS_TENSORRT)
        nvinfer1::IRuntime *runtime{nullptr};
        nvinfer1::ICudaEngine *engine{nullptr};
        nvinfer1::IExecutionContext *context{nullptr};
        cudaStream_t stream{nullptr};
        std::string input_name;
        std::string output0_name{"output0"};
        std::string output1_name{"output1"};
        void *d_input{nullptr};
        void *d_output0{nullptr};
        void *d_output1{nullptr};
        size_t input_size{1 * 3 * 640 * 640 * sizeof(float)};
        size_t output0_size{1 * 42 * 8400 * sizeof(float)};
        size_t output1_size{1 * 32 * 160 * 160 * sizeof(float)};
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
            std::cerr << "[InferenceEngine] Reconfigure CMake with TensorRT + CUDA runtime headers/libs, then rebuild ASTROxDEPLOYMENT (scripts/build.sh)." << std::endl;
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

            // The host buffers are float32 with fixed shapes; an engine with FP16 I/O or another
            // input size would silently produce garbage, so reject it here.
            auto check_tensor = [this](const std::string &name, size_t expected_bytes) -> bool
            {
                if (pimpl_->engine->getTensorDataType(name.c_str()) != nvinfer1::DataType::kFLOAT)
                {
                    std::cerr << "[InferenceEngine] Error: tensor '" << name << "' is not float32. "
                              << "Build the engine from an ONNX with float32 inputs/outputs "
                              << "(FP16 weights are fine: trtexec --fp16)." << std::endl;
                    return false;
                }
                nvinfer1::Dims dims = pimpl_->engine->getTensorShape(name.c_str());
                int64_t volume = 1;
                for (int32_t d = 0; d < dims.nbDims; ++d)
                    volume *= static_cast<int64_t>(dims.d[d]);
                if (volume * static_cast<int64_t>(sizeof(float)) != static_cast<int64_t>(expected_bytes))
                {
                    std::cerr << "[InferenceEngine] Error: tensor '" << name << "' has " << volume
                              << " elements, expected " << expected_bytes / sizeof(float)
                              << " (static 1x3x640x640 model with outputs 1x42x8400 and 1x32x160x160)." << std::endl;
                    return false;
                }
                return true;
            };
            if (!check_tensor(pimpl_->input_name, pimpl_->input_size) ||
                !check_tensor(pimpl_->output0_name, pimpl_->output0_size) ||
                !check_tensor(pimpl_->output1_name, pimpl_->output1_size))
                return false;
#endif

            if (!cudaOk(cudaStreamCreate(&pimpl_->stream), "cudaStreamCreate") ||
                !cudaOk(cudaMalloc(&pimpl_->d_input, pimpl_->input_size), "cudaMalloc(input)") ||
                !cudaOk(cudaMalloc(&pimpl_->d_output0, pimpl_->output0_size), "cudaMalloc(output0)") ||
                !cudaOk(cudaMalloc(&pimpl_->d_output1, pimpl_->output1_size), "cudaMalloc(output1)"))
                return false;

            std::cout << "[InferenceEngine] TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR
                      << " engine loaded and GPU buffers allocated." << std::endl;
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
            backend_ = EngineBackend::OpenCV_ONNX;
            std::cout << "[InferenceEngine] Loaded ONNX model with OpenCV DNN runtime." << std::endl;
            return true;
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
            // 1. Host-to-Device DMA Transfer, then the same path as GPU-preprocessed input
            cudaMemcpyAsync(pimpl_->d_input, input_tensor.data(), pimpl_->input_size,
                            cudaMemcpyHostToDevice, pimpl_->stream);
            forwardFromDevice(output_tensors);
            auto t_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
#endif

        // OpenCV DNN Forward Pass
        return forwardOpenCV(input_tensor, output_tensors, t_start);
    }

    double InferenceEngine::forwardFromDevice(std::map<std::string, std::vector<float>> &output_tensors)
    {
#if defined(HAS_TENSORRT)
        if (backend_ == EngineBackend::TensorRT && pimpl_->context)
        {
            auto t_start = std::chrono::high_resolution_clock::now();

            // 2. Set Tensor Addresses (TensorRT 10+: typed setters; 8.5-9.x: setTensorAddress; older: bindings)
#if NV_TENSORRT_MAJOR >= 10
            if (!pimpl_->context->setInputTensorAddress(pimpl_->input_name.c_str(), pimpl_->d_input))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT setInputTensorAddress failed.");
            }
            if (!pimpl_->context->setOutputTensorAddress(pimpl_->output0_name.c_str(), pimpl_->d_output0))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT setOutputTensorAddress failed for output0.");
            }
            if (!pimpl_->context->setOutputTensorAddress(pimpl_->output1_name.c_str(), pimpl_->d_output1))
            {
                throw std::runtime_error("[InferenceEngine] TensorRT setOutputTensorAddress failed for output1.");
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

            // 3. Device-to-Host DMA Transfer
            output_tensors["output0"].resize(42 * 8400);
            output_tensors["output1"].resize(32 * 160 * 160);

            cudaMemcpyAsync(output_tensors["output0"].data(), pimpl_->d_output0, pimpl_->output0_size,
                            cudaMemcpyDeviceToHost, pimpl_->stream);
            cudaMemcpyAsync(output_tensors["output1"].data(), pimpl_->d_output1, pimpl_->output1_size,
                            cudaMemcpyDeviceToHost, pimpl_->stream);

            cudaStreamSynchronize(pimpl_->stream);

            auto t_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
#endif
        (void)output_tensors;
        throw std::runtime_error("[InferenceEngine] forwardFromDevice() needs a TensorRT engine.");
    }

    void *InferenceEngine::inputDeviceBuffer() const
    {
#if defined(HAS_TENSORRT)
        return pimpl_->d_input;
#else
        return nullptr;
#endif
    }

    void *InferenceEngine::cudaStream() const
    {
#if defined(HAS_TENSORRT)
        return pimpl_->stream;
#else
        return nullptr;
#endif
    }

    double InferenceEngine::forwardOpenCV(const std::vector<float> &input_tensor,
                                          std::map<std::string, std::vector<float>> &output_tensors,
                                          std::chrono::high_resolution_clock::time_point t_start)
    {
        cv::Mat input_blob(4, std::vector<int>{1, 3, 640, 640}.data(), CV_32F, const_cast<float *>(input_tensor.data()));
        pimpl_->dnn_net.setInput(input_blob, "images");

        std::vector<cv::Mat> net_outputs;
        std::vector<std::string> out_names = {"output0", "output1"};
        pimpl_->dnn_net.forward(net_outputs, out_names);

        // Extract output0 [1, 42, 8400]
        if (net_outputs.size() >= 1)
        {
            const cv::Mat &out0 = net_outputs[0];
            output_tensors["output0"].assign((float *)out0.data, (float *)out0.data + out0.total());
        }
        // Extract output1 [1, 32, 160, 160]
        if (net_outputs.size() >= 2)
        {
            const cv::Mat &out1 = net_outputs[1];
            output_tensors["output1"].assign((float *)out1.data, (float *)out1.data + out1.total());
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }

} // namespace astro
