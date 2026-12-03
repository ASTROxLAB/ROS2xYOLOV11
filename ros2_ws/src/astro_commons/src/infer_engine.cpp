// Runtime implementation for OpenVINO, TensorRT, and OpenCV DNN inference backends.

#include "infer_engine.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <chrono>
#include <cstring>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <opencv2/dnn.hpp>

#if defined(HAS_OPENVINO)
#include <openvino/openvino.hpp>

namespace
{
    std::string cleanOvDeviceName(std::string s)
    {
        for (const char *tok : {"(R)", "(TM)"})
        {
            for (size_t pos = s.find(tok); pos != std::string::npos; pos = s.find(tok))
                s.erase(pos, std::strlen(tok));
        }
        std::string out;
        out.reserve(s.size());
        bool prev_space = true;
        for (unsigned char c : s)
        {
            if (std::isspace(c))
            {
                if (!prev_space)
                    out.push_back(' ');
                prev_space = true;
            }
            else
            {
                out.push_back(static_cast<char>(c));
                prev_space = false;
            }
        }
        if (!out.empty() && out.back() == ' ')
            out.pop_back();
        return out;
    }

    // Prefer a discrete Intel Arc GPU (GPU.1) over integrated graphics (GPU.0) when generic "GPU" is requested.
    std::string selectOvDevice(ov::Core &core, const std::string &requested)
    {
        if (requested != "GPU")
            return requested;
        try
        {
            std::vector<std::string> gpus;
            for (const auto &d : core.get_available_devices())
                if (d.rfind("GPU.", 0) == 0)
                    gpus.push_back(d);
            if (gpus.size() > 1)
            {
                for (const auto &d : gpus)
                {
                    try
                    {
                        if (core.get_property(d, ov::device::type) == ov::device::Type::DISCRETE)
                            return d;
                    }
                    catch (const std::exception &)
                    {
                    }
                }
            }
        }
        catch (const std::exception &)
        {
        }
        return requested;
    }

    std::string formatOvExecDevices(ov::Core &core, const ov::CompiledModel &compiled, const std::string &fallback)
    {
        std::vector<std::string> devs;
        try
        {
            devs = compiled.get_property(ov::execution_devices);
        }
        catch (const std::exception &)
        {
        }
        if (devs.empty())
            devs.push_back(fallback);
        std::string out;
        for (size_t i = 0; i < devs.size(); ++i)
        {
            std::string label = devs[i];
            if (devs[i].rfind("GPU", 0) == 0 || devs[i].rfind("NPU", 0) == 0)
            {
                try
                {
                    const std::string full = cleanOvDeviceName(core.get_property(devs[i], ov::device::full_name));
                    if (!full.empty())
                        label += " (" + full + ")";
                }
                catch (const std::exception &)
                {
                }
            }
            out += (i ? "," : "") + label;
        }
        return out;
    }
} // namespace
#endif

#if defined(HAS_TENSORRT)
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#if defined(__linux__)
#include <dlfcn.h>
#include <link.h>
#include <mutex>
#endif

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

#if defined(__linux__)
// When libnvinfer comes from a pip/conda tensorrt_libs wheel, preload its sibling nvidia/*/lib
// SONAMEs (e.g. libnvrtc.so.12) locally so TensorRT's internal dlopen succeeds without LD_LIBRARY_PATH.
static std::string findLibNvinferPath()
{
    Dl_info dli{};
    if (dladdr(reinterpret_cast<const void *>(&createInferRuntime_INTERNAL), &dli) && dli.dli_fname)
    {
        std::filesystem::path p(dli.dli_fname);
        if (p.filename().string().find("nvinfer") != std::string::npos)
            return dli.dli_fname;
    }
    std::string found;
    dl_iterate_phdr(
        [](struct dl_phdr_info *info, size_t, void *data) -> int
        {
            if (info->dlpi_name && info->dlpi_name[0] != '\0')
            {
                const std::string name = std::filesystem::path(info->dlpi_name).filename().string();
                if (name.rfind("libnvinfer.so", 0) == 0)
                {
                    *static_cast<std::string *>(data) = info->dlpi_name;
                    return 1;
                }
            }
            return 0;
        },
        &found);
    return found;
}

static void preloadWheelCudaLibs()
{
    static std::once_flag once;
    std::call_once(once, []() {
        const std::string trt_path = findLibNvinferPath();
        if (trt_path.empty())
            return;
        const std::filesystem::path trt_dir = std::filesystem::path(trt_path).parent_path();
        if (trt_dir.filename() != "tensorrt_libs")
            return;
        const std::filesystem::path nvidia_dir = trt_dir.parent_path() / "nvidia";
        std::error_code ec;
        if (!std::filesystem::is_directory(nvidia_dir, ec))
            return;
        for (const char *sub : {"nvjitlink", "cuda_runtime", "cuda_nvrtc", "cublas", "cudnn"})
        {
            const std::filesystem::path lib_dir = nvidia_dir / sub / "lib";
            if (!std::filesystem::is_directory(lib_dir, ec))
                continue;
            std::vector<std::filesystem::path> libs;
            for (const auto &entry : std::filesystem::directory_iterator(lib_dir, ec))
            {
                if (!entry.is_regular_file(ec) && !entry.is_symlink(ec))
                    continue;
                const std::string fname = entry.path().filename().string();
                if (fname.rfind("lib", 0) == 0 && fname.find(".so.") != std::string::npos &&
                    fname.find(".alt.so.") == std::string::npos)
                    libs.push_back(entry.path());
            }
            std::sort(libs.begin(), libs.end());
            for (const auto &p : libs)
            {
                const std::string fname = p.filename().string();
                if (dlopen(fname.c_str(), RTLD_LAZY | RTLD_NOLOAD) == nullptr)
                    dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
    });
}
#else
static void preloadWheelCudaLibs() {}
#endif
#endif

namespace astro
{

    struct InferenceEngine::Impl
    {
        std::string device_name{"CPU"};
        cv::dnn::Net dnn_net;
        int max_batch_size{1};
        bool is_dynamic{false};
        // Input resolution read from the model (TensorRT engine / OpenVINO IR / ONNX), never assumed
        int input_w{640};
        int input_h{640};
        size_t in_floats{3 * 640 * 640}; ///< per frame
        // Output geometry read from the model: output0 [B, C, A], output1 [B, 32, H/4, W/4]
        int out0_channels{0};
        int num_anchors{0};
        size_t out0_floats{0}; ///< per frame
        size_t out1_floats{0}; ///< per frame

#if defined(HAS_OPENVINO)
        ov::Core ov_core;
        ov::CompiledModel ov_compiled;
        ov::InferRequest ov_request;
        size_t ov_out0_idx{0};
        size_t ov_out1_idx{1};
        std::vector<float> ov_pad_buf; ///< reusable 2*in_floats buffer when static batch-2 runs batch_size=1
#endif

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

    int InferenceEngine::getInputWidth() const
    {
        return pimpl_ ? pimpl_->input_w : 640;
    }

    int InferenceEngine::getInputHeight() const
    {
        return pimpl_ ? pimpl_->input_h : 640;
    }

    const char *InferenceEngine::backendName() const
    {
        switch (backend_)
        {
        case EngineBackend::TensorRT:
            return "TensorRT";
        case EngineBackend::OpenVINO:
            return "OpenVINO";
        case EngineBackend::OpenCV_ONNX:
        default:
            return "OpenCV_ONNX";
        }
    }

    const std::string &InferenceEngine::deviceName() const
    {
        static const std::string kCpu = "CPU";
        return pimpl_ ? pimpl_->device_name : kCpu;
    }

    // anchors: one per cell at strides 8, 16, 32, plus stride 4 for the P2 model (boxes are decoded in the graph)
    static int expectedAnchors(int h, int w, bool p2 = false)
    {
        int a = p2 ? (h / 4) * (w / 4) : 0;
        for (int s : {8, 16, 32})
            a += (h / s) * (w / s);
        return a;
    }

    // output: [box 4 | cls nc | mask 32 | root 2] x anchors, proto 32 x H/4 x W/4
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
                      << anchors << (p2 ? " (P2-P5)" : "") << " (nc=" << nc << ")" << std::endl;
        return true;
    }

    // Read export sidecar '<model>.json' -> "imgsz", or 0 when absent.
    static int sidecarImgsz(const std::string &model_path)
    {
        const size_t dot = model_path.find_last_of('.');
        std::string base = dot == std::string::npos ? model_path : model_path.substr(0, dot);
        if (base.size() > 5 && base.compare(base.size() - 5, 5, ".fp16") == 0) // best_960.fp16.onnx shares best_960.json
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

    bool InferenceEngine::init(const std::string &model_path,
                               EngineBackend backend,
                               const std::string &ov_device,
                               const std::string &ov_cache_dir)
    {
        backend_ = backend;

        std::cout << "[InferenceEngine] Initializing model from: " << model_path << std::endl;

#if !defined(HAS_TENSORRT)
        if (backend == EngineBackend::TensorRT || model_path.find(".engine") != std::string::npos)
        {
            std::cerr << "[InferenceEngine] Error: TensorRT backend requested, but this binary was built without HAS_TENSORRT=1." << std::endl;
            std::cerr << "[InferenceEngine] Reconfigure CMake with TensorRT + CUDA runtime headers/libs, then rebuild the workspace." << std::endl;
            return false;
        }
#endif

#if !defined(HAS_OPENVINO)
        (void)ov_device; // only the OpenVINO backend uses these two
        (void)ov_cache_dir;
        if (backend == EngineBackend::OpenVINO || model_path.find(".xml") != std::string::npos)
        {
            std::cerr << "[InferenceEngine] Error: OpenVINO backend requested, but this binary was built without HAS_OPENVINO=1." << std::endl;
            std::cerr << "[InferenceEngine] Install Intel OpenVINO Runtime and rebuild." << std::endl;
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

            preloadWheelCudaLibs();
            pimpl_->runtime = nvinfer1::createInferRuntime(gLogger);
            pimpl_->engine = pimpl_->runtime->deserializeCudaEngine(engine_data.data() + engine_offset, size - engine_offset);
            if (!pimpl_->engine)
            {
                std::cerr << "[InferenceEngine] Error: Failed to deserialize TensorRT engine.\n"
                          << "  An .engine only runs on the TensorRT version and GPU it was built with\n"
                          << "  (this binary: TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "." << NV_TENSORRT_PATCH << ").\n"
                          << "  Rebuild it on this device from the ONNX: ./export/build_engine.sh" << std::endl;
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

            // output channels: 40 for the binary model, 42 for the old 4-class one (dynamic engines need the input shape set first)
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
                !cudaOk(cudaMemset(pimpl_->d_input, 0, pimpl_->input_size), "cudaMemset(input)") ||
                !cudaOk(cudaMalloc(&pimpl_->d_output0, pimpl_->output0_size), "cudaMalloc(output0)") ||
                !cudaOk(cudaMalloc(&pimpl_->d_output1, pimpl_->output1_size), "cudaMalloc(output1)"))
                return false;

            pimpl_->device_name = "CUDA";
            std::cout << "[InferenceEngine] TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR
                      << " engine loaded. Max batch: " << pimpl_->max_batch_size
                      << ", GPU buffers allocated." << std::endl;
            return true;
        }
#endif

#if defined(HAS_OPENVINO)
        if (backend == EngineBackend::OpenVINO)
        {
            try
            {
                if (!ov_cache_dir.empty())
                {
                    std::error_code ec;
                    std::filesystem::create_directories(ov_cache_dir, ec);
                    pimpl_->ov_core.set_property(ov::cache_dir(ov_cache_dir));
                }

                std::shared_ptr<ov::Model> model = pimpl_->ov_core.read_model(model_path);
                if (model->inputs().empty() || model->outputs().size() < 2)
                {
                    std::cerr << "[InferenceEngine] Error: OpenVINO model must have 1 input and at least 2 outputs "
                              << "(got " << model->inputs().size() << " in, " << model->outputs().size() << " out)."
                              << std::endl;
                    return false;
                }

                // Map output0 ([B, 4 + nc + 32 + 2, A]) and output1 ([B, 32, H/4, W/4]) by name or rank/index
                const auto &outputs = model->outputs();
                auto find_out_by_name = [&outputs](const std::string &name) -> int
                {
                    for (size_t i = 0; i < outputs.size(); ++i)
                    {
                        const auto &names = outputs[i].get_names();
                        if (names.count(name) > 0)
                            return static_cast<int>(i);
                    }
                    return -1;
                };
                int idx0 = find_out_by_name("output0");
                int idx1 = find_out_by_name("output1");
                if (idx0 < 0 || idx1 < 0)
                {
                    for (size_t i = 0; i < outputs.size(); ++i)
                    {
                        const auto r = outputs[i].get_partial_shape().rank();
                        if (idx0 < 0 && r.is_static() && r.get_length() == 3)
                            idx0 = static_cast<int>(i);
                        else if (idx1 < 0 && r.is_static() && r.get_length() == 4)
                            idx1 = static_cast<int>(i);
                    }
                }
                if (idx0 < 0)
                    idx0 = 0;
                if (idx1 < 0)
                    idx1 = (idx0 == 0) ? 1 : 0;
                pimpl_->ov_out0_idx = static_cast<size_t>(idx0);
                pimpl_->ov_out1_idx = static_cast<size_t>(idx1);

                ov::PartialShape in_pshape = model->input(0).get_partial_shape();
                if (!in_pshape.rank().is_static() || in_pshape.rank().get_length() != 4 ||
                    (in_pshape[1].is_static() && in_pshape[1].get_length() != 3))
                {
                    std::cerr << "[InferenceEngine] Error: OpenVINO model expected input shape [B, 3, H, W], got "
                              << in_pshape << "." << std::endl;
                    return false;
                }

                const int sidecar_sz = sidecarImgsz(model_path);
                pimpl_->input_h = in_pshape[2].is_static() ? static_cast<int>(in_pshape[2].get_length()) : sidecar_sz;
                pimpl_->input_w = in_pshape[3].is_static() ? static_cast<int>(in_pshape[3].get_length()) : sidecar_sz;
                if (pimpl_->input_h <= 0 || pimpl_->input_w <= 0 || pimpl_->input_h % 32 || pimpl_->input_w % 32)
                {
                    std::cerr << "[InferenceEngine] Error: OpenVINO input size " << pimpl_->input_w << "x"
                              << pimpl_->input_h << " must be static positive multiples of 32 "
                              << "(for dynamic spatial models, provide '<model>.json' or export static shapes)."
                              << std::endl;
                    return false;
                }
                pimpl_->in_floats = static_cast<size_t>(3) * pimpl_->input_h * pimpl_->input_w;

                const bool targets_npu = (ov_device == "NPU" || ov_device.rfind("NPU.", 0) == 0 ||
                                          ov_device.find("NPU") != std::string::npos);
                if (targets_npu && (model->is_dynamic() || !in_pshape.is_static()))
                {
                    int static_b = 2;
                    if (in_pshape[0].is_static())
                        static_b = std::clamp(static_cast<int>(in_pshape[0].get_length()), 1, 2);
                    else if (in_pshape[0].get_max_length() == 1)
                        static_b = 1;
                    try
                    {
                        model->reshape(ov::PartialShape{ov::Dimension(static_b), 3, pimpl_->input_h, pimpl_->input_w});
                        in_pshape = model->input(0).get_partial_shape();
                        std::cout << "[InferenceEngine] Reshaped dynamic model to static [" << static_b << ", 3, "
                                  << pimpl_->input_h << ", " << pimpl_->input_w << "] for Intel NPU." << std::endl;
                    }
                    catch (const std::exception &re)
                    {
                        std::cerr << "[InferenceEngine] Error: Intel NPU requires static shapes, and reshaping failed ("
                                  << re.what() << "). Convert with static input shape, e.g.:\n"
                                  << "  ovc " << model_path << " --input \"[2,3," << pimpl_->input_h << ","
                                  << pimpl_->input_w << "]\" --compress_to_fp16" << std::endl;
                        return false;
                    }
                    if (model->is_dynamic())
                    {
                        std::cerr << "[InferenceEngine] Error: Intel NPU requires static shapes, but model still has "
                                     "dynamic internal operations after input reshape. Export static ONNX/IR first."
                                  << std::endl;
                        return false;
                    }
                }

                if (in_pshape[0].is_static())
                {
                    int b = static_cast<int>(in_pshape[0].get_length());
                    if (b < 1)
                    {
                        std::cerr << "[InferenceEngine] Error: invalid static batch size " << b << "." << std::endl;
                        return false;
                    }
                    if (b > 2)
                    {
                        model->reshape(ov::PartialShape{2, 3, pimpl_->input_h, pimpl_->input_w});
                        b = 2;
                    }
                    else if (!in_pshape[2].is_static() || !in_pshape[3].is_static() || !in_pshape[1].is_static())
                    {
                        model->reshape(ov::PartialShape{b, 3, pimpl_->input_h, pimpl_->input_w});
                    }
                    pimpl_->is_dynamic = false;
                    pimpl_->max_batch_size = b;
                    std::cout << "[InferenceEngine] OpenVINO static batch model detected. Batch size: "
                              << pimpl_->max_batch_size << std::endl;
                }
                else
                {
                    // Dynamic batch (B = -1): bound to [1..2, 3, H, W] so max_batch_size is capped at 2
                    const int max_b = (in_pshape[0].get_max_length() == 1) ? 1 : 2;
                    model->reshape(ov::PartialShape{ov::Dimension(1, max_b), 3, pimpl_->input_h, pimpl_->input_w});
                    pimpl_->is_dynamic = (max_b > 1);
                    pimpl_->max_batch_size = max_b;
                    std::cout << "[InferenceEngine] OpenVINO dynamic batch model detected. Max batch size: "
                              << pimpl_->max_batch_size << std::endl;
                }

                // Enforce FP32 I/O tensors at the C++ boundary even if the IR/ONNX uses FP16 internally
                {
                    ov::preprocess::PrePostProcessor ppp(model);
                    ppp.input(0).tensor().set_element_type(ov::element::f32);
                    ppp.output(pimpl_->ov_out0_idx).tensor().set_element_type(ov::element::f32);
                    ppp.output(pimpl_->ov_out1_idx).tensor().set_element_type(ov::element::f32);
                    model = ppp.build();
                }

                const ov::PartialShape o0 = model->output(pimpl_->ov_out0_idx).get_partial_shape();
                const ov::PartialShape o1 = model->output(pimpl_->ov_out1_idx).get_partial_shape();
                if (!o0.rank().is_static() || o0.rank().get_length() != 3 || !o0[1].is_static() || !o0[2].is_static() ||
                    !o1.rank().is_static() || o1.rank().get_length() != 4 ||
                    !o1[1].is_static() || !o1[2].is_static() || !o1[3].is_static())
                {
                    std::cerr << "[InferenceEngine] Error: unexpected OpenVINO output shapes: output0=" << o0
                              << ", output1=" << o1 << std::endl;
                    return false;
                }

                pimpl_->out0_channels = static_cast<int>(o0[1].get_length());
                pimpl_->num_anchors = static_cast<int>(o0[2].get_length());
                pimpl_->out0_floats = static_cast<size_t>(pimpl_->out0_channels) * pimpl_->num_anchors;
                pimpl_->out1_floats = static_cast<size_t>(o1[1].get_length()) *
                                      static_cast<size_t>(o1[2].get_length()) *
                                      static_cast<size_t>(o1[3].get_length());
                if (!checkOutputGeometry(pimpl_->out0_channels, pimpl_->num_anchors, pimpl_->out1_floats,
                                         pimpl_->input_h, pimpl_->input_w))
                    return false;

                if (!pimpl_->is_dynamic && pimpl_->max_batch_size == 2)
                    pimpl_->ov_pad_buf.assign(2 * pimpl_->in_floats, 0.0f);

                const std::string target_dev = selectOvDevice(pimpl_->ov_core, ov_device);
                ov::AnyMap config;
                config.emplace(ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
                if (target_dev.rfind("GPU", 0) == 0)
                    config.emplace(ov::hint::inference_precision(ov::element::f16));

                pimpl_->ov_compiled = pimpl_->ov_core.compile_model(model, target_dev, config);
                pimpl_->ov_request = pimpl_->ov_compiled.create_infer_request();

                const std::string exec_devs = formatOvExecDevices(pimpl_->ov_core, pimpl_->ov_compiled, target_dev);
                pimpl_->device_name = exec_devs;
                backend_ = EngineBackend::OpenVINO;

                std::cout << "[InferenceEngine] OpenVINO Runtime (" << ov::get_openvino_version().buildNumber
                          << ") compiled for '" << target_dev << "' -> execution_devices=[" << exec_devs
                          << "], max batch: " << pimpl_->max_batch_size
                          << (ov_cache_dir.empty() ? "" : ", cache_dir: " + ov_cache_dir) << std::endl;
                return true;
            }
            catch (const std::exception &e)
            {
                std::cerr << "[InferenceEngine] OpenVINO initialization failed on device '" << ov_device
                          << "': " << e.what() << std::endl;
                try
                {
                    std::string avail;
                    for (const auto &d : pimpl_->ov_core.get_available_devices())
                        avail += (avail.empty() ? "" : ", ") + d;
                    std::cerr << "  Available OpenVINO devices: [" << avail << "]" << std::endl;
                }
                catch (const std::exception &)
                {
                }
                if (ov_device.rfind("GPU", 0) == 0)
                    std::cerr << "  Hint: Install intel-opencl-icd + libze-intel-gpu1, add $USER to 'render' group "
                                 "(re-login), or use DEVICE=CPU on non-Intel GPUs." << std::endl;
                return false;
            }
        }
#endif

        // Fallback or explicit OpenCV DNN / ONNX Backend
        try
        {
            pimpl_->dnn_net = cv::dnn::readNetFromONNX(model_path);
            pimpl_->dnn_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            pimpl_->dnn_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            pimpl_->device_name = "CPU";
            pimpl_->max_batch_size = 1;
            pimpl_->is_dynamic = false;
            backend_ = EngineBackend::OpenCV_ONNX;

            // OpenCV DNN has no input shape: use the sidecar size, otherwise try common export sizes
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

#if defined(HAS_OPENVINO)
        if (backend_ == EngineBackend::OpenVINO)
        {
            std::vector<std::map<std::string, std::vector<float>>> batch_outs;
            const double lat = forwardBatch(input_tensor, 1, batch_outs);
            if (!batch_outs.empty())
                output_tensors = std::move(batch_outs[0]);
            return lat;
        }
#endif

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

    double InferenceEngine::forwardBatch(const std::vector<float> &batch_tensor,
                                         int batch_size,
                                         std::vector<std::map<std::string, std::vector<float>>> &batch_outputs)
    {
        if (batch_size < 1 || batch_size > pimpl_->max_batch_size)
        {
            throw std::runtime_error("[InferenceEngine] batch_size " + std::to_string(batch_size) +
                                     " exceeds max supported " + std::to_string(pimpl_->max_batch_size));
        }
        const size_t expected_floats = static_cast<size_t>(batch_size) * pimpl_->in_floats;
        if (batch_tensor.size() != expected_floats)
        {
            throw std::runtime_error("[InferenceEngine] batch_tensor has " + std::to_string(batch_tensor.size()) +
                                     " floats, expected " + std::to_string(expected_floats));
        }

#if defined(HAS_OPENVINO)
        if (backend_ == EngineBackend::OpenVINO)
        {
            auto t_start = std::chrono::high_resolution_clock::now();

            const bool pad_static_b2 = (!pimpl_->is_dynamic && pimpl_->max_batch_size == 2 && batch_size == 1);
            const size_t run_batch = pad_static_b2 ? 2 : static_cast<size_t>(batch_size);
            float *in_ptr = nullptr;
            if (pad_static_b2)
            {
                if (pimpl_->ov_pad_buf.size() != 2 * pimpl_->in_floats)
                    pimpl_->ov_pad_buf.resize(2 * pimpl_->in_floats, 0.0f);
                std::memcpy(pimpl_->ov_pad_buf.data(), batch_tensor.data(), pimpl_->in_floats * sizeof(float));
                std::memset(pimpl_->ov_pad_buf.data() + pimpl_->in_floats, 0, pimpl_->in_floats * sizeof(float));
                in_ptr = pimpl_->ov_pad_buf.data();
            }
            else
            {
                in_ptr = const_cast<float *>(batch_tensor.data()); // zero-copy host tensor wrapper
            }

            ov::Tensor in_ov(ov::element::f32,
                             ov::Shape{run_batch, 3, static_cast<size_t>(pimpl_->input_h),
                                       static_cast<size_t>(pimpl_->input_w)},
                             in_ptr);
            pimpl_->ov_request.set_input_tensor(0, in_ov);
            pimpl_->ov_request.infer();

            const ov::Tensor out0_ov = pimpl_->ov_request.get_output_tensor(pimpl_->ov_out0_idx);
            const float *out0_ptr = out0_ov.data<const float>();
            const float *out1_ptr = nullptr;
            if (download_masks_)
            {
                const ov::Tensor out1_ov = pimpl_->ov_request.get_output_tensor(pimpl_->ov_out1_idx);
                out1_ptr = out1_ov.data<const float>();
            }

            batch_outputs.resize(batch_size);
            for (int b = 0; b < batch_size; ++b)
            {
                batch_outputs[b]["output0"].assign(
                    out0_ptr + static_cast<size_t>(b) * pimpl_->out0_floats,
                    out0_ptr + static_cast<size_t>(b + 1) * pimpl_->out0_floats);
                if (download_masks_)
                {
                    batch_outputs[b]["output1"].assign(
                        out1_ptr + static_cast<size_t>(b) * pimpl_->out1_floats,
                        out1_ptr + static_cast<size_t>(b + 1) * pimpl_->out1_floats);
                }
                else
                {
                    batch_outputs[b].erase("output1");
                }
            }

            auto t_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(t_end - t_start).count();
        }
#endif

#if defined(HAS_TENSORRT)
        if (backend_ == EngineBackend::TensorRT && pimpl_->context)
        {
            cudaMemcpyAsync(pimpl_->d_input, batch_tensor.data(), expected_floats * sizeof(float),
                            cudaMemcpyHostToDevice, pimpl_->stream);
            return forwardBatchFromDevice(batch_size, batch_outputs);
        }
#endif

        auto t_start = std::chrono::high_resolution_clock::now();
        batch_outputs.resize(1);
        return forwardOpenCV(batch_tensor, batch_outputs[0], t_start);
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
