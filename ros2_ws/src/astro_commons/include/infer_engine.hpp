// Unified model wrapper supporting Intel OpenVINO (iGPU / NPU / CPU),
// NVIDIA TensorRT, and OpenCV DNN (ONNX fallback).

#pragma once

#include "vision_types.hpp"
#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace astro
{

    enum class EngineBackend
    {
        TensorRT = 0,
        OpenCV_ONNX = 1,
        OpenVINO = 2
    };

    class InferenceEngine
    {
    public:
        InferenceEngine();
        ~InferenceEngine();

        bool init(const std::string &model_path,
                  EngineBackend backend = EngineBackend::TensorRT,
                  const std::string &ov_device = "GPU",
                  const std::string &ov_cache_dir = "");

        // Single-frame inference from host NCHW float buffer (1x3xHxW); returns latency in ms.
        double forward(const std::vector<float> &input_tensor,
                       std::map<std::string, std::vector<float>> &output_tensors);

        // Host-memory batched inference for 1 or 2 frames stored contiguously in `batch_tensor`.
        double forwardBatch(const std::vector<float> &batch_tensor,
                            int batch_size,
                            std::vector<std::map<std::string, std::vector<float>>> &batch_outputs);

        // TensorRT device-input paths (input already written into inputDeviceBuffer).
        double forwardFromDevice(std::map<std::string, std::vector<float>> &output_tensors);
        double forwardBatchFromDevice(int batch_size,
                                      std::vector<std::map<std::string, std::vector<float>>> &batch_outputs);

        void *inputDeviceBuffer(int batch_idx = 0) const;
        const void *outputDeviceBuffer1(int batch_idx = 0) const;

        // Skip copying output1 (32 mask prototypes) when masks are disabled.
        void setDownloadMasks(bool enable) { download_masks_ = enable; }

        void *cudaStream() const;

        bool isTensorRTScaled() const { return backend_ == EngineBackend::TensorRT; }
        bool isOpenVINO() const { return backend_ == EngineBackend::OpenVINO; }
        const char *backendName() const;
        const std::string &deviceName() const;

        int maxBatchSize() const;
        int numOutputChannels() const;
        int numClasses() const { return numOutputChannels() - 4 - 32 - 2; }
        int getInputWidth() const;
        int getInputHeight() const;

    private:
        double forwardOpenCV(const std::vector<float> &input_tensor,
                             std::map<std::string, std::vector<float>> &output_tensors,
                             std::chrono::high_resolution_clock::time_point t_start);

        struct Impl;
        std::unique_ptr<Impl> pimpl_;
        EngineBackend backend_;
        std::string model_path_;
        bool download_masks_{true};
    };

} // namespace astro
