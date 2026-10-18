// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_ENGINE.HPP — HIGH-PERFORMANCE NEURAL EXECUTION ENGINE ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Wraps NVIDIA TensorRT C++ runtime (FP32/FP16/INT8 engine deserialization,
//           any input size read from the engine, enqueueV3, static/dynamic batch 1 & 2)
//           with OpenCV DNN CPU fallback.
//  Goal   : Deterministic, high-throughput model inference on Jetson and RTX GPUs.
// ─────────────────────────────────────────────────────────────────────────────

#pragma once

#include "astro_types.hpp"
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <chrono>

namespace astro
{

    enum class EngineBackend
    {
        TensorRT = 0,
        OpenCV_ONNX = 1
    };

    class InferenceEngine
    {
    public:
        InferenceEngine();
        ~InferenceEngine();

        /**
         * @brief Load model weights or compiled execution graph
         * @param model_path Path to .engine (TensorRT) or .onnx (ONNX Runtime)
         * @param backend Desired execution backend
         * @return true if initialized successfully
         */
        bool init(const std::string &model_path, EngineBackend backend = EngineBackend::TensorRT);

        /**
         * @brief Execute single-frame forward inference pass from host memory
         * @param input_tensor Preprocessed planar NCHW float buffer (1x3xHxW, see getInputWidth/Height)
         * @param output_tensors Decoded output buffers mapped by output tensor name
         * @return Inference execution latency in milliseconds
         */
        double forward(const std::vector<float> &input_tensor,
                       std::map<std::string, std::vector<float>> &output_tensors);

        /**
         * @brief TensorRT only: run single-frame inference on input already in inputDeviceBuffer(0)
         * @return Inference latency in milliseconds (enqueue + output download)
         */
        double forwardFromDevice(std::map<std::string, std::vector<float>> &output_tensors);

        /**
         * @brief TensorRT only: execute parallel batched inference for `batch_size` frames (1 or 2)
         *        already written contiguously into inputDeviceBuffer(0) and inputDeviceBuffer(1).
         * @param batch_size Number of frames to infer in a single pass (1 or 2)
         * @param batch_outputs Vector of size `batch_size`, each receiving {"output0", "output1"} for view `b`
         * @return Total batch inference latency in milliseconds
         */
        double forwardBatchFromDevice(int batch_size,
                                      std::vector<std::map<std::string, std::vector<float>>> &batch_outputs);

        /**
         * @brief Device pointer of the 3xHxW float input for `batch_idx` (0 or 1).
         */
        void *inputDeviceBuffer(int batch_idx = 0) const;

        /** @brief TensorRT device pointer to output1 (proto, 32 x H/4 x W/4) for a batch view; valid after
         *  a forward until the next. Lets GpuPreprocessor::decodeMasks decode masks on-device (no D2H). */
        const void *outputDeviceBuffer1(int batch_idx = 0) const;

        /**
         * @brief Copy preprocessed host tensor to device input buffer for batch_idx (0 or 1).
         */
        void copyToInputDeviceBuffer(int batch_idx, const std::vector<float> &host_tensor);

        /**
         * @brief Skip downloading the 32 mask prototypes (output1, 1.3-7.4 MB per view) when no consumer
         *        needs masks: boxes, classes and root points come from output0 alone. Default: true.
         */
        void setDownloadMasks(bool enable) { download_masks_ = enable; }
        bool downloadMasks() const { return download_masks_; }

        /** @brief cudaStream_t used for inference (nullptr unless TensorRT). */
        void *cudaStream() const;

        /** @brief Check if TensorRT hardware backend is active. */
        bool isTensorRTScaled() const { return backend_ == EngineBackend::TensorRT; }

        /** @brief Maximum batch size supported by the loaded engine (1 or 2). */
        int maxBatchSize() const;

        /** @brief output0 channel count read from the model: 4 (box) + nc + 32 (mask) + 2 (root). */
        int numOutputChannels() const;

        /** @brief Number of anchors in output0 (8400 at 640x640, 18900 at 960x960; P2 variant: 34000 at 640). */
        int numAnchors() const;

        /** @brief Class count of the loaded model, derived from output0 (binary: 2, legacy: 4). */
        int numClasses() const { return numOutputChannels() - 4 - 32 - 2; }

        /** @brief Model input resolution, read from the engine (or the ONNX export) at init. */
        int getInputWidth() const;
        int getInputHeight() const;
        int getInputChannels() const { return 3; }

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
