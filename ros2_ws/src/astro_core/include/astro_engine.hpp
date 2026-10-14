/**
 * @file astro_engine.hpp
 * @brief High-Performance Neural Execution Engine Wrapper for Edge Robotics.
 *
 * Supports:
 *   - NVIDIA TensorRT C++ Runtime API (FP16/FP32 Engine deserialization & CUDA stream execution)
 *   - Static Batch-1, Static Batch-2, and Dynamic Batch (1..2) Execution Profiles
 *   - Universal ONNX / OpenCV DNN execution backend fallback
 *   - Zero-copy pinned memory management
 */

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
         * @param input_tensor Preprocessed planar NCHW float buffer (1x3x640x640)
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
         * @brief Device pointer of the 3x640x640 float input for `batch_idx` (0 or 1).
         */
        void *inputDeviceBuffer(int batch_idx = 0) const;

        /**
         * @brief Copy preprocessed host tensor to device input buffer for batch_idx (0 or 1).
         */
        void copyToInputDeviceBuffer(int batch_idx, const std::vector<float> &host_tensor);

        /** @brief cudaStream_t used for inference (nullptr unless TensorRT). */
        void *cudaStream() const;

        /** @brief Check if TensorRT hardware backend is active. */
        bool isTensorRTScaled() const { return backend_ == EngineBackend::TensorRT; }

        /** @brief Maximum batch size supported by the loaded engine (1 or 2). */
        int maxBatchSize() const;

        int getInputWidth() const { return 640; }
        int getInputHeight() const { return 640; }
        int getInputChannels() const { return 3; }

    private:
        double forwardOpenCV(const std::vector<float> &input_tensor,
                             std::map<std::string, std::vector<float>> &output_tensors,
                             std::chrono::high_resolution_clock::time_point t_start);

        struct Impl;
        std::unique_ptr<Impl> pimpl_;
        EngineBackend backend_;
        std::string model_path_;
    };

} // namespace astro
