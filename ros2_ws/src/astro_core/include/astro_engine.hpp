/**
 * @file astro_engine.hpp
 * @brief High-Performance Neural Execution Engine Wrapper for Edge Robotics.
 *
 * Supports:
 *   - NVIDIA TensorRT C++ Runtime API (FP16/FP32 Engine deserialization & CUDA stream execution)
 *   - Universal ONNX / OpenCV DNN execution backend fallback
 *   - Zero-copy pinned memory management
 *
 * Standards & Guidelines:
 *   - NVIDIA TensorRT Developer Guide v8.6 / v10.x
 *   - Modern C++17 RAII Memory Safety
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
         * @brief Execute forward inference pass
         * @param input_tensor Preprocessed planar NCHW float buffer (1x3x640x640)
         * @param output_tensors Decoded output buffers mapped by output tensor name
         * @return Inference execution latency in milliseconds
         */
        double forward(const std::vector<float> &input_tensor,
                       std::map<std::string, std::vector<float>> &output_tensors);

        /**
         * @brief TensorRT only: run on the input already written to inputDeviceBuffer()
         *        (e.g. by GpuPreprocessor), skipping the host-to-device copy.
         * @return Inference latency in milliseconds (enqueue + output download)
         */
        double forwardFromDevice(std::map<std::string, std::vector<float>> &output_tensors);

        /** @brief Device pointer of the 1x3x640x640 float input (nullptr unless TensorRT). */
        void *inputDeviceBuffer() const;

        /** @brief cudaStream_t used for inference (nullptr unless TensorRT). */
        void *cudaStream() const;

        /**
         * @brief Check if TensorRT hardware backend is active
         */
        bool isTensorRTScaled() const { return backend_ == EngineBackend::TensorRT; }

        /**
         * @brief Get model input tensor dimensions
         */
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
