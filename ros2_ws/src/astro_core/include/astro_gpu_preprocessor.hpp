// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_GPU_PREPROCESSOR.HPP — ZERO-COPY CUDA NVRTC PREPROCESSOR ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Just-in-time NVRTC compiled CUDA kernels performing LAB-space CLAHE,
//           letterbox affine resizing, and planar float normalization on-device.
//  Goal   : Sub-millisecond preprocessing directly into TensorRT GPU input buffers.
// ─────────────────────────────────────────────────────────────────────────────

#pragma once

#include "astro_types.hpp"
#include <opencv2/core.hpp>
#include <memory>
#include <string>

namespace astro
{

    class GpuPreprocessor
    {
    public:
        GpuPreprocessor(int target_width = 640,
                        int target_height = 640,
                        bool enable_clahe = true,
                        float clahe_clip_limit = 2.5f);
        ~GpuPreprocessor();

        /**
         * @brief Compile kernels, build the color tables and self-test against the CPU path.
         * @param cuda_stream cudaStream_t shared with the inference engine
         * @return false (with lastError()) if CUDA/NVRTC is unavailable or the kernels fail
         */
        bool init(void *cuda_stream);

        /**
         * @brief Preprocess one BGR frame into a device buffer of 3 x H x W floats (RGB, [0,1]).
         * @param sync true: synchronize the stream before returning (elapsed time = real GPU cost).
         *             false: only enqueue on the shared stream, so several views (one GpuPreprocessor per
         *             camera) and the TensorRT pass need a single sync. The instance's staging buffer is
         *             in use until that sync: do not call process() on the SAME instance before it.
         */
        bool process(const cv::Mat &bgr, void *d_input, LetterboxInfo &info, bool sync = true);

        const std::string &lastError() const;
        const std::string &selfTestReport() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace astro
