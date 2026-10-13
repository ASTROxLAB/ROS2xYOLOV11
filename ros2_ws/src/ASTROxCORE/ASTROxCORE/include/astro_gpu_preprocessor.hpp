/**
 * @file astro_gpu_preprocessor.hpp
 * @brief CUDA preprocessing: LAB CLAHE + letterbox + RGB planar normalization, written straight
 *        into the TensorRT input buffer (the frame never comes back to the CPU).
 *
 * The kernels (src/astro_cuda_kernels.cu) are compiled at startup with NVRTC for the GPU that is
 * present, so the same binary source runs on Jetson Xavier (sm_72), Orin (sm_87) and desktop RTX.
 * At init the GPU result is verified against ImagePreprocessor (OpenCV CPU) on synthetic frames and
 * the difference is reported, so every device verifies that it feeds the model the same input.
 */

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
         *        Synchronizes the stream before returning, so the elapsed time is the real GPU cost.
         */
        bool process(const cv::Mat &bgr, void *d_input, LetterboxInfo &info);

        const std::string &lastError() const;
        const std::string &selfTestReport() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace astro
