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

        /**
         * @brief Decode instance masks on the GPU from the engine's device proto buffer (output1),
         *        filling each Detection::mask. Replaces the per-detection CPU cv::resize path.
         * @param d_proto device pointer to output1 (32 x proto_h x proto_w), e.g. engine.outputDeviceBuffer1()
         * @param proto_h proto grid height (model input height / 4)
         * @param proto_w proto grid width  (model input width / 4)
         * @param info    letterbox geometry of the current frame
         * @param dets    detections carrying mask_coeffs (32) and box; each receives a CV_8U mask
         */
        bool decodeMasks(const void *d_proto, int proto_h, int proto_w,
                         const LetterboxInfo &info, std::vector<Detection> &dets);

        const std::string &lastError() const;
        const std::string &selfTestReport() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace astro
