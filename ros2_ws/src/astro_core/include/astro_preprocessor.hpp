// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_PREPROCESSOR.HPP — CPU REFERENCE PREPROCESSING PIPELINE ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : OpenCV CPU reference implementation of LAB-space CLAHE contrast
//           equalization, aspect-ratio letterboxing, and HWC->CHW normalization.
//  Goal   : Deterministic bit-parity benchmark against the CUDA NVRTC kernel.
// ─────────────────────────────────────────────────────────────────────────────

#pragma once

#include "astro_types.hpp"
#include <opencv2/opencv.hpp>
#include <vector>

namespace astro
{

    class ImagePreprocessor
    {
    public:
        /**
         * @brief Construct a new Image Preprocessor
         * @param target_width Tensor width (default: 640)
         * @param target_height Tensor height (default: 640)
         * @param enable_clahe Enable LAB-space contrast normalization (Solution 2)
         * @param clahe_clip_limit Contrast clipping limit (default: 2.5)
         */
        ImagePreprocessor(int target_width = 640,
                          int target_height = 640,
                          bool enable_clahe = true,
                          float clahe_clip_limit = 2.5f);

        ~ImagePreprocessor() = default;

        /**
         * @brief Apply full preprocessing pipeline
         * @param src Raw input frame from camera or video (BGR format)
         * @param dst_tensor Output contiguous float buffer ready for CUDA host-to-device DMA transfer
         * @param info Output letterbox transformation parameters for reverse coordinate unpadding
         */
        void process(const cv::Mat &src, std::vector<float> &dst_tensor, LetterboxInfo &info);

        /**
         * @brief Apply Contrast Limited Adaptive Histogram Equalization in CIELAB space
         * @param bgr_in Input BGR frame
         * @param bgr_out Enhanced BGR frame with normalized luminosity
         */
        void applyCLAHE(const cv::Mat &bgr_in, cv::Mat &bgr_out);

        /**
         * @brief Resize and pad image to exact target tensor dimensions
         * @param src Input frame
         * @param dst Output target_width x target_height frame with 114 padding
         * @param info Output geometric scale and offset metadata
         */
        void letterbox(const cv::Mat &src, cv::Mat &dst, LetterboxInfo &info);

    private:
        int target_width_;
        int target_height_;
        bool enable_clahe_;
        float clahe_clip_limit_;
        cv::Ptr<cv::CLAHE> clahe_engine_;
    };

} // namespace astro
