// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_PREPROCESSOR.CPP — CPU PREPROCESSING SUITE IMPLEMENTATION ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Executes OpenCV CPU LAB CLAHE, dynamic letterbox aspect ratio scaling,
//           and planar float normalizations.
//  Goal   : Robust fallback and verification baseline for the GPU preprocessor.
// ─────────────────────────────────────────────────────────────────────────────

#include "astro_preprocessor.hpp"
#include <algorithm>

namespace astro
{

    ImagePreprocessor::ImagePreprocessor(int target_width,
                                         int target_height,
                                         bool enable_clahe,
                                         float clahe_clip_limit)
        : target_width_(target_width),
          target_height_(target_height),
          enable_clahe_(enable_clahe),
          clahe_clip_limit_(clahe_clip_limit)
    {
        if (enable_clahe_)
        {
            clahe_engine_ = cv::createCLAHE(clahe_clip_limit_, cv::Size(8, 8));
        }
    }

    void ImagePreprocessor::applyCLAHE(const cv::Mat &bgr_in, cv::Mat &bgr_out)
    {
        if (!enable_clahe_ || clahe_engine_.empty())
        {
            bgr_out = bgr_in;
            return;
        }

        cv::Mat lab;
        cv::cvtColor(bgr_in, lab, cv::COLOR_BGR2Lab);

        std::vector<cv::Mat> channels(3);
        cv::split(lab, channels);

        // Equalize only the Luminance (L) channel, preserving color opponency (a, b)
        clahe_engine_->apply(channels[0], channels[0]);

        cv::merge(channels, lab);
        cv::cvtColor(lab, bgr_out, cv::COLOR_Lab2BGR);
    }

    void ImagePreprocessor::letterbox(const cv::Mat &src, cv::Mat &dst, LetterboxInfo &info)
    {
        info.original_width = src.cols;
        info.original_height = src.rows;
        info.target_width = target_width_;
        info.target_height = target_height_;

        float scale = std::min(static_cast<float>(target_width_) / static_cast<float>(src.cols),
                               static_cast<float>(target_height_) / static_cast<float>(src.rows));

        int unpad_w = static_cast<int>(std::round(src.cols * scale));
        int unpad_h = static_cast<int>(std::round(src.rows * scale));

        float dw = static_cast<float>(target_width_ - unpad_w) / 2.0f;
        float dh = static_cast<float>(target_height_ - unpad_h) / 2.0f;

        int top = static_cast<int>(std::round(dh - 0.1f));
        int bottom = static_cast<int>(std::round(dh + 0.1f));
        int left = static_cast<int>(std::round(dw - 0.1f));
        int right = static_cast<int>(std::round(dw + 0.1f));

        // Un-letterboxing must subtract the padding actually applied (integer), not the fractional
        // half-gap: for 1920x1088 dh = 138.5 but top = 138, i.e. a 0.5 px (1.5 px original) bias.
        info.scale = scale;
        info.pad_w = static_cast<float>(left);
        info.pad_h = static_cast<float>(top);

        cv::Mat resized;
        if (src.cols != unpad_w || src.rows != unpad_h)
        {
            cv::resize(src, resized, cv::Size(unpad_w, unpad_h), 0, 0, cv::INTER_LINEAR);
        }
        else
        {
            resized = src;
        }

        cv::copyMakeBorder(resized, dst, top, bottom, left, right,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    }

    void ImagePreprocessor::process(const cv::Mat &src, std::vector<float> &dst_tensor, LetterboxInfo &info)
    {
        // ☀️ Optional CLAHE for outdoor tractor illumination balance
        cv::Mat conditioned;
        if (enable_clahe_)
        {
            applyCLAHE(src, conditioned);
        }
        else
        {
            conditioned = src;
        }

        // 📐 Geometric Letterbox transformation
        cv::Mat letterboxed;
        letterbox(conditioned, letterboxed, info);

        // 🎨 Planar BGR -> RGB and [0, 255] -> [0.0, 1.0] FP32 conversion
        int total_pixels = target_width_ * target_height_;
        dst_tensor.resize(3 * total_pixels);

        float *r_plane = dst_tensor.data();
        float *g_plane = dst_tensor.data() + total_pixels;
        float *b_plane = dst_tensor.data() + 2 * total_pixels;

        for (int y = 0; y < target_height_; ++y)
        {
            const cv::Vec3b *row_ptr = letterboxed.ptr<cv::Vec3b>(y);
            int row_offset = y * target_width_;
            for (int x = 0; x < target_width_; ++x)
            {
                const cv::Vec3b &pixel = row_ptr[x];
                // BGR to RGB normalization
                b_plane[row_offset + x] = static_cast<float>(pixel[0]) / 255.0f;
                g_plane[row_offset + x] = static_cast<float>(pixel[1]) / 255.0f;
                r_plane[row_offset + x] = static_cast<float>(pixel[2]) / 255.0f;
            }
        }
    }

} // namespace astro
