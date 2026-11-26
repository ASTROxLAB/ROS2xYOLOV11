#include "cpu_prep_ops.hpp"
#include <algorithm>

namespace astro
{

    ImagePreprocessor::ImagePreprocessor(int target_width, int target_height)
        : target_width_(target_width), target_height_(target_height) {}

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

        // Store actual integer padding applied so unpadding matches exact pixel offsets.
        info.scale = scale;
        info.pad_w = static_cast<float>(left);
        info.pad_h = static_cast<float>(top);

        cv::Mat resized;
        if (src.cols != unpad_w || src.rows != unpad_h)
            cv::resize(src, resized, cv::Size(unpad_w, unpad_h), 0, 0, cv::INTER_LINEAR);
        else
            resized = src;

        cv::copyMakeBorder(resized, dst, top, bottom, left, right,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    }

    void ImagePreprocessor::process(const cv::Mat &src, std::vector<float> &dst_tensor, LetterboxInfo &info)
    {
        cv::Mat letterboxed;
        letterbox(src, letterboxed, info);

        const int total_pixels = target_width_ * target_height_;
        dst_tensor.resize(3 * total_pixels);

        float *r_plane = dst_tensor.data();
        float *g_plane = dst_tensor.data() + total_pixels;
        float *b_plane = dst_tensor.data() + 2 * total_pixels;

        for (int y = 0; y < target_height_; ++y)
        {
            const cv::Vec3b *row_ptr = letterboxed.ptr<cv::Vec3b>(y);
            const int row_offset = y * target_width_;
            for (int x = 0; x < target_width_; ++x)
            {
                const cv::Vec3b &px = row_ptr[x];
                b_plane[row_offset + x] = static_cast<float>(px[0]) / 255.0f;
                g_plane[row_offset + x] = static_cast<float>(px[1]) / 255.0f;
                r_plane[row_offset + x] = static_cast<float>(px[2]) / 255.0f;
            }
        }
    }

} // namespace astro
