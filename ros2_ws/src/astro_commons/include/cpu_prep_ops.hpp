// OpenCV CPU letterbox resize and BGR -> planar RGB [0, 1] conversion.

#pragma once

#include "vision_types.hpp"
#include <opencv2/opencv.hpp>
#include <vector>

namespace astro
{

    class ImagePreprocessor
    {
    public:
        ImagePreprocessor(int target_width = 640, int target_height = 640);
        ~ImagePreprocessor() = default;

        void process(const cv::Mat &src, std::vector<float> &dst_tensor, LetterboxInfo &info);
        void letterbox(const cv::Mat &src, cv::Mat &dst, LetterboxInfo &info);

    private:
        int target_width_;
        int target_height_;
    };

} // namespace astro
