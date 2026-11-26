// Optional CUDA NVRTC preprocessor and device instance-mask decoder (used with TensorRT).

#pragma once

#include "vision_types.hpp"
#include <memory>
#include <string>
#include <opencv2/core.hpp>

namespace astro
{

    class GpuPreprocessor
    {
    public:
        GpuPreprocessor(int target_width = 640, int target_height = 640);
        ~GpuPreprocessor();

        bool init(void *cuda_stream);

        // When sync=false, work is enqueued on the shared stream without blocking so two camera
        // views and TensorRT inference can synchronize once at the end of the step.
        bool process(const cv::Mat &bgr, void *d_input, LetterboxInfo &info, bool sync = true);

        bool decodeMasks(const void *d_proto, int proto_h, int proto_w,
                         const LetterboxInfo &info, std::vector<Detection> &dets);

        const std::string &lastError() const;
        const std::string &selfTestReport() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace astro
