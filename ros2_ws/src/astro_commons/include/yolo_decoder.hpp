// Decoder and class-aware NMS for YOLO11-Seg-Root outputs:
//   output0: [1, 4 + nc + 32 + 2, anchors] (box, class scores, mask coeffs, stem-root xy)
//   output1: [1, 32, H/4, W/4]             (mask prototypes)

#pragma once

#include "vision_types.hpp"
#include <map>
#include <string>
#include <vector>

namespace astro
{

    class MultiTaskPostprocessor
    {
    public:
        MultiTaskPostprocessor(float conf_thresh = 0.25f,
                               float iou_thresh = 0.60f,
                               bool enable_masks = false,
                               int num_classes = 2);

        ~MultiTaskPostprocessor() = default;

        void decode(const std::map<std::string, std::vector<float>> &outputs,
                    const LetterboxInfo &info,
                    std::vector<Detection> &detections);

        void setGpuMasks(bool enable) { gpu_masks_ = enable; }
        bool gpuMasks() const { return gpu_masks_; }

        void setNumClasses(int nc);
        int numClasses() const { return num_classes_; }

        const std::vector<std::string> &classNames() const { return class_names_; }
        bool isWeed(int class_id) const
        {
            return class_id >= 0 && class_id < num_classes_ && weed_flags_[class_id];
        }

        static constexpr int kMaxDetections = 300;

    private:
        float conf_thresh_;
        float iou_thresh_;
        bool enable_masks_;
        bool gpu_masks_{false};
        int num_classes_{0};
        std::vector<std::string> class_names_;
        std::vector<bool> weed_flags_;
    };

} // namespace astro
