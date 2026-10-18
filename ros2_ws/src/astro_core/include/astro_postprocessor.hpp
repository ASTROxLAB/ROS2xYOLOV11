// ─────────────────────────────────────────────────────────────────────────────
//  ⚡ ASTRO_POSTPROCESSOR.HPP — MULTI-TASK TENSOR DECODER & NMS ⚡
// ─────────────────────────────────────────────────────────────────────────────
//  Logic  : Parses output0 [Box(4) + Cls(nc) + Mask(32) + Root(2)] x anchors for any
//           class count (binary crop/weed: 40 channels, legacy 4-class: 42), runs
//           class-aware NMS, unpads root points, and reconstructs binary masks.
//  Goal   : Same detections as Ultralytics non_max_suppression in the Python stack.
// ─────────────────────────────────────────────────────────────────────────────

#pragma once

#include "astro_types.hpp"
#include <vector>
#include <map>
#include <string>

namespace astro
{

    class MultiTaskPostprocessor
    {
    public:
        /**
         * @brief Construct a new Multi Task Postprocessor
         * @param conf_thresh Confidence score cutoff applied before NMS
         * @param iou_thresh Non-Maximum Suppression IoU overlap threshold (Python default: 0.60)
         * @param enable_masks Reconstruct binary instance masks
         * @param num_classes Class count of the loaded model (InferenceEngine::numClasses())
         */
        MultiTaskPostprocessor(float conf_thresh = 0.25f,
                               float iou_thresh = 0.60f,
                               bool enable_masks = false,
                               int num_classes = 2);

        ~MultiTaskPostprocessor() = default;

        /**
         * @brief Decode raw tensor outputs into structured Detection objects
         * @param outputs Map containing "output0" [1, 4+nc+32+2, A] and "output1" [1, 32, H/4, W/4]
         * @param info Geometric letterbox metadata for reverse affine mapping
         * @param detections Output filtered list of detections with boxes, masks, and root points
         */
        void decode(const std::map<std::string, std::vector<float>> &outputs,
                    const LetterboxInfo &info,
                    std::vector<Detection> &detections);

        void setConfThreshold(float conf) { conf_thresh_ = conf; }
        void setIouThreshold(float iou) { iou_thresh_ = iou; }
        float confThreshold() const { return conf_thresh_; }

        /** @brief Store mask coefficients on survivors and skip the CPU mask reconstruction, so a GPU
         *  pass (GpuPreprocessor::decodeMasks) can build the masks from the device proto instead. */
        void setGpuMasks(bool enable) { gpu_masks_ = enable; }
        bool gpuMasks() const { return gpu_masks_; }

        /** @brief Configure the class layout: binary → {crop, weed}; 4 → legacy leaf-size classes. */
        void setNumClasses(int nc);
        int numClasses() const { return num_classes_; }

        const std::vector<std::string> &classNames() const { return class_names_; }
        bool isWeed(int class_id) const
        {
            return class_id >= 0 && class_id < num_classes_ && weed_flags_[class_id];
        }

        static constexpr int kMaxDetections = 300; ///< Ultralytics max_det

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
