/**
 * @file astro_postprocessor.hpp
 * @brief High-Precision Multi-Task Post-Processor for YOLO11s-Seg-Root.
 *
 * Implements:
 *   - Tensor parsing for 42-channel output: [Box(4) + Cls(4) + ProtoCoeffs(32) + Root(2)]
 *   - Dedicated 4th Head Sub-Pixel Root Coordinate Unpadding
 *   - Fast Batched Non-Maximum Suppression (NMS)
 *   - Instance Mask Segmentation Reconstruction (Matrix Proto Multiply)
 */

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
         * @param conf_thresh Confidence score cutoff (default: 0.25)
         * @param iou_thresh Non-Maximum Suppression IoU overlap threshold (default: 0.60)
         * @param enable_masks Reconstruct full resolution binary masks (default: true)
         */
        MultiTaskPostprocessor(float conf_thresh = 0.25f,
                               float iou_thresh = 0.60f,
                               bool enable_masks = false);

        ~MultiTaskPostprocessor() = default;

        /**
         * @brief Decode raw tensor outputs into structured Detection objects
         * @param outputs Map containing "output0" [1, 42, 8400] and "output1" [1, 32, 160, 160]
         * @param info Geometric letterbox metadata for reverse affine mapping
         * @param detections Output filtered list of detections with boxes, masks, and root points
         */
        void decode(const std::map<std::string, std::vector<float>> &outputs,
                    const LetterboxInfo &info,
                    std::vector<Detection> &detections);

        void setConfThreshold(float conf) { conf_thresh_ = conf; }
        void setIouThreshold(float iou) { iou_thresh_ = iou; }

        static const std::vector<std::string> &getClassNames();

    private:
        float conf_thresh_;
        float iou_thresh_;
        bool enable_masks_;
    };

} // namespace astro
