/**
 * @file astro_postprocessor.cpp
 * @brief Multi-Task Post-Processing and Sub-Pixel Root Decoding Implementation.
 */

#include "astro_postprocessor.hpp"
#include <cmath>
#include <algorithm>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace astro
{

    static const std::vector<std::string> kClassNames = {
        "crop_small_leaf",
        "crop_large_leaf",
        "weed_small_leaf",
        "weed_large_leaf"};

    // output0 channel layout: [box(4) | cls(4) | mask coeffs(32) | root xy(2)] = 42
    static constexpr int kCoeffOffset = 8;
    static constexpr int kProtoChannels = 32;
    static constexpr int kProtoSize = 160;

    /**
     * Instance mask = sigmoid(coeffs . proto) evaluated only inside the box footprint on the
     * 160x160 prototype grid, upsampled to original pixels and cropped to the unpadded box.
     * sigmoid(v) > 0.5 <=> v > 0, so the logits are thresholded directly.
     */
    static cv::Mat decodeMask(const float *proto,
                              const std::vector<float> &coeffs,
                              const cv::Rect2d &box_net,
                              const cv::Rect2f &box_img,
                              const LetterboxInfo &info)
    {
        const float stride = static_cast<float>(info.target_width) / kProtoSize; // 640 / 160 = 4
        int px1 = std::clamp(static_cast<int>(std::floor(box_net.x / stride)), 0, kProtoSize - 1);
        int py1 = std::clamp(static_cast<int>(std::floor(box_net.y / stride)), 0, kProtoSize - 1);
        int px2 = std::clamp(static_cast<int>(std::ceil((box_net.x + box_net.width) / stride)), px1 + 1, kProtoSize);
        int py2 = std::clamp(static_cast<int>(std::ceil((box_net.y + box_net.height) / stride)), py1 + 1, kProtoSize);

        cv::Mat logits(py2 - py1, px2 - px1, CV_32F);
        constexpr int plane = kProtoSize * kProtoSize;
        for (int y = py1; y < py2; ++y)
        {
            float *row = logits.ptr<float>(y - py1);
            for (int x = px1; x < px2; ++x)
            {
                const float *p = proto + y * kProtoSize + x;
                float v = 0.0f;
                for (int k = 0; k < kProtoChannels; ++k)
                    v += coeffs[k] * p[k * plane];
                row[x - px1] = v;
            }
        }

        // Proto region expressed in original image pixels
        float ox1 = (px1 * stride - info.pad_w) / info.scale;
        float oy1 = (py1 * stride - info.pad_h) / info.scale;
        float ox2 = (px2 * stride - info.pad_w) / info.scale;
        float oy2 = (py2 * stride - info.pad_h) / info.scale;
        int rw = std::max(1, static_cast<int>(std::round(ox2 - ox1)));
        int rh = std::max(1, static_cast<int>(std::round(oy2 - oy1)));

        cv::Mat logits_up;
        cv::resize(logits, logits_up, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);

        int bw = std::max(1, static_cast<int>(std::round(box_img.width)));
        int bh = std::max(1, static_cast<int>(std::round(box_img.height)));
        int off_x = static_cast<int>(std::round(box_img.x - ox1));
        int off_y = static_cast<int>(std::round(box_img.y - oy1));

        cv::Mat mask = cv::Mat::zeros(bh, bw, CV_8U);
        cv::Rect src_rect = cv::Rect(off_x, off_y, bw, bh) & cv::Rect(0, 0, rw, rh);
        if (src_rect.area() > 0)
        {
            cv::Rect dst_rect(src_rect.x - off_x, src_rect.y - off_y, src_rect.width, src_rect.height);
            cv::Mat bin;
            cv::threshold(logits_up(src_rect), bin, 0.0, 255.0, cv::THRESH_BINARY);
            bin.convertTo(mask(dst_rect), CV_8U);
        }
        return mask;
    }

    const std::vector<std::string> &MultiTaskPostprocessor::getClassNames()
    {
        return kClassNames;
    }

    MultiTaskPostprocessor::MultiTaskPostprocessor(float conf_thresh,
                                                   float iou_thresh,
                                                   bool enable_masks)
        : conf_thresh_(conf_thresh),
          iou_thresh_(iou_thresh),
          enable_masks_(enable_masks) {}

    void MultiTaskPostprocessor::decode(const std::map<std::string, std::vector<float>> &outputs,
                                        const LetterboxInfo &info,
                                        std::vector<Detection> &detections)
    {
        detections.clear();

        auto it0 = outputs.find("output0");
        if (it0 == outputs.end() || it0->second.empty())
            return;

        const float *raw_out0 = it0->second.data();
        constexpr int num_anchors = 8400;
        constexpr int num_classes = 4;

        std::vector<cv::Rect2d> candidate_boxes;
        std::vector<float> candidate_scores;
        std::vector<int> candidate_classes;
        std::vector<std::pair<float, float>> candidate_roots;
        std::vector<std::vector<float>> candidate_coeffs;

        candidate_boxes.reserve(512);
        candidate_scores.reserve(512);
        candidate_classes.reserve(512);
        candidate_roots.reserve(512);

        // 1. Iterate across all 8,400 multi-scale anchors
        for (int i = 0; i < num_anchors; ++i)
        {
            // Find best class score among the 4 classes (channels 4 to 7)
            float max_score = -1.0f;
            int best_cls = -1;
            for (int c = 0; c < num_classes; ++c)
            {
                float s = raw_out0[(4 + c) * num_anchors + i];
                if (s > max_score)
                {
                    max_score = s;
                    best_cls = c;
                }
            }

            if (max_score < conf_thresh_)
                continue;

            // Decode Bounding Box (channels 0..3: cx, cy, w, h in 640x640 space)
            float cx = raw_out0[0 * num_anchors + i];
            float cy = raw_out0[1 * num_anchors + i];
            float w = raw_out0[2 * num_anchors + i];
            float h = raw_out0[3 * num_anchors + i];

            float x1 = cx - w * 0.5f;
            float y1 = cy - h * 0.5f;

            // Decode Dedicated 4th Head (Stem-Root Point: channels 40 and 41, appended after
            // the 32 mask coefficients by SegmentRoot._inference -> already absolute 640px coords)
            float root_x = raw_out0[(kCoeffOffset + kProtoChannels) * num_anchors + i];
            float root_y = raw_out0[(kCoeffOffset + kProtoChannels + 1) * num_anchors + i];

            candidate_boxes.emplace_back(x1, y1, w, h);
            candidate_scores.push_back(max_score);
            candidate_classes.push_back(best_cls);
            candidate_roots.emplace_back(root_x, root_y);

            if (enable_masks_)
            {
                std::vector<float> coeffs(kProtoChannels);
                for (int k = 0; k < kProtoChannels; ++k)
                {
                    coeffs[k] = raw_out0[(kCoeffOffset + k) * num_anchors + i];
                }
                candidate_coeffs.push_back(coeffs);
            }
        }

        if (candidate_boxes.empty())
            return;

        // 2. Fast Non-Maximum Suppression
        std::vector<int> nms_indices;
        cv::dnn::NMSBoxes(candidate_boxes, candidate_scores, conf_thresh_, iou_thresh_, nms_indices);

        const float *proto_data = nullptr;
        auto it1 = outputs.find("output1");
        if (enable_masks_ && it1 != outputs.end() && it1->second.size() >= static_cast<size_t>(kProtoChannels * kProtoSize * kProtoSize))
            proto_data = it1->second.data();

        // 3. Map Coordinates back to Original Camera Resolution (Reverse Letterbox)
        for (int idx : nms_indices)
        {
            Detection det;
            det.score = candidate_scores[idx];
            det.class_id = candidate_classes[idx];
            det.class_name = kClassNames[det.class_id];

            const cv::Rect2d &b = candidate_boxes[idx];

            // Unpad and scale box
            float unpad_x1 = (static_cast<float>(b.x) - info.pad_w) / info.scale;
            float unpad_y1 = (static_cast<float>(b.y) - info.pad_h) / info.scale;
            float unpad_w = static_cast<float>(b.width) / info.scale;
            float unpad_h = static_cast<float>(b.height) / info.scale;

            // Clamp to image dimensions
            unpad_x1 = std::max(0.0f, std::min(unpad_x1, static_cast<float>(info.original_width - 1)));
            unpad_y1 = std::max(0.0f, std::min(unpad_y1, static_cast<float>(info.original_height - 1)));
            unpad_w = std::min(unpad_w, static_cast<float>(info.original_width) - unpad_x1);
            unpad_h = std::min(unpad_h, static_cast<float>(info.original_height) - unpad_y1);

            det.box = cv::Rect2f(unpad_x1, unpad_y1, unpad_w, unpad_h);

            // Unpad Dedicated 4th Head Stem-Root Point
            float raw_rx = candidate_roots[idx].first;
            float raw_ry = candidate_roots[idx].second;

            float unpad_rx = (raw_rx - info.pad_w) / info.scale;
            float unpad_ry = (raw_ry - info.pad_h) / info.scale;

            unpad_rx = std::max(0.0f, std::min(unpad_rx, static_cast<float>(info.original_width - 1)));
            unpad_ry = std::max(0.0f, std::min(unpad_ry, static_cast<float>(info.original_height - 1)));

            det.root.x = unpad_rx;
            det.root.y = unpad_ry;
            det.root.confidence = det.score;
            det.root.valid = true;

            if (enable_masks_ && proto_data)
            {
                det.mask = decodeMask(proto_data, candidate_coeffs[idx], b, det.box, info);
            }

            detections.push_back(det);
        }
    }

} // namespace astro
