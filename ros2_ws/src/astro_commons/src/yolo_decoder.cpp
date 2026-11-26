// YOLO11-Seg-Root output tensor decoding, class-aware NMS, and instance mask reconstruction.

#include "yolo_decoder.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace astro
{

    static constexpr int kProtoChannels = 32;
    static constexpr int kProtoStride = 4; // proto grid = input / 4 (160x160 at 640, 240x240 at 960)
    // Class-aware NMS via per-class coordinate offset (Ultralytics non_max_suppression: max_wh = 7680)
    static constexpr float kClassOffset = 7680.0f;

    /**
     * Instance mask = sigmoid(coeffs . proto) evaluated only inside the box footprint on the
     * (H/4)x(W/4) prototype grid, upsampled to original pixels and cropped to the unpadded box.
     * sigmoid(v) > 0.5 <=> v > 0, so the logits are thresholded directly.
     */
    static cv::Mat decodeMask(const float *proto,
                              const std::vector<float> &coeffs,
                              const cv::Rect2d &box_net,
                              const cv::Rect2f &box_img,
                              const LetterboxInfo &info)
    {
        const int proto_w = info.target_width / kProtoStride;
        const int proto_h = info.target_height / kProtoStride;
        const float stride = static_cast<float>(kProtoStride);
        int px1 = std::clamp(static_cast<int>(std::floor(box_net.x / stride)), 0, proto_w - 1);
        int py1 = std::clamp(static_cast<int>(std::floor(box_net.y / stride)), 0, proto_h - 1);
        int px2 = std::clamp(static_cast<int>(std::ceil((box_net.x + box_net.width) / stride)), px1 + 1, proto_w);
        int py2 = std::clamp(static_cast<int>(std::ceil((box_net.y + box_net.height) / stride)), py1 + 1, proto_h);

        const int roi_h = py2 - py1;
        const int roi_w = px2 - px1;
        cv::Mat logits(roi_h, roi_w, CV_32F);
        const int plane = proto_w * proto_h;
        for (int k = 0; k < kProtoChannels; ++k)
        {
            const float ck = coeffs[k];
            const float *proto_k = proto + static_cast<size_t>(k) * plane;
            for (int y = py1; y < py2; ++y)
            {
                float *row = logits.ptr<float>(y - py1);
                const float *p_row = proto_k + y * proto_w + px1;
                if (k == 0)
                {
                    for (int x = 0; x < roi_w; ++x)
                        row[x] = ck * p_row[x];
                }
                else
                {
                    for (int x = 0; x < roi_w; ++x)
                        row[x] += ck * p_row[x];
                }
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

    MultiTaskPostprocessor::MultiTaskPostprocessor(float conf_thresh,
                                                   float iou_thresh,
                                                   bool enable_masks,
                                                   int num_classes)
        : conf_thresh_(conf_thresh),
          iou_thresh_(iou_thresh),
          enable_masks_(enable_masks)
    {
        setNumClasses(num_classes);
    }

    void MultiTaskPostprocessor::setNumClasses(int nc)
    {
        num_classes_ = std::max(1, nc);
        if (num_classes_ == 2)
            class_names_ = {"crop", "weed"}; // DATAxLAB/cropandweed_binary_grouped/data.yaml
        else if (num_classes_ == 4)
            class_names_ = {"crop_small_leaf", "crop_large_leaf", "weed_small_leaf", "weed_large_leaf"};
        else
        {
            class_names_.clear();
            for (int c = 0; c < num_classes_; ++c)
                class_names_.push_back("class_" + std::to_string(c));
        }
        weed_flags_.assign(num_classes_, false);
        for (int c = 0; c < num_classes_; ++c)
            weed_flags_[c] = class_names_[c].find("weed") != std::string::npos;
    }

    void MultiTaskPostprocessor::decode(const std::map<std::string, std::vector<float>> &outputs,
                                        const LetterboxInfo &info,
                                        std::vector<Detection> &detections)
    {
        detections.clear();

        auto it0 = outputs.find("output0");
        if (it0 == outputs.end() || it0->second.empty())
            return;

        const float *raw_out0 = it0->second.data();
        const int num_classes = num_classes_;
        const int num_channels = 4 + num_classes + kProtoChannels + 2;
        const int num_anchors = static_cast<int>(it0->second.size() / num_channels);
        if (num_anchors <= 0 || it0->second.size() % num_channels != 0)
            return; // output0 does not match the configured class count
        const int kCoeffOffset = 4 + num_classes;

        std::vector<cv::Rect2d> candidate_boxes;
        std::vector<float> candidate_scores;
        std::vector<int> candidate_classes;
        std::vector<std::pair<float, float>> candidate_roots;
        std::vector<std::vector<float>> candidate_coeffs;

        candidate_boxes.reserve(512);
        candidate_scores.reserve(512);
        candidate_classes.reserve(512);
        candidate_roots.reserve(512);

        // Precompute row pointers per class channel to avoid repeated index multiplications in the anchor loop.
        std::vector<const float *> cls_rows(num_classes);
        for (int c = 0; c < num_classes; ++c)
            cls_rows[c] = raw_out0 + static_cast<size_t>(4 + c) * num_anchors;

        const float *cx_row = raw_out0 + 0 * static_cast<size_t>(num_anchors);
        const float *cy_row = raw_out0 + 1 * static_cast<size_t>(num_anchors);
        const float *w_row  = raw_out0 + 2 * static_cast<size_t>(num_anchors);
        const float *h_row  = raw_out0 + 3 * static_cast<size_t>(num_anchors);
        const float *rx_row = raw_out0 + static_cast<size_t>(kCoeffOffset + kProtoChannels) * num_anchors;
        const float *ry_row = raw_out0 + static_cast<size_t>(kCoeffOffset + kProtoChannels + 1) * num_anchors;
        const float thresh  = conf_thresh_;

        for (int i = 0; i < num_anchors; ++i)
        {
            float max_score = -1.0f;
            if (num_classes == 2)
            {
                const float s0 = cls_rows[0][i];
                const float s1 = cls_rows[1][i];
                max_score = s0 > s1 ? s0 : s1;
            }
            else if (num_classes == 4)
            {
                const float s0 = cls_rows[0][i], s1 = cls_rows[1][i];
                const float s2 = cls_rows[2][i], s3 = cls_rows[3][i];
                const float m01 = s0 > s1 ? s0 : s1;
                const float m23 = s2 > s3 ? s2 : s3;
                max_score = m01 > m23 ? m01 : m23;
            }
            else
            {
                for (int c = 0; c < num_classes; ++c)
                {
                    const float s = cls_rows[c][i];
                    if (s > max_score)
                        max_score = s;
                }
            }

            if (__builtin_expect(max_score < thresh, 1))
                continue;

            int best_cls = 0;
            float best_val = cls_rows[0][i];
            for (int c = 1; c < num_classes; ++c)
            {
                const float s = cls_rows[c][i];
                if (s > best_val)
                {
                    best_val = s;
                    best_cls = c;
                }
            }

            // Decode Bounding Box (channels 0..3: cx, cy, w, h in model-input pixels)
            float cx = cx_row[i];
            float cy = cy_row[i];
            float w = w_row[i];
            float h = h_row[i];

            float x1 = cx - w * 0.5f;
            float y1 = cy - h * 0.5f;

            // Decode Dedicated 4th Head (Stem-Root Point: last two channels, appended after the
            // 32 mask coefficients by CustomSegmentHead._inference -> already absolute input-pixel coords)
            float root_x = rx_row[i];
            float root_y = ry_row[i];

            candidate_boxes.emplace_back(x1, y1, w, h);
            candidate_scores.push_back(max_score);
            candidate_classes.push_back(best_cls);
            candidate_roots.emplace_back(root_x, root_y);

            if (enable_masks_ || gpu_masks_)   // coeffs also feed the GPU mask-decode path
            {
                std::vector<float> coeffs(kProtoChannels);
                for (int k = 0; k < kProtoChannels; ++k)
                {
                    coeffs[k] = raw_out0[static_cast<size_t>(kCoeffOffset + k) * num_anchors + i];
                }
                candidate_coeffs.push_back(coeffs);
            }
        }

        if (candidate_boxes.empty())
            return;

        // Class-aware NMS: shift boxes by class index so overlapping crops and weeds do not suppress each other.
        std::vector<cv::Rect2d> nms_boxes(candidate_boxes);
        for (size_t k = 0; k < nms_boxes.size(); ++k)
        {
            nms_boxes[k].x += candidate_classes[k] * kClassOffset;
            nms_boxes[k].y += candidate_classes[k] * kClassOffset;
        }
        std::vector<int> nms_indices;
        cv::dnn::NMSBoxes(nms_boxes, candidate_scores, conf_thresh_, iou_thresh_, nms_indices);
        if (nms_indices.size() > static_cast<size_t>(kMaxDetections))
            nms_indices.resize(kMaxDetections);

        const float *proto_data = nullptr;
        auto it1 = outputs.find("output1");
        const size_t proto_floats = static_cast<size_t>(kProtoChannels) * (info.target_width / kProtoStride) *
                                    (info.target_height / kProtoStride);
        if (enable_masks_ && it1 != outputs.end() && it1->second.size() == proto_floats)
            proto_data = it1->second.data();

        // Map letterboxed coordinates back to original frame pixels.
        for (int idx : nms_indices)
        {
            Detection det;
            det.score = candidate_scores[idx];
            det.class_id = candidate_classes[idx];
            det.class_name = class_names_[det.class_id];
            det.is_weed = isWeed(det.class_id);

            const cv::Rect2d &b = candidate_boxes[idx];
            det.box_net = cv::Rect2f(static_cast<float>(b.x), static_cast<float>(b.y),
                                     static_cast<float>(b.width), static_cast<float>(b.height));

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

            if (enable_masks_ || gpu_masks_)
            {
                det.mask_coeffs = candidate_coeffs[idx];   // GPU mask-decode reads these from the device proto
            }
            if (enable_masks_ && !gpu_masks_ && proto_data)
            {
                det.mask = decodeMask(proto_data, candidate_coeffs[idx], b, det.box, info);
            }

            detections.push_back(det);
        }
    }

} // namespace astro
