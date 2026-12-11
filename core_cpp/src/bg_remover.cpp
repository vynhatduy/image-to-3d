#include "bg_remover.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace core3d {

namespace {

Ort::Env& shared_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "core3d_worker");
    return env;
}

cv::Mat run_bg_onnx_inference(
    const cv::Mat& input_bgr,
    const BgRemoveConfig& config,
    OnnxRuntimeInfo& info
) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(info.intra_op_threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (info.active_provider == "CUDAExecutionProvider") {
        try {
            OrtCUDAProviderOptions cuda_opts{};
            opts.AppendExecutionProvider_CUDA(cuda_opts);
        } catch (...) {
            info.active_provider = "CPUExecutionProvider";
        }
    }

    Ort::Session session(shared_ort_env(), config.model_path.c_str(), opts);
    info.onnx_model_loaded = true;

    const int sz = std::max(64, config.input_size);
    cv::Mat resized, rgb;
    cv::resize(input_bgr, resized, cv::Size(sz, sz), 0.0, 0.0, cv::INTER_LINEAR);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    std::vector<float> input_tensor_values(static_cast<size_t>(3 * sz * sz));
    constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

    for (int y = 0; y < sz; ++y) {
        const auto* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < sz; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = (static_cast<float>(row[x][c]) / 255.0f - kMean[c]) / kStd[c];
                input_tensor_values[static_cast<size_t>(c * sz * sz + y * sz + x)] = v;
            }
        }
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {input_name.get()};
    const char* output_names[] = {output_name.get()};

    std::array<int64_t, 4> input_shape{1, 3, sz, sz};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info,
        input_tensor_values.data(),
        input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );

    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    const auto& out_tensor = outputs.front();
    auto out_shape = out_tensor.GetTensorTypeAndShapeInfo().GetShape();

    int out_h = sz;
    int out_w = sz;
    if (out_shape.size() == 4) {
        out_h = static_cast<int>(out_shape[2]);
        out_w = static_cast<int>(out_shape[3]);
    } else if (out_shape.size() == 3) {
        out_h = static_cast<int>(out_shape[1]);
        out_w = static_cast<int>(out_shape[2]);
    }

    const float* out_data = out_tensor.GetTensorData<float>();
    cv::Mat prob_map(out_h, out_w, CV_32FC1, const_cast<float*>(out_data));

    double min_v = 0.0, max_v = 0.0;
    cv::minMaxLoc(prob_map, &min_v, &max_v);
    cv::Mat norm_prob;
    if (max_v - min_v > 1e-6) {
        prob_map.convertTo(norm_prob, CV_32FC1, 1.0 / (max_v - min_v), -min_v / (max_v - min_v));
    } else {
        norm_prob = cv::Mat::zeros(out_h, out_w, CV_32FC1);
    }

    cv::Mat resized_prob;
    cv::resize(norm_prob, resized_prob, input_bgr.size(), 0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat mask(input_bgr.size(), CV_8UC1);
    for (int y = 0; y < resized_prob.rows; ++y) {
        const float* src = resized_prob.ptr<float>(y);
        uchar* dst = mask.ptr<uchar>(y);
        for (int x = 0; x < resized_prob.cols; ++x) {
            dst[x] = (src[x] >= config.mask_threshold) ? 255 : 0;
        }
    }
    return mask;
}

cv::Mat run_bg_fallback_segmentation(const cv::Mat& input_bgr) {
    // Estimate background color from the 4 border strips
    cv::Mat bgr_f;
    input_bgr.convertTo(bgr_f, CV_32FC3);

    cv::Vec3d border_sum(0.0, 0.0, 0.0);
    int border_count = 0;
    const int h = input_bgr.rows;
    const int w = input_bgr.cols;

    for (int x = 0; x < w; ++x) {
        border_sum += cv::Vec3d(bgr_f.at<cv::Vec3f>(0, x));
        border_sum += cv::Vec3d(bgr_f.at<cv::Vec3f>(h - 1, x));
        border_count += 2;
    }
    for (int y = 1; y < h - 1; ++y) {
        border_sum += cv::Vec3d(bgr_f.at<cv::Vec3f>(y, 0));
        border_sum += cv::Vec3d(bgr_f.at<cv::Vec3f>(y, w - 1));
        border_count += 2;
    }

    cv::Vec3f bg_color(
        static_cast<float>(border_sum[0] / std::max(1, border_count)),
        static_cast<float>(border_sum[1] / std::max(1, border_count)),
        static_cast<float>(border_sum[2] / std::max(1, border_count))
    );

    cv::Mat dist_map(h, w, CV_32FC1);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const auto* row = bgr_f.ptr<cv::Vec3f>(y);
        float* d_row = dist_map.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            cv::Vec3f diff = row[x] - bg_color;
            d_row[x] = std::sqrt(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]);
        }
    }

    cv::Mat dist_u8;
    double max_d = 0.0;
    cv::minMaxLoc(dist_map, nullptr, &max_d);
    if (max_d < 12.0) {
        return cv::Mat::zeros(h, w, CV_8UC1);
    }
    // Clamp distance dynamic range before Otsu so dark text labels ("Front (0°)")
    // do not skew the histogram and cause pale foreground regions to be thresholded out.
    const double clip_d = std::min(max_d, 140.0);
    cv::Mat clamped_dist;
    cv::min(dist_map, clip_d, clamped_dist);
    clamped_dist.convertTo(dist_u8, CV_8UC1, 255.0 / std::max(1.0, clip_d));

    cv::Mat mask;
    double otsu_t = cv::threshold(dist_u8, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    // Guard against overly aggressive Otsu threshold when strong dark text is present
    const double min_fg_u8 = (18.0 / std::max(1.0, clip_d)) * 255.0;
    const double max_fg_u8 = (42.0 / std::max(1.0, clip_d)) * 255.0;
    if (otsu_t > max_fg_u8) {
        cv::threshold(dist_u8, mask, std::max(min_fg_u8, max_fg_u8), 255, cv::THRESH_BINARY);
    }

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    return mask;
}

bool is_horizontal_turntable_view(const std::string& view_name) {
    return view_name == "front" || view_name == "front_right" ||
           view_name == "right" || view_name == "back" ||
           view_name == "left" || view_name == "front_left";
}

}  // namespace

cv::Mat filter_largest_connected_component(const cv::Mat& raw_mask, int threshold) {
    if (raw_mask.empty()) {
        return cv::Mat();
    }
    cv::Mat binary;
    if (raw_mask.channels() > 1) {
        cv::cvtColor(raw_mask, binary, cv::COLOR_BGR2GRAY);
    } else {
        binary = raw_mask;
    }
    cv::Mat bin_u8;
    cv::threshold(binary, bin_u8, threshold, 255, cv::THRESH_BINARY);

    cv::Mat labels, stats, centroids;
    const int num_labels = cv::connectedComponentsWithStats(bin_u8, labels, stats, centroids, 8, CV_32S);
    if (num_labels <= 1) {
        return cv::Mat::zeros(raw_mask.size(), CV_8UC1);
    }

    int best_label = 1;
    int best_area = stats.at<int>(1, cv::CC_STAT_AREA);
    for (int lbl = 2; lbl < num_labels; ++lbl) {
        const int area = stats.at<int>(lbl, cv::CC_STAT_AREA);
        if (area > best_area) {
            best_area = area;
            best_label = lbl;
        }
    }

    cv::Mat clean_mask = cv::Mat::zeros(raw_mask.size(), CV_8UC1);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < labels.rows; ++y) {
        const int* l_row = labels.ptr<int>(y);
        uchar* out_row = clean_mask.ptr<uchar>(y);
        for (int x = 0; x < labels.cols; ++x) {
            if (l_row[x] == best_label) {
                out_row[x] = 255;
            }
        }
    }
    return clean_mask;
}

int resolve_omp_threads(int default_threads) {
    const char* env_val = std::getenv("OMP_NUM_THREADS");
    if (env_val != nullptr && env_val[0] != '\0') {
        try {
            int parsed = std::stoi(env_val);
            if (parsed >= 1 && parsed <= 64) {
                return parsed;
            }
        } catch (...) {
        }
    }
    return std::clamp(default_threads, 1, 64);
}

std::string select_execution_provider() {
    try {
        auto providers = Ort::GetAvailableProviders();
        for (const auto& p : providers) {
            if (p == "CUDAExecutionProvider") {
                return "CUDAExecutionProvider";
            }
        }
    } catch (...) {
    }
    return "CPUExecutionProvider";
}

BgRemoveResult remove_background_and_align(
    const cv::Mat& input_bgr,
    const BgRemoveConfig& config
) {
    BgRemoveResult result;
    result.runtime_info.active_provider = select_execution_provider();
    result.runtime_info.intra_op_threads = resolve_omp_threads(4);

    if (input_bgr.empty()) {
        result.error = "Input image is empty";
        return result;
    }

    cv::Mat bgr;
    if (input_bgr.channels() == 1) {
        cv::cvtColor(input_bgr, bgr, cv::COLOR_GRAY2BGR);
    } else if (input_bgr.channels() == 4) {
        cv::cvtColor(input_bgr, bgr, cv::COLOR_BGRA2BGR);
    } else {
        bgr = input_bgr;
    }

    cv::Mat raw_mask;
    const bool model_exists = !config.model_path.empty() &&
                              std::filesystem::exists(config.model_path) &&
                              std::filesystem::file_size(config.model_path) > 0;

    if (model_exists) {
        try {
            raw_mask = run_bg_onnx_inference(bgr, config, result.runtime_info);
            result.runtime_info.used_fallback = false;
        } catch (const std::exception& ex) {
            if (!config.allow_fallback) {
                result.error = std::string("ONNX BG removal failed: ") + ex.what();
                return result;
            }
            raw_mask = run_bg_fallback_segmentation(bgr);
            result.runtime_info.used_fallback = true;
        }
    } else {
        if (!config.allow_fallback) {
            result.error = "BG removal model not found: " + config.model_path;
            return result;
        }
        raw_mask = run_bg_fallback_segmentation(bgr);
        result.runtime_info.used_fallback = true;
    }

    // Keep ONLY the largest connected foreground component to remove detached text labels
    // (e.g., "Front (0°)"), corner watermarks, and isolated border specks.
    raw_mask = filter_largest_connected_component(raw_mask, 127);

    // Bounding Box Alignment onto square canvas (output_size x output_size)
    std::vector<cv::Point> fg_pts;
    cv::findNonZero(raw_mask, fg_pts);

    const int out_sz = std::max(64, config.output_size);
    if (fg_pts.empty()) {
        // Fallback: keep whole image centered if mask is empty
        result.original_bbox = cv::Rect(0, 0, bgr.cols, bgr.rows);
        cv::resize(bgr, result.aligned_bgr, cv::Size(out_sz, out_sz), 0.0, 0.0, cv::INTER_AREA);
        result.alpha_mask = cv::Mat(out_sz, out_sz, CV_8UC1, cv::Scalar(255));
        result.success = true;
        return result;
    }

    cv::Rect bbox = cv::boundingRect(fg_pts);
    result.original_bbox = bbox;

    const float pad_ratio = std::clamp(config.bbox_padding_ratio, 0.0f, 0.4f);
    const int target_span = static_cast<int>(std::round(out_sz * (1.0f - 2.0f * pad_ratio)));
    const double scale = static_cast<double>(target_span) / static_cast<double>(std::max(bbox.width, bbox.height));

    const int scaled_w = std::max(1, static_cast<int>(std::round(bbox.width * scale)));
    const int scaled_h = std::max(1, static_cast<int>(std::round(bbox.height * scale)));

    cv::Mat crop_bgr = bgr(bbox);
    cv::Mat crop_mask = raw_mask(bbox);

    cv::Mat resized_crop_bgr, resized_crop_mask;
    cv::resize(crop_bgr, resized_crop_bgr, cv::Size(scaled_w, scaled_h), 0.0, 0.0, cv::INTER_AREA);
    cv::resize(crop_mask, resized_crop_mask, cv::Size(scaled_w, scaled_h), 0.0, 0.0, cv::INTER_NEAREST);

    result.aligned_bgr = cv::Mat::zeros(out_sz, out_sz, CV_8UC3);
    result.alpha_mask = cv::Mat::zeros(out_sz, out_sz, CV_8UC1);

    const int offset_x = (out_sz - scaled_w) / 2;
    const int offset_y = (out_sz - scaled_h) / 2;
    cv::Rect dst_roi(offset_x, offset_y, scaled_w, scaled_h);

    resized_crop_bgr.copyTo(result.aligned_bgr(dst_roi), resized_crop_mask);
    resized_crop_mask.copyTo(result.alpha_mask(dst_roi));

    result.success = true;
    return result;
}

void align_multiview_proportions(
    const std::vector<std::string>& view_names,
    std::vector<cv::Mat>& aligned_bgrs,
    std::vector<cv::Mat>& alpha_masks,
    float bbox_padding_ratio
) {
    const size_t n = std::min({view_names.size(), aligned_bgrs.size(), alpha_masks.size()});
    if (n == 0) {
        return;
    }

    const float pad_ratio = std::clamp(bbox_padding_ratio, 0.0f, 0.4f);
    std::vector<cv::Rect> bboxes(n);
    std::vector<bool> valid(n, false);

    double max_horiz_aspect = 0.0;
    int horiz_count = 0;
    int canvas_sz = 0;

    for (size_t i = 0; i < n; ++i) {
        if (aligned_bgrs[i].empty() || alpha_masks[i].empty()) {
            continue;
        }
        canvas_sz = aligned_bgrs[i].cols;
        alpha_masks[i] = filter_largest_connected_component(alpha_masks[i], 127);
        std::vector<cv::Point> pts;
        cv::findNonZero(alpha_masks[i], pts);
        if (pts.empty()) {
            continue;
        }
        bboxes[i] = cv::boundingRect(pts);
        if (bboxes[i].width <= 0 || bboxes[i].height <= 0) {
            continue;
        }
        valid[i] = true;
        if (is_horizontal_turntable_view(view_names[i])) {
            const double ar = static_cast<double>(bboxes[i].width) / static_cast<double>(bboxes[i].height);
            max_horiz_aspect = std::max(max_horiz_aspect, ar);
            ++horiz_count;
        }
    }

    if (canvas_sz < 64 || horiz_count == 0) {
        return;
    }

    const double target_span = static_cast<double>(canvas_sz) * (1.0 - 2.0 * static_cast<double>(pad_ratio));
    // Choose a single shared Y-height so every horizontal view fits within target_span both vertically and horizontally
    const double target_h = std::min(target_span, target_span / std::max(1.0, max_horiz_aspect));

    auto recenter_and_scale = [&](size_t idx, double scale) {
        const cv::Rect& bb = bboxes[idx];
        const int out_sz = aligned_bgrs[idx].cols;
        const int scaled_w = std::clamp(static_cast<int>(std::round(bb.width * scale)), 1, out_sz);
        const int scaled_h = std::clamp(static_cast<int>(std::round(bb.height * scale)), 1, out_sz);

        cv::Mat crop_bgr = aligned_bgrs[idx](bb).clone();
        cv::Mat crop_mask = alpha_masks[idx](bb).clone();

        cv::Mat res_bgr, res_mask;
        const int interp = (scale < 1.0) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(crop_bgr, res_bgr, cv::Size(scaled_w, scaled_h), 0.0, 0.0, interp);
        cv::resize(crop_mask, res_mask, cv::Size(scaled_w, scaled_h), 0.0, 0.0, cv::INTER_NEAREST);

        cv::Mat out_bgr = cv::Mat::zeros(out_sz, out_sz, CV_8UC3);
        cv::Mat out_mask = cv::Mat::zeros(out_sz, out_sz, CV_8UC1);

        const int ox = (out_sz - scaled_w) / 2;
        const int oy = (out_sz - scaled_h) / 2;
        cv::Rect dst_roi(ox, oy, scaled_w, scaled_h);
        res_bgr.copyTo(out_bgr(dst_roi), res_mask);
        res_mask.copyTo(out_mask(dst_roi));

        aligned_bgrs[idx] = std::move(out_bgr);
        alpha_masks[idx] = std::move(out_mask);
    };

    double ref_x_span_sum = 0.0;
    int ref_x_count = 0;

    // 1. Synchronize Y-height across all horizontal turntable views (0, 45, 90, 180, 270, 315)
    for (size_t i = 0; i < n; ++i) {
        if (!valid[i] || !is_horizontal_turntable_view(view_names[i])) {
            continue;
        }
        const double s = target_h / static_cast<double>(bboxes[i].height);
        recenter_and_scale(i, s);
        if (view_names[i] == "front" || view_names[i] == "back") {
            ref_x_span_sum += static_cast<double>(bboxes[i].width) * s;
            ++ref_x_count;
        }
    }

    // 2. Synchronize top/bottom X-width to match front/back X-width (same world +X axis)
    if (ref_x_count > 0) {
        const double ref_x_w = ref_x_span_sum / static_cast<double>(ref_x_count);
        for (size_t i = 0; i < n; ++i) {
            if (!valid[i] || (view_names[i] != "top" && view_names[i] != "bottom")) {
                continue;
            }
            double s = ref_x_w / static_cast<double>(bboxes[i].width);
            // Prevent vertical overflow if top/bottom view is elongated along Z
            const double max_s_h = target_span / static_cast<double>(bboxes[i].height);
            const double max_s_w = target_span / static_cast<double>(bboxes[i].width);
            s = std::min({s, max_s_h, max_s_w});
            recenter_and_scale(i, s);
        }
    }
}

void equalize_view_brightness(
    std::vector<cv::Mat>& aligned_bgrs,
    const std::vector<cv::Mat>& alpha_masks
) {
    const size_t n = std::min(aligned_bgrs.size(), alpha_masks.size());
    if (n < 2) {
        return;
    }

    std::vector<double> means(n, 0.0);
    double global_sum = 0.0;
    int valid_count = 0;

    for (size_t i = 0; i < n; ++i) {
        if (aligned_bgrs[i].empty() || alpha_masks[i].empty()) {
            continue;
        }
        cv::Mat gray;
        cv::cvtColor(aligned_bgrs[i], gray, cv::COLOR_BGR2GRAY);
        double m = cv::mean(gray, alpha_masks[i])[0];
        if (m > 1.0) {
            means[i] = m;
            global_sum += m;
            ++valid_count;
        }
    }

    if (valid_count < 2) {
        return;
    }
    const double target_mean = global_sum / static_cast<double>(valid_count);

    for (size_t i = 0; i < n; ++i) {
        if (means[i] <= 1.0) {
            continue;
        }
        const double gain = std::clamp(target_mean / means[i], 0.35, 3.0);
        cv::Mat& img = aligned_bgrs[i];
        const cv::Mat& mask = alpha_masks[i];

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < img.rows; ++y) {
            auto* row = img.ptr<cv::Vec3b>(y);
            const uchar* m_row = mask.ptr<uchar>(y);
            for (int x = 0; x < img.cols; ++x) {
                if (m_row[x] > 0) {
                    row[x][0] = static_cast<uchar>(std::clamp(std::round(row[x][0] * gain), 0.0, 255.0));
                    row[x][1] = static_cast<uchar>(std::clamp(std::round(row[x][1] * gain), 0.0, 255.0));
                    row[x][2] = static_cast<uchar>(std::clamp(std::round(row[x][2] * gain), 0.0, 255.0));
                }
            }
        }
    }
}

}  // namespace core3d
