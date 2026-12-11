#include "depth_estimator.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace core3d {

namespace {

Ort::Env& shared_depth_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "core3d_depth");
    return env;
}

cv::Mat run_depth_onnx_inference(
    const cv::Mat& aligned_bgr,
    const DepthConfig& config,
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

    Ort::Session session(shared_depth_env(), config.model_path.c_str(), opts);
    info.onnx_model_loaded = true;

    const int sz = std::max(64, config.model_input_size);
    cv::Mat resized, rgb;
    cv::resize(aligned_bgr, resized, cv::Size(sz, sz), 0.0, 0.0, cv::INTER_LINEAR);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    std::vector<float> input_vals(static_cast<size_t>(3 * sz * sz));
    constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

    for (int y = 0; y < sz; ++y) {
        const auto* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < sz; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = (static_cast<float>(row[x][c]) / 255.0f - kMean[c]) / kStd[c];
                input_vals[static_cast<size_t>(c * sz * sz + y * sz + x)] = v;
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
        input_vals.data(),
        input_vals.size(),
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
    cv::Mat depth_raw(out_h, out_w, CV_32FC1, const_cast<float*>(out_data));
    return depth_raw.clone();
}

cv::Mat run_depth_synthetic_fallback(
    const cv::Mat& aligned_bgr,
    const cv::Mat& alpha_mask,
    int out_sz
) {
    cv::Mat mask_bin;
    if (alpha_mask.empty()) {
        mask_bin = cv::Mat(out_sz, out_sz, CV_8UC1, cv::Scalar(255));
    } else {
        cv::Mat resized_mask;
        if (alpha_mask.cols != out_sz || alpha_mask.rows != out_sz) {
            cv::resize(alpha_mask, resized_mask, cv::Size(out_sz, out_sz), 0.0, 0.0, cv::INTER_NEAREST);
        } else {
            resized_mask = alpha_mask;
        }
        cv::threshold(resized_mask, mask_bin, 127, 255, cv::THRESH_BINARY);
    }

    // Distance transform from silhouette boundary produces smooth convex macro-depth
    cv::Mat dist_f32;
    cv::distanceTransform(mask_bin, dist_f32, cv::DIST_L2, 5);
    double max_dist = 0.0;
    cv::minMaxLoc(dist_f32, nullptr, &max_dist);
    cv::Mat dist_norm = (max_dist > 1e-6)
        ? (dist_f32 / static_cast<float>(max_dist))
        : cv::Mat::zeros(out_sz, out_sz, CV_32FC1);

    // Combine with smoothed luminance cue (shape-from-shading prior)
    cv::Mat resized_bgr;
    if (aligned_bgr.cols != out_sz || aligned_bgr.rows != out_sz) {
        cv::resize(aligned_bgr, resized_bgr, cv::Size(out_sz, out_sz), 0.0, 0.0, cv::INTER_AREA);
    } else {
        resized_bgr = aligned_bgr;
    }

    cv::Mat gray_u8, gray_f32, gray_smooth;
    cv::cvtColor(resized_bgr, gray_u8, cv::COLOR_BGR2GRAY);
    gray_u8.convertTo(gray_f32, CV_32FC1, 1.0 / 255.0);
    cv::GaussianBlur(gray_f32, gray_smooth, cv::Size(9, 9), 2.5);

    cv::Mat z_macro = cv::Mat::zeros(out_sz, out_sz, CV_32FC1);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < out_sz; ++y) {
        const uchar* m = mask_bin.ptr<uchar>(y);
        const float* d = dist_norm.ptr<float>(y);
        const float* l = gray_smooth.ptr<float>(y);
        float* z = z_macro.ptr<float>(y);
        for (int x = 0; x < out_sz; ++x) {
            if (m[x] > 0) {
                // Spherical bulge profile sqrt(1 - (1-d)^2) blended with luminance shading
                float bulge = std::sqrt(std::max(0.0f, 1.0f - (1.0f - d[x]) * (1.0f - d[x])));
                z[x] = std::clamp(0.75f * bulge + 0.25f * l[x], 0.0f, 1.0f);
            }
        }
    }
    return z_macro;
}

}  // namespace

DepthResult estimate_macro_depth(
    const cv::Mat& aligned_bgr,
    const cv::Mat& alpha_mask,
    const DepthConfig& config
) {
    DepthResult result;
    result.runtime_info.active_provider = select_execution_provider();
    result.runtime_info.intra_op_threads = resolve_omp_threads(4);

    if (aligned_bgr.empty()) {
        result.error = "Input image for depth estimation is empty";
        return result;
    }

    const int out_sz = std::max(64, config.output_size);
    const bool model_exists = !config.model_path.empty() &&
                              std::filesystem::exists(config.model_path) &&
                              std::filesystem::file_size(config.model_path) > 0;

    if (model_exists) {
        try {
            cv::Mat raw = run_depth_onnx_inference(aligned_bgr, config, result.runtime_info);
            cv::Mat resized;
            cv::resize(raw, resized, cv::Size(out_sz, out_sz), 0.0, 0.0, cv::INTER_LINEAR);

            cv::Mat mask_bin;
            if (!alpha_mask.empty()) {
                cv::resize(alpha_mask, mask_bin, cv::Size(out_sz, out_sz), 0.0, 0.0, cv::INTER_NEAREST);
                cv::threshold(mask_bin, mask_bin, 127, 255, cv::THRESH_BINARY);
            } else {
                mask_bin = cv::Mat(out_sz, out_sz, CV_8UC1, cv::Scalar(255));
            }

            double min_v = 0.0, max_v = 0.0;
            cv::minMaxLoc(resized, &min_v, &max_v, nullptr, nullptr, mask_bin);
            result.z_macro = cv::Mat::zeros(out_sz, out_sz, CV_32FC1);
            if (max_v - min_v > 1e-6) {
                cv::Mat norm;
                resized.convertTo(norm, CV_32FC1, 1.0 / (max_v - min_v), -min_v / (max_v - min_v));
                norm.copyTo(result.z_macro, mask_bin);
            }
            result.runtime_info.used_fallback = false;
            result.success = true;
            return result;
        } catch (const std::exception& ex) {
            if (!config.allow_fallback) {
                result.error = std::string("ONNX depth estimation failed: ") + ex.what();
                return result;
            }
        }
    } else if (!config.allow_fallback) {
        result.error = "Depth model not found: " + config.model_path;
        return result;
    }

    result.z_macro = run_depth_synthetic_fallback(aligned_bgr, alpha_mask, out_sz);
    result.runtime_info.used_fallback = true;
    result.success = true;
    return result;
}

}  // namespace core3d
