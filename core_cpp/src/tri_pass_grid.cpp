#include "tri_pass_grid.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace core3d {

namespace {

bool is_cancelled(const std::atomic<bool>* cancel_flag) {
    return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
}

void emit_progress(
    const ProgressCallback& cb,
    const std::string& stage,
    int progress,
    const std::string& message
) {
    if (cb) {
        cb(stage, progress, message);
    }
}

cv::Mat normalize_01(const cv::Mat& src) {
    cv::Mat out;
    double min_val = 0.0;
    double max_val = 0.0;
    cv::minMaxLoc(src, &min_val, &max_val);
    if (max_val - min_val > 1e-8) {
        src.convertTo(out, CV_32FC1, 1.0 / (max_val - min_val), -min_val / (max_val - min_val));
    } else {
        out = cv::Mat::zeros(src.size(), CV_32FC1);
    }
    return out;
}

cv::Mat to_uint8_visual(const cv::Mat& src_f32) {
    cv::Mat norm = normalize_01(src_f32);
    cv::Mat u8;
    norm.convertTo(u8, CV_8UC1, 255.0);
    return u8;
}

}  // namespace

TriPassResult run_tri_pass_grid(
    const cv::Mat& input_image,
    const std::string& view_name,
    const TriPassConfig& config,
    const ProgressCallback& progress_cb,
    const std::atomic<bool>* cancel_flag
) {
    TriPassResult result;
    result.view_name = view_name;

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        return result;
    }

    if (input_image.empty()) {
        result.error = "Input image is empty for view: " + view_name;
        return result;
    }

    const int grid = std::max(32, config.grid_size);
    const int ksize = (config.gaussian_kernel_size % 2 == 1)
        ? std::max(3, config.gaussian_kernel_size)
        : std::max(3, config.gaussian_kernel_size + 1);

    // Ensure 3-channel BGR normalized to grid x grid (512x512 on CPU)
    cv::Mat bgr;
    if (input_image.channels() == 1) {
        cv::cvtColor(input_image, bgr, cv::COLOR_GRAY2BGR);
    } else if (input_image.channels() == 4) {
        cv::cvtColor(input_image, bgr, cv::COLOR_BGRA2BGR);
    } else {
        bgr = input_image;
    }

    cv::Mat resized_bgr;
    if (bgr.cols != grid || bgr.rows != grid) {
        cv::resize(bgr, resized_bgr, cv::Size(grid, grid), 0.0, 0.0, cv::INTER_AREA);
    } else {
        resized_bgr = bgr.clone();
    }

    result.grid_width = grid;
    result.grid_height = grid;

    // Precompute grayscale float for Pass 2 Laplacian sign & Pass 3 luminance
    cv::Mat gray_u8;
    cv::cvtColor(resized_bgr, gray_u8, cv::COLOR_BGR2GRAY);
    cv::Mat gray_f32;
    gray_u8.convertTo(gray_f32, CV_32FC1, 1.0 / 255.0);

    cv::Mat z_rgb(grid, grid, CV_32FC1);
    cv::Mat d_neg_abs(grid, grid, CV_32FC1);
    cv::Mat lap_sign(grid, grid, CV_32FC1);
    cv::Mat signed_d_neg(grid, grid, CV_32FC1);
    cv::Mat z_gray(grid, grid, CV_32FC1);

    // Run all 3 passes in parallel using OpenMP sections
    #pragma omp parallel sections
    {
        // PASS 1 (RGB): 3-channel Sobel edge extraction
        #pragma omp section
        {
            if (!is_cancelled(cancel_flag)) {
                std::vector<cv::Mat> channels;
                cv::split(resized_bgr, channels);

                cv::Mat mag_accum = cv::Mat::zeros(grid, grid, CV_32FC1);
                for (int c = 0; c < 3; ++c) {
                    cv::Mat ch_f32;
                    channels[c].convertTo(ch_f32, CV_32FC1, 1.0 / 255.0);
                    cv::Mat gx, gy, mag;
                    cv::Sobel(ch_f32, gx, CV_32FC1, 1, 0, 3);
                    cv::Sobel(ch_f32, gy, CV_32FC1, 0, 1, 3);
                    cv::magnitude(gx, gy, mag);
                    mag_accum += mag;
                }
                mag_accum /= 3.0f;
                z_rgb = normalize_01(mag_accum);
            }
        }

        // PASS 2 (Negative 255 - RGB): High-pass Gaussian + sign(Laplacian_gray) * |D_neg|
        #pragma omp section
        {
            if (!is_cancelled(cancel_flag)) {
                cv::Mat neg_bgr = cv::Scalar(255, 255, 255) - resized_bgr;
                cv::Mat neg_gray_u8;
                cv::cvtColor(neg_bgr, neg_gray_u8, cv::COLOR_BGR2GRAY);

                cv::Mat neg_f32;
                neg_gray_u8.convertTo(neg_f32, CV_32FC1, 1.0 / 255.0);

                cv::Mat low_pass;
                cv::GaussianBlur(neg_f32, low_pass, cv::Size(ksize, ksize), config.gaussian_sigma);
                cv::Mat high_pass = cv::abs(neg_f32 - low_pass);
                d_neg_abs = normalize_01(high_pass);

                // Compute sign(Laplacian_gray) to enforce convexity/concavity orientation
                cv::Mat lap_gray;
                cv::Laplacian(gray_f32, lap_gray, CV_32FC1, 3);

                constexpr float kEps = 1e-6f;
                for (int y = 0; y < grid; ++y) {
                    const float* lap_ptr = lap_gray.ptr<float>(y);
                    const float* abs_ptr = d_neg_abs.ptr<float>(y);
                    float* sign_ptr = lap_sign.ptr<float>(y);
                    float* signed_ptr = signed_d_neg.ptr<float>(y);
                    for (int x = 0; x < grid; ++x) {
                        float s = 0.0f;
                        if (lap_ptr[x] > kEps) {
                            s = 1.0f;
                        } else if (lap_ptr[x] < -kEps) {
                            s = -1.0f;
                        }
                        sign_ptr[x] = s;
                        signed_ptr[x] = s * abs_ptr[x];
                    }
                }
            }
        }

        // PASS 3 (Gray / Luminance): Physical shading structure
        #pragma omp section
        {
            if (!is_cancelled(cancel_flag)) {
                z_gray = gray_f32.clone();
            }
        }
    }

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        return result;
    }

    // Emit ordered stage milestones for backend WebSocket progress tracking
    emit_progress(progress_cb, "PASS_RGB", 30, "Completed RGB 3-channel Sobel pass for " + view_name);
    emit_progress(progress_cb, "PASS_NEG", 55, "Completed Negative High-pass + Laplacian sign pass for " + view_name);
    emit_progress(progress_cb, "PASS_GRAY", 75, "Completed Grayscale luminance pass for " + view_name);

    // Weighted fusion: Z_micro = 0.55 * Z_gray + 0.30 * Z_rgb + 0.15 * sign(Laplacian_gray) * |D_neg|
    cv::Mat z_micro(grid, grid, CV_32FC1);
    const float w_gray = config.weight_gray;
    const float w_rgb = config.weight_rgb;
    const float w_neg = config.weight_neg;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < grid; ++y) {
        if (is_cancelled(cancel_flag)) {
            continue;
        }
        const float* g_ptr = z_gray.ptr<float>(y);
        const float* r_ptr = z_rgb.ptr<float>(y);
        const float* n_ptr = signed_d_neg.ptr<float>(y);
        float* out_ptr = z_micro.ptr<float>(y);
        for (int x = 0; x < grid; ++x) {
            out_ptr[x] = w_gray * g_ptr[x] + w_rgb * r_ptr[x] + w_neg * n_ptr[x];
        }
    }

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        return result;
    }

    emit_progress(progress_cb, "FUSION", 90, "Completed weighted Z_micro fusion for " + view_name);

    // Save intermediate debug artifacts if requested
    if (!config.intermediate_dir.empty()) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directories(config.intermediate_dir, ec);
        if (ec) {
            result.error = "Failed to create intermediate_dir: " + ec.message();
            return result;
        }

        const fs::path base(config.intermediate_dir);
        const std::string p1 = (base / (view_name + "_pass1_rgb_sobel.png")).string();
        const std::string p2 = (base / (view_name + "_pass2_neg_highpass.png")).string();
        const std::string p3 = (base / (view_name + "_pass3_gray_lum.png")).string();
        const std::string p4 = (base / (view_name + "_z_micro.png")).string();

        cv::imwrite(p1, to_uint8_visual(z_rgb));
        cv::imwrite(p2, to_uint8_visual(signed_d_neg));
        cv::imwrite(p3, to_uint8_visual(z_gray));
        cv::imwrite(p4, to_uint8_visual(z_micro));

        result.intermediate_files = {p1, p2, p3, p4};
    }

    result.z_rgb = std::move(z_rgb);
    result.d_neg_abs = std::move(d_neg_abs);
    result.laplacian_sign = std::move(lap_sign);
    result.signed_d_neg = std::move(signed_d_neg);
    result.z_gray = std::move(z_gray);
    result.z_micro = std::move(z_micro);
    result.success = true;

    emit_progress(progress_cb, "TRIPASS_DONE", 100, "Tri-Pass Grid complete for " + view_name);
    return result;
}

nlohmann::json to_json(const TriPassResult& result) {
    double min_z = 0.0;
    double max_z = 0.0;
    if (!result.z_micro.empty()) {
        cv::minMaxLoc(result.z_micro, &min_z, &max_z);
    }

    return nlohmann::json{
        {"success", result.success},
        {"cancelled", result.cancelled},
        {"view_name", result.view_name},
        {"grid_width", result.grid_width},
        {"grid_height", result.grid_height},
        {"z_micro_min", min_z},
        {"z_micro_max", max_z},
        {"intermediate_files", result.intermediate_files},
        {"error", result.error}
    };
}

}  // namespace core3d
