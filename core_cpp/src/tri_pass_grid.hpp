#pragma once

#include <atomic>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "validator.hpp"

namespace core3d {

struct TriPassConfig {
    int grid_size = 512;              // CPU-only default cap: 512x512
    int gaussian_kernel_size = 9;     // Odd kernel for high-pass Gaussian on negative
    double gaussian_sigma = 2.0;
    float weight_gray = 0.55f;
    float weight_rgb = 0.30f;
    float weight_neg = 0.15f;
    std::string intermediate_dir;     // Optional: if non-empty, save debug PNGs here
};

struct TriPassResult {
    bool success = false;
    bool cancelled = false;
    std::string view_name;
    int grid_width = 0;
    int grid_height = 0;

    cv::Mat z_rgb;           // CV_32FC1 in [0, 1]
    cv::Mat d_neg_abs;       // CV_32FC1 |D_neg| in [0, 1]
    cv::Mat laplacian_sign;  // CV_32FC1 in {-1, 0, +1}
    cv::Mat signed_d_neg;    // CV_32FC1 = sign(Laplacian_gray) * |D_neg| in [-1, 1]
    cv::Mat z_gray;          // CV_32FC1 in [0, 1]
    cv::Mat z_micro;         // CV_32FC1 = 0.55*Z_gray + 0.30*Z_rgb + 0.15*sign(Laplacian_gray)*|D_neg|

    std::vector<std::string> intermediate_files;
    std::string error;
};

TriPassResult run_tri_pass_grid(
    const cv::Mat& input_image,
    const std::string& view_name,
    const TriPassConfig& config = TriPassConfig{},
    const ProgressCallback& progress_cb = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr
);

nlohmann::json to_json(const TriPassResult& result);

}  // namespace core3d
