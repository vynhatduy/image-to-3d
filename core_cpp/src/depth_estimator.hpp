#pragma once

#include <string>

#include <opencv2/core.hpp>

#include "bg_remover.hpp"

namespace core3d {

struct DepthConfig {
    std::string model_path;        // Optional path to depth_anything_v2_vits.onnx
    int model_input_size = 518;    // Depth Anything V2 ViT-S default input (multiple of 14)
    int output_size = 512;         // CPU-capped output grid size
    bool allow_fallback = true;    // Deterministic synthetic macro-depth when model absent
};

struct DepthResult {
    bool success = false;
    cv::Mat z_macro;               // CV_32FC1 normalized to [0, 1] (higher = closer to camera)
    OnnxRuntimeInfo runtime_info;
    std::string error;
};

// Estimate macro depth Z_macro (ONNX Runtime CUDA->CPU fallback, or synthetic shading fallback)
DepthResult estimate_macro_depth(
    const cv::Mat& aligned_bgr,
    const cv::Mat& alpha_mask,
    const DepthConfig& config = DepthConfig{}
);

}  // namespace core3d
