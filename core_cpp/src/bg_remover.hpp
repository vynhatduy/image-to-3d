#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace core3d {

struct OnnxRuntimeInfo {
    std::string active_provider;   // "CUDAExecutionProvider" or "CPUExecutionProvider"
    int intra_op_threads = 4;      // Resolved from OMP_NUM_THREADS (default 4)
    bool onnx_model_loaded = false;
    bool used_fallback = false;
};

struct BgRemoveConfig {
    std::string model_path;        // Optional path to u2netp.onnx / rmbg.onnx
    int input_size = 320;          // U2NetP default input resolution
    int output_size = 512;         // Normalized output canvas size
    float mask_threshold = 0.5f;   // Binary foreground threshold
    float bbox_padding_ratio = 0.12f; // Margin around aligned bounding box
    bool allow_fallback = true;    // Use algorithmic border-matting if model missing
};

struct BgRemoveResult {
    bool success = false;
    cv::Mat aligned_bgr;           // CV_8UC3 normalized to output_size x output_size
    cv::Mat alpha_mask;            // CV_8UC1 binary/soft foreground mask (0..255)
    cv::Rect original_bbox;        // Foreground bounding box in original image
    OnnxRuntimeInfo runtime_info;
    std::string error;
};

// Resolve configured CPU thread count from OMP_NUM_THREADS env var (default 4)
int resolve_omp_threads(int default_threads = 4);

// Query available ONNX Runtime providers and select CUDA -> CPUExecutionProvider
std::string select_execution_provider();

// Keep only the largest foreground connected component (removes text labels, watermarks, noise)
cv::Mat filter_largest_connected_component(const cv::Mat& raw_mask, int threshold = 127);

// Remove background (ONNX if model exists, else algorithmic fallback) + LCC + Bounding Box Alignment
BgRemoveResult remove_background_and_align(
    const cv::Mat& input_bgr,
    const BgRemoveConfig& config = BgRemoveConfig{}
);

// Synchronize Y-height across horizontal turntable views (0, 45, 90, 180, 270, 315)
// and X-width for top/bottom views while keeping centroids aligned at canvas center
void align_multiview_proportions(
    const std::vector<std::string>& view_names,
    std::vector<cv::Mat>& aligned_bgrs,
    std::vector<cv::Mat>& alpha_masks,
    float bbox_padding_ratio = 0.12f
);

// Equalize mean foreground brightness across multiple views (modifies aligned_bgrs in place)
void equalize_view_brightness(
    std::vector<cv::Mat>& aligned_bgrs,
    const std::vector<cv::Mat>& alpha_masks
);

}  // namespace core3d
