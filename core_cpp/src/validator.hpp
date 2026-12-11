#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace core3d {

struct ViewInput {
    std::string view_name;  // e.g. "front", "right", "back", "left", "top", "front_right", ...
    std::string file_path;  // path on disk (optional if image already loaded in memory)
    cv::Mat image;          // optional preloaded image for unit testing
};

struct DuplicatePair {
    std::string view_a;
    std::string view_b;
    std::string tier;       // "PHASH" or "ORB"
    int hamming_distance = -1;
    double orb_match_ratio = 0.0;
};

struct ValidationConfig {
    int phash_hamming_threshold = 6;       // Tier 1: <= 6 => duplicate file/crop
    double orb_match_ratio_threshold = 0.35; // Tier 2: > 0.35 => duplicate viewpoint
    int orb_max_features = 1000;
    double orb_lowe_ratio = 0.75;
    std::vector<std::string> required_core_views = {
        "front", "right", "back", "left", "top"
    };
    std::vector<std::string> optional_views = {
        "front_right", "front_left", "bottom"
    };
};

struct ValidationResult {
    bool passed = false;                   // true if no duplicates AND no missing core views
    bool has_duplicates = false;
    bool cancelled = false;
    std::vector<std::string> accepted_views;
    std::vector<std::string> missing_core_views;
    std::vector<DuplicatePair> duplicate_pairs;
    std::vector<std::string> errors;
};

using ProgressCallback = std::function<void(const std::string& stage, int progress, const std::string& message)>;

// Tier 1: 64-bit Perceptual Hash via 32x32 DCT (top-left 8x8 AC block)
uint64_t compute_phash64(const cv::Mat& image);

// Hamming distance between two 64-bit hashes
int hamming_distance(uint64_t a, uint64_t b);

// Tier 2: ORB + BFMatcher strong match ratio (strong_matches / min(kp1, kp2))
double compute_orb_match_ratio(
    const cv::Mat& img1,
    const cv::Mat& img2,
    int max_features = 1000,
    double lowe_ratio = 0.75
);

// Full multi-view validation pipeline (Tier 1 pHash + Tier 2 ORB + Canonical View coverage)
ValidationResult validate_views(
    const std::vector<ViewInput>& inputs,
    const ValidationConfig& config = ValidationConfig{},
    const ProgressCallback& progress_cb = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr
);

nlohmann::json to_json(const ValidationResult& result);

}  // namespace core3d
