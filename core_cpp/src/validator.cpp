#include "validator.hpp"

namespace core3d {

// TDD Red stub: intentionally unimplemented so initial tests fail.

uint64_t compute_phash64(const cv::Mat& /*image*/) {
    return 0;
}

int hamming_distance(uint64_t /*a*/, uint64_t /*b*/) {
    return -1;
}

double compute_orb_match_ratio(
    const cv::Mat& /*img1*/,
    const cv::Mat& /*img2*/,
    int /*max_features*/,
    double /*lowe_ratio*/
) {
    return -1.0;
}

ValidationResult validate_views(
    const std::vector<ViewInput>& /*inputs*/,
    const ValidationConfig& /*config*/,
    const ProgressCallback& /*progress_cb*/,
    const std::atomic<bool>* /*cancel_flag*/
) {
    return ValidationResult{};
}

nlohmann::json to_json(const ValidationResult& /*result*/) {
    return nlohmann::json::object();
}

}  // namespace core3d
