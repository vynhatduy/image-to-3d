#include "bg_remover.hpp"

namespace core3d {

// TDD Red stub: intentionally unimplemented so initial tests fail.

int resolve_omp_threads(int /*default_threads*/) {
    return 0;
}

std::string select_execution_provider() {
    return "";
}

BgRemoveResult remove_background_and_align(
    const cv::Mat& /*input_bgr*/,
    const BgRemoveConfig& /*config*/
) {
    return BgRemoveResult{};
}

void equalize_view_brightness(
    std::vector<cv::Mat>& /*aligned_bgrs*/,
    const std::vector<cv::Mat>& /*alpha_masks*/
) {}

}  // namespace core3d
