#include "depth_estimator.hpp"

namespace core3d {

// TDD Red stub: intentionally unimplemented so initial tests fail.

DepthResult estimate_macro_depth(
    const cv::Mat& /*aligned_bgr*/,
    const cv::Mat& /*alpha_mask*/,
    const DepthConfig& /*config*/
) {
    return DepthResult{};
}

}  // namespace core3d
