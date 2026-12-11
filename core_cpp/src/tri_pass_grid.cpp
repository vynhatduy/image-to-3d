#include "tri_pass_grid.hpp"

namespace core3d {

// TDD Red stub: intentionally unimplemented so initial tests fail.

TriPassResult run_tri_pass_grid(
    const cv::Mat& /*input_image*/,
    const std::string& view_name,
    const TriPassConfig& /*config*/,
    const ProgressCallback& /*progress_cb*/,
    const std::atomic<bool>* /*cancel_flag*/
) {
    TriPassResult res;
    res.view_name = view_name;
    res.success = false;
    return res;
}

nlohmann::json to_json(const TriPassResult& /*result*/) {
    return nlohmann::json::object();
}

}  // namespace core3d
