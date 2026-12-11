#include "visual_hull.hpp"

namespace core3d {

// TDD Red stub: intentionally unimplemented so initial tests fail.

bool get_canonical_camera(const std::string& /*view_name*/, CanonicalCamera& /*out_cam*/) {
    return false;
}

VisualHullVolume build_visual_hull(
    const std::vector<HullViewInput>& /*views*/,
    const VisualHullConfig& /*config*/,
    const ProgressCallback& /*progress_cb*/,
    const std::atomic<bool>* /*cancel_flag*/
) {
    return VisualHullVolume{};
}

}  // namespace core3d
