#include "mesh_fusion.hpp"

namespace core3d {

// TDD Red stub: intentionally unimplemented so initial tests fail.

void apply_selective_laplacian_smoothing(
    MeshData& /*mesh*/,
    int /*iterations*/,
    float /*lambda*/
) {}

bool export_mesh_glb(const MeshData& /*mesh*/, const std::string& /*glb_path*/, std::string& out_error) {
    out_error = "Not implemented";
    return false;
}

bool export_mesh_obj(const MeshData& /*mesh*/, const std::string& /*obj_path*/, std::string& out_error) {
    out_error = "Not implemented";
    return false;
}

MeshFusionResult fuse_and_export_mesh(
    const VisualHullVolume& /*hull*/,
    const std::vector<HullViewInput>& /*views*/,
    const MeshFusionConfig& /*config*/,
    const ProgressCallback& /*progress_cb*/,
    const std::atomic<bool>* /*cancel_flag*/
) {
    return MeshFusionResult{};
}

nlohmann::json to_json(const MeshFusionResult& /*result*/) {
    return nlohmann::json::object();
}

}  // namespace core3d
