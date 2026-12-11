#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include "validator.hpp"
#include "visual_hull.hpp"

namespace core3d {

struct MeshData {
    std::vector<Eigen::Vector3f> vertices;
    std::vector<Eigen::Vector3f> normals;
    std::vector<Eigen::Vector3f> colors;     // RGB in [0, 1] (used for .obj and untextured fallback)
    std::vector<Eigen::Vector2f> uvs;        // TEXCOORD_0 in [0, 1]^2 (when texture atlas generated)
    std::vector<uint32_t> indices;           // Triangles (multiple of 3)
    std::vector<uint8_t> observed_lock;      // 1 = observed by real view (locked), 0 = interpolated
    std::vector<uint8_t> texture_png_bytes;  // Embedded PNG texture atlas for .glb
    int texture_width = 0;
    int texture_height = 0;
};

struct MeshFusionConfig {
    float tsdf_truncation_voxels = 3.0f;
    float depth_macro_weight = 0.35f;
    float depth_micro_weight = 0.12f;
    int laplacian_iterations = 5;
    float laplacian_lambda = 0.45f;
    float observed_cos_threshold = 0.25f;
    float top_elevation_deg = 60.0f;         // Must match VisualHullConfig::top_elevation_deg
    bool generate_texture_atlas = true;      // Generate UV + embedded PNG texture atlas in .glb
    int atlas_tile_size = 512;               // Each of 6 box-projection tiles is 512x512 (atlas = 1536x1024)
    std::string output_glb_path;
    std::string output_obj_path;
};

struct MeshFusionResult {
    bool success = false;
    bool cancelled = false;
    MeshData mesh;
    size_t vertex_count = 0;
    size_t triangle_count = 0;
    size_t locked_vertex_count = 0;
    size_t smoothed_vertex_count = 0;
    bool has_texture_atlas = false;
    int texture_width = 0;
    int texture_height = 0;
    std::string glb_path;
    std::string obj_path;
    std::string error;
};

// Selective Laplacian smoothing: ONLY moves vertices where observed_lock[i] == 0
void apply_selective_laplacian_smoothing(
    MeshData& mesh,
    int iterations = 5,
    float lambda = 0.45f
);

// Export MeshData to binary glTF 2.0 (.glb) via tinygltf
bool export_mesh_glb(const MeshData& mesh, const std::string& glb_path, std::string& out_error);

// Export MeshData to Wavefront .obj with vertex colors and normals
bool export_mesh_obj(const MeshData& mesh, const std::string& obj_path, std::string& out_error);

// Full Volumetric Fusion (TSDF + Z_macro + Z_micro) -> Watertight Surface Nets ->
// Selective Laplacian Smoothing -> Camera Color Projection -> .glb & .obj export
MeshFusionResult fuse_and_export_mesh(
    const VisualHullVolume& hull,
    const std::vector<HullViewInput>& views,
    const MeshFusionConfig& config = MeshFusionConfig{},
    const ProgressCallback& progress_cb = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr
);

nlohmann::json to_json(const MeshFusionResult& result);

}  // namespace core3d
