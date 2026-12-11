#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "validator.hpp"

namespace core3d {

struct CanonicalCamera {
    std::string view_name;
    Eigen::Vector3f right;   // +u image axis in world coords
    Eigen::Vector3f up;      // -v image axis in world coords (world up)
    Eigen::Vector3f view;    // unit vector pointing from origin TOWARD camera
};

struct HullViewInput {
    std::string view_name;
    cv::Mat aligned_bgr;     // CV_8UC3 (optional for hull, used later in fusion)
    cv::Mat alpha_mask;      // CV_8UC1 foreground silhouette (>127 = foreground)
    cv::Mat z_macro;         // CV_32FC1 optional macro depth in [0, 1]
    cv::Mat z_micro;         // CV_32FC1 optional micro depth from Tri-Pass Grid
    bool has_custom_elevation = false;
    float elevation_deg = 60.0f; // Optional per-view elevation override (e.g., top at 60° or 90°)
};

struct VisualHullConfig {
    int grid_resolution = 80;     // CPU-friendly default (64..128)
    float voxel_size = 0.0f;      // Optional override: if > 0, grid_resolution = round(2.0 / voxel_size)
    float bounds_half_extent = 1.0f; // World cube [-1, 1]^3
    int min_views_required = 1;
    float top_elevation_deg = 60.0f; // Default top-view camera elevation (60° angled top; configurable to 90°)
};

struct VisualHullVolume {
    bool success = false;
    bool cancelled = false;
    int resolution = 0;
    float voxel_size = 0.0f;
    float bounds_half_extent = 1.0f;

    // Flattened (z * N * N + y * N + x)
    std::vector<uint8_t> occupancy;   // 1 = inside visual hull, 0 = outside
    std::vector<float> sdf;           // signed distance: < 0 inside, > 0 outside

    size_t occupied_voxels = 0;
    Eigen::Vector3f bbox_min = Eigen::Vector3f::Zero();
    Eigen::Vector3f bbox_max = Eigen::Vector3f::Zero();
    Eigen::Vector3f extents = Eigen::Vector3f::Zero();  // (X, Y, Z) locked dimensions
    std::string error;

    inline size_t index(int x, int y, int z) const {
        return static_cast<size_t>(z) * static_cast<size_t>(resolution) * static_cast<size_t>(resolution)
             + static_cast<size_t>(y) * static_cast<size_t>(resolution)
             + static_cast<size_t>(x);
    }

    inline Eigen::Vector3f voxel_center(int x, int y, int z) const {
        const float origin = -bounds_half_extent + 0.5f * voxel_size;
        return Eigen::Vector3f(
            origin + static_cast<float>(x) * voxel_size,
            origin + static_cast<float>(y) * voxel_size,
            origin + static_cast<float>(z) * voxel_size
        );
    }
};

// Return canonical orthographic camera basis for a view name (front, right, back, left, top, ...)
// top_elevation_deg controls the elevation angle of the "top" camera (default 60°; 90° for pure zenith)
bool get_canonical_camera(
    const std::string& view_name,
    CanonicalCamera& out_cam,
    float top_elevation_deg = 60.0f
);

// Carve 3D Visual Hull across all provided canonical views in parallel with OpenMP
VisualHullVolume build_visual_hull(
    const std::vector<HullViewInput>& views,
    const VisualHullConfig& config = VisualHullConfig{},
    const ProgressCallback& progress_cb = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr
);

}  // namespace core3d
