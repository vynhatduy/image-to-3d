#include "visual_hull.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace core3d {

namespace {

constexpr float kPi = 3.14159265358979323846f;

bool is_cancelled(const std::atomic<bool>* cancel_flag) {
    return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
}

CanonicalCamera make_turntable_camera(const std::string& name, float azimuth_deg) {
    const float rad = azimuth_deg * (kPi / 180.0f);
    // Standard 3D turntable convention (object faces +Z, head +Y, viewer's right in front = +X):
    //   0°   (front):       view = ( 0, 0,  1), right = ( 1, 0,  0)
    //   45°  (front_right): view = (-s, 0,  c), right = ( c, 0,  s) -> nose (+Z) points right (+u)
    //   90°  (right):       view = (-1, 0,  0), right = ( 0, 0,  1) -> nose (+Z) points right (+u), tail (-Z) left (-u)
    //   180° (back):        view = ( 0, 0, -1), right = (-1, 0,  0)
    //   270° (left):        view = ( 1, 0,  0), right = ( 0, 0, -1) -> nose (+Z) points left (-u), tail (-Z) right (+u)
    //   315° (front_left):  view = ( s, 0,  c), right = ( c, 0, -s) -> nose (+Z) points left (-u)
    // Right-handed basis: right x up == view
    Eigen::Vector3f view(-std::sin(rad), 0.0f, std::cos(rad));
    Eigen::Vector3f up(0.0f, 1.0f, 0.0f);
    Eigen::Vector3f right = up.cross(view).normalized();
    return CanonicalCamera{name, right, up, view.normalized()};
}

cv::Mat compute_silhouette_sdf_2d(const cv::Mat& alpha_mask, float bounds_half_extent) {
    cv::Mat bin_fg;
    cv::threshold(alpha_mask, bin_fg, 127, 255, cv::THRESH_BINARY);

    cv::Mat bin_bg = 255 - bin_fg;
    cv::Mat dist_in, dist_out;
    cv::distanceTransform(bin_fg, dist_in, cv::DIST_L2, 5);
    cv::distanceTransform(bin_bg, dist_out, cv::DIST_L2, 5);

    const float scale = (2.0f * bounds_half_extent) / static_cast<float>(std::max(1, alpha_mask.cols - 1));
    // Positive outside, negative inside
    return (dist_out - dist_in) * scale;
}

float sample_bilinear(const cv::Mat& img_f32, float x, float y, float outside_val) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(img_f32.cols - 1) || y > static_cast<float>(img_f32.rows - 1)) {
        return outside_val;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, img_f32.cols - 1);
    const int y1 = std::min(y0 + 1, img_f32.rows - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float v00 = img_f32.at<float>(y0, x0);
    const float v10 = img_f32.at<float>(y0, x1);
    const float v01 = img_f32.at<float>(y1, x0);
    const float v11 = img_f32.at<float>(y1, x1);

    const float top = v00 + fx * (v10 - v00);
    const float bot = v01 + fx * (v11 - v01);
    return top + fy * (bot - top);
}

}  // namespace

bool get_canonical_camera(
    const std::string& view_name,
    CanonicalCamera& out_cam,
    float top_elevation_deg
) {
    if (view_name == "front") {
        out_cam = make_turntable_camera(view_name, 0.0f);
        return true;
    }
    if (view_name == "front_right") {
        out_cam = make_turntable_camera(view_name, 45.0f);
        return true;
    }
    if (view_name == "right") {
        out_cam = make_turntable_camera(view_name, 90.0f);
        return true;
    }
    if (view_name == "back") {
        out_cam = make_turntable_camera(view_name, 180.0f);
        return true;
    }
    if (view_name == "left") {
        out_cam = make_turntable_camera(view_name, 270.0f);
        return true;
    }
    if (view_name == "front_left") {
        out_cam = make_turntable_camera(view_name, 315.0f);
        return true;
    }
    if (view_name == "top") {
        // Elevated front-top camera: elev=60° (default) or 90° (pure zenith)
        // view = (0, sin(elev), cos(elev)), right = (+1, 0, 0), up = view x right = (0, cos(elev), -sin(elev))
        // Right-handed: right x up == view
        const float elev_clamped = std::clamp(top_elevation_deg, 15.0f, 90.0f);
        const float elev_rad = elev_clamped * (kPi / 180.0f);
        const Eigen::Vector3f view(0.0f, std::sin(elev_rad), std::cos(elev_rad));
        const Eigen::Vector3f right(1.0f, 0.0f, 0.0f);
        const Eigen::Vector3f up = view.cross(right).normalized();
        out_cam = CanonicalCamera{view_name, right, up, view.normalized()};
        return true;
    }
    if (view_name == "bottom") {
        // Looking up from -Y toward +Y: image right = +X, image up = +Z (front/head points UP in image)
        // Right-handed: right x up = (1,0,0) x (0,0,1) = (0,-1,0) == view
        out_cam = CanonicalCamera{
            view_name,
            Eigen::Vector3f(1.0f, 0.0f, 0.0f),
            Eigen::Vector3f(0.0f, 0.0f, 1.0f),
            Eigen::Vector3f(0.0f, -1.0f, 0.0f)
        };
        return true;
    }
    return false;
}

VisualHullVolume build_visual_hull(
    const std::vector<HullViewInput>& views,
    const VisualHullConfig& config,
    const ProgressCallback& progress_cb,
    const std::atomic<bool>* cancel_flag
) {
    VisualHullVolume vol;

    if (is_cancelled(cancel_flag)) {
        vol.cancelled = true;
        return vol;
    }

    struct PreparedView {
        CanonicalCamera cam;
        cv::Mat sdf_2d;
    };

    std::vector<PreparedView> prepared;
    prepared.reserve(views.size());

    for (const auto& v : views) {
        if (is_cancelled(cancel_flag)) {
            vol.cancelled = true;
            return vol;
        }
        if (v.alpha_mask.empty()) {
            continue;
        }
        CanonicalCamera cam;
        const float elev = v.has_custom_elevation ? v.elevation_deg : config.top_elevation_deg;
        if (!get_canonical_camera(v.view_name, cam, elev)) {
            continue;
        }
        prepared.push_back(PreparedView{
            cam,
            compute_silhouette_sdf_2d(v.alpha_mask, config.bounds_half_extent)
        });
    }

    if (static_cast<int>(prepared.size()) < config.min_views_required) {
        vol.error = "Insufficient valid canonical views for Visual Hull";
        return vol;
    }

    const float half_ext = std::max(0.1f, config.bounds_half_extent);
    int res = config.grid_resolution;
    if (config.voxel_size > 0.0f) {
        res = static_cast<int>(std::round((2.0f * half_ext) / config.voxel_size));
    }
    res = std::clamp(res, 16, 160);

    vol.resolution = res;
    vol.bounds_half_extent = half_ext;
    vol.voxel_size = (2.0f * half_ext) / static_cast<float>(res);

    const size_t total_voxels = static_cast<size_t>(res) * static_cast<size_t>(res) * static_cast<size_t>(res);
    vol.occupancy.assign(total_voxels, 0);
    vol.sdf.assign(total_voxels, 1.0f);

    if (progress_cb) {
        progress_cb("DEPTH_HULL", 45, "Carving 3D Visual Hull voxel grid");
    }

    const int n_views = static_cast<int>(prepared.size());
    size_t occ_count = 0;

    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();
    float min_z = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float max_y = std::numeric_limits<float>::lowest();
    float max_z = std::numeric_limits<float>::lowest();

    #pragma omp parallel for schedule(static) reduction(+:occ_count) \
        reduction(min:min_x,min_y,min_z) reduction(max:max_x,max_y,max_z)
    for (int z = 0; z < res; ++z) {
        if (is_cancelled(cancel_flag)) {
            continue;
        }
        for (int y = 0; y < res; ++y) {
            for (int x = 0; x < res; ++x) {
                const Eigen::Vector3f p = vol.voxel_center(x, y, z);
                // Keep outer 1-voxel border strictly outside so Marching Cubes always closes the mesh
                if (x == 0 || y == 0 || z == 0 || x == res - 1 || y == res - 1 || z == res - 1) {
                    const size_t idx = vol.index(x, y, z);
                    vol.sdf[idx] = half_ext;
                    vol.occupancy[idx] = 0;
                    continue;
                }

                float max_sdf = -std::numeric_limits<float>::infinity();
                for (int vi = 0; vi < n_views; ++vi) {
                    const auto& pv = prepared[vi];
                    const float u_ndc = p.dot(pv.cam.right) / half_ext;
                    const float v_ndc = p.dot(pv.cam.up) / half_ext;

                    const float px = (u_ndc * 0.5f + 0.5f) * static_cast<float>(pv.sdf_2d.cols - 1);
                    const float py = (0.5f - v_ndc * 0.5f) * static_cast<float>(pv.sdf_2d.rows - 1);

                    const float d = sample_bilinear(pv.sdf_2d, px, py, half_ext);
                    if (d > max_sdf) {
                        max_sdf = d;
                    }
                }

                const size_t idx = vol.index(x, y, z);
                vol.sdf[idx] = max_sdf;
                if (max_sdf <= 0.0f) {
                    vol.occupancy[idx] = 1;
                    occ_count += 1;
                    min_x = std::min(min_x, p.x());
                    min_y = std::min(min_y, p.y());
                    min_z = std::min(min_z, p.z());
                    max_x = std::max(max_x, p.x());
                    max_y = std::max(max_y, p.y());
                    max_z = std::max(max_z, p.z());
                }
            }
        }
    }

    if (is_cancelled(cancel_flag)) {
        vol.cancelled = true;
        return vol;
    }

    vol.occupied_voxels = occ_count;
    if (occ_count > 0) {
        const float half_vox = 0.5f * vol.voxel_size;
        vol.bbox_min = Eigen::Vector3f(min_x - half_vox, min_y - half_vox, min_z - half_vox);
        vol.bbox_max = Eigen::Vector3f(max_x + half_vox, max_y + half_vox, max_z + half_vox);
        vol.extents = vol.bbox_max - vol.bbox_min;
    }

    vol.success = true;
    if (progress_cb) {
        progress_cb("DEPTH_HULL", 60, "Visual Hull carving complete");
    }
    return vol;
}

}  // namespace core3d
