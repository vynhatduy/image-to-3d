#include "mesh_fusion.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_INCLUDE_JSON
#define TINYGLTF_NO_STB_IMAGE
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define TINYGLTF_NO_EXTERNAL_IMAGE
#include <tiny_gltf.h>

namespace core3d {

namespace {

bool is_cancelled(const std::atomic<bool>* cancel_flag) {
    return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
}

float sample_f32_bilinear(const cv::Mat& img, float x, float y, float fallback) {
    if (img.empty() || x < 0.0f || y < 0.0f ||
        x > static_cast<float>(img.cols - 1) || y > static_cast<float>(img.rows - 1)) {
        return fallback;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, img.cols - 1);
    const int y1 = std::min(y0 + 1, img.rows - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float v00 = img.at<float>(y0, x0);
    const float v10 = img.at<float>(y0, x1);
    const float v01 = img.at<float>(y1, x0);
    const float v11 = img.at<float>(y1, x1);
    return (v00 + fx * (v10 - v00)) * (1.0f - fy) + (v01 + fx * (v11 - v01)) * fy;
}

Eigen::Vector3f sample_bgr_as_rgb01(const cv::Mat& bgr, float x, float y) {
    if (bgr.empty() || x < 0.0f || y < 0.0f ||
        x > static_cast<float>(bgr.cols - 1) || y > static_cast<float>(bgr.rows - 1)) {
        return Eigen::Vector3f(0.6f, 0.6f, 0.6f);
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, bgr.cols - 1);
    const int y1 = std::min(y0 + 1, bgr.rows - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    auto get_rgb = [&](int yy, int xx) -> Eigen::Vector3f {
        const auto& px = bgr.at<cv::Vec3b>(yy, xx);
        return Eigen::Vector3f(px[2] / 255.0f, px[1] / 255.0f, px[0] / 255.0f);
    };

    const Eigen::Vector3f c00 = get_rgb(y0, x0);
    const Eigen::Vector3f c10 = get_rgb(y0, x1);
    const Eigen::Vector3f c01 = get_rgb(y1, x0);
    const Eigen::Vector3f c11 = get_rgb(y1, x1);
    return (c00 + fx * (c10 - c00)) * (1.0f - fy) + (c01 + fx * (c11 - c01)) * fy;
}

void recompute_vertex_normals(MeshData& mesh) {
    mesh.normals.assign(mesh.vertices.size(), Eigen::Vector3f::Zero());
    const size_t n_tris = mesh.indices.size() / 3;
    for (size_t t = 0; t < n_tris; ++t) {
        const uint32_t i0 = mesh.indices[t * 3 + 0];
        const uint32_t i1 = mesh.indices[t * 3 + 1];
        const uint32_t i2 = mesh.indices[t * 3 + 2];
        const Eigen::Vector3f e1 = mesh.vertices[i1] - mesh.vertices[i0];
        const Eigen::Vector3f e2 = mesh.vertices[i2] - mesh.vertices[i0];
        const Eigen::Vector3f fn = e1.cross(e2);
        mesh.normals[i0] += fn;
        mesh.normals[i1] += fn;
        mesh.normals[i2] += fn;
    }
    for (auto& n : mesh.normals) {
        const float len = n.norm();
        if (len > 1e-8f) {
            n /= len;
        } else {
            n = Eigen::Vector3f(0.0f, 1.0f, 0.0f);
        }
    }
}

// Smooth vertex normals over mesh topology (without moving vertices) to eliminate
// discrete voxel-staircase normal jitter during multi-view camera color projection.
std::vector<Eigen::Vector3f> compute_smoothed_normals(const MeshData& mesh, int passes = 4) {
    const size_t n_verts = mesh.vertices.size();
    std::vector<Eigen::Vector3f> smooth = mesh.normals;
    if (n_verts == 0 || passes <= 0 || smooth.size() != n_verts) {
        return smooth;
    }

    std::vector<std::vector<uint32_t>> adj(n_verts);
    const size_t n_tris = mesh.indices.size() / 3;
    for (size_t t = 0; t < n_tris; ++t) {
        const uint32_t a = mesh.indices[t * 3 + 0];
        const uint32_t b = mesh.indices[t * 3 + 1];
        const uint32_t c = mesh.indices[t * 3 + 2];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }

    std::vector<Eigen::Vector3f> next_n(n_verts);
    for (int p = 0; p < passes; ++p) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(n_verts); ++i) {
            Eigen::Vector3f acc = smooth[i] * 2.0f;
            for (uint32_t nb : adj[i]) {
                acc += smooth[nb];
            }
            const float len = acc.norm();
            next_n[i] = (len > 1e-8f) ? (acc / len) : smooth[i];
        }
        smooth.swap(next_n);
    }
    return smooth;
}

// Surface Nets: extract watertight indexed triangle mesh from a 3D SDF/TSDF grid
MeshData extract_surface_nets_mesh(
    const std::vector<float>& tsdf,
    int res,
    float voxel_size,
    float half_ext
) {
    MeshData mesh;
    const size_t n_cells = static_cast<size_t>(res - 1) * static_cast<size_t>(res - 1) * static_cast<size_t>(res - 1);
    std::vector<int32_t> cell_vertex(n_cells, -1);

    auto grid_idx = [res](int x, int y, int z) -> size_t {
        return static_cast<size_t>(z) * static_cast<size_t>(res) * static_cast<size_t>(res)
             + static_cast<size_t>(y) * static_cast<size_t>(res)
             + static_cast<size_t>(x);
    };
    auto cell_idx = [res](int x, int y, int z) -> size_t {
        const size_t r1 = static_cast<size_t>(res - 1);
        return static_cast<size_t>(z) * r1 * r1 + static_cast<size_t>(y) * r1 + static_cast<size_t>(x);
    };
    auto corner_pos = [voxel_size, half_ext](int x, int y, int z) -> Eigen::Vector3f {
        const float origin = -half_ext + 0.5f * voxel_size;
        return Eigen::Vector3f(
            origin + static_cast<float>(x) * voxel_size,
            origin + static_cast<float>(y) * voxel_size,
            origin + static_cast<float>(z) * voxel_size
        );
    };

    static constexpr int kCubeEdges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 2}, {1, 3}, {4, 6}, {5, 7},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    // Pass 1: Place one vertex per sign-changing voxel cell at average edge zero-crossing
    for (int z = 0; z < res - 1; ++z) {
        for (int y = 0; y < res - 1; ++y) {
            for (int x = 0; x < res - 1; ++x) {
                float vals[8];
                Eigen::Vector3f pts[8];
                int neg_count = 0;
                for (int c = 0; c < 8; ++c) {
                    const int dx = (c & 1) ? 1 : 0;
                    const int dy = (c & 2) ? 1 : 0;
                    const int dz = (c & 4) ? 1 : 0;
                    vals[c] = tsdf[grid_idx(x + dx, y + dy, z + dz)];
                    pts[c] = corner_pos(x + dx, y + dy, z + dz);
                    if (vals[c] <= 0.0f) {
                        ++neg_count;
                    }
                }
                if (neg_count == 0 || neg_count == 8) {
                    continue;
                }

                Eigen::Vector3f avg_pos = Eigen::Vector3f::Zero();
                int crossings = 0;
                for (const auto& e : kCubeEdges) {
                    const float v0 = vals[e[0]];
                    const float v1 = vals[e[1]];
                    if ((v0 <= 0.0f) != (v1 <= 0.0f)) {
                        const float denom = v1 - v0;
                        const float t = (std::abs(denom) > 1e-8f) ? std::clamp(-v0 / denom, 0.0f, 1.0f) : 0.5f;
                        avg_pos += pts[e[0]] + t * (pts[e[1]] - pts[e[0]]);
                        ++crossings;
                    }
                }

                if (crossings > 0) {
                    cell_vertex[cell_idx(x, y, z)] = static_cast<int32_t>(mesh.vertices.size());
                    mesh.vertices.push_back(avg_pos / static_cast<float>(crossings));
                }
            }
        }
    }

    auto emit_quad = [&](int32_t v0, int32_t v1, int32_t v2, int32_t v3, bool flip) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) {
            return;
        }
        if (!flip) {
            mesh.indices.push_back(static_cast<uint32_t>(v0));
            mesh.indices.push_back(static_cast<uint32_t>(v1));
            mesh.indices.push_back(static_cast<uint32_t>(v2));
            mesh.indices.push_back(static_cast<uint32_t>(v0));
            mesh.indices.push_back(static_cast<uint32_t>(v2));
            mesh.indices.push_back(static_cast<uint32_t>(v3));
        } else {
            mesh.indices.push_back(static_cast<uint32_t>(v0));
            mesh.indices.push_back(static_cast<uint32_t>(v2));
            mesh.indices.push_back(static_cast<uint32_t>(v1));
            mesh.indices.push_back(static_cast<uint32_t>(v0));
            mesh.indices.push_back(static_cast<uint32_t>(v3));
            mesh.indices.push_back(static_cast<uint32_t>(v2));
        }
    };

    // Pass 2: Emit quads for every sign-changing interior grid edge along X, Y, Z
    for (int z = 1; z < res - 1; ++z) {
        for (int y = 1; y < res - 1; ++y) {
            for (int x = 1; x < res - 1; ++x) {
                const float v0 = tsdf[grid_idx(x, y, z)];

                // Edge along +X: (x,y,z) -> (x+1,y,z)
                if (x < res - 1) {
                    const float vx = tsdf[grid_idx(x + 1, y, z)];
                    if ((v0 <= 0.0f) != (vx <= 0.0f)) {
                        const int32_t c0 = cell_vertex[cell_idx(x, y - 1, z - 1)];
                        const int32_t c1 = cell_vertex[cell_idx(x, y,     z - 1)];
                        const int32_t c2 = cell_vertex[cell_idx(x, y,     z    )];
                        const int32_t c3 = cell_vertex[cell_idx(x, y - 1, z    )];
                        // Outward normal points from inside (<=0) toward outside (>0)
                        emit_quad(c0, c1, c2, c3, /*flip=*/(vx <= 0.0f));
                    }
                }

                // Edge along +Y: (x,y,z) -> (x,y+1,z)
                if (y < res - 1) {
                    const float vy = tsdf[grid_idx(x, y + 1, z)];
                    if ((v0 <= 0.0f) != (vy <= 0.0f)) {
                        const int32_t c0 = cell_vertex[cell_idx(x - 1, y, z - 1)];
                        const int32_t c1 = cell_vertex[cell_idx(x - 1, y, z    )];
                        const int32_t c2 = cell_vertex[cell_idx(x,     y, z    )];
                        const int32_t c3 = cell_vertex[cell_idx(x,     y, z - 1)];
                        emit_quad(c0, c1, c2, c3, /*flip=*/(vy <= 0.0f));
                    }
                }

                // Edge along +Z: (x,y,z) -> (x,y,z+1)
                if (z < res - 1) {
                    const float vz = tsdf[grid_idx(x, y, z + 1)];
                    if ((v0 <= 0.0f) != (vz <= 0.0f)) {
                        const int32_t c0 = cell_vertex[cell_idx(x - 1, y - 1, z)];
                        const int32_t c1 = cell_vertex[cell_idx(x,     y - 1, z)];
                        const int32_t c2 = cell_vertex[cell_idx(x,     y,     z)];
                        const int32_t c3 = cell_vertex[cell_idx(x - 1, y,     z)];
                        emit_quad(c0, c1, c2, c3, /*flip=*/(vz <= 0.0f));
                    }
                }
            }
        }
    }

    recompute_vertex_normals(mesh);
    return mesh;
}

struct ActiveView {
    CanonicalCamera cam;
    const HullViewInput* input = nullptr;
    cv::Mat zbuf;  // CV_32FC1 orthographic depth buffer (larger = closer to camera)
};

cv::Mat rasterize_view_depth_buffer(
    const MeshData& mesh,
    const CanonicalCamera& cam,
    float half_ext,
    int zbuf_size
) {
    cv::Mat zbuf(zbuf_size, zbuf_size, CV_32FC1, cv::Scalar(-1e9f));
    const size_t n_tris = mesh.indices.size() / 3;
    const float scale = static_cast<float>(zbuf_size - 1);

    for (size_t t = 0; t < n_tris; ++t) {
        const Eigen::Vector3f& p0 = mesh.vertices[mesh.indices[t * 3 + 0]];
        const Eigen::Vector3f& p1 = mesh.vertices[mesh.indices[t * 3 + 1]];
        const Eigen::Vector3f& p2 = mesh.vertices[mesh.indices[t * 3 + 2]];

        auto proj = [&](const Eigen::Vector3f& p, float& sx, float& sy, float& d) {
            const float u = p.dot(cam.right) / half_ext;
            const float v = p.dot(cam.up) / half_ext;
            sx = (u * 0.5f + 0.5f) * scale;
            sy = (0.5f - v * 0.5f) * scale;
            d = p.dot(cam.view);
        };

        float x0, y0, d0, x1, y1, d1, x2, y2, d2;
        proj(p0, x0, y0, d0);
        proj(p1, x1, y1, d1);
        proj(p2, x2, y2, d2);

        const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (std::abs(area) < 1e-6f) {
            continue;
        }
        const float inv_area = 1.0f / area;

        const int min_x = std::clamp(static_cast<int>(std::floor(std::min({x0, x1, x2}))), 0, zbuf_size - 1);
        const int max_x = std::clamp(static_cast<int>(std::ceil(std::max({x0, x1, x2}))), 0, zbuf_size - 1);
        const int min_y = std::clamp(static_cast<int>(std::floor(std::min({y0, y1, y2}))), 0, zbuf_size - 1);
        const int max_y = std::clamp(static_cast<int>(std::ceil(std::max({y0, y1, y2}))), 0, zbuf_size - 1);

        for (int py = min_y; py <= max_y; ++py) {
            float* row = zbuf.ptr<float>(py);
            const float fy = static_cast<float>(py) + 0.5f;
            for (int px = min_x; px <= max_x; ++px) {
                const float fx = static_cast<float>(px) + 0.5f;
                const float w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_area;
                const float w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_area;
                const float w2 = 1.0f - w0 - w1;
                if (w0 >= -1e-3f && w1 >= -1e-3f && w2 >= -1e-3f) {
                    const float d = w0 * d0 + w1 * d1 + w2 * d2;
                    if (d > row[px]) {
                        row[px] = d;
                    }
                }
            }
        }
    }
    return zbuf;
}

// Sharp Top-1 / Top-2 normal-weighted multi-view color projection with Z-buffer occlusion check.
// Avoids blurring fine details (eyes, nostrils, claws) across oblique views.
bool sample_sharp_multiview_color(
    const Eigen::Vector3f& p,
    const Eigen::Vector3f& n,
    const std::vector<ActiveView>& active_views,
    float half_ext,
    float occlusion_eps,
    Eigen::Vector3f& out_rgb,
    bool use_occlusion = true
) {
    float best1_cos = -1.0f;
    float best2_cos = -1.0f;
    Eigen::Vector3f best1_col(0.65f, 0.65f, 0.65f);
    Eigen::Vector3f best2_col(0.65f, 0.65f, 0.65f);

    for (const auto& av : active_views) {
        if (av.input->aligned_bgr.empty()) {
            continue;
        }
        const float cos_inc = n.dot(av.cam.view);
        if (cos_inc <= 0.05f) {
            continue;
        }

        const float u_ndc = p.dot(av.cam.right) / half_ext;
        const float v_ndc = p.dot(av.cam.up) / half_ext;
        if (u_ndc < -1.0f || u_ndc > 1.0f || v_ndc < -1.0f || v_ndc > 1.0f) {
            continue;
        }

        const float px = (u_ndc * 0.5f + 0.5f) * static_cast<float>(av.input->aligned_bgr.cols - 1);
        const float py = (0.5f - v_ndc * 0.5f) * static_cast<float>(av.input->aligned_bgr.rows - 1);

        if (!av.input->alpha_mask.empty()) {
            const int mx = std::clamp(static_cast<int>(std::round(px)), 0, av.input->alpha_mask.cols - 1);
            const int my = std::clamp(static_cast<int>(std::round(py)), 0, av.input->alpha_mask.rows - 1);
            if (av.input->alpha_mask.at<uchar>(my, mx) <= 127) {
                continue;
            }
        }

        if (use_occlusion && !av.zbuf.empty()) {
            const int zx = std::clamp(
                static_cast<int>(std::round((u_ndc * 0.5f + 0.5f) * static_cast<float>(av.zbuf.cols - 1))),
                0, av.zbuf.cols - 1
            );
            const int zy = std::clamp(
                static_cast<int>(std::round((0.5f - v_ndc * 0.5f) * static_cast<float>(av.zbuf.rows - 1))),
                0, av.zbuf.rows - 1
            );
            const float front_d = av.zbuf.at<float>(zy, zx);
            const float p_d = p.dot(av.cam.view);
            if (front_d > -1e8f && p_d < front_d - occlusion_eps) {
                continue;
            }
        }

        if (cos_inc > best1_cos) {
            best2_cos = best1_cos;
            best2_col = best1_col;
            best1_cos = cos_inc;
            best1_col = sample_bgr_as_rgb01(av.input->aligned_bgr, px, py);
        } else if (cos_inc > best2_cos) {
            best2_cos = cos_inc;
            best2_col = sample_bgr_as_rgb01(av.input->aligned_bgr, px, py);
        }
    }

    if (best1_cos <= 0.05f) {
        return false;
    }

    // Only blend the 2nd view when it faces the surface nearly as directly as the 1st view
    // (smooth seam transition); otherwise use ONLY the single sharpest front-facing view.
    if (best2_cos >= 0.78f * best1_cos) {
        const float w1 = std::pow(best1_cos, 6.0f);
        const float w2 = std::pow(best2_cos, 6.0f);
        out_rgb = (w1 * best1_col + w2 * best2_col) / (w1 + w2);
    } else {
        out_rgb = best1_col;
    }
    return true;
}

struct AtlasChartBasis {
    Eigen::Vector3f dir;
    Eigen::Vector3f right;
    Eigen::Vector3f up;
    int col;
    int row;
};

// Build 6-axis box-projected UV coordinates + high-resolution PNG texture atlas via camera projection.
void build_textured_uv_atlas(
    MeshData& mesh,
    const std::vector<ActiveView>& active_views,
    const Eigen::Vector3f& mean_color,
    float half_ext,
    float occlusion_eps,
    int tile_size
) {
    bool has_color_view = false;
    for (const auto& av : active_views) {
        if (!av.input->aligned_bgr.empty()) {
            has_color_view = true;
            break;
        }
    }
    if (!has_color_view || mesh.vertices.empty() || mesh.indices.empty()) {
        return;
    }

    static const AtlasChartBasis kCharts[6] = {
        {Eigen::Vector3f( 0,  0,  1), Eigen::Vector3f( 1, 0,  0), Eigen::Vector3f(0, 1,  0), 0, 0}, // +Z Front
        {Eigen::Vector3f( 0,  0, -1), Eigen::Vector3f(-1, 0,  0), Eigen::Vector3f(0, 1,  0), 1, 0}, // -Z Back
        {Eigen::Vector3f(-1,  0,  0), Eigen::Vector3f( 0, 0,  1), Eigen::Vector3f(0, 1,  0), 2, 0}, // -X Right
        {Eigen::Vector3f( 1,  0,  0), Eigen::Vector3f( 0, 0, -1), Eigen::Vector3f(0, 1,  0), 0, 1}, // +X Left
        {Eigen::Vector3f( 0,  1,  0), Eigen::Vector3f( 1, 0,  0), Eigen::Vector3f(0, 0, -1), 1, 1}, // +Y Top
        {Eigen::Vector3f( 0, -1,  0), Eigen::Vector3f( 1, 0,  0), Eigen::Vector3f(0, 0,  1), 2, 1}, // -Y Bottom
    };

    const int tile = std::clamp(tile_size, 128, 1024);
    const int atlas_w = tile * 3;
    const int atlas_h = tile * 2;
    const float margin = 0.03f;
    const float span = 1.0f - 2.0f * margin;

    const size_t n_tris = mesh.indices.size() / 3;
    std::vector<int> tri_chart(n_tris, 0);

    // 1. Assign each triangle to its dominant canonical axis chart using smoothed normals
    //    to avoid scattered single-triangle chart islands on voxel staircases.
    for (size_t t = 0; t < n_tris; ++t) {
        const uint32_t i0 = mesh.indices[t * 3 + 0];
        const uint32_t i1 = mesh.indices[t * 3 + 1];
        const uint32_t i2 = mesh.indices[t * 3 + 2];
        Eigen::Vector3f fn = Eigen::Vector3f::Zero();
        if (i0 < mesh.normals.size() && i1 < mesh.normals.size() && i2 < mesh.normals.size()) {
            fn = mesh.normals[i0] + mesh.normals[i1] + mesh.normals[i2];
        }
        if (fn.squaredNorm() < 1e-12f) {
            fn = (mesh.vertices[i1] - mesh.vertices[i0]).cross(mesh.vertices[i2] - mesh.vertices[i0]);
        }
        int best_c = 0;
        float best_d = -1e9f;
        for (int c = 0; c < 6; ++c) {
            const float d = fn.dot(kCharts[c].dir);
            if (d > best_d) {
                best_d = d;
                best_c = c;
            }
        }
        tri_chart[t] = best_c;
    }

    // 2. Duplicate vertices only across chart seams so each vertex has a unique UV in its chart
    MeshData uv_mesh;
    uv_mesh.vertices.reserve(mesh.vertices.size() * 6 / 5);
    uv_mesh.normals.reserve(mesh.vertices.size() * 6 / 5);
    uv_mesh.colors.reserve(mesh.vertices.size() * 6 / 5);
    uv_mesh.uvs.reserve(mesh.vertices.size() * 6 / 5);
    uv_mesh.observed_lock.reserve(mesh.vertices.size() * 6 / 5);
    uv_mesh.indices.resize(mesh.indices.size());

    std::unordered_map<uint64_t, uint32_t> remap;
    remap.reserve(mesh.vertices.size() * 2);

    const float inv_half = 1.0f / std::max(1e-4f, half_ext);
    for (size_t t = 0; t < n_tris; ++t) {
        const int c = tri_chart[t];
        const auto& ch = kCharts[c];
        for (int k = 0; k < 3; ++k) {
            const uint32_t old_v = mesh.indices[t * 3 + k];
            const uint64_t key = (static_cast<uint64_t>(old_v) << 3) | static_cast<uint64_t>(c);
            auto it = remap.find(key);
            if (it != remap.end()) {
                uv_mesh.indices[t * 3 + k] = it->second;
            } else {
                const uint32_t new_v = static_cast<uint32_t>(uv_mesh.vertices.size());
                remap.emplace(key, new_v);
                const Eigen::Vector3f& p = mesh.vertices[old_v];
                uv_mesh.vertices.push_back(p);
                uv_mesh.normals.push_back((old_v < mesh.normals.size()) ? mesh.normals[old_v] : Eigen::Vector3f(0, 1, 0));
                uv_mesh.colors.push_back((old_v < mesh.colors.size()) ? mesh.colors[old_v] : mean_color);
                uv_mesh.observed_lock.push_back((old_v < mesh.observed_lock.size()) ? mesh.observed_lock[old_v] : 0);

                const float u_ndc = std::clamp(p.dot(ch.right) * inv_half, -1.0f, 1.0f);
                const float v_ndc = std::clamp(p.dot(ch.up) * inv_half, -1.0f, 1.0f);
                const float u_loc = margin + span * (u_ndc * 0.5f + 0.5f);
                const float v_loc = margin + span * (0.5f - v_ndc * 0.5f);
                const float u_atlas = (static_cast<float>(ch.col) + u_loc) / 3.0f;
                const float v_atlas = (static_cast<float>(ch.row) + v_loc) / 2.0f;
                uv_mesh.uvs.emplace_back(u_atlas, v_atlas);
                uv_mesh.indices[t * 3 + k] = new_v;
            }
        }
    }

    // 3. Rasterize high-resolution texture atlas via sharp camera projection
    const cv::Vec3b bg_bgr(
        static_cast<uchar>(std::clamp(std::round(mean_color.z() * 255.0f), 0.0f, 255.0f)),
        static_cast<uchar>(std::clamp(std::round(mean_color.y() * 255.0f), 0.0f, 255.0f)),
        static_cast<uchar>(std::clamp(std::round(mean_color.x() * 255.0f), 0.0f, 255.0f))
    );
    cv::Mat atlas_bgr(atlas_h, atlas_w, CV_8UC3, bg_bgr);
    cv::Mat atlas_zbuf(atlas_h, atlas_w, CV_32FC1, cv::Scalar(-1e9f));
    cv::Mat coverage = cv::Mat::zeros(atlas_h, atlas_w, CV_8UC1);

    // Group triangles by chart so the 6 tiles can be rasterized in parallel without data races
    std::array<std::vector<size_t>, 6> chart_tris;
    for (size_t t = 0; t < n_tris; ++t) {
        chart_tris[tri_chart[t]].push_back(t);
    }

    const float aw_scale = static_cast<float>(atlas_w - 1);
    const float ah_scale = static_cast<float>(atlas_h - 1);

    #pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < 6; ++c) {
        const auto& ch = kCharts[c];
        const int tile_x0 = ch.col * tile;
        const int tile_x1 = tile_x0 + tile - 1;
        const int tile_y0 = ch.row * tile;
        const int tile_y1 = tile_y0 + tile - 1;

        for (size_t t : chart_tris[c]) {
            const uint32_t i0 = uv_mesh.indices[t * 3 + 0];
            const uint32_t i1 = uv_mesh.indices[t * 3 + 1];
            const uint32_t i2 = uv_mesh.indices[t * 3 + 2];

            const float x0 = uv_mesh.uvs[i0].x() * aw_scale;
            const float y0 = uv_mesh.uvs[i0].y() * ah_scale;
            const float x1 = uv_mesh.uvs[i1].x() * aw_scale;
            const float y1 = uv_mesh.uvs[i1].y() * ah_scale;
            const float x2 = uv_mesh.uvs[i2].x() * aw_scale;
            const float y2 = uv_mesh.uvs[i2].y() * ah_scale;

            const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if (std::abs(area) < 1e-6f) {
                continue;
            }
            const float inv_area = 1.0f / area;

            const int min_x = std::clamp(static_cast<int>(std::floor(std::min({x0, x1, x2}))), tile_x0, tile_x1);
            const int max_x = std::clamp(static_cast<int>(std::ceil(std::max({x0, x1, x2}))), tile_x0, tile_x1);
            const int min_y = std::clamp(static_cast<int>(std::floor(std::min({y0, y1, y2}))), tile_y0, tile_y1);
            const int max_y = std::clamp(static_cast<int>(std::ceil(std::max({y0, y1, y2}))), tile_y0, tile_y1);

            const Eigen::Vector3f& p0 = uv_mesh.vertices[i0];
            const Eigen::Vector3f& p1 = uv_mesh.vertices[i1];
            const Eigen::Vector3f& p2 = uv_mesh.vertices[i2];
            const Eigen::Vector3f& n0 = uv_mesh.normals[i0];
            const Eigen::Vector3f& n1 = uv_mesh.normals[i1];
            const Eigen::Vector3f& n2 = uv_mesh.normals[i2];

            for (int py = min_y; py <= max_y; ++py) {
                const float fy = static_cast<float>(py);
                auto* bgr_row = atlas_bgr.ptr<cv::Vec3b>(py);
                float* z_row = atlas_zbuf.ptr<float>(py);
                uchar* cov_row = coverage.ptr<uchar>(py);

                for (int px = min_x; px <= max_x; ++px) {
                    const float fx = static_cast<float>(px);
                    const float w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_area;
                    const float w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_area;
                    const float w2 = 1.0f - w0 - w1;
                    if (w0 < -1e-3f || w1 < -1e-3f || w2 < -1e-3f) {
                        continue;
                    }

                    const Eigen::Vector3f P = w0 * p0 + w1 * p1 + w2 * p2;
                    const float chart_depth = P.dot(ch.dir);
                    if (chart_depth < z_row[px]) {
                        continue;
                    }

                    Eigen::Vector3f N = w0 * n0 + w1 * n1 + w2 * n2;
                    const float nlen = N.norm();
                    if (nlen > 1e-6f) {
                        N /= nlen;
                    } else {
                        N = ch.dir;
                    }

                    Eigen::Vector3f rgb = mean_color;
                    if (!sample_sharp_multiview_color(P, N, active_views, half_ext, occlusion_eps, rgb, true)) {
                        if (!sample_sharp_multiview_color(P, N, active_views, half_ext, occlusion_eps, rgb, false)) {
                            rgb = w0 * uv_mesh.colors[i0] + w1 * uv_mesh.colors[i1] + w2 * uv_mesh.colors[i2];
                        }
                    }

                    z_row[px] = chart_depth;
                    cov_row[px] = 255;
                    bgr_row[px] = cv::Vec3b(
                        static_cast<uchar>(std::clamp(std::round(rgb.z() * 255.0f), 0.0f, 255.0f)),
                        static_cast<uchar>(std::clamp(std::round(rgb.y() * 255.0f), 0.0f, 255.0f)),
                        static_cast<uchar>(std::clamp(std::round(rgb.x() * 255.0f), 0.0f, 255.0f))
                    );
                }
            }
        }
    }

    // 4. Gutter dilation (3 passes) to eliminate dark seams under bilinear filtering
    for (int pass = 0; pass < 3; ++pass) {
        cv::Mat next_bgr = atlas_bgr.clone();
        cv::Mat next_cov = coverage.clone();
        #pragma omp parallel for schedule(static)
        for (int y = 1; y < atlas_h - 1; ++y) {
            const uchar* cov_prev = coverage.ptr<uchar>(y - 1);
            const uchar* cov_curr = coverage.ptr<uchar>(y);
            const uchar* cov_next = coverage.ptr<uchar>(y + 1);
            auto* out_bgr = next_bgr.ptr<cv::Vec3b>(y);
            uchar* out_cov = next_cov.ptr<uchar>(y);

            for (int x = 1; x < atlas_w - 1; ++x) {
                if (cov_curr[x] > 0) {
                    continue;
                }
                int sum_b = 0, sum_g = 0, sum_r = 0, cnt = 0;
                auto acc = [&](int yy, int xx, uchar cval) {
                    if (cval > 0) {
                        const auto& px = atlas_bgr.at<cv::Vec3b>(yy, xx);
                        sum_b += px[0];
                        sum_g += px[1];
                        sum_r += px[2];
                        ++cnt;
                    }
                };
                acc(y - 1, x, cov_prev[x]);
                acc(y + 1, x, cov_next[x]);
                acc(y, x - 1, cov_curr[x - 1]);
                acc(y, x + 1, cov_curr[x + 1]);
                if (cnt > 0) {
                    out_bgr[x] = cv::Vec3b(
                        static_cast<uchar>(sum_b / cnt),
                        static_cast<uchar>(sum_g / cnt),
                        static_cast<uchar>(sum_r / cnt)
                    );
                    out_cov[x] = 255;
                }
            }
        }
        atlas_bgr = std::move(next_bgr);
        coverage = std::move(next_cov);
    }

    std::vector<uint8_t> png_bytes;
    if (cv::imencode(".png", atlas_bgr, png_bytes) && !png_bytes.empty()) {
        uv_mesh.texture_png_bytes = std::move(png_bytes);
        uv_mesh.texture_width = atlas_w;
        uv_mesh.texture_height = atlas_h;
        mesh = std::move(uv_mesh);
    }
}

}  // namespace

void apply_selective_laplacian_smoothing(
    MeshData& mesh,
    int iterations,
    float lambda
) {
    const size_t n_verts = mesh.vertices.size();
    if (n_verts == 0 || iterations <= 0 || lambda <= 0.0f) {
        return;
    }

    // Build vertex adjacency lists from triangle indices
    std::vector<std::vector<uint32_t>> neighbors(n_verts);
    const size_t n_tris = mesh.indices.size() / 3;
    for (size_t t = 0; t < n_tris; ++t) {
        const uint32_t a = mesh.indices[t * 3 + 0];
        const uint32_t b = mesh.indices[t * 3 + 1];
        const uint32_t c = mesh.indices[t * 3 + 2];
        neighbors[a].push_back(b);
        neighbors[a].push_back(c);
        neighbors[b].push_back(a);
        neighbors[b].push_back(c);
        neighbors[c].push_back(a);
        neighbors[c].push_back(b);
    }

    for (auto& nb : neighbors) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    const bool has_lock = (mesh.observed_lock.size() == n_verts);
    std::vector<Eigen::Vector3f> next_pos = mesh.vertices;

    for (int it = 0; it < iterations; ++it) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(n_verts); ++i) {
            if (has_lock && mesh.observed_lock[i] != 0) {
                // Strictly lock observed real-view vertices
                next_pos[i] = mesh.vertices[i];
                continue;
            }
            const auto& nb = neighbors[i];
            if (nb.empty()) {
                next_pos[i] = mesh.vertices[i];
                continue;
            }
            Eigen::Vector3f avg = Eigen::Vector3f::Zero();
            for (uint32_t idx : nb) {
                avg += mesh.vertices[idx];
            }
            avg /= static_cast<float>(nb.size());
            next_pos[i] = mesh.vertices[i] + lambda * (avg - mesh.vertices[i]);
        }
        mesh.vertices.swap(next_pos);
    }

    recompute_vertex_normals(mesh);
}

bool export_mesh_glb(const MeshData& mesh, const std::string& glb_path, std::string& out_error) {
    if (mesh.vertices.empty() || mesh.indices.empty()) {
        out_error = "Cannot export empty mesh to GLB";
        return false;
    }

    namespace fs = std::filesystem;
    const fs::path p(glb_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }

    const size_t n_verts = mesh.vertices.size();
    const size_t n_indices = mesh.indices.size();
    const bool has_texture = (!mesh.texture_png_bytes.empty() && mesh.uvs.size() == n_verts);

    auto align4 = [](size_t v) -> size_t { return (v + 3U) & ~size_t(3U); };

    // Pack indices (uint32), POSITION (vec3f), NORMAL (vec3f), plus either
    // (TEXCOORD_0 + embedded PNG image) or COLOR_0 (vec3f) into a single GLB buffer.
    const size_t idx_bytes = n_indices * sizeof(uint32_t);
    const size_t pos_bytes = n_verts * 3 * sizeof(float);
    const size_t nrm_bytes = n_verts * 3 * sizeof(float);
    const size_t uv_bytes  = has_texture ? (n_verts * 2 * sizeof(float)) : 0;
    const size_t col_bytes = has_texture ? 0 : (n_verts * 3 * sizeof(float));
    const size_t img_bytes = has_texture ? mesh.texture_png_bytes.size() : 0;

    const size_t idx_offset = 0;
    const size_t pos_offset = align4(idx_offset + idx_bytes);
    const size_t nrm_offset = align4(pos_offset + pos_bytes);
    const size_t uv_offset  = align4(nrm_offset + nrm_bytes);
    const size_t col_offset = align4(uv_offset + uv_bytes);
    const size_t img_offset = align4(col_offset + col_bytes);
    const size_t total_bytes = align4(img_offset + img_bytes);

    tinygltf::Buffer buffer;
    buffer.data.assign(total_bytes, 0);

    std::memcpy(buffer.data.data() + idx_offset, mesh.indices.data(), idx_bytes);

    Eigen::Vector3f pmin(std::numeric_limits<float>::max(),
                         std::numeric_limits<float>::max(),
                         std::numeric_limits<float>::max());
    Eigen::Vector3f pmax(std::numeric_limits<float>::lowest(),
                         std::numeric_limits<float>::lowest(),
                         std::numeric_limits<float>::lowest());

    float* pos_dst = reinterpret_cast<float*>(buffer.data.data() + pos_offset);
    float* nrm_dst = reinterpret_cast<float*>(buffer.data.data() + nrm_offset);
    float* uv_dst  = has_texture ? reinterpret_cast<float*>(buffer.data.data() + uv_offset) : nullptr;
    float* col_dst = has_texture ? nullptr : reinterpret_cast<float*>(buffer.data.data() + col_offset);

    for (size_t i = 0; i < n_verts; ++i) {
        const auto& v = mesh.vertices[i];
        pos_dst[i * 3 + 0] = v.x();
        pos_dst[i * 3 + 1] = v.y();
        pos_dst[i * 3 + 2] = v.z();
        pmin = pmin.cwiseMin(v);
        pmax = pmax.cwiseMax(v);

        const Eigen::Vector3f n = (i < mesh.normals.size()) ? mesh.normals[i] : Eigen::Vector3f(0.0f, 1.0f, 0.0f);
        nrm_dst[i * 3 + 0] = n.x();
        nrm_dst[i * 3 + 1] = n.y();
        nrm_dst[i * 3 + 2] = n.z();

        if (has_texture) {
            uv_dst[i * 2 + 0] = std::clamp(mesh.uvs[i].x(), 0.0f, 1.0f);
            uv_dst[i * 2 + 1] = std::clamp(mesh.uvs[i].y(), 0.0f, 1.0f);
        } else {
            const Eigen::Vector3f c = (i < mesh.colors.size()) ? mesh.colors[i] : Eigen::Vector3f(0.75f, 0.75f, 0.75f);
            col_dst[i * 3 + 0] = std::clamp(c.x(), 0.0f, 1.0f);
            col_dst[i * 3 + 1] = std::clamp(c.y(), 0.0f, 1.0f);
            col_dst[i * 3 + 2] = std::clamp(c.z(), 0.0f, 1.0f);
        }
    }

    if (has_texture) {
        std::memcpy(buffer.data.data() + img_offset, mesh.texture_png_bytes.data(), img_bytes);
    }

    tinygltf::Model model;
    model.asset.version = "2.0";
    model.asset.generator = "core3d_worker (C++20 Local-First 2D-to-3D Reconstructor)";
    model.buffers.push_back(std::move(buffer));

    auto add_view = [&](size_t offset, size_t length, int target) -> int {
        tinygltf::BufferView bv;
        bv.buffer = 0;
        bv.byteOffset = offset;
        bv.byteLength = length;
        bv.target = target;
        model.bufferViews.push_back(bv);
        return static_cast<int>(model.bufferViews.size() - 1);
    };

    const int bv_idx = add_view(idx_offset, idx_bytes, TINYGLTF_TARGET_ELEMENT_ARRAY_BUFFER);
    const int bv_pos = add_view(pos_offset, pos_bytes, TINYGLTF_TARGET_ARRAY_BUFFER);
    const int bv_nrm = add_view(nrm_offset, nrm_bytes, TINYGLTF_TARGET_ARRAY_BUFFER);

    // Accessor 0: indices
    {
        tinygltf::Accessor acc;
        acc.bufferView = bv_idx;
        acc.componentType = TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT;
        acc.count = n_indices;
        acc.type = TINYGLTF_TYPE_SCALAR;
        model.accessors.push_back(acc);
    }
    // Accessor 1: POSITION
    {
        tinygltf::Accessor acc;
        acc.bufferView = bv_pos;
        acc.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
        acc.count = n_verts;
        acc.type = TINYGLTF_TYPE_VEC3;
        acc.minValues = {pmin.x(), pmin.y(), pmin.z()};
        acc.maxValues = {pmax.x(), pmax.y(), pmax.z()};
        model.accessors.push_back(acc);
    }
    // Accessor 2: NORMAL
    {
        tinygltf::Accessor acc;
        acc.bufferView = bv_nrm;
        acc.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
        acc.count = n_verts;
        acc.type = TINYGLTF_TYPE_VEC3;
        model.accessors.push_back(acc);
    }

    tinygltf::Material mat;
    mat.name = "ReconstructedMaterial";
    mat.pbrMetallicRoughness.baseColorFactor = {1.0, 1.0, 1.0, 1.0};
    mat.pbrMetallicRoughness.metallicFactor = 0.05;
    mat.pbrMetallicRoughness.roughnessFactor = 0.72;

    tinygltf::Primitive prim;
    prim.indices = 0;
    prim.attributes["POSITION"] = 1;
    prim.attributes["NORMAL"] = 2;
    prim.material = 0;
    prim.mode = TINYGLTF_MODE_TRIANGLES;

    if (has_texture) {
        const int bv_uv = add_view(uv_offset, uv_bytes, TINYGLTF_TARGET_ARRAY_BUFFER);
        const int bv_img = add_view(img_offset, img_bytes, 0);

        tinygltf::Accessor acc_uv;
        acc_uv.bufferView = bv_uv;
        acc_uv.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
        acc_uv.count = n_verts;
        acc_uv.type = TINYGLTF_TYPE_VEC2;
        model.accessors.push_back(acc_uv);
        prim.attributes["TEXCOORD_0"] = 3;

        tinygltf::Image img;
        img.name = "TextureAtlas";
        img.mimeType = "image/png";
        img.bufferView = bv_img;
        model.images.push_back(img);

        tinygltf::Sampler sampler;
        sampler.magFilter = TINYGLTF_TEXTURE_FILTER_LINEAR;
        sampler.minFilter = TINYGLTF_TEXTURE_FILTER_LINEAR;
        sampler.wrapS = TINYGLTF_TEXTURE_WRAP_CLAMP_TO_EDGE;
        sampler.wrapT = TINYGLTF_TEXTURE_WRAP_CLAMP_TO_EDGE;
        model.samplers.push_back(sampler);

        tinygltf::Texture tex;
        tex.source = 0;
        tex.sampler = 0;
        model.textures.push_back(tex);

        mat.pbrMetallicRoughness.baseColorTexture.index = 0;
        mat.pbrMetallicRoughness.baseColorTexture.texCoord = 0;
    } else {
        const int bv_col = add_view(col_offset, col_bytes, TINYGLTF_TARGET_ARRAY_BUFFER);
        tinygltf::Accessor acc_col;
        acc_col.bufferView = bv_col;
        acc_col.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
        acc_col.count = n_verts;
        acc_col.type = TINYGLTF_TYPE_VEC3;
        model.accessors.push_back(acc_col);
        prim.attributes["COLOR_0"] = 3;
    }

    model.materials.push_back(mat);

    tinygltf::Mesh gltf_mesh;
    gltf_mesh.name = "ReconstructedMesh";
    gltf_mesh.primitives.push_back(prim);
    model.meshes.push_back(gltf_mesh);

    tinygltf::Node node;
    node.mesh = 0;
    node.name = "ReconstructedObject";
    model.nodes.push_back(node);

    tinygltf::Scene scene;
    scene.nodes.push_back(0);
    model.scenes.push_back(scene);
    model.defaultScene = 0;

    tinygltf::TinyGLTF writer;
    bool ok = writer.WriteGltfSceneToFile(
        &model,
        glb_path,
        /*embedImages=*/true,
        /*embedBuffers=*/true,
        /*prettyPrint=*/false,
        /*writeBinary=*/true
    );
    if (!ok) {
        out_error = "tinygltf failed to write GLB file: " + glb_path;
        return false;
    }
    return true;
}

bool export_mesh_obj(const MeshData& mesh, const std::string& obj_path, std::string& out_error) {
    if (mesh.vertices.empty() || mesh.indices.empty()) {
        out_error = "Cannot export empty mesh to OBJ";
        return false;
    }

    namespace fs = std::filesystem;
    const fs::path p(obj_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }

    std::ofstream ofs(obj_path);
    if (!ofs.is_open()) {
        out_error = "Cannot open OBJ file for writing: " + obj_path;
        return false;
    }

    ofs << "# Generated by core3d_worker (Local-First 2D-to-3D Reconstructor)\n";
    ofs << std::fixed << std::setprecision(6);

    const size_t n_verts = mesh.vertices.size();
    for (size_t i = 0; i < n_verts; ++i) {
        const auto& v = mesh.vertices[i];
        const Eigen::Vector3f c = (i < mesh.colors.size()) ? mesh.colors[i] : Eigen::Vector3f(0.75f, 0.75f, 0.75f);
        ofs << "v " << v.x() << " " << v.y() << " " << v.z() << " "
            << c.x() << " " << c.y() << " " << c.z() << "\n";
    }
    for (size_t i = 0; i < n_verts; ++i) {
        const Eigen::Vector3f n = (i < mesh.normals.size()) ? mesh.normals[i] : Eigen::Vector3f(0.0f, 1.0f, 0.0f);
        ofs << "vn " << n.x() << " " << n.y() << " " << n.z() << "\n";
    }
    const size_t n_tris = mesh.indices.size() / 3;
    for (size_t t = 0; t < n_tris; ++t) {
        const uint32_t a = mesh.indices[t * 3 + 0] + 1;
        const uint32_t b = mesh.indices[t * 3 + 1] + 1;
        const uint32_t c = mesh.indices[t * 3 + 2] + 1;
        ofs << "f " << a << "//" << a << " " << b << "//" << b << " " << c << "//" << c << "\n";
    }
    return true;
}

MeshFusionResult fuse_and_export_mesh(
    const VisualHullVolume& hull,
    const std::vector<HullViewInput>& views,
    const MeshFusionConfig& config,
    const ProgressCallback& progress_cb,
    const std::atomic<bool>* cancel_flag
) {
    MeshFusionResult result;

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        return result;
    }

    if (!hull.success || hull.resolution < 4 || hull.sdf.empty()) {
        result.error = "Invalid VisualHullVolume provided to mesh fusion";
        return result;
    }

    if (progress_cb) {
        progress_cb("VOLUMETRIC_FUSION", 68, "Fusing Z_macro and Tri-Pass Z_micro into TSDF");
    }

    std::vector<ActiveView> active_views;
    for (const auto& v : views) {
        CanonicalCamera cam;
        const float elev = v.has_custom_elevation ? v.elevation_deg : config.top_elevation_deg;
        if (get_canonical_camera(v.view_name, cam, elev)) {
            active_views.push_back(ActiveView{cam, &v, cv::Mat()});
        }
    }

    const int res = hull.resolution;
    const float vox = hull.voxel_size;
    const float half_ext = hull.bounds_half_extent;
    const float mu = std::max(1.5f, config.tsdf_truncation_voxels) * vox;

    // 1. TSDF Volumetric Fusion: combine Visual Hull SDF + Z_macro + Tri-Pass Z_micro
    std::vector<float> tsdf = hull.sdf;

    #pragma omp parallel for schedule(static)
    for (int z = 1; z < res - 1; ++z) {
        if (is_cancelled(cancel_flag)) {
            continue;
        }
        for (int y = 1; y < res - 1; ++y) {
            for (int x = 1; x < res - 1; ++x) {
                const size_t idx = hull.index(x, y, z);
                const float base_sdf = hull.sdf[idx];
                if (std::abs(base_sdf) > mu) {
                    tsdf[idx] = std::clamp(base_sdf, -mu, mu);
                    continue;
                }

                // Approximate outward surface normal via central difference on hull SDF
                Eigen::Vector3f grad(
                    hull.sdf[hull.index(x + 1, y, z)] - hull.sdf[hull.index(x - 1, y, z)],
                    hull.sdf[hull.index(x, y + 1, z)] - hull.sdf[hull.index(x, y - 1, z)],
                    hull.sdf[hull.index(x, y, z + 1)] - hull.sdf[hull.index(x, y, z - 1)]
                );
                const float glen = grad.norm();
                if (glen > 1e-6f) {
                    grad /= glen;
                }

                const Eigen::Vector3f p = hull.voxel_center(x, y, z);
                float weighted_delta = 0.0f;
                float weight_sum = 0.0f;

                for (const auto& av : active_views) {
                    const float cos_inc = grad.dot(av.cam.view);
                    if (cos_inc <= 0.15f) {
                        continue;
                    }
                    const float u_ndc = p.dot(av.cam.right) / half_ext;
                    const float v_ndc = p.dot(av.cam.up) / half_ext;
                    if (u_ndc < -1.0f || u_ndc > 1.0f || v_ndc < -1.0f || v_ndc > 1.0f) {
                        continue;
                    }

                    float delta = 0.0f;
                    if (!av.input->z_macro.empty()) {
                        const float px = (u_ndc * 0.5f + 0.5f) * static_cast<float>(av.input->z_macro.cols - 1);
                        const float py = (0.5f - v_ndc * 0.5f) * static_cast<float>(av.input->z_macro.rows - 1);
                        const float zm = sample_f32_bilinear(av.input->z_macro, px, py, 0.5f);
                        delta += config.depth_macro_weight * (zm - 0.5f) * vox;
                    }
                    if (!av.input->z_micro.empty()) {
                        const float px = (u_ndc * 0.5f + 0.5f) * static_cast<float>(av.input->z_micro.cols - 1);
                        const float py = (0.5f - v_ndc * 0.5f) * static_cast<float>(av.input->z_micro.rows - 1);
                        const float zmi = sample_f32_bilinear(av.input->z_micro, px, py, 0.5f);
                        delta += config.depth_micro_weight * (zmi - 0.5f) * vox;
                    }

                    weighted_delta += cos_inc * delta;
                    weight_sum += cos_inc;
                }

                float fused = base_sdf;
                if (weight_sum > 1e-6f) {
                    fused = base_sdf - (weighted_delta / weight_sum);
                }
                tsdf[idx] = std::clamp(fused, -mu, mu);
            }
        }
    }

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        return result;
    }

    // 2. Watertight surface extraction via Surface Nets
    MeshData mesh = extract_surface_nets_mesh(tsdf, res, vox, half_ext);
    if (mesh.vertices.empty() || mesh.indices.empty()) {
        result.error = "Surface extraction produced empty mesh";
        return result;
    }

    // 3. Classify observed (real-view locked) vs unobserved (interpolated missing-view) vertices
    const size_t n_verts = mesh.vertices.size();
    mesh.observed_lock.assign(n_verts, 0);
    size_t locked_count = 0;

    #pragma omp parallel for schedule(static) reduction(+:locked_count)
    for (int i = 0; i < static_cast<int>(n_verts); ++i) {
        const Eigen::Vector3f& p = mesh.vertices[i];
        const Eigen::Vector3f& n = mesh.normals[i];
        bool observed = false;

        for (const auto& av : active_views) {
            if (n.dot(av.cam.view) >= config.observed_cos_threshold) {
                if (av.input->alpha_mask.empty()) {
                    observed = true;
                    break;
                }
                const float u_ndc = p.dot(av.cam.right) / half_ext;
                const float v_ndc = p.dot(av.cam.up) / half_ext;
                const int px = static_cast<int>(std::round((u_ndc * 0.5f + 0.5f) * (av.input->alpha_mask.cols - 1)));
                const int py = static_cast<int>(std::round((0.5f - v_ndc * 0.5f) * (av.input->alpha_mask.rows - 1)));
                if (px >= 0 && px < av.input->alpha_mask.cols && py >= 0 && py < av.input->alpha_mask.rows) {
                    if (av.input->alpha_mask.at<uchar>(py, px) > 127) {
                        observed = true;
                        break;
                    }
                }
            }
        }
        if (observed) {
            mesh.observed_lock[i] = 1;
            locked_count += 1;
        }
    }

    if (progress_cb) {
        progress_cb("VOLUMETRIC_FUSION", 80, "Applying selective Laplacian smoothing on unobserved regions");
    }

    // 4. Selective Laplacian Smoothing (ONLY unobserved missing-view vertices)
    apply_selective_laplacian_smoothing(mesh, config.laplacian_iterations, config.laplacian_lambda);

    // Smooth vertex normals over topology (without displacing locked vertices) to prevent
    // voxel-staircase normal flickering during camera color projection & atlas baking.
    mesh.normals = compute_smoothed_normals(mesh, 4);

    // 4.5 Build fast orthographic depth buffers per view for occlusion-aware sharp color projection
    const float occlusion_eps = 4.5f * vox;
    #pragma omp parallel for schedule(dynamic)
    for (int vi = 0; vi < static_cast<int>(active_views.size()); ++vi) {
        if (!active_views[vi].input->aligned_bgr.empty()) {
            active_views[vi].zbuf = rasterize_view_depth_buffer(mesh, active_views[vi].cam, half_ext, 384);
        }
    }

    // 5. Sharp Top-1 / Top-2 Camera Color Projection for vertices
    mesh.colors.assign(n_verts, Eigen::Vector3f(0.65f, 0.65f, 0.65f));
    Eigen::Vector3f global_color_sum = Eigen::Vector3f::Zero();
    size_t colored_count = 0;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(n_verts); ++i) {
        const Eigen::Vector3f& p = mesh.vertices[i];
        const Eigen::Vector3f& n = mesh.normals[i];
        Eigen::Vector3f rgb;
        if (sample_sharp_multiview_color(p, n, active_views, half_ext, occlusion_eps, rgb, true)) {
            mesh.colors[i] = rgb;
        } else if (sample_sharp_multiview_color(p, n, active_views, half_ext, occlusion_eps, rgb, false)) {
            mesh.colors[i] = rgb;
        }
    }

    // Compute mean observed color to smoothly fill any completely unobserved (e.g. bottom) vertices
    for (size_t i = 0; i < n_verts; ++i) {
        if (mesh.observed_lock[i]) {
            global_color_sum += mesh.colors[i];
            ++colored_count;
        }
    }
    const Eigen::Vector3f mean_color = (colored_count > 0)
        ? (global_color_sum / static_cast<float>(colored_count))
        : Eigen::Vector3f(0.65f, 0.65f, 0.65f);
    for (size_t i = 0; i < n_verts; ++i) {
        if (!mesh.observed_lock[i]) {
            mesh.colors[i] = mean_color;
        }
    }

    // 5.5 Optional UV + Embedded PNG Texture Atlas via high-res camera projection
    if (config.generate_texture_atlas) {
        if (progress_cb) {
            progress_cb("VOLUMETRIC_FUSION", 88, "Baking UV texture atlas via camera projection");
        }
        build_textured_uv_atlas(mesh, active_views, mean_color, half_ext, occlusion_eps, config.atlas_tile_size);
        // Recompute locked count after chart seam vertex splits
        locked_count = 0;
        for (uint8_t lk : mesh.observed_lock) {
            if (lk != 0) {
                ++locked_count;
            }
        }
    }

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        return result;
    }

    if (progress_cb) {
        progress_cb("EXPORTING", 92, "Exporting watertight 3D mesh (.glb / .obj)");
    }

    if (!config.output_glb_path.empty()) {
        std::string err;
        if (!export_mesh_glb(mesh, config.output_glb_path, err)) {
            result.error = err;
            return result;
        }
        result.glb_path = config.output_glb_path;
    }

    if (!config.output_obj_path.empty()) {
        std::string err;
        if (!export_mesh_obj(mesh, config.output_obj_path, err)) {
            result.error = err;
            return result;
        }
        result.obj_path = config.output_obj_path;
    }

    result.vertex_count = mesh.vertices.size();
    result.triangle_count = mesh.indices.size() / 3;
    result.locked_vertex_count = locked_count;
    result.smoothed_vertex_count = mesh.vertices.size() - locked_count;
    result.has_texture_atlas = !mesh.texture_png_bytes.empty();
    result.texture_width = mesh.texture_width;
    result.texture_height = mesh.texture_height;
    result.mesh = std::move(mesh);
    result.success = true;

    return result;
}

nlohmann::json to_json(const MeshFusionResult& result) {
    return nlohmann::json{
        {"success", result.success},
        {"cancelled", result.cancelled},
        {"vertex_count", result.vertex_count},
        {"triangle_count", result.triangle_count},
        {"locked_vertex_count", result.locked_vertex_count},
        {"smoothed_vertex_count", result.smoothed_vertex_count},
        {"has_texture_atlas", result.has_texture_atlas},
        {"texture_width", result.texture_width},
        {"texture_height", result.texture_height},
        {"glb_path", result.glb_path},
        {"obj_path", result.obj_path},
        {"error", result.error}
    };
}

}  // namespace core3d
