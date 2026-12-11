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
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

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

    // Pack indices (uint32), POSITION (vec3f), NORMAL (vec3f), COLOR_0 (vec3f) into a single buffer
    const size_t idx_bytes = n_indices * sizeof(uint32_t);
    const size_t pos_bytes = n_verts * 3 * sizeof(float);
    const size_t nrm_bytes = n_verts * 3 * sizeof(float);
    const size_t col_bytes = n_verts * 3 * sizeof(float);

    const size_t idx_offset = 0;
    const size_t pos_offset = idx_offset + idx_bytes;
    const size_t nrm_offset = pos_offset + pos_bytes;
    const size_t col_offset = nrm_offset + nrm_bytes;
    const size_t total_bytes = col_offset + col_bytes;

    tinygltf::Buffer buffer;
    buffer.data.resize(total_bytes);

    std::memcpy(buffer.data.data() + idx_offset, mesh.indices.data(), idx_bytes);

    Eigen::Vector3f pmin(std::numeric_limits<float>::max(),
                         std::numeric_limits<float>::max(),
                         std::numeric_limits<float>::max());
    Eigen::Vector3f pmax(std::numeric_limits<float>::lowest(),
                         std::numeric_limits<float>::lowest(),
                         std::numeric_limits<float>::lowest());

    float* pos_dst = reinterpret_cast<float*>(buffer.data.data() + pos_offset);
    float* nrm_dst = reinterpret_cast<float*>(buffer.data.data() + nrm_offset);
    float* col_dst = reinterpret_cast<float*>(buffer.data.data() + col_offset);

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

        const Eigen::Vector3f c = (i < mesh.colors.size()) ? mesh.colors[i] : Eigen::Vector3f(0.75f, 0.75f, 0.75f);
        col_dst[i * 3 + 0] = std::clamp(c.x(), 0.0f, 1.0f);
        col_dst[i * 3 + 1] = std::clamp(c.y(), 0.0f, 1.0f);
        col_dst[i * 3 + 2] = std::clamp(c.z(), 0.0f, 1.0f);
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
    const int bv_col = add_view(col_offset, col_bytes, TINYGLTF_TARGET_ARRAY_BUFFER);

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
    // Accessor 3: COLOR_0
    {
        tinygltf::Accessor acc;
        acc.bufferView = bv_col;
        acc.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
        acc.count = n_verts;
        acc.type = TINYGLTF_TYPE_VEC3;
        model.accessors.push_back(acc);
    }

    tinygltf::Material mat;
    mat.name = "ReconstructedMaterial";
    mat.pbrMetallicRoughness.baseColorFactor = {1.0, 1.0, 1.0, 1.0};
    mat.pbrMetallicRoughness.metallicFactor = 0.05;
    mat.pbrMetallicRoughness.roughnessFactor = 0.75;
    model.materials.push_back(mat);

    tinygltf::Primitive prim;
    prim.indices = 0;
    prim.attributes["POSITION"] = 1;
    prim.attributes["NORMAL"] = 2;
    prim.attributes["COLOR_0"] = 3;
    prim.material = 0;
    prim.mode = TINYGLTF_MODE_TRIANGLES;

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

    struct ActiveView {
        CanonicalCamera cam;
        const HullViewInput* input = nullptr;
    };

    std::vector<ActiveView> active_views;
    for (const auto& v : views) {
        CanonicalCamera cam;
        if (get_canonical_camera(v.view_name, cam)) {
            active_views.push_back(ActiveView{cam, &v});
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

    // 5. Camera Texture / Vertex Color Projection from real views
    mesh.colors.assign(n_verts, Eigen::Vector3f(0.65f, 0.65f, 0.65f));
    Eigen::Vector3f global_color_sum = Eigen::Vector3f::Zero();
    size_t colored_count = 0;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(n_verts); ++i) {
        const Eigen::Vector3f& p = mesh.vertices[i];
        const Eigen::Vector3f& n = mesh.normals[i];

        Eigen::Vector3f c_accum = Eigen::Vector3f::Zero();
        float w_accum = 0.0f;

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
            const float px = (u_ndc * 0.5f + 0.5f) * static_cast<float>(av.input->aligned_bgr.cols - 1);
            const float py = (0.5f - v_ndc * 0.5f) * static_cast<float>(av.input->aligned_bgr.rows - 1);

            if (!av.input->alpha_mask.empty()) {
                const int mx = std::clamp(static_cast<int>(std::round(px)), 0, av.input->alpha_mask.cols - 1);
                const int my = std::clamp(static_cast<int>(std::round(py)), 0, av.input->alpha_mask.rows - 1);
                if (av.input->alpha_mask.at<uchar>(my, mx) <= 127) {
                    continue;
                }
            }

            const float w = cos_inc * cos_inc;
            c_accum += w * sample_bgr_as_rgb01(av.input->aligned_bgr, px, py);
            w_accum += w;
        }

        if (w_accum > 1e-6f) {
            mesh.colors[i] = c_accum / w_accum;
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
        {"glb_path", result.glb_path},
        {"obj_path", result.obj_path},
        {"error", result.error}
    };
}

}  // namespace core3d
