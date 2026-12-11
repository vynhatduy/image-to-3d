#include "mesh_fusion.hpp"
#include "depth_estimator.hpp"
#include "tri_pass_grid.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<core3d::HullViewInput> make_five_sphere_views(int sz = 128) {
    cv::Mat bgr(sz, sz, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat mask = cv::Mat::zeros(sz, sz, CV_8UC1);
    const int r = static_cast<int>(sz * 0.34f);
    cv::circle(mask, cv::Point(sz / 2, sz / 2), r, cv::Scalar(255), cv::FILLED);

    std::vector<std::pair<std::string, cv::Scalar>> view_colors = {
        {"front", cv::Scalar(200, 80, 60)},
        {"right", cv::Scalar(60, 200, 80)},
        {"back",  cv::Scalar(80, 60, 200)},
        {"left",  cv::Scalar(200, 200, 60)},
        {"top",   cv::Scalar(60, 200, 200)},
    };

    std::vector<core3d::HullViewInput> views;
    for (const auto& [name, col] : view_colors) {
        cv::Mat img(sz, sz, CV_8UC3, cv::Scalar(0, 0, 0));
        cv::circle(img, cv::Point(sz / 2, sz / 2), r, col, cv::FILLED);

        core3d::DepthConfig dcfg;
        dcfg.output_size = sz;
        auto depth = core3d::estimate_macro_depth(img, mask, dcfg);

        core3d::TriPassConfig tcfg;
        tcfg.grid_size = sz;
        auto tp = core3d::run_tri_pass_grid(img, name, tcfg);

        core3d::HullViewInput v;
        v.view_name = name;
        v.aligned_bgr = img;
        v.alpha_mask = mask.clone();
        v.z_macro = depth.z_macro;
        v.z_micro = tp.z_micro;
        views.push_back(std::move(v));
    }
    return views;
}

}  // namespace

TEST(MeshFusionTest, SelectiveLaplacianSmoothingLocksObservedVertices) {
    // Simple 4-vertex fan with 1 central unlocked vertex and 3 locked boundary vertices
    core3d::MeshData mesh;
    mesh.vertices = {
        {0.0f, 1.0f, 0.0f},   // unlocked center displaced upward
        {1.0f, 0.0f, 0.0f},   // locked
        {-0.5f, 0.0f, 0.86f}, // locked
        {-0.5f, 0.0f, -0.86f} // locked
    };
    mesh.indices = {0, 1, 2, 0, 2, 3, 0, 3, 1};
    mesh.observed_lock = {0, 1, 1, 1};

    auto before_locked_1 = mesh.vertices[1];
    auto before_locked_2 = mesh.vertices[2];
    auto before_locked_3 = mesh.vertices[3];
    float before_center_y = mesh.vertices[0].y();

    core3d::apply_selective_laplacian_smoothing(mesh, 5, 0.5f);

    // Locked vertices MUST NOT move at all
    EXPECT_EQ(mesh.vertices[1], before_locked_1);
    EXPECT_EQ(mesh.vertices[2], before_locked_2);
    EXPECT_EQ(mesh.vertices[3], before_locked_3);

    // Unlocked center vertex MUST move smoothly toward neighbor average (y -> 0)
    EXPECT_LT(mesh.vertices[0].y(), before_center_y - 0.5f);
}

TEST(MeshFusionTest, FusesVolumeAndExportsValidGlbAndObjFiles) {
    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / "core3d_mesh_fusion_test";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    auto views = make_five_sphere_views(128);
    core3d::VisualHullConfig hcfg;
    hcfg.grid_resolution = 40;
    auto hull = core3d::build_visual_hull(views, hcfg);
    ASSERT_TRUE(hull.success);

    core3d::MeshFusionConfig fcfg;
    fcfg.output_glb_path = (tmp_dir / "model.glb").string();
    fcfg.output_obj_path = (tmp_dir / "model.obj").string();

    auto res = core3d::fuse_and_export_mesh(hull, views, fcfg);

    ASSERT_TRUE(res.success) << res.error;
    EXPECT_FALSE(res.cancelled);
    EXPECT_GT(res.vertex_count, 100U);
    EXPECT_GT(res.triangle_count, 100U);
    EXPECT_EQ(res.mesh.vertices.size(), res.vertex_count);
    EXPECT_EQ(res.mesh.normals.size(), res.vertex_count);
    EXPECT_EQ(res.mesh.colors.size(), res.vertex_count);
    EXPECT_EQ(res.mesh.indices.size(), res.triangle_count * 3U);

    // Both observed (locked) and unobserved (bottom missing view -> smoothed) vertices must exist
    EXPECT_GT(res.locked_vertex_count, 0U);
    EXPECT_GT(res.smoothed_vertex_count, 0U);

    // Texture atlas must be generated with valid PNG header and matching UV array
    EXPECT_TRUE(res.has_texture_atlas);
    EXPECT_EQ(res.texture_width, fcfg.atlas_tile_size * 3);
    EXPECT_EQ(res.texture_height, fcfg.atlas_tile_size * 2);
    EXPECT_EQ(res.mesh.uvs.size(), res.vertex_count);
    ASSERT_GT(res.mesh.texture_png_bytes.size(), 64U);
    EXPECT_EQ(res.mesh.texture_png_bytes[0], 0x89U);
    EXPECT_EQ(res.mesh.texture_png_bytes[1], 'P');
    EXPECT_EQ(res.mesh.texture_png_bytes[2], 'N');
    EXPECT_EQ(res.mesh.texture_png_bytes[3], 'G');

    // Verify .glb binary header (magic = "glTF", version = 2) and embedded PNG texture metadata
    ASSERT_TRUE(fs::exists(fcfg.output_glb_path));
    EXPECT_GT(fs::file_size(fcfg.output_glb_path), 1024U);
    {
        std::ifstream ifs(fcfg.output_glb_path, std::ios::binary);
        uint32_t magic = 0, version = 0, length = 0;
        ifs.read(reinterpret_cast<char*>(&magic), 4);
        ifs.read(reinterpret_cast<char*>(&version), 4);
        ifs.read(reinterpret_cast<char*>(&length), 4);
        EXPECT_EQ(magic, 0x46546C67U);  // "glTF"
        EXPECT_EQ(version, 2U);
        EXPECT_EQ(length, fs::file_size(fcfg.output_glb_path));

        uint32_t json_len = 0, json_type = 0;
        ifs.read(reinterpret_cast<char*>(&json_len), 4);
        ifs.read(reinterpret_cast<char*>(&json_type), 4);
        EXPECT_EQ(json_type, 0x4E4F534AU);  // "JSON"
        std::string json_str(json_len, '\0');
        ifs.read(json_str.data(), json_len);
        EXPECT_NE(json_str.find("TEXCOORD_0"), std::string::npos);
        EXPECT_NE(json_str.find("baseColorTexture"), std::string::npos);
        EXPECT_NE(json_str.find("image/png"), std::string::npos);
    }

    // Verify .obj file exists and contains vertex + face entries
    ASSERT_TRUE(fs::exists(fcfg.output_obj_path));
    EXPECT_GT(fs::file_size(fcfg.output_obj_path), 512U);
    {
        std::ifstream ofs(fcfg.output_obj_path);
        std::string line;
        bool has_v = false, has_f = false;
        while (std::getline(ofs, line)) {
            if (line.rfind("v ", 0) == 0) has_v = true;
            if (line.rfind("f ", 0) == 0) has_f = true;
        }
        EXPECT_TRUE(has_v);
        EXPECT_TRUE(has_f);
    }

    auto j = core3d::to_json(res);
    EXPECT_TRUE(j.contains("vertex_count"));
    EXPECT_TRUE(j.contains("triangle_count"));
    EXPECT_TRUE(j.contains("glb_path"));

    fs::remove_all(tmp_dir);
}
