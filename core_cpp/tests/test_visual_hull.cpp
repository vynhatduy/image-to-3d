#include "visual_hull.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <string>
#include <vector>

namespace {

// Render an exact orthographic silhouette of an axis-aligned box [-hx, hx] x [-hy, hy] x [-hz, hz]
cv::Mat render_box_silhouette(const std::string& view_name, float hx, float hy, float hz, int sz = 256) {
    core3d::CanonicalCamera cam;
    EXPECT_TRUE(core3d::get_canonical_camera(view_name, cam));

    cv::Mat mask = cv::Mat::zeros(sz, sz, CV_8UC1);
    // Project the 8 box corners to get exact screen-space bounding rectangle
    float u_min = 1e9f, u_max = -1e9f, v_min = 1e9f, v_max = -1e9f;
    for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
            for (int sz_sign : {-1, 1}) {
                Eigen::Vector3f p(sx * hx, sy * hy, sz_sign * hz);
                float u = p.dot(cam.right);
                float v = p.dot(cam.up);
                u_min = std::min(u_min, u);
                u_max = std::max(u_max, u);
                v_min = std::min(v_min, v);
                v_max = std::max(v_max, v);
            }
        }
    }

    for (int py = 0; py < sz; ++py) {
        float v_ndc = 1.0f - 2.0f * (static_cast<float>(py) / static_cast<float>(sz - 1));
        for (int px = 0; px < sz; ++px) {
            float u_ndc = 2.0f * (static_cast<float>(px) / static_cast<float>(sz - 1)) - 1.0f;
            if (u_ndc >= u_min && u_ndc <= u_max && v_ndc >= v_min && v_ndc <= v_max) {
                mask.at<uchar>(py, px) = 255;
            }
        }
    }
    return mask;
}

// Render an orthographic silhouette of a sphere of radius R centered at origin
cv::Mat render_sphere_silhouette(float radius, int sz = 256) {
    cv::Mat mask = cv::Mat::zeros(sz, sz, CV_8UC1);
    for (int py = 0; py < sz; ++py) {
        float v_ndc = 1.0f - 2.0f * (static_cast<float>(py) / static_cast<float>(sz - 1));
        for (int px = 0; px < sz; ++px) {
            float u_ndc = 2.0f * (static_cast<float>(px) / static_cast<float>(sz - 1)) - 1.0f;
            if (u_ndc * u_ndc + v_ndc * v_ndc <= radius * radius) {
                mask.at<uchar>(py, px) = 255;
            }
        }
    }
    return mask;
}

}  // namespace

TEST(VisualHullTest, LocksExactBoxXYZProportionsFromCanonicalFiveViews) {
    // Ground-truth box: X = 1.20 (hx=0.60), Y = 0.80 (hy=0.40), Z = 0.50 (hz=0.25)
    constexpr float hx = 0.60f;
    constexpr float hy = 0.40f;
    constexpr float hz = 0.25f;

    std::vector<core3d::HullViewInput> views;
    for (const auto& name : {"front", "right", "back", "left", "top"}) {
        core3d::HullViewInput v;
        v.view_name = name;
        v.alpha_mask = render_box_silhouette(name, hx, hy, hz, 256);
        views.push_back(std::move(v));
    }

    core3d::VisualHullConfig cfg;
    cfg.grid_resolution = 64;

    auto vol = core3d::build_visual_hull(views, cfg);

    ASSERT_TRUE(vol.success);
    EXPECT_FALSE(vol.cancelled);
    EXPECT_EQ(vol.resolution, 64);
    EXPECT_GT(vol.occupied_voxels, 1000U);

    // Verify locked (X, Y, Z) dimensions within ~2 voxels tolerance
    const float tol = 2.5f * vol.voxel_size;
    EXPECT_NEAR(vol.extents.x(), 2.0f * hx, tol);
    EXPECT_NEAR(vol.extents.y(), 2.0f * hy, tol);
    EXPECT_NEAR(vol.extents.z(), 2.0f * hz, tol);

    // Proportions X > Y > Z must be strictly preserved
    EXPECT_GT(vol.extents.x(), vol.extents.y());
    EXPECT_GT(vol.extents.y(), vol.extents.z());
}

TEST(VisualHullTest, ReconstructsSymmetricSphereAndValidSdf) {
    constexpr float radius = 0.65f;
    cv::Mat sphere_mask = render_sphere_silhouette(radius, 256);

    std::vector<core3d::HullViewInput> views;
    for (const auto& name : {"front", "right", "back", "left", "top"}) {
        core3d::HullViewInput v;
        v.view_name = name;
        v.alpha_mask = sphere_mask;
        views.push_back(std::move(v));
    }

    core3d::VisualHullConfig cfg;
    cfg.grid_resolution = 64;

    auto vol = core3d::build_visual_hull(views, cfg);

    ASSERT_TRUE(vol.success);
    const float tol = 2.5f * vol.voxel_size;
    EXPECT_NEAR(vol.extents.x(), 2.0f * radius, tol);
    EXPECT_NEAR(vol.extents.y(), 2.0f * radius, tol);
    EXPECT_NEAR(vol.extents.z(), 2.0f * radius, tol);

    // Center voxel should be inside (SDF < 0); corner voxel should be outside (SDF > 0)
    const int c = vol.resolution / 2;
    EXPECT_EQ(vol.occupancy[vol.index(c, c, c)], 1);
    EXPECT_LT(vol.sdf[vol.index(c, c, c)], 0.0f);
    EXPECT_EQ(vol.occupancy[vol.index(0, 0, 0)], 0);
    EXPECT_GT(vol.sdf[vol.index(0, 0, 0)], 0.0f);
}

TEST(VisualHullTest, SupportsCancellationFlagSafely) {
    cv::Mat sphere_mask = render_sphere_silhouette(0.6f, 128);
    core3d::HullViewInput v;
    v.view_name = "front";
    v.alpha_mask = sphere_mask;

    std::atomic<bool> cancel{true};
    auto vol = core3d::build_visual_hull({v}, core3d::VisualHullConfig{}, nullptr, &cancel);

    EXPECT_TRUE(vol.cancelled);
    EXPECT_FALSE(vol.success);
}
