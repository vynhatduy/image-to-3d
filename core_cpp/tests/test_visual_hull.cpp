#include "visual_hull.hpp"

#include <Eigen/Geometry>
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

TEST(VisualHullTest, CanonicalEightViewCameraConventionsAreRightHandedAndConsistent) {
    const std::vector<std::string> all_views = {
        "front", "front_right", "right", "back", "left", "front_left", "top", "bottom"
    };
    const Eigen::Vector3f nose(0.0f, 0.0f, 1.0f);   // +Z
    const Eigen::Vector3f tail(0.0f, 0.0f, -1.0f);  // -Z

    for (const auto& name : all_views) {
        core3d::CanonicalCamera cam;
        ASSERT_TRUE(core3d::get_canonical_camera(name, cam, 60.0f)) << "Missing view: " << name;
        // Orthonormal right-handed basis: right x up == view
        EXPECT_NEAR(cam.right.norm(), 1.0f, 1e-5f);
        EXPECT_NEAR(cam.up.norm(), 1.0f, 1e-5f);
        EXPECT_NEAR(cam.view.norm(), 1.0f, 1e-5f);
        EXPECT_NEAR(cam.right.dot(cam.up), 0.0f, 1e-5f);
        EXPECT_NEAR((cam.right.cross(cam.up) - cam.view).norm(), 0.0f, 1e-5f) << "Not right-handed: " << name;
    }

    core3d::CanonicalCamera cam;
    ASSERT_TRUE(core3d::get_canonical_camera("right", cam));
    EXPECT_GT(nose.dot(cam.right), 0.99f);   // right (90°): nose (+Z) points right (+u)
    EXPECT_LT(tail.dot(cam.right), -0.99f);  // right (90°): tail (-Z) points left (-u)

    ASSERT_TRUE(core3d::get_canonical_camera("left", cam));
    EXPECT_LT(nose.dot(cam.right), -0.99f);  // left (270°): nose (+Z) points left (-u)
    EXPECT_GT(tail.dot(cam.right), 0.99f);   // left (270°): tail (-Z) points right (+u)

    ASSERT_TRUE(core3d::get_canonical_camera("front_right", cam));
    EXPECT_GT(nose.dot(cam.right), 0.65f);
    EXPECT_LT(tail.dot(cam.right), -0.65f);

    ASSERT_TRUE(core3d::get_canonical_camera("front_left", cam));
    EXPECT_LT(nose.dot(cam.right), -0.65f);
    EXPECT_GT(tail.dot(cam.right), 0.65f);

    ASSERT_TRUE(core3d::get_canonical_camera("top", cam, 60.0f));
    EXPECT_NEAR(cam.view.y(), std::sin(60.0f * 3.14159265f / 180.0f), 1e-4f);
    EXPECT_NEAR(cam.view.z(), std::cos(60.0f * 3.14159265f / 180.0f), 1e-4f);
    EXPECT_GT(tail.dot(cam.up), 0.8f);   // tail (-Z) projects toward top (+v)
    EXPECT_LT(nose.dot(cam.up), -0.8f);  // nose (+Z) projects toward bottom (-v)

    ASSERT_TRUE(core3d::get_canonical_camera("bottom", cam));
    EXPECT_GT(nose.dot(cam.up), 0.99f);   // bottom (-90°): nose (+Z) points UP (+v)
    EXPECT_LT(tail.dot(cam.up), -0.99f);  // bottom (-90°): tail (-Z) points DOWN (-v)
}

TEST(VisualHullTest, ReconstructsAsymmetricLShapeAcrossAllEightViewsWithoutAxisFlip) {
    // Asymmetric 3D L/Z-shape object:
    //   Torso: x in [-0.20, 0.20], y in [-0.50, 0.50], z in [-0.15, 0.15]
    //   Upper front nose (+Z): x in [-0.15, 0.15], y in [ 0.15, 0.45], z in [ 0.15, 0.55]
    //   Lower back tail  (-Z): x in [-0.12, 0.12], y in [-0.45,-0.15], z in [-0.60,-0.15]
    auto inside_shape = [](const Eigen::Vector3f& p) -> bool {
        const bool torso = (std::abs(p.x()) <= 0.20f && std::abs(p.y()) <= 0.50f && std::abs(p.z()) <= 0.15f);
        const bool nose  = (std::abs(p.x()) <= 0.15f && p.y() >= 0.15f && p.y() <= 0.45f && p.z() >= 0.15f && p.z() <= 0.55f);
        const bool tail  = (std::abs(p.x()) <= 0.12f && p.y() >= -0.45f && p.y() <= -0.15f && p.z() >= -0.60f && p.z() <= -0.15f);
        return torso || nose || tail;
    };

    const int sz = 192;
    const float top_elev = 60.0f;
    const std::vector<std::string> view_names = {
        "front", "front_right", "right", "back", "left", "front_left", "top", "bottom"
    };

    // Ray-march orthographic silhouette for each of the 8 views
    std::vector<core3d::HullViewInput> views;
    for (const auto& name : view_names) {
        core3d::CanonicalCamera cam;
        ASSERT_TRUE(core3d::get_canonical_camera(name, cam, top_elev));

        cv::Mat mask = cv::Mat::zeros(sz, sz, CV_8UC1);
        for (int py = 0; py < sz; ++py) {
            const float v_ndc = 1.0f - 2.0f * (static_cast<float>(py) / static_cast<float>(sz - 1));
            for (int px = 0; px < sz; ++px) {
                const float u_ndc = 2.0f * (static_cast<float>(px) / static_cast<float>(sz - 1)) - 1.0f;
                const Eigen::Vector3f base = u_ndc * cam.right + v_ndc * cam.up;
                bool hit = false;
                for (int s = -64; s <= 64; ++s) {
                    const float t = static_cast<float>(s) / 64.0f;
                    if (inside_shape(base + t * cam.view)) {
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    mask.at<uchar>(py, px) = 255;
                }
            }
        }

        core3d::HullViewInput hv;
        hv.view_name = name;
        hv.alpha_mask = std::move(mask);
        views.push_back(std::move(hv));
    }

    core3d::VisualHullConfig cfg;
    cfg.grid_resolution = 64;
    cfg.top_elevation_deg = top_elev;

    auto vol = core3d::build_visual_hull(views, cfg);
    ASSERT_TRUE(vol.success);
    EXPECT_GT(vol.occupied_voxels, 500U);

    auto world_to_occ = [&](float wx, float wy, float wz) -> uint8_t {
        const int gx = std::clamp(static_cast<int>(std::floor((wx + vol.bounds_half_extent) / vol.voxel_size)), 0, vol.resolution - 1);
        const int gy = std::clamp(static_cast<int>(std::floor((wy + vol.bounds_half_extent) / vol.voxel_size)), 0, vol.resolution - 1);
        const int gz = std::clamp(static_cast<int>(std::floor((wz + vol.bounds_half_extent) / vol.voxel_size)), 0, vol.resolution - 1);
        return vol.occupancy[vol.index(gx, gy, gz)];
    };

    // Torso, forward upper nose (+Z, +Y), and backward lower tail (-Z, -Y) MUST be preserved!
    EXPECT_EQ(world_to_occ(0.0f,  0.0f,  0.0f), 1) << "Torso center was carved!";
    EXPECT_EQ(world_to_occ(0.0f,  0.30f, 0.42f), 1) << "Forward nose (+Z) was carved or flipped!";
    EXPECT_EQ(world_to_occ(0.0f, -0.30f, -0.45f), 1) << "Backward tail (-Z) was carved or flipped!";

    // Mirror-flipped regions MUST be empty (proves no Z-axis inversion or truncation)
    EXPECT_EQ(world_to_occ(0.0f,  0.30f, -0.45f), 0) << "Upper back region should be empty!";
    EXPECT_EQ(world_to_occ(0.0f, -0.30f,  0.42f), 0) << "Lower front region should be empty!";

    // Verify bounding box extents match ground truth (X=0.40, Y=1.00, Z=1.15)
    const float tol = 3.0f * vol.voxel_size;
    EXPECT_NEAR(vol.extents.x(), 0.40f, tol);
    EXPECT_NEAR(vol.extents.y(), 1.00f, tol);
    EXPECT_NEAR(vol.extents.z(), 1.15f, tol);
}
