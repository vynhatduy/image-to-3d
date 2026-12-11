#include "tri_pass_grid.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace {

cv::Mat make_shaded_object_image(int width, int height) {
    cv::Mat img(height, width, CV_8UC3, cv::Scalar(15, 18, 22));
    // Draw a shaded bright sphere-like bump (convex) and a dark pit (concave)
    // plus colored texture bands so RGB Sobel, Negative High-pass, and Gray all have non-zero signal
    const float cx1 = width * 0.35f;
    const float cy1 = height * 0.50f;
    const float cx2 = width * 0.68f;
    const float cy2 = height * 0.50f;
    const float radius = std::min(width, height) * 0.22f;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float base = 110.0f;
            float d1 = std::hypot(x - cx1, y - cy1);
            float d2 = std::hypot(x - cx2, y - cy2);

            float bump = (d1 < radius) ? (120.0f * std::cos((d1 / radius) * 1.5707963f)) : 0.0f;
            float pit  = (d2 < radius) ? (-95.0f * std::cos((d2 / radius) * 1.5707963f)) : 0.0f;

            float lum = std::clamp(base + bump + pit, 5.0f, 250.0f);
            float r = std::clamp(lum + 20.0f * std::sin(x * 0.08f), 0.0f, 255.0f);
            float g = std::clamp(lum, 0.0f, 255.0f);
            float b = std::clamp(lum + 20.0f * std::cos(y * 0.08f), 0.0f, 255.0f);

            img.at<cv::Vec3b>(y, x) = cv::Vec3b(
                static_cast<uchar>(b),
                static_cast<uchar>(g),
                static_cast<uchar>(r)
            );
        }
    }
    return img;
}

}  // namespace

TEST(TriPassGridTest, NormalizesArbitraryResolutionTo512x512) {
    cv::Mat input = make_shaded_object_image(800, 600);
    core3d::TriPassConfig cfg;
    cfg.grid_size = 512;

    auto res = core3d::run_tri_pass_grid(input, "front", cfg);

    ASSERT_TRUE(res.success);
    EXPECT_FALSE(res.cancelled);
    EXPECT_EQ(res.grid_width, 512);
    EXPECT_EQ(res.grid_height, 512);

    EXPECT_EQ(res.z_rgb.rows, 512);
    EXPECT_EQ(res.z_rgb.cols, 512);
    EXPECT_EQ(res.z_rgb.type(), CV_32FC1);

    EXPECT_EQ(res.d_neg_abs.rows, 512);
    EXPECT_EQ(res.d_neg_abs.cols, 512);
    EXPECT_EQ(res.d_neg_abs.type(), CV_32FC1);

    EXPECT_EQ(res.z_gray.rows, 512);
    EXPECT_EQ(res.z_gray.cols, 512);
    EXPECT_EQ(res.z_gray.type(), CV_32FC1);

    EXPECT_EQ(res.z_micro.rows, 512);
    EXPECT_EQ(res.z_micro.cols, 512);
    EXPECT_EQ(res.z_micro.type(), CV_32FC1);
}

TEST(TriPassGridTest, SignLaplacianPreventsDepthInversionBetweenPeakAndPit) {
    // Smooth convex Gaussian peak at (128, 256) and smooth concave Gaussian pit at (384, 256)
    cv::Mat img(512, 512, CV_8UC3, cv::Scalar(128, 128, 128));
    constexpr float sigma = 10.0f;
    for (int y = 0; y < 512; ++y) {
        for (int x = 0; x < 512; ++x) {
            float dx1 = static_cast<float>(x - 128);
            float dy1 = static_cast<float>(y - 256);
            float dx2 = static_cast<float>(x - 384);
            float dy2 = static_cast<float>(y - 256);
            float peak = 110.0f * std::exp(-(dx1 * dx1 + dy1 * dy1) / (2.0f * sigma * sigma));
            float pit  = -110.0f * std::exp(-(dx2 * dx2 + dy2 * dy2) / (2.0f * sigma * sigma));
            uchar v = static_cast<uchar>(std::clamp(128.0f + peak + pit, 0.0f, 255.0f));
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(v, v, v);
        }
    }

    auto res = core3d::run_tri_pass_grid(img, "peak_pit");
    ASSERT_TRUE(res.success);

    // At the center of a bright peak, Laplacian_gray < 0; at the center of a dark pit, Laplacian_gray > 0
    float sign_peak = res.laplacian_sign.at<float>(256, 128);
    float sign_pit  = res.laplacian_sign.at<float>(256, 384);

    EXPECT_LT(sign_peak, 0.0f);
    EXPECT_GT(sign_pit, 0.0f);
    EXPECT_LT(sign_peak * sign_pit, 0.0f);

    // signed_d_neg must strictly follow sign(Laplacian_gray) * |D_neg|
    EXPECT_NEAR(
        res.signed_d_neg.at<float>(256, 128),
        sign_peak * res.d_neg_abs.at<float>(256, 128),
        1e-5f
    );
    EXPECT_NEAR(
        res.signed_d_neg.at<float>(256, 384),
        sign_pit * res.d_neg_abs.at<float>(256, 384),
        1e-5f
    );
}

TEST(TriPassGridTest, WeightedFusionFormulaMatchesExactSpec) {
    cv::Mat input = make_shaded_object_image(512, 512);
    auto res = core3d::run_tri_pass_grid(input, "front");
    ASSERT_TRUE(res.success);

    // Verify Z_micro = 0.55 * Z_gray + 0.30 * Z_rgb + 0.15 * sign(Laplacian_gray) * |D_neg|
    double max_abs_err = 0.0;
    for (int y = 0; y < res.z_micro.rows; y += 4) {
        for (int x = 0; x < res.z_micro.cols; x += 4) {
            float expected = 0.55f * res.z_gray.at<float>(y, x)
                           + 0.30f * res.z_rgb.at<float>(y, x)
                           + 0.15f * res.laplacian_sign.at<float>(y, x) * res.d_neg_abs.at<float>(y, x);
            float actual = res.z_micro.at<float>(y, x);
            max_abs_err = std::max(max_abs_err, static_cast<double>(std::abs(expected - actual)));
        }
    }
    EXPECT_LT(max_abs_err, 1e-5);
}

TEST(TriPassGridTest, WritesIntermediateDebugImagesAndEmitsProgressStages) {
    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / "core3d_tripass_test_intermediate";
    fs::remove_all(tmp_dir);

    cv::Mat input = make_shaded_object_image(400, 300);
    core3d::TriPassConfig cfg;
    cfg.intermediate_dir = tmp_dir.string();

    std::vector<std::string> stages;
    auto cb = [&stages](const std::string& stage, int /*progress*/, const std::string& /*msg*/) {
        stages.push_back(stage);
    };

    auto res = core3d::run_tri_pass_grid(input, "front", cfg, cb);
    ASSERT_TRUE(res.success);
    EXPECT_EQ(res.intermediate_files.size(), 4U);

    for (const auto& path : res.intermediate_files) {
        EXPECT_TRUE(fs::exists(path)) << "Missing intermediate file: " << path;
        cv::Mat loaded = cv::imread(path, cv::IMREAD_UNCHANGED);
        EXPECT_FALSE(loaded.empty());
        EXPECT_EQ(loaded.rows, 512);
        EXPECT_EQ(loaded.cols, 512);
    }

    // Verify expected progress stages were emitted
    auto has_stage = [&stages](const std::string& s) {
        return std::find(stages.begin(), stages.end(), s) != stages.end();
    };
    EXPECT_TRUE(has_stage("PASS_RGB"));
    EXPECT_TRUE(has_stage("PASS_NEG"));
    EXPECT_TRUE(has_stage("PASS_GRAY"));
    EXPECT_TRUE(has_stage("FUSION"));

    auto j = core3d::to_json(res);
    EXPECT_TRUE(j.contains("success"));
    EXPECT_TRUE(j.contains("intermediate_files"));
    EXPECT_EQ(j["grid_width"], 512);

    fs::remove_all(tmp_dir);
}

TEST(TriPassGridTest, RespectsCancellationFlagSafely) {
    cv::Mat input = make_shaded_object_image(512, 512);
    std::atomic<bool> cancel{true};

    auto res = core3d::run_tri_pass_grid(input, "front", core3d::TriPassConfig{}, nullptr, &cancel);

    EXPECT_TRUE(res.cancelled);
    EXPECT_FALSE(res.success);
}
