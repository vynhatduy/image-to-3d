#include "bg_remover.hpp"
#include "depth_estimator.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdlib>
#include <vector>

namespace {

// Create an image with uniform light-gray background and an off-center colored object
cv::Mat make_object_on_plain_bg(int w, int h, cv::Point center, int radius, cv::Scalar obj_color) {
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(235, 235, 235));
    cv::circle(img, center, radius, obj_color, cv::FILLED);
    // Add subtle shading gradient on object
    for (int y = std::max(0, center.y - radius); y < std::min(h, center.y + radius); ++y) {
        for (int x = std::max(0, center.x - radius); x < std::min(w, center.x + radius); ++x) {
            float d = std::hypot(static_cast<float>(x - center.x), static_cast<float>(y - center.y));
            if (d < static_cast<float>(radius)) {
                float factor = 0.65f + 0.35f * std::cos((d / radius) * 1.5707963f);
                auto& px = img.at<cv::Vec3b>(y, x);
                px[0] = static_cast<uchar>(std::clamp(obj_color[0] * factor, 0.0, 255.0));
                px[1] = static_cast<uchar>(std::clamp(obj_color[1] * factor, 0.0, 255.0));
                px[2] = static_cast<uchar>(std::clamp(obj_color[2] * factor, 0.0, 255.0));
            }
        }
    }
    return img;
}

}  // namespace

TEST(OnnxRuntimeConfigTest, SelectsValidExecutionProviderAndReadsOmpThreads) {
    std::string provider = core3d::select_execution_provider();
    EXPECT_TRUE(provider == "CPUExecutionProvider" || provider == "CUDAExecutionProvider")
        << "Unexpected provider: " << provider;

    int threads = core3d::resolve_omp_threads(4);
    EXPECT_GE(threads, 1);
    EXPECT_LE(threads, 64);
}

TEST(BgRemoverTest, RemovesPlainBackgroundAndCentersBoundingBox) {
    // Off-center object in top-left quadrant of 400x300 image
    cv::Mat input = make_object_on_plain_bg(400, 300, cv::Point(110, 90), 50, cv::Scalar(40, 80, 180));

    core3d::BgRemoveConfig cfg;
    cfg.model_path = "/nonexistent/u2netp.onnx";
    cfg.output_size = 512;
    cfg.allow_fallback = true;

    auto res = core3d::remove_background_and_align(input, cfg);

    ASSERT_TRUE(res.success);
    EXPECT_TRUE(res.runtime_info.used_fallback);
    EXPECT_EQ(res.aligned_bgr.rows, 512);
    EXPECT_EQ(res.aligned_bgr.cols, 512);
    EXPECT_EQ(res.alpha_mask.rows, 512);
    EXPECT_EQ(res.alpha_mask.cols, 512);
    EXPECT_EQ(res.alpha_mask.type(), CV_8UC1);

    // Center pixel should be foreground, corner pixels should be background
    EXPECT_GT(res.alpha_mask.at<uchar>(256, 256), 127);
    EXPECT_EQ(res.alpha_mask.at<uchar>(5, 5), 0);
    EXPECT_EQ(res.alpha_mask.at<uchar>(506, 506), 0);
}

TEST(BgRemoverTest, EqualizeBrightnessAlignsForegroundLuminanceAcrossViews) {
    cv::Mat dark_view = make_object_on_plain_bg(256, 256, cv::Point(128, 128), 70, cv::Scalar(40, 50, 60));
    cv::Mat bright_view = make_object_on_plain_bg(256, 256, cv::Point(128, 128), 70, cv::Scalar(160, 170, 180));

    auto r1 = core3d::remove_background_and_align(dark_view);
    auto r2 = core3d::remove_background_and_align(bright_view);
    ASSERT_TRUE(r1.success && r2.success);

    std::vector<cv::Mat> views = {r1.aligned_bgr, r2.aligned_bgr};
    std::vector<cv::Mat> masks = {r1.alpha_mask, r2.alpha_mask};
    core3d::equalize_view_brightness(views, masks);

    cv::Mat g1, g2;
    cv::cvtColor(views[0], g1, cv::COLOR_BGR2GRAY);
    cv::cvtColor(views[1], g2, cv::COLOR_BGR2GRAY);
    double mean1 = cv::mean(g1, masks[0])[0];
    double mean2 = cv::mean(g2, masks[1])[0];

    EXPECT_NEAR(mean1, mean2, 12.0);
}

TEST(DepthEstimatorTest, EstimatesNormalizedMacroDepthWithFallbackOnCpu) {
    cv::Mat input = make_object_on_plain_bg(320, 320, cv::Point(160, 160), 90, cv::Scalar(60, 100, 180));
    auto bg = core3d::remove_background_and_align(input);
    ASSERT_TRUE(bg.success);

    core3d::DepthConfig cfg;
    cfg.model_path = "/nonexistent/depth_anything_v2_vits.onnx";
    cfg.output_size = 512;
    cfg.allow_fallback = true;

    auto depth = core3d::estimate_macro_depth(bg.aligned_bgr, bg.alpha_mask, cfg);

    ASSERT_TRUE(depth.success);
    EXPECT_TRUE(depth.runtime_info.used_fallback);
    EXPECT_EQ(depth.z_macro.rows, 512);
    EXPECT_EQ(depth.z_macro.cols, 512);
    EXPECT_EQ(depth.z_macro.type(), CV_32FC1);

    // Center of sphere should have higher macro depth (closer) than background corner
    EXPECT_GT(depth.z_macro.at<float>(256, 256), 0.5f);
    EXPECT_NEAR(depth.z_macro.at<float>(5, 5), 0.0f, 1e-4f);
}
