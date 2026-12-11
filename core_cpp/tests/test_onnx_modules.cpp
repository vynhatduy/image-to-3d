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

TEST(BgRemoverTest, LargestConnectedComponentRemovesTextLabelsAndWatermarks) {
    // Plain light background with a central object + bold black text label at bottom + corner watermark
    cv::Mat input = make_object_on_plain_bg(512, 512, cv::Point(256, 210), 95, cv::Scalar(160, 200, 175));
    cv::putText(input, "Front (0 deg)", cv::Point(130, 475), cv::FONT_HERSHEY_SIMPLEX, 1.1, cv::Scalar(10, 10, 10), 3);
    // Corner watermark blob
    cv::circle(input, cv::Point(470, 470), 12, cv::Scalar(60, 60, 60), cv::FILLED);

    core3d::BgRemoveConfig cfg;
    cfg.model_path = "/nonexistent/u2netp.onnx";
    cfg.output_size = 512;
    cfg.allow_fallback = true;

    auto res = core3d::remove_background_and_align(input, cfg);
    ASSERT_TRUE(res.success);

    // Original bbox must tightly wrap ONLY the circular object (~y in [115..305]), NOT the text at y=475
    EXPECT_LT(res.original_bbox.y + res.original_bbox.height, 360);
    EXPECT_GT(res.original_bbox.height, 140);

    // Aligned foreground must be tightly centered at (256, 256)
    std::vector<cv::Point> pts;
    cv::findNonZero(res.alpha_mask, pts);
    ASSERT_FALSE(pts.empty());
    cv::Rect aligned_bb = cv::boundingRect(pts);
    const float cx = aligned_bb.x + 0.5f * aligned_bb.width;
    const float cy = aligned_bb.y + 0.5f * aligned_bb.height;
    EXPECT_NEAR(cx, 256.0f, 3.0f);
    EXPECT_NEAR(cy, 256.0f, 3.0f);
    // Object is circular -> aspect ratio ~ 1.0 (would be distorted if text was kept)
    EXPECT_NEAR(static_cast<float>(aligned_bb.width) / static_cast<float>(aligned_bb.height), 1.0f, 0.08f);
}

TEST(BgRemoverTest, AlignMultiviewProportionsSynchronizesHorizontalYHeight) {
    // Front view: wide rectangle (240x160); Right view: narrow tall rectangle (120x200)
    cv::Mat front_img(400, 400, CV_8UC3, cv::Scalar(240, 240, 240));
    cv::rectangle(front_img, cv::Rect(80, 120, 240, 160), cv::Scalar(80, 160, 120), cv::FILLED);

    cv::Mat right_img(400, 400, CV_8UC3, cv::Scalar(240, 240, 240));
    cv::rectangle(right_img, cv::Rect(140, 100, 120, 200), cv::Scalar(80, 160, 120), cv::FILLED);

    core3d::BgRemoveConfig cfg;
    cfg.output_size = 512;
    auto r_front = core3d::remove_background_and_align(front_img, cfg);
    auto r_right = core3d::remove_background_and_align(right_img, cfg);
    ASSERT_TRUE(r_front.success && r_right.success);

    std::vector<std::string> names = {"front", "right"};
    std::vector<cv::Mat> bgrs = {r_front.aligned_bgr, r_right.aligned_bgr};
    std::vector<cv::Mat> masks = {r_front.alpha_mask, r_right.alpha_mask};

    core3d::align_multiview_proportions(names, bgrs, masks, cfg.bbox_padding_ratio);

    std::vector<cv::Point> pts_f, pts_r;
    cv::findNonZero(masks[0], pts_f);
    cv::findNonZero(masks[1], pts_r);
    cv::Rect bb_f = cv::boundingRect(pts_f);
    cv::Rect bb_r = cv::boundingRect(pts_r);

    // Y-heights must be synchronized across horizontal views within 2px
    EXPECT_NEAR(bb_f.height, bb_r.height, 2);
    // Vertical centers must match canvas center (256)
    EXPECT_NEAR(bb_f.y + 0.5f * bb_f.height, 256.0f, 2.0f);
    EXPECT_NEAR(bb_r.y + 0.5f * bb_r.height, 256.0f, 2.0f);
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
