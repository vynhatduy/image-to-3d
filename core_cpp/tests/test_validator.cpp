#include "validator.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// Deterministic rich synthetic image generator with distinct geometric/textured scenes
cv::Mat make_synthetic_scene(int seed, int size = 256) {
    cv::Mat img(size, size, CV_8UC3, cv::Scalar(20, 25, 30));
    cv::RNG rng(static_cast<uint64_t>(seed) * 1337ULL + 42ULL);

    // Distinct background gradient per seed
    const double angle = static_cast<double>(seed % 6) * 0.55;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            double v = 0.5 + 0.5 * std::sin((x * std::cos(angle) + y * std::sin(angle)) * 0.04 + seed);
            int b = static_cast<int>(30 + 90 * v);
            int g = static_cast<int>(30 + 90 * (1.0 - v));
            int r = static_cast<int>(40 + 80 * ((seed % 3 == 0) ? v : (1.0 - v)));
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(
                static_cast<uchar>(b),
                static_cast<uchar>(g),
                static_cast<uchar>(r)
            );
        }
    }

    // Add distinct high-contrast shapes/corners for strong ORB keypoints
    for (int i = 0; i < 35; ++i) {
        int x1 = rng.uniform(16, size - 48);
        int y1 = rng.uniform(16, size - 48);
        int w = rng.uniform(14, 42);
        int h = rng.uniform(14, 42);
        cv::Scalar color(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255));
        if (i % 3 == 0) {
            cv::rectangle(img, cv::Rect(x1, y1, w, h), color, cv::FILLED);
            cv::rectangle(img, cv::Rect(x1, y1, w, h), cv::Scalar(255, 255, 255), 1);
        } else if (i % 3 == 1) {
            cv::Point pts[3] = {
                {x1, y1},
                {x1 + w, y1 + h / 2},
                {x1 + w / 3, y1 + h}
            };
            cv::fillConvexPoly(img, pts, 3, color);
        } else {
            cv::circle(img, cv::Point(x1 + w / 2, y1 + h / 2), std::max(5, w / 3), color, cv::FILLED);
            cv::line(img, cv::Point(x1, y1), cv::Point(x1 + w, y1 + h), cv::Scalar(10, 10, 10), 2);
        }
    }
    return img;
}

}  // namespace

TEST(ValidatorPHashTest, IdenticalImagesHaveZeroHammingDistance) {
    cv::Mat img = make_synthetic_scene(1);
    uint64_t h1 = core3d::compute_phash64(img);
    uint64_t h2 = core3d::compute_phash64(img.clone());

    EXPECT_NE(h1, 0ULL);
    EXPECT_EQ(core3d::hamming_distance(h1, h2), 0);
}

TEST(ValidatorPHashTest, SlightlyCroppedOrBlurredImageWithinThreshold) {
    cv::Mat img = make_synthetic_scene(2);
    // Slight ~1.5% border crop + mild Gaussian blur (simulating near-duplicate / re-saved crop)
    cv::Rect roi(2, 2, img.cols - 4, img.rows - 4);
    cv::Mat cropped;
    cv::resize(img(roi), cropped, img.size(), 0, 0, cv::INTER_LINEAR);
    cv::GaussianBlur(cropped, cropped, cv::Size(3, 3), 0.5);

    uint64_t h1 = core3d::compute_phash64(img);
    uint64_t h2 = core3d::compute_phash64(cropped);
    int dist = core3d::hamming_distance(h1, h2);

    EXPECT_GE(dist, 0);
    EXPECT_LE(dist, 6);
}

TEST(ValidatorPHashTest, DistinctScenesExceedThreshold) {
    cv::Mat img1 = make_synthetic_scene(10);
    cv::Mat img2 = make_synthetic_scene(99);

    uint64_t h1 = core3d::compute_phash64(img1);
    uint64_t h2 = core3d::compute_phash64(img2);
    int dist = core3d::hamming_distance(h1, h2);

    EXPECT_GT(dist, 6);
}

TEST(ValidatorOrbTest, RotatedOrTranslatedSameViewpointHasHighMatchRatio) {
    cv::Mat img = make_synthetic_scene(7, 320);

    // Apply a 25-degree rotation around center (changes pHash significantly,
    // while ORB invariant features still strongly match same viewpoint)
    cv::Point2f center(img.cols / 2.0f, img.rows / 2.0f);
    cv::Mat rot = cv::getRotationMatrix2D(center, 25.0, 0.95);
    cv::Mat rotated;
    cv::warpAffine(img, rotated, rot, img.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);

    double ratio = core3d::compute_orb_match_ratio(img, rotated);
    EXPECT_GT(ratio, 0.35);
}

TEST(ValidatorOrbTest, DistinctViewpointsHaveLowMatchRatio) {
    cv::Mat img1 = make_synthetic_scene(11, 320);
    cv::Mat img2 = make_synthetic_scene(57, 320);

    double ratio = core3d::compute_orb_match_ratio(img1, img2);
    EXPECT_GE(ratio, 0.0);
    EXPECT_LE(ratio, 0.35);
}

TEST(ValidatorPipelineTest, CompleteCanonicalFiveViewsPassWithoutDuplicates) {
    std::vector<core3d::ViewInput> inputs = {
        {"front", "", make_synthetic_scene(101, 256)},
        {"right", "", make_synthetic_scene(202, 256)},
        {"back",  "", make_synthetic_scene(303, 256)},
        {"left",  "", make_synthetic_scene(404, 256)},
        {"top",   "", make_synthetic_scene(505, 256)},
    };

    auto res = core3d::validate_views(inputs);

    EXPECT_TRUE(res.passed);
    EXPECT_FALSE(res.has_duplicates);
    EXPECT_TRUE(res.missing_core_views.empty());
    EXPECT_TRUE(res.duplicate_pairs.empty());
    EXPECT_EQ(res.accepted_views.size(), 5U);
}

TEST(ValidatorPipelineTest, DetectsMissingCoreViewsAccurately) {
    std::vector<core3d::ViewInput> inputs = {
        {"front", "", make_synthetic_scene(101, 256)},
        {"right", "", make_synthetic_scene(202, 256)},
        {"left",  "", make_synthetic_scene(404, 256)},
    };

    auto res = core3d::validate_views(inputs);

    EXPECT_FALSE(res.passed);
    EXPECT_FALSE(res.has_duplicates);
    ASSERT_EQ(res.missing_core_views.size(), 2U);
    EXPECT_NE(std::find(res.missing_core_views.begin(), res.missing_core_views.end(), "back"),
              res.missing_core_views.end());
    EXPECT_NE(std::find(res.missing_core_views.begin(), res.missing_core_views.end(), "top"),
              res.missing_core_views.end());
}

TEST(ValidatorPipelineTest, DetectsBothPHashAndOrbDuplicates) {
    cv::Mat front_img = make_synthetic_scene(101, 320);
    cv::Mat right_img = make_synthetic_scene(202, 320);

    // Tier 1 duplicate of front
    cv::Mat front_dup = front_img.clone();

    // Tier 2 duplicate of right (rotated 25 deg so pHash differs > 6, ORB matches > 0.35)
    cv::Point2f center(right_img.cols / 2.0f, right_img.rows / 2.0f);
    cv::Mat rot = cv::getRotationMatrix2D(center, 25.0, 0.95);
    cv::Mat right_rot;
    cv::warpAffine(right_img, right_rot, rot, right_img.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);

    std::vector<core3d::ViewInput> inputs = {
        {"front", "", front_img},
        {"back",  "", front_dup},
        {"right", "", right_img},
        {"left",  "", right_rot},
        {"top",   "", make_synthetic_scene(505, 320)},
    };

    auto res = core3d::validate_views(inputs);

    EXPECT_FALSE(res.passed);
    EXPECT_TRUE(res.has_duplicates);
    EXPECT_GE(res.duplicate_pairs.size(), 2U);

    bool found_phash = false;
    bool found_orb = false;
    for (const auto& pair : res.duplicate_pairs) {
        if (pair.tier == "PHASH") found_phash = true;
        if (pair.tier == "ORB") found_orb = true;
    }
    EXPECT_TRUE(found_phash);
    EXPECT_TRUE(found_orb);

    auto j = core3d::to_json(res);
    EXPECT_TRUE(j.contains("passed"));
    EXPECT_TRUE(j.contains("duplicate_pairs"));
    EXPECT_TRUE(j.contains("missing_core_views"));
}
