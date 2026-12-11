#include "validator.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <unordered_set>

#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace core3d {

namespace {

cv::Mat to_grayscale(const cv::Mat& src) {
    if (src.empty()) {
        return {};
    }
    if (src.channels() == 1) {
        return src;
    }
    cv::Mat gray;
    if (src.channels() == 4) {
        cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    } else {
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    }
    return gray;
}

bool is_cancelled(const std::atomic<bool>* cancel_flag) {
    return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
}

void emit_progress(
    const ProgressCallback& cb,
    const std::string& stage,
    int progress,
    const std::string& message
) {
    if (cb) {
        cb(stage, progress, message);
    }
}

}  // namespace

uint64_t compute_phash64(const cv::Mat& image) {
    if (image.empty()) {
        return 0ULL;
    }

    cv::Mat gray = to_grayscale(image);
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(32, 32), 0.0, 0.0, cv::INTER_AREA);

    cv::Mat float_img;
    resized.convertTo(float_img, CV_32FC1);

    cv::Mat dct_img;
    cv::dct(float_img, dct_img);

    // Collect top-left 8x8 low-frequency AC coefficients (excluding DC at (0,0))
    std::array<float, 63> ac_values{};
    size_t idx = 0;
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            if (r == 0 && c == 0) {
                continue;
            }
            ac_values[idx++] = dct_img.at<float>(r, c);
        }
    }

    auto sorted = ac_values;
    std::nth_element(sorted.begin(), sorted.begin() + 31, sorted.end());
    const float median = sorted[31];

    uint64_t hash = 0ULL;
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            if (r == 0 && c == 0) {
                continue;
            }
            const int bit_pos = r * 8 + c;
            if (dct_img.at<float>(r, c) > median) {
                hash |= (1ULL << bit_pos);
            }
        }
    }
    return hash;
}

int hamming_distance(uint64_t a, uint64_t b) {
    return static_cast<int>(std::popcount(a ^ b));
}

double compute_orb_match_ratio(
    const cv::Mat& img1,
    const cv::Mat& img2,
    int max_features,
    double lowe_ratio
) {
    if (img1.empty() || img2.empty()) {
        return 0.0;
    }

    cv::Mat gray1 = to_grayscale(img1);
    cv::Mat gray2 = to_grayscale(img2);

    auto orb = cv::ORB::create(max_features);
    std::vector<cv::KeyPoint> kp1;
    std::vector<cv::KeyPoint> kp2;
    cv::Mat desc1;
    cv::Mat desc2;

    orb->detectAndCompute(gray1, cv::noArray(), kp1, desc1);
    orb->detectAndCompute(gray2, cv::noArray(), kp2, desc2);

    const size_t min_kp = std::min(kp1.size(), kp2.size());
    if (desc1.empty() || desc2.empty() || min_kp < 2) {
        return 0.0;
    }

    cv::BFMatcher matcher(cv::NORM_HAMMING, false);
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(desc1, desc2, knn_matches, 2);

    size_t strong_matches = 0;
    for (const auto& pair : knn_matches) {
        if (pair.size() == 2 && pair[0].distance < static_cast<float>(lowe_ratio) * pair[1].distance) {
            ++strong_matches;
        }
    }

    return static_cast<double>(strong_matches) / static_cast<double>(min_kp);
}

ValidationResult validate_views(
    const std::vector<ViewInput>& inputs,
    const ValidationConfig& config,
    const ProgressCallback& progress_cb,
    const std::atomic<bool>* cancel_flag
) {
    ValidationResult result;

    emit_progress(progress_cb, "VALIDATE_LOAD", 10, "Loading input views");

    struct LoadedView {
        std::string view_name;
        cv::Mat image;
        uint64_t phash = 0ULL;
    };

    std::vector<LoadedView> loaded;
    loaded.reserve(inputs.size());

    for (const auto& input : inputs) {
        if (is_cancelled(cancel_flag)) {
            result.cancelled = true;
            return result;
        }
        cv::Mat img = input.image;
        if (img.empty() && !input.file_path.empty()) {
            img = cv::imread(input.file_path, cv::IMREAD_COLOR);
        }
        if (img.empty()) {
            result.errors.push_back("Failed to load image for view: " + input.view_name);
            continue;
        }
        loaded.push_back(LoadedView{input.view_name, img, 0ULL});
    }

    emit_progress(progress_cb, "VALIDATE_PHASH", 35, "Computing 64-bit DCT pHash");

    // Compute pHash in parallel with OpenMP
    const int n = static_cast<int>(loaded.size());
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        if (!is_cancelled(cancel_flag)) {
            loaded[i].phash = compute_phash64(loaded[i].image);
        }
    }

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        return result;
    }

    emit_progress(progress_cb, "VALIDATE_ORB", 65, "Checking Tier 1 (pHash) and Tier 2 (ORB) duplicates");

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (is_cancelled(cancel_flag)) {
                result.cancelled = true;
                return result;
            }

            const int h_dist = hamming_distance(loaded[i].phash, loaded[j].phash);
            if (h_dist <= config.phash_hamming_threshold) {
                result.duplicate_pairs.push_back(DuplicatePair{
                    loaded[i].view_name,
                    loaded[j].view_name,
                    "PHASH",
                    h_dist,
                    0.0
                });
                continue;
            }

            const double orb_ratio = compute_orb_match_ratio(
                loaded[i].image,
                loaded[j].image,
                config.orb_max_features,
                config.orb_lowe_ratio
            );
            if (orb_ratio > config.orb_match_ratio_threshold) {
                result.duplicate_pairs.push_back(DuplicatePair{
                    loaded[i].view_name,
                    loaded[j].view_name,
                    "ORB",
                    h_dist,
                    orb_ratio
                });
            }
        }
    }

    emit_progress(progress_cb, "VALIDATE_COVERAGE", 90, "Checking canonical view coverage");

    std::unordered_set<std::string> present_views;
    for (const auto& lv : loaded) {
        present_views.insert(lv.view_name);
        result.accepted_views.push_back(lv.view_name);
    }

    for (const auto& req : config.required_core_views) {
        if (present_views.find(req) == present_views.end()) {
            result.missing_core_views.push_back(req);
        }
    }

    result.has_duplicates = !result.duplicate_pairs.empty();
    result.passed = !result.has_duplicates &&
                    result.missing_core_views.empty() &&
                    result.errors.empty() &&
                    !result.cancelled;

    emit_progress(progress_cb, "VALIDATE_DONE", 100, "Validation complete");
    return result;
}

nlohmann::json to_json(const ValidationResult& result) {
    nlohmann::json dup_arr = nlohmann::json::array();
    for (const auto& d : result.duplicate_pairs) {
        dup_arr.push_back({
            {"view_a", d.view_a},
            {"view_b", d.view_b},
            {"tier", d.tier},
            {"hamming_distance", d.hamming_distance},
            {"orb_match_ratio", d.orb_match_ratio}
        });
    }

    return nlohmann::json{
        {"passed", result.passed},
        {"has_duplicates", result.has_duplicates},
        {"cancelled", result.cancelled},
        {"accepted_views", result.accepted_views},
        {"missing_core_views", result.missing_core_views},
        {"duplicate_pairs", dup_arr},
        {"errors", result.errors}
    };
}

}  // namespace core3d
