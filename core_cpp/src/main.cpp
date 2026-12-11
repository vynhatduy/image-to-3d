#include "bg_remover.hpp"
#include "depth_estimator.hpp"
#include "mesh_fusion.hpp"
#include "tri_pass_grid.hpp"
#include "validator.hpp"
#include "visual_hull.hpp"

#include <atomic>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

namespace {

std::atomic<bool> g_cancelled{false};
std::mutex g_stdout_mutex;

void handle_signal(int /*sig*/) {
    g_cancelled.store(true, std::memory_order_relaxed);
}

void emit_json_line(const nlohmann::json& payload) {
    std::lock_guard<std::mutex> lock(g_stdout_mutex);
    std::cout << payload.dump() << '\n' << std::flush;
}

void emit_progress(const std::string& stage, int progress, const std::string& message) {
    emit_json_line({
        {"type", "progress"},
        {"stage", stage},
        {"progress", progress},
        {"message", message}
    });
}

void print_usage() {
    std::cout
        << "core3d_worker - Local-First 2D-to-3D Core C++20 Worker (CPU-Only First)\n"
        << "Usage:\n"
        << "  core3d_worker --mode <validate|tripass|reconstruct> --config <path/to/config.json>\n"
        << "Options:\n"
        << "  --mode <name>     Execution mode: validate | tripass | reconstruct\n"
        << "  --config <path>   Path to JSON configuration file\n"
        << "  --help, -h        Show this help message\n";
}

int emit_cancelled(const std::string& mode) {
    emit_json_line({
        {"type", "result"},
        {"status", "cancelled"},
        {"mode", mode}
    });
    return 143;
}

int emit_error(const std::string& mode, const std::string& msg) {
    emit_json_line({
        {"type", "result"},
        {"status", "error"},
        {"mode", mode},
        {"error", msg}
    });
    return 1;
}

int run_validate_mode(const nlohmann::json& cfg_json) {
    core3d::ValidationConfig cfg;
    if (cfg_json.contains("phash_hamming_threshold")) {
        cfg.phash_hamming_threshold = cfg_json["phash_hamming_threshold"].get<int>();
    }
    if (cfg_json.contains("orb_match_ratio_threshold")) {
        cfg.orb_match_ratio_threshold = cfg_json["orb_match_ratio_threshold"].get<double>();
    }
    if (cfg_json.contains("required_core_views")) {
        cfg.required_core_views = cfg_json["required_core_views"].get<std::vector<std::string>>();
    }

    if (!cfg_json.contains("views") || !cfg_json["views"].is_array()) {
        return emit_error("validate", "Config JSON missing 'views' array");
    }

    std::vector<core3d::ViewInput> inputs;
    for (const auto& item : cfg_json["views"]) {
        core3d::ViewInput v;
        v.view_name = item.value("view_name", "");
        v.file_path = item.value("file_path", "");
        inputs.push_back(std::move(v));
    }

    auto res = core3d::validate_views(inputs, cfg, emit_progress, &g_cancelled);

    if (res.cancelled) {
        emit_json_line({
            {"type", "result"},
            {"status", "cancelled"},
            {"mode", "validate"},
            {"data", core3d::to_json(res)}
        });
        return 143;
    }

    emit_json_line({
        {"type", "result"},
        {"status", "ok"},
        {"mode", "validate"},
        {"data", core3d::to_json(res)}
    });
    return 0;
}

int run_tripass_mode(const nlohmann::json& cfg_json) {
    core3d::TriPassConfig cfg;
    if (cfg_json.contains("grid_size")) {
        cfg.grid_size = cfg_json["grid_size"].get<int>();
    }
    if (cfg_json.contains("gaussian_kernel_size")) {
        cfg.gaussian_kernel_size = cfg_json["gaussian_kernel_size"].get<int>();
    }
    if (cfg_json.contains("gaussian_sigma")) {
        cfg.gaussian_sigma = cfg_json["gaussian_sigma"].get<double>();
    }
    if (cfg_json.contains("intermediate_dir")) {
        cfg.intermediate_dir = cfg_json["intermediate_dir"].get<std::string>();
    }

    if (!cfg_json.contains("views") || !cfg_json["views"].is_array() || cfg_json["views"].empty()) {
        return emit_error("tripass", "Config JSON missing non-empty 'views' array");
    }

    const auto& views = cfg_json["views"];
    const size_t total = views.size();
    nlohmann::json results_arr = nlohmann::json::array();

    for (size_t i = 0; i < total; ++i) {
        if (g_cancelled.load(std::memory_order_relaxed)) {
            emit_json_line({
                {"type", "result"},
                {"status", "cancelled"},
                {"mode", "tripass"},
                {"data", {{"results", results_arr}}}
            });
            return 143;
        }

        const std::string view_name = views[i].value("view_name", "view_" + std::to_string(i));
        const std::string file_path = views[i].value("file_path", "");

        cv::Mat img = cv::imread(file_path, cv::IMREAD_COLOR);
        auto view_progress = [i, total](const std::string& stage, int local_pct, const std::string& msg) {
            const int global_pct = static_cast<int>(
                (static_cast<double>(i) * 100.0 + static_cast<double>(local_pct)) / static_cast<double>(total)
            );
            emit_progress(stage, global_pct, msg);
        };

        auto res = core3d::run_tri_pass_grid(img, view_name, cfg, view_progress, &g_cancelled);
        results_arr.push_back(core3d::to_json(res));

        if (res.cancelled) {
            emit_json_line({
                {"type", "result"},
                {"status", "cancelled"},
                {"mode", "tripass"},
                {"data", {{"results", results_arr}}}
            });
            return 143;
        }
        if (!res.success) {
            emit_json_line({
                {"type", "result"},
                {"status", "error"},
                {"mode", "tripass"},
                {"error", res.error},
                {"data", {{"results", results_arr}}}
            });
            return 1;
        }
    }

    emit_json_line({
        {"type", "result"},
        {"status", "ok"},
        {"mode", "tripass"},
        {"data", {{"results", results_arr}}}
    });
    return 0;
}

int run_reconstruct_mode(const nlohmann::json& cfg_json) {
    namespace fs = std::filesystem;

    if (!cfg_json.contains("views") || !cfg_json["views"].is_array() || cfg_json["views"].empty()) {
        return emit_error("reconstruct", "Config JSON missing non-empty 'views' array");
    }

    const auto& views_json = cfg_json["views"];
    const int default_vox_res = (views_json.size() >= 6) ? 112 : 80;
    const int grid_size = cfg_json.value("grid_size", 512);
    const int voxel_res = cfg_json.value("voxel_resolution", default_vox_res);
    const float voxel_size = cfg_json.value("voxel_size", 0.0f);
    const float top_elevation_deg = cfg_json.value("top_elevation_deg", 60.0f);
    const bool generate_texture_atlas = cfg_json.value("generate_texture_atlas", true);
    const int atlas_tile_size = cfg_json.value("atlas_tile_size", 512);
    const std::string intermediate_dir = cfg_json.value("intermediate_dir", "");
    const std::string output_glb_path = cfg_json.value("output_glb_path", "");
    const std::string output_obj_path = cfg_json.value("output_obj_path", "");
    const std::string models_dir = cfg_json.value("models_dir", "/app/models");

    const std::string bg_model = cfg_json.value(
        "bg_model_path",
        (fs::path(models_dir) / "u2netp.onnx").string()
    );
    const std::string depth_model = cfg_json.value(
        "depth_model_path",
        (fs::path(models_dir) / "depth_anything_v2_vits.onnx").string()
    );

    const std::string provider = core3d::select_execution_provider();
    const int omp_threads = core3d::resolve_omp_threads(4);

    // Stage 1: PREPROCESS (BG Removal + Bounding Box Alignment + Brightness Equalization)
    emit_progress("PREPROCESS", 5, "Removing backgrounds and aligning bounding boxes");

    std::vector<std::string> view_names;
    std::vector<bool> view_has_elev;
    std::vector<float> view_elevs;
    std::vector<cv::Mat> aligned_bgrs;
    std::vector<cv::Mat> alpha_masks;
    view_names.reserve(views_json.size());
    view_has_elev.reserve(views_json.size());
    view_elevs.reserve(views_json.size());
    aligned_bgrs.reserve(views_json.size());
    alpha_masks.reserve(views_json.size());

    core3d::BgRemoveConfig bg_cfg;
    bg_cfg.model_path = bg_model;
    bg_cfg.output_size = grid_size;
    bg_cfg.allow_fallback = true;

    for (const auto& item : views_json) {
        if (g_cancelled.load(std::memory_order_relaxed)) {
            return emit_cancelled("reconstruct");
        }
        const std::string vname = item.value("view_name", "");
        const std::string fpath = item.value("file_path", "");
        cv::Mat raw = cv::imread(fpath, cv::IMREAD_COLOR);
        if (raw.empty()) {
            return emit_error("reconstruct", "Failed to read input image: " + fpath);
        }

        auto bg_res = core3d::remove_background_and_align(raw, bg_cfg);
        if (!bg_res.success) {
            return emit_error("reconstruct", bg_res.error);
        }

        view_names.push_back(vname);
        if (item.contains("elevation_deg") && item["elevation_deg"].is_number()) {
            view_has_elev.push_back(true);
            view_elevs.push_back(item["elevation_deg"].get<float>());
        } else {
            view_has_elev.push_back(false);
            view_elevs.push_back(top_elevation_deg);
        }
        aligned_bgrs.push_back(std::move(bg_res.aligned_bgr));
        alpha_masks.push_back(std::move(bg_res.alpha_mask));
    }

    core3d::align_multiview_proportions(view_names, aligned_bgrs, alpha_masks, bg_cfg.bbox_padding_ratio);
    core3d::equalize_view_brightness(aligned_bgrs, alpha_masks);
    emit_progress("PREPROCESS", 20, "Completed background removal, LCC filtering, multi-view alignment, and brightness equalization");

    // Stage 2: PASS_TRIPASS (512x512 OpenMP Tri-Pass Grid micro-detail extraction)
    emit_progress("PASS_TRIPASS", 25, "Running Tri-Pass Grid micro-detail extraction");

    std::vector<core3d::HullViewInput> hull_views;
    hull_views.reserve(view_names.size());

    core3d::TriPassConfig tp_cfg;
    tp_cfg.grid_size = grid_size;
    tp_cfg.intermediate_dir = intermediate_dir;

    for (size_t i = 0; i < view_names.size(); ++i) {
        if (g_cancelled.load(std::memory_order_relaxed)) {
            return emit_cancelled("reconstruct");
        }
        auto tp_res = core3d::run_tri_pass_grid(
            aligned_bgrs[i],
            view_names[i],
            tp_cfg,
            nullptr,
            &g_cancelled
        );
        if (tp_res.cancelled) {
            return emit_cancelled("reconstruct");
        }
        if (!tp_res.success) {
            return emit_error("reconstruct", tp_res.error);
        }

        core3d::HullViewInput hv;
        hv.view_name = view_names[i];
        hv.aligned_bgr = aligned_bgrs[i];
        hv.alpha_mask = alpha_masks[i];
        hv.z_micro = std::move(tp_res.z_micro);
        hv.has_custom_elevation = view_has_elev[i];
        hv.elevation_deg = view_elevs[i];
        hull_views.push_back(std::move(hv));
    }
    emit_progress("PASS_TRIPASS", 42, "Completed Tri-Pass Grid for all views");

    // Stage 3: DEPTH_HULL (ONNX/Fallback Z_macro + 3D Visual Hull Ray-Carving)
    emit_progress("DEPTH_HULL", 45, "Estimating macro depth and carving 3D Visual Hull");

    core3d::DepthConfig depth_cfg;
    depth_cfg.model_path = depth_model;
    depth_cfg.output_size = grid_size;
    depth_cfg.allow_fallback = true;

    for (auto& hv : hull_views) {
        if (g_cancelled.load(std::memory_order_relaxed)) {
            return emit_cancelled("reconstruct");
        }
        auto d_res = core3d::estimate_macro_depth(hv.aligned_bgr, hv.alpha_mask, depth_cfg);
        if (!d_res.success) {
            return emit_error("reconstruct", d_res.error);
        }
        hv.z_macro = std::move(d_res.z_macro);
    }

    core3d::VisualHullConfig hull_cfg;
    hull_cfg.grid_resolution = voxel_res;
    hull_cfg.voxel_size = voxel_size;
    hull_cfg.top_elevation_deg = top_elevation_deg;

    auto hull = core3d::build_visual_hull(hull_views, hull_cfg, emit_progress, &g_cancelled);
    if (hull.cancelled) {
        return emit_cancelled("reconstruct");
    }
    if (!hull.success) {
        return emit_error("reconstruct", hull.error);
    }

    // Stage 4 & 5: VOLUMETRIC_FUSION -> EXPORTING (.glb / .obj)
    core3d::MeshFusionConfig fuse_cfg;
    fuse_cfg.top_elevation_deg = top_elevation_deg;
    fuse_cfg.generate_texture_atlas = generate_texture_atlas;
    fuse_cfg.atlas_tile_size = atlas_tile_size;
    fuse_cfg.output_glb_path = output_glb_path;
    fuse_cfg.output_obj_path = output_obj_path;

    auto mesh_res = core3d::fuse_and_export_mesh(hull, hull_views, fuse_cfg, emit_progress, &g_cancelled);
    if (mesh_res.cancelled) {
        return emit_cancelled("reconstruct");
    }
    if (!mesh_res.success) {
        return emit_error("reconstruct", mesh_res.error);
    }

    // Stage 6: COMPLETED
    emit_progress("COMPLETED", 100, "3D reconstruction complete");

    nlohmann::json data = core3d::to_json(mesh_res);
    data["execution_provider"] = provider;
    data["intra_op_threads"] = omp_threads;
    data["voxel_resolution"] = hull.resolution;
    data["top_elevation_deg"] = top_elevation_deg;
    data["bbox_min"] = {hull.bbox_min.x(), hull.bbox_min.y(), hull.bbox_min.z()};
    data["bbox_max"] = {hull.bbox_max.x(), hull.bbox_max.y(), hull.bbox_max.z()};
    data["extents"] = {hull.extents.x(), hull.extents.y(), hull.extents.z()};

    emit_json_line({
        {"type", "result"},
        {"status", "ok"},
        {"mode", "reconstruct"},
        {"data", data}
    });
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGINT, handle_signal);

    std::string mode;
    std::string config_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage();
            return 2;
        }
    }

    if (mode.empty() || config_path.empty()) {
        std::cerr << "Both --mode and --config are required.\n";
        print_usage();
        return 2;
    }

    std::ifstream ifs(config_path);
    if (!ifs.is_open()) {
        return emit_error(mode, "Cannot open config file: " + config_path);
    }

    nlohmann::json cfg_json;
    try {
        ifs >> cfg_json;
    } catch (const std::exception& ex) {
        return emit_error(mode, std::string("Invalid JSON config: ") + ex.what());
    }

    if (mode == "validate") {
        return run_validate_mode(cfg_json);
    }
    if (mode == "tripass") {
        return run_tripass_mode(cfg_json);
    }
    if (mode == "reconstruct") {
        return run_reconstruct_mode(cfg_json);
    }

    emit_json_line({
        {"type", "result"},
        {"status", "error"},
        {"mode", mode},
        {"error", "Unsupported mode: " + mode + " (expected 'validate', 'tripass', or 'reconstruct')"}
    });
    return 2;
}
