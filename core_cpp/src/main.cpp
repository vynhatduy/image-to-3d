#include "tri_pass_grid.hpp"
#include "validator.hpp"

#include <atomic>
#include <csignal>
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
    std::cout << payload.dump() << std::endl;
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
        << "  core3d_worker --mode <validate|tripass> --config <path/to/config.json>\n"
        << "Options:\n"
        << "  --mode <name>     Execution mode: validate | tripass\n"
        << "  --config <path>   Path to JSON configuration file\n"
        << "  --help, -h        Show this help message\n";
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

    std::vector<core3d::ViewInput> inputs;
    if (!cfg_json.contains("views") || !cfg_json["views"].is_array()) {
        emit_json_line({
            {"type", "result"},
            {"status", "error"},
            {"mode", "validate"},
            {"error", "Config JSON missing 'views' array"}
        });
        return 1;
    }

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
        emit_json_line({
            {"type", "result"},
            {"status", "error"},
            {"mode", "tripass"},
            {"error", "Config JSON missing non-empty 'views' array"}
        });
        return 1;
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
        emit_json_line({
            {"type", "result"},
            {"status", "error"},
            {"mode", mode},
            {"error", "Cannot open config file: " + config_path}
        });
        return 1;
    }

    nlohmann::json cfg_json;
    try {
        ifs >> cfg_json;
    } catch (const std::exception& ex) {
        emit_json_line({
            {"type", "result"},
            {"status", "error"},
            {"mode", mode},
            {"error", std::string("Invalid JSON config: ") + ex.what()}
        });
        return 1;
    }

    if (mode == "validate") {
        return run_validate_mode(cfg_json);
    }
    if (mode == "tripass") {
        return run_tripass_mode(cfg_json);
    }

    emit_json_line({
        {"type", "result"},
        {"status", "error"},
        {"mode", mode},
        {"error", "Unsupported mode: " + mode + " (expected 'validate' or 'tripass')"}
    });
    return 2;
}
