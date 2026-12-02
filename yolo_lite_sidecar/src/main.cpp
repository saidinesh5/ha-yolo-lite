// Ultra-lightweight 100% statically linked Modern C++20 YOLOv8/v11 HTTP sidecar
// powered by NCNN (libncnn.a), stb_image, cpp-httplib, and nlohmann::json.
//
// Endpoints:
//   GET  /health
//   POST /detect?classes=0,1,2,3,5,7&confidence=0.4&iou=0.45&roi=&roi_mode=filter
//        Body: raw JPEG bytes
//
// CLI:
//   yolo-sidecar [--healthcheck]

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <unordered_map>
#include <utility>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#include "stb_image.h"

#include "httplib.h"
#include "json.hpp"
#include "ncnn/net.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr std::array<std::string_view, 80> kCocoClasses = {
    "person",        "bicycle",      "car",           "motorcycle",
    "airplane",      "bus",          "train",         "truck",
    "boat",          "traffic light","fire hydrant",  "stop sign",
    "parking meter", "bench",        "bird",          "cat",
    "dog",           "horse",        "sheep",         "cow",
    "elephant",      "bear",         "zebra",         "giraffe",
    "backpack",      "umbrella",     "handbag",       "tie",
    "suitcase",      "frisbee",      "skis",          "snowboard",
    "sports ball",   "kite",         "baseball bat",  "baseball glove",
    "skateboard",    "surfboard",    "tennis racket", "bottle",
    "wine glass",    "cup",          "fork",          "knife",
    "spoon",         "bowl",         "banana",        "apple",
    "sandwich",      "orange",       "broccoli",      "carrot",
    "hot dog",       "pizza",        "donut",         "cake",
    "chair",         "couch",        "potted plant",  "bed",
    "dining table",  "toilet",       "tv",            "laptop",
    "mouse",         "remote",       "keyboard",      "cell phone",
    "microwave",     "oven",         "toaster",       "sink",
    "refrigerator",  "book",         "clock",         "vase",
    "scissors",      "teddy bear",   "hair drier",    "toothbrush",
};

constexpr bool is_person_class(int cid) noexcept { return cid == 0; }
constexpr bool is_vehicle_class(int cid) noexcept {
    return cid == 1 || cid == 2 || cid == 3 || cid == 5 || cid == 7;
}

double get_rss_mb() noexcept {
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return std::round((static_cast<double>(ru.ru_maxrss) / 1024.0) * 100.0) / 100.0;
    }
    return 0.0;
}

std::string trim(std::string_view sv) {
    const auto first = sv.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = sv.find_last_not_of(" \t\r\n");
    return std::string(sv.substr(first, last - first + 1));
}

std::vector<std::string> split(std::string_view sv, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= sv.size()) {
        const auto pos = sv.find(delim, start);
        if (pos == std::string_view::npos) {
            out.push_back(trim(sv.substr(start)));
            break;
        }
        out.push_back(trim(sv.substr(start, pos - start)));
        start = pos + 1;
    }
    return out;
}

struct Point {
    float x{0.0f};
    float y{0.0f};
};

struct Roi {
    bool is_full_frame{true};
    std::vector<Point> points;

    std::array<float, 4> bounding_rect() const noexcept {
        if (is_full_frame || points.empty()) return {0.0f, 0.0f, 1.0f, 1.0f};
        float x1 = 1.0f, y1 = 1.0f, x2 = 0.0f, y2 = 0.0f;
        for (const auto& p : points) {
            x1 = std::min(x1, p.x);
            y1 = std::min(y1, p.y);
            x2 = std::max(x2, p.x);
            y2 = std::max(y2, p.y);
        }
        return {std::clamp(x1, 0.0f, 1.0f), std::clamp(y1, 0.0f, 1.0f),
                std::clamp(x2, 0.0f, 1.0f), std::clamp(y2, 0.0f, 1.0f)};
    }

    bool contains_point(float px, float py) const noexcept {
        if (is_full_frame) return true;
        const size_t n = points.size();
        if (n < 3) return true;
        bool inside = false;
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const float xi = points[i].x, yi = points[i].y;
            const float xj = points[j].x, yj = points[j].y;
            const bool intersect =
                ((yi > py) != (yj > py)) &&
                (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-9f) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    bool contains_box(float x1, float y1, float x2, float y2) const noexcept {
        if (is_full_frame) return true;
        const float cx = 0.5f * (x1 + x2);
        const float cy = 0.5f * (y1 + y2);
        return contains_point(cx, y2) || contains_point(cx, cy);
    }
};

Roi parse_roi(std::string_view spec) {
    const std::string s = trim(spec);
    if (s.empty()) return Roi{};

    if (s.find(';') != std::string::npos) {
        Roi roi;
        roi.is_full_frame = false;
        for (const auto& part : split(s, ';')) {
            if (part.empty()) continue;
            auto coords = split(part, ',');
            if (coords.size() != 2) return Roi{};
            roi.points.push_back(
                {std::clamp(std::stof(coords[0]), 0.0f, 1.0f),
                 std::clamp(std::stof(coords[1]), 0.0f, 1.0f)});
        }
        if (roi.points.size() < 3) return Roi{};
        return roi;
    }

    auto parts = split(s, ',');
    if (parts.size() == 4) {
        const float x1 = std::clamp(std::stof(parts[0]), 0.0f, 1.0f);
        const float y1 = std::clamp(std::stof(parts[1]), 0.0f, 1.0f);
        const float x2 = std::clamp(std::stof(parts[2]), 0.0f, 1.0f);
        const float y2 = std::clamp(std::stof(parts[3]), 0.0f, 1.0f);
        if (x2 > x1 && y2 > y1) {
            Roi roi;
            roi.is_full_frame = false;
            roi.points = {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
            return roi;
        }
    }
    return Roi{};
}

struct Detection {
    int class_id{0};
    std::string class_name;
    float confidence{0.0f};
    float x1{0.0f};
    float y1{0.0f};
    float x2{0.0f};
    float y2{0.0f};
};

float compute_iou(const Detection& a, const Detection& b) noexcept {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

std::vector<Detection> per_class_nms(std::vector<Detection> candidates, float iou_thresh) {
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });
    std::vector<Detection> kept;
    kept.reserve(candidates.size());
    for (const auto& cand : candidates) {
        bool suppressed = false;
        for (const auto& k : kept) {
            if (k.class_id == cand.class_id && compute_iou(k, cand) > iou_thresh) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) kept.push_back(cand);
    }
    return kept;
}

std::set<int> parse_classes(std::string_view raw) {
    std::set<int> out;
    for (const auto& part : split(raw, ',')) {
        if (!part.empty()) {
            try {
                out.insert(std::stoi(part));
            } catch (...) {
            }
        }
    }
    if (out.empty()) out = {0, 1, 2, 3, 5, 7};
    return out;
}

class NcnnYoloDetector {
  public:
    bool load(const fs::path& param_path, const fs::path& bin_path, int input_size,
              int num_threads) {
        auto next_net = std::make_unique<ncnn::Net>();
        next_net->opt.use_vulkan_compute = false;
        next_net->opt.lightmode = true;
        next_net->opt.num_threads = std::max(1, num_threads);
        next_net->opt.use_fp16_packed = true;
        next_net->opt.use_fp16_storage = true;
        next_net->opt.use_fp16_arithmetic = false;

        if (next_net->load_param(param_path.c_str()) != 0) {
            std::cerr << "[ERROR] Failed to load NCNN param: " << param_path << "\n";
            return false;
        }
        if (next_net->load_model(bin_path.c_str()) != 0) {
            std::cerr << "[ERROR] Failed to load NCNN bin: " << bin_path << "\n";
            return false;
        }

        const auto inputs = next_net->input_names();
        const auto outputs = next_net->output_names();
        if (inputs.empty() || outputs.empty()) {
            std::cerr << "[ERROR] NCNN model has no input or output blobs\n";
            return false;
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            net_ = std::move(next_net);
            in_name_ = inputs.front();
            out_name_ = outputs.front();
            input_size_ = input_size;
            num_threads_ = std::max(1, num_threads);
            model_label_ = param_path.string();
        }
        std::cout << "[INFO] Loaded NCNN model: " << param_path
                  << " (in=" << in_name_ << ", out=" << out_name_
                  << ", imgsz=" << input_size << ", threads=" << num_threads_
                  << ", RSS=" << get_rss_mb() << " MB)\n";
        return true;
    }

    std::string model_label() {
        std::lock_guard<std::mutex> lock(mu_);
        return model_label_;
    }

    int input_size() {
        std::lock_guard<std::mutex> lock(mu_);
        return input_size_;
    }

    json detect_jpeg(const std::string& jpeg_bytes, const std::set<int>& target_classes,
                     float conf_thresh, float iou_thresh, std::string_view roi_spec,
                     std::string_view roi_mode) {
        const auto t0 = std::chrono::steady_clock::now();

        int orig_w = 0, orig_h = 0, channels = 0;
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(
            stbi_load_from_memory(
                reinterpret_cast<const stbi_uc*>(jpeg_bytes.data()),
                static_cast<int>(jpeg_bytes.size()), &orig_w, &orig_h, &channels, 3),
            &stbi_image_free);
        if (!rgb || orig_w <= 0 || orig_h <= 0) {
            throw std::runtime_error("Failed to decode JPEG image");
        }

        const Roi roi = parse_roi(roi_spec);
        const bool do_crop = (roi_mode == "crop" && !roi.is_full_frame);
        std::array<float, 4> crop_rect{0.0f, 0.0f, 1.0f, 1.0f};

        const int cur_input_size = input_size();
        ncnn::Mat in;
        if (do_crop) {
            crop_rect = roi.bounding_rect();
            const int rx = std::clamp(static_cast<int>(crop_rect[0] * orig_w), 0, orig_w - 1);
            const int ry = std::clamp(static_cast<int>(crop_rect[1] * orig_h), 0, orig_h - 1);
            const int rw = std::max(1, static_cast<int>((crop_rect[2] - crop_rect[0]) * orig_w));
            const int rh = std::max(1, static_cast<int>((crop_rect[3] - crop_rect[1]) * orig_h));
            in = ncnn::Mat::from_pixels_roi_resize(
                rgb.get(), ncnn::Mat::PIXEL_RGB, orig_w, orig_h, rx, ry,
                std::min(rw, orig_w - rx), std::min(rh, orig_h - ry),
                cur_input_size, cur_input_size);
        } else {
            in = ncnn::Mat::from_pixels_resize(
                rgb.get(), ncnn::Mat::PIXEL_RGB, orig_w, orig_h,
                cur_input_size, cur_input_size);
        }

        constexpr float kNormVals[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};
        in.substract_mean_normalize(nullptr, kNormVals);

        ncnn::Mat out;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!net_) {
                throw std::runtime_error("Model not loaded");
            }
            ncnn::Extractor ex = net_->create_extractor();
            ex.input(in_name_.c_str(), in);
            ex.extract(out_name_.c_str(), out);
        }

        // YOLOv8/v11 output: (h=84, w=8400) or transposed (h=8400, w=84)
        const bool features_first = (out.h == 84 && out.w != 84) ||
                                    (out.h < out.w && out.h <= 128);
        const int num_features = features_first ? out.h : out.w;
        const int num_anchors = features_first ? out.w : out.h;
        const int num_classes = std::max(0, num_features - 4);

        auto at = [&](int feat, int anchor) noexcept -> float {
            return features_first ? out.row(feat)[anchor] : out.row(anchor)[feat];
        };

        std::vector<Detection> raw_dets;
        raw_dets.reserve(64);
        const float inv_sz = 1.0f / static_cast<float>(cur_input_size);

        for (int a = 0; a < num_anchors; ++a) {
            int best_cls = -1;
            float best_score = conf_thresh;
            for (int c = 0; c < num_classes; ++c) {
                if (!target_classes.contains(c)) continue;
                const float s = at(4 + c, a);
                if (s >= best_score) {
                    best_score = s;
                    best_cls = c;
                }
            }
            if (best_cls < 0) continue;

            float cx = at(0, a);
            float cy = at(1, a);
            float bw = at(2, a);
            float bh = at(3, a);
            if (cx > 2.0f || cy > 2.0f || bw > 2.0f || bh > 2.0f) {
                cx *= inv_sz;
                cy *= inv_sz;
                bw *= inv_sz;
                bh *= inv_sz;
            }
            float x1 = std::clamp(cx - 0.5f * bw, 0.0f, 1.0f);
            float y1 = std::clamp(cy - 0.5f * bh, 0.0f, 1.0f);
            float x2 = std::clamp(cx + 0.5f * bw, 0.0f, 1.0f);
            float y2 = std::clamp(cy + 0.5f * bh, 0.0f, 1.0f);

            if (do_crop) {
                const float cw = crop_rect[2] - crop_rect[0];
                const float ch = crop_rect[3] - crop_rect[1];
                x1 = std::clamp(crop_rect[0] + x1 * cw, 0.0f, 1.0f);
                y1 = std::clamp(crop_rect[1] + y1 * ch, 0.0f, 1.0f);
                x2 = std::clamp(crop_rect[0] + x2 * cw, 0.0f, 1.0f);
                y2 = std::clamp(crop_rect[1] + y2 * ch, 0.0f, 1.0f);
            }

            if (x2 <= x1 || y2 <= y1) continue;
            if (!roi.contains_box(x1, y1, x2, y2)) continue;

            std::string cname = (best_cls >= 0 && best_cls < static_cast<int>(kCocoClasses.size()))
                                    ? std::string(kCocoClasses[best_cls])
                                    : ("class_" + std::to_string(best_cls));
            raw_dets.push_back({best_cls, std::move(cname), best_score, x1, y1, x2, y2});
        }

        const auto final_dets = per_class_nms(std::move(raw_dets), iou_thresh);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        json dets_json = json::array();
        json counts = json::object();
        bool person_det = false;
        bool vehicle_det = false;

        for (const auto& d : final_dets) {
            if (is_person_class(d.class_id)) person_det = true;
            if (is_vehicle_class(d.class_id)) vehicle_det = true;
            counts[d.class_name] = counts.value(d.class_name, 0) + 1;
            dets_json.push_back({
                {"class_id", d.class_id},
                {"class", d.class_name},
                {"confidence", std::round(d.confidence * 10000.0) / 10000.0},
                {"bbox_norm",
                 {std::round(d.x1 * 10000.0) / 10000.0,
                  std::round(d.y1 * 10000.0) / 10000.0,
                  std::round(d.x2 * 10000.0) / 10000.0,
                  std::round(d.y2 * 10000.0) / 10000.0}},
            });
        }

        return json{
            {"detections", dets_json},
            {"counts_by_class", counts},
            {"person_detected", person_det},
            {"vehicle_detected", vehicle_det},
            {"inference_ms", std::round(ms * 100.0) / 100.0},
            {"rss_mb", get_rss_mb()},
            {"orig_width", orig_w},
            {"orig_height", orig_h},
        };
    }

  private:
    std::unique_ptr<ncnn::Net> net_;
    std::string in_name_;
    std::string out_name_;
    std::string model_label_;
    int input_size_{640};
    int num_threads_{2};
    std::mutex mu_;
};

fs::path resolve_custom_model_dir() {
    if (const char* v = std::getenv("CUSTOM_MODEL_DIR"); v && *v) {
        return fs::path(v);
    }
    if (fs::is_directory("/data")) {
        return fs::path("/data/custom_model");
    }
    return fs::path("/tmp/custom_model");
}

struct Config {
    std::string host{"0.0.0.0"};
    int port{8765};
    std::string model_dir{"/models/yolov8n_ncnn_model"};
    std::string model_param;
    std::string model_bin;
    int input_size{640};
    int num_threads{2};
};

Config load_config() {
    Config cfg;
    if (const char* v = std::getenv("HOST")) cfg.host = v;
    if (const char* v = std::getenv("PORT")) cfg.port = std::stoi(v);
    if (const char* v = std::getenv("MODEL_DIR")) cfg.model_dir = v;
    if (const char* v = std::getenv("MODEL_PATH")) cfg.model_dir = v;
    if (const char* v = std::getenv("MODEL_PARAM")) cfg.model_param = v;
    if (const char* v = std::getenv("MODEL_BIN")) cfg.model_bin = v;
    if (const char* v = std::getenv("INPUT_SIZE")) cfg.input_size = std::stoi(v);
    if (const char* v = std::getenv("NUM_THREADS")) cfg.num_threads = std::stoi(v);

    // Home Assistant OS Add-on options (/data/options.json)
    if (fs::exists("/data/options.json")) {
        try {
            std::ifstream ifs("/data/options.json");
            const json opts = json::parse(ifs);
            if (opts.contains("model_dir") && opts["model_dir"].is_string()) {
                cfg.model_dir = opts["model_dir"].get<std::string>();
            } else if (opts.contains("model_path") && opts["model_path"].is_string()) {
                cfg.model_dir = opts["model_path"].get<std::string>();
            }
            if (opts.contains("input_size") && opts["input_size"].is_number_integer()) {
                cfg.input_size = opts["input_size"].get<int>();
            }
            if (opts.contains("num_threads") && opts["num_threads"].is_number_integer()) {
                cfg.num_threads = opts["num_threads"].get<int>();
            }
        } catch (const std::exception& e) {
            std::cerr << "[WARN] Could not parse /data/options.json: " << e.what() << "\n";
        }
    }
    return cfg;
}

std::pair<fs::path, fs::path> resolve_model_files(const Config& cfg) {
    if (!cfg.model_param.empty() && !cfg.model_bin.empty()) {
        return {cfg.model_param, cfg.model_bin};
    }
    fs::path p(cfg.model_dir);
    if (fs::is_regular_file(p) && p.extension() == ".param") {
        fs::path bin = p;
        bin.replace_extension(".bin");
        return {p, bin};
    }
    if (fs::is_directory(p)) {
        fs::path def_param = p / "model.ncnn.param";
        fs::path def_bin = p / "model.ncnn.bin";
        if (fs::exists(def_param) && fs::exists(def_bin)) {
            return {def_param, def_bin};
        }
        fs::path found_param, found_bin;
        for (const auto& entry : fs::directory_iterator(p)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() == ".param") found_param = entry.path();
            if (entry.path().extension() == ".bin") found_bin = entry.path();
        }
        if (!found_param.empty() && !found_bin.empty()) {
            return {found_param, found_bin};
        }
    }
    throw std::runtime_error("Could not locate .param + .bin NCNN model in: " + cfg.model_dir);
}

int run_healthcheck(int port) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(2);
    cli.set_read_timeout(2);
    auto res = cli.Get("/health");
    return (res && res->status == 200) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const Config cfg = load_config();

    if (argc > 1 && std::string_view(argv[1]) == "--healthcheck") {
        return run_healthcheck(cfg.port);
    }

    auto [default_param, default_bin] = resolve_model_files(cfg);
    const fs::path custom_dir = resolve_custom_model_dir();
    const fs::path custom_param = custom_dir / "model.ncnn.param";
    const fs::path custom_bin = custom_dir / "model.ncnn.bin";
    const fs::path custom_meta = custom_dir / "meta.json";

    NcnnYoloDetector detector;
    bool loaded_custom = false;
    if (fs::exists(custom_param) && fs::exists(custom_bin)) {
        int custom_imgsz = cfg.input_size;
        if (fs::exists(custom_meta)) {
            try {
                std::ifstream ifs(custom_meta);
                const json meta = json::parse(ifs);
                if (meta.contains("input_size") && meta["input_size"].is_number_integer()) {
                    custom_imgsz = std::clamp(meta["input_size"].get<int>(), 160, 1280);
                }
            } catch (...) {
            }
        }
        loaded_custom = detector.load(custom_param, custom_bin, custom_imgsz, cfg.num_threads);
        if (!loaded_custom) {
            std::cerr << "[WARN] Persisted custom model failed to load; falling back to default\n";
        }
    }
    if (!loaded_custom) {
        if (!detector.load(default_param, default_bin, cfg.input_size, cfg.num_threads)) {
            return 1;
        }
    }

    httplib::Server svr;
    svr.set_payload_max_length(64 * 1024 * 1024);  // allow up to 64 MB custom model uploads

    auto health_handler = [&](const httplib::Request&, httplib::Response& res) {
        const json payload = {
            {"status", "ok"},
            {"model", detector.model_label()},
            {"input_size", detector.input_size()},
            {"backend", "ncnn"},
            {"rss_mb", get_rss_mb()},
        };
        res.set_content(payload.dump(), "application/json");
    };
    svr.Get("/", health_handler);
    svr.Get("/health", health_handler);

    // Hot-swap custom NCNN model (.param + .bin multipart upload)
    svr.Post("/model", [&](const httplib::Request& req, httplib::Response& res) {
        if (!req.has_file("param") || !req.has_file("bin")) {
            res.status = 400;
            res.set_content(
                json{{"error", "Multipart upload must include both 'param' (.param) and 'bin' (.bin) files"}}.dump(),
                "application/json");
            return;
        }
        const auto param_file = req.get_file_value("param");
        const auto bin_file = req.get_file_value("bin");
        if (param_file.content.empty() || bin_file.content.empty()) {
            res.status = 400;
            res.set_content(json{{"error", "Uploaded param or bin file is empty"}}.dump(),
                            "application/json");
            return;
        }
        int new_imgsz = cfg.input_size;
        if (req.has_param("input_size")) {
            try {
                new_imgsz = std::clamp(std::stoi(req.get_param_value("input_size")), 160, 1280);
            } catch (...) {
            }
        } else if (req.has_file("input_size")) {
            try {
                new_imgsz = std::clamp(std::stoi(req.get_file_value("input_size").content), 160, 1280);
            } catch (...) {
            }
        }

        try {
            fs::create_directories(custom_dir);
            const fs::path tmp_param = custom_dir / "model.ncnn.param.tmp";
            const fs::path tmp_bin = custom_dir / "model.ncnn.bin.tmp";
            {
                std::ofstream ofs(tmp_param, std::ios::binary | std::ios::trunc);
                ofs.write(param_file.content.data(),
                          static_cast<std::streamsize>(param_file.content.size()));
            }
            {
                std::ofstream ofs(tmp_bin, std::ios::binary | std::ios::trunc);
                ofs.write(bin_file.content.data(),
                          static_cast<std::streamsize>(bin_file.content.size()));
            }
            // Validate & hot-swap before committing atomically
            if (!detector.load(tmp_param, tmp_bin, new_imgsz, cfg.num_threads)) {
                std::error_code ec;
                fs::remove(tmp_param, ec);
                fs::remove(tmp_bin, ec);
                res.status = 400;
                res.set_content(json{{"error", "Invalid NCNN model (.param/.bin failed to load)"}}.dump(),
                                "application/json");
                return;
            }
            fs::rename(tmp_param, custom_param);
            fs::rename(tmp_bin, custom_bin);
            {
                std::ofstream ofs(custom_meta, std::ios::trunc);
                ofs << json{{"input_size", new_imgsz}}.dump();
            }
            // Re-point label cleanly to committed path
            detector.load(custom_param, custom_bin, new_imgsz, cfg.num_threads);
            res.set_content(
                json{
                    {"status", "ok"},
                    {"model", detector.model_label()},
                    {"input_size", detector.input_size()},
                    {"rss_mb", get_rss_mb()},
                }
                    .dump(),
                "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Reset back to the bundled/configured default model
    svr.Delete("/model", [&](const httplib::Request&, httplib::Response& res) {
        std::error_code ec;
        fs::remove(custom_param, ec);
        fs::remove(custom_bin, ec);
        fs::remove(custom_meta, ec);
        if (!detector.load(default_param, default_bin, cfg.input_size, cfg.num_threads)) {
            res.status = 500;
            res.set_content(json{{"error", "Failed to reload default model"}}.dump(),
                            "application/json");
            return;
        }
        res.set_content(
            json{
                {"status", "ok"},
                {"model", detector.model_label()},
                {"input_size", detector.input_size()},
                {"rss_mb", get_rss_mb()},
            }
                .dump(),
            "application/json");
    });

    svr.Post("/detect", [&](const httplib::Request& req, httplib::Response& res) {
        if (req.body.empty()) {
            res.status = 400;
            res.set_content(json{{"error", "Empty request body"}}.dump(), "application/json");
            return;
        }
        const auto classes = parse_classes(req.has_param("classes") ? req.get_param_value("classes") : "0,1,2,3,5,7");
        const float confidence = req.has_param("confidence") ? std::stof(req.get_param_value("confidence")) : 0.40f;
        const float iou = req.has_param("iou") ? std::stof(req.get_param_value("iou")) : 0.45f;
        const std::string roi = req.has_param("roi") ? req.get_param_value("roi") : "";
        const std::string roi_mode = req.has_param("roi_mode") ? req.get_param_value("roi_mode") : "filter";

        try {
            const json result =
                detector.detect_jpeg(req.body, classes, confidence, iou, roi, roi_mode);
            res.set_content(result.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    std::cout << "[INFO] Static C++20 YOLO sidecar listening on http://" << cfg.host
              << ":" << cfg.port << " (RSS=" << get_rss_mb() << " MB)\n"
              << std::flush;

    if (!svr.listen(cfg.host, cfg.port)) {
        std::cerr << "[ERROR] Failed to bind " << cfg.host << ":" << cfg.port << "\n";
        return 1;
    }
    return 0;
}
