// Test harness for OnnxDetector: runs a YOLO ONNX model over a video file,
// selects the detection nearest the frame center in each frame, and writes an
// annotated copy of the video.
//
// The model comes from a path, or from a models.json registry (--model, or
// --preset with presets.json). --switch-at changes the model or the preset at
// a given frame, as an app switching between games would: another model is
// built on ModelSwitcher's worker thread while the current one keeps running,
// and is swapped in at the first frame boundary after it is ready.
//
// Usage: test_detector <model.onnx> <video> [options]   (see print_usage)

#include "detector.hpp"
#include "model_registry.hpp"
#include "model_switcher.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

// --switch-at <frame>:model=<id> or <frame>:preset=<name>.
struct SwitchAt {
    int frame = 0;
    bool preset = false;  // false: a model id
    std::string target;   // the model id or preset name
    std::string text;     // as given, for logs
};

struct Options {
    std::string model_path;  // empty with --model or --preset
    std::string video_path;
    std::string output_path = "reports/test_detector_output.mp4";
    std::string names_path;
    std::string device = "cuda";
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
    int input_size = 640;
    int max_distance = -1;  // -1: half the shorter frame side
    int max_frames = 0;     // 0: the whole video
    std::string models_path;
    std::string presets_path;
    std::string model_id;
    std::string preset_name;
    std::vector<SwitchAt> switches;  // by frame; the same frame in command-line order

    // The flags given on the command line. Their values win over models.json
    // and presets for the whole run, switches included.
    std::set<std::string> given;
    bool has(const char* flag) const { return given.count(flag) != 0; }
};

void print_usage(const char* program) {
    std::printf(
        "Usage: %s <model.onnx> <video> [options]\n"
        "       %s --models <models.json> --model <id> <video> [options]\n"
        "       %s --models <models.json> --presets <presets.json> --preset <name> <video> "
        "[options]\n"
        "\n"
        "Options:\n"
        "  --conf <float>        confidence threshold (default 0.25)\n"
        "  --iou <float>         NMS IoU threshold (default 0.45)\n"
        "  --size <int>          input size of <model.onnx> (default 640)\n"
        "  --device <name>       cuda, dml (DirectML) or cpu (default cuda; cuda and dml\n"
        "                        fall back to cpu)\n"
        "  --names <file>        class names of <model.onnx>, one per line\n"
        "                        (default: from the model)\n"
        "  --max-distance <px>   target radius around the frame center\n"
        "                        (default: half the shorter frame side)\n"
        "  --max-frames <n>      stop after n frames (default: the whole video)\n"
        "  --output <path>       annotated video (default reports/test_detector_output.mp4)\n"
        "\n"
        "Models and presets:\n"
        "  --models <file>       model registry (models.json)\n"
        "  --presets <file>      presets (presets.json); needs --models\n"
        "  --model <id>          run model <id> from the registry\n"
        "  --preset <name>       run a preset: its model, target classes, conf, iou and\n"
        "                        max-distance\n"
        "  --switch-at <frame>:model=<id>\n"
        "  --switch-at <frame>:preset=<name>\n"
        "                        before frame <frame>, switch to another model or preset;\n"
        "                        repeatable. A model is built on a worker thread while the\n"
        "                        current one keeps running, and swapped in at the first\n"
        "                        frame after it is ready. A preset for the model already\n"
        "                        running applies at once. The latest switch wins.\n"
        "\n"
        "--conf, --iou, --max-distance and --device, when given, override models.json\n"
        "and the presets for the whole run, switches included. --size and --names only\n"
        "describe <model.onnx>: for registry models, set input_size and\n"
        "class_names_source in models.json. A switch to a model runs it without a\n"
        "preset: every class, and the flags' or default thresholds.\n",
        program, program, program);
}

// The whole of `text` as an int.
bool parse_int(const std::string& text, int& out) {
    try {
        std::size_t used = 0;
        out = std::stoi(text, &used);
        return used == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_switch(const std::string& value, SwitchAt& out) {
    const std::size_t colon = value.find(':');
    if (colon == std::string::npos || !parse_int(value.substr(0, colon), out.frame) ||
        out.frame < 0) {
        return false;
    }
    const std::string spec = value.substr(colon + 1);
    if (spec.rfind("model=", 0) == 0) {
        out.preset = false;
        out.target = spec.substr(6);
    } else if (spec.rfind("preset=", 0) == 0) {
        out.preset = true;
        out.target = spec.substr(7);
    } else {
        return false;
    }
    out.text = value;
    return !out.target.empty();
}

// Returns false (after printing why) on bad arguments.
bool parse_args(int argc, char** argv, Options& options) {
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            return false;
        }
        if (arg.rfind("--", 0) != 0) {
            positional.push_back(arg);
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s needs a value\n", arg.c_str());
            return false;
        }
        const std::string value = argv[++i];
        try {
            if (arg == "--conf") {
                options.conf_threshold = std::stof(value);
            } else if (arg == "--iou") {
                options.iou_threshold = std::stof(value);
            } else if (arg == "--size") {
                options.input_size = std::stoi(value);
            } else if (arg == "--device") {
                options.device = value;
            } else if (arg == "--names") {
                options.names_path = value;
            } else if (arg == "--max-distance") {
                options.max_distance = std::stoi(value);
            } else if (arg == "--max-frames") {
                options.max_frames = std::stoi(value);
            } else if (arg == "--output") {
                options.output_path = value;
            } else if (arg == "--models") {
                options.models_path = value;
            } else if (arg == "--presets") {
                options.presets_path = value;
            } else if (arg == "--model") {
                options.model_id = value;
            } else if (arg == "--preset") {
                options.preset_name = value;
            } else if (arg == "--switch-at") {
                SwitchAt switch_at;
                if (!parse_switch(value, switch_at)) {
                    throw std::invalid_argument("--switch-at");
                }
                options.switches.push_back(std::move(switch_at));
            } else {
                std::fprintf(stderr, "error: unknown option %s\n", arg.c_str());
                return false;
            }
        } catch (const std::exception&) {
            std::fprintf(stderr, "error: bad value for %s: %s\n", arg.c_str(), value.c_str());
            return false;
        }
        options.given.insert(arg);
    }

    try {
        validate(DetectionParams{options.conf_threshold, options.iou_threshold, ClassFilter()});
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return false;
    }

    const bool from_registry = !options.model_id.empty() || !options.preset_name.empty();
    const bool preset_switch =
        std::any_of(options.switches.begin(), options.switches.end(),
                    [](const SwitchAt& switch_at) { return switch_at.preset; });
    if (!options.model_id.empty() && !options.preset_name.empty()) {
        std::fprintf(stderr, "error: give --model or --preset, not both (a preset names its "
                             "model)\n");
        return false;
    }
    if (from_registry && (options.has("--size") || options.has("--names"))) {
        std::fprintf(stderr, "error: --size and --names describe <model.onnx>; for --model and "
                             "--preset, set input_size and class_names_source in models.json\n");
        return false;
    }
    if ((from_registry || !options.switches.empty() || !options.presets_path.empty()) &&
        options.models_path.empty()) {
        std::fprintf(stderr, "error: --model, --preset, --presets and --switch-at need --models\n");
        return false;
    }
    if ((!options.preset_name.empty() || preset_switch) && options.presets_path.empty()) {
        std::fprintf(stderr, "error: --preset and --switch-at <frame>:preset=<name> need "
                             "--presets\n");
        return false;
    }

    if (positional.size() != (from_registry ? 1u : 2u)) {
        std::fputs(from_registry ? "error: expected <video>\n"
                                 : "error: expected <model.onnx> and <video>\n",
                   stderr);
        return false;
    }
    if (!from_registry) {
        options.model_path = positional[0];
    }
    options.video_path = positional.back();

    std::stable_sort(
        options.switches.begin(), options.switches.end(),
        [](const SwitchAt& lhs, const SwitchAt& rhs) { return lhs.frame < rhs.frame; });
    return true;
}

// A registry entry with the run-wide flags applied.
ModelEntry with_flags(ModelEntry entry, const Options& options) {
    if (options.has("--device")) {
        entry.device = options.device;
    }
    return entry;
}

// An entry for <model.onnx>, which is not in the registry.
ModelEntry entry_for_path(const Options& options) {
    ModelEntry entry;
    entry.id = std::filesystem::u8path(options.model_path).stem().u8string();
    entry.name = entry.id;
    entry.path = options.model_path;
    entry.input_size = options.input_size;
    if (!options.names_path.empty()) {
        entry.class_names_source = options.names_path;
    }
    entry.device = options.device;
    return entry;
}

bool is_running(const ActiveModel& active, const ModelEntry& entry) {
    // The path too: <model.onnx>'s id is only its file name.
    return active.entry.id == entry.id && active.entry.path == entry.path;
}

// What infer() and select_target() run with: the flags given, else the
// preset's values, else the defaults.
struct RunSettings {
    std::optional<Preset> preset;
    DetectionParams params;
    int max_distance = -1;  // -1: half the shorter frame side
};

RunSettings settings_for(const Options& options, const std::optional<Preset>& preset,
                         ClassFilter classes) {
    RunSettings settings;
    settings.preset = preset;
    settings.params.conf_threshold = options.conf_threshold;
    settings.params.iou_threshold = options.iou_threshold;
    settings.max_distance = options.max_distance;
    if (preset) {
        if (preset->conf && !options.has("--conf")) {
            settings.params.conf_threshold = *preset->conf;
        }
        if (preset->iou && !options.has("--iou")) {
            settings.params.iou_threshold = *preset->iou;
        }
        if (preset->max_distance && !options.has("--max-distance")) {
            settings.max_distance = *preset->max_distance;
        }
    }
    settings.params.classes = std::move(classes);
    return settings;
}

// One line with everything that decides what the run detects, at startup and
// at every change.
void log_active(const std::string& event, const ActiveModel& model, const RunSettings& settings,
                const Options& options, const std::string& previous) {
    const OnnxDetector& detector = *model.detector;
    const ModelEntry& entry = model.entry;
    const auto from_flag = [&options](const char* flag) {
        return options.has(flag) ? " (flag)" : "";
    };

    std::string input = std::to_string(detector.input_size());
    if (detector.input_size() != entry.input_size) {
        input += " (requested " + std::to_string(entry.input_size) + ")";
    }
    std::string preset = settings.preset ? settings.preset->name : "none";
    if (settings.preset && settings.preset->region) {
        const PresetRegion& region = *settings.preset->region;
        preset += " (region left " + std::to_string(region.left) + ", top " +
                  std::to_string(region.top) + ", " + std::to_string(region.width) + "x" +
                  std::to_string(region.height) + ": not applied to a video)";
    }
    const std::string max_distance =
        settings.max_distance >= 0 ? std::to_string(settings.max_distance) : "auto";

    spdlog::info("active model [{}]: '{}' (\"{}\", {}) | input {} | {} (requested {}) | "
                 "{} classes, names {} | preset {} | targets {} | conf {:.2f}{}, iou {:.2f}{}, "
                 "max_distance {}{} | built in {:.1f} ms | previous {}",
                 event, entry.id, entry.name, entry.path, input, detector.provider(),
                 entry.device, detector.get_class_count(),
                 to_string(detector.class_name_source()), preset,
                 describe(settings.params.classes, detector.class_names()),
                 settings.params.conf_threshold, from_flag("--conf"),
                 settings.params.iou_threshold, from_flag("--iou"), max_distance,
                 from_flag("--max-distance"), model.build_ms,
                 previous.empty() ? "none" : "'" + previous + "'");
}

struct Totals {
    int first_frame = 0;
    int frames = 0;
    int frames_with_target = 0;
    double inference_ms = 0.0;

    void add(double ms, bool target) {
        ++frames;
        inference_ms += ms;
        frames_with_target += target ? 1 : 0;
    }
};

// Printed when a model is swapped out, and for the last model at the end.
void print_model_totals(const ActiveModel& model, const Totals& totals) {
    std::printf("\nmodel %s: frames %d-%d (%d, %s)\n", model.entry.id.c_str(), totals.first_frame,
                totals.first_frame + totals.frames - 1, totals.frames,
                model.detector->provider().c_str());
    if (totals.frames == 0) {
        std::printf("  no frames\n\n");
        return;
    }
    // get_avg_inference_ms() covers this detector's last 60 calls, all of
    // them on this model's frames.
    std::printf("  avg inference_ms: %.2f over all frames, %.2f over the last %d\n",
                totals.inference_ms / totals.frames, model.detector->get_avg_inference_ms(),
                std::min(totals.frames, 60));
    std::printf("  target found:     %d / %d frames (%.1f%%)\n\n", totals.frames_with_target,
                totals.frames, 100.0 * totals.frames_with_target / totals.frames);
}

bool open_writer(cv::VideoWriter& writer, const std::string& path, double fps, cv::Size size) {
    // mp4v needs OpenCV's FFmpeg backend; the H.264 codes cover Media
    // Foundation-only builds on Windows.
    for (const int fourcc : {cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                             cv::VideoWriter::fourcc('a', 'v', 'c', '1'),
                             cv::VideoWriter::fourcc('H', '2', '6', '4')}) {
        if (writer.open(path, fourcc, fps, size)) {
            return true;
        }
    }
    return false;
}

void put_outlined_text(cv::Mat& image, const std::string& text, cv::Point origin, double scale) {
    cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 3,
                cv::LINE_AA);
    cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255),
                1, cv::LINE_AA);
}

void draw_annotations(cv::Mat& image, const std::vector<Detection>& detections,
                      const std::optional<Detection>& target,
                      const std::vector<std::string>& class_names, const std::string& model_id,
                      cv::Point center, int max_distance, double inference_ms) {
    const cv::Scalar green(0, 200, 0);
    const cv::Scalar red(0, 0, 255);
    const cv::Scalar yellow(0, 220, 255);

    // Selection area and frame center.
    cv::circle(image, center, max_distance, yellow, 1, cv::LINE_AA);
    cv::drawMarker(image, center, yellow, cv::MARKER_CROSS, 20, 1, cv::LINE_AA);

    for (const Detection& detection : detections) {
        cv::rectangle(image, detection.bbox, green, 2);

        const bool known = detection.class_id >= 0 &&
                           static_cast<std::size_t>(detection.class_id) < class_names.size();
        char label[128];
        std::snprintf(label, sizeof(label), "%s %.2f",
                      known ? class_names[static_cast<std::size_t>(detection.class_id)].c_str()
                            : std::to_string(detection.class_id).c_str(),
                      static_cast<double>(detection.confidence));
        int baseline = 0;
        const cv::Size text_size =
            cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        // Above the box, kept inside the image.
        const cv::Point origin(
            std::max(0, std::min(detection.bbox.x, image.cols - text_size.width - 4)),
            std::max(detection.bbox.y - 4, text_size.height + 4));
        cv::rectangle(image,
                      cv::Rect(origin.x, origin.y - text_size.height - 2, text_size.width + 4,
                               text_size.height + baseline + 4),
                      green, cv::FILLED);
        cv::putText(image, label, origin + cv::Point(2, 0), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }

    if (target) {
        cv::rectangle(image, target->bbox, red, 3);
        cv::line(image, center, target->center, red, 2, cv::LINE_AA);
        cv::circle(image, target->center, 5, red, cv::FILLED, cv::LINE_AA);
    }

    char status[256];
    if (target) {
        std::snprintf(status, sizeof(status),
                      "%s | inference %.1f ms | %zu detections | target (%d, %d)",
                      model_id.c_str(), inference_ms, detections.size(), target->center.x,
                      target->center.y);
    } else {
        std::snprintf(status, sizeof(status), "%s | inference %.1f ms | %zu detections | no target",
                      model_id.c_str(), inference_ms, detections.size());
    }
    put_outlined_text(image, status, cv::Point(10, 25), 0.6);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parse_args(argc, argv, options)) {
        print_usage(argv[0]);
        return 2;
    }

    std::vector<ModelEntry> models;
    std::vector<Preset> presets;
    try {
        if (!options.models_path.empty()) {
            models = load_models(options.models_path);
        }
        if (!options.presets_path.empty()) {
            presets = load_presets(options.presets_path, models);
        }
    } catch (const std::exception& e) {
        spdlog::critical("{}", e.what());
        return 1;
    }
    // Every switch target must exist before the run starts, not fail halfway.
    for (const SwitchAt& switch_at : options.switches) {
        const bool found = switch_at.preset ? find_preset(presets, switch_at.target) != nullptr
                                            : find_model(models, switch_at.target) != nullptr;
        if (!found) {
            spdlog::critical("--switch-at {}: no {} '{}' in {}", switch_at.text,
                             switch_at.preset ? "preset" : "model", switch_at.target,
                             switch_at.preset ? options.presets_path : options.models_path);
            return 2;
        }
    }

    SwitchRequest startup;
    if (!options.preset_name.empty()) {
        const Preset* preset = find_preset(presets, options.preset_name);
        if (preset == nullptr) {
            spdlog::critical("no preset '{}' in {}", options.preset_name, options.presets_path);
            return 2;
        }
        // load_presets() checked that the model exists.
        startup.model = with_flags(*find_model(models, preset->model_id), options);
        startup.preset = *preset;
    } else if (!options.model_id.empty()) {
        const ModelEntry* model = find_model(models, options.model_id);
        if (model == nullptr) {
            spdlog::critical("no model '{}' in {}", options.model_id, options.models_path);
            return 2;
        }
        startup.model = with_flags(*model, options);
    } else {
        startup.model = entry_for_path(options);
    }

    // The first model is built here; switches build on the worker thread.
    SwitchResult first = ModelSwitcher::build(startup);
    if (!first.model) {
        spdlog::critical("{}", first.error);
        return 1;
    }
    std::unique_ptr<ActiveModel> active = std::move(first.model);
    RunSettings settings = settings_for(options, first.preset, std::move(first.classes));
    log_active("startup", *active, settings, options, "");

    cv::VideoCapture capture(options.video_path);
    if (!capture.isOpened()) {
        spdlog::critical("cannot open video '{}'", options.video_path);
        return 1;
    }
    double fps = capture.get(cv::CAP_PROP_FPS);
    if (!(fps > 0.0 && fps < 1000.0)) {
        fps = 30.0;
    }

    const std::filesystem::path output_path = std::filesystem::u8path(options.output_path);
    if (output_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(output_path.parent_path(), ec);
        if (ec) {
            spdlog::critical("cannot create '{}': {}", output_path.parent_path().u8string(),
                             ec.message());
            return 1;
        }
    }

    ModelSwitcher switcher;
    // The switch the worker is building for, until its result is taken.
    struct Pending {
        std::string text;
        int frame = 0;
    };
    std::optional<Pending> pending;
    std::size_t next_switch = 0;

    cv::VideoWriter writer;
    cv::Size frame_size;
    cv::Mat frame;
    cv::Mat annotated;
    int frame_count = 0;
    Totals totals;      // the current model's frames
    Totals run_totals;  // every frame
    int swaps = 0;
    int preset_changes = 0;
    int failed_switches = 0;

    while ((options.max_frames <= 0 || frame_count < options.max_frames) && capture.read(frame) &&
           !frame.empty()) {
        if (!writer.isOpened()) {
            // Opened on the first frame: some sources report no size before it.
            frame_size = frame.size();
            if (!open_writer(writer, options.output_path, fps, frame_size)) {
                spdlog::critical("cannot write video '{}' (no usable codec)",
                                 options.output_path);
                return 1;
            }
        }

        // Switches due before this frame, in command-line order.
        while (next_switch < options.switches.size() &&
               options.switches[next_switch].frame <= frame_count) {
            const SwitchAt& switch_at = options.switches[next_switch++];
            std::optional<Preset> preset;
            ModelEntry entry;
            if (switch_at.preset) {
                preset = *find_preset(presets, switch_at.target);
                entry = with_flags(*find_model(models, preset->model_id), options);
            } else {
                entry = with_flags(*find_model(models, switch_at.target), options);
            }

            if (pending) {
                spdlog::info("frame {}: switch {} replaces switch {} (requested at frame {})",
                             frame_count, switch_at.text, pending->text, pending->frame);
            }
            if (preset && is_running(*active, entry)) {
                // Same model: no build. Drop an older switch still building,
                // or it would land after this one.
                switcher.cancel();
                pending.reset();
                try {
                    ClassFilter classes =
                        resolve_target_classes(*preset, active->detector->class_names());
                    settings = settings_for(options, preset, std::move(classes));
                    ++preset_changes;
                    log_active("frame " + std::to_string(frame_count) + ", switch " +
                                   switch_at.text,
                               *active, settings, options, active->entry.id);
                } catch (const std::exception& e) {
                    ++failed_switches;
                    spdlog::error("frame {}: switch {} failed: {}; keeping preset {}",
                                  frame_count, switch_at.text, e.what(),
                                  settings.preset ? settings.preset->name : "none");
                }
            } else {
                spdlog::info("frame {}: switch {}: building model '{}' on the worker thread",
                             frame_count, switch_at.text, entry.id);
                switcher.request({std::move(entry), std::move(preset)});
                pending = Pending{switch_at.text, frame_count};
            }
        }

        // Frame boundary: swap in a finished build. Nothing else holds the
        // current model, so it can be retired here.
        if (std::optional<SwitchResult> result = switcher.take_result()) {
            const std::string text = pending ? pending->text : result->model_id;
            const int requested_at = pending ? pending->frame : -1;
            pending.reset();
            if (result->model) {
                print_model_totals(*active, totals);
                const std::string previous = active->entry.id;
                switcher.retire(std::exchange(active, std::move(result->model)));
                settings = settings_for(options, result->preset, std::move(result->classes));
                totals = Totals{};
                totals.first_frame = frame_count;
                ++swaps;
                log_active("frame " + std::to_string(frame_count) + ", switch " + text +
                               " requested at frame " + std::to_string(requested_at),
                           *active, settings, options, previous);
            } else {
                ++failed_switches;
                spdlog::error("frame {}: switch {} (requested at frame {}) failed: {}; still "
                              "running '{}'",
                              frame_count, text, requested_at, result->error, active->entry.id);
            }
        }

        const cv::Point center(frame.cols / 2, frame.rows / 2);
        const int max_distance = settings.max_distance >= 0
                                     ? settings.max_distance
                                     : std::min(frame.cols, frame.rows) / 2;

        const auto start = std::chrono::steady_clock::now();
        std::vector<Detection> detections;
        try {
            detections = active->detector->infer(frame, settings.params);
        } catch (const std::exception& e) {
            // Settings are checked when they change, so this is a bug.
            spdlog::critical("frame {}: {}", frame_count, e.what());
            return 1;
        }
        const double inference_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        const std::optional<Detection> target =
            OnnxDetector::select_target(detections, center, max_distance);

        totals.add(inference_ms, target.has_value());
        run_totals.add(inference_ms, target.has_value());

        frame.copyTo(annotated);
        draw_annotations(annotated, detections, target, active->detector->class_names(),
                         active->entry.id, center, max_distance, inference_ms);
        if (annotated.size() != frame_size) {
            cv::resize(annotated, annotated, frame_size);
        }
        writer.write(annotated);

        if (target) {
            std::printf("frame %5d  inference_ms %8.2f  detections %3zu  target (%d, %d)  "
                        "model %s\n",
                        frame_count, inference_ms, detections.size(), target->center.x,
                        target->center.y, active->entry.id.c_str());
        } else {
            std::printf("frame %5d  inference_ms %8.2f  detections %3zu  target none  model %s\n",
                        frame_count, inference_ms, detections.size(), active->entry.id.c_str());
        }
        std::fflush(stdout);
        ++frame_count;
    }
    writer.release();

    if (frame_count == 0) {
        spdlog::critical("no frames read from '{}'", options.video_path);
        return 1;
    }
    if (pending) {
        spdlog::warn("switch {} (requested at frame {}) was still building when the run ended; "
                     "discarding it",
                     pending->text, pending->frame);
        switcher.cancel();
    }
    for (; next_switch < options.switches.size(); ++next_switch) {
        spdlog::warn("switch {} never ran: the run ended after {} frames",
                     options.switches[next_switch].text, frame_count);
    }

    print_model_totals(*active, totals);
    std::printf("frames:           %d (%d model swap%s, %d preset change%s, %d failed switch%s)\n",
                frame_count, swaps, swaps == 1 ? "" : "s", preset_changes,
                preset_changes == 1 ? "" : "s", failed_switches,
                failed_switches == 1 ? "" : "es");
    std::printf("avg inference_ms: %.2f over all frames\n", run_totals.inference_ms / frame_count);
    std::printf("target found:     %d / %d frames (%.1f%%)\n", run_totals.frames_with_target,
                frame_count, 100.0 * run_totals.frames_with_target / frame_count);
    std::printf("output:           %s\n", options.output_path.c_str());
    return 0;
}
