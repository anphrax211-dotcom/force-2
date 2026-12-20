// Test harness for OnnxDetector: runs a YOLO ONNX model over a video file,
// selects the detection nearest the frame center in each frame, and writes an
// annotated copy of the video.
//
// Usage: test_detector <model.onnx> <video> [options]   (see print_usage)

#include "detector.hpp"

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
#include <string>
#include <system_error>
#include <vector>

namespace {

struct Options {
    std::string model_path;
    std::string video_path;
    std::string output_path = "reports/test_detector_output.mp4";
    std::string names_path;
    std::string device = "cuda";
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
    int input_size = 640;
    int max_distance = -1;  // -1: half the shorter frame side
    int max_frames = 0;     // 0: the whole video
};

void print_usage(const char* program) {
    std::printf(
        "Usage: %s <model.onnx> <video> [options]\n"
        "\n"
        "Options:\n"
        "  --conf <float>        confidence threshold (default 0.25)\n"
        "  --iou <float>         NMS IoU threshold (default 0.45)\n"
        "  --size <int>          model input size (default 640)\n"
        "  --device <cuda|cpu>   execution provider (default cuda, falls back to cpu)\n"
        "  --names <file>        class names, one per line (default: from the model)\n"
        "  --max-distance <px>   target radius around the frame center\n"
        "                        (default: half the shorter frame side)\n"
        "  --max-frames <n>      stop after n frames (default: the whole video)\n"
        "  --output <path>       annotated video (default reports/test_detector_output.mp4)\n",
        program);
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
            } else {
                std::fprintf(stderr, "error: unknown option %s\n", arg.c_str());
                return false;
            }
        } catch (const std::exception&) {
            std::fprintf(stderr, "error: bad value for %s: %s\n", arg.c_str(), value.c_str());
            return false;
        }
    }
    if (positional.size() != 2) {
        std::fprintf(stderr, "error: expected <model.onnx> and <video>\n");
        return false;
    }
    options.model_path = positional[0];
    options.video_path = positional[1];
    return true;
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
                      const std::vector<std::string>& class_names, cv::Point center,
                      int max_distance, double inference_ms) {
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

    char status[160];
    if (target) {
        std::snprintf(status, sizeof(status), "inference %.1f ms | %zu detections | target (%d, %d)",
                      inference_ms, detections.size(), target->center.x, target->center.y);
    } else {
        std::snprintf(status, sizeof(status), "inference %.1f ms | %zu detections | no target",
                      inference_ms, detections.size());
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

    std::unique_ptr<OnnxDetector> detector;
    try {
        std::vector<std::string> names;
        if (!options.names_path.empty()) {
            names = OnnxDetector::load_class_names(options.names_path);
        }
        detector = std::make_unique<OnnxDetector>(options.model_path, options.conf_threshold,
                                                  options.iou_threshold, options.input_size,
                                                  options.device, std::move(names));
    } catch (const std::exception& e) {
        spdlog::critical("{}", e.what());
        return 1;
    }
    const std::vector<std::string> class_names = detector->get_class_names();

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

    cv::VideoWriter writer;
    cv::Size frame_size;
    cv::Mat frame;
    cv::Mat annotated;
    int frame_count = 0;
    int frames_with_target = 0;
    double total_inference_ms = 0.0;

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

        const cv::Point center(frame.cols / 2, frame.rows / 2);
        const int max_distance = options.max_distance >= 0
                                     ? options.max_distance
                                     : std::min(frame.cols, frame.rows) / 2;

        const auto start = std::chrono::steady_clock::now();
        const std::vector<Detection> detections = detector->infer(frame);
        const double inference_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        const std::optional<Detection> target =
            OnnxDetector::select_target(detections, center, max_distance);

        total_inference_ms += inference_ms;
        if (target) {
            ++frames_with_target;
        }

        frame.copyTo(annotated);
        draw_annotations(annotated, detections, target, class_names, center, max_distance,
                         inference_ms);
        if (annotated.size() != frame_size) {
            cv::resize(annotated, annotated, frame_size);
        }
        writer.write(annotated);

        if (target) {
            std::printf("frame %5d  inference_ms %8.2f  detections %3zu  target (%d, %d)\n",
                        frame_count, inference_ms, detections.size(), target->center.x,
                        target->center.y);
        } else {
            std::printf("frame %5d  inference_ms %8.2f  detections %3zu  target none\n",
                        frame_count, inference_ms, detections.size());
        }
        std::fflush(stdout);
        ++frame_count;
    }
    writer.release();

    if (frame_count == 0) {
        spdlog::critical("no frames read from '{}'", options.video_path);
        return 1;
    }

    const std::size_t window = std::min<std::size_t>(static_cast<std::size_t>(frame_count), 60);
    std::printf("\n");
    std::printf("frames:           %d (%s)\n", frame_count, detector->provider().c_str());
    std::printf("avg inference_ms: %.2f over all frames, %.2f over the last %zu\n",
                total_inference_ms / frame_count, detector->get_avg_inference_ms(), window);
    std::printf("target found:     %d / %d frames (%.1f%%)\n", frames_with_target, frame_count,
                100.0 * frames_with_target / frame_count);
    std::printf("output:           %s\n", options.output_path.c_str());
    return 0;
}
