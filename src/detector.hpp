#pragma once

#include "detection_params.hpp"
#include "types.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Where OnnxDetector's class names came from.
enum class ClassNameSource {
    Given,      // the class_names constructor argument (e.g. a names file)
    Metadata,   // the model's "names" metadata
    Generated,  // none available: every name is class_<id>
    Partial,    // given or metadata names covered only some classes; the rest are class_<id>
};
// "given", "metadata", "generated" or "partial".
const char* to_string(ClassNameSource source);

// YOLO object detector on ONNX Runtime.
//
// Supports Ultralytics-style detection heads (YOLOv8, YOLO11 and alike): one
// float32 input [1, 3, S, S] and a first output of [1, 4 + nc, N] or
// [1, N, 4 + nc], holding cx, cy, w, h in input pixels followed by nc class
// scores. There is no objectness column, and NMS is not part of the graph.
//
// Not thread-safe: infer() reuses internal buffers and updates the timing
// window. Use one instance per thread.
class OnnxDetector {
public:
    // Maps frame pixels to model input pixels: input = frame * ratio + pad.
    struct LetterboxInfo {
        float ratio = 1.0f;
        float pad_x = 0.0f;
        float pad_y = 0.0f;
    };

    // device: "cuda" (NVIDIA), "dml" (DirectML: any DirectX 12 GPU on
    // Windows, AMD and Intel included) or "cpu". "cuda" and "dml" fall back
    // to the CPU, with a warning, when the ONNX Runtime build lacks their
    // execution provider or it fails to start (e.g. no suitable GPU).
    // input_size is replaced by the model's own size when the model has a
    // fixed input shape.
    // class_names: one per class id. When empty, the names come from the
    // model's "names" metadata (Ultralytics exports carry it), else they are
    // "class_<id>".
    //
    // Throws std::invalid_argument for bad arguments and std::runtime_error
    // when the model cannot be loaded or is not a supported YOLO model.
    OnnxDetector(std::string model_path, float conf_threshold, float iou_threshold,
                 int input_size = 640, std::string device = "cuda",
                 std::vector<std::string> class_names = {});

    // Detects objects in an 8-bit BGR frame (BGRA and grayscale are converted).
    // Returns detections in frame coordinates, most confident first. On an
    // ONNX Runtime or OpenCV error, logs it and returns an empty vector.
    //
    // params.classes restricts which classes count: each anchor is scored by
    // its best allowed class, so an anchor whose overall best class is
    // filtered out still yields a detection if an allowed class scores above
    // the threshold. Throws std::invalid_argument if a threshold is outside
    // [0, 1] or the filter names a class id the model does not have.
    std::vector<Detection> infer(const cv::Mat& frame, const DetectionParams& params);
    // Every class, with the thresholds given to the constructor.
    std::vector<Detection> infer(const cv::Mat& frame);

    // The detection whose center is nearest to screen_center, if it is at most
    // max_distance pixels away. On a tie, the earlier detection in the list
    // wins: for infer()'s output, the more confident one.
    static std::optional<Detection> select_target(const std::vector<Detection>& detections,
                                                  cv::Point screen_center, int max_distance);

    // Mean wall time of the last 60 successful infer() calls (preprocess,
    // inference and postprocess), in milliseconds. 0 before the first call.
    double get_avg_inference_ms() const;

    // Final once the constructor returns, also for models whose output shape
    // is not fixed (the warm-up inference settles it).
    int get_class_count() const;
    std::vector<std::string> get_class_names() const;
    // One name per class id; valid as long as the detector.
    const std::vector<std::string>& class_names() const { return class_names_; }
    ClassNameSource class_name_source() const { return class_name_source_; }

    // "CUDAExecutionProvider", "DmlExecutionProvider" or "CPUExecutionProvider".
    const std::string& provider() const { return provider_; }

    // Whether this ONNX Runtime build has the execution provider for `device`
    // ("cpu", "cuda" or "dml"); false for any other name. A provider that is
    // there can still fail to start, e.g. without a suitable GPU: the
    // constructor then falls back to the CPU.
    static bool device_available(const std::string& device);
    int input_size() const { return input_size_; }

    // Reads class names from a text file, one per line (as in coco.names).
    // Blank lines are skipped. Throws std::runtime_error if the file cannot
    // be read or holds no names.
    static std::vector<std::string> load_class_names(const std::string& path);

private:
    static constexpr std::size_t kTimingWindow = 60;

    // provider: one of the execution provider names provider() reports.
    void load_model(const char* provider);
    void read_model_info();
    void reconcile_class_names(int num_classes);

    // Letterboxes the frame into input_tensor_ (float32 NCHW, RGB, 0-1) and
    // returns the transform needed to map boxes back.
    LetterboxInfo preprocess(const cv::Mat& frame);
    std::vector<Ort::Value> run();
    std::vector<Detection> postprocess(const Ort::Value& output, const LetterboxInfo& letterbox,
                                       cv::Size frame_size, const DetectionParams& params);
    void record_timing(double ms);

    std::string model_path_;
    float conf_threshold_;
    float iou_threshold_;
    int input_size_;
    std::string device_;
    std::vector<std::string> class_names_;
    ClassNameSource class_name_source_;
    int num_classes_ = 0;
    bool filter_range_error_logged_ = false;

    // env_ must outlive session_: members are destroyed in reverse order.
    Ort::Env env_;
    Ort::MemoryInfo memory_info_;
    std::unique_ptr<Ort::Session> session_;
    std::string provider_;
    std::string input_name_;
    std::string output_name_;
    std::vector<std::int64_t> input_shape_;
    std::vector<std::int64_t> output_shape_;

    // Buffers reused across frames.
    cv::Mat bgr_;
    cv::Mat letterbox_;
    cv::Mat float_image_;
    std::vector<float> input_tensor_;
    std::vector<float> best_scores_;
    std::vector<int> best_classes_;
    std::vector<cv::Rect> boxes_;
    std::vector<cv::Rect> nms_boxes_;
    std::vector<float> scores_;
    std::vector<int> class_ids_;
    std::vector<int> keep_;

    std::array<double, kTimingWindow> timings_ms_{};
    std::size_t timing_next_ = 0;
    std::size_t timing_count_ = 0;
};
