#include "detector.hpp"

#include <opencv2/dnn/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace {

constexpr const char* kCudaProvider = "CUDAExecutionProvider";
constexpr const char* kDmlProvider = "DmlExecutionProvider";
constexpr const char* kCpuProvider = "CPUExecutionProvider";

// Letterbox padding gray, as used by Ultralytics.
const cv::Scalar kPadColor(114, 114, 114);

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

std::string to_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

std::string shape_to_string(const std::vector<std::int64_t>& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += shape[i] < 0 ? "?" : std::to_string(shape[i]);
    }
    return out + "]";
}

std::string names_preview(const std::vector<std::string>& names) {
    std::string out;
    const std::size_t shown = std::min<std::size_t>(names.size(), 3);
    for (std::size_t i = 0; i < shown; ++i) {
        out += (i > 0 ? ", " : "") + names[i];
    }
    if (names.size() > shown) {
        out += ", ...";
    }
    return out;
}

bool provider_available(const char* provider) {
    const std::vector<std::string> providers = Ort::GetAvailableProviders();
    return std::find(providers.begin(), providers.end(), provider) != providers.end();
}

// The execution provider for a GPU device: "cuda" or "dml".
const char* gpu_provider(const std::string& device) {
    return device == "dml" ? kDmlProvider : kCudaProvider;
}

// Anchor points of a stride 8/16/32 head: 8400 for a 640 input.
std::int64_t expected_anchor_count(int input_size) {
    std::int64_t total = 0;
    for (const int stride : {8, 16, 32}) {
        const std::int64_t cells = input_size / stride;
        total += cells * cells;
    }
    return total;
}

// True for [1, 4 + nc, N] (the Ultralytics default), false for [1, N, 4 + nc].
bool is_channels_first(std::int64_t dim1, std::int64_t dim2, int input_size) {
    const std::int64_t anchors = expected_anchor_count(input_size);
    if (dim2 == anchors && dim1 != anchors) {
        return true;
    }
    if (dim1 == anchors && dim2 != anchors) {
        return false;
    }
    // Other heads: the anchor count is the larger dimension.
    return dim1 <= dim2;
}

// Ultralytics stores the names as a Python dict literal:
// {0: 'person', 1: 'bicycle', ...}
std::vector<std::string> class_names_from_metadata(Ort::Session& session) {
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::ModelMetadata metadata = session.GetModelMetadata();
    const Ort::AllocatedStringPtr value =
        metadata.LookupCustomMetadataMapAllocated("names", allocator);
    if (!value) {
        return {};
    }

    const std::string text = value.get();
    static const std::regex entry(R"re((\d{1,6})\s*:\s*(?:'([^']*)'|"([^"]*)"))re");
    std::vector<std::string> names;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), entry);
         it != std::sregex_iterator(); ++it) {
        const std::smatch& match = *it;
        const auto id = static_cast<std::size_t>(std::stoul(match[1].str()));
        if (names.size() <= id) {
            names.resize(id + 1);
        }
        names[id] = match[2].matched ? match[2].str() : match[3].str();
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (names[i].empty()) {
            names[i] = "class_" + std::to_string(i);
        }
    }
    return names;
}

}  // namespace

const char* to_string(ClassNameSource source) {
    switch (source) {
        case ClassNameSource::Given: return "given";
        case ClassNameSource::Metadata: return "metadata";
        case ClassNameSource::Generated: return "generated";
        case ClassNameSource::Partial: return "partial";
    }
    return "unknown";
}

OnnxDetector::OnnxDetector(std::string model_path, float conf_threshold, float iou_threshold,
                           int input_size, std::string device,
                           std::vector<std::string> class_names)
    : model_path_(std::move(model_path)),
      conf_threshold_(conf_threshold),
      iou_threshold_(iou_threshold),
      input_size_(input_size),
      device_(to_lower(std::move(device))),
      class_names_(std::move(class_names)),
      class_name_source_(class_names_.empty() ? ClassNameSource::Generated
                                              : ClassNameSource::Given),
      env_(ORT_LOGGING_LEVEL_WARNING, "OnnxDetector"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (!(conf_threshold_ >= 0.0f && conf_threshold_ <= 1.0f)) {
        throw std::invalid_argument("OnnxDetector: conf_threshold must be in [0, 1], got " +
                                    std::to_string(conf_threshold_));
    }
    if (!(iou_threshold_ >= 0.0f && iou_threshold_ <= 1.0f)) {
        throw std::invalid_argument("OnnxDetector: iou_threshold must be in [0, 1], got " +
                                    std::to_string(iou_threshold_));
    }
    if (input_size_ <= 0) {
        throw std::invalid_argument("OnnxDetector: input_size must be positive, got " +
                                    std::to_string(input_size_));
    }
    if (device_ != "cuda" && device_ != "dml" && device_ != "cpu") {
        throw std::invalid_argument(
            "OnnxDetector: device must be \"cuda\", \"dml\" or \"cpu\", got \"" + device_ +
            "\"");
    }

    std::error_code ec;
    if (!std::filesystem::is_regular_file(std::filesystem::u8path(model_path_), ec)) {
        throw std::runtime_error("OnnxDetector: model file not found: " + model_path_);
    }

    if (device_ != "cpu") {
        const char* provider = gpu_provider(device_);
        if (provider_available(provider)) {
            try {
                load_model(provider);
            } catch (const Ort::Exception& e) {
                spdlog::warn("OnnxDetector: could not use {} ({}); falling back to the CPU",
                             provider, e.what());
                session_.reset();
            }
        } else {
            spdlog::warn(
                "OnnxDetector: device \"{}\" requested, but this ONNX Runtime build has no {}; "
                "using the CPU",
                device_, provider);
        }
    }
    if (!session_) {
        try {
            load_model(kCpuProvider);
        } catch (const Ort::Exception& e) {
            throw std::runtime_error("OnnxDetector: failed to load model '" + model_path_ +
                                     "': " + e.what());
        }
    }

    spdlog::info("OnnxDetector: loaded '{}' with {}", model_path_, provider_);
    spdlog::info("OnnxDetector: input '{}' {}, output '{}' {}", input_name_,
                 shape_to_string(input_shape_), output_name_, shape_to_string(output_shape_));
    // The thresholds are infer(frame)'s; infer(frame, params) uses its own.
    spdlog::info("OnnxDetector: {} classes ({}, names {}); input size {}; default conf {}, iou {}",
                 num_classes_, names_preview(class_names_), to_string(class_name_source_),
                 input_size_, conf_threshold_, iou_threshold_);
}

bool OnnxDetector::device_available(const std::string& device) {
    if (device == "cpu") {
        return true;
    }
    if (device == "cuda" || device == "dml") {
        return provider_available(gpu_provider(device));
    }
    return false;
}

void OnnxDetector::load_model(const char* provider) {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    const std::string name = provider;
    if (name == kCudaProvider) {
        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        options.AppendExecutionProvider_CUDA(cuda_options);
    } else if (name == kDmlProvider) {
        // DirectML supports neither memory patterns nor parallel execution.
        options.DisableMemPattern();
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        // The fastest GPU, so a laptop's discrete card wins over the
        // integrated one. A machine with only a software adapter has none:
        // DirectML refuses those, and the caller falls back to the CPU.
        options.AppendExecutionProvider(
            "DML", {{"performance_preference", "high_performance"}, {"device_filter", "gpu"}});
    }

    // ORTCHAR_T is wchar_t on Windows: path::c_str() gives the right type on
    // every platform, and u8path keeps non-ASCII paths intact.
    const std::filesystem::path path = std::filesystem::u8path(model_path_);
    session_ = std::make_unique<Ort::Session>(env_, path.c_str(), options);
    provider_ = name;
    read_model_info();

    // The first run is far slower than the rest (allocations, CUDA and cuDNN
    // or DirectML setup). Running it here keeps it out of the timing window, and a
    // provider that loads but cannot run fails here, where the caller can
    // still fall back to the CPU.
    const auto size = static_cast<std::size_t>(input_size_);
    input_tensor_.assign(3 * size * size, 0.0f);
    const auto start = std::chrono::steady_clock::now();
    const std::vector<Ort::Value> outputs = run();
    spdlog::info("OnnxDetector: warm-up inference took {:.1f} ms", ms_since(start));

    // Settle the class count and names from the warm-up output. For a model
    // whose output shape is not fixed, read_model_info() could not, and the
    // names would otherwise stay incomplete until the first infer(). The
    // warm-up input has the size every frame is letterboxed to, so later
    // outputs have this same shape.
    const std::vector<std::int64_t> shape = outputs.front().GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
        throw std::runtime_error("OnnxDetector: model '" + model_path_ + "' produced output shape " +
                                 shape_to_string(shape) + ", not [1, 4 + classes, anchors] or "
                                 "[1, anchors, 4 + classes]");
    }
    const std::int64_t channels =
        is_channels_first(shape[1], shape[2], input_size_) ? shape[1] : shape[2];
    if (channels < 5) {
        throw std::runtime_error("OnnxDetector: model '" + model_path_ + "' output shape " +
                                 shape_to_string(shape) + " has no class scores");
    }
    reconcile_class_names(static_cast<int>(channels - 4));
}

void OnnxDetector::read_model_info() {
    if (session_->GetInputCount() != 1) {
        throw std::runtime_error("OnnxDetector: expected a model with 1 input, '" + model_path_ +
                                 "' has " + std::to_string(session_->GetInputCount()));
    }
    if (session_->GetOutputCount() < 1) {
        throw std::runtime_error("OnnxDetector: model '" + model_path_ + "' has no outputs");
    }

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_->GetInputNameAllocated(0, allocator).get();
    output_name_ = session_->GetOutputNameAllocated(0, allocator).get();

    const std::string half_hint =
        " Export the model in float32 (Ultralytics: half=False).";

    const Ort::TypeInfo input_type = session_->GetInputTypeInfo(0);
    if (input_type.GetONNXType() != ONNX_TYPE_TENSOR) {
        throw std::runtime_error("OnnxDetector: model input '" + input_name_ + "' is not a tensor");
    }
    const auto input_info = input_type.GetTensorTypeAndShapeInfo();
    if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("OnnxDetector: model input '" + input_name_ +
                                 "' is not float32." + half_hint);
    }
    input_shape_ = input_info.GetShape();
    if (input_shape_.size() != 4 || input_shape_[0] > 1 ||
        (input_shape_[1] > 0 && input_shape_[1] != 3)) {
        throw std::runtime_error("OnnxDetector: model input shape " +
                                 shape_to_string(input_shape_) + " is not [1, 3, H, W]");
    }

    const std::int64_t height = input_shape_[2];
    const std::int64_t width = input_shape_[3];
    if (height > 0 && width > 0 && height != width) {
        throw std::runtime_error("OnnxDetector: model input shape " +
                                 shape_to_string(input_shape_) +
                                 " is not square; only S x S inputs are supported");
    }
    const std::int64_t fixed_size = std::max(height, width);  // -1 when dynamic
    if (fixed_size > 0) {
        if (fixed_size != input_size_) {
            spdlog::warn("OnnxDetector: the model has a fixed {}x{} input; using it instead of "
                         "input_size {}",
                         fixed_size, fixed_size, input_size_);
            input_size_ = static_cast<int>(fixed_size);
        }
    } else if (input_size_ % 32 != 0) {
        throw std::invalid_argument(
            "OnnxDetector: input_size must be a multiple of 32 (the YOLO stride), got " +
            std::to_string(input_size_));
    }

    const Ort::TypeInfo output_type = session_->GetOutputTypeInfo(0);
    if (output_type.GetONNXType() != ONNX_TYPE_TENSOR) {
        throw std::runtime_error("OnnxDetector: model output '" + output_name_ +
                                 "' is not a tensor");
    }
    const auto output_info = output_type.GetTensorTypeAndShapeInfo();
    if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("OnnxDetector: model output '" + output_name_ +
                                 "' is not float32." + half_hint);
    }
    output_shape_ = output_info.GetShape();
    if (output_shape_.size() != 3) {
        throw std::runtime_error("OnnxDetector: model output shape " +
                                 shape_to_string(output_shape_) +
                                 " is not a YOLO detection head ([1, 4 + classes, anchors] or "
                                 "[1, anchors, 4 + classes])");
    }

    if (class_names_.empty()) {
        class_names_ = class_names_from_metadata(*session_);
        if (!class_names_.empty()) {
            class_name_source_ = ClassNameSource::Metadata;
        }
    }

    const std::int64_t dim1 = output_shape_[1];
    const std::int64_t dim2 = output_shape_[2];
    if (dim1 > 0 && dim2 > 0) {
        const std::int64_t channels = is_channels_first(dim1, dim2, input_size_) ? dim1 : dim2;
        if (channels < 5) {
            throw std::runtime_error("OnnxDetector: model output shape " +
                                     shape_to_string(output_shape_) +
                                     " has no class scores");
        }
        reconcile_class_names(static_cast<int>(channels - 4));
    } else {
        // Output shape not fixed: load_model() settles the class count from
        // the warm-up output.
        num_classes_ = static_cast<int>(class_names_.size());
    }
}

void OnnxDetector::reconcile_class_names(int num_classes) {
    const auto count = static_cast<std::size_t>(num_classes);
    if (!class_names_.empty() && class_names_.size() != count) {
        spdlog::warn("OnnxDetector: the model predicts {} classes but {} class names were given; {}",
                     num_classes, class_names_.size(),
                     class_names_.size() < count ? "naming the rest class_<id>"
                                                 : "ignoring the extra names");
    }
    if (class_names_.size() > count) {
        class_names_.resize(count);
    }
    if (class_names_.size() < count) {
        class_name_source_ =
            class_names_.empty() ? ClassNameSource::Generated : ClassNameSource::Partial;
    }
    for (std::size_t i = class_names_.size(); i < count; ++i) {
        class_names_.push_back("class_" + std::to_string(i));
    }
    num_classes_ = num_classes;
}

std::vector<Detection> OnnxDetector::infer(const cv::Mat& frame) {
    return infer(frame, DetectionParams{conf_threshold_, iou_threshold_, ClassFilter()});
}

std::vector<Detection> OnnxDetector::infer(const cv::Mat& frame, const DetectionParams& params) {
    validate(params);
    if (!params.classes.all() && params.classes.ids().back() >= num_classes_) {
        // ids() is sorted, so its last id is the largest.
        throw std::invalid_argument("OnnxDetector: class filter id " +
                                    std::to_string(params.classes.ids().back()) +
                                    " is outside the model's " + std::to_string(num_classes_) +
                                    " classes");
    }
    if (frame.empty()) {
        spdlog::warn("OnnxDetector: infer() was given an empty frame");
        return {};
    }
    if (frame.depth() != CV_8U ||
        (frame.channels() != 1 && frame.channels() != 3 && frame.channels() != 4)) {
        spdlog::error("OnnxDetector: unsupported frame (depth {}, {} channels); expected 8-bit "
                      "BGR, BGRA or grayscale",
                      frame.depth(), frame.channels());
        return {};
    }

    const auto start = std::chrono::steady_clock::now();
    try {
        const LetterboxInfo letterbox = preprocess(frame);
        const std::vector<Ort::Value> outputs = run();
        std::vector<Detection> detections =
            postprocess(outputs.front(), letterbox, frame.size(), params);
        record_timing(ms_since(start));
        return detections;
    } catch (const Ort::Exception& e) {
        spdlog::error("OnnxDetector: inference failed: {} (ONNX Runtime error code {})", e.what(),
                      static_cast<int>(e.GetOrtErrorCode()));
    } catch (const cv::Exception& e) {
        spdlog::error("OnnxDetector: OpenCV error during inference: {}", e.what());
    }
    return {};
}

OnnxDetector::LetterboxInfo OnnxDetector::preprocess(const cv::Mat& frame) {
    const cv::Mat* bgr = &frame;
    if (frame.channels() == 4) {
        cv::cvtColor(frame, bgr_, cv::COLOR_BGRA2BGR);
        bgr = &bgr_;
    } else if (frame.channels() == 1) {
        cv::cvtColor(frame, bgr_, cv::COLOR_GRAY2BGR);
        bgr = &bgr_;
    }

    // Scale to fit, keeping the aspect ratio, and center on a gray square.
    const int size = input_size_;
    const float ratio = std::min(static_cast<float>(size) / static_cast<float>(bgr->cols),
                                 static_cast<float>(size) / static_cast<float>(bgr->rows));
    const int new_width =
        std::clamp(static_cast<int>(std::lround(static_cast<float>(bgr->cols) * ratio)), 1, size);
    const int new_height =
        std::clamp(static_cast<int>(std::lround(static_cast<float>(bgr->rows) * ratio)), 1, size);
    const int pad_x = (size - new_width) / 2;
    const int pad_y = (size - new_height) / 2;

    letterbox_.create(size, size, CV_8UC3);
    letterbox_.setTo(kPadColor);
    cv::Mat content = letterbox_(cv::Rect(pad_x, pad_y, new_width, new_height));
    if (new_width == bgr->cols && new_height == bgr->rows) {
        bgr->copyTo(content);
    } else {
        cv::resize(*bgr, content, content.size(), 0.0, 0.0, cv::INTER_LINEAR);
    }

    // HWC uint8 BGR -> CHW float32 RGB in 0-1, written straight into the
    // tensor. split() fills these headers in place, and listing the tensor's
    // channels in reverse sends blue to channel 2 and red to channel 0: that
    // is the BGR -> RGB conversion. The batch dimension is 1, so the tensor's
    // memory is the same as for [3, S, S].
    letterbox_.convertTo(float_image_, CV_32FC3, 1.0 / 255.0);
    const std::size_t plane = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
    input_tensor_.resize(3 * plane);
    float* data = input_tensor_.data();
    std::vector<cv::Mat> channels = {
        cv::Mat(size, size, CV_32FC1, data + 2 * plane),  // B
        cv::Mat(size, size, CV_32FC1, data + plane),      // G
        cv::Mat(size, size, CV_32FC1, data),              // R
    };
    cv::split(float_image_, channels);

    return {ratio, static_cast<float>(pad_x), static_cast<float>(pad_y)};
}

std::vector<Ort::Value> OnnxDetector::run() {
    const std::array<std::int64_t, 4> shape{1, 3, input_size_, input_size_};
    Ort::Value input = Ort::Value::CreateTensor<float>(memory_info_, input_tensor_.data(),
                                                       input_tensor_.size(), shape.data(),
                                                       shape.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    return session_->Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
}

std::vector<Detection> OnnxDetector::postprocess(const Ort::Value& output,
                                                 const LetterboxInfo& letterbox,
                                                 cv::Size frame_size,
                                                 const DetectionParams& params) {
    const std::vector<std::int64_t> shape = output.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0) {
        spdlog::error("OnnxDetector: unexpected output shape {}", shape_to_string(shape));
        return {};
    }
    const bool channels_first = is_channels_first(shape[1], shape[2], input_size_);
    const std::int64_t channels = channels_first ? shape[1] : shape[2];
    const auto anchors = static_cast<std::size_t>(channels_first ? shape[2] : shape[1]);
    if (channels < 5) {
        spdlog::error("OnnxDetector: output shape {} has no class scores", shape_to_string(shape));
        return {};
    }
    const int num_classes = static_cast<int>(channels - 4);
    if (num_classes != num_classes_ ||
        class_names_.size() != static_cast<std::size_t>(num_classes)) {
        reconcile_class_names(num_classes);
    }

    // Allowed class ids, sorted; empty means every class. infer() checked
    // them against num_classes_; this guards the reads below in case the
    // output disagrees.
    const std::vector<int>& allowed = params.classes.ids();
    if (!allowed.empty() && allowed.back() >= num_classes) {
        if (!filter_range_error_logged_) {
            spdlog::error("OnnxDetector: class filter id {} is outside the {} classes of output "
                          "shape {}; returning no detections",
                          allowed.back(), num_classes, shape_to_string(shape));
            filter_range_error_logged_ = true;
        }
        return {};
    }

    const float* data = output.GetTensorData<float>();
    const auto stride = static_cast<std::size_t>(channels);

    // Best allowed class and its score for every anchor. Picking among the
    // allowed classes only (rather than filtering afterwards) keeps an anchor
    // whose overall best class is excluded. Ties go to the lowest class id,
    // with or without a filter.
    const int first_class = allowed.empty() ? 0 : allowed.front();
    best_scores_.resize(anchors);
    best_classes_.assign(anchors, first_class);
    if (channels_first) {
        // Each channel is a contiguous row: sweep the class rows one by one.
        const auto class_row = [&](int c) {
            return data + (4 + static_cast<std::size_t>(c)) * anchors;
        };
        const auto sweep = [&](int c) {
            const float* row = class_row(c);
            for (std::size_t i = 0; i < anchors; ++i) {
                if (row[i] > best_scores_[i]) {
                    best_scores_[i] = row[i];
                    best_classes_[i] = c;
                }
            }
        };
        std::copy(class_row(first_class), class_row(first_class) + anchors,
                  best_scores_.begin());
        if (allowed.empty()) {
            for (int c = 1; c < num_classes; ++c) {
                sweep(c);
            }
        } else {
            for (std::size_t k = 1; k < allowed.size(); ++k) {
                sweep(allowed[k]);
            }
        }
    } else if (allowed.empty()) {
        for (std::size_t i = 0; i < anchors; ++i) {
            const float* scores = data + i * stride + 4;
            const float* best = std::max_element(scores, scores + num_classes);
            best_scores_[i] = *best;
            best_classes_[i] = static_cast<int>(best - scores);
        }
    } else {
        for (std::size_t i = 0; i < anchors; ++i) {
            const float* scores = data + i * stride + 4;
            float best = scores[first_class];
            int best_class = first_class;
            for (std::size_t k = 1; k < allowed.size(); ++k) {
                if (scores[allowed[k]] > best) {
                    best = scores[allowed[k]];
                    best_class = allowed[k];
                }
            }
            best_scores_[i] = best;
            best_classes_[i] = best_class;
        }
    }

    boxes_.clear();
    scores_.clear();
    class_ids_.clear();
    const auto frame_width = static_cast<float>(frame_size.width);
    const auto frame_height = static_cast<float>(frame_size.height);
    for (std::size_t i = 0; i < anchors; ++i) {
        const float score = best_scores_[i];
        if (!(score > params.conf_threshold)) {  // also drops NaN
            continue;
        }

        float cx = 0.0f;
        float cy = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
        if (channels_first) {
            cx = data[i];
            cy = data[anchors + i];
            w = data[2 * anchors + i];
            h = data[3 * anchors + i];
        } else {
            const float* box = data + i * stride;
            cx = box[0];
            cy = box[1];
            w = box[2];
            h = box[3];
        }
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)) {
            continue;
        }

        // cx, cy, w, h in input pixels -> corners in frame pixels: undo the
        // padding and the scaling, then clamp to the frame.
        const float x1 = std::clamp((cx - 0.5f * w - letterbox.pad_x) / letterbox.ratio, 0.0f,
                                    frame_width);
        const float y1 = std::clamp((cy - 0.5f * h - letterbox.pad_y) / letterbox.ratio, 0.0f,
                                    frame_height);
        const float x2 = std::clamp((cx + 0.5f * w - letterbox.pad_x) / letterbox.ratio, 0.0f,
                                    frame_width);
        const float y2 = std::clamp((cy + 0.5f * h - letterbox.pad_y) / letterbox.ratio, 0.0f,
                                    frame_height);
        const int left = static_cast<int>(std::lround(x1));
        const int top = static_cast<int>(std::lround(y1));
        const int right = static_cast<int>(std::lround(x2));
        const int bottom = static_cast<int>(std::lround(y2));
        if (right <= left || bottom <= top) {
            continue;
        }

        boxes_.emplace_back(left, top, right - left, bottom - top);
        scores_.push_back(score);
        class_ids_.push_back(best_classes_[i]);
    }
    if (boxes_.empty()) {
        return {};
    }

    // Per-class NMS, as in Ultralytics, with one NMSBoxes call: shifting each
    // class into its own x range stops boxes of different classes from
    // suppressing each other.
    const int class_offset = std::max(frame_size.width, frame_size.height) + 1;
    nms_boxes_.resize(boxes_.size());
    for (std::size_t k = 0; k < boxes_.size(); ++k) {
        nms_boxes_[k] = boxes_[k] + cv::Point(class_ids_[k] * class_offset, 0);
    }
    keep_.clear();
    cv::dnn::NMSBoxes(nms_boxes_, scores_, params.conf_threshold, params.iou_threshold, keep_);

    std::vector<Detection> detections;
    detections.reserve(keep_.size());
    for (const int k : keep_) {
        const cv::Rect& box = boxes_[static_cast<std::size_t>(k)];
        detections.push_back(Detection{class_ids_[static_cast<std::size_t>(k)],
                                       scores_[static_cast<std::size_t>(k)], box,
                                       cv::Point(box.x + box.width / 2, box.y + box.height / 2)});
    }
    std::stable_sort(detections.begin(), detections.end(),
                     [](const Detection& a, const Detection& b) {
                         return a.confidence > b.confidence;
                     });
    return detections;
}

std::optional<Detection> OnnxDetector::select_target(const std::vector<Detection>& detections,
                                                     cv::Point screen_center, int max_distance) {
    if (max_distance < 0) {
        return std::nullopt;
    }
    // Squared distances in double: exact for any realistic pixel coordinates,
    // and no overflow for extreme int ones.
    const double max_distance_sq = static_cast<double>(max_distance) * max_distance;

    const Detection* best = nullptr;
    double best_distance_sq = 0.0;
    for (const Detection& detection : detections) {
        const double dx = static_cast<double>(detection.center.x) - screen_center.x;
        const double dy = static_cast<double>(detection.center.y) - screen_center.y;
        const double distance_sq = dx * dx + dy * dy;
        if (distance_sq <= max_distance_sq &&
            (best == nullptr || distance_sq < best_distance_sq)) {
            best = &detection;
            best_distance_sq = distance_sq;
        }
    }
    if (best == nullptr) {
        return std::nullopt;
    }
    return *best;
}

void OnnxDetector::record_timing(double ms) {
    timings_ms_[timing_next_] = ms;
    timing_next_ = (timing_next_ + 1) % kTimingWindow;
    timing_count_ = std::min(timing_count_ + 1, kTimingWindow);
}

double OnnxDetector::get_avg_inference_ms() const {
    if (timing_count_ == 0) {
        return 0.0;
    }
    // The window fills from index 0, so the first timing_count_ slots are the
    // valid ones.
    double total = 0.0;
    for (std::size_t i = 0; i < timing_count_; ++i) {
        total += timings_ms_[i];
    }
    return total / static_cast<double>(timing_count_);
}

int OnnxDetector::get_class_count() const {
    return num_classes_;
}

std::vector<std::string> OnnxDetector::get_class_names() const {
    return class_names_;
}

std::vector<std::string> OnnxDetector::load_class_names(const std::string& path) {
    std::ifstream file(std::filesystem::u8path(path));
    if (!file) {
        throw std::runtime_error("OnnxDetector: cannot open class names file '" + path + "'");
    }
    std::vector<std::string> names;
    std::string line;
    while (std::getline(file, line)) {
        line = trim(line);
        if (!line.empty()) {
            names.push_back(line);
        }
    }
    if (names.empty()) {
        throw std::runtime_error("OnnxDetector: no class names in '" + path + "'");
    }
    return names;
}
