#include "model_switcher.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <exception>
#include <utility>

ModelSwitcher::ModelSwitcher() { worker_ = std::thread(&ModelSwitcher::run, this); }

ModelSwitcher::~ModelSwitcher() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_one();
    worker_.join();
}

void ModelSwitcher::request(SwitchRequest request) {
    std::lock_guard<std::mutex> lock(mutex_);
    supersede_locked();
    queued_ = std::move(request);
    wake_.notify_one();
}

void ModelSwitcher::cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    supersede_locked();
    queued_.reset();
    wake_.notify_one();  // destroys a superseded result's model, if any
}

void ModelSwitcher::supersede_locked() {
    ++generation_;  // a build in progress is now stale
    if (ready_) {
        // A finished build nobody took yet is superseded too.
        if (ready_->model) {
            retired_.push_back(std::move(ready_->model));
        }
        ready_.reset();
        has_ready_.store(false, std::memory_order_release);
    }
}

std::optional<SwitchResult> ModelSwitcher::take_result() {
    if (!has_ready_.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::optional<SwitchResult> result = std::move(ready_);
    ready_.reset();
    has_ready_.store(false, std::memory_order_relaxed);
    return result;
}

void ModelSwitcher::retire(std::unique_ptr<ActiveModel> model) {
    if (!model) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        retired_.push_back(std::move(model));
    }
    wake_.notify_one();
}

bool ModelSwitcher::busy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queued_.has_value() || building_ || ready_.has_value();
}

SwitchResult ModelSwitcher::build(const SwitchRequest& request) {
    SwitchResult result;
    result.model_id = request.model.id;
    result.preset = request.preset;
    try {
        const auto start = std::chrono::steady_clock::now();
        auto model = std::make_unique<ActiveModel>();
        model->entry = request.model;
        // The constructor's thresholds only serve infer(frame); callers pass
        // their own DetectionParams.
        const DetectionParams defaults;
        model->detector = std::make_unique<OnnxDetector>(
            request.model.path, defaults.conf_threshold, defaults.iou_threshold,
            request.model.input_size, request.model.device, class_names_for(request.model));
        if (request.preset) {
            result.classes =
                resolve_target_classes(*request.preset, model->detector->class_names());
        }
        model->build_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        result.model = std::move(model);
    } catch (const std::exception& e) {
        result.error = e.what();
    } catch (...) {
        result.error = "unknown error";
    }
    return result;
}

void ModelSwitcher::run() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        wake_.wait(lock, [this] { return stop_ || queued_.has_value() || !retired_.empty(); });
        if (stop_) {
            return;
        }

        if (!retired_.empty()) {
            std::vector<std::unique_ptr<ActiveModel>> doomed;
            doomed.swap(retired_);
            lock.unlock();
            doomed.clear();  // session teardown, outside the lock
            lock.lock();
            continue;
        }

        SwitchRequest request = std::move(*queued_);
        queued_.reset();
        const std::uint64_t generation = generation_;
        building_ = true;
        lock.unlock();
        spdlog::info("ModelSwitcher: building model '{}' ({})", request.model.id,
                     request.model.path);
        SwitchResult result = build(request);
        lock.lock();
        building_ = false;

        if (generation != generation_) {
            spdlog::info("ModelSwitcher: discarding model '{}': a newer request arrived while it "
                         "was building",
                         result.model_id);
            if (result.model) {
                retired_.push_back(std::move(result.model));
            }
            continue;
        }
        ready_ = std::move(result);
        has_ready_.store(true, std::memory_order_release);
    }
}
