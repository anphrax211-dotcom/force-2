#pragma once

#include "detection_params.hpp"
#include "detector.hpp"
#include "model_registry.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

// A loaded model: the registry entry it came from and its detector. Class
// names live in the detector (OnnxDetector::class_names()), so they always
// match the detections it produces.
struct ActiveModel {
    ModelEntry entry;
    std::unique_ptr<OnnxDetector> detector;
    double build_ms = 0.0;  // construction, including the warm-up inference
};

struct SwitchRequest {
    ModelEntry model;
    // Applied together with the model. Its target classes are resolved
    // against the new model's class names before the swap.
    std::optional<Preset> preset;
};

struct SwitchResult {
    std::string model_id;              // what was requested
    std::unique_ptr<ActiveModel> model;  // null if the build failed
    std::optional<Preset> preset;
    ClassFilter classes;               // the preset's targets, resolved for `model`
    std::string error;                 // why the build failed, if it did
};

// Builds models on a worker thread and hands them to the thread that runs
// inference, which swaps them in between frames:
//
//   switcher.request({entry, preset});          // any thread
//   ...
//   // inference thread, once per frame, before infer():
//   if (std::optional<SwitchResult> result = switcher.take_result()) {
//       if (result->model) {
//           switcher.retire(std::exchange(active, std::move(result->model)));
//           // apply result->preset / result->classes
//       } else {
//           // log result->error; keep running the current model
//       }
//   }
//
// The current model stays loaded while the next one builds, so a failed
// build leaves it running (peak memory: two models). One build runs at a
// time, and the latest request wins: a request made while another is
// building replaces it, and the older build's model is discarded once
// finished. Retired models are destroyed on the worker thread, keeping the
// teardown of an ONNX Runtime session off the inference thread.
class ModelSwitcher {
public:
    ModelSwitcher();
    // Waits for a build in progress to finish.
    ~ModelSwitcher();

    ModelSwitcher(const ModelSwitcher&) = delete;
    ModelSwitcher& operator=(const ModelSwitcher&) = delete;

    // Queues a build, replacing any request or result not yet taken.
    void request(SwitchRequest request);

    // Drops any request or result not yet taken; a build in progress is
    // discarded when it finishes. For a later change that needs no build
    // (e.g. a preset for the current model), so the older request cannot
    // land after it.
    void cancel();

    // The finished build, if one is waiting. Cheap when none is: call it
    // every frame.
    std::optional<SwitchResult> take_result();

    // Passes a model that is no longer used to the worker, to destroy there.
    void retire(std::unique_ptr<ActiveModel> model);

    // True while a request is queued or building, or a result is waiting.
    bool busy() const;

    // Builds on the calling thread; what the worker runs for each request.
    // Never throws: failures are reported in SwitchResult::error.
    static SwitchResult build(const SwitchRequest& request);

private:
    void run();
    // Makes a build in progress stale and retires a result not yet taken.
    // Needs mutex_.
    void supersede_locked();

    mutable std::mutex mutex_;
    std::condition_variable wake_;
    bool stop_ = false;
    std::optional<SwitchRequest> queued_;
    bool building_ = false;
    std::uint64_t generation_ = 0;  // bumped by every request()
    std::optional<SwitchResult> ready_;
    std::atomic<bool> has_ready_{false};
    std::vector<std::unique_ptr<ActiveModel>> retired_;
    std::thread worker_;  // last: started after the members above exist
};
