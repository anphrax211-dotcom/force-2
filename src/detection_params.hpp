#pragma once

#include <vector>

// Which classes OnnxDetector::infer() reports.
//
// Default-constructed, it allows every class. Otherwise it holds a sorted,
// duplicate-free list of non-negative class ids; the constructor enforces
// that, so code reading ids() can rely on it. Whether the ids exist in a given
// model is checked where the model is known (the preset loader, and infer()).
class ClassFilter {
public:
    ClassFilter() = default;

    // Sorts the ids and removes duplicates. Throws std::invalid_argument if
    // the list is empty (use ClassFilter() to allow every class) or holds a
    // negative id.
    explicit ClassFilter(std::vector<int> ids);

    bool all() const { return ids_.empty(); }
    // Empty when every class is allowed.
    const std::vector<int>& ids() const { return ids_; }

private:
    std::vector<int> ids_;
};

// Settings applied per infer() call, so presets can change without rebuilding
// the detector.
struct DetectionParams {
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
    ClassFilter classes;
};

// Throws std::invalid_argument unless both thresholds are in [0, 1].
void validate(const DetectionParams& params);
