#include "detection_params.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

ClassFilter::ClassFilter(std::vector<int> ids) : ids_(std::move(ids)) {
    if (ids_.empty()) {
        throw std::invalid_argument(
            "ClassFilter: empty class list (use ClassFilter() to allow every class)");
    }
    const auto negative = std::find_if(ids_.begin(), ids_.end(), [](int id) { return id < 0; });
    if (negative != ids_.end()) {
        throw std::invalid_argument("ClassFilter: negative class id " + std::to_string(*negative));
    }
    std::sort(ids_.begin(), ids_.end());
    ids_.erase(std::unique(ids_.begin(), ids_.end()), ids_.end());
}

void validate(const DetectionParams& params) {
    // Written so that NaN fails too.
    if (!(params.conf_threshold >= 0.0f && params.conf_threshold <= 1.0f)) {
        throw std::invalid_argument("conf_threshold must be in [0, 1], got " +
                                    std::to_string(params.conf_threshold));
    }
    if (!(params.iou_threshold >= 0.0f && params.iou_threshold <= 1.0f)) {
        throw std::invalid_argument("iou_threshold must be in [0, 1], got " +
                                    std::to_string(params.iou_threshold));
    }
}
