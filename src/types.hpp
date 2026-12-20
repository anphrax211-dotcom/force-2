#pragma once

#include <opencv2/core.hpp>

// One detected object, in frame pixel coordinates.
struct Detection {
    int class_id;
    float confidence;
    cv::Rect bbox;
    cv::Point center;
};
