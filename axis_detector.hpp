#pragma once

#include <opencv2/opencv.hpp>
#include <string>

struct AxisLine {
    double a = 0, b = 1, c = 0;  // ax + by + c = 0
    bool valid = false;
    cv::Point2d origin{0, 0};     // center point O on axis (pixels)
    double scale_cm_per_px = 0.1; // calibration scale
};

bool load_axis(const std::string &path, AxisLine &axis);
bool save_axis(const std::string &path, const AxisLine &axis);
bool detect_axis(const cv::Mat &gray_roi, const cv::Size &roi_offset, AxisLine &axis);
double project_to_axis(const cv::Point2d &point, const AxisLine &axis, double &signed_px);

// Two-point calibration: user places ball at two positions along the track,
// presses SPACE each time. Axis line = line through A→B, origin = midpoint.
// Optionally enters known distance for cm/px scale.
// Returns false if user cancels (ESC).
bool calibrate_axis_two_point(cv::VideoCapture &cap, AxisLine &axis);

struct AxisROI {
    cv::Rect   rect;     // axis-aligned bounding box in full-frame coords
    cv::Point2d offset;  // top-left of rect in full-frame coords
};

AxisROI compute_axis_roi(const AxisLine &axis,
                         double half_width_px, double half_length_px,
                         int frame_w, int frame_h);
