#pragma once

#include <opencv2/opencv.hpp>
#include <string>

struct AxisLine {
    double a = 0, b = 1, c = 0;  // ax + by + c = 0
    bool valid = false;
    cv::Point2d origin;           // center point O on axis (pixels)
    double scale_cm_per_px = 0.1; // calibration scale
};

bool load_axis(const std::string &path, AxisLine &axis);
bool save_axis(const std::string &path, const AxisLine &axis);
bool detect_axis(const cv::Mat &gray_frame, AxisLine &axis);
double project_to_axis(const cv::Point2d &point, const AxisLine &axis, double &signed_px);
