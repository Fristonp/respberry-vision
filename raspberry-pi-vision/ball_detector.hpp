#pragma once

#include <opencv2/opencv.hpp>

struct DetectionConfig {
    int min_radius = 8;
    int max_radius = 25;
    double circularity_min = 0.7;
    double expected_radius = 15.0;
    double max_displacement = 30.0;
};

struct BallResult {
    cv::Point2d center;
    double radius_px = 0.0;
    double confidence = 0.0;
    double circularity = 0.0;
    bool valid = false;
};

BallResult detect_ball(const cv::Mat &gray_roi,