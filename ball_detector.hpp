#pragma once
#include <opencv2/opencv.hpp>

struct DetectionConfig {
    int min_radius = 5;
    int max_radius = 50;
    double circularity_min = 0.7;
    double expected_radius = 10.0;
    bool use_expected_radius = false;
    double radius_tolerance = 0.40;
    double max_displacement = 100.0;
};

struct BallResult {
    bool valid = false;
    cv::Point2d center{0, 0};
    double radius_px = 0;
    double confidence = 0;
    double circularity = 0;
};

BallResult detect_ball(const cv::Mat &gray_roi,
                       const DetectionConfig &cfg,
                       const cv::Point2d &prev_position,
                       bool has_prev);
