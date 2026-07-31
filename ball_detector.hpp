#pragma once
#include <opencv2/opencv.hpp>

struct DetectionConfig {
    int min_radius = 5;
    int max_radius = 50;
    double circularity_min = 0.7;
    double expected_radius = 10.0;
    bool use_expected_radius = true;
    double radius_tolerance = 0.35;
    double max_displacement = 26.0;
    // ax + by + c = 0 in ROI coordinates; candidates must stay in this band.
    bool use_track_line = false;
    cv::Vec3d track_line{0, 0, 0};
    double track_half_width_px = 0.0;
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
