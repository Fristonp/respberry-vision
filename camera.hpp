#pragma once

#include <opencv2/opencv.hpp>
#include <string>

struct CameraConfig {
    int width = 640;
    int height = 480;
    int fps = 30;
    int exposure = 14;      // ms, 0=auto
    int gain = 80;          // camera-specific V4L2 units
    int brightness = 20;    // camera-specific V4L2 units
    int backlight = 2;      // camera-specific V4L2 units
    int wb_temp = 4500;     // K, 0=auto
};

bool camera_setup(cv::VideoCapture &cap, const std::string &device,
                  const CameraConfig &cfg);
