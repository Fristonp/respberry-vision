#pragma once

#include <opencv2/opencv.hpp>
#include <string>

struct CameraConfig {
    int width = 320;
    int height = 120;
    int fps = 100;
    int exposure = 2;       // ms, 0=auto
    int gain = 0;           // 0=auto
    int wb_temp = 4500;     // K, 0=auto
};

bool camera_setup(cv::VideoCapture &cap, int index, const CameraConfig &cfg);
