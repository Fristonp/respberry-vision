#include "camera.hpp"

#include <iostream>
#include <cstring>
#include <sys/ioctl.h>
#include <linux/videodev2.h>
#include <fcntl.h>
#include <unistd.h>

bool camera_setup(cv::VideoCapture &cap, int index, const CameraConfig &cfg) {
    cap.open(index, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "[camera] Failed to open camera index " << index << std::endl;
        return false;
    }

    // Set FOURCC to MJPG
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));

    // Set resolution and FPS via OpenCV properties
    cap.set(cv::CAP_PROP_FRAME_WIDTH,  cfg.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.height);
    cap.set(cv::CAP_PROP_FPS,          cfg.fps);

    // Set exposure via OpenCV first (disable auto, then manual)
    if (cfg.exposure > 0) {
        cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 0.0);
        cap.set(cv::CAP_PROP_EXPOSURE, static_cast<double>(cfg.exposure));
    }

    // V4L2 ioctl fallback for exposure and gain
    std::string dev_path = "/dev/video" + std::to_string(index);
    int fd = open(dev_path.c_str(), O_RDWR);
    if (fd >= 0) {
        if (cfg.exposure > 0) {
            struct v4l2_control ctrl = {};
            ctrl.id = V4L2_CID_EXPOSURE_ABSOLUTE;
            ctrl.value = cfg.exposure * 10;
            if (ioctl(fd, VIDIOC_S_CTRL, &ctrl) != 0) {
                struct v4l2_control ae_ctrl = {};
                ae_ctrl.id = V4L2_CID_EXPOSURE_AUTO;
                ae_ctrl.value = V4L2_EXPOSURE_MANUAL;
                if (ioctl(fd, VIDIOC_S_CTRL, &ae_ctrl) == 0) {
                    ioctl(fd, VIDIOC_S_CTRL, &ctrl);
                }
            }
        }

        if (cfg.gain > 0) {
            struct v4l2_control ctrl = {};
            ctrl.id = V4L2_CID_GAIN;
            ctrl.value = cfg.gain;
            ioctl(fd, VIDIOC_S_CTRL, &ctrl);
        }

        close(fd);
    } else {
        std::cerr << "[camera] Cannot open " << dev_path
                  << " for V4L2 ioctl; using OpenCV properties only" << std::endl;
    }

    return true;
}
