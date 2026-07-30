#include "camera.hpp"

#include <iostream>
#include <cstring>
#include <sys/ioctl.h>
#include <linux/videodev2.h>
#include <fcntl.h>
#include <unistd.h>

bool camera_setup(cv::VideoCapture &cap, int index, const CameraConfig &cfg) {
    // Set format via V4L2 ioctl BEFORE OpenCV opens the device.
    // This is more reliable than cap.set() on many Pi cameras.
    {
        std::string dev = "/dev/video" + std::to_string(index);
        int fd = ::open(dev.c_str(), O_RDWR | O_NONBLOCK, 0);
        if (fd >= 0) {
            v4l2_format fmt = {};
            fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            if (::ioctl(fd, VIDIOC_G_FMT, &fmt) == 0) {
                fmt.fmt.pix.width       = static_cast<__u32>(cfg.width);
                fmt.fmt.pix.height      = static_cast<__u32>(cfg.height);
                fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
                fmt.fmt.pix.field       = V4L2_FIELD_NONE;
                if (::ioctl(fd, VIDIOC_S_FMT, &fmt) == 0) {
                    std::cout << "[camera] V4L2 format: "
                              << fmt.fmt.pix.width << "x" << fmt.fmt.pix.height
                              << " (requested " << cfg.width << "x" << cfg.height << ")\n";
                }
                // Set FPS
                v4l2_streamparm parm = {};
                parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                if (::ioctl(fd, VIDIOC_G_PARM, &parm) == 0) {
                    parm.parm.capture.timeperframe.numerator   = 1;
                    parm.parm.capture.timeperframe.denominator = static_cast<__u32>(cfg.fps);
                    ::ioctl(fd, VIDIOC_S_PARM, &parm);
                }
            }
            ::close(fd);
        }
    }

    cap.open(index, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "[camera] Failed to open camera index " << index << std::endl;
        return false;
    }

    // Exposure
    if (cfg.exposure > 0) {
        cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 0.0);
        cap.set(cv::CAP_PROP_EXPOSURE, static_cast<double>(cfg.exposure));
        double actual = cap.get(cv::CAP_PROP_EXPOSURE);
        if (std::abs(actual - cfg.exposure) > 0.5) {
            std::cerr << "[camera] exposure: got " << actual
                      << ", requested " << cfg.exposure << "\n";
        }
    }

    double w   = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    double h   = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(cv::CAP_PROP_FPS);
    std::cout << "[camera] Opened " << index
              << " (" << (int)w << "x" << (int)h << " @ " << fps << "fps)\n";
    return true;
}
