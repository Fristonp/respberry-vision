#include "camera.hpp"
#include <iostream>
#include <cstring>
#include <sys/ioctl.h>
#include <linux/videodev2.h>
#include <fcntl.h>
#include <unistd.h>

static bool set_control(int fd, __u32 id, int value) {
    v4l2_control ctrl = {};
    ctrl.id = id;
    ctrl.value = value;
    return ::ioctl(fd, VIDIOC_S_CTRL, &ctrl) == 0;
}

bool camera_setup(cv::VideoCapture &cap, const std::string &device,
                  const CameraConfig &cfg) {
    const std::string dev = !device.empty() && device[0] == '/'
        ? device
        : "/dev/video" + device;
    bool controls_set = false;
    {
        int fd = ::open(dev.c_str(), O_RDWR | O_NONBLOCK, 0);
        if (fd >= 0) {
            v4l2_format fmt = {};
            fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            if (::ioctl(fd, VIDIOC_G_FMT, &fmt) == 0) {
                fmt.fmt.pix.width       = static_cast<__u32>(cfg.width);
                fmt.fmt.pix.height      = static_cast<__u32>(cfg.height);
                fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
                fmt.fmt.pix.field       = V4L2_FIELD_NONE;
                ::ioctl(fd, VIDIOC_S_FMT, &fmt);
                v4l2_streamparm parm = {};
                parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                if (::ioctl(fd, VIDIOC_G_PARM, &parm) == 0) {
                    parm.parm.capture.timeperframe.numerator   = 1;
                    parm.parm.capture.timeperframe.denominator = static_cast<__u32>(cfg.fps);
                    ::ioctl(fd, VIDIOC_S_PARM, &parm);
                }
            }

            if (cfg.exposure > 0) {
                const bool manual_ok = set_control(
                    fd, V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_MANUAL);
                const bool exposure_ok = set_control(
                    fd, V4L2_CID_EXPOSURE_ABSOLUTE, cfg.exposure * 10);
                controls_set = manual_ok && exposure_ok;
            }
            if (cfg.gain > 0) {
                controls_set = set_control(fd, V4L2_CID_GAIN, cfg.gain)
                            && controls_set;
            }
            set_control(fd, V4L2_CID_BRIGHTNESS, cfg.brightness);
            set_control(fd, V4L2_CID_BACKLIGHT_COMPENSATION, cfg.backlight);
            ::close(fd);
        }
    }
    cap.open(dev, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "[camera] Failed to open camera " << dev << std::endl;
        return false;
    }
    // VideoCapture::open() may restore the camera's default 30 fps after the
    // low-level V4L2 setup above. Reapply the complete format after opening.
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, cfg.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.height);
    cap.set(cv::CAP_PROP_FPS, cfg.fps);
    if (cfg.exposure > 0 && !controls_set) {
        cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 0.25);
        cap.set(cv::CAP_PROP_EXPOSURE, static_cast<double>(cfg.exposure * 10));
    }
    double w = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    double h = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(cv::CAP_PROP_FPS);
    std::cout << "[camera] Opened " << dev
              << " (" << (int)w << "x" << (int)h << " @ " << fps << "fps)"
              << " exposure=" << cfg.exposure << "ms"
              << " gain=" << cfg.gain
              << " brightness=" << cfg.brightness
              << " backlight=" << cfg.backlight
              << (controls_set ? " [V4L2]" : " [OpenCV fallback]")
              << "\n";
    return true;
}
