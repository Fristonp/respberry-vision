#include <opencv2/opencv.hpp>
#include <opencv2/geometry/2d.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <cstdlib>

#include "camera.hpp"
#include "axis_detector.hpp"
#include "ball_detector.hpp"
#include "kalman_filter.hpp"
#include "serial.hpp"

struct Config {
    int    camera_index   = 0;
    std::string serial_port = "/dev/ttyUSB0";
    int    baud           = 9600;
    int    frame_w        = 320;
    int    frame_h        = 120;
    bool   headless       = false;
    bool   recalibrate    = false;
    std::string axis_cfg_path;
    double alpha          = 0.4;
    double beta           = 0.05;
    int    roi_margin     = 20;
};

static void print_usage(const char *prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  -c N       Camera index (default 0)\n"
              << "  -p PATH    Serial port (default /dev/ttyUSB0)\n"
              << "  -b N       Baud rate (default 9600)\n"
              << "  -H         Headless mode (no GUI)\n"
              << "  -R         Force axis recalibration\n"
              << "  -a N       Alpha filter gain (default 0.4)\n"
              << "  -B N       Beta filter gain (default 0.05)\n"
              << "  --axis-cfg Axis config file path\n"
              << "  -h         Show this help\n";
}

static bool parse_args(int argc, char **argv, Config &cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-c") && i + 1 < argc) cfg.camera_index = std::stoi(argv[++i]);
        else if ((a == "-p") && i + 1 < argc) cfg.serial_port = argv[++i];
        else if ((a == "-b") && i + 1 < argc) cfg.baud = std::stoi(argv[++i]);
        else if (a == "-H") cfg.headless = true;
        else if (a == "-R") cfg.recalibrate = true;
        else if ((a == "-a") && i + 1 < argc) cfg.alpha = std::stod(argv[++i]);
        else if ((a == "-B") && i + 1 < argc) cfg.beta = std::stod(argv[++i]);
        else if (a == "--axis-cfg" && i + 1 < argc) cfg.axis_cfg_path = argv[++i];
        else if (a == "-h") { print_usage(argv[0]); return false; }
        else { std::cerr << "Unknown option: " << a << "\n"; return false; }
    }
    return true;
}

static void draw_hud(cv::Mat &disp, double x_cm, double v_cm_s,
                     double confidence, double fps, bool axis_valid,
                     double exp_radius, double actual_radius, bool ball_ok) {
    char buf[128];
    snprintf(buf, sizeof(buf), "X:%+6.1fcm V:%+6.1fcm/s", x_cm, v_cm_s);
    cv::putText(disp, buf, cv::Point(5, 18), cv::FONT_HERSHEY_SIMPLEX,
                0.45, cv::Scalar(0, 255, 0), 1);
    snprintf(buf, sizeof(buf), "Conf:%.2f FPS:%.0f Axis:%s",
             confidence, fps, axis_valid ? "OK" : "NO");
    cv::putText(disp, buf, cv::Point(5, 34), cv::FONT_HERSHEY_SIMPLEX,
                0.45, cv::Scalar(0, 255, 0), 1);
    snprintf(buf, sizeof(buf), "Ball:%s r=%.0f exp=%.0f",
             ball_ok ? "OK" : "MISS", actual_radius, exp_radius);
    cv::putText(disp, buf, cv::Point(5, 50), cv::FONT_HERSHEY_SIMPLEX,
                0.45, ball_ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 1);
}

static void draw_overlay_axis(cv::Mat &disp, const AxisLine &axis,
                              const BallResult &ball, double x_cm,
                              const AxisROI *roi) {
    // axis ROI outline
    if (roi && axis.valid) {
        cv::rectangle(disp, roi->rect, cv::Scalar(0, 200, 200), 1);
    }

    // axis line (solid red)
    if (axis.valid) {
        cv::Point pt1, pt2;
        if (std::abs(axis.b) > 1e-6) {
            pt1 = cv::Point(0, (int)(-axis.c / axis.b));
            pt2 = cv::Point(disp.cols, (int)(-(axis.a * disp.cols + axis.c) / axis.b));
        } else if (std::abs(axis.a) > 1e-6) {
            pt1 = cv::Point((int)(-axis.c / axis.a), 0);
            pt2 = cv::Point((int)(-axis.c / axis.a), disp.rows);
        }
        cv::line(disp, pt1, pt2, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    }

    if (!ball.valid) return;

    cv::circle(disp, ball.center, (int)ball.radius_px,
               cv::Scalar(0, 255, 0), 2);

    if (!axis.valid) return;

    double t = -(axis.a * ball.center.x + axis.b * ball.center.y + axis.c)
             / (axis.a * axis.a + axis.b * axis.b);
    cv::Point proj((int)(ball.center.x + axis.a * t),
                   (int)(ball.center.y + axis.b * t));

    cv::line(disp, cv::Point((int)ball.center.x, (int)ball.center.y),
             proj, cv::Scalar(0, 255, 255), 1);
    cv::circle(disp, proj, 4, cv::Scalar(0, 200, 255), -1);

    cv::Point origin_pt((int)axis.origin.x, (int)axis.origin.y);
    cv::circle(disp, origin_pt, 6, cv::Scalar(0, 255, 255), -1);
    cv::putText(disp, "O", cv::Point(origin_pt.x + 8, origin_pt.y - 8),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 2);

    cv::line(disp, origin_pt, proj, cv::Scalar(0, 255, 255), 2);

    cv::Point mid((origin_pt.x + proj.x) / 2, (origin_pt.y + proj.y) / 2);
    cv::Point2d dir(proj.x - origin_pt.x, proj.y - origin_pt.y);
    double dlen = std::sqrt(dir.x * dir.x + dir.y * dir.y);
    cv::Point text_pt(mid);
    if (dlen > 1) {
        text_pt.y -= (int)(dir.x / dlen * 16);
        text_pt.x += (int)(dir.y / dlen * 16);
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "%.1f cm", x_cm);
    cv::putText(disp, buf, text_pt, cv::FONT_HERSHEY_SIMPLEX,
                0.5, cv::Scalar(0, 255, 255), 2);

    snprintf(buf, sizeof(buf), "%.1f cm", x_cm);
    cv::putText(disp, buf,
               cv::Point((int)ball.center.x + 12, (int)ball.center.y - 12),
               cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
}

static std::string expand_path(const std::string &path) {
    if (!path.empty() && path[0] == '~') {
        const char *home = std::getenv("HOME");
        if (home) return std::string(home) + path.substr(1);
    }
    return path;
}

int main(int argc, char **argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    std::string axis_cfg = cfg.axis_cfg_path.empty()
        ? expand_path("~/.ballance_axis.cfg")
        : expand_path(cfg.axis_cfg_path);

    CameraConfig cam_cfg;
    cam_cfg.width  = cfg.frame_w;
    cam_cfg.height = cfg.frame_h;
    cam_cfg.fps    = 100;
    cam_cfg.exposure = 2;
    cv::VideoCapture cap;
    if (!camera_setup(cap, cfg.camera_index, cam_cfg)) return 1;

    cfg.frame_w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    cfg.frame_h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    if (cfg.frame_w != cam_cfg.width || cfg.frame_h != cam_cfg.height)
        std::cout << "[tracker] Using actual resolution: "
                  << cfg.frame_w << "x" << cfg.frame_h << "\n";

    Serial ser;
    bool serial_ok = ser.open(cfg.serial_port, cfg.baud);
    if (!serial_ok)
        std::cerr << "Warning: serial port not available\n";

    AxisLine axis;
    if (cfg.recalibrate || !load_axis(axis_cfg, axis)) {
        if (calibrate_axis_two_point(cap, axis)) {
            save_axis(axis_cfg, axis);
            std::cout << "Axis saved to " << axis_cfg << "\n";
        } else {
            std::cout << "Calibration cancelled — using default axis.\n";
        }
    }

    DetectionConfig det_cfg;
    const double BALL_DIAM_CM = 2.0;
    if (axis.valid && axis.scale_cm_per_px > 0)
        det_cfg.expected_radius = BALL_DIAM_CM / axis.scale_cm_per_px / 2.0;

    std::cout << "[tracker] expected_radius=" << det_cfg.expected_radius
              << " axis.valid=" << axis.valid
              << " scale=" << axis.scale_cm_per_px << "\n";

    // axis ROI
    AxisROI axis_roi;
    bool use_axis_roi = axis.valid;
    if (use_axis_roi) {
        axis_roi = compute_axis_roi(axis, 35.0, 250.0, cfg.frame_w, cfg.frame_h);
        std::cout << "[tracker] Axis ROI: "
                  << axis_roi.rect.width << "x" << axis_roi.rect.height << "\n";
    }

    AlphaBetaFilter filter;
    filter.alpha = cfg.alpha;
    filter.beta  = cfg.beta;

    cv::Mat frame, roi, gray, display;
    cv::Point2d prev_pos_full(0, 0), prev_pos_roi(0, 0);
    double x_cm = 0.0, fps = 0.0, fps_alpha = 0.05;

    std::cout << "Ball tracking started. ESC=quit, r=reset filter.\n";

    int diag_frame = 0, diag_hits = 0;

    while (true) {
        auto t0 = std::chrono::steady_clock::now();
        if (!cap.read(frame) || frame.empty()) break;

        // crop to axis ROI (or fallback to full frame)
        if (use_axis_roi) {
            roi = frame(axis_roi.rect).clone();
        } else {
            int rx = cfg.roi_margin;
            int rw = cfg.frame_w - 2 * cfg.roi_margin;
            if (rw <= 0) rw = cfg.frame_w;
            roi = frame(cv::Rect(rx, 0, rw, cfg.frame_h)).clone();
        }
        cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);

        BallResult ball = detect_ball(gray, det_cfg, prev_pos_roi, filter.initialized);
        if (ball.valid) {
            prev_pos_roi = ball.center;
            // convert to full-frame coords
            if (use_axis_roi) {
                ball.center.x += axis_roi.offset.x;
                ball.center.y += axis_roi.offset.y;
            } else {
                ball.center.x += cfg.roi_margin;
            }
            prev_pos_full = ball.center;
            ++diag_hits;
        }
        ++diag_frame;

        if (diag_frame % 60 == 0) {
            std::cerr << "[diag] frame=" << diag_frame << " FPS=" << fps
                      << " hits=" << diag_hits
                      << " rate=" << (100.0 * diag_hits / diag_frame) << "%"
                      << " conf=" << ball.confidence
                      << " radius=" << ball.radius_px
                      << " valid=" << ball.valid << "\n";
        }

        if (ball.valid && axis.valid) {
            double signed_px;
            project_to_axis(prev_pos_full, axis, signed_px);
            x_cm = signed_px * axis.scale_cm_per_px;
        }

        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double inst_fps = (dt > 0) ? 1.0 / dt : 0.0;
        fps = fps_alpha * inst_fps + (1.0 - fps_alpha) * fps;

        filter.predict(dt);
        if (ball.valid) filter.update(x_cm, dt);

        if (serial_ok && ball.valid) {
            Serial::Frame sf;
            sf.x_cm    = (float)filter.x;
            sf.v_cm_s  = (float)filter.v;
            sf.confidence = (float)ball.confidence;
            sf.timestamp_us = (uint32_t)std::chrono::duration_cast<std::chrono::microseconds>(
                t0.time_since_epoch()).count();
            sf.flags = FLAG_VALID;
            if (axis.valid) sf.flags |= FLAG_CALIBRATED;
            ser.sendFrame(sf);
        }

        if (!cfg.headless) {
            display = frame.clone();
            BallResult ball_disp = ball;
            ball_disp.center = prev_pos_full;
            draw_overlay_axis(display, axis, ball_disp, x_cm,
                              use_axis_roi ? &axis_roi : nullptr);
            draw_hud(display, filter.x, filter.v, ball.confidence, fps, axis.valid,
                     det_cfg.expected_radius, ball.radius_px, ball.valid);
            cv::imshow("Ball Tracker", display);
        }

        int key = cv::waitKey(1) & 0xFF;
        if (key == 27) break;
        if (key == 'r') filter.reset();
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
