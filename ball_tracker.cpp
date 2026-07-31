#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>

#include "camera.hpp"
#include "axis_detector.hpp"
#include "ball_detector.hpp"
#include "kalman_filter.hpp"
#include "serial.hpp"

// ─── Shared state between detection (main thread) and sender (bg thread) ───
struct SharedState {
    std::mutex      mtx;
    AlphaBetaFilter filter;
    double          output_x           = 0.0;
    bool            output_initialized = false;
    double          last_confidence    = 0.0;
    bool            filter_initialized = false;
    std::atomic<bool>    running{true};
    std::atomic<uint16_t> seq{0};
};

class LatestFrameCapture {
public:
    explicit LatestFrameCapture(cv::VideoCapture &capture) : capture_(capture) {}

    ~LatestFrameCapture() {
        stop();
    }

    void start() {
        running_.store(true, std::memory_order_relaxed);
        worker_ = std::thread([this] { capture_loop(); });
    }

    bool wait_for_next(cv::Mat &frame, uint64_t &last_sequence,
                       uint64_t &dropped_frames) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait_for(lock, std::chrono::milliseconds(500), [&] {
            return sequence_ != last_sequence ||
                   !running_.load(std::memory_order_relaxed);
        });
        if (sequence_ == last_sequence) return false;
        if (last_sequence > 0 && sequence_ > last_sequence + 1) {
            dropped_frames += sequence_ - last_sequence - 1;
        }
        latest_.copyTo(frame);
        last_sequence = sequence_;
        return !frame.empty();
    }

    void stop() {
        const bool was_running =
            running_.exchange(false, std::memory_order_relaxed);
        if (was_running) ready_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

private:
    void capture_loop() {
        cv::Mat captured;
        while (running_.load(std::memory_order_relaxed)) {
            if (!capture_.read(captured) || captured.empty()) {
                running_.store(false, std::memory_order_relaxed);
                ready_.notify_all();
                return;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                std::swap(captured, latest_);
                ++sequence_;
            }
            ready_.notify_one();
        }
    }

    cv::VideoCapture &capture_;
    std::atomic<bool> running_{false};
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable ready_;
    cv::Mat latest_;
    uint64_t sequence_ = 0;
};

// ─── Config ───
struct Config {
    std::string camera_device =
        "/dev/v4l/by-id/usb-Generic_USB_CAMERA_EP.20CC54K01-video-index0";
    std::string serial_port   = "/dev/ttyAMA5";
    int         baud          = 115200;
    int         frame_w       = 640;
    int         frame_h       = 480;
    bool        headless      = false;
    bool        recalibrate   = false;
    std::string axis_cfg_path;
    double      alpha         = 0.25;
    double      beta          = 0.005;
    int         roi_margin    = 20;
};

// ─── Sender thread: fixed 50Hz output ───
static void send_thread_func(Serial &ser, SharedState &state) {
    using clock = std::chrono::steady_clock;
    auto next_tick = clock::now();

    while (state.running.load(std::memory_order_relaxed)) {
        next_tick += std::chrono::milliseconds(20);  // 50 Hz

        // The detector thread is the sole owner of filter state. The sender
        // only snapshots it, preventing a second clock from advancing the filter.
        double x_pred, confidence;
        {
            std::lock_guard<std::mutex> lk(state.mtx);
            x_pred     = state.output_x;
            confidence = state.last_confidence;
        }
        const bool is_real = false;  // sender transmits the latest filtered state

        // Build V2 frame
        Serial::FrameV2 f;
        f.seq          = state.seq.fetch_add(1, std::memory_order_relaxed);
        f.timestamp_ms = static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        f.x_0_1mm      = static_cast<int16_t>(std::round(x_pred * 1000.0));  // cm → 0.1mm
        f.confidence   = static_cast<uint8_t>(std::clamp(confidence * 100.0, 0.0, 100.0));
        f.flags        = state.filter_initialized ? FLAG_VALID : 0;
        if (is_real) f.flags |= FLAG_REAL_DETECT;

        ser.sendFrameV2(f);

        // Sleep until next tick (skip if we already overslept)
        auto now = clock::now();
        if (next_tick > now) {
            std::this_thread::sleep_until(next_tick);
        } else {
            // Overslept — reset to avoid accumulating backlog
            next_tick = now;
        }
    }
}

// ─── CLI ───
static void print_usage(const char *prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  -c DEVICE   Camera path or index (default: new USB camera)\n"
              << "  -p PATH     Serial port (default /dev/ttyAMA5)\n"
              << "  -b N        Baud rate (default 115200)\n"
              << "  -H          Headless mode (no GUI)\n"
              << "  -R          Force axis recalibration\n"
              << "  -a N        Alpha filter gain (default 0.25)\n"
              << "  -B N        Beta filter gain (default 0.005)\n"
              << "  --axis-cfg  Axis config file path\n"
              << "  -h          Show this help\n";
}

static bool parse_args(int argc, char **argv, Config &cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-c") && i + 1 < argc) cfg.camera_device = argv[++i];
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

// ─── HUD drawing ───
static void draw_hud(cv::Mat &disp, double x_cm, double v_cm_s,
                     double confidence, double fps, bool axis_valid,
                     double exp_radius, double actual_radius, bool ball_ok) {
    char buf[128];
    snprintf(buf, sizeof(buf), "X:%+6.1fcm  V:%+6.1fcm/s", x_cm, v_cm_s);
    cv::putText(disp, buf, cv::Point(5, 18), cv::FONT_HERSHEY_SIMPLEX,
                0.45, cv::Scalar(0, 255, 0), 1);
    snprintf(buf, sizeof(buf), "Conf:%.2f  FPS:%.0f  Axis:%s",
             confidence, fps, axis_valid ? "OK" : "NO");
    cv::putText(disp, buf, cv::Point(5, 34), cv::FONT_HERSHEY_SIMPLEX,
                0.45, cv::Scalar(0, 255, 0), 1);
    snprintf(buf, sizeof(buf), "Ball:%s  r=%.0f exp=%.0f",
             ball_ok ? "OK" : "MISS", actual_radius, exp_radius);
    cv::putText(disp, buf, cv::Point(5, 50), cv::FONT_HERSHEY_SIMPLEX,
                0.45, ball_ok ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 1);
}

static void draw_overlay_axis(cv::Mat &disp, const AxisLine &axis,
                              const BallResult &ball, double x_cm,
                              const AxisROI *roi) {
    if (roi && axis.valid) {
        cv::rectangle(disp, roi->rect, cv::Scalar(0, 200, 200), 1);
    }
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

// ─── Main ───
int main(int argc, char **argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    std::string axis_cfg = cfg.axis_cfg_path.empty()
        ? expand_path("~/.ballance_axis.cfg")
        : expand_path(cfg.axis_cfg_path);

    // ── Camera setup ──
    CameraConfig cam_cfg;
    cam_cfg.width   = cfg.frame_w;
    cam_cfg.height  = cfg.frame_h;
    cam_cfg.fps      = 60;
    cam_cfg.exposure   = 14;
    cam_cfg.gain       = 80;
    cam_cfg.brightness = 20;
    cam_cfg.backlight  = 2;
    cv::VideoCapture cap;
    if (!camera_setup(cap, cfg.camera_device, cam_cfg)) return 1;
    cap.set(cv::CAP_PROP_BUFFERSIZE, 2);

    cfg.frame_w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    cfg.frame_h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    if (cfg.frame_w != cam_cfg.width || cfg.frame_h != cam_cfg.height)
        std::cout << "[tracker] Actual resolution: "
                  << cfg.frame_w << "x" << cfg.frame_h << "\n";

    // ── Serial init ──
    Serial ser;
    bool serial_ok = ser.open(cfg.serial_port, cfg.baud);
    if (!serial_ok)
        std::cerr << "Warning: serial port not available\n";

    // ── Axis calibration ──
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
    det_cfg.radius_tolerance = 0.45;

    std::cout << "[tracker] expected_radius=" << det_cfg.expected_radius
              << " axis.valid=" << axis.valid
              << " scale=" << axis.scale_cm_per_px << "\n";

    // Axis ROI
    AxisROI axis_roi;
    bool use_axis_roi = axis.valid;
    if (use_axis_roi) {
        axis_roi = compute_axis_roi(axis, 35.0, 250.0, cfg.frame_w, cfg.frame_h);
        std::cout << "[tracker] Axis ROI: "
                  << axis_roi.rect.width << "x" << axis_roi.rect.height << "\n";
    }

    // ── Shared state + sender thread ──
    // Restrict candidates to a narrow band around the calibrated physical track.
    if (axis.valid) {
        const cv::Point2d roi_offset = use_axis_roi ? axis_roi.offset : cv::Point2d(cfg.roi_margin, 0);
        det_cfg.use_track_line = true;
        det_cfg.track_line = cv::Vec3d(axis.a, axis.b, axis.c + axis.a * roi_offset.x + axis.b * roi_offset.y);
        det_cfg.track_half_width_px =
            std::max(18.0, det_cfg.expected_radius * 0.90);
        std::cout << "[tracker] Track band half-width=" << det_cfg.track_half_width_px << "px" << std::endl;
    }

    SharedState state;
    state.filter.alpha = cfg.alpha;
    state.filter.beta  = cfg.beta;

    std::thread sender;
    if (serial_ok) {
        sender = std::thread(send_thread_func, std::ref(ser), std::ref(state));
    }

    LatestFrameCapture frame_capture(cap);
    frame_capture.start();

    // ── Detection loop (main thread, ~30 fps) ──
    cv::Mat frame, roi, gray, display;
    cv::Point2d prev_pos_full(0, 0), prev_pos_roi(0, 0);
    cv::Point2d visual_velocity_roi(0, 0);
    bool has_visual_track = false;
    double x_cm = 0.0, fps = 0.0, fps_alpha = 0.05;
    std::deque<double> measurement_window;
    std::deque<double> radius_window;
    constexpr double kMaxStationaryDeadbandCm = 0.03;  // 0.3 mm
    constexpr double kDeadbandOffSpeedCmS = 2.0;

    std::cout << "Ball tracking started. ESC=quit, r=reset filter, "
                 "c=calibrate center, s=calibrate +/-5cm scale.\n";

    int diag_frame = 0, diag_hits = 0;
    int missed_frames = 0;
    constexpr int kMaxPredictionFrames = 15;
    cv::Point2d pending_acquire_roi(0, 0);
    int pending_acquire_frames = 0;
    constexpr int kAcquireConfirmFrames = 2;
    constexpr double kAcquireConfirmDistancePx = 12.0;
    cv::Point2d pending_jump_roi(0, 0);
    int pending_jump_frames = 0;
    constexpr double kStationarySpeedPxS = 80.0;
    constexpr double kLargeJumpResidualPx = 10.0;
    constexpr double kJumpConfirmDistancePx = 10.0;
    uint64_t capture_sequence = 0;
    uint64_t dropped_capture_frames = 0;
    bool center_calibrating = false;
    std::vector<cv::Point2d> center_samples;
    constexpr size_t kCenterCalibrationSamples = 15;
    int center_saved_message_frames = 0;
    enum class ScaleCalStage { Idle, SampleMinus5, WaitPlus5, SamplePlus5 };
    ScaleCalStage scale_cal_stage = ScaleCalStage::Idle;
    std::vector<cv::Point2d> scale_samples;
    double scale_minus_signed_px = 0.0;
    constexpr size_t kScaleCalibrationSamples = 15;
    int scale_saved_message_frames = 0;
    auto last_t = std::chrono::steady_clock::now();

    while (true) {
        auto t0 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t0 - last_t).count();
        last_t = t0;
        // Bound the correction interval after camera stalls or scheduling hiccups.
        dt = std::clamp(dt, 0.005, 0.100);

        if (!frame_capture.wait_for_next(
                frame, capture_sequence, dropped_capture_frames)) {
            break;
        }

        // Crop to axis ROI (or fallback to full frame)
        if (use_axis_roi) {
            roi = frame(axis_roi.rect);
        } else {
            int rx = cfg.roi_margin;
            int rw = cfg.frame_w - 2 * cfg.roi_margin;
            if (rw <= 0) rw = cfg.frame_w;
            roi = frame(cv::Rect(rx, 0, rw, cfg.frame_h));
        }
        cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);

        const bool has_prediction =
            has_visual_track && missed_frames <= kMaxPredictionFrames;
        const double prediction_horizon =
            dt * static_cast<double>(missed_frames + 1);
        const cv::Point2d search_pos_roi = has_prediction
            ? prev_pos_roi + visual_velocity_roi * prediction_horizon
            : prev_pos_roi;
        DetectionConfig frame_det_cfg = det_cfg;
        if (has_prediction) {
            frame_det_cfg.max_displacement =
                det_cfg.max_displacement + std::min(missed_frames, 8) * 6.0;
        }
        BallResult ball =
            detect_ball(gray, frame_det_cfg, search_pos_roi, has_prediction);
        // When the track was nearly stationary, require two consecutive
        // detections before accepting a large residual. This rejects isolated
        // reflections without delaying normal motion by more than one frame.
        if (ball.valid && has_prediction) {
            const double residual = cv::norm(ball.center - search_pos_roi);
            const double predicted_speed = cv::norm(visual_velocity_roi);
            if (predicted_speed < kStationarySpeedPxS &&
                residual > kLargeJumpResidualPx) {
                const double confirm_distance =
                    cv::norm(ball.center - pending_jump_roi);
                if (pending_jump_frames > 0 &&
                    confirm_distance <= kJumpConfirmDistancePx) {
                    ++pending_jump_frames;
                } else {
                    pending_jump_roi = ball.center;
                    pending_jump_frames = 1;
                }
                if (pending_jump_frames < 2) {
                    ball.valid = false;
                    ball.confidence = 0.0;
                } else {
                    pending_jump_frames = 0;
                }
            } else {
                pending_jump_frames = 0;
            }
        } else if (!ball.valid) {
            pending_jump_frames = 0;
        }
        if (ball.valid && !has_prediction) {
            const double acquire_dist = cv::norm(ball.center - pending_acquire_roi);
            if (pending_acquire_frames > 0 &&
                acquire_dist <= kAcquireConfirmDistancePx) {
                ++pending_acquire_frames;
            } else {
                pending_acquire_roi = ball.center;
                pending_acquire_frames = 1;
            }
            if (pending_acquire_frames < kAcquireConfirmFrames) {
                ball.valid = false;
                ball.confidence = 0.0;
            }
        } else if (has_prediction) {
            pending_acquire_frames = 0;
        } else {
            pending_acquire_frames = 0;
        }
        if (ball.valid) {
            if (ball.confidence >= 0.60 && ball.radius_px > 0.0) {
                radius_window.push_back(ball.radius_px);
                if (radius_window.size() > 15) radius_window.pop_front();
                if (radius_window.size() == 15) {
                    std::vector<double> radii(
                        radius_window.begin(), radius_window.end());
                    std::sort(radii.begin(), radii.end());
                    const double median_radius = radii[radii.size() / 2];
                    const double adjustment = std::clamp(
                        median_radius - det_cfg.expected_radius, -0.15, 0.15);
                    det_cfg.expected_radius = std::clamp(
                        det_cfg.expected_radius + adjustment, 12.0, 40.0);
                }
            }
            if (has_visual_track) {
                const double elapsed =
                    dt * static_cast<double>(missed_frames + 1);
                const cv::Point2d measured_velocity =
                    (ball.center - prev_pos_roi) / std::max(elapsed, 0.005);
                visual_velocity_roi =
                    visual_velocity_roi * 0.45 + measured_velocity * 0.55;
            } else {
                visual_velocity_roi = cv::Point2d(0, 0);
            }
            prev_pos_roi = ball.center;
            has_visual_track = true;
            // Convert to full-frame coords
            if (use_axis_roi) {
                ball.center.x += axis_roi.offset.x;
                ball.center.y += axis_roi.offset.y;
            } else {
                ball.center.x += cfg.roi_margin;
            }
            prev_pos_full = ball.center;
            missed_frames = 0;
            ++diag_hits;
        } else {
            ++missed_frames;
        }
        ++diag_frame;

        if (diag_frame % 60 == 0) {
            std::cerr << "[diag] frame=" << diag_frame << " FPS=" << fps
                      << " hits=" << diag_hits
                      << " rate=" << (100.0 * diag_hits / diag_frame) << "%"
                      << " dropped=" << dropped_capture_frames
                      << " conf=" << ball.confidence
                      << " radius=" << ball.radius_px
                      << " expected=" << det_cfg.expected_radius
                      << " valid=" << ball.valid << "\n";
        }

        // Project ball position onto axis
        if (ball.valid && axis.valid) {
            double signed_px;
            project_to_axis(prev_pos_full, axis, signed_px);
            x_cm = signed_px * axis.scale_cm_per_px;
            measurement_window.push_back(x_cm);
            if (measurement_window.size() > 3) measurement_window.pop_front();
            if (measurement_window.size() == 3) {
                double values[3] = {
                    measurement_window[0],
                    measurement_window[1],
                    measurement_window[2]
                };
                std::sort(std::begin(values), std::end(values));
                x_cm = values[1];
            }
        }

        // Average several valid detections before changing the mechanical zero.
        // Projecting the average onto the calibrated axis changes only X=0;
        // axis angle and cm/px scale remain untouched.
        if (center_calibrating && ball.valid && axis.valid) {
            center_samples.push_back(prev_pos_full);
            if (center_samples.size() >= kCenterCalibrationSamples) {
                cv::Point2d average(0, 0);
                for (const auto &sample : center_samples) average += sample;
                average *= 1.0 / static_cast<double>(center_samples.size());

                const double denom = axis.a * axis.a + axis.b * axis.b;
                const double t =
                    -(axis.a * average.x + axis.b * average.y + axis.c) / denom;
                axis.origin = cv::Point2d(
                    average.x + axis.a * t,
                    average.y + axis.b * t);
                x_cm = 0.0;
                center_calibrating = false;
                center_saved_message_frames = 120;

                if (save_axis(axis_cfg, axis)) {
                    std::cout << "[center] Saved X=0 at ("
                              << axis.origin.x << ", " << axis.origin.y
                              << ") using " << center_samples.size()
                              << " samples.\n";
                } else {
                    std::cerr << "[center] Failed to save " << axis_cfg << "\n";
                }
            }
        }

        const bool sampling_scale =
            scale_cal_stage == ScaleCalStage::SampleMinus5 ||
            scale_cal_stage == ScaleCalStage::SamplePlus5;
        if (sampling_scale && ball.valid && axis.valid) {
            scale_samples.push_back(prev_pos_full);
            if (scale_samples.size() >= kScaleCalibrationSamples) {
                cv::Point2d average(0, 0);
                for (const auto &sample : scale_samples) average += sample;
                average *= 1.0 / static_cast<double>(scale_samples.size());
                double signed_px = 0.0;
                project_to_axis(average, axis, signed_px);

                if (scale_cal_stage == ScaleCalStage::SampleMinus5) {
                    scale_minus_signed_px = signed_px;
                    scale_cal_stage = ScaleCalStage::WaitPlus5;
                    scale_samples.clear();
                    std::cout << "[scale] -5 cm captured. Move ball to "
                                 "+5 cm and press S.\n";
                } else {
                    const double span_px =
                        std::abs(signed_px - scale_minus_signed_px);
                    scale_cal_stage = ScaleCalStage::Idle;
                    scale_samples.clear();
                    if (span_px >= 5.0) {
                        axis.scale_cm_per_px = 10.0 / span_px;
                        scale_saved_message_frames = 180;
                        double current_signed_px = 0.0;
                        project_to_axis(prev_pos_full, axis, current_signed_px);
                        x_cm = current_signed_px * axis.scale_cm_per_px;
                        if (save_axis(axis_cfg, axis)) {
                            std::cout << "[scale] Saved 10 cm / " << span_px
                                      << " px = " << axis.scale_cm_per_px
                                      << " cm/px. Center unchanged.\n";
                        } else {
                            std::cerr << "[scale] Failed to save "
                                      << axis_cfg << "\n";
                        }
                    } else {
                        std::cerr << "[scale] Points are too close; "
                                     "calibration cancelled.\n";
                    }
                }
            }
        }


        double inst_fps = (dt > 0) ? 1.0 / dt : 0.0;
        fps = fps_alpha * inst_fps + (1.0 - fps_alpha) * fps;

        // ── Update filter + confidence (under lock, for sender thread) ──
        double filtered_x, filtered_v;
        {
            std::lock_guard<std::mutex> lk(state.mtx);
            state.filter.predict(dt);
            if (center_calibrating ||
                scale_cal_stage != ScaleCalStage::Idle) {
                state.filter.reset();
                state.output_initialized = false;
                state.filter_initialized = false;
                state.last_confidence = 0.0;
            } else if (ball.valid) {
                state.filter.update(x_cm, dt);
                state.filter_initialized = true;
                state.last_confidence = ball.confidence;
            } else if (missed_frames > kMaxPredictionFrames) {
                // Reacquire inside the track band instead of drifting indefinitely.
                state.filter.reset();
                state.output_initialized = false;
                state.filter_initialized = false;
                state.last_confidence = 0.0;
                has_visual_track = false;
                visual_velocity_roi = cv::Point2d(0, 0);
                measurement_window.clear();
            } else if (state.filter_initialized) {
                // Hold a continuous but increasingly conservative prediction
                // through short detection gaps.
                if (missed_frames > 2) state.filter.v *= 0.80;
                state.last_confidence *= 0.90;
            }
            if (state.filter_initialized) {
                const double speed = std::abs(state.filter.v);
                const double deadband = kMaxStationaryDeadbandCm *
                    std::clamp(1.0 - speed / kDeadbandOffSpeedCmS, 0.0, 1.0);
                if (!state.output_initialized) {
                    state.output_x = state.filter.x;
                    state.output_initialized = true;
                } else if (std::abs(state.filter.x - state.output_x) >= deadband) {
                    state.output_x = state.filter.x;
                }
            } else {
                state.output_x = 0.0;
                state.output_initialized = false;
            }
            filtered_x = state.output_x;
            filtered_v = state.filter.v;
        }

        // ── Display ──
        if (!cfg.headless) {
            display = frame.clone();
            BallResult ball_disp = ball;
            ball_disp.center = prev_pos_full;
            draw_overlay_axis(display, axis, ball_disp, filtered_x,
                              use_axis_roi ? &axis_roi : nullptr);
            draw_hud(display, filtered_x, filtered_v,
                     ball.confidence, fps, axis.valid,
                     det_cfg.expected_radius, ball.radius_px, ball.valid);
            std::string calibration_text;
            if (center_calibrating) {
                calibration_text = "CENTER CAL: hold ball still "
                    + std::to_string(center_samples.size()) + "/"
                    + std::to_string(kCenterCalibrationSamples);
            } else if (scale_cal_stage == ScaleCalStage::SampleMinus5) {
                calibration_text = "SCALE CAL: hold at -5cm "
                    + std::to_string(scale_samples.size()) + "/"
                    + std::to_string(kScaleCalibrationSamples);
            } else if (scale_cal_stage == ScaleCalStage::WaitPlus5) {
                calibration_text = "Move ball to +5cm, then press S";
            } else if (scale_cal_stage == ScaleCalStage::SamplePlus5) {
                calibration_text = "SCALE CAL: hold at +5cm "
                    + std::to_string(scale_samples.size()) + "/"
                    + std::to_string(kScaleCalibrationSamples);
            } else if (scale_saved_message_frames > 0) {
                calibration_text = "SCALE SAVED: -5cm to +5cm = 10cm";
            } else if (center_saved_message_frames > 0) {
                calibration_text = "CENTER SAVED: current ball position is X=0";
            } else {
                calibration_text = "C: center zero   S: calibrate -5cm/+5cm scale";
            }
            cv::putText(
                display, calibration_text, cv::Point(5, display.rows - 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.45,
                (center_calibrating || scale_cal_stage != ScaleCalStage::Idle)
                    ? cv::Scalar(0, 255, 255)
                    : cv::Scalar(255, 220, 80),
                1);
            cv::imshow("Ball Tracker", display);
        }
        if (center_saved_message_frames > 0) --center_saved_message_frames;
        if (scale_saved_message_frames > 0) --scale_saved_message_frames;

        int key = cfg.headless ? -1 : (cv::waitKey(1) & 0xFF);
        if (key == 27) break;   // ESC
        if (key == 'r') {
            std::lock_guard<std::mutex> lk(state.mtx);
            state.filter.reset();
            state.output_initialized = false;
            state.filter_initialized = false;
            state.last_confidence = 0.0;
            measurement_window.clear();
        }
        if ((key == 'c' || key == 'C') && axis.valid &&
            scale_cal_stage == ScaleCalStage::Idle) {
            center_samples.clear();
            center_calibrating = true;
            center_saved_message_frames = 0;
            std::lock_guard<std::mutex> lk(state.mtx);
            state.filter.reset();
            state.output_initialized = false;
            state.filter_initialized = false;
            state.last_confidence = 0.0;
            measurement_window.clear();
            std::cout << "[center] Calibration started; hold the ball at "
                         "the mechanical center.\n";
        }
        if ((key == 's' || key == 'S') && axis.valid &&
            !center_calibrating) {
            if (scale_cal_stage == ScaleCalStage::Idle) {
                scale_samples.clear();
                scale_cal_stage = ScaleCalStage::SampleMinus5;
                scale_saved_message_frames = 0;
                std::cout << "[scale] Capturing -5 cm; hold the ball still.\n";
            } else if (scale_cal_stage == ScaleCalStage::WaitPlus5) {
                scale_samples.clear();
                scale_cal_stage = ScaleCalStage::SamplePlus5;
                std::cout << "[scale] Capturing +5 cm; hold the ball still.\n";
            }
            std::lock_guard<std::mutex> lk(state.mtx);
            state.filter.reset();
            state.output_initialized = false;
            state.filter_initialized = false;
            state.last_confidence = 0.0;
            measurement_window.clear();
        }
    }

    // ── Shutdown ──
    state.running.store(false, std::memory_order_relaxed);
    if (sender.joinable()) sender.join();

    frame_capture.stop();
    cap.release();
    cv::destroyAllWindows();
    std::cout << "Tracker stopped.\n";
    return 0;
}
