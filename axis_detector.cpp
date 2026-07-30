#include "axis_detector.hpp"
#include <fstream>
#include <iostream>
#include <cmath>
#include <algorithm>

bool load_axis(const std::string &path, AxisLine &axis) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    f >> axis.a >> axis.b >> axis.c;
    f >> axis.origin.x >> axis.origin.y;
    f >> axis.scale_cm_per_px;
    axis.valid = f.good();
    return axis.valid;
}

bool save_axis(const std::string &path, const AxisLine &axis) {
    std::ofstream f(path);
    if (!f.is_open()) return false;
    f << axis.a << " " << axis.b << " " << axis.c << "\n";
    f << axis.origin.x << " " << axis.origin.y << "\n";
    f << axis.scale_cm_per_px << "\n";
    return f.good();
}

bool detect_axis(const cv::Mat &gray_roi, const cv::Size &roi_offset, AxisLine &axis) {
    cv::Mat edges;
    cv::Canny(gray_roi, edges, 50, 150);

    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(edges, lines, 1, CV_PI / 180, 30, 60, 10);

    if (lines.size() < 2) {
        std::cerr << "Axis: not enough lines detected (" << lines.size() << ")" << std::endl;
        return false;
    }

    // Collect line angles and midpoints
    std::vector<double> angles;
    std::vector<cv::Point2d> midpoints;
    for (const auto &l : lines) {
        double dx = l[2] - l[0];
        double dy = l[3] - l[1];
        double len = std::sqrt(dx * dx + dy * dy);
        if (len < 20) continue;  // skip short lines
        double angle = std::atan2(dy, dx);
        angles.push_back(angle);
        midpoints.emplace_back((l[0] + l[2]) / 2.0, (l[1] + l[3]) / 2.0);
    }

    if (angles.size() < 2) return false;

    // Find dominant angle (median of angles, ignoring perpendicular ones)
    std::sort(angles.begin(), angles.end());
    double dominant_angle = angles[angles.size() / 2];

    // Collect points from lines with angle close to dominant
    std::vector<cv::Point2d> axis_points;
    for (size_t i = 0; i < angles.size(); ++i) {
        double diff = std::abs(angles[i] - dominant_angle);
        if (diff > CV_PI / 2) diff = CV_PI - diff;  // handle angle wrapping
        if (diff < 0.3) {  // within ~17 degrees
            axis_points.push_back(midpoints[i]);
        }
    }

    if (axis_points.size() < 3) return false;

    // RANSAC-style line fit: pick 2 random points, fit line, count inliers
    cv::Vec4d best_line;
    int best_inliers = 0;
    for (int iter = 0; iter < 50; ++iter) {
        int i1 = rand() % axis_points.size();
        int i2 = rand() % axis_points.size();
        if (i1 == i2) continue;

        double dx = axis_points[i2].x - axis_points[i1].x;
        double dy = axis_points[i2].y - axis_points[i1].y;
        double len = std::sqrt(dx * dx + dy * dy);
        if (len < 1) continue;

        // Line: a*x + b*y + c = 0, where a=dy/len, b=-dx/len, c=-(a*x1+b*y1)
        double a = dy / len;
        double b = -dx / len;
        double c = -(a * axis_points[i1].x + b * axis_points[i1].y);

        int inliers = 0;
        for (const auto &p : axis_points) {
            double dist = std::abs(a * p.x + b * p.y + c);
            if (dist < 3.0) ++inliers;
        }
        if (inliers > best_inliers) {
            best_inliers = inliers;
            best_line = cv::Vec4d(a, b, c, 0);
        }
    }

    if (best_inliers < 3) return false;

    // Fit final line using all inliers via linear regression
    axis.a = best_line[0];
    axis.b = best_line[1];
    axis.c = best_line[2];

    // Set origin as midpoint of all axis points projected onto the line
    double sum_px = 0, sum_py = 0, count = 0;
    for (const auto &p : axis_points) {
        double dist = std::abs(axis.a * p.x + axis.b * p.y + axis.c);
        if (dist < 5.0) {
            sum_px += p.x;
            sum_py += p.y;
            count++;
        }
    }
    if (count > 0) {
        double cx = sum_px / count;
        double cy = sum_py / count;
        // Project centroid onto line
        double t = -(axis.a * cx + axis.b * cy + axis.c) / (axis.a * axis.a + axis.b * axis.b);
        axis.origin.x = cx + axis.a * t + roi_offset.width;
        axis.origin.y = cy + axis.b * t + roi_offset.height;
    }

    axis.valid = true;
    return true;
}

double project_to_axis(const cv::Point2d &point, const AxisLine &axis, double &signed_px) {
    if (!axis.valid) { signed_px = 0; return 0; }

    double t = -(axis.a * point.x + axis.b * point.y + axis.c)
             / (axis.a * axis.a + axis.b * axis.b);
    double px = point.x + axis.a * t;
    double py = point.y + axis.b * t;

    double dir_x = -axis.b;
    double dir_y =  axis.a;
    double dir_len = std::sqrt(dir_x * dir_x + dir_y * dir_y);
    if (dir_len > 0) { dir_x /= dir_len; dir_y /= dir_len; }

    signed_px = (px - axis.origin.x) * dir_x + (py - axis.origin.y) * dir_y;

    return std::abs(axis.a * point.x + axis.b * point.y + axis.c)
         / std::sqrt(axis.a * axis.a + axis.b * axis.b);
}

// =============================================================================
// Two-Point Axis Calibration  (mouse-driven GUI)
// =============================================================================

namespace {

struct CalibCtx {
    std::vector<cv::Point2d> points;
    cv::Point2d              ball{-1, -1};   // latest detected ball centre
    double                   ball_r = 0;
    bool                     done   = false;
    bool                     accept = false;
    bool                     cancelled = false;

    // button rectangles (set each frame after drawing)
    cv::Rect btn_setA, btn_setB, btn_undo, btn_done, btn_cancel;
};

static void draw_button(cv::Mat &img, const cv::Rect &r, const std::string &text,
                        const cv::Scalar &fill, const cv::Scalar &border,
                        bool enabled = true) {
    cv::Scalar f = enabled ? fill : cv::Scalar(80, 80, 80);
    cv::Scalar b = enabled ? border : cv::Scalar(50, 50, 50);
    cv::Scalar t = enabled ? cv::Scalar(255, 255, 255) : cv::Scalar(150, 150, 150);

    cv::rectangle(img, r, f, cv::FILLED);
    cv::rectangle(img, r, b, 2);
    int baseline = 0;
    cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    cv::Point org(r.x + (r.width - sz.width) / 2,
                  r.y + (r.height + sz.height) / 2);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, 0.5, t, 1);
}

static void on_mouse(int event, int x, int y, int, void *userdata) {
    auto *ctx = static_cast<CalibCtx *>(userdata);
    if (event != cv::EVENT_LBUTTONDOWN) return;
    cv::Point pt(x, y);

    auto hit = [pt](const cv::Rect &r) { return r.contains(pt); };

    if (hit(ctx->btn_cancel)) {
        ctx->cancelled = true;
        return;
    }
    if (ctx->done) {
        if (hit(ctx->btn_done)) { ctx->accept = true; return; }
        if (hit(ctx->btn_undo)) { ctx->points.pop_back(); ctx->done = false; return; }
        return;
    }
    if (hit(ctx->btn_setA) && ctx->ball.x >= 0) {
        if (ctx->points.size() >= 2) ctx->points.clear();
        ctx->points.push_back(ctx->ball);
        return;
    }
    if (hit(ctx->btn_setB) && ctx->ball.x >= 0 && !ctx->points.empty()) {
        ctx->points.push_back(ctx->ball);
        ctx->done = true;
        return;
    }
    if (hit(ctx->btn_undo) && !ctx->points.empty()) {
        ctx->points.pop_back();
        return;
    }
    // click on image → record ball pos directly (fallback for no auto-detect)
    if (y < 30 || y > ctx->btn_cancel.y - 5) return;  // not on image area
    if (ctx->ball.x >= 0) {
        // auto-detect exists: use it
        if (ctx->points.size() >= 2) ctx->points.clear();
        ctx->points.push_back(ctx->ball);
    } else {
        // manual: use click position
        if (ctx->points.size() >= 2) ctx->points.clear();
        ctx->points.push_back(cv::Point2d(x, y));
    }
}

} // anonymous namespace

bool calibrate_axis_two_point(cv::VideoCapture &cap, AxisLine &axis) {
    CalibCtx ctx;
    cv::namedWindow("Two-Point Axis Calibration", cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback("Two-Point Axis Calibration", on_mouse, &ctx);

    cv::Mat frame, gray, display;
    const int PANEL_H = 52;
    const char *labels[2] = {"A", "B"};

    std::cout << "\n=== Two-Point Axis Calibration ===\n";
    std::cout << "Click [Set A] then move ball and click [Set B].\n\n";

    while (!ctx.cancelled && !ctx.accept) {

        // --- capture & detect ball ---
        cap >> frame;
        if (frame.empty()) break;

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::medianBlur(gray, gray, 5);

        std::vector<cv::Vec3f> circles;
        cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT_ALT,
                         1, 20, 200, 0.5, 8, 80);
        ctx.ball = cv::Point2d(-1, -1);
        ctx.ball_r = 0;
        if (!circles.empty()) {
            float max_r = 0;
            for (const auto &c : circles) {
                if (c[2] > max_r) {
                    max_r = c[2];
                    ctx.ball   = cv::Point2d(c[0], c[1]);
                    ctx.ball_r = c[2];
                }
            }
        }

        // --- build display (image + button panel) ---
        // Pad image bottom with panel area
        int display_h = frame.rows + PANEL_H;
        display = cv::Mat(display_h, frame.cols, CV_8UC3, cv::Scalar(40, 40, 40));
        frame.copyTo(display(cv::Rect(0, 0, frame.cols, frame.rows)));

        // --- draw detected ball ---
        if (ctx.ball.x >= 0) {
            cv::circle(display, ctx.ball, (int)ctx.ball_r, cv::Scalar(0, 255, 0), 2);
            cv::circle(display, ctx.ball, 4, cv::Scalar(0, 0, 255), -1);
            cv::putText(display, "ball", cv::Point((int)ctx.ball.x + 14, (int)ctx.ball.y - 8),
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
        }

        // --- draw recorded points ---
        for (size_t i = 0; i < ctx.points.size(); i++) {
            cv::circle(display, ctx.points[i], 6, cv::Scalar(255, 180, 0), 2);
            cv::circle(display, ctx.points[i], 3, cv::Scalar(0, 0, 255), -1);
            cv::putText(display, labels[i],
                       cv::Point((int)ctx.points[i].x + 12, (int)ctx.points[i].y - 12),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 200, 255), 2);
        }

        // --- if both recorded, draw axis preview ---
        if (ctx.points.size() >= 2) {
            cv::Point2d A = ctx.points[0], B = ctx.points[1];
            cv::line(display, A, B, cv::Scalar(0, 255, 255), 2);
            cv::Point2d mid((A.x + B.x)/2, (A.y + B.y)/2);
            cv::circle(display, mid, 4, cv::Scalar(0, 255, 255), -1);
        } else if (ctx.points.size() == 1 && ctx.ball.x >= 0) {
            cv::line(display, ctx.points[0], ctx.ball,
                     cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
        }

        // --- layout buttons ---
        int base_y = frame.rows + 6;
        int btn_h  = 40;
        int btn_w  = 110;
        int gap    = 8;
        int x_pos  = gap;

        bool have_ball = (ctx.ball.x >= 0);

        if (!ctx.done) {
            // Row: [Set A] [Set B] ... [Undo] [Cancel]
            ctx.btn_setA  = cv::Rect(x_pos, base_y, btn_w, btn_h); x_pos += btn_w + gap;
            ctx.btn_setB  = cv::Rect(x_pos, base_y, btn_w, btn_h); x_pos += btn_w + gap;

            // status text
            std::string status;
            if (ctx.points.empty())
                status = "Move ball to LEFT, click [Set A]";
            else
                status = "Move ball to RIGHT, click [Set B]";
            cv::putText(display, status, cv::Point(x_pos, base_y + 26),
                       cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);

            // right-aligned buttons
            int rx = display.cols - gap;
            ctx.btn_cancel = cv::Rect(rx - btn_w,  base_y, btn_w, btn_h); rx -= btn_w + gap;
            ctx.btn_undo   = cv::Rect(rx - btn_w,  base_y, btn_w, btn_h); rx -= btn_w + gap;
            ctx.btn_done   = cv::Rect(0, 0, 0, 0);

            draw_button(display, ctx.btn_setA,   "Set A",  cv::Scalar(0, 100, 0),   cv::Scalar(0, 200, 0),   have_ball);
            draw_button(display, ctx.btn_setB,   "Set B",  cv::Scalar(0, 80, 0),    cv::Scalar(0, 180, 0),   have_ball && !ctx.points.empty());
            draw_button(display, ctx.btn_undo,   "Undo",   cv::Scalar(80, 60, 20),  cv::Scalar(160, 120, 40), !ctx.points.empty());
            draw_button(display, ctx.btn_cancel, "Cancel", cv::Scalar(60, 20, 20),  cv::Scalar(140, 40, 40),  true);
        } else {
            // Both points set: [Accept] [Retry] [Cancel]
            ctx.btn_setA = ctx.btn_setB = ctx.btn_undo = cv::Rect(0, 0, 0, 0);

            std::string info = "A→B: "
                + std::to_string((int)cv::norm(ctx.points[0] - ctx.points[1])) + " px";
            cv::putText(display, info, cv::Point(x_pos, base_y + 26),
                       cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 0), 1);

            int rx = display.cols - gap;
            ctx.btn_cancel = cv::Rect(rx - btn_w,  base_y, btn_w, btn_h); rx -= btn_w + gap;
            ctx.btn_undo   = cv::Rect(rx - btn_w,  base_y, btn_w, btn_h); rx -= btn_w + gap;
            ctx.btn_done   = cv::Rect(rx - btn_w,  base_y, btn_w, btn_h);

            draw_button(display, ctx.btn_done,   "Accept", cv::Scalar(0, 80, 0),   cv::Scalar(0, 200, 0),   true);
            draw_button(display, ctx.btn_undo,   "Retry",  cv::Scalar(80, 60, 20), cv::Scalar(160, 120, 40), true);
            draw_button(display, ctx.btn_cancel, "Cancel", cv::Scalar(60, 20, 20), cv::Scalar(140, 40, 40),  true);
        }

        cv::imshow("Two-Point Axis Calibration", display);
        int key = cv::waitKey(30) & 0xFF;
        if (key == 27) { ctx.cancelled = true; }
    }

    cv::setMouseCallback("Two-Point Axis Calibration", nullptr, nullptr);
    cv::destroyWindow("Two-Point Axis Calibration");

    if (ctx.cancelled || !ctx.accept || ctx.points.size() < 2) return false;

    // --- compute axis from two points ---
    cv::Point2d A = ctx.points[0], B = ctx.points[1];
    double dx = B.x - A.x, dy = B.y - A.y;
    double pixel_dist = std::sqrt(dx * dx + dy * dy);
    if (pixel_dist < 5) { std::cerr << "Points too close!\n"; return false; }

    double a = dy / pixel_dist;
    double b = -dx / pixel_dist;
    double mx = (A.x + B.x) / 2.0, my = (A.y + B.y) / 2.0;
    double c = -(a * mx + b * my);

    axis.a = a; axis.b = b; axis.c = c;
    axis.origin = cv::Point2d(mx, my);
    axis.valid = true;

    // --- scale calibration ---
    std::cout << "\n--- Calibration Result ---\n";
    std::cout << "  Pixel distance A→B: " << (int)pixel_dist << " px\n";
    std::cout << "  Origin: (" << (int)mx << ", " << (int)my << ")\n";
    std::cout << "Enter known distance A→B (cm) [0=keep " << axis.scale_cm_per_px << "]: ";
    double known_cm = 0;
    std::cin >> known_cm;
    if (known_cm > 0) axis.scale_cm_per_px = known_cm / pixel_dist;
    std::cout << "  Scale: " << axis.scale_cm_per_px << " cm/px\n";

    return true;
}

AxisROI compute_axis_roi(const AxisLine &axis,
                         double half_width_px, double,
                         int frame_w, int frame_h)
{
    double ddx = -axis.b, ddy = axis.a;
    double dlen = std::sqrt(ddx * ddx + ddy * ddy);
    if (dlen < 1e-9) dlen = 1;
    ddx /= dlen; ddy /= dlen;
    double ndx = axis.a, ndy = axis.b;

    // clip axis line to frame edges
    cv::Rect frame_rect(0, 0, frame_w, frame_h);
    cv::Point pt1((int)(axis.origin.x - 9999 * ddx), (int)(axis.origin.y - 9999 * ddy));
    cv::Point pt2((int)(axis.origin.x + 9999 * ddx), (int)(axis.origin.y + 9999 * ddy));
    cv::clipLine(frame_rect, pt1, pt2);

    cv::Point2d c[4];
    c[0] = cv::Point2d(pt2) + half_width_px * cv::Point2d(ndx, ndy);
    c[1] = cv::Point2d(pt2) - half_width_px * cv::Point2d(ndx, ndy);
    c[2] = cv::Point2d(pt1) - half_width_px * cv::Point2d(ndx, ndy);
    c[3] = cv::Point2d(pt1) + half_width_px * cv::Point2d(ndx, ndy);

    double min_x = c[0].x, max_x = c[0].x;
    double min_y = c[0].y, max_y = c[0].y;
    for (int i = 1; i < 4; ++i) {
        if (c[i].x < min_x) min_x = c[i].x;
        if (c[i].x > max_x) max_x = c[i].x;
        if (c[i].y < min_y) min_y = c[i].y;
        if (c[i].y > max_y) max_y = c[i].y;
    }
    min_x = std::max(0.0, min_x); max_x = std::min((double)(frame_w - 1), max_x);
    min_y = std::max(0.0, min_y); max_y = std::min((double)(frame_h - 1), max_y);

    AxisROI roi;
    roi.rect   = cv::Rect((int)min_x, (int)min_y, (int)(max_x - min_x + 1), (int)(max_y - min_y + 1));
    roi.offset = cv::Point2d(min_x, min_y);
    return roi;
}
