#include "axis_detector.hpp"

#include <fstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>

bool load_axis(const std::string &path, AxisLine &axis) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "[axis] Failed to open axis file: " << path << std::endl;
        return false;
    }
    double a, b, c, ox, oy, scale;
    file >> a >> b >> c >> ox >> oy >> scale;
    if (file.fail()) {
        std::cerr << "[axis] Invalid axis file format: " << path << std::endl;
        return false;
    }
    axis.a = a;
    axis.b = b;
    axis.c = c;
    axis.origin = cv::Point2d(ox, oy);
    axis.scale_cm_per_px = scale;
    axis.valid = true;
    return true;
}

bool save_axis(const std::string &path, const AxisLine &axis) {
    std::ofstream file(path);
    if (!file.is_open()) {
        std::cerr << "[axis] Failed to write axis file: " << path << std::endl;
        return false;
    }
    file << axis.a << " " << axis.b << " " << axis.c << " "
         << axis.origin.x << " " << axis.origin.y << " "
         << axis.scale_cm_per_px;
    return !file.fail();
}

bool detect_axis(const cv::Mat &gray_frame, AxisLine &axis) {
    if (gray_frame.empty()) {
        return false;
    }

    // Canny edge detection
    cv::Mat edges;
    cv::Canny(gray_frame, edges, 50, 150);

    // HoughLinesP to find line segments
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(edges, lines, 1, CV_PI / 180, 50, 30, 10);

    if (lines.size() < 10) {
        axis.valid = false;
        return false;
    }

    // Collect line angles
    std::vector<double> angles;
    std::vector<cv::Point2d> all_points;
    for (const auto &ln : lines) {
        double dx = ln[2] - ln[0];
        double dy = ln[3] - ln[1];
        double angle = std::atan2(dy, dx);
        // Normalize to [-pi/2, pi/2)
        while (angle >= CV_PI / 2) angle -= CV_PI;
        while (angle < -CV_PI / 2) angle += CV_PI;
        angles.push_back(angle);
        all_points.push_back(cv::Point2d(ln[0], ln[1]));
        all_points.push_back(cv::Point2d(ln[2], ln[3]));
    }

    // Cluster lines by angle using simple histogram
    const int BINS = 18;
    std::vector<int> hist(BINS, 0);
    std::vector<std::vector<size_t>> bin_members(BINS);
    double bin_width = CV_PI / BINS;
    for (size_t i = 0; i < angles.size(); ++i) {
        int bin = static_cast<int>((angles[i] + CV_PI / 2) / bin_width);
        bin = std::max(0, std::min(BINS - 1, bin));
        hist[bin]++;
        bin_members[bin].push_back(i);
    }

    // Find dominant cluster
    int best_bin = static_cast<int>(std::distance(hist.begin(),
        std::max_element(hist.begin(), hist.end())));
    if (hist[best_bin] < 5) {
        axis.valid = false;
        return false;
    }

    // Collect points from dominant cluster for RANSAC
    std::vector<cv::Point2d> cluster_pts;
    for (size_t idx : bin_members[best_bin]) {
        const auto &ln = lines[idx];
        cluster_pts.push_back(cv::Point2d(ln[0], ln[1]));
        cluster_pts.push_back(cv::Point2d(ln[2], ln[3]));
    }

    // RANSAC line fit to dominant cluster
    cv::Vec4f fitted_line;
    cv::fitLine(cluster_pts, fitted_line, cv::DIST_L2, 0, 0.01, 0.01);
    double vx = fitted_line[0];
    double vy = fitted_line[1];
    double cx = fitted_line[2];
    double cy = fitted_line[3];

    // Convert to ax + by + c = 0 form
    axis.a = vy;
    axis.b = -vx;
    axis.c = -(vy * cx - vx * cy);

    // Detect scale marks: short lines perpendicular to main axis
    // These are candidates for calibration
    double main_angle = std::atan2(vy, vx);
    std::vector<double> scale_positions;
    for (const auto &ln : lines) {
        double dx = ln[2] - ln[0];
        double dy = ln[3] - ln[1];
        double len = std::sqrt(dx * dx + dy * dy);
        if (len < 5 || len > 25) continue; // short marks

        double sa = std::atan2(dy, dx);
        double angle_diff = std::abs(sa - main_angle);
        while (angle_diff > CV_PI) angle_diff -= CV_PI;
        while (angle_diff > CV_PI / 2) angle_diff = CV_PI - angle_diff;

        // Perpendicular to main axis (within ~15 degrees)
        if (std::abs(angle_diff - CV_PI / 2) < 0.26) {
            // Project midpoint onto axis
            double mx = (ln[0] + ln[2]) * 0.5;
            double my = (ln[1] + ln[3]) * 0.5;
            double t = -(axis.a * mx + axis.b * my + axis.c) / (axis.a * axis.a + axis.b * axis.b);
            double px = mx + axis.a * t;
            double py = my + axis.b * t;

            // Signed distance along axis from center point
            double signed_px;
            project_to_axis(cv::Point2d(px, py), axis, signed_px);
            scale_positions.push_back(signed_px);
        }
    }

    // Compute axis origin as the midpoint of all projected points
    if (!scale_positions.empty()) {
        double sum = std::accumulate(scale_positions.begin(), scale_positions.end(), 0.0);
        double mean_pos = sum / scale_positions.size();

        // Set origin to mean position along axis
        double dir_len = std::sqrt(vx * vx + vy * vy);
        double dx = vx / dir_len;
        double dy = vy / dir_len;
        axis.origin.x = cx + dx * mean_pos;
        axis.origin.y = cy + dy * mean_pos;
    } else {
        // Fallback: use line center point
        axis.origin = cv::Point2d(cx, cy);
    }

    axis.valid = true;
    return true;
}

double project_to_axis(const cv::Point2d &point, const AxisLine &axis, double &signed_px) {
    // Perpendicular projection: find t such that (cx + a*t, cy + b*t)
    // satisfies ax + by + c = 0 at the projected point
    // t = -(a*cx + b*cy + c) / (a*a + b*b)
    double denom = axis.a * axis.a + axis.b * axis.b;
    double t = -(axis.a * point.x + axis.b * point.y + axis.c) / denom;

    // Projected point on the axis line
    double px = point.x + axis.a * t;
    double py = point.y + axis.b * t;

    // Direction unit vector along axis
    double dir_len = std::sqrt(axis.a * axis.a + axis.b * axis.b);
    // Note: axis direction is perpendicular to (a,b), i.e. direction is (b, -a) or (-b, a)
    // ax + by + c = 0 means normal is (a,b); direction vector is (b, -a)
    double dx = axis.b / dir_len;     // using (b, -a) as direction
    double dy = -axis.a / dir_len;

    // Signed distance from origin to projected point along axis direction
    signed_px = (px - axis.origin.x) * dx + (py - axis.origin.y) * dy;

    return std::sqrt((point.x - px) * (point.x - px) + (point.y - py) * (point.y - py));
}
