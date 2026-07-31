#include "ball_detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#if __has_include(<opencv2/geometry/2d.hpp>)
#include <opencv2/geometry/2d.hpp>
#endif
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double circularity(double area, double perimeter) {
    if (perimeter <= 0.0) return 0.0;
    return 4.0 * M_PI * area / (perimeter * perimeter);
}

static double perimeter_gradient_score(const cv::Mat &grad_x, const cv::Mat &grad_y,
                                       cv::Point2d center, double radius,
                                       int n_samples = 20) {
    if (radius < 2) return 0.0;
    double sum = 0.0;
    int valid = 0;
    for (int i = 0; i < n_samples; ++i) {
        double angle = 2.0 * M_PI * i / n_samples;
        int x = static_cast<int>(center.x + radius * std::cos(angle));
        int y = static_cast<int>(center.y + radius * std::sin(angle));
        if (x < 1 || x >= grad_x.cols - 1 || y < 1 || y >= grad_x.rows - 1) continue;
        sum += std::sqrt((double)(grad_x.at<short>(y,x) * grad_x.at<short>(y,x)
                                + grad_y.at<short>(y,x) * grad_y.at<short>(y,x)));
        ++valid;
    }
    if (valid < 5) return 0.0;
    return (sum / valid) / 255.0;
}

static double radial_edge_coverage(const cv::Mat &grad_x, const cv::Mat &grad_y,
                                   cv::Point2d center, double radius,
                                   int n_samples = 36) {
    if (radius < 2.0) return 0.0;
    int covered = 0;
    int valid = 0;
    for (int i = 0; i < n_samples; ++i) {
        const double angle = 2.0 * M_PI * i / n_samples;
        const double ux = std::cos(angle);
        const double uy = std::sin(angle);
        const int x = cvRound(center.x + radius * ux);
        const int y = cvRound(center.y + radius * uy);
        if (x < 1 || x >= grad_x.cols - 1 || y < 1 || y >= grad_x.rows - 1) continue;

        const double dx = grad_x.at<short>(y, x);
        const double dy = grad_y.at<short>(y, x);
        const double magnitude = std::hypot(dx, dy);
        const double alignment = magnitude > 1.0
            ? std::abs(dx * ux + dy * uy) / magnitude
            : 0.0;
        if (magnitude >= 24.0 && alignment >= 0.55) ++covered;
        ++valid;
    }
    return valid > 0 ? static_cast<double>(covered) / valid : 0.0;
}

static bool circle_fits_image(const cv::Mat &image,
                              cv::Point2d center, double radius) {
    constexpr double margin = 2.0;
    return center.x - radius >= margin &&
           center.y - radius >= margin &&
           center.x + radius < image.cols - margin &&
           center.y + radius < image.rows - margin;
}

static double interior_exterior_contrast(const cv::Mat &gray,
                                         cv::Point2d center, double radius) {
    double r_inner  = radius * 0.65;
    double r_outer1 = radius * 1.15;
    double r_outer2 = radius * 1.50;
    if (r_inner < 2) return 0.0;

    double sum_inner = 0.0, sum_outer = 0.0;
    int cnt_inner = 0, cnt_outer = 0;
    int y0 = std::max(0,    (int)(center.y - r_outer2));
    int y1 = std::min(gray.rows, (int)(center.y + r_outer2));
    int x0 = std::max(0,    (int)(center.x - r_outer2));
    int x1 = std::min(gray.cols, (int)(center.x + r_outer2));

    for (int y = y0; y < y1; ++y) {
        const uchar *row = gray.ptr<uchar>(y);
        double dy = y - center.y;
        for (int x = x0; x < x1; ++x) {
            double dx = x - center.x;
            double d2 = dx * dx + dy * dy;
            if (d2 < r_inner * r_inner)      { sum_inner += row[x]; ++cnt_inner; }
            else if (d2 >= r_outer1 * r_outer1 && d2 <= r_outer2 * r_outer2)
                                             { sum_outer += row[x]; ++cnt_outer; }
        }
    }
    if (cnt_inner < 6 || cnt_outer < 12) return 0.0;
    return std::abs(sum_inner / cnt_inner - sum_outer / cnt_outer) / 255.0;
}

// Fraction of interior pixels that are saturated (> 240).  Reflections
// typically have large saturated patches; real steel balls don't.
static double saturation_fraction(const cv::Mat &gray,
                                  cv::Point2d center, double radius) {
    double r_chk = radius * 0.70;
    if (r_chk < 2) return 0.0;
    int sat = 0, total = 0;
    int y0 = std::max(0, (int)(center.y - r_chk));
    int y1 = std::min(gray.rows, (int)(center.y + r_chk));
    int x0 = std::max(0, (int)(center.x - r_chk));
    int x1 = std::min(gray.cols, (int)(center.x + r_chk));
    for (int y = y0; y < y1; ++y) {
        const uchar *row = gray.ptr<uchar>(y);
        double dy = y - center.y;
        for (int x = x0; x < x1; ++x) {
            double dx = x - center.x;
            if (dx*dx + dy*dy > r_chk*r_chk) continue;
            ++total;
            if (row[x] > 240) ++sat;
        }
    }
    if (total < 20) return 0.0;
    return (double)sat / total;
}

// Interior intensity variance.  High variance = patchy texture (reflection).
// Low variance = uniform surface (real ball).
static bool in_track_band(const DetectionConfig &cfg, cv::Point2d center) {
    if (!cfg.use_track_line || cfg.track_half_width_px <= 0.0) return true;
    const double a = cfg.track_line[0], b = cfg.track_line[1], c = cfg.track_line[2];
    const double norm = std::sqrt(a * a + b * b);
    if (norm < 1e-9) return true;
    return std::abs(a * center.x + b * center.y + c) / norm <= cfg.track_half_width_px;
}

static double interior_variance(const cv::Mat &gray,
                                cv::Point2d center, double radius) {
    double r_chk = radius * 0.65;
    if (r_chk < 2) return 1e9;
    double sum = 0, sum2 = 0;
    int n = 0;
    int y0 = std::max(0, (int)(center.y - r_chk));
    int y1 = std::min(gray.rows, (int)(center.y + r_chk));
    int x0 = std::max(0, (int)(center.x - r_chk));
    int x1 = std::min(gray.cols, (int)(center.x + r_chk));
    for (int y = y0; y < y1; ++y) {
        const uchar *row = gray.ptr<uchar>(y);
        double dy = y - center.y;
        for (int x = x0; x < x1; ++x) {
            double dx = x - center.x;
            if (dx*dx + dy*dy > r_chk*r_chk) continue;
            double v = row[x];
            sum += v; sum2 += v*v; ++n;
        }
    }
    if (n < 15) return 1e9;
    return (sum2 - sum*sum/n) / n;  // variance
}

static double interior_intensity_span(const cv::Mat &gray,
                                      cv::Point2d center, double radius) {
    const double r_chk = radius * 0.70;
    if (r_chk < 2.0) return 0.0;

    std::vector<uchar> pixels;
    pixels.reserve(static_cast<size_t>(M_PI * r_chk * r_chk));
    const int y0 = std::max(0, cvFloor(center.y - r_chk));
    const int y1 = std::min(gray.rows, cvCeil(center.y + r_chk));
    const int x0 = std::max(0, cvFloor(center.x - r_chk));
    const int x1 = std::min(gray.cols, cvCeil(center.x + r_chk));
    for (int y = y0; y < y1; ++y) {
        const uchar *row = gray.ptr<uchar>(y);
        for (int x = x0; x < x1; ++x) {
            const double dx = x - center.x;
            const double dy = y - center.y;
            if (dx * dx + dy * dy <= r_chk * r_chk) pixels.push_back(row[x]);
        }
    }
    if (pixels.size() < 20) return 0.0;
    std::sort(pixels.begin(), pixels.end());
    const size_t p10 = pixels.size() / 10;
    const size_t p90 = pixels.size() * 9 / 10;
    return static_cast<double>(pixels[p90]) - pixels[p10];
}

struct HoughPass {
    int    min_radius, max_radius;
    int    param1;
    double param2;
};

// ---------------------------------------------------------------------------
// Hough + validate on a preprocessed image.  Returns best candidate score.
// Writes results to 'cands'.
// ---------------------------------------------------------------------------
struct HoughCandidate {
    cv::Point2d center;
    double      radius, edge_score, contrast, radial_coverage, score;
};

struct DetectorWorkspace {
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.5, cv::Size(8, 8));
    cv::Mat equalized;
    cv::Mat smooth;
    cv::Mat grad_x;
    cv::Mat grad_y;
    cv::Mat edges;
    std::vector<cv::Vec3f> circles;
    std::vector<std::vector<cv::Point>> contours;
};

static DetectorWorkspace &workspace() {
    static thread_local DetectorWorkspace instance;
    return instance;
}

static void run_hough_passes(const cv::Mat &gray,
                             const cv::Mat &grad_x, const cv::Mat &grad_y,
                             const DetectionConfig &cfg,
                             const cv::Point2d &prev_position, bool has_prev,
                             double search_radius,
                             const HoughPass *passes, int n_passes,
                             std::vector<HoughCandidate> &cands,
                             std::vector<cv::Vec3f> &circles)
{
    for (int pi = 0; pi < n_passes; ++pi) {
        const HoughPass &hp = passes[pi];

        circles.clear();
        cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT_ALT,
                         1.1, 12, hp.param1, hp.param2,
                         hp.min_radius, hp.max_radius);

        if (circles.size() > 20) circles.resize(20);

        for (const auto &c : circles) {
            cv::Point2d ctr(c[0], c[1]);
            double r = c[2];

            if (!circle_fits_image(gray, ctr, r)) continue;
            if (cfg.use_expected_radius) {
                double min_r = cfg.expected_radius * (1.0 - cfg.radius_tolerance);
                double max_r = cfg.expected_radius * (1.0 + cfg.radius_tolerance);
                if (r < min_r || r > max_r) continue;
            }
            if (!in_track_band(cfg, ctr)) continue;

            if (has_prev) {
                double dx = ctr.x - prev_position.x;
                double dy = ctr.y - prev_position.y;
                if (dx * dx + dy * dy > search_radius * search_radius) continue;
            }

            double edge_sc = perimeter_gradient_score(grad_x, grad_y, ctr, r);
            if (edge_sc < 0.035) continue;
            double radial_coverage = radial_edge_coverage(grad_x, grad_y, ctr, r);
            const double min_coverage = has_prev ? 0.30 : 0.48;
            if (radial_coverage < min_coverage) continue;
            double contrast = interior_exterior_contrast(gray, ctr, r);
            if (contrast < 0.025) continue;

            // specular / reflection rejection
            double sat_frac = saturation_fraction(gray, ctr, r);
            if (sat_frac > 0.30) continue;   // >30% saturated → reflection
            double var = interior_variance(gray, ctr, r);
            if (var > 4000.0) continue;       // patchy texture → reflection
            const double intensity_span = interior_intensity_span(gray, ctr, r);
            const double min_span = has_prev ? 45.0 : 68.0;
            if (intensity_span < min_span) continue;

            double rad_err = std::abs(r - cfg.expected_radius)
                           / std::max(cfg.expected_radius, 1.0);
            double sc = contrast * 0.40 + edge_sc * 0.40
                      + radial_coverage * 0.20
                      + (1.0 - std::min(rad_err, 1.0)) * 0.10;

            if (has_prev) {
                double dx = ctr.x - prev_position.x;
                double dy = ctr.y - prev_position.y;
                double d = std::sqrt(dx * dx + dy * dy);
                sc += std::max(0.0, 1.0 - d / cfg.max_displacement) * 0.10;
            }

            cands.push_back({ctr, r, edge_sc, contrast, radial_coverage, sc});
        }
    }
}

// Hough configs — 4 passes from strict to rescue
static const HoughPass kAcquisitionPasses[] = {
    { 8,  22, 210, 0.50},
    {14,  35, 170, 0.42},
    {25,  55, 130, 0.34},
    { 5,  60,  90, 0.26},
};

static const HoughPass kTrackingPrimaryPass[] = {
    {14, 28, 170, 0.38},
};

static const HoughPass kTrackingRescuePasses[] = {
    { 8, 22, 210, 0.50},
    {22, 36, 145, 0.36},
    { 5, 60,  90, 0.26},
};

// ---------------------------------------------------------------------------
// detect_ball  —  accuracy-first (no FPS budget)
// ---------------------------------------------------------------------------
BallResult detect_ball(const cv::Mat &gray_roi,
                       const DetectionConfig &cfg,
                       const cv::Point2d &prev_position,
                       bool has_prev)
{
    BallResult result;
    DetectorWorkspace &ws = workspace();
    std::vector<HoughCandidate> all_cands;
    all_cands.reserve(80);

    DetectionConfig local_cfg = cfg;
    cv::Point2d local_prev = prev_position;
    cv::Point2d search_offset(0, 0);
    cv::Mat detection_roi = gray_roi;

    // During tracking, preprocess only a narrow horizontal window around the
    // prediction. The window expands automatically with the recovery gate.
    if (has_prev && !gray_roi.empty()) {
        const double half_width = std::clamp(
            cfg.max_displacement + cfg.expected_radius + 16.0, 60.0, 120.0);
        const int x0 = std::max(0, cvFloor(prev_position.x - half_width));
        const int x1 = std::min(gray_roi.cols, cvCeil(prev_position.x + half_width));
        if (x1 - x0 >= 2 * cfg.min_radius + 8) {
            const cv::Rect search_rect(x0, 0, x1 - x0, gray_roi.rows);
            detection_roi = gray_roi(search_rect);
            search_offset = cv::Point2d(search_rect.x, search_rect.y);
            local_prev -= search_offset;
            if (local_cfg.use_track_line) {
                local_cfg.track_line[2] +=
                    local_cfg.track_line[0] * search_offset.x +
                    local_cfg.track_line[1] * search_offset.y;
            }
        }
    }

    const double search_radius = has_prev ? local_cfg.max_displacement : 1e9;

    ws.clahe->apply(detection_roi, ws.equalized);
    cv::GaussianBlur(ws.equalized, ws.smooth, cv::Size(7, 7), 1.5);
    cv::Sobel(ws.smooth, ws.grad_x, CV_16S, 1, 0, 3);
    cv::Sobel(ws.smooth, ws.grad_y, CV_16S, 0, 1, 3);

    if (has_prev) {
        run_hough_passes(
            ws.smooth, ws.grad_x, ws.grad_y, local_cfg,
            local_prev, true, search_radius,
            kTrackingPrimaryPass, 1, all_cands, ws.circles);
        if (all_cands.empty()) {
            run_hough_passes(
                ws.smooth, ws.grad_x, ws.grad_y, local_cfg,
                local_prev, true, search_radius,
                kTrackingRescuePasses, 3, all_cands, ws.circles);
        }
    } else {
        run_hough_passes(
            ws.smooth, ws.grad_x, ws.grad_y, local_cfg,
            local_prev, false, search_radius,
            kAcquisitionPasses, 4, all_cands, ws.circles);
    }

    // ==== Pick best Hough candidate ====
    if (!all_cands.empty()) {
        std::sort(all_cands.begin(), all_cands.end(),
                  [](const HoughCandidate &a, const HoughCandidate &b) {
                      return a.score > b.score;
                  });
        const auto &best = all_cands[0];

        // temporal coherence: if prev had high confidence, penalize far jumps
        double min_score = 0.08;
        if (has_prev) {
            double dx = best.center.x - local_prev.x;
            double dy = best.center.y - local_prev.y;
            double dist = std::sqrt(dx*dx + dy*dy);
            if (dist > local_cfg.max_displacement * 1.5)
                min_score = 0.18;  // far jump → require much higher quality
        }

        if (best.score > min_score) {
            result.valid       = true;
            result.center      = best.center + search_offset;
            result.radius_px   = best.radius;
            result.confidence  = std::min(best.score * 2.0, 1.0);
            result.circularity = 1.0;
            return result;
        }
    }

    // =======================================================================
    // Contour fallback  (Canny on Gaussian-smoothed CLAHE)
    // =======================================================================
    cv::Canny(ws.smooth, ws.edges, 30, 90, 3);
    ws.contours.clear();
    cv::findContours(
        ws.edges, ws.contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    struct ContourCandidate {
        cv::Point2d center;
        double radius, circularity, aspect_ratio, score;
    };
    std::vector<ContourCandidate> candidates;
    candidates.reserve(ws.contours.size());

    for (const auto &cnt : ws.contours) {
        double area = cv::contourArea(cnt);
        if (area < 18) continue;
        if (cnt.size() < 5) continue;

        cv::RotatedRect ellipse = cv::fitEllipse(cnt);
        double ar = std::min(ellipse.size.width, ellipse.size.height)
                  / std::max(ellipse.size.width, ellipse.size.height);
        if (ar < 0.60) continue;

        cv::Point2f ctr; float rad;
        cv::minEnclosingCircle(cnt, ctr, rad);
        if (rad < local_cfg.min_radius || rad > local_cfg.max_radius) continue;
        if (local_cfg.use_expected_radius) {
            double min_r = local_cfg.expected_radius * (1.0 - local_cfg.radius_tolerance);
            double max_r = local_cfg.expected_radius * (1.0 + local_cfg.radius_tolerance);
            if (rad < min_r || rad > max_r) continue;
        }
        if (!in_track_band(local_cfg, cv::Point2d(ctr.x, ctr.y))) continue;

        if (saturation_fraction(ws.smooth, cv::Point2d(ctr.x, ctr.y), rad) > 0.30) continue;
        if (interior_variance(ws.smooth, cv::Point2d(ctr.x, ctr.y), rad) > 4000.0) continue;
        const double intensity_span =
            interior_intensity_span(ws.smooth, cv::Point2d(ctr.x, ctr.y), rad);
        if (intensity_span < (has_prev ? 40.0 : 60.0)) continue;

        if (has_prev) {
            double dx = ctr.x - local_prev.x;
            double dy = ctr.y - local_prev.y;
            if (dx * dx + dy * dy > search_radius * search_radius) continue;
        }

        double perimeter = cv::arcLength(cnt, true);
        if (perimeter <= 0) continue;
        double circ = circularity(area, perimeter);
        if (circ < cfg.circularity_min) continue;

        double rad_err = std::abs(rad - local_cfg.expected_radius)
                       / std::max(local_cfg.expected_radius, 1.0);
        double sc = circ * 0.50 + ar * 0.30
                  + (1.0 - std::min(rad_err, 1.0)) * 0.10;

        if (has_prev) {
            double dx = ctr.x - local_prev.x;
            double dy = ctr.y - local_prev.y;
            double d = std::sqrt(dx * dx + dy * dy);
            sc += std::max(0.0, 1.0 - d / local_cfg.max_displacement) * 0.10;
        }
        candidates.push_back({cv::Point2d(ctr.x, ctr.y), (double)rad, circ, ar, sc});
    }

    if (!candidates.empty()) {
        std::sort(candidates.begin(), candidates.end(),
                  [](const ContourCandidate &a, const ContourCandidate &b) {
                      return a.score > b.score;
                  });
        if (candidates.size() > 3) candidates.resize(3);

        ContourCandidate best{};
        if (has_prev) {
            double best_dist = std::numeric_limits<double>::max();
            for (const auto &c : candidates) {
                double dx = c.center.x - local_prev.x;
                double dy = c.center.y - local_prev.y;
                double d = std::sqrt(dx * dx + dy * dy);
                if (d < best_dist) { best_dist = d; best = c; }
            }
        } else {
            best = candidates[0];
        }

        double conf = best.circularity;
        if (best.circularity < 0.68) conf -= 0.15;
        if (best.aspect_ratio  < 0.68) conf -= 0.08;
        double rad_err = std::abs(best.radius - local_cfg.expected_radius)
                       / std::max(local_cfg.expected_radius, 1.0);
        if (rad_err > 0.45) conf -= 0.12;
        if (has_prev) {
            double dx = best.center.x - local_prev.x;
            double dy = best.center.y - local_prev.y;
            double dist = std::sqrt(dx * dx + dy * dy);
            if (dist > local_cfg.max_displacement) conf -= 0.25;
        }
        if (candidates.size() > 1) conf -= 0.08;
        if (conf < 0.0) conf = 0.0;
        if (conf > 1.0) conf = 1.0;

        if (conf > 0.10) {
            result.valid       = true;
            result.center      = best.center + search_offset;
            result.radius_px   = best.radius;
            result.confidence  = conf;
            result.circularity = best.circularity;
            return result;
        }
    }

    // A global inverted-Hough rescue used to choose an unrelated large circle
    // after a miss. Returning an invalid measurement is safer than a jump.
    return result;

    // ==== Last resort: inverted-image Hough (disabled for stability) ====
    if (false) {
        cv::Mat eq3, smooth3, inv;
        cv::Ptr<cv::CLAHE> clahe3 = cv::createCLAHE(2.0, cv::Size(8, 8));
        clahe3->apply(gray_roi, eq3);
        cv::GaussianBlur(eq3, smooth3, cv::Size(7, 7), 1.5);
        cv::bitwise_not(smooth3, inv);

        std::vector<cv::Vec3f> circles;
        cv::HoughCircles(inv, circles, cv::HOUGH_GRADIENT_ALT,
                         1.1, 12, 80, 0.32, 5, 60);

        if (!circles.empty()) {
            float max_r = 0;
            int best_i = 0;
            for (size_t i = 0; i < circles.size(); ++i) {
                if (circles[i][2] > max_r) { max_r = circles[i][2]; best_i = (int)i; }
            }
            result.valid       = true;
            result.center      = cv::Point2d(circles[best_i][0], circles[best_i][1]);
            result.radius_px   = circles[best_i][2];
            result.confidence  = 0.35;
            result.circularity = 1.0;
        }
    }

    return result;
}
