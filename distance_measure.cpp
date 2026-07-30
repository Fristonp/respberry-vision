#include <opencv2/opencv.hpp>
#include <opencv2/geometry/2d.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>

/**
 * Find a rectangular marker using Canny edge detection and contour analysis.
 * Returns the marker width in pixels, or -1 if not found.
 */
static double find_marker(const cv::Mat &frame, cv::Mat &display) {
    cv::Mat gray, edges;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(5, 5), 1.0);
    cv::Canny(gray, edges, 50, 150);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    double best_width = -1;
    double best_area = 0;

    for (const auto &cnt : contours) {
        double area = cv::contourArea(cnt);
        if (area < 500) continue;

        cv::Rect r = cv::boundingRect(cnt);
        double aspect = static_cast<double>(r.width) / r.height;

        // Expect a roughly square marker (aspect ratio near 1.0)
        if (aspect < 0.7 || aspect > 1.4) continue;
        if (r.width < 30 || r.height < 30) continue;

        // Prefer larger contours
        if (area > best_area) {
            best_area = area;
            best_width = r.width;
        }

        // Draw candidate
        cv::rectangle(display, r, cv::Scalar(0, 255, 0), 2);
    }

    return best_width;
}

int main(int argc, char **argv) {
    int camera = (argc > 1) ? std::stoi(argv[1]) : 0;

    cv::VideoCapture cap(camera, cv::CAP_V4L2);
    if (!cap.isOpened()) { cap.open(camera); }
    if (!cap.isOpened()) {
        std::cerr << "Cannot open camera #" << camera << std::endl;
        return 1;
    }

    std::cout << "Monocular distance measurement." << std::endl;
    std::cout << "Step 1: Place a marker of known width at a known distance." << std::endl;

    double known_width_mm = 0, known_distance_mm = 0;
    std::cout << "Enter marker width (mm): ";
    std::cin >> known_width_mm;
    std::cout << "Enter distance to marker (mm): ";
    std::cin >> known_distance_mm;

    std::cout << "Point the camera at the marker and press SPACE to calibrate..." << std::endl;

    cv::Mat frame, display;
    double focal_length = -1;
    bool calibrated = false;

    while (!calibrated) {
        if (!cap.read(frame) || frame.empty()) break;
        display = frame.clone();

        double pixel_width = find_marker(frame, display);

        cv::putText(display,
            pixel_width > 0
                ? "Marker: " + std::to_string(static_cast<int>(pixel_width)) + "px  Press SPACE to calibrate"
                : "No marker found",
            cv::Point(10, 30),
            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);

        cv::imshow("Calibration", display);

        int key = cv::waitKey(30) & 0xFF;
        if (key == 27) { cap.release(); cv::destroyAllWindows(); return 0; }  // ESC

        if (key == ' ' && pixel_width > 0) {
            // f = (pixel_width * distance_mm) / known_width_mm
            focal_length = (pixel_width * known_distance_mm) / known_width_mm;
            calibrated = true;
            std::cout << "Calibrated! Focal length: " << focal_length << " px" << std::endl;
        }
    }

    std::cout << "Real-time distance measurement active. Press ESC to exit." << std::endl;

    while (true) {
        if (!cap.read(frame) || frame.empty()) break;
        display = frame.clone();

        double pixel_width = find_marker(frame, display);

        if (pixel_width > 0 && focal_length > 0) {
            // distance = (known_width_mm * focal_length) / pixel_width
            double distance_mm = (known_width_mm * focal_length) / pixel_width;

            cv::putText(display,
                "Distance: " + std::to_string(static_cast<int>(distance_mm)) + " mm  (" +
                    std::to_string(distance_mm / 10.0).substr(0, 4) + " cm)",
                cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
        } else {
            cv::putText(display,
                "No marker found",
                cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        }

        cv::imshow("Distance Measurement", display);

        int key = cv::waitKey(30) & 0xFF;
        if (key == 27) break;  // ESC
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
