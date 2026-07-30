#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    int camera = (argc > 1) ? std::stoi(argv[1]) : 0;

    cv::VideoCapture cap(camera, cv::CAP_V4L2);
    if (!cap.isOpened()) { cap.open(camera); }
    if (!cap.isOpened()) {
        std::cerr << "Cannot open camera #" << camera << std::endl;
        return 1;
    }

    std::cout << "Hough Circle test (HOUGH_GRADIENT_ALT). Press ESC to exit."
              << std::endl;

    cv::Mat frame, gray;

    // Adaptive radius ranges: smaller radii use stricter thresholds.
    struct Range { int minR, maxR, param1; double param2; };
    const std::vector<Range> ranges = {
        {10,  30,  200, 0.85},
        {25,  50,  200, 0.85},
        {40,  80,  150, 0.80},
        {60, 120,  100, 0.75},
    };

    while (true) {
        if (!cap.read(frame) || frame.empty()) break;

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, gray, cv::Size(9, 9), 2, 2);

        std::vector<cv::Vec3f> all_circles;

        for (const auto &r : ranges) {
            std::vector<cv::Vec3f> circles;
            cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT_ALT,
                                  1.5, 30, r.param1, r.param2, r.minR, r.maxR);
            all_circles.insert(all_circles.end(), circles.begin(), circles.end());
        }

        for (const auto &c : all_circles) {
            cv::Point center(cvRound(c[0]), cvRound(c[1]));
            int radius = cvRound(c[2]);
            cv::circle(frame, center, radius, cv::Scalar(0, 255, 0), 2);
            cv::circle(frame, center, 2, cv::Scalar(0, 0, 255), 3);
        }

        cv::putText(frame, "Circles: " + std::to_string(all_circles.size()),
                   cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                   cv::Scalar(0, 255, 255), 2);

        cv::imshow("Hough Circles", frame);

        if ((cv::waitKey(30) & 0xFF) == 27) break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
