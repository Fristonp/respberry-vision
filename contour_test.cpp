#include <opencv2/opencv.hpp>
#include <opencv2/geometry/2d.hpp>
#include <iostream>

int main(int argc, char **argv) {
    int camera = (argc > 1) ? std::stoi(argv[1]) : 0;

    cv::VideoCapture cap(camera, cv::CAP_V4L2);
    if (!cap.isOpened()) { cap.open(camera); }
    if (!cap.isOpened()) {
        std::cerr << "无法打开摄像头 #" << camera << std::endl;
        return 1;
    }

    std::cout << "按 ESC 退出" << std::endl;

    cv::Mat frame, gray, thresh, canny;
    cv::Mat black1, black2;
    bool inited = false;

    while (true) {
        if (!cap.read(frame) || frame.empty()) break;

        if (!inited) {
            black1 = cv::Mat::zeros(frame.size(), CV_8UC3);
            black2 = black1.clone();
            inited = true;
        }

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

        // Canny edge detection
        cv::Canny(gray, canny, 100, 200);
        std::vector<std::vector<cv::Point>> contours1;
        cv::findContours(canny, contours1, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        // Binary threshold
        cv::threshold(gray, thresh, 127, 255, cv::THRESH_BINARY);
        std::vector<std::vector<cv::Point>> contours2;
        cv::findContours(thresh, contours2, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        // Draw Canny contours
        for (const auto &c : contours1) {
            cv::Rect r = cv::boundingRect(c);
            cv::rectangle(black1, r, cv::Scalar(255, 0, 0));
        }
        cv::drawContours(black1, contours1, -1, cv::Scalar(0, 255, 0));

        // Draw threshold contours
        cv::drawContours(black2, contours2, -1, cv::Scalar(0, 255, 0));

        cv::imshow("Canny contours", black1);
        cv::imshow("Threshold contours", black2);

        black1.setTo(cv::Scalar(0, 0, 0));
        black2.setTo(cv::Scalar(0, 0, 0));

        if ((cv::waitKey(50) & 0xFF) == 27) break;
    }

    return 0;
}
