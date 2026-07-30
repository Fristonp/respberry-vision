cmake_minimum_required(VERSION 3.14)
project(ballance-vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -O2")

# Raspberry Pi optimization
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm")
    add_definitions(-DRASPBERRY_PI)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mcpu=cortex-a72 -mfpu=neon-fp-armv8")
endif()

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# Serial port library
add_library(serial STATIC serial.cpp serial.hpp)

# --- Main ball tracking application ---
add_executable(ball_tracker
    ball_tracker.cpp
    camera.cpp
    axis_detector.cpp
    ball_detector.cpp
    kalman_filter.cpp
)
target_link_libraries(ball_tracker serial ${OpenCV_LIBS})

# --- Hough circle detection test ---
add_executable(hough_test hough_test.cpp)
target_link_libraries(hough_test ${OpenCV_LIBS})

# --- Contour detection comparison test ---
add_executable(contour_test contour_test.cpp)
target_link_libraries(contour_test ${OpenCV_LIBS})

# --- Monocular distance measurement ---
add_executable(distance_measure distance_measure.cpp)
target_link_libraries(distance_measure ${OpenCV_LIBS})
