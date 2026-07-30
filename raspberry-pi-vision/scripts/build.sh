#!/bin/bash
# =============================================================================
# Ballance Ball Tracker -- Build script for Raspberry Pi
# Usage: ./scripts/build.sh [Release|Debug]
# =============================================================================

set -e

BUILD_TYPE="${1:-Release}"
PROJECT_DIR="$(cd "$(dirname "$0")"/.. && pwd)"
BUILD_DIR="$PROJECT_DIR/build"

echo "[build] Project: $PROJECT_DIR"
echo "[build] Type:    $BUILD_TYPE"
echo "[build] CPUs:    $(nproc)"

# Install deps if missing (Raspberry Pi OS)
if ! dpkg -s libopencv-dev &>/dev/null; then
    echo "[build] Installing OpenCV..."
    sudo apt-get update -qq
    sudo apt-get install -y libopencv-dev
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake .. \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_CXX_FLAGS="-march=native -O2"

make -j"$(nproc)"

echo "[build] Done. Binaries in $BUILD_DIR/"
ls -lh ball_tracker hough_test contour_test distance_measure 2>/dev/null
