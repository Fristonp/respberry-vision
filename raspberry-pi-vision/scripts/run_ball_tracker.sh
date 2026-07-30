#!/bin/bash
# =============================================================================
# Ballance Ball Tracker — Raspberry Pi launch script
# Auto-detects camera and serial port, then starts real-time ball tracking.
# =============================================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$PROJECT_DIR/build"
BINARY="$BUILD_DIR/ball_tracker"

# --- auto-detect camera ----------------------------------------------------
detect_camera() {
    for dev in /dev/video0 /dev/video1 /dev/video2; do
        if [ -e "$dev" ]; then
            echo "$dev" | grep -o '[0-9]*$'
            return
        fi
    done
    echo "0"
}

# --- auto-detect serial port ------------------------------------------------
detect_serial() {
    for dev in /dev/ttyUSB0 /dev/ttyACM0 /dev/ttyAMA0; do
        if [ -e "$dev" ]; then
            echo "$dev"
            return
        fi
    done
    echo "/dev/ttyUSB0"
}

# --- build if needed --------------------------------------------------------
if [ ! -x "$BINARY" ]; then
    echo "[ball-tracker] Binary not found, building..."
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make -j$(nproc) ball_tracker
    cd "$PROJECT_DIR"
    echo "[ball-tracker] Build complete."
fi

# --- launch ----------------------------------------------------------------
CAMERA=$(detect_camera)
SERIAL=$(detect_serial)

echo "[ball-tracker] Camera: /dev/video$CAMERA"
echo "[ball-tracker] Serial: $SERIAL"
echo "[ball-tracker] Starting real-time detection..."

cd "$PROJECT_DIR"
exec "$BINARY" \
    --camera "$CAMERA" \
    --port   "$SERIAL" \
    --baud   9600 \
    "$@"
