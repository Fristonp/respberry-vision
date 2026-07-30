#!/bin/bash
set -e

BINARY="$(dirname "$0")/../build/ball_tracker"

# auto-detect camera
CAMERA=0
for dev in /dev/video0 /dev/video1 /dev/video2; do
    [ -e "$dev" ] && CAMERA=$(echo "$dev" | grep -o '[0-9]*$') && break
done

# auto-detect serial
SERIAL=/dev/ttyUSB0
for dev in /dev/ttyUSB0 /dev/ttyACM0 /dev/ttyAMA0; do
    [ -e "$dev" ] && SERIAL="$dev" && break
done

echo "Camera: /dev/video$CAMERA  Serial: $SERIAL"
exec "$BINARY" -c "$CAMERA" -p "$SERIAL" "$@"
