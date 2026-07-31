#!/bin/bash
set -e

BINARY="$(dirname "$0")/../build/ball_tracker"

# Prefer the stable path of the new vision camera. Fall back to its current
# kernel device number only when the by-id link is unavailable.
CAMERA=/dev/v4l/by-id/usb-Generic_USB_CAMERA_EP.20CC54K01-video-index0
[ -e "$CAMERA" ] || CAMERA=/dev/video2

# Prefer the configured UART, then fall back to common USB serial adapters.
SERIAL=/dev/ttyAMA5
for dev in /dev/ttyAMA5 /dev/ttyUSB0 /dev/ttyACM0 /dev/ttyAMA0; do
    [ -e "$dev" ] && SERIAL="$dev" && break
done

echo "Camera: $CAMERA  Serial: $SERIAL"
exec "$BINARY" -c "$CAMERA" -p "$SERIAL" "$@"
