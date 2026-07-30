#!/bin/bash
# =============================================================================
# Ballance Ball Tracker -- Desktop shortcut installer
# Run this on your Raspberry Pi to create the desktop launcher.
# =============================================================================

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DESKTOP_DIR="$HOME/Desktop"
DESKTOP_FILE="$DESKTOP_DIR/ball_tracker.desktop"

mkdir -p "$DESKTOP_DIR"

cat > "$DESKTOP_FILE" << DESKTOPEOF
[Desktop Entry]
Type=Application
Name=Ballance Ball Tracker
Comment=Real-time ball tracking with OpenCV
GenericName=Ball Tracker
Icon=camera-web
Exec=$PROJECT_DIR/scripts/run_ball_tracker.sh
Path=$PROJECT_DIR
Terminal=true
Categories=Development;Science;
StartupNotify=true
DESKTOPEOF

chmod +x "$DESKTOP_FILE"

echo "[setup] Desktop shortcut created: $DESKTOP_FILE"
echo "[setup] Project directory: $PROJECT_DIR"
echo "[setup] Double-click 'Ballance Ball Tracker' on your desktop to start."
echo ""
echo "  Tip: right-click the desktop icon -> Properties to customize."
echo "  Tip: edit $(dirname "$0")/run_ball_tracker.sh to change defaults."
