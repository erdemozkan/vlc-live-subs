#!/usr/bin/env bash
# Builds a zero-Terminal double-clickable macOS `.dmg` installer containing:
#   - "Install VLC Live Subtitles.app" (native Cocoa/AppleScript installer bundle)
#   - "Uninstall VLC Live Subtitles.command"
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BIN_PATH="${1:-$ROOT_DIR/target/release/vlc-live-subs}"
ARCH_LABEL="${2:-$(uname -m)}"
OUT_DIR="${3:-$ROOT_DIR/dist}"

if [[ ! -f "$BIN_PATH" ]]; then
    echo "Error: release binary not found at $BIN_PATH (run 'cargo build --release' first)" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

APP_NAME="Install VLC Live Subtitles.app"
APP_DIR="$STAGE/dmg/$APP_NAME"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$BIN_PATH" "$APP_DIR/Contents/Resources/vlc-live-subs"
chmod 755 "$APP_DIR/Contents/Resources/vlc-live-subs"

cat > "$APP_DIR/Contents/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>installer-launcher</string>
    <key>CFBundleIdentifier</key>
    <string>com.vlclivesubs.installer</string>
    <key>CFBundleName</key>
    <string>Install VLC Live Subtitles</string>
    <key>CFBundleDisplayName</key>
    <string>Install VLC Live Subtitles</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>11.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

cat > "$APP_DIR/Contents/MacOS/installer-launcher" << 'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
RES_DIR="$(cd "$(dirname "$0")/../Resources" && pwd)"
BIN="$RES_DIR/vlc-live-subs"

CHOICE="$(osascript -e 'button returned of (display dialog "Install VLC Live AI Subtitles?\n\n• Installs the VLC Extension (VLC -> Extensions -> Live AI Subtitles)\n• Starts the zero-RAM on-demand AI service (~5 MB idle)\n• Auto-configures ffmpeg if needed" buttons {"Cancel", "Install"} default button "Install" with title "VLC Live AI Subtitles")' 2>/dev/null || echo "Cancel")"

if [[ "$CHOICE" != "Install" ]]; then
    exit 0
fi

LOG_FILE="/tmp/vlc-live-subs-install.log"
if "$BIN" --install >"$LOG_FILE" 2>&1; then
    osascript -e 'display dialog "VLC Live AI Subtitles is installed and ready!\n\n1. Open (or restart) VLC Media Player.\n2. Play any live stream or video.\n3. Click VLC -> Extensions -> Live AI Subtitles." buttons {"OK"} default button "OK" with title "Installation Complete"' >/dev/null 2>&1 || true
else
    ERR_TAIL="$(tail -n 8 "$LOG_FILE" | tr '"' "'" )"
    osascript -e "display alert \"Installation Failed\" message \"$ERR_TAIL\" as critical" >/dev/null 2>&1 || true
    exit 1
fi
LAUNCHER
chmod 755 "$APP_DIR/Contents/MacOS/installer-launcher"

# Ad-hoc sign the bundle so macOS Apple Silicon launches it cleanly
codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

cat > "$STAGE/dmg/Uninstall VLC Live Subtitles.command" << 'UNINSTALL'
#!/usr/bin/env bash
set -euo pipefail
BIN="$HOME/Library/Application Support/vlc-live-subs/bin/vlc-live-subs"
if [[ -x "$BIN" ]]; then
    "$BIN" --uninstall
else
    launchctl bootout "gui/$(id -u)/com.vlclivesubs.agent" 2>/dev/null || true
    rm -f "$HOME/Library/LaunchAgents/com.vlclivesubs.agent.plist"
    rm -f "$HOME/Library/Application Support/org.videolan.vlc/lua/extensions/live_subs.lua"
    rm -rf "$HOME/Library/Application Support/vlc-live-subs"
    echo "Uninstalled VLC Live AI Subtitles."
fi
echo ""
read -r -p "Press Enter to close..." _
UNINSTALL
chmod 755 "$STAGE/dmg/Uninstall VLC Live Subtitles.command"

DMG_OUT="$OUT_DIR/vlc-live-subs-macos-${ARCH_LABEL}.dmg"
rm -f "$DMG_OUT"
hdiutil create -volname "VLC Live AI Subtitles" -srcfolder "$STAGE/dmg" -ov -format UDZO "$DMG_OUT" >/dev/null
echo "Built macOS DMG installer: $DMG_OUT"
