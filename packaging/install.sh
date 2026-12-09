#!/usr/bin/env sh
# Universal 1-command installer for VLC Live AI Subtitles (macOS & Linux)
# Works either from an extracted release folder OR directly via `curl -fsSL .../install.sh | sh`
set -eu

REPO="${VLC_LIVE_SUBS_REPO:-erdemozkan/vlc-live-subs}"
VERSION="${VLC_LIVE_SUBS_VERSION:-latest}"

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" 2>/dev/null && pwd || pwd)"

if [ -x "$SCRIPT_DIR/vlc-live-subs" ]; then
    exec "$SCRIPT_DIR/vlc-live-subs" --install "$@"
fi
if [ -x "$SCRIPT_DIR/../target/release/vlc-live-subs" ]; then
    exec "$SCRIPT_DIR/../target/release/vlc-live-subs" --install "$@"
fi

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
    Darwin) PLATFORM="macos" ;;
    Linux)  PLATFORM="linux" ;;
    *)
        echo "Error: unsupported OS '$OS'. On Windows, use install.ps1 or the .exe installer." >&2
        exit 1
        ;;
esac

case "$ARCH" in
    arm64|aarch64) ARCH_TAG="arm64" ;;
    x86_64|amd64)  ARCH_TAG="x86_64" ;;
    *)
        echo "Error: unsupported CPU architecture '$ARCH'." >&2
        exit 1
        ;;
esac

ASSET="vlc-live-subs-${PLATFORM}-${ARCH_TAG}.tar.gz"
if [ "$VERSION" = "latest" ]; then
    URL="https://github.com/${REPO}/releases/latest/download/${ASSET}"
else
    URL="https://github.com/${REPO}/releases/download/${VERSION}/${ASSET}"
fi

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT INT TERM

echo "Downloading ${URL} ..."
curl -fL --retry 3 -o "$TMP_DIR/$ASSET" "$URL"
tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR"
chmod +x "$TMP_DIR/vlc-live-subs"
"$TMP_DIR/vlc-live-subs" --install "$@"
