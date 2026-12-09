#!/usr/bin/env bash
# Builds a Debian/Ubuntu `.deb` installer package (`dpkg-deb`) for VLC Live AI Subtitles.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BIN_PATH="${1:-$ROOT_DIR/target/release/vlc-live-subs}"
DEB_ARCH="${2:-amd64}"
VERSION="${3:-1.0.0}"
OUT_DIR="${4:-$ROOT_DIR/dist}"

if [[ ! -f "$BIN_PATH" ]]; then
    echo "Error: release binary not found at $BIN_PATH" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

PKG_DIR="$STAGE/vlc-live-subs_${VERSION}_${DEB_ARCH}"
mkdir -p "$PKG_DIR/DEBIAN" "$PKG_DIR/usr/bin"

cp "$BIN_PATH" "$PKG_DIR/usr/bin/vlc-live-subs"
chmod 755 "$PKG_DIR/usr/bin/vlc-live-subs"

cat > "$PKG_DIR/DEBIAN/control" << EOF
Package: vlc-live-subs
Version: ${VERSION}
Section: video
Priority: optional
Architecture: ${DEB_ARCH}
Depends: libc6, ffmpeg
Recommends: vlc
Maintainer: vlc-live-subs <noreply@github.com>
Description: Live offline multilingual AI subtitles natively inside VLC
 Injects multi-track live Whisper + Silero VAD + NLLB-200 / TranslateGemma-4B (wgpu)
 subtitles directly into VLC's Subtitles -> Sub Track menu.
EOF

cat > "$PKG_DIR/DEBIAN/postinst" << 'POSTINST'
#!/bin/sh
set -e
if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ]; then
    su - "$SUDO_USER" -c "/usr/bin/vlc-live-subs --install" || true
elif [ "$(id -u)" != "0" ]; then
    /usr/bin/vlc-live-subs --install || true
else
    echo "Run 'vlc-live-subs --install' as your desktop user to enable the VLC extension."
fi
POSTINST
chmod 755 "$PKG_DIR/DEBIAN/postinst"

DEB_OUT="$OUT_DIR/vlc-live-subs_${VERSION}_${DEB_ARCH}.deb"
dpkg-deb --build "$PKG_DIR" "$DEB_OUT"
echo "Built Debian package: $DEB_OUT"
