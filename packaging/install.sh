#!/usr/bin/env sh
# Universal 1-command installer for VLC Live AI Subtitles (macOS & Linux)
# Works either from an extracted release folder OR directly via `curl -fsSL .../install.sh | sh`
set -eu

REPO="${VLC_LIVE_SUBS_REPO:-erdemozkan/vlc-live-subs}"
VERSION="${VLC_LIVE_SUBS_VERSION:-latest}"

# Use a binary next to this script only when the script is a real file on disk (an extracted
# release folder or a source checkout). When piped from curl, $0 is just "sh" and the current
# folder must never be trusted.
case "$0" in
    *install.sh)
        if [ -f "$0" ]; then
            SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
            if [ -x "$SCRIPT_DIR/vlc-live-subs" ]; then
                exec "$SCRIPT_DIR/vlc-live-subs" --install "$@"
            fi
            if [ -x "$SCRIPT_DIR/../target/release/vlc-live-subs" ]; then
                exec "$SCRIPT_DIR/../target/release/vlc-live-subs" --install "$@"
            fi
        fi
        ;;
esac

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

# A Terminal running in Intel mode (Rosetta) on an Apple silicon Mac reports x86_64.
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "x86_64" ] &&
    [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || true)" = "1" ]; then
    ARCH="arm64"
fi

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
    BASE="https://github.com/${REPO}/releases/latest/download"
else
    BASE="https://github.com/${REPO}/releases/download/${VERSION}"
fi

if command -v sha256sum >/dev/null 2>&1; then
    SHA256="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
    SHA256="shasum -a 256"
else
    echo "Error: need sha256sum or shasum to verify the download." >&2
    exit 1
fi

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT INT TERM

echo "Downloading ${BASE}/${ASSET} ..."
if ! curl -fL --proto '=https' --tlsv1.2 --retry 3 -o "$TMP_DIR/$ASSET" "$BASE/$ASSET"; then
    echo "Error: no ${PLATFORM}-${ARCH_TAG} build in this release. See https://github.com/${REPO}#build-from-source--package-installers" >&2
    exit 1
fi
curl -fsSL --proto '=https' --tlsv1.2 --retry 3 -o "$TMP_DIR/SHA256SUMS" "$BASE/SHA256SUMS"

EXPECTED="$(awk -v f="$ASSET" '$2 == f || $2 == "*" f { print $1 }' "$TMP_DIR/SHA256SUMS")"
ACTUAL="$(cd "$TMP_DIR" && $SHA256 "$ASSET" | awk '{ print $1 }')"
if [ -z "$EXPECTED" ] || [ "$EXPECTED" != "$ACTUAL" ]; then
    echo "Error: checksum mismatch for $ASSET; refusing to install." >&2
    exit 1
fi
echo "Checksum verified."

tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR"
chmod +x "$TMP_DIR/vlc-live-subs"
# When piped from curl, stdin is the script itself: answer setup's questions (subtitle
# languages) from the terminal instead, if there is one.
if [ -t 1 ] && (: </dev/tty) 2>/dev/null; then
    "$TMP_DIR/vlc-live-subs" --install "$@" </dev/tty
else
    "$TMP_DIR/vlc-live-subs" --install "$@"
fi
