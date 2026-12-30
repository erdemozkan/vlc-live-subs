#!/usr/bin/env bash
# Runs the real setup, then plays the built-in test stream through the installed helper.
# Catches a setup that dies half-way and a helper that crashes once speech recognition starts.
# usage: smoke-test.sh <built binary>      (for CI machines: it installs into the current user)
set -eu
work="$(mktemp -d)"
name="$(basename "$1")"
cp "$1" "$work/$name"

"$work/$name" --install --subtitle-langs en,no </dev/null | tee "$work/install.log"
grep -q '\[5/5\]' "$work/install.log" || { echo "error: setup stopped before its last step" >&2; exit 1; }
if grep -q 'WARNING' "$work/install.log"; then echo "error: a setup download failed" >&2; exit 1; fi

health() { curl -fsS -m 5 http://127.0.0.1:8787/health; }
for _ in $(seq 1 30); do health >/dev/null 2>&1 && break; sleep 1; done
health; echo

curl -sS -m 40 -o "$work/test.mp4" "http://127.0.0.1:8787/test.mp4?langs=orig" || true
size="$(wc -c < "$work/test.mp4")"
echo "played $size bytes"
[ "$size" -gt 50000 ] || { echo "error: the test stream did not play" >&2; exit 1; }
health >/dev/null || { echo "error: the helper crashed while playing" >&2; exit 1; }
echo "ok: installed, played, still running"

# Real speech: recognition and translation speed on this machine.
if [ -n "${LOCALAPPDATA:-}" ]; then bin="$(cygpath -u "$LOCALAPPDATA")/vlc-live-subs/bin"; ext=.exe
else bin="$HOME/.local/share/vlc-live-subs/bin"; ext=; fi
here="$(cd "$(dirname "$0")" && pwd)"
bash "$here/speech-test.sh" "$bin/vlc-live-subs$ext" "$bin/ffmpeg$ext" "$here/../assets/switch-languages.mp4"
