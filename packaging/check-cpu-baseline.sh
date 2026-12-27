#!/usr/bin/env bash
# Fails a release build whose whisper.cpp was tuned to the build machine's own processor.
# usage: check-cpu-baseline.sh <cargo release dir, e.g. target/release>
set -eu
found=0
for cache in "$1"/build/whisper-rs-sys-*/out/build/CMakeCache.txt; do
    [ -f "$cache" ] || continue
    found=1
    for want in GGML_NATIVE=OFF GGML_AVX512=OFF GGML_AVX2=ON; do
        name="${want%%=*}"
        value="${want##*=}"
        if ! grep -qE "^${name}:[A-Z]+=${value}"$'\r'"?\$" "$cache"; then
            echo "error: $cache does not have $want (see .cargo/config.toml)" >&2
            grep -E "^${name}:" "$cache" >&2 || true
            exit 1
        fi
    done
    echo "ok: $cache uses the portable CPU baseline"
done
if [ "$found" -eq 0 ]; then
    echo "error: no whisper.cpp CMakeCache.txt under $1/build" >&2
    exit 1
fi
