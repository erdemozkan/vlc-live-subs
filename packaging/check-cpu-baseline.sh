#!/usr/bin/env bash
# Fails a release build whose whisper.cpp was tuned to the build machine's own processor.
# usage: check-cpu-baseline.sh <cargo release dir, e.g. target/release>
set -eu
found=0
# Cargo's folder layout differs between versions, so search for the file.
while IFS= read -r cache; do
    [ -n "$cache" ] || continue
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
done <<LIST
$(find "$1" target -name CMakeCache.txt -path '*whisper-rs-sys*' 2>/dev/null | sort -u)
LIST
if [ "$found" -eq 0 ]; then
    echo "error: no whisper.cpp CMakeCache.txt under $1" >&2; ls "$1" "$1/build" >&2
    exit 1
fi

# Windows: the engines must be compiled with optimisation (packaging/windows/msvc-release.cmake).
while IFS= read -r proj; do
    [ -n "$proj" ] || continue
    if awk '/<ItemDefinitionGroup/ { r = /Release[|]/ } r && /<Optimization>MaxSpeed/ { ok = 1 } END { exit !ok }' "$proj"; then
        echo "ok: $proj is optimised"
    else
        echo "error: $proj is compiled without /O2" >&2
        exit 1
    fi
done <<LIST
$(find "$1" target \( -name ggml-cpu.vcxproj -o -name whisper.vcxproj -o -name ctranslate2.vcxproj \) 2>/dev/null | sort -u)
LIST
