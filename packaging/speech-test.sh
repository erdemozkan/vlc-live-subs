#!/usr/bin/env bash
# Plays a Spanish speech clip through the helper and reports how fast speech recognition and
# translation are on this machine, and how many subtitles reached the video in time.
# usage: speech-test.sh <helper binary> <ffmpeg binary> <clip.mp4>
set -eu
helper="$1"; ff="$2"; port=8791
work="$(mktemp -d)"
"$ff" -loglevel error -stream_loop 1 -i "$3" -map 0:v:0 -map 0:a:0 -c copy "$work/clip.mp4"
clip="$work/clip.mp4"
if command -v cygpath >/dev/null; then clip="$(cygpath -m "$clip")"; fi

RUST_LOG="info,vlc_live_subs=debug,whisper_rs=warn" "$helper" --service --port "$port" --ffmpeg "$ff" >"$work/log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for _ in $(seq 1 20); do curl -fsS -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 1; done

play() { # seconds, output file
    curl -sS -G -m "$1" -o "$2" "http://127.0.0.1:$port/stream.mp4" --data-urlencode "url=$clip" \
        -d realtime=true -d src_lang=es -d langs=orig,en -d translator=nllb -d delay_ms=7000 2>/dev/null || true
}
# Download and load both models first. On a slow connection this takes several tries; measuring
# while they still load would say nothing about the speed.
loaded() { curl -fsS -m 5 "http://127.0.0.1:$port/health" | grep '"whisper_loaded":true' | grep -q '"nllb_loaded":true'; }
warm=0
until loaded; do
    warm=$((warm + 1))
    [ "$warm" -le 8 ] || { echo "error: the models did not load" >&2; tail -20 "$work/log"; exit 1; }
    play 45 "$work/warm-up.mp4"
done
echo "models loaded after $warm warm-up play(s) of 45 s"
echo "processor threads: $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo "${NUMBER_OF_PROCESSORS:-?}")"

for round in 1 2; do
    sleep 3
    before="$(wc -l <"$work/log")"
    play 40 "$work/out.mp4"
    kill -0 "$pid" || { echo "error: the helper crashed while playing speech" >&2; tail -20 "$work/log"; exit 1; }
    tail -n "+$((before + 1))" "$work/log" | sed 's/'"$(printf '\033')"'\[[0-9;]*m//g' >"$work/run"
    echo "--- play $round"
    echo "speech recognition, ms per sentence: $(grep -oE 'infer_ms=[0-9]+' "$work/run" | cut -d= -f2 | tr '\n' ' ')"
    echo "translation, ms per sentence: $(grep -oE 'translate_batch_ms=[0-9]+' "$work/run" | cut -d= -f2 | tr '\n' ' ')"
    echo "fell behind: $(grep -c 'jumping ahead' "$work/run" || true) time(s); dropped as late: $(grep -c 'dropped a subtitle' "$work/run" || true)"
    "$ff" -loglevel error -y -i "$work/out.mp4" -map 0:s:1 "$work/out.srt" || true
    sed 's/<[^>]*>//g' "$work/out.srt" | tr -d '\r' | grep -vE '^[0-9]+$|-->|^$|Live AI|AI Setup' | uniq >"$work/lines" || true
    echo "English subtitle lines shown in 40 s: $(wc -l <"$work/lines" | tr -d ' ')"
done
head -6 "$work/lines"

# A video file with two audio tracks: both must reach VLC, the chosen one marked as default, and the
# subtitles must come from it (the first track is silent here).
"$ff" -loglevel error -i "$work/clip.mp4" -map 0:v -map 0:a -map 0:a -c:v copy -c:a aac \
    -filter:a:0 volume=0 -disposition:a:0 default -disposition:a:1 0 "$work/two.mp4"
clip="${clip%clip.mp4}two.mp4"
curl -sS -G -m 25 -o "$work/out2.mp4" "http://127.0.0.1:$port/stream.mp4" --data-urlencode "url=$clip" \
    -d realtime=true -d audio_track=2 -d src_lang=es -d langs=orig,en -d translator=nllb -d delay_ms=7000 2>/dev/null || true
"$ff" -hide_banner -i "$work/out2.mp4" 2>&1 | grep 'Audio:' >"$work/tracks" || true
echo "--- two audio tracks, the second one chosen"
cat "$work/tracks"
[ "$(wc -l <"$work/tracks")" -eq 2 ] || { echo "error: not every audio track was sent" >&2; tail -20 "$work/log"; exit 1; }
sed -n 2p "$work/tracks" | grep -q '(default)' || { echo "error: the chosen audio track is not the default" >&2; exit 1; }
"$ff" -loglevel error -y -i "$work/out2.mp4" -map 0:s:0 "$work/out2.srt" || true
echo "Spanish subtitle lines from the chosen track: $(sed 's/<[^>]*>//g' "$work/out2.srt" | tr -d '\r' | grep -vE '^[0-9]+$|-->|^$|Live AI|AI Setup' | uniq | wc -l | tr -d ' ')"
