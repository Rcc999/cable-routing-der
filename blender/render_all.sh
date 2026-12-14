#!/usr/bin/env bash
# Export showcase simulations and render photorealistic hero stills + MP4 videos with Blender + ffmpeg.
#
# Usage:
#   ./blender/render_all.sh stills       # fast hero stills of every showcase scene (~1 min total)
#   ./blender/render_all.sh video harness # full 30 fps Cycles MP4 of the harness board
#   ./blender/render_all.sh video handover
#   ./blender/render_all.sh video twist_loop
#   ./blender/render_all.sh video knot
#   ./blender/render_all.sh video ring_hold

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
if ! [ -x "$BLENDER" ]; then
    BLENDER="$(command -v blender)"
fi

EXPORT="$ROOT/build/export_scene"
SCRIPT="$ROOT/blender/render_cable.py"
OUT="$ROOT/output"

mode="${1:-stills}"

ensure_exported() {
    local scene="$1"
    if { [ "$scene" = "franka" ] || [ "$scene" = "handover" ]; } && [ ! -f "$ROOT/blender/assets/franka_panda/panda.xml" ]; then
        "$ROOT/blender/fetch_franka_assets.sh"
    fi
    local json="$OUT/cache/${scene}.json"
    if [ ! -f "$json" ]; then
        echo "==> Exporting $scene ..."
        "$EXPORT" "$scene" "$json"
    fi
}

if [ "$mode" = "stills" ]; then
    mkdir -p "$OUT/renders/stills"
    for pair in \
        "harness:435:harness_routed" \
        "harness:660:harness_released" \
        "handover:200:handover_dual_hold" \
        "handover:630:handover_finished" \
        "franka:35:franka_approach" \
        "franka:245:franka_routing" \
        "franka:455:franka_press" \
        "twist_loop:240:twist_loop" \
        "knot:340:knot_tied" \
        "ring_hold:260:ring_hold"
    do
        IFS=: read -r scene frame tag <<< "$pair"
        ensure_exported "$scene"
        "$BLENDER" --background --python "$SCRIPT" -- \
            --input "$OUT/cache/${scene}.json" \
            --output "$OUT/renders/stills/${tag}.png" \
            --engine CYCLES --samples 64 --resolution 1600x900 --still "$frame"
    done
    echo "Done! Hero stills written to $OUT/renders/stills/"
elif [ "$mode" = "video" ]; then
    scene="${2:-harness}"
    step="${3:-2}" # 60 fps sim / 2 = 30 fps video
    fps=$((60 / step))
    ensure_exported "$scene"
    frames_dir="$OUT/renders/frames_${scene}"
    rm -rf "$frames_dir"
    mkdir -p "$frames_dir" "$OUT/renders/videos"
    "$BLENDER" --background --python "$SCRIPT" -- \
        --input "$OUT/cache/${scene}.json" \
        --output "$frames_dir" \
        --engine CYCLES --samples 24 --resolution 1280x720 --frames "0:9999:${step}"
    ffmpeg -y -framerate "$fps" -i "$frames_dir/frame_%05d.png" \
        -c:v libx264 -pix_fmt yuv420p -crf 18 \
        "$OUT/renders/videos/${scene}.mp4"
    echo "Done! Video written to $OUT/renders/videos/${scene}.mp4"
else
    echo "Unknown mode: $mode (use 'stills' or 'video <scene> [frame_step]')" >&2
    exit 1
fi
