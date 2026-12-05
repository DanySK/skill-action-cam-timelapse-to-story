#!/usr/bin/env bash
# Contact sheet: N evenly spaced frames of a video tiled in one row (or COLSxROWS grid).
# Usage: sheet.sh VIDEO OUT.jpg [N=20] [THUMB_WIDTH=108] [START_S] [DURATION_S]
# Look at the result with the Read tool. Some ffmpeg builds lack drawtext, so no timestamps
# are burned in — compute frame times as START + i * DURATION / N.
set -euo pipefail
v=$1; out=$2; n=${3:-20}; w=${4:-108}; ss=${5:-0}
d=${6:-$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$v")}
cols=$(( n > 20 ? 20 : n )); rows=$(( (n + cols - 1) / cols ))
ffmpeg -v error -y -ss "$ss" -i "$v" -t "$d" -vf "fps=$n/$d,scale=$w:-1,tile=${cols}x${rows}" -frames:v 1 "$out"
echo "$out: $n frames from ${ss}s over ${d}s (one every $(awk -v d="$d" -v n="$n" 'BEGIN{printf "%.2f", d/n}')s)"
