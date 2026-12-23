#!/usr/bin/env bash
# Screenshots of the demo, one per checked example (report figures; run on the host).
#
#   scripts/screenshot_demo.sh [out_dir] [n_examples (default 4)]
#
# Starts the demo in Docker with DEMO_EXAMPLE=N (the page opens with example N shown) and
# without loading the models, which a checked example does not need, takes
# a full-width screenshot with a headless Chromium browser on the host (Edge or Chrome:
# set BROWSER to its path otherwise), and stops the demo. Fonts come from the host, so
# Devanagari renders as it does for a reader. Needs demo/examples.json.
set -euo pipefail

OUT="${1:-docs/figures/demo}"
N="${2:-4}"
PORT="${PORT:-7860}"
WIDTH="${WIDTH:-1600}"
HEIGHT="${HEIGHT:-1100}"  # the three panes fill the window: a taller one is mostly empty
for candidate in "${BROWSER:-}" \
  "/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" \
  "/c/Program Files/Google/Chrome/Application/chrome.exe" \
  "$(command -v chromium || true)" "$(command -v google-chrome || true)"; do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then BROWSER="$candidate"; break; fi
done
[ -n "${BROWSER:-}" ] || { echo "no Chromium browser found; set BROWSER" >&2; exit 1; }
mkdir -p "$OUT"

for i in $(seq 1 "$N"); do
  name="indichallu-demo-shot-$i"
  docker compose run -d --rm --name "$name" -e DEMO_EXAMPLE="$i" -e DEMO_PRELOAD=0 -p "$PORT:7860" dev \
    python demo/app.py >/dev/null
  for _ in $(seq 1 90); do
    curl -s -o /dev/null "http://localhost:$PORT/" && break
    sleep 2
  done
  sleep 3
  file="$(cd "$OUT"; pwd -W 2>/dev/null || pwd)/example-$i.png"
  "$BROWSER" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 \
    --window-size="$WIDTH,$HEIGHT" --virtual-time-budget=10000 \
    --screenshot="$file" "http://localhost:$PORT/?__theme=light" 2>/dev/null || true
  docker stop "$name" >/dev/null
  echo "wrote $file"
done
