#!/usr/bin/env bash
# Video go/no-go test: replace the dog in two short Wikimedia Commons clips with a
# Bengal cat using the best LoRA (r32, 180 Oxford Bengals, epoch 2), base VACE for comparison.
#   bash run_video.sh
# Optional overrides:  FRAMES=49 SKIP_BASE=1 CLIPS="Dog_wagging_tail" bash run_video.sh
# Results: outputs/video/<clip>/compare.mp4 (original | masked | base | LoRA), compare_sheet.jpg,
#          lora.mp4, base.mp4, config.json (settings + timings). Log: outputs/video/run_log.txt
set -eo pipefail
cd "$(dirname "$0")"
source venv/bin/activate
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/models"
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

FRAMES=${FRAMES:-33}     # 33 frames = ~2 s at 16 fps; 49 = ~3 s
CLIPS=${CLIPS:-"German_shepherd_eating_apple_2 Dog_wagging_tail"}
EXTRA=()
[ -n "${SKIP_BASE:-}" ] && EXTRA+=(--skip_base)
mkdir -p outputs/video

{
  echo "=== $(date) FRAMES=$FRAMES CLIPS=$CLIPS"
  for c in $CLIPS; do
    echo "--- $c"
    python vace_video.py --video "data/videos/raw/$c.webm" --frames "$FRAMES" "${EXTRA[@]}"
  done
  echo "=== finished $(date)"
} 2>&1 | tee -a outputs/video/run_log.txt
open outputs/video 2>/dev/null || true
