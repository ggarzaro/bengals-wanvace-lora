#!/usr/bin/env bash
# Pepsi -> Coca-Cola can demo: train a Coke LoRA, evaluate it on 32 Pepsi photos,
# then run it on any can videos you drop into data/videos/cans/ (phone clips are fine).
#   Coke LoRA: 81 cans x repeat 11 x 3 epochs = 2,673 steps (same budget as the Bengal LoRA), ~2.4 h
#   Evaluation: 32 Pepsi photos x 2 seeds x (base, LoRA), ~1 h.  Video: ~11 min per clip.
# Resumable: finished steps are skipped.
set -o pipefail
cd "$(dirname "$0")"
LOG=outputs/run_cans_log.txt
mkdir -p outputs
exec > >(tee -a "$LOG") 2>&1
echo "=== run_cans started $(date)"

if [ -f outputs/loras/coke_dit_r32/epoch-2.safetensors ]; then
  echo "== Coke LoRA already trained, skipping"
else
  PREFIX=coke DATA=data/coke REPEAT=11 EPOCHS=3 SKIP_PREVIEW=1 bash train_mac.sh
fi

source venv/bin/activate
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/models" DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
echo "== evaluating on Pepsi photos ($(date))"
python evaluate_cans.py generate && python evaluate_cans.py score && python evaluate_cans.py sheet

shopt -s nullglob nocaseglob
for v in data/videos/cans/*.{mov,mp4,m4v,webm}; do
  echo "== video $v ($(date))"
  python vace_video.py --video "$v" --frames 33 --detect "a Pepsi can." --box \
    --prompt "a photo of a Coca-Cola can" --lora outputs/loras/coke_dit_r32/epoch-2.safetensors \
    --out "outputs/video_cans/$(basename "${v%.*}")"
done
echo "=== run_cans finished $(date): outputs/eval_cans/summary.md, sheet_s0.jpg, outputs/video_cans/"
