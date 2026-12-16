#!/usr/bin/env bash
# Train a Bengal LoRA for Wan2.1-VACE-1.3B on the Mac (M3 Max), then preview it.
#   bash train_mac.sh
# Optional overrides (PREFIX names the LoRA folder, SKIP_PREVIEW=1 skips the dog preview):  RANK=8 BASE=vace EPOCHS=3 REPEAT=5 DATA=data/bengal_plus META=metadata_sel40.csv TAG=_sel40 bash train_mac.sh
#
# Steps:  1) 5-step smoke test (catches errors in ~3 min instead of hours later)
#         2) full training run, one LoRA checkpoint per epoch
#         3) runs the same 3 test dogs with the last checkpoint: base vs LoRA
set -eo pipefail
cd "$(dirname "$0")"
source venv/bin/activate
# train.py imports librosa (audio loader) even for image-only training
python -c "import librosa" 2>/dev/null || pip install -q librosa
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/models"
export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0   # let MPS use all unified memory

RANK=${RANK:-32}; BASE=${BASE:-dit}; EPOCHS=${EPOCHS:-3}; REPEAT=${REPEAT:-5}; LR=${LR:-1e-4}
DATA=${DATA:-data/bengal}
META=${META:-metadata.csv}   # which metadata file inside DATA (e.g. metadata_sel40.csv)
W=models/Wan-AI/Wan2.1-VACE-1.3B
NAME=${PREFIX:-bengal}_${BASE}_r${RANK}${TAG:-}  # TAG keeps runs on other data in their own folder
OUT=outputs/loras/$NAME
mkdir -p "$OUT"

COMMON=(
  --data_file_keys "video,vace_video,vace_video_mask"
  --extra_inputs "vace_video,vace_video_mask"
  --height 480 --width 480 --num_frames 1
  --model_paths "[\"$W/diffusion_pytorch_model.safetensors\", \"$W/models_t5_umt5-xxl-enc-bf16.pth\", \"$W/Wan2.1_VAE.pth\"]"
  --tokenizer_path models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl
  --learning_rate "$LR"
  --lora_base_model "$BASE"
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2"
  --lora_rank "$RANK"
  --remove_prefix_in_ckpt "pipe.${BASE}."
  --use_gradient_checkpointing
  --enable_csv_log
)

# ---- 1) smoke test on 5 images ----
if [ ! -f "$OUT/.smoke_ok" ]; then
  echo "== Smoke test (5 steps)"
  head -n 6 $DATA/$META > $DATA/metadata_smoke.csv
  python train_mac.py "${COMMON[@]}" \
    --dataset_base_path $DATA --dataset_metadata_path $DATA/metadata_smoke.csv \
    --dataset_repeat 1 --num_epochs 1 --output_path "$OUT/smoke"
  touch "$OUT/.smoke_ok"
  echo "== Smoke test passed"
fi

# ---- 2) full run ----
N=$(( $(wc -l < $DATA/$META) - 1 ))
echo "== Training $NAME on $N images x repeat $REPEAT x $EPOCHS epochs = $((N*REPEAT*EPOCHS)) steps"
echo "== Started $(date)"
python train_mac.py "${COMMON[@]}" \
  --dataset_base_path $DATA --dataset_metadata_path $DATA/$META \
  --dataset_repeat "$REPEAT" --num_epochs "$EPOCHS" --output_path "$OUT" 2>&1 | tee "$OUT/train_log.txt"
echo "== Finished $(date)"

if [ -n "${SKIP_PREVIEW:-}" ]; then echo "== Preview skipped"; exit 0; fi
# ---- 3) quick preview: base vs LoRA on the same 3 dogs ----
LAST=$(ls -t "$OUT"/epoch-*.safetensors | head -n 1)
PETS=data/oxford-iiit-pet
python vace_test.py inpaint \
  --images $PETS/images/beagle_1.jpg $PETS/images/pug_1.jpg $PETS/images/samoyed_1.jpg \
  --trimaps $PETS/annotations/trimaps \
  --prompt "a photo of a bengal cat" \
  --lora "$LAST" --lora_on "$BASE" \
  --steps 20 --seeds 0 1 \
  --out outputs/preview_$NAME
echo "== Preview saved: outputs/preview_$NAME  (original | masked | base | LoRA)"
open outputs/preview_$NAME || true
