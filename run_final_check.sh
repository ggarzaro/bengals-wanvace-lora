#!/usr/bin/env bash
# Final-setting check (~1.5-2 h):
#  1. Evaluate the likely final setting on the 30 test dogs: main LoRA (r32, 180 Oxford
#     Bengals, epoch 2) + rosette prompt + 40 steps at CFG 5. Only this variant is generated.
#  2. Rerun the two dog videos with that setting (LoRA only) and build a side-by-side
#     for the slides: original | base | LoRA (default) | LoRA (final).
# Resumable: existing eval images and finished videos are skipped.
set -o pipefail
cd "$(dirname "$0")"
LOG=outputs/run_final_check_log.txt
exec > >(tee -a "$LOG") 2>&1
echo "=== run_final_check started $(date)"
source venv/bin/activate
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/models" DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
PROMPT="a photo of a bengal cat with leopard-like rosettes on a golden coat"

python - <<PY
import json
from pathlib import Path
cfg = json.loads(Path("eval_main.json").read_text())
name = "lora_r32_180_rosette_steps40"
if name not in {v["name"] for v in cfg["variants"]}:
    cfg["variants"].append({"name": name, "loras": [["outputs/loras/bengal_dit_r32/epoch-2.safetensors", 1.0]],
                            "prompt": "$PROMPT", "steps": 40})
    Path("eval_main.json").write_text(json.dumps(cfg, indent=2))
    print("added", name)
PY
bash run_eval.sh main

for c in German_shepherd_eating_apple_2 Dog_wagging_tail; do
  out=outputs/video_final/$c
  if [ -f $out/lora.mp4 ]; then echo "== $c already done"; continue; fi
  echo "== video $c ($(date))"
  python vace_video.py --video data/videos/raw/$c.webm --frames 33 --skip_base \
    --prompt "$PROMPT" --steps 40 --out $out
done

python - <<'PY'
from pathlib import Path
import imageio.v2 as iio, numpy as np
from PIL import Image, ImageDraw
for c in ["German_shepherd_eating_apple_2", "Dog_wagging_tail"]:
    old, new = Path("outputs/video") / c, Path("outputs/video_final") / c
    srcs = [(old / "original.mp4", "original"), (old / "base.mp4", "base VACE"),
            (old / "lora.mp4", "LoRA (default)"), (new / "lora.mp4", "LoRA (final setting)")]
    if not all(p.exists() for p, _ in srcs):
        print("missing inputs for", c); continue
    vids = [iio.mimread(str(p), memtest=False) for p, _ in srcs]
    n = min(len(v) for v in vids)
    frames = []
    for i in range(n):
        tiles = []
        for v, (_, label) in zip(vids, srcs):
            im = Image.fromarray(v[i]).convert("RGB").resize((360, 360))
            ImageDraw.Draw(im).text((8, 8), label, fill="white")
            tiles.append(np.asarray(im))
        frames.append(np.concatenate(tiles, axis=1))
    iio.mimsave(str(new / "compare_final.mp4"), frames, fps=16, macro_block_size=8)
    print("saved", new / "compare_final.mp4")
PY
echo "=== run_final_check finished $(date): outputs/eval/main/summary.md, outputs/video_final/"
