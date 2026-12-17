# Dog → Bengal cat: LoRA fine-tuning of Wan2.1-VACE for object replacement in images and video

COMS W4995 Deep Learning for Computer Vision, final project (Columbia University, Fall 2026). Author: Gianluca Garzaro.

Presentation video (3 min, with demo): https://youtu.be/mxoa0SXDU1U

The project replaces the dog in a photo or video clip with a **Bengal cat** and leaves the rest of the scene
unchanged. It uses the video inpainting model **Wan2.1-VACE-1.3B** with a **rank-32 LoRA** trained on **180 single
Bengal photos** from Oxford-IIIT Pet. No dog→cat pairs and no training videos are needed: every training sample is
a Bengal photo with the cat grayed out, and the model learns to paint it back ("gray-out-and-regenerate"). At test
time the dog is grayed out instead. The same recipe is repeated on a second domain (Pepsi → Coca-Cola cans), and
the LoRA's weight update is analysed directly (size, rank, location, direction).

| 30 unseen test dogs × 2 seeds | Bengal classifier rate | CLIP Bengal | DINOv2 sim. to real Bengals | Background PSNR |
|---|---|---|---|---|
| Base VACE (prompt only) | 21 / 60 | 0.217 | 0.287 | 28.5 dB |
| Base VACE + reference photo | 59 / 60 | 0.633 | 0.569 | 29.7 dB |
| **VACE + Bengal LoRA (r32)** | **60 / 60** | **0.867** | **0.683** | **31.9 dB** |

## Pipeline

1. **Data** (`make_dataset.py`): Oxford-IIIT Pet Bengals → 480 × 480 crops; the trimap marks the cat, which is
   grayed out (VACE's inpainting convention). 180 photos for training, 20 held out for evaluation.
2. **Training** (`train_mac.sh` → `train_mac.py` → DiffSynth-Studio `train.py`): LoRA on the 30 DiT blocks of
   Wan2.1-VACE-1.3B (q, k, v, o of self- and cross-attention, both FFN layers), rank 32, lr 1e-4, flow-matching
   loss, 2,700 steps. Each image is a 1-frame video.
3. **Inference** (`vace_test.py`, `evaluate.py`): gray out the dog using the Oxford trimap, generate with the LoRA.
4. **Video** (`vace_video.py`): Mask R-CNN finds the dog in every frame, the mask is grown and merged over
   neighbouring frames, and all 33 frames are generated in one pass.
5. **Evaluation** (`evaluate.py`, `train_classifier.py`): a ViT breed classifier fine-tuned on the 12 Oxford cat
   breeds, CLIP zero-shot, DINOv2 similarity to held-out real Bengals, and background PSNR.

## Requirements

- A Mac with Apple Silicon and at least 32 GB of unified memory (all results were produced on an M3 Max with
  36 GB), macOS, Python 3.13. `vace_test.load_pipe` also has a CPU-offloading path for a CUDA GPU, but the
  reported results were not produced with it.
- About 25 GB of free disk: 18 GB of model weights, 0.8 GB for Oxford-IIIT Pet, plus outputs.
- Internet access on the first run: the model weights download from Hugging Face.

## Setup (once)

All commands run from the repository root. The scripts expect the Python environment in `venv/` and
DiffSynth-Studio in `DiffSynth-Studio/`, both inside the repository folder.

```bash
git clone https://github.com/ggarzaro/bengals-wanvace-lora.git
cd bengals-wanvace-lora

# Python environment
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# DiffSynth-Studio (Apache-2.0), pinned to the commit this project used
git clone https://github.com/modelscope/DiffSynth-Studio.git
git -C DiffSynth-Studio checkout f1a21def4c78aebe8c83b8872f424d7eff029412
pip install -e DiffSynth-Studio

# Oxford-IIIT Pet (CC BY-SA 4.0): images (~790 MB) and annotations with trimaps (~19 MB)
mkdir -p data/oxford-iiit-pet
curl -L -o images.tar.gz https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz
curl -L -o annotations.tar.gz https://thor.robots.ox.ac.uk/datasets/pets/annotations.tar.gz
tar -xzf images.tar.gz -C data/oxford-iiit-pet
tar -xzf annotations.tar.gz -C data/oxford-iiit-pet
rm images.tar.gz annotations.tar.gz

# The two dog clips used for the video results (Wikimedia Commons, CC BY-SA 4.0)
mkdir -p data/videos/raw
curl -L -o data/videos/raw/Dog_wagging_tail.webm \
  https://upload.wikimedia.org/wikipedia/commons/3/38/Dog_wagging_tail.webm
curl -L -o data/videos/raw/German_shepherd_eating_apple_2.webm \
  "https://upload.wikimedia.org/wikipedia/commons/9/9e/German_shepherd_eating_apple_%282%29.webm"
```

The `.sh` scripts activate `venv/` and set the environment variables themselves. When you run a Python script
directly, set them in your shell first:

```bash
source venv/bin/activate
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/models" DIFFSYNTH_DOWNLOAD_SOURCE=huggingface PYTORCH_ENABLE_MPS_FALLBACK=1
```

The Wan2.1-VACE-1.3B weights (~18 GB: DiT, umT5 text encoder, VAE) download into `models/` the first time a
pipeline is loaded. The evaluation models (ViT-B/16, CLIP ViT-B/16, DINOv2-base, Mask R-CNN, Grounding DINO)
download on first use.

## Quick start: use the trained LoRA (no training)

The trained main LoRA (rank 32, end of epoch 3, 88 MB) is included at
`outputs/loras/bengal_dit_r32/epoch-2.safetensors`, the path every script uses by default.

**One photo.** Replace the dog in an Oxford test photo with a Bengal, next to the base model without the LoRA:

```bash
python vace_test.py inpaint --images data/oxford-iiit-pet/images/beagle_1.jpg \
    --trimaps data/oxford-iiit-pet/annotations/trimaps --prompt "a photo of a bengal cat" \
    --lora outputs/loras/bengal_dit_r32/epoch-2.safetensors --steps 20 --seeds 0 --out outputs/quickstart
```

Result: `outputs/quickstart/compare_beagle_1_s0.png` (original | masked input | base model | LoRA). The first run
also downloads the weights; after that it takes about 1.5 minutes. Any dog in `data/oxford-iiit-pet/images/`
works (dog breeds have lowercase file names).

**One video clip.** Mask R-CNN finds the dog in each frame and the LoRA paints a Bengal over 33 frames:

```bash
python vace_video.py --video data/videos/raw/Dog_wagging_tail.webm --skip_base
```

Result (about 7 minutes): `outputs/video/Dog_wagging_tail/compare.mp4` (original | masked input | LoRA side by
side), `lora.mp4`, and `config.json` with the settings and timings. Without `--skip_base` the base model runs too
and is added to `compare.mp4`.

**Short evaluation.** Train the breed classifier used as a metric (~15 min), then generate and score 3 test dogs
with the base model, the base model + a reference photo, and the LoRA (~10 min):

```bash
bash run_eval.sh classifier
python evaluate.py generate eval_quick.json
python evaluate.py score eval_quick.json     # -> outputs/eval/quick/summary.md
python evaluate.py sheet eval_quick.json     # -> outputs/eval/quick/sheet_s0.jpg
```

## Reproduce the results

Times are for the M3 Max.

```bash
# 1. Training data: 180 Oxford Bengals + 20 held out (data/bengal/heldout.txt)
python make_dataset.py bengal --pets_root data/oxford-iiit-pet --out data/bengal

# 2. Train the main LoRA: rank 32, 3 epochs, 2,700 steps (~2.4 h, ~3.2 s/step).
#    Runs a 5-step smoke test first. Writes outputs/loras/bengal_dit_r32/epoch-{0,1,2}.safetensors;
#    epoch-2 is the main model (it replaces the included copy).
bash train_mac.sh

# 3. Evaluation: breed classifier (~15 min), inference settings on 8 separate tuning dogs (~1.5 h),
#    then every variant in eval_main.json on 30 test dogs x 2 seeds (~3.5 h)
bash run_eval.sh classifier
bash run_eval.sh tune             # -> outputs/eval/tune/summary.md
bash run_eval.sh main             # -> outputs/eval/main/summary.md, per_image.csv, sheet_s0.jpg

# 4. Video: base vs LoRA on the two clips (~11 min per clip and model),
#    then the final setting (rosette prompt, 40 steps) on the clips and on the test dogs (~1.5-2 h)
bash run_video.sh                 # -> outputs/video/<clip>/compare.mp4
bash run_final_check.sh           # -> outputs/video_final/<clip>/compare_final.mp4

# 5. Weight-space analysis of the LoRA updates (uses every run found in outputs/loras/)
python lora_delta_analysis.py     # -> outputs/lora_delta/
```

`eval_main.json` lists every variant in the report. Each LoRA variant needs its training run first;
`evaluate.py` stops with an error at a variant whose checkpoint does not exist, so train it or remove that
variant from the file. The base, reference-photo, epoch and inference-setting variants need only step 2.

| Variant in `eval_main.json` | Training command |
|---|---|
| `lora_r32_180`, `_epoch0`, `_epoch1`, `_rosette`, `_cfg7`, `_steps40`, `_combo`, `_rosette_steps40` | `bash train_mac.sh` (step 2) |
| `lora_r8_180` | `RANK=8 bash train_mac.sh` |
| `lora_r32_180_6ep_epoch3/4/5` | `EPOCHS=6 TAG=_6ep bash train_mac.sh` |
| `lora_r32_308` | `DATA=data/bengal_plus TAG=_plus REPEAT=3 bash train_mac.sh` (needs the extra web data below) |
| `lora_r32_sel40` | `DATA=data/bengal_plus META=metadata_sel40.csv TAG=_sel40 REPEAT=4 bash train_mac.sh` |
| `lora_r32_sel80` | `DATA=data/bengal_plus META=metadata_sel80.csv TAG=_sel80 REPEAT=5 EPOCHS=2 bash train_mac.sh` |

**Extra web Bengals** (data ablation). Downloads candidates with their licences to
`data/bengal_extra/sources.csv`, then masks them with Mask R-CNN. Check `data/bengal_plus/review/` by hand: delete
the raw photo of any bad mask and re-run `make_dataset.py extra`. The lists of photos kept in the report are in
`data/bengal_plus/metadata*.csv`.

```bash
python fetch_bengal_extra.py --out data/bengal_extra --target 250
python make_dataset.py extra --src data/bengal_extra/raw --base data/bengal --out data/bengal_plus
python select_extra.py --keep 40 80      # writes metadata_sel40.csv / metadata_sel80.csv (needs the classifier)
```

**Second domain: Pepsi → Coca-Cola cans** (Coke LoRA ~2.4 h, evaluation on 32 Pepsi photos ~1 h). Put any can
videos in `data/videos/cans/` before `run_cans.sh` to have them converted too.

```bash
python fetch_commons.py --category "Coca-Cola cans" --out data/coke_raw
python fetch_commons.py --category "Pepsi cans" --out data/pepsi_raw
python make_objects.py --src data/coke_raw/raw --out data/coke
python make_objects.py --src data/pepsi_raw/raw --out data/pepsi_test --test --want_label 1
bash run_cans.sh                         # -> outputs/eval_cans/summary.md, outputs/video_cans/
```

## Repository layout

| File | What it does |
|---|---|
| `make_dataset.py` | Builds the training folders: `bengal` (Oxford + trimaps), `extra` (web photos, Mask R-CNN masks), `style` (an early experiment, not used in the results) |
| `train_mac.sh`, `train_mac.py` | Trains a LoRA on Apple Silicon (MPS patches + DiffSynth `train.py`): smoke test, full run, preview |
| `vace_test.py` | Single images, base vs LoRA side by side; holds `load_pipe` and the MPS patches used everywhere |
| `evaluate.py`, `eval_quick.json`, `eval_tune.json`, `eval_main.json`, `run_eval.sh` | Generate and score variants on the same dogs, masks and seeds |
| `train_classifier.py` | ViT-B/16 cat-breed classifier used as an evaluation metric |
| `vace_video.py`, `run_video.sh`, `run_final_check.sh` | Dog → Bengal on video clips |
| `fetch_bengal_extra.py`, `select_extra.py` | Extra web Bengal photos (with licences) and the +40 / +80 subsets (data ablation) |
| `fetch_commons.py`, `make_objects.py`, `evaluate_cans.py`, `run_cans.sh` | Second domain: Pepsi → Coca-Cola cans |
| `lora_delta_analysis.py` | Weight-space analysis of the trained LoRA updates (norms, spectrum, overlap between runs) |
| `outputs/loras/bengal_dit_r32/epoch-2.safetensors` | The trained main LoRA (rank 32) |
| `data/*/` (text files only) | Training lists (`metadata*.csv`), held-out and test lists, and `sources.csv` / `sources.tsv` with the author and licence of every web image and video |

## Notes for Apple Silicon

MPS has no float64 / complex128, which Wan uses for the timestep embedding and the rotary position embedding.
`train_mac.py` and `vace_test.patch_for_mac` swap in float32 real-number versions that compute the same thing.
`PYTORCH_ENABLE_MPS_FALLBACK=1` lets the few remaining unsupported operations run on the CPU.

## Credits and licences

- **Wan2.1-VACE-1.3B** (Wan Team, Alibaba; Apache-2.0): the base model. **DiffSynth-Studio** (ModelScope;
  Apache-2.0): pipeline and training code. **PEFT** for the LoRA layers.
- **Oxford-IIIT Pet** (Parkhi et al., 2012; CC BY-SA 4.0): training photos, trimaps, and test dogs. The included
  LoRA was trained on these photos.
- Evaluation and masking models: ViT-B/16 (`google/vit-base-patch16-224`), CLIP ViT-B/16, DINOv2-base,
  torchvision Mask R-CNN, Grounding DINO.
- Web photos and video clips: the author and licence of each are listed in `data/*/sources.csv` and
  `data/videos/sources.tsv`. The dog clips are CC BY-SA 4.0 (Wikimedia Commons).
- Full references are in the report.

Claude helped me write this README.
