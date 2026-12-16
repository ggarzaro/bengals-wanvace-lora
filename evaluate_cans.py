"""
Evaluate Pepsi -> Coca-Cola can replacement: base VACE (prompt only) vs the Coke LoRA,
on the clean Pepsi test photos (data/pepsi_test), same masks and seeds for both.

  python evaluate_cans.py generate   # ~30 s per image on the M3 Max; resumable
  python evaluate_cans.py score      # -> outputs/eval_cans/summary.md, per_image.csv
  python evaluate_cans.py sheet      # -> outputs/eval_cans/sheet_s0.jpg

Metrics on the square crop around the regenerated can:
  p_coke      CLIP zero-shot probability of "a red Coca-Cola Classic can" against
              Pepsi, Diet/Zero Coke, other drinks and bottles (main metric)
  coke_rate   share of images whose top CLIP label is the red Coca-Cola can
  p_pepsi     CLIP probability it is still a Pepsi can (lower is better)
  dino_sim    DINOv2 similarity to the mean of the held-out real Coca-Cola cans
  bg_psnr     background PSNR (dB) outside the mask vs the original (higher = untouched)
Reference rows: the held-out real Coke cans (upper bound) and the original Pepsi photos.
"""
import argparse
import csv
import gc
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from evaluate import Dino, bg_psnr, crop_square
from make_dataset import SIZE, pick_device
from make_objects import LABELS

TEST = Path("data/pepsi_test")
COKE = Path("data/coke")
OUT = Path("outputs/eval_cans")
PROMPT = "a photo of a Coca-Cola can"
VARIANTS = {"base": None, "lora_coke": "outputs/loras/coke_dit_r32/epoch-2.safetensors"}
SEEDS = [0, 1]


def test_items():
    return [n for n in (TEST / "test_list.txt").read_text().split() if n]


def inputs(name):
    img = Image.open(TEST / "images" / name).convert("RGB")
    mask = Image.open(TEST / "masks" / name).convert("L")
    ctrl = Image.open(TEST / "controls" / name).convert("RGB")
    return img, mask, ctrl


def generate():
    from vace_test import NEG, load_pipe, patch_for_mac
    device = pick_device()
    items = test_items()
    for v, lora in VARIANTS.items():
        vdir = OUT / v
        vdir.mkdir(parents=True, exist_ok=True)
        todo = [(n, s) for n in items for s in SEEDS if not (vdir / f"{Path(n).stem}_s{s}.png").exists()]
        if not todo:
            print(f"== {v}: already done")
            continue
        if lora and not Path(lora).exists():
            print(f"== {v}: {lora} not found, skipping")
            continue
        print(f"== {v}: {len(todo)} images to make")
        pipe = load_pipe(device)
        if device == "mps":
            patch_for_mac(pipe)
        if lora:
            pipe.load_lora(pipe.dit, lora, alpha=1.0)
        for k, (n, s) in enumerate(todo):
            _, mask, ctrl = inputs(n)
            out = pipe(prompt=PROMPT, negative_prompt=NEG, vace_video=[ctrl],
                       vace_video_mask=[mask.convert("RGB")], height=SIZE, width=SIZE, num_frames=1,
                       num_inference_steps=20, cfg_scale=5.0, seed=s, tiled=True)[0]
            out.save(vdir / f"{Path(n).stem}_s{s}.png")
            print(f"   {v} {k + 1}/{len(todo)}  {n} seed {s}")
        del pipe
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


class ClipBrand:
    def __init__(self, device, name="openai/clip-vit-base-patch16"):
        from transformers import CLIPModel, CLIPProcessor
        self.p = CLIPProcessor.from_pretrained(name)
        self.m = CLIPModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def probs(self, imgs):
        out = []
        for i in range(0, len(imgs), 16):
            x = self.p(text=LABELS, images=imgs[i:i + 16], return_tensors="pt", padding=True).to(self.device)
            out.append(self.m(**x).logits_per_image.softmax(-1).cpu())
        return torch.cat(out).numpy()


def score():
    device = pick_device()
    clip, dino = ClipBrand(device), Dino(device)
    held = [n for n in (COKE / "heldout.txt").read_text().split() if n]
    real = [crop_square(Image.open(COKE / "images" / n).convert("RGB"), Image.open(COKE / "masks" / n).convert("L"))
            for n in held]
    proto = torch.nn.functional.normalize(dino.embed(real).mean(0), dim=0)

    groups = {"_real_coke": [(n, im, None, None) for n, im in zip(held, real)], "_original_pepsi": []}
    for n in test_items():
        img, mask, _ = inputs(n)
        groups["_original_pepsi"].append((n, crop_square(img, mask), None, None))
        for v in VARIANTS:
            for s in SEEDS:
                f = OUT / v / f"{Path(n).stem}_s{s}.png"
                if f.exists():
                    out = Image.open(f).convert("RGB")
                    groups.setdefault(v, []).append((f"{n}_s{s}", crop_square(out, mask), out, (img, mask)))

    rows, summary = [], []
    for g, items in groups.items():
        crops = [c for _, c, _, _ in items]
        pr = clip.probs(crops)
        ds = (dino.embed(crops) @ proto).numpy()
        ps = [bg_psnr(o, ref[0], ref[1]) if o is not None else float("nan") for _, _, o, ref in items]
        for (name, _, _, _), p, d, q in zip(items, pr, ds, ps):
            rows.append({"variant": g, "image": name, "p_coke": round(float(p[0]), 4),
                         "p_pepsi": round(float(p[1]), 4), "top": LABELS[int(np.argmax(p))],
                         "dino_sim": round(float(d), 4), "bg_psnr": round(q, 2)})
        fin = [q for q in ps if np.isfinite(q)]
        summary.append({"variant": g, "n": len(items), "coke_rate": round(float((pr.argmax(1) == 0).mean()), 3),
                        "p_coke": round(float(pr[:, 0].mean()), 3), "p_pepsi": round(float(pr[:, 1].mean()), 3),
                        "dino_sim": round(float(ds.mean()), 3),
                        "bg_psnr": round(float(np.mean(fin)), 2) if fin else ""})
        print(summary[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    for path, data in (("per_image.csv", rows), ("summary.csv", summary)):
        with open(OUT / path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    head = "| variant | n | Coke rate | P(Coke) | P(Pepsi) | DINO sim | bg PSNR dB |\n|---|---|---|---|---|---|---|\n"
    body = "".join(f"| {s['variant']} | {s['n']} | {s['coke_rate']} | {s['p_coke']} | {s['p_pepsi']} | "
                   f"{s['dino_sim']} | {s['bg_psnr']} |\n" for s in summary)
    (OUT / "summary.md").write_text(head + body)
    print(head + body)


def sheet(n_rows=10, seed=0, tile=200):
    items = test_items()[:n_rows]
    cols = ["original", "masked"] + list(VARIANTS)
    im = Image.new("RGB", (tile * len(cols), tile * len(items) + 28), "white")
    d = ImageDraw.Draw(im)
    for j, c in enumerate(cols):
        d.text((j * tile + 6, 8), c, fill="black")
    for i, n in enumerate(items):
        img, _, ctrl = inputs(n)
        pics = [img, ctrl] + [OUT / v / f"{Path(n).stem}_s{seed}.png" for v in VARIANTS]
        for j, p in enumerate(pics):
            if isinstance(p, Path):
                if not p.exists():
                    continue
                p = Image.open(p).convert("RGB")
            im.paste(p.resize((tile, tile)), (j * tile, 28 + i * tile))
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"sheet_s{seed}.jpg", quality=90)
    print("saved", OUT / f"sheet_s{seed}.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["generate", "score", "sheet"])
    a = ap.parse_args()
    {"generate": generate, "score": score, "sheet": sheet}[a.command]()
