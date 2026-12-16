"""
Evaluate dog -> Bengal replacement for many variants on the same unseen dogs.

  python evaluate.py generate eval_main.json   # make the images (resumable: skips files that exist)
  python evaluate.py score    eval_main.json   # compute metrics -> per_image.csv, summary.csv
  python evaluate.py sheet    eval_main.json   # contact sheet: rows = dogs, columns = variants

A config (JSON) names a test set and its variants. Every variant sees the SAME dogs,
masks and seeds, so differences come only from the variant's settings:
  prompt, negative (extra negative words), cfg, steps, alpha per LoRA, loras, reference, box.

Metrics (all on the square crop around the regenerated region):
  bengal_rate   share of images our ViT breed classifier labels "Bengal"     (main metric)
  p_bengal      classifier probability of "Bengal"
  clip_bengal   CLIP zero-shot probability of "a photo of a Bengal cat" vs other cat looks + dog
  clip_cat      CLIP probability that it is a cat at all (vs "a photo of a dog")
  dino_sim      DINOv2 cosine similarity to the mean of the 20 held-out REAL Bengals (realism / closeness)
  bg_psnr       PSNR (dB) of the background outside the mask vs the original photo (higher = untouched)
Two reference rows are added: real held-out Bengals (upper bound) and the original dogs (lower bound).
"""
import argparse
import csv
import gc
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from make_dataset import SIZE, load_square, pet_mask, gray_out, pick_device

PETS = Path("data/oxford-iiit-pet")
EVAL = Path("outputs/eval")
HELDOUT = Path("data/bengal/heldout.txt")
CLASSIFIER = Path("outputs/classifier")
CLIP_LABELS = ["a photo of a Bengal cat", "a photo of a tabby cat", "a photo of an orange tabby cat",
               "a photo of a calico cat", "a photo of a long-haired cat", "a photo of an Egyptian Mau cat",
               "a photo of a dog"]


# ---------------------------------------------------------------- test set
def pick_test_dogs(n, seed=0, split="test"):
    """n dogs from an Oxford split ("test" for the final numbers, "trainval" for tuning, so the
    settings are never chosen on the test dogs), spread round-robin over the 25 dog breeds.
    Skips photos where the dog is tiny (<5% of the crop) or fills almost everything (>70%)."""
    names = []
    for line in (PETS / "annotations" / f"{split}.txt").read_text().splitlines():
        if line and not line.startswith("#") and line.split()[2] == "2":
            names.append(line.split()[0])
    by_breed = defaultdict(list)
    for nm in names:
        by_breed[nm.rsplit("_", 1)[0]].append(nm)
    rng = random.Random(seed)
    for v in by_breed.values():
        rng.shuffle(v)
    picked, breeds = [], sorted(by_breed)
    while len(picked) < n and any(by_breed.values()):
        for b in breeds:
            while by_breed[b] and len(picked) < n:
                nm = by_breed[b].pop()
                tri = PETS / "annotations" / "trimaps" / f"{nm}.png"
                if not tri.exists() or not (PETS / "images" / f"{nm}.jpg").exists():
                    continue
                area = (np.array(pet_mask(tri, grow=0)) > 127).mean()
                if 0.05 <= area <= 0.70:
                    picked.append(nm)
                    break
    return picked


def get_dogs(cfg):
    d = EVAL / cfg["set"]
    d.mkdir(parents=True, exist_ok=True)
    f = d / "dogs.txt"
    if f.exists():                                   # keep the same dogs forever once chosen
        return f.read_text().split()
    dogs = pick_test_dogs(cfg.get("n_dogs", 30), cfg.get("dog_seed", 0), cfg.get("split", "test"))
    f.write_text("\n".join(dogs))
    return dogs


def inputs_for(dog, box=False):
    img = load_square(PETS / "images" / f"{dog}.jpg")
    mask = pet_mask(PETS / "annotations" / "trimaps" / f"{dog}.png", grow=12, box=box)
    return img, mask, gray_out(img, mask)


def heldout_paths():
    return [Path(p) for p in HELDOUT.read_text().split()]


def bengal_crop(path):
    """A held-out real Bengal, cropped around the cat with its trimap (same framing as outputs)."""
    img = load_square(path)
    tri = PETS / "annotations" / "trimaps" / f"{path.stem}.png"
    return crop_square(img, pet_mask(tri, grow=12)) if tri.exists() else img


def crop_square(img, mask, pad=0.08):
    ys, xs = np.nonzero(np.array(mask) > 127)
    if len(xs) == 0:
        return img
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 * (1 + pad) + 4
    half = min(half, SIZE / 2)
    cx, cy = min(max(cx, half), SIZE - half), min(max(cy, half), SIZE - half)
    return img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))


# ---------------------------------------------------------------- generate
def pick_refs(k=3):
    """Reference photos for the 'base + reference' baseline: the k held-out Bengals our
    classifier is most confident about (clear, typical Bengals), else simply the first k."""
    paths = heldout_paths()
    if not (CLASSIFIER / "config.json").exists():
        return paths[:k]
    clf = Classifier(pick_device())
    p = clf.p_bengal([bengal_crop(x) for x in paths])
    del clf
    return [paths[i] for i in np.argsort(-p)[:k]]


def run_generate(cfg):
    from vace_test import load_pipe, patch_for_mac, NEG
    dogs, seeds = get_dogs(cfg), cfg.get("seeds", [0, 1])
    set_dir = EVAL / cfg["set"]
    (set_dir / "_inputs").mkdir(exist_ok=True)
    for dog in dogs:
        if not (set_dir / "_inputs" / f"{dog}.png").exists():
            img, mask, _ = inputs_for(dog)
            img.save(set_dir / "_inputs" / f"{dog}.png")
            mask.save(set_dir / "_inputs" / f"{dog}_mask.png")

    refs = None
    if any(v.get("reference") for v in cfg["variants"]):
        rf = set_dir / "refs.txt"
        refs = [Path(p) for p in rf.read_text().split()] if rf.exists() else pick_refs()
        rf.write_text("\n".join(map(str, refs)))
        refs = [load_square(p) for p in refs]

    device = pick_device()
    for v in cfg["variants"]:
        vdir = set_dir / v["name"]
        vdir.mkdir(exist_ok=True)
        todo = [(i, d, s) for i, d in enumerate(dogs) for s in seeds if not (vdir / f"{d}_s{s}.png").exists()]
        (vdir / "variant.json").write_text(json.dumps(v, indent=2))
        if not todo:
            print(f"== {v['name']}: already done")
            continue
        print(f"== {v['name']}: {len(todo)} images to make")
        pipe = load_pipe(device)                         # fresh model per variant: LoRAs are fused into it
        if device == "mps":
            patch_for_mac(pipe)
        for path, alpha in v.get("loras", []):
            pipe.load_lora(getattr(pipe, v.get("lora_on", "dit")), path, alpha=alpha)
        neg = NEG + (", " + v["negative"] if v.get("negative") else "")
        for k, (i, dog, s) in enumerate(todo):
            img, mask, ctrl = inputs_for(dog, box=v.get("box", False))
            out = pipe(
                prompt=v.get("prompt", "a photo of a bengal cat"), negative_prompt=neg,
                vace_video=[ctrl], vace_video_mask=[mask.convert("RGB")],
                vace_reference_image=refs[(i + s) % len(refs)] if v.get("reference") else None,
                height=SIZE, width=SIZE, num_frames=1,
                num_inference_steps=v.get("steps", 20), cfg_scale=v.get("cfg", 5.0),
                seed=s, tiled=True,
            )[0]
            out.save(vdir / f"{dog}_s{s}.png")
            print(f"   {v['name']} {k + 1}/{len(todo)}  {dog} seed {s}")
        del pipe
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- scoring models
class Classifier:
    def __init__(self, device):
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.proc = AutoImageProcessor.from_pretrained(CLASSIFIER)
        self.model = AutoModelForImageClassification.from_pretrained(CLASSIFIER).to(device).eval()
        self.device = device
        self.labels = self.model.config.id2label
        self.b = [i for i, c in self.labels.items() if c == "Bengal"][0]

    @torch.no_grad()
    def probs(self, imgs):
        out = []
        for i in range(0, len(imgs), 16):
            x = self.proc(images=imgs[i:i + 16], return_tensors="pt")["pixel_values"].to(self.device)
            out.append(self.model(pixel_values=x).logits.softmax(-1).cpu())
        return torch.cat(out).numpy()

    def p_bengal(self, imgs):
        return self.probs(imgs)[:, self.b]


class Clip:
    def __init__(self, device, name="openai/clip-vit-base-patch16"):
        from transformers import CLIPModel, CLIPProcessor
        self.proc = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def probs(self, imgs):
        out = []
        for i in range(0, len(imgs), 16):
            x = self.proc(text=CLIP_LABELS, images=imgs[i:i + 16], return_tensors="pt", padding=True).to(self.device)
            out.append(self.model(**x).logits_per_image.softmax(-1).cpu())
        return torch.cat(out).numpy()


class Dino:
    def __init__(self, device, name="facebook/dinov2-base"):
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, imgs):
        out = []
        for i in range(0, len(imgs), 16):
            x = self.proc(images=imgs[i:i + 16], return_tensors="pt")["pixel_values"].to(self.device)
            out.append(torch.nn.functional.normalize(self.model(pixel_values=x).pooler_output, dim=-1).cpu())
        return torch.cat(out)


def bg_psnr(out, orig, mask):
    keep = np.array(mask.filter(ImageFilter.MaxFilter(17))) < 128   # 8 px safety margin around the mask
    if keep.sum() == 0:
        return float("nan")
    a = np.asarray(out, dtype=np.float64)[keep]
    b = np.asarray(orig, dtype=np.float64)[keep]
    mse = ((a - b) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


# ---------------------------------------------------------------- score
def run_score(cfg):
    set_dir = EVAL / cfg["set"]
    dogs, seeds = get_dogs(cfg), cfg.get("seeds", [0, 1])
    device = pick_device()
    if not (CLASSIFIER / "config.json").exists():
        raise SystemExit("No classifier yet: run  python train_classifier.py  first.")
    clf, clip, dino = Classifier(device), Clip(device), Dino(device)

    real = [bengal_crop(p) for p in heldout_paths()]
    real_emb = dino.embed(real)
    proto = torch.nn.functional.normalize(real_emb.mean(0), dim=0)

    groups = {"_real_bengals": [(p.stem, im, None, None) for p, im in zip(heldout_paths(), real)]}
    groups["_original_dogs"] = []
    for dog in dogs:
        img = Image.open(set_dir / "_inputs" / f"{dog}.png").convert("RGB")
        mask = Image.open(set_dir / "_inputs" / f"{dog}_mask.png").convert("L")
        groups["_original_dogs"].append((dog, crop_square(img, mask), None, None))
    for v in cfg["variants"]:
        items = []
        for dog in dogs:
            orig = Image.open(set_dir / "_inputs" / f"{dog}.png").convert("RGB")
            mask = Image.open(set_dir / "_inputs" / f"{dog}_mask.png").convert("L")
            for s in seeds:
                f = set_dir / v["name"] / f"{dog}_s{s}.png"
                if f.exists():
                    out = Image.open(f).convert("RGB")
                    items.append((f"{dog}_s{s}", crop_square(out, mask), out, (orig, mask)))
        groups[v["name"]] = items

    rows, summary = [], []
    for name, items in groups.items():
        if not items:
            print(f"   {name}: no images yet, skipped")
            continue
        crops = [it[1] for it in items]
        pc = clf.probs(crops)
        pclip = clip.probs(crops)
        emb = dino.embed(crops)
        if name == "_real_bengals":   # leave-one-out prototype so a photo is not compared with itself
            sims = [float(torch.nn.functional.normalize(real_emb.sum(0) - e, dim=0) @ e) for e in emb]
        else:
            sims = (emb @ proto).tolist()
        for k, it in enumerate(items):
            r = {"variant": name, "image": it[0],
                 "top_breed": clf.labels[int(pc[k].argmax())],
                 "bengal": int(pc[k].argmax() == clf.b),
                 "p_bengal": round(float(pc[k, clf.b]), 4),
                 "clip_bengal": round(float(pclip[k, 0]), 4),
                 "clip_cat": round(float(1 - pclip[k, -1]), 4),
                 "dino_sim": round(sims[k], 4),
                 "bg_psnr": round(bg_psnr(it[2], *it[3]), 2) if it[2] is not None else ""}
            rows.append(r)
        sub = [r for r in rows if r["variant"] == name]

        def ms(key):
            x = np.array([r[key] for r in sub if r[key] != ""], dtype=float)
            return (round(x.mean(), 3), round(x.std(), 3)) if len(x) else ("", "")
        s = {"variant": name, "n": len(sub)}
        for key in ["bengal", "p_bengal", "clip_bengal", "clip_cat", "dino_sim", "bg_psnr"]:
            s[f"{key}_mean"], s[f"{key}_std"] = ms(key)
        top = defaultdict(int)
        for r in sub:
            top[r["top_breed"]] += 1
        s["top_breeds"] = "; ".join(f"{b} {c}" for b, c in sorted(top.items(), key=lambda t: -t[1])[:3])
        summary.append(s)

    with open(set_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(set_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)

    hdr = "| variant | n | Bengal rate | P(Bengal) | CLIP Bengal | CLIP cat | DINO sim | bg PSNR dB | top breeds |"
    lines = [hdr, "|" + "---|" * 9]
    for s in summary:
        lines.append(f"| {s['variant']} | {s['n']} | {s['bengal_mean']} | {s['p_bengal_mean']} | "
                     f"{s['clip_bengal_mean']} | {s['clip_cat_mean']} | {s['dino_sim_mean']} | "
                     f"{s['bg_psnr_mean']} | {s['top_breeds']} |")
    table = "\n".join(lines)
    (set_dir / "summary.md").write_text(table + "\n")
    print(table)


# ---------------------------------------------------------------- contact sheet
def run_sheet(cfg, n_rows=8, seed=0, tile=200):
    set_dir = EVAL / cfg["set"]
    dogs = get_dogs(cfg)[:n_rows]
    cols = ["original"] + [v["name"] for v in cfg["variants"]]
    sheet = Image.new("RGB", (tile * len(cols), tile * len(dogs) + 28), "white")
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols):
        d.text((j * tile + 6, 8), c[:30], fill="black")
    for i, dog in enumerate(dogs):
        for j, c in enumerate(cols):
            f = set_dir / "_inputs" / f"{dog}.png" if c == "original" else set_dir / c / f"{dog}_s{seed}.png"
            if f.exists():
                sheet.paste(Image.open(f).convert("RGB").resize((tile, tile)), (j * tile, 28 + i * tile))
    sheet.save(set_dir / f"sheet_s{seed}.jpg", quality=90)
    print("saved", set_dir / f"sheet_s{seed}.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["generate", "score", "sheet"])
    ap.add_argument("config")
    ap.add_argument("--rows", type=int, default=8, help="sheet: number of dogs")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    {"generate": run_generate, "score": run_score, "sheet": lambda c: run_sheet(c, a.rows)}[a.command](cfg)
