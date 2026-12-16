"""
Rank the self-collected Bengals by how well they match the Oxford Bengals we
already train on, and write smaller, stricter training sets for an ablation.

Why: the 308-image LoRA (180 Oxford + 128 new) scored a bit LOWER than the
180-image one. The new photos are real Bengals, but they cover more coat
variants (darker charcoal-ish coats, marbled/striped coats, very orange
"glitter" coats, odd lighting), which dilutes the one look we want.

Each new photo gets three scores, all measured on a square crop around the cat:
  dino   DINOv2 cosine similarity to the mean of the 180 Oxford TRAINING
         Bengals (overall look: coat, face, build)
  clf    our breed classifier's P(Bengal)
  coat   how typical the coat colour/contrast is: hue, saturation, brightness
         and pattern contrast of the cat pixels, compared with the Oxford
         training Bengals (minus the mean |z-score|; 0 = perfectly typical)
They are turned into ranks (0 = worst, 1 = best among the new photos) and
averaged into one score. The top --keep photos per tier go into
metadata_sel<N>.csv: all 180 Oxford rows + the N best new rows.

Leakage: anchors are the TRAINING Oxford Bengals only; the 20 held-out Bengals
(eval reference set) and the eval dogs are never used here.
Caveat for the report: the classifier and DINOv2 are also eval models, so
selecting with them favours data the metrics already like. The coat score and
the contact sheets (judged by eye) are the independent checks.

Usage (project folder, venv active):
  python select_extra.py --keep 40 80
  -> data/bengal_plus/metadata_sel40.csv, metadata_sel80.csv
     data/bengal_plus/selection/scores.csv, ranked_*.jpg
Then train, e.g.:
  DATA=data/bengal_plus META=metadata_sel40.csv TAG=_sel40 REPEAT=4 bash train_mac.sh
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from evaluate import Classifier, Dino, crop_square, heldout_paths, PETS
from make_dataset import load_square, pet_mask, pick_device


def coat_stats(img, mask):
    """[hue_x, hue_y, saturation, brightness, pattern contrast] of the cat pixels.
    Hue is circular, so it is kept as a point on the unit circle."""
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    sel = np.asarray(mask) > 0
    if sel.sum() < 50:
        return None
    h, s, v = hsv[..., 0][sel], hsv[..., 1][sel], hsv[..., 2][sel]
    ang = 2 * np.pi * h
    w = s + 1e-3  # gray pixels carry no reliable hue
    hx, hy = (np.cos(ang) * w).sum() / w.sum(), (np.sin(ang) * w).sum() / w.sum()
    return np.array([hx, hy, s.mean(), v.mean(), v.std()])


def oxford_training_bengals():
    held = {p.name for p in heldout_paths()}
    out = []
    for p in sorted((PETS / "images").glob("Bengal_*.jpg")):
        tri = PETS / "annotations" / "trimaps" / f"{p.stem}.png"
        if p.name in held or not tri.exists():
            continue
        img = load_square(p)
        m = pet_mask(tri, grow=0)
        out.append((p.stem, crop_square(img, pet_mask(tri, grow=12)), img, m))
    return out


def new_photos(plus):
    out = []
    for r in csv.DictReader(open(plus / "metadata.csv")):
        stem = Path(r["video"]).stem
        if not stem.startswith("bx_"):
            continue
        img = Image.open(plus / r["video"]).convert("RGB")
        m = np.load(plus / "seg_cache" / f"{stem}.npz")["masks"][0]
        mask = Image.fromarray(m.astype(np.uint8) * 255)
        out.append((stem, crop_square(img, mask), img, mask, r))
    return out


def rank01(x):
    """0 for the worst value, 1 for the best."""
    order = np.argsort(np.argsort(x))
    return order / max(len(x) - 1, 1)


def sheet(items, path, cut=None, T=150, C=8):
    """Contact sheet of crops with rank and scores; a red bar marks each cut."""
    rows = (len(items) + C - 1) // C
    im = Image.new("RGB", (C * T, rows * (T + 28)), "white")
    d = ImageDraw.Draw(im)
    for i, (rank, crop, label) in enumerate(items):
        x, y = (i % C) * T, (i // C) * (T + 28)
        im.paste(crop.resize((T, T)), (x, y))
        d.text((x + 3, y + T + 1), label[0], fill="black")
        d.text((x + 3, y + T + 13), label[1], fill="black")
        if cut and rank in cut:
            d.rectangle((x, y, x + 3, y + T), fill="red")
    im.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plus", default="data/bengal_plus", help="folder made by make_dataset.py extra")
    ap.add_argument("--keep", type=int, nargs="+", default=[40, 80], help="how many new photos per tier")
    ap.add_argument("--weights", type=float, nargs=3, default=[1, 1, 1], help="weights for dino clf coat")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    plus = Path(a.plus)
    out = plus / "selection"
    out.mkdir(exist_ok=True)
    device = a.device or pick_device()

    ox = oxford_training_bengals()
    new = new_photos(plus)
    print(f"{len(ox)} Oxford training Bengals (anchors), {len(new)} new photos to rank")

    # DINOv2 similarity to the Oxford training prototype
    dino = Dino(device)
    ox_emb = dino.embed([c for _, c, _, _ in ox])
    proto = torch.nn.functional.normalize(ox_emb.mean(0), dim=0)
    new_emb = dino.embed([c for _, c, _, _, _ in new])
    s_dino = (new_emb @ proto).numpy()
    ox_dino = (ox_emb @ proto).numpy()
    del dino

    # breed classifier
    clf = Classifier(device)
    s_clf = clf.p_bengal([c for _, c, _, _, _ in new])
    del clf

    # coat colour / contrast vs the Oxford distribution
    ox_coat = np.array([s for s in (coat_stats(i, m) for _, _, i, m in ox) if s is not None])
    mu, sd = ox_coat.mean(0), ox_coat.std(0) + 1e-6
    s_coat = np.array([-np.abs((coat_stats(i, m) - mu) / sd).mean()
                       if coat_stats(i, m) is not None else -9.0 for _, _, i, m, _ in new])

    w = np.array(a.weights) / sum(a.weights)
    combined = w[0] * rank01(s_dino) + w[1] * rank01(s_clf) + w[2] * rank01(s_coat)
    order = np.argsort(-combined)

    # scores.csv, best first, with each tier marked
    with open(out / "scores.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["rank", "file", "combined", "dino", "clf_p_bengal", "coat"] + [f"in_sel{k}" for k in a.keep])
        for r, i in enumerate(order, 1):
            wr.writerow([r, new[i][0] + ".jpg", f"{combined[i]:.3f}", f"{s_dino[i]:.3f}", f"{s_clf[i]:.3f}",
                         f"{s_coat[i]:.2f}"] + [int(r <= k) for k in a.keep])

    # metadata per tier: every Oxford row + the top-k new rows
    base_rows = [r for r in csv.DictReader(open(plus / "metadata.csv")) if not Path(r["video"]).stem.startswith("bx_")]
    cols = list(base_rows[0])
    for k in a.keep:
        rows = base_rows + [new[i][4] for i in order[:k]]
        with open(plus / f"metadata_sel{k}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)
        print(f"metadata_sel{k}.csv: {len(base_rows)} Oxford + {k} new = {len(rows)} rows")

    # contact sheets in rank order; red bar = last photo inside each tier
    items = [(r, new[i][1], (f"#{r} {new[i][0][3:]}  {combined[i]:.2f}",
                             f"d{s_dino[i]:.2f} p{s_clf[i]:.2f} c{s_coat[i]:.1f}"))
             for r, i in enumerate(order, 1)]
    for s in range(0, len(items), 64):
        sheet(items[s:s + 64], out / f"ranked_{s // 64 + 1}.jpg", cut=set(a.keep))

    print(f"\nOxford training Bengals for comparison: DINO sim median {np.median(ox_dino):.3f}, "
          f"10th pct {np.percentile(ox_dino, 10):.3f}")
    print(f"New photos: DINO sim median {np.median(s_dino):.3f}; P(Bengal) median {np.median(s_clf):.3f}")
    for k in a.keep:
        top = order[:k]
        print(f"  sel{k}: DINO median {np.median(s_dino[top]):.3f}, P(Bengal) median {np.median(s_clf[top]):.3f}")
    print(f"Scores: {out/'scores.csv'}   sheets: {out}/ranked_*.jpg")


if __name__ == "__main__":
    main()
