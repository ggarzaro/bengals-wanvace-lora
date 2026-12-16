"""
Build a VACE inpainting dataset for an OBJECT (soda cans) instead of an animal.
Same idea as make_dataset.py bengal mode: target = the photo, control = the photo
with the object grayed out, mask = where to redraw. Only the mask source differs:
COCO has no "can" class, so a text-prompted detector (Grounding DINO) finds the can,
and its box (grown a little) is the mask. Cans are nearly rectangular, so a box
mask fits them well, and the same box masks are used at test time and in video.

A second check keeps only ONE look, the lesson from the Bengal data: CLIP must
rate the can crop as a classic red Coca-Cola can (not Diet/Zero/Cherry, not
another brand). Everything rejected is listed with its reason, and review/ has
contact sheets to flip through by eye.

  # training set: red Coca-Cola cans
  python make_objects.py --src data/coke_raw/raw --out data/coke
  # test set: Pepsi cans to turn into Coke (no brand filter, no training rows)
  python make_objects.py --src data/pepsi_raw/raw --out data/pepsi_test --test --want_label 1
Runs on CPU; detections are cached, so re-runs after deleting bad photos are fast.
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from make_dataset import SIZE, finish_mask, gray_out, load_square

LABELS = ["a red Coca-Cola Classic can", "a Pepsi can", "a silver Diet Coke can",
          "a black Coca-Cola Zero can", "a can of another soft drink or beer", "a glass or plastic bottle"]


class CanFinder:
    def __init__(self, device="cpu", det="IDEA-Research/grounding-dino-tiny", clip="openai/clip-vit-base-patch16"):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel,
                                  CLIPProcessor)
        self.dp = AutoProcessor.from_pretrained(det)
        self.dm = AutoModelForZeroShotObjectDetection.from_pretrained(det).to(device).eval()
        self.cp = CLIPProcessor.from_pretrained(clip)
        self.cm = CLIPModel.from_pretrained(clip).to(device).eval()
        self.device = device

    @torch.no_grad()
    def detect(self, img, text="a soda can.", thr=0.3):
        x = self.dp(images=img, text=text, return_tensors="pt").to(self.device)
        out = self.dm(**x)
        r = self.dp.post_process_grounded_object_detection(
            out, x["input_ids"], threshold=thr, text_threshold=thr, target_sizes=[img.size[::-1]])[0]
        order = torch.argsort(r["scores"], descending=True)
        return r["boxes"][order].numpy(), r["scores"][order].numpy()

    @torch.no_grad()
    def brand(self, crop):
        x = self.cp(text=LABELS, images=crop, return_tensors="pt", padding=True).to(self.device)
        return self.cm(**x).logits_per_image.softmax(-1)[0].cpu().numpy()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def check(boxes, scores, a):
    """Return (reason or None, index of the chosen box)."""
    if len(scores) == 0 or scores[0] < a.min_score:
        return f"no confident can (best {scores[0] if len(scores) else 0:.2f})", None
    for b, s in zip(boxes[1:], scores[1:]):
        if s >= a.min_score and iou(boxes[0], b) < 0.5:
            return f"several cans (2nd score {s:.2f})", None
    x0, y0, x1, y1 = boxes[0]
    area = (x1 - x0) * (y1 - y0) / SIZE ** 2
    if area < a.min_area:
        return f"can too small ({area:.1%})", None
    if area > a.max_area:
        return f"can fills the crop ({area:.0%})", None
    edges = (x0 <= 2) + (y0 <= 2) + (x1 >= SIZE - 2) + (y1 >= SIZE - 2)
    if edges >= 2:
        return f"can cut off by the crop ({edges} edges)", None
    return None, 0


def box_mask(box):
    m = np.zeros((SIZE, SIZE), np.uint8)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m[max(y0, 0):min(y1, SIZE), max(x0, 0):min(x1, SIZE)] = 255
    return m


def overlay(img, mask):
    arr = np.asarray(img).astype(np.float32).copy()
    sel = np.asarray(mask) > 127
    arr[sel] = 0.6 * arr[sel] + 0.4 * np.array([255, 40, 40])
    return Image.fromarray(arr.astype(np.uint8))


def sheet(items, path, T=140, C=8):
    rows = (len(items) + C - 1) // C
    im = Image.new("RGB", (C * T, max(rows, 1) * (T + 14)), "white")
    d = ImageDraw.Draw(im)
    for i, (pic, label) in enumerate(items):
        x, y = (i % C) * T, (i // C) * (T + 14)
        im.paste(pic.resize((T, T)), (x, y))
        d.text((x + 3, y + T + 1), label, fill="black")
    im.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of photos (raw/ from fetch_commons.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="test set: save inputs + masks only, no training rows")
    ap.add_argument("--want_label", type=int, default=0, help=f"index into {LABELS}")
    ap.add_argument("--min_brand", type=float, default=0.3, help="CLIP probability needed for the wanted label (it must also be the top label)")
    ap.add_argument("--prompt", default="a photo of a Coca-Cola can")
    ap.add_argument("--min_score", type=float, default=0.35, help="Grounding DINO box confidence")
    ap.add_argument("--min_area", type=float, default=0.03)
    ap.add_argument("--max_area", type=float, default=0.8)
    ap.add_argument("--grow", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    for d in ("images", "controls", "masks", "review", "det_cache"):
        (out / d).mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    finder = None
    kept, rejected, review_ok, review_bad = [], [], [], []

    for k, p in enumerate(files):
        img = load_square(p)
        cf = out / "det_cache" / f"{p.stem}.npz"
        if cf.exists():
            c = np.load(cf)
            boxes, scores, probs = c["boxes"], c["scores"], c["probs"]
        else:
            finder = finder or CanFinder(a.device)
            boxes, scores = finder.detect(img)
            probs = np.zeros(len(LABELS))
            if len(boxes):
                x0, y0, x1, y1 = [int(v) for v in boxes[0]]
                if x1 - x0 > 8 and y1 - y0 > 8:
                    probs = finder.brand(img.crop((x0, y0, x1, y1)))
            np.savez(cf, boxes=boxes.reshape(-1, 4), scores=scores, probs=probs)
        why, i = check(boxes.reshape(-1, 4), scores, a)
        if why is None and not a.test and (probs[a.want_label] < a.min_brand or int(np.argmax(probs)) != a.want_label):
            why = f"looks like '{LABELS[int(np.argmax(probs))]}' ({probs.max():.2f})"
        if why is None and a.test and probs[a.want_label] < 0.3:
            why = f"looks like '{LABELS[int(np.argmax(probs))]}' ({probs.max():.2f})"
        if why:
            rejected.append({"file": p.name, "reason": why})
            if len(scores):
                review_bad.append((overlay(img, box_mask(boxes.reshape(-1, 4)[0])), f"{p.stem} X"))
            print(f"reject {p.name}: {why}")
            continue
        raw_mask = box_mask(boxes[i])
        mask = finish_mask(raw_mask, a.grow, box=True)
        name = f"{p.stem}.png"
        img.save(out / "images" / name)
        gray_out(img, mask).save(out / "controls" / name)
        mask.convert("RGB").save(out / "masks" / name)
        review_ok.append((overlay(img, mask), f"{p.stem} {probs[a.want_label]:.2f}"))
        kept.append(name)
        print(f"[{k + 1}/{len(files)}] ok {p.name}")

    with open(out / "rejected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "reason"])
        w.writeheader()
        w.writerows(rejected)
    for s in range(0, len(review_ok), 64):
        sheet(review_ok[s:s + 64], out / "review" / f"kept_{s // 64 + 1}.jpg")
    for s in range(0, len(review_bad), 64):
        sheet(review_bad[s:s + 64], out / "review" / f"rejected_{s // 64 + 1}.jpg")

    if a.test:
        (out / "test_list.txt").write_text("\n".join(kept))
        print(f"\n{len(kept)} test images -> {out/'test_list.txt'}; {len(rejected)} rejected")
        return
    # 90/10 split like the Bengal set; held-out Coke cans are references for metrics
    rng = random.Random(0)
    order = kept[:]
    rng.shuffle(order)
    n_hold = max(1, len(order) // 10)
    hold, train = sorted(order[:n_hold]), sorted(order[n_hold:])
    with open(out / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "vace_video", "vace_video_mask", "prompt"])
        w.writeheader()
        for n in train:
            w.writerow({"video": f"images/{n}", "vace_video": f"controls/{n}",
                        "vace_video_mask": f"masks/{n}", "prompt": a.prompt})
    (out / "heldout.txt").write_text("\n".join(hold))
    print(f"\n{len(train)} training rows -> {out/'metadata.csv'}; {len(hold)} held out; {len(rejected)} rejected")
    print(f"Review: {out/'review'}/kept_*.jpg and rejected_*.jpg")


if __name__ == "__main__":
    main()
