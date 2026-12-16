"""
Build a DiffSynth-Studio training folder for a Wan2.1-VACE-1.3B LoRA.
Every sample is a single image, which DiffSynth treats as a 1-frame video.

Two modes (same model, same training script, only the data changes):

  style   target  = an image in the style you want (Ghibli, ukiyo-e, ...)
          control = its depth map (Depth Anything V2)
          -> the LoRA learns "depth map  ->  image in THIS style".
             At test time you feed the depth map of a normal photo.

  bengal  target  = an Oxford-IIIT Pet Bengal cat photo
          control = the same photo with the cat painted gray + the mask
          -> the LoRA learns "fill the hole with a Bengal cat".
             At test time you gray out a DOG instead.

  extra   same as bengal, but for photos you collected yourself (no trimaps):
          a COCO Mask R-CNN finds the cat and gives its outline. Photos with
          no cat, several cats, a tiny/cut-off cat or a gray coat (snow/silver)
          are rejected automatically; review/ shows every mask so you can
          delete bad ones and re-run. With --base, the existing training set is
          copied in too, so --out is one self-contained folder to train on.

No before/after pairs are needed in either mode: the model learns to rebuild
the original image from the control, which is the same trick VACE was trained with.

Usage
  python make_dataset.py style  --src my_style_images/ --out data/style  --trigger "ghbli style"
  python make_dataset.py bengal --pets_root oxford-iiit-pet/ --out data/bengal
  python make_dataset.py extra  --src data/bengal_extra/raw --base data/bengal --out data/bengal_plus
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SIZE = 480          # train square 480x480 (cheap on a 12 GB card)
GRAY = 128          # VACE convention: regenerated region is filled with mid-gray
HOLDOUT = 0.1       # 10% kept aside for evaluation


# ---------- helpers shared with vace_test.py ----------
def load_square(path, size=SIZE):
    """Open an image as RGB and center-crop/resize it to size x size."""
    return ImageOps.fit(Image.open(path).convert("RGB"), (size, size), Image.BICUBIC)


def pet_mask(trimap_path, grow=12, box=False, size=SIZE):
    """Oxford-IIIT Pet trimap -> binary mask (255 = region to regenerate).
    Trimap values: 1 = pet, 2 = background, 3 = border. We take pet + border,
    then grow it so the new animal can have a different outline than the old one."""
    t = ImageOps.fit(Image.open(trimap_path), (size, size), Image.NEAREST)
    t = np.array(t)
    return finish_mask(((t == 1) | (t == 3)).astype(np.uint8) * 255, grow, box)


def finish_mask(m, grow=12, box=False):
    """uint8 array (255 = animal) -> final mask: grown outline, or its bounding box.
    Shared by the Oxford trimaps (pet_mask) and the auto-masks (extra mode)."""
    m = m.copy()
    if box:  # replace the outline by its bounding box (shape-agnostic)
        ys, xs = np.nonzero(m)
        if len(xs):
            m[:] = 0
            m[max(ys.min() - grow, 0):ys.max() + grow, max(xs.min() - grow, 0):xs.max() + grow] = 255
        return Image.fromarray(m, "L")
    mask = Image.fromarray(m, "L")
    if grow > 0:
        mask = mask.filter(ImageFilter.MaxFilter(2 * grow + 1))  # dilation
    return mask


def gray_out(img, mask):
    """Paint the masked region mid-gray (what VACE expects inside the hole)."""
    arr = np.array(img).copy()
    arr[np.array(mask) > 127] = GRAY
    return Image.fromarray(arr)


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon Mac
        return "mps"
    return "cpu"


def depth_pipe(device=None):
    from transformers import pipeline  # Depth Anything V2 is a ViT (DPT) model
    return pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf",
                    device=device or pick_device())


def to_depth(pipe, img):
    return pipe(img)["depth"].convert("RGB")


# ---------- dataset builders ----------
def split(items, seed=0):
    items = sorted(items)
    random.Random(seed).shuffle(items)
    n_hold = max(1, int(len(items) * HOLDOUT))
    return items[n_hold:], items[:n_hold]


def build_style(args):
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = [p for p in Path(args.src).iterdir() if p.suffix.lower() in exts]
    train, hold = split(files)
    out = Path(args.out)
    for d in ("images", "controls"):
        (out / d).mkdir(parents=True, exist_ok=True)
    dp = depth_pipe()
    rows = []
    for i, p in enumerate(train):
        try:
            img = load_square(p)
        except Exception as e:
            print("skip", p, e)
            continue
        img.save(out / "images" / f"{i:05d}.png")
        to_depth(dp, img).save(out / "controls" / f"{i:05d}.png")
        rows.append({"video": f"images/{i:05d}.png",
                     "vace_video": f"controls/{i:05d}.png",
                     "prompt": f"{args.trigger}, {args.caption}"})
    write(out, rows, ["video", "vace_video", "prompt"], hold)


def build_bengal(args):
    root = Path(args.pets_root)
    imgs = sorted((root / "images").glob("Bengal_*.jpg"))
    train, hold = split(imgs)
    out = Path(args.out)
    for d in ("images", "controls", "masks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = []
    for i, p in enumerate(train):
        tri = root / "annotations" / "trimaps" / f"{p.stem}.png"
        if not tri.exists():
            continue
        try:
            img = load_square(p)
        except Exception as e:
            print("skip", p, e)
            continue
        # mix tight-ish and box masks so the model handles both at test time
        use_box = args.mask_type == "box" or (args.mask_type == "mix" and i % 2 == 1)
        mask = pet_mask(tri, grow=args.grow, box=use_box)
        img.save(out / "images" / f"{i:05d}.png")
        gray_out(img, mask).save(out / "controls" / f"{i:05d}.png")
        mask.convert("RGB").save(out / "masks" / f"{i:05d}.png")
        rows.append({"video": f"images/{i:05d}.png",
                     "vace_video": f"controls/{i:05d}.png",
                     "vace_video_mask": f"masks/{i:05d}.png",
                     "prompt": f"a photo of a {args.trigger}"})
    write(out, rows, ["video", "vace_video", "vace_video_mask", "prompt"], hold)


# ---------- extra mode: auto-masks for photos without trimaps ----------
def cat_segmenter(device="cpu"):
    """Mask R-CNN (ResNet-50 FPN v2) pretrained on COCO, where 'cat' is one of
    the 80 classes. It returns one soft mask per detected object."""
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=weights).eval().to(device)
    return model, weights.meta["categories"].index("cat"), device


def find_cats(seg, img):
    """-> (scores, boolean masks) for every 'cat' detection, highest score first."""
    import torch
    from torchvision.transforms.functional import to_tensor
    model, cat_id, device = seg
    with torch.no_grad():
        out = model([to_tensor(img).to(device)])[0]
    is_cat = (out["labels"] == cat_id).cpu()
    return out["scores"].cpu()[is_cat].numpy(), out["masks"].cpu()[is_cat, 0].numpy() > 0.5


def check_cat(img, scores, masks, a):
    """Return a rejection reason, or None if this is one usable cat."""
    if len(scores) == 0 or scores[0] < a.min_score:
        return f"no confident cat (best score {scores[0] if len(scores) else 0:.2f})"
    if len(scores) > 1 and scores[1] >= 0.5:
        return f"several cats (2nd score {scores[1]:.2f})"
    m = masks[0]
    area = m.mean()
    if area < a.min_area:
        return f"cat too small ({area:.1%} of the crop)"
    if area > a.max_area:
        return f"cat fills the crop ({area:.0%})"
    edges = sum([m[0].any(), m[-1].any(), m[:, 0].any(), m[:, -1].any()])
    if edges >= 3:
        return f"cat cut off by the crop (touches {edges} edges)"
    # brown/golden Bengals are clearly colored; snow/silver/charcoal coats are near-gray
    sat = np.array(img.convert("HSV"))[..., 1][m].mean() / 255
    if sat < a.min_sat:
        return f"low coat saturation {sat:.2f} (snow/silver/charcoal?)"
    return None


def overlay(img, mask, color=(255, 40, 40)):
    """Photo with the training mask tinted, for flipping through in Finder."""
    arr = np.array(img).astype(np.float32)
    sel = np.array(mask) > 127
    arr[sel] = 0.55 * arr[sel] + 0.45 * np.array(color)
    return Image.fromarray(arr.astype(np.uint8))


def build_extra(args):
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in exts)
    out = Path(args.out)
    for d in ("images", "controls", "masks", "review", "review/rejected"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for old in list((out / "review").glob("*.jpg")) + list((out / "review/rejected").glob("*.jpg")):
        try:
            old.unlink()  # a re-run after you delete photos should not leave stale overlays
        except OSError:
            pass

    rows, n_base = [], 0
    if args.base:  # copy the existing training set so out/ is self-contained
        import shutil
        base = Path(args.base)
        for r in csv.DictReader(open(base / "metadata.csv")):
            for col in ("video", "vace_video", "vace_video_mask"):
                shutil.copy(base / r[col], out / r[col])
            rows.append(r)
        n_base = len(rows)
        if (base / "heldout.txt").exists():  # same held-out Bengals as before
            shutil.copy(base / "heldout.txt", out / "heldout.txt")

    # Detections are cached per photo, so a re-run (after you delete bad photos, or
    # after an interruption) only runs Mask R-CNN on photos it hasn't seen yet.
    cache = out / "seg_cache"
    cache.mkdir(exist_ok=True)
    seg = None
    rejected = []
    for k, p in enumerate(files):
        try:
            img = load_square(p)
        except Exception as e:
            rejected.append({"file": p.name, "reason": f"unreadable: {e}"})
            continue
        cf = cache / f"{p.stem}.npz"
        if cf.exists():
            c = np.load(cf)
            scores, masks = c["scores"], c["masks"]
        else:
            seg = seg or cat_segmenter(args.device)  # load the model only if needed
            scores, masks = find_cats(seg, img)
            scores, masks = scores[:2], masks[:2]  # check_cat only looks at the top two
            np.savez_compressed(cf, scores=scores, masks=masks)
        why = check_cat(img, scores, masks, args)
        if why:
            rejected.append({"file": p.name, "reason": why})
            if len(scores):
                overlay(img, Image.fromarray(masks[0].astype(np.uint8) * 255)).save(
                    out / "review/rejected" / f"{p.stem}.jpg", quality=85)
            print(f"reject {p.name}: {why}")
            continue
        # same alternation as bengal mode: every other sample gets a box mask
        use_box = args.mask_type == "box" or (args.mask_type == "mix" and len(rows) % 2 == 1)
        mask = finish_mask(masks[0].astype(np.uint8) * 255, args.grow, use_box)
        name = f"{p.stem}.png"  # keep the raw file's name so review/ maps back to raw/
        img.save(out / "images" / name)
        gray_out(img, mask).save(out / "controls" / name)
        mask.convert("RGB").save(out / "masks" / name)
        overlay(img, mask).save(out / "review" / f"{p.stem}.jpg", quality=85)
        rows.append({"video": f"images/{name}", "vace_video": f"controls/{name}",
                     "vace_video_mask": f"masks/{name}", "prompt": f"a photo of a {args.trigger}"})
        print(f"[{k + 1}/{len(files)}] ok {p.name}")

    cols = ["video", "vace_video", "vace_video_mask", "prompt"]
    with open(out / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(out / "rejected.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "reason"])
        w.writeheader()
        w.writerows(rejected)
    print(f"\n{len(rows) - n_base} new + {n_base} base = {len(rows)} training samples -> {out/'metadata.csv'}")
    print(f"{len(rejected)} rejected -> {out/'rejected.csv'} (overlays in {out/'review/rejected'})")
    print(f"Check {out/'review'}: delete the RAW photo of any bad mask, then re-run this command.")


def write(out, rows, cols, hold):
    with open(out / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (out / "heldout.txt").write_text("\n".join(str(p) for p in hold))
    print(f"{len(rows)} training samples -> {out/'metadata.csv'}; {len(hold)} held out -> {out/'heldout.txt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["style", "bengal", "extra"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", help="style mode: folder of style images; extra mode: folder of your photos")
    ap.add_argument("--base", help="extra mode: existing training folder to copy in (e.g. data/bengal)")
    ap.add_argument("--min_score", type=float, default=0.8, help="extra mode: cat detection confidence")
    ap.add_argument("--min_area", type=float, default=0.05, help="extra mode: smallest cat, as share of crop")
    ap.add_argument("--max_area", type=float, default=0.85, help="extra mode: largest cat, as share of crop")
    ap.add_argument("--min_sat", type=float, default=0.12, help="extra mode: reject grayer coats (snow/silver)")
    ap.add_argument("--device", default="cpu", help="extra mode: cpu is safest for Mask R-CNN on a Mac")
    ap.add_argument("--pets_root", help="bengal mode: extracted Oxford-IIIT Pet folder (has images/ and annotations/)")
    ap.add_argument("--trigger", default=None, help="rare word the LoRA binds to")
    ap.add_argument("--caption", default="detailed illustration", help="style mode: text after the trigger")
    ap.add_argument("--grow", type=int, default=12, help="bengal mode: mask dilation in pixels")
    ap.add_argument("--mask_type", choices=["grown", "box", "mix"], default="mix")
    a = ap.parse_args()
    if a.mode == "style":
        a.trigger = a.trigger or "ghbli style"
        build_style(a)
    elif a.mode == "bengal":
        a.trigger = a.trigger or "bengal cat"
        build_bengal(a)
    else:
        a.trigger = a.trigger or "bengal cat"
        build_extra(a)
