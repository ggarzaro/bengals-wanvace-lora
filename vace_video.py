"""
Video extension: replace the dog in a short clip with a Bengal cat, frame by frame
in ONE pass (Wan2.1-VACE generates all frames together, so motion stays coherent).

Pipeline
  1. Read the clip, resample to 16 fps (Wan's native rate) and keep N = 4k+1 frames.
  2. Find the dog in every frame with COCO Mask R-CNN (same model make_dataset.py
     uses for cats), fill gaps with the previous mask, and take the union over a
     small time window so a fast-moving tail stays inside the mask.
  3. Crop one fixed 480x480 square around the dog (same size the LoRA was trained at),
     grow the mask, gray out the dog (VACE convention).
  4. Generate with the LoRA, then (unless --skip_base) with the base model,
     same seed and settings. Save mp4s + a side-by-side comparison + a frame sheet.

The LoRA was trained on single images (1-frame videos); this is the go/no-go test
for whether it carries over to real video.

Usage (from the project folder; run_video.sh sets the env vars)
  python vace_video.py --video data/videos/raw/Dog_wagging_tail.webm --prep_only   # masks only, ~1 min
  python vace_video.py --video data/videos/raw/Dog_wagging_tail.webm              # full run
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 480
GRAY = 128
FPS = 16


# ---------- 1. frames ----------
def read_frames(path, n, start=0.0, fps=FPS):
    """Return n RGB frames (PIL) resampled to `fps`, starting at `start` seconds."""
    import imageio
    r = imageio.get_reader(str(path), "ffmpeg")
    src_fps = r.get_meta_data()["fps"]
    allf = [f for f in r]
    r.close()
    idx = [int(round((start + i / fps) * src_fps)) for i in range(n)]
    if idx[-1] >= len(allf):
        raise SystemExit(f"clip too short: need {idx[-1] + 1} source frames from {start}s, "
                         f"have {len(allf)} ({len(allf) / src_fps:.1f}s at {src_fps} fps). "
                         f"Lower --frames or --start.")
    return [Image.fromarray(allf[i]).convert("RGB") for i in idx], src_fps


# ---------- 2. dog masks ----------
def dog_masks(frames, device="cpu", min_score=0.5, det_width=640):
    """One boolean mask per frame (full resolution) for the highest-scoring dog."""
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
    from torchvision.transforms.functional import to_tensor
    w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=w).eval().to(device)
    dog = w.meta["categories"].index("dog")
    W, H = frames[0].size
    s = min(1.0, det_width / W)
    masks, scores, prev = [], [], None
    for f in frames:
        small = f.resize((round(W * s), round(H * s)), Image.BILINEAR)
        with torch.no_grad():
            out = model([to_tensor(small).to(device)])[0]
        keep = (out["labels"] == dog).cpu()
        sc = out["scores"].cpu()[keep]
        if len(sc) and sc[0] >= min_score:
            m = out["masks"].cpu()[keep][0, 0].numpy() > 0.5
            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
            prev = m
            scores.append(float(sc[0]))
        else:  # missed detection: reuse the last good mask
            m = prev if prev is not None else np.zeros((H, W), bool)
            scores.append(0.0)
        masks.append(m)
    # frames before the first detection get the first good mask
    first = next((i for i, x in enumerate(scores) if x > 0), None)
    if first is None:
        raise SystemExit("no dog found in any frame")
    for i in range(first):
        masks[i] = masks[first]
    return masks, scores


def text_masks(frames, text, min_score=0.3, det_width=640):
    """Like dog_masks, but for any object named in text (e.g. "a soda can."), using
    Grounding DINO boxes. A rigid can is close to its box, so the box is the mask."""
    from make_objects import CanFinder
    finder = CanFinder("cpu")
    W, H = frames[0].size
    s = min(1.0, det_width / W)
    masks, scores, prev, prev_box = [], [], None, None
    for f in frames:
        small = f.resize((round(W * s), round(H * s)), Image.BILINEAR)
        boxes, sc = finder.detect(small, text=text, thr=min_score)
        if len(sc):
            # follow ONE object: after the first frame, take the box that overlaps the
            # previous frame's box most (so we never jump to a second can in the scene)
            k = 0
            if prev_box is not None:
                from make_objects import iou
                ious = [iou(b, prev_box) for b in boxes]
                if max(ious) > 0.1:
                    k = int(np.argmax(ious))
            prev_box = boxes[k]
            x0, y0, x1, y1 = (boxes[k] / s).round().astype(int)
            m = np.zeros((H, W), bool)
            m[max(y0, 0):y1, max(x0, 0):x1] = True
            prev = m
            scores.append(float(sc[0]))
        else:
            m = prev if prev is not None else np.zeros((H, W), bool)
            scores.append(0.0)
        masks.append(m)
    first = next((i for i, x in enumerate(scores) if x > 0), None)
    if first is None:
        raise SystemExit(f"no '{text}' found in any frame")
    for i in range(first):
        masks[i] = masks[first]
    return masks, scores


def smooth_in_time(masks, radius=2):
    """Union of each mask with its neighbours (catches fast tails/paws, reduces flicker)."""
    out = []
    for i in range(len(masks)):
        lo, hi = max(0, i - radius), min(len(masks), i + radius + 1)
        out.append(np.logical_or.reduce(masks[lo:hi]))
    return out


# ---------- 3. crop + gray out ----------
def square_crop_box(masks, W, H, margin=0.25):
    """One fixed square that contains the dog in every frame (plus a margin)."""
    u = np.logical_or.reduce(masks)
    ys, xs = np.nonzero(u)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin))
    side = max(side, int(min(W, H) * 0.6))  # don't zoom in too far
    side = min(side, W, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(np.clip(cx - side / 2, 0, W - side))
    top = int(np.clip(cy - side / 2, 0, H - side))
    return (left, top, left + side, top + side)


def finish(m, box, grow, as_box):
    m = Image.fromarray(m.astype(np.uint8) * 255, "L").crop(box).resize((SIZE, SIZE), Image.NEAREST)
    if as_box:
        a = np.array(m)
        ys, xs = np.nonzero(a)
        a[:] = 0
        if len(xs):
            a[max(ys.min() - grow, 0):ys.max() + grow, max(xs.min() - grow, 0):xs.max() + grow] = 255
        return Image.fromarray(a, "L")
    return m.filter(ImageFilter.MaxFilter(2 * grow + 1)) if grow > 0 else m


def gray_out(img, mask):
    a = np.array(img).copy()
    a[np.array(mask) > 127] = GRAY
    return Image.fromarray(a)


def overlay(img, mask, color=(255, 40, 40)):
    a = np.array(img).astype(np.float32)
    m = np.array(mask) > 127
    a[m] = a[m] * 0.5 + np.array(color) * 0.5
    return Image.fromarray(a.astype(np.uint8))


# ---------- outputs ----------
def save_mp4(frames, path, fps=FPS):
    import imageio
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=16)
    for f in frames:
        w.append_data(np.array(f.convert("RGB")))
    w.close()


def side_by_side(cols, labels):
    """cols: list of frame lists (same length). Returns labelled side-by-side frames."""
    out = []
    for t in range(len(cols[0])):
        canvas = Image.new("RGB", (SIZE * len(cols), SIZE + 28), "white")
        d = ImageDraw.Draw(canvas)
        for j, c in enumerate(cols):
            canvas.paste(c[t].resize((SIZE, SIZE)), (SIZE * j, 28))
            d.text((SIZE * j + 8, 8), labels[j], fill="black")
        out.append(canvas)
    return out


def frame_sheet(cols, labels, every=8):
    ts = list(range(0, len(cols[0]), every))
    th = SIZE // 3
    sheet = Image.new("RGB", (90 + th * len(ts), th * len(cols)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (c, lab) in enumerate(zip(cols, labels)):
        d.text((6, i * th + th // 2), lab, fill="black")
        for j, t in enumerate(ts):
            sheet.paste(c[t].resize((th, th)), (90 + j * th, i * th))
    return sheet


# ---------- 4. generation ----------
def run_vace(pipe, ctrl, masks, args, seed):
    from vace_test import NEG
    return pipe(
        prompt=args.prompt, negative_prompt=NEG,
        vace_video=ctrl, vace_video_mask=[m.convert("RGB") for m in masks],
        height=SIZE, width=SIZE, num_frames=len(ctrl),
        num_inference_steps=args.steps, cfg_scale=args.cfg,
        seed=seed, tiled=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=33, help="must be 4k+1 (17, 33, 49, 81); 33 = ~2 s at 16 fps")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--prompt", default="a photo of a bengal cat", help="same prompt the LoRA was trained with")
    ap.add_argument("--lora", default="outputs/loras/bengal_dit_r32/epoch-2.safetensors")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grow", type=int, default=16)
    ap.add_argument("--time_radius", type=int, default=2, help="mask union over +-this many frames")
    ap.add_argument("--box", action="store_true", help="per-frame bounding-box masks instead of outlines")
    ap.add_argument("--detect", default="dog", help='"dog" (Mask R-CNN outline) or any object text for Grounding DINO, e.g. "a soda can."')
    ap.add_argument("--skip_base", action="store_true", help="only run the LoRA (halves the time)")
    ap.add_argument("--prep_only", action="store_true", help="stop after writing masks/previews")
    ap.add_argument("--out", default=None, help="default outputs/video/<clip name>")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    assert (args.frames - 1) % 4 == 0, "--frames must be 4k+1"

    clip = Path(args.video).stem
    out = Path(args.out or f"outputs/video/{clip}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1-3: frames, masks, crop
    full, src_fps = read_frames(args.video, args.frames, args.start)
    W, H = full[0].size
    det_dev = "cpu"  # Mask R-CNN is fast enough on CPU and avoids MPS op gaps
    raw, scores = dog_masks(full, det_dev) if args.detect == "dog" else text_masks(full, args.detect)
    sm = smooth_in_time(raw, args.time_radius)
    box = square_crop_box(sm, W, H)
    frames = [f.crop(box).resize((SIZE, SIZE), Image.BICUBIC) for f in full]
    masks = [finish(m, box, args.grow, args.box) for m in sm]
    ctrl = [gray_out(f, m) for f, m in zip(frames, masks)]
    cover = float(np.mean([np.array(m).mean() / 255 for m in masks]))
    print(f"{len(frames)} frames from {W}x{H} @ {src_fps} fps, crop {box}, "
          f"target found in {sum(s > 0 for s in scores)}/{len(scores)} frames, mask covers {cover:.0%}")

    save_mp4(frames, out / "original.mp4")
    save_mp4(ctrl, out / "masked.mp4")
    over = [overlay(f, m) for f, m in zip(frames, masks)]
    save_mp4(over, out / "mask_overlay.mp4")
    frame_sheet([frames, over, ctrl], ["original", "mask", "VACE input"]).save(out / "prep_sheet.jpg", quality=90)
    cfg = vars(args) | {"crop_box": box, "src_fps": src_fps, "det_scores": scores, "mask_cover": cover}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    if args.prep_only:
        print("prep done ->", out)
        raise SystemExit

    # 4: generate (LoRA first: it's the result we care about)
    import torch
    from vace_test import load_pipe, patch_for_mac
    from make_dataset import pick_device
    device = args.device or pick_device()
    print("device:", device)
    pipe = load_pipe(device)
    if device == "mps":
        patch_for_mac(pipe)

    times = {}
    t = time.time()
    pipe.load_lora(pipe.dit, args.lora, alpha=args.alpha)
    lora = run_vace(pipe, ctrl, masks, args, args.seed)
    times["lora_s"] = round(time.time() - t)
    save_mp4(lora, out / "lora.mp4")
    print(f"LoRA video done in {times['lora_s'] / 60:.1f} min")
    cols, labels = [frames, ctrl, lora], ["original", "VACE input (masked)", "LoRA (ours)"]

    if not args.skip_base:
        # fresh pipeline = guaranteed LoRA-free base model
        import gc
        del pipe
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        pipe = load_pipe(device)
        if device == "mps":
            patch_for_mac(pipe)
        t = time.time()
        base = run_vace(pipe, ctrl, masks, args, args.seed)
        times["base_s"] = round(time.time() - t)
        save_mp4(base, out / "base.mp4")
        print(f"base video done in {times['base_s'] / 60:.1f} min")
        cols.insert(2, base)
        labels.insert(2, "base VACE, prompt only")

    save_mp4(side_by_side(cols, labels), out / "compare.mp4")
    frame_sheet(cols, labels).save(out / "compare_sheet.jpg", quality=90)
    cfg |= times | {"total_min": round((time.time() - t0) / 60, 1)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print("done ->", out)
