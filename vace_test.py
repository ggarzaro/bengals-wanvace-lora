"""
Run Wan2.1-VACE-1.3B on single images (1-frame "videos") on a 12 GB GPU.
Always runs the BASE model first, then (if --lora is given) the same inputs + seed
with the LoRA, and saves  input | control | base | lora  side by side.

Examples
  # Day-1 gap test, style: photo -> depth -> "ghbli style" image
  python vace_test.py style --images photos/*.jpg --prompt "ghbli style, detailed illustration"

  # Day-1 gap test, dog -> Bengal (masks come from the Oxford trimaps)
  python vace_test.py inpaint --images oxford-iiit-pet/images/beagle_1*.jpg \
      --trimaps oxford-iiit-pet/annotations/trimaps --prompt "a photo of a bengal cat"

  # After training: compare base vs LoRA
  python vace_test.py style --images photos/*.jpg --prompt "ghbli style, detailed illustration" \
      --lora models/train/style_dit_r32/epoch-3.safetensors --lora_on dit
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from make_dataset import SIZE, load_square, pet_mask, gray_out, depth_pipe, to_depth, pick_device

def patch_for_mac(pipe):
    """Apple GPUs (MPS) have no float64 / complex128. Wan uses them in two small helpers:
    the timestep embedding and the rotary position embedding (RoPE). Swap both for
    float32, real-number versions that compute the same thing."""
    import diffsynth.models.wan_video_dit as dit_mod
    import diffsynth.pipelines.wan_video as pipe_mod

    def sinusoidal_embedding_1d(dim, position):
        pos = position.to(torch.float32)
        inv = torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float32, device=position.device).div(dim // 2))
        s = torch.outer(pos, inv)
        return torch.cat([torch.cos(s), torch.sin(s)], dim=1).to(position.dtype)

    def rope_apply(x, freqs, num_heads):
        # x: (b, s, n*d) ; freqs: (s, 1, d) holding interleaved (cos, sin) pairs
        b, s, _ = x.shape
        xr = x.float().reshape(b, s, num_heads, -1, 2)
        f = freqs.float().reshape(s, 1, -1, 2)
        cos, sin = f[..., 0], f[..., 1]
        real = xr[..., 0] * cos - xr[..., 1] * sin
        imag = xr[..., 0] * sin + xr[..., 1] * cos
        return torch.stack([real, imag], dim=-1).flatten(2).to(x.dtype)

    dit_mod.sinusoidal_embedding_1d = sinusoidal_embedding_1d
    pipe_mod.sinusoidal_embedding_1d = sinusoidal_embedding_1d
    dit_mod.rope_apply = rope_apply
    # Store the rotary table as real (cos, sin) pairs instead of complex128 numbers.
    pipe.dit.freqs = tuple(torch.view_as_real(f.to(torch.complex64)).float() for f in pipe.dit.freqs)


NEG = ("overexposed, blurry details, subtitles, worst quality, low quality, JPEG artifacts, "
       "ugly, deformed, extra limbs, extra legs, fused fingers, cluttered background")


def load_pipe(device):
    mid = "Wan-AI/Wan2.1-VACE-1.3B"
    files = ["diffusion_pytorch_model*.safetensors", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth"]
    tok = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
    if device == "cuda":
        # Keep weights in CPU RAM and stream them to the GPU when needed (fits 12 GB).
        vram = dict(offload_dtype=torch.bfloat16, offload_device="cpu",
                    onload_dtype=torch.bfloat16, onload_device="cpu",
                    preparing_dtype=torch.bfloat16, preparing_device="cuda",
                    computation_dtype=torch.bfloat16, computation_device="cuda")
        return WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device="cuda",
            model_configs=[ModelConfig(model_id=mid, origin_file_pattern=f, **vram) for f in files],
                tokenizer_config=tok,
            redirect_common_files=False,  # the redirect target only exists on ModelScope, not Hugging Face
            vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 2,
        )
    # Mac (mps) or cpu: memory is unified, so just load everything on the device.
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device,
        model_configs=[ModelConfig(model_id=mid, origin_file_pattern=f) for f in files],
        tokenizer_config=tok,
        redirect_common_files=False,  # the redirect target only exists on ModelScope, not Hugging Face
    )


def build_inputs(args):
    """Return a list of (name, original, control, mask_or_None)."""
    items = []
    dp = depth_pipe() if args.mode == "style" else None
    for p in args.images:
        p = Path(p)
        img = load_square(p)
        if args.mode == "style":
            items.append((p.stem, img, to_depth(dp, img), None))
        else:
            mask = pet_mask(Path(args.trimaps) / f"{p.stem}.png", grow=args.grow, box=args.box)
            items.append((p.stem, img, gray_out(img, mask), mask))
    if dp is not None:
        del dp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return items


def generate(pipe, control, mask, args, seed):
    frames = pipe(
        prompt=args.prompt, negative_prompt=NEG,
        vace_video=[control],
        vace_video_mask=[mask.convert("RGB")] if mask is not None else None,
        height=SIZE, width=SIZE, num_frames=1,
        vace_reference_image=args.ref_img,  # None unless --reference is given
        num_inference_steps=args.steps, cfg_scale=args.cfg,
        seed=seed, tiled=True,
    )
    return frames[0]


def strip(images):
    w = sum(i.width for i in images)
    out = Image.new("RGB", (w, SIZE))
    x = 0
    for i in images:
        out.paste(i, (x, 0))
        x += i.width
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["style", "inpaint"])
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--trimaps", help="inpaint mode: Oxford-IIIT Pet annotations/trimaps folder")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--lora", help="trained LoRA .safetensors")
    ap.add_argument("--lora_on", choices=["dit", "vace"], default="dit", help="must match --lora_base_model used in training")
    ap.add_argument("--alpha", type=float, default=1.0, help="LoRA strength")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--grow", type=int, default=12)
    ap.add_argument("--box", action="store_true", help="inpaint mode: use a box mask instead of the outline")
    ap.add_argument("--reference", help="optional reference photo (e.g. a held-out Bengal) VACE should copy the look of")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (auto-detected if omitted)")
    args = ap.parse_args()

    device = args.device or pick_device()
    print("device:", device)
    out = Path(args.out)
    (out / "base").mkdir(parents=True, exist_ok=True)
    items = build_inputs(args)
    args.ref_img = load_square(args.reference) if args.reference else None
    extra = [args.ref_img] if args.ref_img is not None else []  # show the reference in the strips
    pipe = load_pipe(device)
    if device == "mps":
        patch_for_mac(pipe)

    base = {}
    for name, img, ctrl, mask in items:
        for s in args.seeds:
            base[(name, s)] = generate(pipe, ctrl, mask, args, s)
            base[(name, s)].save(out / "base" / f"{name}_s{s}.png")
            print("base", name, s)

    if args.lora:
        (out / "lora").mkdir(exist_ok=True)
        module = pipe.dit if args.lora_on == "dit" else pipe.vace
        pipe.load_lora(module, args.lora, alpha=args.alpha)
        for name, img, ctrl, mask in items:
            for s in args.seeds:
                lo = generate(pipe, ctrl, mask, args, s)
                lo.save(out / "lora" / f"{name}_s{s}.png")
                strip([img, ctrl, *extra, base[(name, s)], lo]).save(out / f"compare_{name}_s{s}.png")
                print("lora", name, s)
    else:
        for name, img, ctrl, mask in items:
            for s in args.seeds:
                strip([img, ctrl, *extra, base[(name, s)]]).save(out / f"compare_{name}_s{s}.png")
