"""
Run DiffSynth-Studio's Wan training script on an Apple-Silicon Mac (MPS).

Apple GPUs have no float64 / complex128, which Wan uses in two helpers
(timestep embedding and rotary position embedding). We swap in float32,
real-number versions BEFORE the model is built, then hand control to the
normal train.py with all command-line arguments passed through.

Usage (see train_mac.sh):
  python train_mac.py --dataset_base_path data/bengal ... (same args as train.py)
"""
import runpy
import sys
from pathlib import Path

import torch
import diffsynth.models.wan_video_dit as dit_mod
import diffsynth.pipelines.wan_video as pipe_mod

_orig_precompute = dit_mod.precompute_freqs_cis


def precompute_freqs_cis(dim, end=1024, theta=10000.0):
    # same table as the original, stored as real (cos, sin) pairs in float32
    return torch.view_as_real(_orig_precompute(dim, end, theta).to(torch.complex64)).float()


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


dit_mod.precompute_freqs_cis = precompute_freqs_cis
dit_mod.sinusoidal_embedding_1d = sinusoidal_embedding_1d
pipe_mod.sinusoidal_embedding_1d = sinusoidal_embedding_1d
dit_mod.rope_apply = rope_apply

train_py = Path(__file__).parent / "DiffSynth-Studio/examples/wanvideo/model_training/train.py"
sys.argv = [str(train_py)] + sys.argv[1:]
runpy.run_path(str(train_py), run_name="__main__")
