#!/usr/bin/env python3
"""
LoRA weight-delta analysis for the Wan2.1-VACE-1.3B Bengal/Coke LoRAs.

A LoRA adds  dW = scale * B @ A  to each frozen weight W (B: m x r, A: r x n).
DiffSynth sets lora_alpha = rank, so scale = alpha / r = 1.

Everything is computed from the small factors (never the full m x n matrix):
  * ||dW||_F^2      = sum((B^T B) * (A A^T))
  * <dW1, dW2>_F    = sum((B1^T B2) * (A1 A2^T))
  * singular values: B = Q1 R1, A^T = Q2 R2  ->  dW = Q1 (R1 R2^T) Q2^T,
                     so svd(dW) = svd of the tiny r x r matrix R1 R2^T.

Needs only numpy + matplotlib (no torch). Run from the project root:
    python3 lora_delta_analysis.py                # everything, incl. base-weight norms
    python3 lora_delta_analysis.py --no-base      # skip reading the 7 GB base model

Outputs go to outputs/lora_delta/.
"""
import argparse, csv, json, os, struct, sys, time
from collections import OrderedDict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODULES = ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
           "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
           "ffn.0", "ffn.2"]
GROUPS = OrderedDict([("self-attention", MODULES[0:4]),
                      ("cross-attention (text)", MODULES[4:8]),
                      ("FFN", MODULES[8:10])])
N_BLOCKS = 30
L = "outputs/loras"

# label -> list of checkpoints, one per epoch (missing files are skipped)
RUNS = OrderedDict([
    ("r32 · 180 imgs (main)", [f"{L}/bengal_dit_r32/epoch-{e}.safetensors" for e in range(3)]),
    ("r8 · 180 imgs",         [f"{L}/bengal_dit_r8/epoch-{e}.safetensors" for e in range(3)]),
    ("r32 · 180 · 6 epochs",  [f"{L}/bengal_dit_r32_6ep/epoch-{e}.safetensors" for e in range(6)]),
    ("r32 · 308 imgs",        [f"{L}/bengal_dit_r32_plus/epoch-{e}.safetensors" for e in range(3)]),
    ("r32 · +40 selected",    [f"{L}/bengal_dit_r32_sel40/epoch-{e}.safetensors" for e in range(3)]),
    ("r32 · +80 selected",    [f"{L}/bengal_dit_r32_sel80/epoch-{e}.safetensors" for e in range(3)]),
    ("Coke cans r32",         [f"{L}/coke_dit_r32/epoch-{e}.safetensors" for e in range(3)]),
])
MAIN, R8, SIXEP = "r32 · 180 imgs (main)", "r8 · 180 imgs", "r32 · 180 · 6 epochs"
BASE_PATH = "models/Wan-AI/Wan2.1-VACE-1.3B/diffusion_pytorch_model.safetensors"
EVAL_CSV = "outputs/eval/main/summary.csv"
# eval variant name -> (run label, epoch index) for the CLIP overlay
EVAL_EPOCHS = {"lora_r32_180_epoch0": (MAIN, 0), "lora_r32_180_epoch1": (MAIN, 1),
               "lora_r32_180": (MAIN, 2), "lora_r8_180": (R8, 2),
               "lora_r32_180_6ep_epoch3": (SIXEP, 3), "lora_r32_180_6ep_epoch4": (SIXEP, 4),
               "lora_r32_180_6ep_epoch5": (SIXEP, 5)}

C = {"main": "#2a6fdb", "r8": "#e07b39", "six": "#5aa469", "grey": "#888888",
     "self-attention": "#2a6fdb", "cross-attention (text)": "#d1495b", "FFN": "#5aa469"}


# --------------------------------------------------------------------------- io
def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return h, 8 + n


def load_tensors(path, keys=None):
    """Minimal safetensors reader (BF16/F16/F32) -> float64 numpy arrays."""
    h, off = read_header(path)
    out = {}
    with open(path, "rb") as f:
        for k, info in h.items():
            if k == "__metadata__" or (keys is not None and k not in keys):
                continue
            b, e = info["data_offsets"]
            f.seek(off + b)
            raw = f.read(e - b)
            dt = info["dtype"]
            if dt == "BF16":
                a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                a = np.frombuffer(raw, np.float16)
            elif dt == "F32":
                a = np.frombuffer(raw, np.float32)
            else:
                raise ValueError(f"unsupported dtype {dt} in {k}")
            out[k] = a.reshape(info["shape"]).astype(np.float64)
    return out


def layer_names():
    return [f"blocks.{b}.{m}" for b in range(N_BLOCKS) for m in MODULES]


def load_lora(path):
    t = load_tensors(path)
    lora = {}
    for name in layer_names():
        A = t.get(f"{name}.lora_A.default.weight")
        B = t.get(f"{name}.lora_B.default.weight")
        if A is None or B is None:
            continue
        lora[name] = (B, A)  # dW = B @ A  (scale = alpha / r = 1)
    if not lora:
        raise RuntimeError(f"no LoRA pairs found in {path}; key names differ?")
    return lora


def base_norms(cache_path, no_base):
    if os.path.exists(cache_path):
        return json.load(open(cache_path))
    if no_base or not os.path.exists(BASE_PATH):
        return None
    print(f"reading base-weight norms from {BASE_PATH} (one-off, cached) ...", flush=True)
    h, off = read_header(BASE_PATH)
    norms = {}
    mm = np.memmap(BASE_PATH, dtype=np.uint8, mode="r")
    t0 = time.time()
    for i, name in enumerate(layer_names()):
        info = h[f"{name}.weight"]
        assert info["dtype"] == "F32"
        b, e = info["data_offsets"]
        w = np.frombuffer(mm[off + b: off + e], dtype=np.float32)
        norms[name] = float(np.sqrt(np.dot(w.astype(np.float64), w.astype(np.float64))))
        if i % 30 == 29:
            print(f"  block {i // 10 + 1}/{N_BLOCKS}  {time.time() - t0:.0f}s", flush=True)
    json.dump(norms, open(cache_path, "w"), indent=0)
    return norms


# ---------------------------------------------------------------------- algebra
def fro2(B, A):
    return float(np.sum((B.T @ B) * (A @ A.T)))


def inner(B1, A1, B2, A2):
    return float(np.sum((B1.T @ B2) * (A1 @ A2.T)))


def svd_lowrank(B, A):
    Q1, R1 = np.linalg.qr(B)
    Q2, R2 = np.linalg.qr(A.T)
    U, s, _ = np.linalg.svd(R1 @ R2.T)
    return s, Q1 @ U  # singular values, left singular vectors (output space)


def subspace_overlap(U1, U2, k):
    """Mean squared cosine of principal angles between top-k output subspaces (1 = same, ~k/m = random)."""
    return float(np.linalg.norm(U1[:, :k].T @ U2[:, :k]) ** 2 / k)


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project root (contains outputs/ and models/)")
    ap.add_argument("--no-base", action="store_true", help="skip base-weight norms (relative change)")
    args = ap.parse_args()
    os.chdir(args.root)
    out = "outputs/lora_delta"
    os.makedirs(out, exist_ok=True)

    W = base_norms(f"{out}/base_weight_norms.json", args.no_base)
    rel_label = "‖ΔW‖ / ‖W‖" if W else "‖ΔW‖_F"

    # ---- per-epoch norms for every run (cheap; only the factors are touched)
    runs = OrderedDict()
    for label, paths in RUNS.items():
        paths = [p for p in paths if os.path.exists(p)]
        if paths:
            runs[label] = paths
    print("runs found:", {k: len(v) for k, v in runs.items()})

    def total_rel(lora):
        d2 = sum(fro2(B, A) for B, A in lora.values())
        if W:
            return float(np.sqrt(d2 / sum(W[n] ** 2 for n in lora)))
        return float(np.sqrt(d2))

    finals, epoch_norm, epoch_cos_to_final = OrderedDict(), OrderedDict(), OrderedDict()
    for label, paths in runs.items():
        loras = [load_lora(p) for p in paths]
        finals[label] = loras[-1] if label != SIXEP else loras[-1]
        epoch_norm[label] = [total_rel(l) for l in loras]
        fin = loras[-1]
        f2 = sum(fro2(*fin[n]) for n in fin)
        cs = []
        for l in loras:
            ip = sum(inner(*l[n], *fin[n]) for n in fin)
            cs.append(ip / np.sqrt(f2 * sum(fro2(*l[n]) for n in fin)))
        epoch_cos_to_final[label] = cs
        print(f"  {label:24s} norm by epoch: " + ", ".join(f"{x:.4f}" for x in epoch_norm[label]))
    # the main comparison point for the 6-epoch run is the same epoch as the main model
    main_lora = finals[MAIN]
    names = list(main_lora.keys())

    # ---- per-layer stats for the main model and r8
    rows = []
    spectra = {}
    for tag, lora in [("r32", main_lora), ("r8", finals.get(R8))]:
        if lora is None:
            continue
        S = []
        for n in names:
            B, A = lora[n]
            s, U = svd_lowrank(B, A)
            e = s ** 2 / np.sum(s ** 2)
            S.append(np.cumsum(e))
            p = e[e > 0]
            rows.append({"lora": tag, "layer": n, "block": int(n.split(".")[1]),
                         "module": ".".join(n.split(".")[2:]),
                         "dW_fro": float(np.sqrt(fro2(B, A))),
                         "W_fro": W[n] if W else "",
                         "rel": float(np.sqrt(fro2(B, A)) / W[n]) if W else "",
                         "sigma1": float(s[0]),
                         "energy_top1": float(e[:1].sum()), "energy_top4": float(e[:4].sum()),
                         "energy_top8": float(e[:8].sum()), "energy_top16": float(e[:16].sum()),
                         "eff_rank": float(np.exp(-np.sum(p * np.log(p))))})
        spectra[tag] = np.array(S)

    # r8 vs r32: cosine and top-8 subspace overlap, per layer
    r8_vs_r32 = []
    if R8 in finals:
        r8 = finals[R8]
        for n in names:
            B1, A1 = main_lora[n]
            B2, A2 = r8[n]
            cos = inner(B1, A1, B2, A2) / np.sqrt(fro2(B1, A1) * fro2(B2, A2))
            _, U1 = svd_lowrank(B1, A1)
            _, U2 = svd_lowrank(B2, A2)
            k = min(8, U2.shape[1])
            r8_vs_r32.append({"layer": n, "block": int(n.split(".")[1]),
                              "module": ".".join(n.split(".")[2:]),
                              "cosine": cos, "overlap_top8": subspace_overlap(U1, U2, k),
                              "random_overlap": k / U1.shape[0]})

    # whole-model cosine similarity between final checkpoints of all runs
    labels = list(finals.keys())
    nrm = {l: sum(fro2(*finals[l][n]) for n in names) for l in labels}
    sim = np.zeros((len(labels), len(labels)))
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if j < i:
                sim[i, j] = sim[j, i]
                continue
            ip = sum(inner(*finals[a][n], *finals[b][n]) for n in names)
            sim[i, j] = ip / np.sqrt(nrm[a] * nrm[b])

    # ---------------------------------------------------------------- write data
    with open(f"{out}/per_layer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    if r8_vs_r32:
        with open(f"{out}/r8_vs_r32_per_layer.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r8_vs_r32[0].keys()))
            w.writeheader(); w.writerows(r8_vs_r32)

    main_rows = [r for r in rows if r["lora"] == "r32"]
    key = "rel" if W else "dW_fro"
    grid = np.zeros((N_BLOCKS, len(MODULES)))
    for r in main_rows:
        grid[r["block"], MODULES.index(r["module"])] = r[key]
    by_module = {m: float(np.sqrt(np.mean(grid[:, i] ** 2))) for i, m in enumerate(MODULES)}
    by_group = {g: float(np.sqrt(np.mean(grid[:, [MODULES.index(m) for m in ms]] ** 2)))
                for g, ms in GROUPS.items()}
    third = N_BLOCKS // 3
    by_depth = {"blocks 0-9": float(np.sqrt(np.mean(grid[:third] ** 2))),
                "blocks 10-19": float(np.sqrt(np.mean(grid[third:2 * third] ** 2))),
                "blocks 20-29": float(np.sqrt(np.mean(grid[2 * third:] ** 2)))}
    top_layers = sorted(main_rows, key=lambda r: -r[key])[:10]

    e8 = spectra["r32"][:, 7]
    summary = {
        "metric": "relative change ||dW||_F / ||W||_F" if W else "absolute ||dW||_F (no base norms)",
        "total_change_by_run_final_epoch": {l: v[-1] for l, v in epoch_norm.items()},
        "total_change_by_epoch": epoch_norm,
        "cosine_of_each_epoch_to_that_runs_last_epoch": epoch_cos_to_final,
        "main_by_group_rms": by_group, "main_by_module_rms": by_module, "main_by_depth_rms": by_depth,
        "main_top10_layers": [(r["layer"], r[key]) for r in top_layers],
        "r32_spectrum": {
            "median_energy_top1": float(np.median(spectra["r32"][:, 0])),
            "median_energy_top4": float(np.median(spectra["r32"][:, 3])),
            "median_energy_top8": float(np.median(e8)),
            "median_energy_top16": float(np.median(spectra["r32"][:, 15])),
            "frac_layers_top8_ge_90pct": float(np.mean(e8 >= 0.9)),
            "median_effective_rank": float(np.median([r["eff_rank"] for r in main_rows])),
        },
        "r8_vs_r32": ({"whole_model_cosine": float(sim[labels.index(MAIN), labels.index(R8)]),
                       "median_layer_cosine": float(np.median([r["cosine"] for r in r8_vs_r32])),
                       "median_top8_subspace_overlap": float(np.median([r["overlap_top8"] for r in r8_vs_r32])),
                       "random_baseline_overlap": float(np.median([r["random_overlap"] for r in r8_vs_r32]))}
                      if r8_vs_r32 else None),
        "cosine_similarity_matrix": {"labels": labels, "matrix": sim.round(4).tolist()},
    }
    if "r8" in spectra:
        summary["r8_spectrum"] = {"median_effective_rank":
                                  float(np.median([r["eff_rank"] for r in rows if r["lora"] == "r8"]))}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)

    # ------------------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})

    # fig 1: where did the model change? heatmap block x module
    fig, ax = plt.subplots(figsize=(7.2, 7))
    im = ax.imshow(grid, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(MODULES)))
    ax.set_xticklabels([m.replace("self_attn", "self").replace("cross_attn", "cross") for m in MODULES],
                       rotation=45, ha="right")
    ax.set_ylabel("DiT block (0 = input side)")
    ax.set_title(f"Where the LoRA changed the model\n{rel_label}, rank 32, epoch 2 (main model)")
    fig.colorbar(im, ax=ax, label=rel_label, shrink=0.8)
    for x in (3.5, 7.5):
        ax.axvline(x, color="white", lw=1.5)
    fig.savefig(f"{out}/fig1_where_heatmap.png"); plt.close(fig)

    # fig 2: depth profile per module group
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for g, ms in GROUPS.items():
        idx = [MODULES.index(m) for m in ms]
        ax.plot(range(N_BLOCKS), np.sqrt(np.mean(grid[:, idx] ** 2, axis=1)), "-o", ms=3,
                color=C[g], label=g)
    ax.set_xlabel("DiT block"); ax.set_ylabel(rel_label)
    ax.set_title("Change by depth and module type (r32, epoch 2)")
    ax.legend(frameon=False)
    fig.savefig(f"{out}/fig2_depth_profile.png"); plt.close(fig)

    # fig 3: singular-value energy (why r8 ~ r32)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    S = spectra["r32"]
    k = np.arange(1, S.shape[1] + 1)
    ax.fill_between(k, np.percentile(S, 10, 0), np.percentile(S, 90, 0), color=C["main"], alpha=0.18,
                    label="r32: 10–90% of layers")
    ax.plot(k, np.median(S, 0), color=C["main"], lw=2, label="r32: median layer")
    if "r8" in spectra:
        k8 = np.arange(1, spectra["r8"].shape[1] + 1)
        ax.plot(k8, np.median(spectra["r8"], 0), color=C["r8"], lw=2, ls="--", label="r8: median layer")
    ax.axvline(8, color=C["grey"], ls=":", lw=1)
    ax.text(8.4, 0.05, "rank 8", color=C["grey"])
    ax.set_xlabel("number of singular directions k"); ax.set_ylabel("fraction of ‖ΔW‖² captured")
    ax.set_ylim(0, 1.02); ax.set_xlim(1, S.shape[1])
    ax.set_title(f"How low-rank is the learned change?  median top-8 energy = {np.median(e8):.0%}")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(f"{out}/fig3_spectrum.png"); plt.close(fig)

    # fig 4: r8 vs r32 agreement per module group
    if r8_vs_r32:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        for g, ms in GROUPS.items():
            rr = [r for r in r8_vs_r32 if r["module"] in ms]
            blocks = sorted(set(r["block"] for r in rr))
            for ax, field in zip(axs, ["cosine", "overlap_top8"]):
                y = [np.mean([r[field] for r in rr if r["block"] == b]) for b in blocks]
                ax.plot(blocks, y, "-o", ms=3, color=C[g], label=g)
        axs[1].axhline(r8_vs_r32[0]["random_overlap"], color=C["grey"], ls=":", lw=1)
        axs[1].text(0, r8_vs_r32[0]["random_overlap"] + 0.02, "random subspaces", color=C["grey"], fontsize=9)
        axs[0].set_title("cos(ΔW_r8, ΔW_r32) per layer"); axs[0].set_xlabel("DiT block")
        axs[1].set_title("overlap of top-8 output directions"); axs[1].set_xlabel("DiT block")
        axs[0].legend(frameon=False, fontsize=9)
        for ax in axs:
            ax.set_ylim(0, 1)
        fig.suptitle("Do rank 8 and rank 32 learn the same change?", y=1.02)
        fig.savefig(f"{out}/fig4_r8_vs_r32.png"); plt.close(fig)

    # fig 5: delta growth per epoch beside CLIP
    clip = {}
    if os.path.exists(EVAL_CSV):
        for r in csv.DictReader(open(EVAL_CSV)):
            if r["variant"] in EVAL_EPOCHS:
                clip[EVAL_EPOCHS[r["variant"]]] = float(r["clip_bengal_mean"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for lab, col, mk in [(MAIN, C["main"], "o"), (SIXEP, C["six"], "s"), (R8, C["r8"], "^")]:
        if lab in epoch_norm:
            e = np.arange(1, len(epoch_norm[lab]) + 1)
            axs[0].plot(e, epoch_norm[lab], "-" + mk, color=col, label=lab)
            pts = sorted((ep + 1, v) for (l, ep), v in clip.items() if l == lab)
            if pts:
                axs[1].plot(*zip(*pts), "-" + mk, color=col, label=lab)
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel(rel_label + " (whole model)")
    axs[0].set_title("Size of the learned change")
    axs[1].set_xlabel("epoch"); axs[1].set_ylabel("CLIP Bengal score (test, default prompt)")
    axs[1].set_title("Output quality")
    for ax in axs:
        ax.legend(frameon=False, fontsize=9); ax.set_xticks(range(1, 7))
    fig.savefig(f"{out}/fig5_epochs_vs_clip.png"); plt.close(fig)

    # fig 6: cosine similarity between runs
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right"); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(sim[i, j]) > 0.6 else "black")
    ax.set_title("Cosine similarity of whole-model ΔW (last epoch of each run)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(f"{out}/fig6_run_similarity.png"); plt.close(fig)

    # ----------------------------------------------------------------- printout
    print("\n=== summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "cosine_similarity_matrix"}, indent=2))
    print("\nwrote", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
