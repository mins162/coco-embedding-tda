"""Presentation versions of the key figures: large type, slide background, fewer panels."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tda_utils as T
from analysis import load, scaled
from config import FIGURES, RESULTS
from ph_cache import diagrams

BG, INK, MUTED = "#F7F5EF", "#14213D", "#5B6475"
C_IMG, C_TXT, C_ALN = "#2F6DB5", "#D9822B", "#3A9A5B"
OUT = FIGURES / "slides"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17, "legend.fontsize": 15,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED,
                     "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def main():
    df, img, txt = load()
    m = np.flatnonzero(df.main_sample.values)
    gI = diagrams(scaled(img[m]), "main_img")
    gT = diagrams(scaled(txt[m, 0]), "main_txt0")

    # persistence diagrams
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    hi = 1.0
    for ax, g, title, c in ((axes[0], gI, "Image (ResNet-50)", C_IMG), (axes[1], gT, "Caption (MiniLM)", C_TXT)):
        h0 = T.finite(g[0])
        ax.scatter(h0[:, 0], h0[:, 1], s=18, c="#8A8F99", label=f"$H_0$  {len(h0)} bars", alpha=.8)
        ax.scatter(g[1][:, 0], g[1][:, 1], s=18, c=c, label=f"$H_1$  {len(g[1])} bars", alpha=.8)
        ax.plot([0, hi], [0, hi], "--", color=MUTED, lw=1)
        ax.set(xlim=(0, hi), ylim=(0, hi), xlabel="birth", ylabel="death", title=title)
        ax.legend(loc="lower right", frameon=False)
    save(fig, "s_diagrams.png")

    # Betti curves
    grid = np.linspace(0, 1.0, 400)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for k, ax in enumerate(axes):
        ax.plot(grid, T.betti_curve(gI[k], grid), color=C_IMG, lw=3.5, label="image")
        ax.plot(grid, T.betti_curve(gT[k], grid), color=C_TXT, lw=3.5, label="caption")
        ax.set(xlabel="scale r", title=["$\\beta_0(r)$: number of components", "$\\beta_1(r)$: number of cycles"][k])
        if k == 0:
            ax.set_yscale("log")
        ax.legend(frameon=False)
    save(fig, "s_betti.png")

    # alignment trajectory (seed 0) with frozen and CLIP references
    al = pd.read_csv(RESULTS / "alignment.csv")
    res = json.loads((RESULTS / "analysis_main.json").read_text())
    cmp_ = json.loads((RESULTS / "model_comparison.json").read_text())
    s0 = al[(al.seed == 0) & al.checkpoint.str.startswith("epoch_")].sort_values("epoch")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    panels = [("i2t_R@1", "pair retrieval R@1 (of 500)", None, cmp_["retrieval_clip_main"]["i2t_R@1"]),
              ("img_vs_txt_knn_overlap@10", "shared 10-NN neighbours", res["pairing"]["knn_overlap@10"], cmp_["pairs"]["Ci-Ct"]["knn_overlap@10"]),
              ("img_vs_txt_H1_wasserstein", "$H_1$ diagram distance", res["diagram_distance_image_vs_text"]["H1_wasserstein"], cmp_["pairs"]["Ci-Ct"]["W_H1_wasserstein"])]
    for ax, (k, lab, frozen, clip) in zip(axes, panels):
        ax.plot(s0.epoch, s0[k], "o-", color=C_ALN, lw=3, ms=9, label="our InfoNCE heads")
        if frozen is not None:
            ax.axhline(frozen, color=MUTED, ls="--", lw=2, label="before alignment")
        ax.axhline(clip, color="#8E44AD", ls=":", lw=2.5, label="CLIP")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.3, 50)
        ax.set_xticks([0, 1, 3, 10, 40], ["0", "1", "3", "10", "40"])
        ax.set(title=lab, xlabel="training epoch")
    axes[1].legend(frameon=False, fontsize=14)
    save(fig, "s_alignment.png")


if __name__ == "__main__":
    main()
