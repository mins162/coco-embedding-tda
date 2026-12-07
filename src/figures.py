"""Step 5: figures for the report (English labels; saved to figures/)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from persim import PersistenceImager

import tda_utils as T
from analysis import load, scaled
from config import FIGURES, RESULTS
from ph_cache import diagrams

C_IMG, C_TXT, C_ALN = "#2f6db5", "#d9822b", "#3a9a5b"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def main():
    df, img, txt = load()
    m = np.flatnonzero(df.main_sample.values)
    dI, dT = scaled(img[m]), scaled(txt[m, 0])
    gI, gT = diagrams(dI, "main_img"), diagrams(dT, "main_txt0")
    res = json.loads((RESULTS / "analysis_main.json").read_text())

    # ---- Fig 1: persistence diagrams
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    hi = max(T.finite(gI[0])[:, 1].max(), T.finite(gT[0])[:, 1].max(), gI[1][:, 1].max(), gT[1][:, 1].max()) * 1.05
    for ax, g, title in ((axes[0], gI, "Image (ResNet-50)"), (axes[1], gT, "Caption (MiniLM)")):
        h0 = T.finite(g[0])
        ax.scatter(h0[:, 0], h0[:, 1], s=8, c="#555", label=f"$H_0$ ({len(h0)})", alpha=.7)
        ax.scatter(g[1][:, 0], g[1][:, 1], s=8, c="#c0392b", label=f"$H_1$ ({len(g[1])})", alpha=.7)
        ax.plot([0, hi], [0, hi], "k--", lw=.7)
        ax.set(xlim=(0, hi), ylim=(0, hi), xlabel="birth (median-scaled)", ylabel="death", title=title)
        ax.legend(loc="lower right")
    save(fig, "fig1_persistence_diagrams.png")

    # ---- Fig 2: barcodes
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    for col, g, c, title in ((0, gI, C_IMG, "Image"), (1, gT, C_TXT, "Caption")):
        h0 = np.sort(T.finite(g[0])[:, 1])[::-1]
        axes[0, col].hlines(np.arange(len(h0)), 0, h0, color=c, lw=.6)
        axes[0, col].set(title=f"{title}: $H_0$ barcode", xlabel="scale", yticks=[], xlim=(0, hi))
        h1 = g[1][np.argsort(g[1][:, 0])]
        axes[1, col].hlines(np.arange(len(h1)), h1[:, 0], h1[:, 1], color=c, lw=.8)
        axes[1, col].set(title=f"{title}: $H_1$ barcode ({len(h1)} bars)", xlabel="scale", yticks=[], xlim=(0, hi))
    save(fig, "fig2_barcodes.png")

    # ---- Fig 3: Betti curves (vectorisation 1)
    grid = np.linspace(0, hi, 400)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for k, ax in enumerate(axes):
        for s in range(8):
            for kind, c in (("img", C_IMG), ("txt0", C_TXT)):
                f = list((RESULTS / "diagrams").glob(f"sub{s}_{kind}_*.npz"))
                if f:
                    z = np.load(f[0])
                    ax.plot(grid, T.betti_curve(z[f"h{k}"], grid), color=c, lw=.5, alpha=.35)
        for j in range(1, 5):
            f = list((RESULTS / "diagrams").glob(f"main_txt{j}_*.npz"))
            if f:
                ax.plot(grid, T.betti_curve(np.load(f[0])[f"h{k}"], grid), color=C_TXT, lw=.5, ls=":", alpha=.6)
        ax.plot(grid, T.betti_curve(gI[k], grid), color=C_IMG, lw=2, label="image")
        ax.plot(grid, T.betti_curve(gT[k], grid), color=C_TXT, lw=2, label="caption")
        ax.set(xlabel="scale r (median-scaled)", ylabel=f"$\\beta_{k}(r)$", title=f"Betti curve $\\beta_{k}$")
        if k == 0:
            ax.set_yscale("log")
        ax.legend()
    save(fig, "fig3_betti_curves.png")

    # ---- Fig 4: pairing-aware measures vs permutation null
    null = pd.read_csv(RESULTS / "permutation_null.csv")
    obs = res["pairing"]
    keys = [("knn_overlap@10", "10-NN overlap"), ("cophenetic_spearman", "single-linkage (H$_0$) merge-height corr."),
            ("H0_cross_discrepancy", "H$_0$ cross-discrepancy $D_0$ (lower = more similar)"),
            ("RTD", "RTD (lower = more similar)")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, (k, lab) in zip(axes, keys):
        v = null[k].dropna()
        ax.hist(v, bins=20, color="#999", label=f"shuffled pairs (n={len(v)})")
        ax.axvline(obs[k], color="#c0392b", lw=2, label="true pairs")
        ax.set_title(lab, fontsize=8); ax.set_yticks([])
    axes[0].legend(fontsize=7)
    save(fig, "fig4_pairing_vs_null.png")

    # ---- Fig 5: reference variability of diagram distances
    sub = pd.read_csv(RESULTS / "subsets.csv")
    cap = pd.read_csv(RESULTS / "caption_swap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, h in zip(axes, ("H0", "H1")):
        groups = {
            "image vs caption\n(main)": [res["diagram_distance_image_vs_text"][f"{h}_wasserstein"]],
            "image vs caption\n(other subsets)": sub[f"img_vs_txt_{h}_wasserstein"].values,
            "image vs caption\n(captions 1-4)": cap[[c for c in cap.columns if c.startswith("img_vs_txt") and c.endswith(f"{h}_wasserstein")]].values.ravel(),
            "caption 0 vs 1-4\n(same images)": cap[[c for c in cap.columns if c.startswith("txt0_vs_txt") and c.endswith(f"{h}_wasserstein")]].values.ravel(),
            "image vs image\n(subsets)": sub[f"imgmain_vs_img_{h}_wasserstein"].values,
            "caption vs caption\n(subsets)": sub[f"txtmain_vs_txt_{h}_wasserstein"].values,
        }
        for i, (lab, v) in enumerate(groups.items()):
            ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=14,
                       color=C_IMG if "image vs caption" in lab else "#777")
        ax.set_xticks(range(len(groups)), [k.replace("\n", " ") for k in groups.keys()], fontsize=7, rotation=30, ha="right")
        ax.set(title=f"{h} Wasserstein distance between diagrams", ylabel="distance")
    save(fig, "fig5_diagram_distance_references.png")

    # ---- Fig 6: distance distributions (assumption check)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    for c, d, lab in ((C_IMG, T.distance_matrix(img[m]), "image"), (C_TXT, T.distance_matrix(txt[m, 0]), "caption")):
        axes[0].hist(T.offdiag(d), bins=80, color=c, alpha=.6, density=True, label=lab)
        axes[1].hist(T.offdiag(T.median_scale(d)), bins=80, color=c, alpha=.6, density=True, label=lab)
    axes[0].set(title="raw chordal distance", xlabel="$\\|x-y\\|$")
    axes[1].set(title="median-scaled distance (used for Rips)", xlabel="$\\|x-y\\|$ / median")
    axes[0].legend()
    save(fig, "fig6_distance_distributions.png")

    # ---- Fig 7: H1 persistence images (vectorisation 2)
    # Gaussian kernel with std 0.005 on a 0.0025 grid; the persim default (sigma = 1) is far larger
    # than the whole diagram here (persistence < 0.15) and would blur everything into one blob.
    pim = PersistenceImager(pixel_size=0.0025, birth_range=(0.5, 1.0), pers_range=(0.0, 0.16),
                            kernel_params={"sigma": [[0.005 ** 2, 0.0], [0.0, 0.005 ** 2]]})
    ims = pim.transform([gI[1], gT[1]], skew=True)
    ext = (0.5, 1.0, 0.0, 0.16)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    vmax = max(i.max() for i in ims)
    for ax, im, t in zip(axes, ims, ("image $H_1$", "caption $H_1$")):
        h = ax.imshow(im.T, origin="lower", cmap="magma", vmax=vmax, aspect="auto", extent=ext)
        ax.set(title=f"persistence image: {t}", xlabel="birth", ylabel="persistence (death - birth)")
    diff = ims[0] - ims[1]
    lim = np.abs(diff).max()
    axes[2].imshow(diff.T, origin="lower", cmap="coolwarm", aspect="auto", vmin=-lim, vmax=lim, extent=ext)
    axes[2].set(title="difference (image - caption)\nblue = more caption mass", xlabel="birth")
    (RESULTS / "persistence_image_l2.json").write_text(json.dumps(
        {"l2_image_vs_caption": float(np.linalg.norm(diff)), "mass_image": float(ims[0].sum()),
         "mass_caption": float(ims[1].sum())}, indent=2))
    save(fig, "fig7_persistence_images.png")

    # ---- Fig 8: alignment
    f = RESULTS / "alignment.csv"
    if f.exists():
        al = pd.read_csv(f)
        s0 = al[(al.seed == 0) & al.checkpoint.str.startswith("epoch_")].sort_values("epoch")
        fin = al[al.checkpoint == "best_val"]
        rnd = al[(al.checkpoint == "epoch_0")]
        panels = [("i2t_R@1", "image→text R@1", None),
                  ("img_vs_txt_knn_overlap@10", "10-NN overlap", obs["knn_overlap@10"]),
                  ("img_vs_txt_cophenetic_spearman", "H$_0$ merge-height corr.", obs["cophenetic_spearman"]),
                  ("img_vs_txt_H0_cross_discrepancy", "H$_0$ cross-discrepancy $D_0$", obs["H0_cross_discrepancy"]),
                  ("img_vs_txt_H0_wasserstein", "H$_0$ Wasserstein", res["diagram_distance_image_vs_text"]["H0_wasserstein"]),
                  ("img_vs_txt_H1_wasserstein", "H$_1$ Wasserstein", res["diagram_distance_image_vs_text"]["H1_wasserstein"])]
        fig, axes = plt.subplots(2, 3, figsize=(9, 5))
        for ax, (k, lab, frozen) in zip(axes.ravel(), panels):
            x = s0.epoch.values
            ax.plot(x, s0[k], "o-", color=C_ALN, label="checkpoints (seed 0)")
            ax.scatter(fin.epoch, fin[k], color="#c0392b", marker="*", s=60, zorder=3,
                       label="best-val model (3 seeds)")
            ax.scatter(rnd.epoch, rnd[k], color="#999", marker="x", s=25, zorder=3,
                       label="random heads (3 seeds)")
            if frozen is not None:
                ax.axhline(frozen, color="#555", ls="--", lw=1, label="frozen encoders")
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(-0.3, 50)
            ax.set_xticks([0, 1, 3, 10, 40], ["0", "1", "3", "10", "40"])
            ax.set(title=lab, xlabel="training epoch (0 = random heads)")
        axes[0, 1].legend(fontsize=7)
        save(fig, "fig8_alignment.png")

        z = np.load(RESULTS / "aligned_main_seed0.npz")
        gIa = diagrams(scaled(z["img"].astype(np.float64)), "align_s0_epbest_img")
        gTa = diagrams(scaled(z["txt"].astype(np.float64)), "align_s0_epbest_txt")
        hi2 = max(hi, T.finite(gIa[0])[:, 1].max(), T.finite(gTa[0])[:, 1].max()) * 1.02
        grid2 = np.linspace(0, hi2, 400)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        for k, ax in enumerate(axes):
            ax.plot(grid2, T.betti_curve(gI[k], grid2), color=C_IMG, lw=1, ls="--", label="image (frozen)")
            ax.plot(grid2, T.betti_curve(gT[k], grid2), color=C_TXT, lw=1, ls="--", label="caption (frozen)")
            ax.plot(grid2, T.betti_curve(gIa[k], grid2), color=C_IMG, lw=2, label="image (aligned)")
            ax.plot(grid2, T.betti_curve(gTa[k], grid2), color=C_TXT, lw=2, label="caption (aligned)")
            ax.set(xlabel="scale r (median-scaled)", ylabel=f"$\\beta_{k}(r)$", title=f"$\\beta_{k}$ before / after alignment")
            if k == 0:
                ax.set_yscale("log")
        axes[1].legend(fontsize=7)
        save(fig, "fig9_betti_before_after_alignment.png")


if __name__ == "__main__":
    main()
