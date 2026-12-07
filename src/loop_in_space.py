"""Draw an H1 loop inside the real embedding space.

The 500 caption (or image) embeddings are projected onto the plane spanned by the top-2
principal components *of the loop's own scenes* (centred on the loop).  That plane is the one
in which the loop is most visible; all other points are projected onto the same plane, and the
points nearest to the loop's centre in the full space are drawn darker.  Edges carry the
concepts shared by the two neighbouring scenes (same rule as missing_combos.py).

Output: figures/fig15_loop_in_space_{space}_{rank}.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis import load
from config import DATA, FIGURES, RESULTS
from holes import nrm
from loops import thumb
from missing_combos import Concepts

LOOPS = [("M", 2), ("R", 1), ("Ct", 1)]
NAMES = {"R": "ResNet-50 image space", "M": "MiniLM caption space", "Ci": "CLIP image space",
         "Ct": "CLIP caption space"}
ACCENT = {"R": "#2F6DB5", "M": "#D9822B", "Ci": "#2F6DB5", "Ct": "#D9822B"}
CLOSE = "#d1495b"
INK = "#1f1f1f"


def main():
    df, img, txt = load()
    m = np.flatnonzero(df.main_sample.values)
    z = np.load(DATA / "embeddings_clip.npz")
    first = {"R": img, "M": txt[:, 0], "Ci": z["img"], "Ct": z["txt"][:, 0]}
    C = Concepts(df[[f"caption_{i}" for i in range(5)]].fillna("").values)
    loops = json.loads((RESULTS / "loops.json").read_text())
    pos = {iid: i for i, iid in enumerate(df.image_id)}
    in_sample = {g: s for s, g in enumerate(m)}

    for space, rank in LOOPS:
        lp = next(l for l in loops if l["space"] == space and l["rank"] == rank)
        gidx = [pos[n["image_id"]] for n in lp["nodes"]]
        sidx = np.array([in_sample[g] for g in gidx])
        x = nrm(first[space].astype(np.float64))[m]
        L = x[sidx]
        cen = L.mean(0)
        _, _, vt = np.linalg.svd(L - cen, full_matrices=False)
        P = (x - cen) @ vt[:2].T
        PL = P[sidx]
        # orient so the first scene is at the top and the loop runs clockwise
        a0 = np.arctan2(PL[0, 1], PL[0, 0])
        R = np.array([[np.cos(np.pi / 2 - a0), -np.sin(np.pi / 2 - a0)], [np.sin(np.pi / 2 - a0), np.cos(np.pi / 2 - a0)]])
        P, PL = P @ R.T, PL @ R.T
        ang = np.unwrap(np.arctan2(PL[:, 1], PL[:, 0]))
        if ang[-1] > ang[0]:
            P[:, 0] *= -1
            PL[:, 0] *= -1
        scale = np.abs(PL).max()
        P, PL = P / scale, PL / scale

        dist = np.linalg.norm(x - cen, axis=1)
        rad = np.linalg.norm(L - cen, axis=1).mean()
        mask = np.ones(len(x), bool)
        mask[sidx] = False
        nearest_ratio = dist[mask].min() / rad
        print(space, rank, "nearest other scene / loop radius (full space):", round(nearest_ratio, 3))
        near = np.argsort(dist)[:60]
        other = np.setdiff1d(np.arange(len(x)), np.r_[near, sidx])
        near = np.setdiff1d(near, sidx)

        fig, ax = plt.subplots(figsize=(9, 9))
        ax.scatter(*P[other].T, s=9, c="#cfcfcf", lw=0, zorder=0, label="other scenes")
        ax.scatter(*P[near].T, s=16, c="#8a8a8a", lw=0, zorder=0, label="60 scenes nearest the centre (full space)")
        k = len(sidx)
        for i in range(k):
            j = (i + 1) % k
            closing = i == k - 1
            ax.plot(*zip(PL[i], PL[j]), color=CLOSE if closing else ACCENT[space], lw=3 if closing else 2.2,
                    ls="--" if closing else "-", zorder=2, solid_capstyle="round")
            shared = sorted(C.node[gidx[i]] & C.node[gidx[j]], key=lambda w: C.df[w])[:1]
            if shared and np.linalg.norm(PL[i] - PL[j]) > 0.28:
                mid = (PL[i] + PL[j]) / 2
                ax.text(*mid, shared[0], ha="center", va="center", fontsize=13, weight="bold", color=INK, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.25", fc="#FCE9C8", ec="none"))
        ax.scatter(*PL.T, s=70, c=ACCENT[space], edgecolors="white", linewidths=2, zorder=3)
        ax.plot([0], [0], marker="x", ms=11, mew=2.5, color=INK, zorder=4)
        ax.annotate("loop centre", (0, 0), (0, -0.07), ha="center", va="top", fontsize=11, color=INK, weight="bold")
        ax.text(0.98, 0.015, "2-D projection: grey points that appear inside the loop are far from it in the full space\n"
                f"(nearest other scene to the centre: {nearest_ratio:.2f} x loop radius)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#555")
        r_img = 0.11
        th = np.arctan2(PL[:, 1], PL[:, 0])
        order = np.argsort(th)
        t = th[order].copy()
        R0 = 1.28
        gap = 2.25 * r_img / R0
        for _ in range(200):
            for a in range(k):
                b = (a + 1) % k
                d = (t[b] - t[a]) % (2 * np.pi)
                if d < gap:
                    push = (gap - d) / 2
                    t[a] -= push
                    t[b] += push
        slot = np.empty(k)
        slot[order] = t
        for i in range(k):
            c = R0 * np.array([np.cos(slot[i]), np.sin(slot[i])])
            ax.plot(*zip(PL[i], c), color="#bbbbbb", lw=0.8, zorder=1)
            ax.imshow(thumb(df.file_name[gidx[i]]), extent=(c[0] - r_img, c[0] + r_img, c[1] - r_img, c[1] + r_img),
                      zorder=6)
        lim = 1.48
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("PC 1 of the loop's scenes", fontsize=11, color="#555")
        ax.set_ylabel("PC 2 of the loop's scenes", fontsize=11, color="#555")
        ax.set_title(f"An H$_1$ loop in the {NAMES[space]} (persistence {lp['persistence']:.3f})",
                     fontsize=14, color=INK, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False, fontsize=10, handles=ax.get_legend_handles_labels()[0][:2] +
                  [plt.Line2D([], [], color=ACCENT[space], lw=2.2, marker="o", mfc=ACCENT[space], mec="white",
                              label="loop scenes (edge label = shared concept)"),
                   plt.Line2D([], [], color=CLOSE, lw=3, ls="--", label="closing edge")])
        fig.tight_layout()
        out = FIGURES / f"fig15_loop_in_space_{space}_{rank + 1}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
