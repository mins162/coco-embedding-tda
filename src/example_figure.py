"""Illustration: the 5 nearest neighbours of one scene in image space vs caption space.

The query is chosen among main-sample images whose 5-NN overlap equals the median (1 of 5),
so the picture shows a *typical* case, not a cherry-picked good one.
Usage: python src/example_figure.py <image_id> [<image_id> ...]
"""
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import tda_utils as T
from analysis import load, scaled
from config import FIGURES, IMAGE_DIR

SHARED = "#d1495b"


def thumb(ax, file_name, border=None, size=256):
    im = Image.open(IMAGE_DIR / file_name).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size))
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(border is not None)
        if border:
            sp.set_edgecolor(border)
            sp.set_linewidth(4)


def main(image_ids):
    df, img, txt = load()
    m = np.flatnonzero(df.main_sample.values)
    sub = df.iloc[m].reset_index(drop=True)
    nI, nT = T.knn_sets(scaled(img[m]), 5), T.knn_sets(scaled(txt[m, 0]), 5)
    for iid in image_ids:
        q = int(np.flatnonzero(sub.image_id.values == iid)[0])
        shared = set(nI[q]) & set(nT[q])
        fig = plt.figure(figsize=(13, 5.6))
        gs = fig.add_gridspec(2, 6, width_ratios=[1.25, 1, 1, 1, 1, 1], hspace=0.55, wspace=0.08)
        axq = fig.add_subplot(gs[:, 0])
        thumb(axq, sub.file_name[q])
        axq.set_title("query scene", fontsize=11, fontweight="bold")
        axq.set_xlabel("\n".join(textwrap.wrap(f'"{sub.caption_0[q]}"', 30)), fontsize=9)
        for row, (nn, label) in enumerate(((nI[q], "image space (ResNet-50): 5 nearest images"),
                                           (nT[q], "caption space (MiniLM): 5 nearest captions"))):
            for j, k in enumerate(nn):
                ax = fig.add_subplot(gs[row, j + 1])
                thumb(ax, sub.file_name[k], SHARED if k in shared else None)
                if row == 1:
                    ax.set_xlabel("\n".join(textwrap.wrap(sub.caption_0[k], 26))[:110], fontsize=7)
                if j == 0:
                    ax.set_title(label, fontsize=10, loc="left", x=0)
        fig.text(0.99, 0.01, f"red frame = neighbour in both spaces ({len(shared)} of 5; median over 500 scenes = 1, mean = 1.44)",
                 ha="right", fontsize=8, color=SHARED)
        out = FIGURES / f"fig0_neighbour_example_{iid}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("saved", out.name, "shared:", len(shared))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
