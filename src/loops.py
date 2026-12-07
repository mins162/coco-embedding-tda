"""What do the H1 loops look like, and are they more than sampling noise?

1. Gaussian null: for each space, draw 500 points from a Gaussian with the *same mean and
   covariance* as the 5,000 COCO embeddings (so PCA cannot tell them apart), L2-normalise,
   median-scale, and compute H1.  Compare bar count / total / longest bars with the real sample.
2. Representative loops: for the longest H1 bars, the birth edge (u, v) closes a loop.  We
   take the fewest-hop path from u to v in the Rips 1-skeleton just below the birth scale;
   path + (u, v) is a cycle born at that scale.  Their images and captions are drawn in a ring.

Outputs: results/h1_gaussian_null.csv, results/h1_gaussian_summary.csv, results/loops.json,
         figures/fig10_h1_vs_gaussian.png, figures/fig11_loop_<space>_<rank>.png
"""
import json
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from gph import ripser_parallel
from PIL import Image

import tda_utils as T
from analysis import load
from config import DATA, FIGURES, IMAGE_DIR, RESULTS, SEED

N_NULL = 20
NAMES = {"R": "ResNet-50 image", "M": "MiniLM caption", "Ci": "CLIP image", "Ct": "CLIP caption"}
COLORS = {"R": "#2F6DB5", "M": "#D9822B", "Ci": "#2F6DB5", "Ct": "#D9822B"}
# loops drawn as figures: (space, rank of the bar by persistence, 0 = longest)
LOOPS_TO_DRAW = [("R", 1), ("M", 2), ("M", 3), ("Ct", 1)]


def h1(x, generators=False):
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    d = T.median_scale(T.distance_matrix(x.astype(np.float64)))
    r = ripser_parallel(d, metric="precomputed", maxdim=1, n_threads=-1, return_generators=generators)
    return (d, r["dgms"][1], r["gens"][1][0]) if generators else r["dgms"][1]


def h1_stats(dgm):
    p = np.sort(dgm[:, 1] - dgm[:, 0])[::-1]
    return {"H1_bars": len(p), "H1_total": float(p.sum()), "H1_max": float(p[0]),
            "H1_top10_mean": float(p[:10].mean())}


def loop_path(d, u, v):
    """Fewest-hop u -> v path using only edges shorter than d[u, v]."""
    b = d[u, v]
    ii, jj = np.where((d < b - 1e-9) & np.triu(np.ones_like(d, dtype=bool), 1))
    g = nx.Graph()
    g.add_edges_from(zip(ii.tolist(), jj.tolist()))
    return nx.shortest_path(g, int(u), int(v))


def thumb(file_name, size=220):
    im = Image.open(IMAGE_DIR / file_name).convert("RGB")
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size))


def draw_loop(loop, df_m, path_png, slide=False):
    k = len(loop["nodes"])
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")
    ang = np.pi / 2 - 2 * np.pi * np.arange(k) / k
    xy = np.c_[np.cos(ang), np.sin(ang)]
    col = COLORS[loop["space"]]
    for i in range(k):
        j = (i + 1) % k
        closing = (i == k - 1)
        ax.plot(*zip(xy[i], xy[j]), color="#d1495b" if closing else col,
                lw=4 if closing else 2.5, ls="--" if closing else "-", zorder=1)
    r_img = 0.20 if k <= 8 else 0.15
    for i, node in enumerate(loop["nodes"]):
        x, y = xy[i]
        ax.imshow(thumb(node["file_name"]), extent=(x - r_img, x + r_img, y - r_img, y + r_img), zorder=2)
        txt = "\n".join(textwrap.wrap(node["caption"], 22 if slide else 26)[:3])
        fs = (15 if k <= 6 else 12) if slide else (8 if k <= 8 else 7)
        ax.text(x * 1.0, y - r_img - 0.03, txt, ha="center", va="top", fontsize=fs, zorder=3,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    if slide:
        r_img = r_img
        fig.savefig(path_png, dpi=150, transparent=True)
        plt.close(fig)
        return
    ax.text(0, 0.08, f"{NAMES[loop['space']]}", ha="center", fontsize=13, weight="bold")
    ax.text(0, -0.05, f"H$_1$ bar #{loop['rank'] + 1}: born {loop['birth']:.3f}, dies {loop['death']:.3f}\n"
                      f"persistence {loop['persistence']:.3f}  ({k} points)",
            ha="center", va="top", fontsize=10)
    fig.savefig(path_png, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED + 11)
    df, img, txt = load()
    m = np.flatnonzero(df.main_sample.values)
    z = np.load(DATA / "embeddings_clip.npz")
    full = {"R": img, "M": txt[:, 0], "Ci": z["img"], "Ct": z["txt"][:, 0]}

    # ---------------------------------------------------------------- Gaussian null
    rows, real_dgms, null_dgms = [], {}, {}
    for k, X in full.items():
        d, dgm, gen = h1(X[m], generators=True)
        real_dgms[k] = (d, dgm, gen)
        rows.append({"space": k, "kind": "real", "rep": -1, **h1_stats(dgm)})
        mu, cov = X.mean(0), np.cov(X.T)
        null_dgms[k] = []
        for r in range(N_NULL):
            nd = h1(rng.multivariate_normal(mu, cov, len(m)))
            null_dgms[k].append(nd)
            rows.append({"space": k, "kind": "gaussian", "rep": r, **h1_stats(nd)})
        print(k, "null done", f"{time.time() - t0:.0f}s", flush=True)
    null = pd.DataFrame(rows)
    null.to_csv(RESULTS / "h1_gaussian_null.csv", index=False)

    summ = []
    for k in full:
        real = null[(null.space == k) & (null.kind == "real")].iloc[0]
        g = null[(null.space == k) & (null.kind == "gaussian")]
        p_real = np.sort(real_dgms[k][1][:, 1] - real_dgms[k][1][:, 0])[::-1]
        null_max = g.H1_max.max()
        row = {"space": k}
        for c in ["H1_bars", "H1_total", "H1_max", "H1_top10_mean"]:
            row[f"{c}_real"] = real[c]
            row[f"{c}_null_mean"] = g[c].mean()
            row[f"{c}_null_sd"] = g[c].std()
            row[f"{c}_z"] = (real[c] - g[c].mean()) / g[c].std()
        row["bars_longer_than_every_null_bar"] = int((p_real > null_max).sum())
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "h1_gaussian_summary.csv", index=False)
    print(summ[["space", "H1_bars_real", "H1_bars_null_mean", "H1_max_real", "H1_max_null_mean",
                "H1_max_z", "H1_top10_mean_z", "bars_longer_than_every_null_bar"]].round(3).to_string())

    # figure: sorted persistence, real vs null band
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    top = 60
    for ax, k in zip(axes, full):
        P = np.array([np.sort(nd[:, 1] - nd[:, 0])[::-1][:top] for nd in null_dgms[k]])
        x = np.arange(1, top + 1)
        ax.fill_between(x, P.min(0), P.max(0), color="0.75", label=f"Gaussian, same covariance ({N_NULL} draws)")
        dg = real_dgms[k][1]
        ax.plot(x, np.sort(dg[:, 1] - dg[:, 0])[::-1][:top], color=COLORS[k], lw=2.2, label="real embeddings")
        n_long = int(summ.set_index("space").loc[k, "bars_longer_than_every_null_bar"])
        ax.set_title(f"{NAMES[k]}\n{n_long} loops longer than any Gaussian loop", fontsize=9)
        ax.set_xlabel("loop rank (longest first)")
    axes[0].set_ylabel("H$_1$ persistence (death - birth)")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig10_h1_vs_gaussian.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- representative loops
    df_m = df.iloc[m].reset_index(drop=True)
    loops = []
    for k in full:
        d, dgm, gen = real_dgms[k]
        order = np.argsort(-(dgm[:, 1] - dgm[:, 0]))
        for rank in range(8):
            t = order[rank]
            u, v = gen[t][:2]
            path = loop_path(d, u, v)
            loops.append({
                "space": k, "rank": rank, "birth": float(dgm[t, 0]), "death": float(dgm[t, 1]),
                "persistence": float(dgm[t, 1] - dgm[t, 0]),
                "nodes": [{"index": int(i), "image_id": int(df_m.image_id[i]), "file_name": df_m.file_name[i],
                           "supercategory": df_m.supercategory[i], "caption": df_m.caption_0[i]} for i in path],
            })
    (RESULTS / "loops.json").write_text(json.dumps(loops, indent=1, ensure_ascii=False))
    for k, rank in LOOPS_TO_DRAW:
        lp = next(l for l in loops if l["space"] == k and l["rank"] == rank)
        draw_loop(lp, df_m, FIGURES / f"fig11_loop_{k}_{rank + 1}.png")
        draw_loop(lp, df_m, FIGURES / "slides" / f"s_loop_{k}_{rank + 1}.png", slide=True)

    # slide version of the Gaussian comparison (larger type)
    with plt.rc_context({"font.size": 15}):
        fig, axes = plt.subplots(1, 4, figsize=(18, 5.2), sharey=True)
        for ax, k in zip(axes, full):
            P = np.array([np.sort(nd[:, 1] - nd[:, 0])[::-1][:top] for nd in null_dgms[k]])
            x = np.arange(1, top + 1)
            ax.fill_between(x, P.min(0), P.max(0), color="0.75", label="Gaussian (same covariance)")
            dg = real_dgms[k][1]
            ax.plot(x, np.sort(dg[:, 1] - dg[:, 0])[::-1][:top], color=COLORS[k], lw=3, label="real")
            ax.set_title(NAMES[k], fontsize=16)
            ax.set_xlabel("loop rank")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("loop length (persistence)")
        axes[0].legend(fontsize=13, frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURES / "slides" / "s_gaussian.png", dpi=150, transparent=True)
        plt.close(fig)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
