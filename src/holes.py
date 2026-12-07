"""Is TDA telling us something other statistics do not?

Part A (null_baselines): real 500-point sample vs three synthetic nulls drawn from the 5,000 COCO
embeddings of the same space -- a Gaussian with the same mean/covariance, and Gaussian mixtures
fitted with k-means (K = 50, 200 components, pooled within-cluster covariance).  For each we
compute ordinary (non-TDA) statistics and TDA statistics and report z-scores (10 draws each).

Part B (hole test): for the 20 longest H1 bars of each space we take a representative loop
(see loops.py) and ask whether the *centre* of the loop is empty in the full COCO val set
(5,000 images, or 25,000 captions for caption spaces), not just in our 500-point sample.
    hole ratio = (distance from loop centroid to nearest corpus point outside the loop)
                 / (mean distance from centroid to loop points)
Control: 200 random point sets of the same size and the same radius (+-3 %) drawn from
neighbourhoods of the sample.  The percentile of the loop's ratio among its controls is ~U(0,1)
if loops are no emptier than ordinary sets.

Part C (probe): for the CLIP-caption TV/cat/mirror loop, embed hand-written sentences that
combine the loop's concepts (and single-concept sentences) with CLIP and measure their
distance to the loop centre in the same units.

Outputs: results/null_baselines.csv, results/hole_test.csv, results/hole_summary.csv,
         results/hole_probe.csv, figures/fig12_hole_test.png
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from gph import ripser_parallel
from scipy.stats import binomtest, skew
from sklearn.cluster import KMeans

import tda_utils as T
from analysis import load
from config import DATA, FIGURES, RESULTS, SEED

N_LOOPS, N_CTRL, N_DRAWS = 20, 200, 10
NAMES = {"R": "ResNet-50 image", "M": "MiniLM caption", "Ci": "CLIP image", "Ct": "CLIP caption"}
COLORS = {"R": "#2F6DB5", "M": "#D9822B", "Ci": "#2F6DB5", "Ct": "#D9822B"}
PROBES = ["A cat watching television in front of a mirror.",
          "A cat looking at a television reflected in a mirror.",
          "A television, a cat and a mirror in a room.",
          "A cat.", "A television in a room.", "A mirror in a bathroom.",
          "A plate of food on a table.", "A dog playing frisbee in a park."]


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# ---------------------------------------------------------------- part A
def cloud_stats(x):
    d = T.median_scale(T.distance_matrix(nrm(x).astype(np.float64)))
    dd = d + np.diag(np.full(len(d), np.inf))
    s, nn = np.sort(dd, 1), np.argsort(dd, 1)[:, :10]
    a = np.zeros_like(d, dtype=bool)
    a[np.arange(len(d))[:, None], nn] = True
    a = (a | a.T).astype(float)
    deg = a.sum(1)
    clust = np.mean(np.einsum("ij,jk,ki->i", a, a, a) / 2 / np.maximum(deg * (deg - 1) / 2, 1))
    occ = np.bincount(nn.ravel(), minlength=len(d))
    dg = ripser_parallel(d, metric="precomputed", maxdim=1, n_threads=-1)["dgms"]
    p = np.sort(dg[1][:, 1] - dg[1][:, 0])[::-1]
    v = T.offdiag(d)
    return {"nn1_mean": s[:, 0].mean(), "nn10_mean": s[:, 9].mean(), "dist_cv": v.std() / v.mean(),
            "dist_skew": skew(v), "knn_clustering": clust, "hubness": skew(occ), "twonn_dim": T.twonn_dimension(d),
            "H0_death_median": np.median(dg[0][:-1, 1]), "H1_bars": len(p), "H1_max": p[0], "H1_top10_mean": p[:10].mean()}


def null_samplers(X, rng):
    mu, cov = X.mean(0), np.cov(X.T)
    yield "gaussian", lambda: rng.multivariate_normal(mu, cov, 500)
    for k in (50, 200):
        km = KMeans(k, n_init=3, random_state=0).fit(X)
        res = X - km.cluster_centers_[km.labels_]
        L = np.linalg.cholesky(np.cov(res.T) + 1e-8 * np.eye(X.shape[1]))
        w = np.bincount(km.labels_, minlength=k) / len(X)
        yield f"mixture{k}", (lambda km=km, L=L, w=w, k=k:
                              km.cluster_centers_[rng.choice(k, 500, p=w)] + rng.standard_normal((500, len(L))) @ L.T)


def part_a_summary(rows):
    A = pd.DataFrame(rows)
    stat_cols = [c for c in A.columns if c not in ("space", "kind", "draw")]
    zrows = []
    for (k, kind), g in A[A.kind != "real"].groupby(["space", "kind"]):
        real = A[(A.space == k) & (A.kind == "real")][stat_cols].iloc[0]
        zrows.append({"space": k, "null": kind, **((real - g[stat_cols].mean()) / g[stat_cols].std()).to_dict()})
    A.to_csv(RESULTS / "null_baselines.csv", index=False)
    Z = pd.DataFrame(zrows)
    Z.to_csv(RESULTS / "null_baselines_z.csv", index=False)
    print(Z.round(1).to_string())



# ---------------------------------------------------------------- part B
def top_loops(x, n):
    d = T.median_scale(T.distance_matrix(x))
    r = ripser_parallel(d, metric="precomputed", maxdim=1, n_threads=-1, return_generators=True)
    h, g = r["dgms"][1], r["gens"][1][0]
    out, seen = [], set()
    for t in np.argsort(-(h[:, 1] - h[:, 0])):
        u, v = g[t][:2]
        ii, jj = np.where((d < d[u, v] - 1e-9) & np.triu(np.ones_like(d, dtype=bool), 1))
        G = nx.Graph()
        G.add_edges_from(zip(ii.tolist(), jj.tolist()))
        p = nx.shortest_path(G, int(u), int(v))
        if frozenset(p) in seen:       # different bars can share a representative
            continue
        seen.add(frozenset(p))
        out.append({"rank": int(len(out)), "persistence": float(h[t, 1] - h[t, 0]), "nodes": p})
        if len(out) == n:
            break
    return out


def hole_ratio(S, own_images, corpus, corpus_img):
    cen = nrm(S.mean(0))
    r = np.linalg.norm(S - cen, axis=1).mean()
    dd = np.linalg.norm(corpus - cen, axis=1)
    dd[np.isin(corpus_img, own_images)] = np.inf
    return dd.min() / r, r, cen


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED + 13)
    df, img, txt = load()
    m = np.flatnonzero(df.main_sample.values)
    z = np.load(DATA / "embeddings_clip.npz")
    first = {"R": img, "M": txt[:, 0], "Ci": z["img"], "Ct": z["txt"][:, 0]}
    corpora = {"R": img, "Ci": z["img"], "M": txt, "Ct": z["txt"]}

    import sys
    skip_a = "--skip-a" in sys.argv and (RESULTS / "null_baselines_z.csv").exists()
    # ---- A
    rows = []
    for k, X in ({} if skip_a else first).items():
        X = X.astype(np.float64)
        rows.append({"space": k, "kind": "real", "draw": -1, **cloud_stats(X[m])})
        for name, f in null_samplers(X, rng):
            rows += [{"space": k, "kind": name, "draw": i, **cloud_stats(f())} for i in range(N_DRAWS)]
        print("A", k, f"{time.time() - t0:.0f}s", flush=True)
    if skip_a:
        print("part A skipped (results/null_baselines_z.csv kept)")
    else:
        part_a_summary(rows)

    # ---- B
    rows = []
    for k in first:
        x = nrm(first[k].astype(np.float64))[m]
        C = corpora[k]
        if C.ndim == 3:
            corpus, cimg = nrm(C.reshape(-1, C.shape[-1]).astype(np.float64)), np.repeat(np.arange(len(C)), C.shape[1])
        else:
            corpus, cimg = nrm(C.astype(np.float64)), np.arange(len(C))
        D = T.distance_matrix(x)
        for lp in top_loops(x, N_LOOPS):
            p = lp["nodes"]
            h, r, _ = hole_ratio(x[p], m[p], corpus, cimg)
            ctrl, tries = [], 0
            while len(ctrl) < N_CTRL and tries < 500000:
                tries += 1
                a = rng.integers(len(x))
                pool = np.argsort(D[a])[: rng.integers(len(p) + 2, 120)]
                s = rng.choice(pool, len(p), replace=False)
                S_ = x[s]
                rs = np.linalg.norm(S_ - nrm(S_.mean(0)), axis=1).mean()
                if abs(rs - r) < 0.03 * r:          # radius check first: corpus distances are costly
                    ctrl.append(hole_ratio(S_, m[s], corpus, cimg)[0])
            ctrl = np.array(ctrl)
            rows.append({"space": k, "loop_rank": lp["rank"], "n_points": len(p), "persistence": lp["persistence"],
                         "hole_ratio": h, "ctrl_median": np.median(ctrl), "ctrl_q90": np.quantile(ctrl, 0.9),
                         "percentile": (ctrl < h).mean(), "n_ctrl": len(ctrl)})
        print("B", k, f"{time.time() - t0:.0f}s", flush=True)
    B = pd.DataFrame(rows)
    B.to_csv(RESULTS / "hole_test.csv", index=False)
    summ = []
    for k, g in list(B.groupby("space", sort=False)) + [("all", B)]:
        n_above = int((g.percentile > 0.5).sum())
        summ.append({"space": k, "n_loops": len(g), "mean_percentile": g.percentile.mean(),
                     "above_ctrl_median": n_above, "above_ctrl_q90": int((g.percentile > 0.9).sum()),
                     "sign_test_p": binomtest(n_above, len(g), 0.5, alternative="greater").pvalue})
    S = pd.DataFrame(summ)
    S.to_csv(RESULTS / "hole_summary.csv", index=False)
    print(S.round(4).to_string())

    # ---- C
    import torch
    from transformers import CLIPModel, CLIPProcessor
    loops = json.loads((RESULTS / "loops.json").read_text())
    lp = next(l for l in loops if l["space"] == "Ct" and l["rank"] == 1)   # TV / cat / mirror loop
    pos = {iid: i for i, iid in enumerate(df.image_id)}
    ids = [pos[n["image_id"]] for n in lp["nodes"]]
    corpus = nrm(z["txt"].reshape(-1, 512).astype(np.float64))
    cimg = np.repeat(np.arange(len(z["txt"])), z["txt"].shape[1])
    h, r, cen = hole_ratio(nrm(z["txt"][ids, 0].astype(np.float64)), ids, corpus, cimg)
    dd = np.linalg.norm(corpus - cen, axis=1)
    dd[np.isin(cimg, ids)] = np.inf
    probe = [{"kind": "ring (loop captions)", "text": "", "ratio": 1.0}]
    for j in np.argsort(dd)[:3]:
        probe.append({"kind": "nearest real COCO caption", "text": df[f"caption_{j % 5}"].iloc[cimg[j]], "ratio": dd[j] / r})
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        q = model.get_text_features(**proc(text=PROBES, return_tensors="pt", padding=True)).pooler_output.numpy()
    for s, v in zip(PROBES, nrm(q.astype(np.float64))):
        probe.append({"kind": "probe sentence", "text": s, "ratio": float(np.linalg.norm(v - cen) / r)})
    P = pd.DataFrame(probe)
    P.to_csv(RESULTS / "hole_probe.csv", index=False)
    print(P.round(3).to_string())

    # ---- figure
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, k in enumerate(first):
        g = B[B.space == k]
        ax.scatter(g.percentile, i + rng.uniform(-0.15, 0.15, len(g)), color=COLORS[k], s=28, alpha=0.8)
        ax.text(1.02, i, f"mean {g.percentile.mean():.2f}", va="center", fontsize=8)
    ax.axvline(0.5, color="0.5", ls="--", lw=1)
    ax.set_yticks(range(4), [NAMES[k] for k in first])
    ax.set_xlim(0, 1)
    ax.set_xlabel("percentile of loop's hole ratio among 200 same-size, same-radius controls")
    ax.set_title("Loop centres are emptier than matched controls (full COCO val)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_hole_test.png", dpi=150)
    plt.close(fig)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
