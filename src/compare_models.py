"""Step 3b: model comparison with CLIP.

Four point clouds on the same 500 main-sample scenes:
  R  = ResNet-50 image      M  = MiniLM caption        (separately trained, not aligned)
  Ci = CLIP image           Ct = CLIP caption          (jointly trained, aligned)
Questions
  Q1  Is "captions have more H1 cycles" a property of the modality or of the particular model?
      -> compare R vs Ci (images) and M vs Ct (captions).
  Q2  Does a large-scale aligned model (CLIP) also share topology between modalities?
      -> compare Ci vs Ct with R vs M, against the same reference variability.
All pairs use the same pipeline as analysis.py (median scaling; rank scaling as a check).
"""
import itertools
import json
import time

import numpy as np
import pandas as pd

import tda_utils as T
from align import retrieval
from analysis import knn_label_accuracy, load, scaled, KS
from config import DATA, RESULTS, SEED, N_SAMPLE
from ph_cache import diagrams

N_PERM = 200
N_SUBSETS = 8


def rank(d):
    v = T.offdiag(d)
    r = np.empty_like(v, dtype=np.float64)
    r[np.argsort(v, kind="stable")] = np.arange(1, len(v) + 1) / len(v)
    m = np.zeros_like(d, dtype=np.float64)
    m[np.triu_indices_from(d, 1)] = r
    return m + m.T


def pair_stats(dA, dB, gA, gB, gAr, gBr, rng, null=True):
    out = {**{f"W_{k}": v for k, v in T.diagram_distances(gA, gB).items()},
           **{f"rankW_{k}": v for k, v in T.diagram_distances(gAr, gBr).items()},
           **{f"knn_overlap@{k}": T.knn_overlap(dA, dB, k) for k in KS},
           "cophenetic_spearman": T.cophenetic_correlation(dA, dB),
           "distance_spearman": T.distance_correlation(dA, dB),
           "H0_cross_discrepancy": T.h0_cross_discrepancy(dA, dB)}
    if null:
        n = len(dA)
        nk, nd = [], []
        for _ in range(N_PERM):
            p = rng.permutation(n)
            dp = dB[p][:, p]
            nk.append(T.knn_overlap(dA, dp, 10))
            nd.append(T.h0_cross_discrepancy(dA, dp))
        out["null_knn10_mean"], out["null_knn10_sd"] = float(np.mean(nk)), float(np.std(nk))
        out["null_D0_mean"], out["null_D0_sd"] = float(np.mean(nd)), float(np.std(nd))
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED + 7)
    df, img, txt = load()
    z = np.load(DATA / "embeddings_clip.npz")
    assert (z["image_id"] == df.image_id.values).all()
    cimg, ctxt = z["img"], z["txt"]
    m = np.flatnonzero(df.main_sample.values)
    labels = df.supercategory.values[m]

    clouds = {"R": img[m], "M": txt[m, 0], "Ci": cimg[m], "Ct": ctxt[m, 0]}
    names = {"R": "ResNet-50 image", "M": "MiniLM caption", "Ci": "CLIP image", "Ct": "CLIP caption"}
    D, G, Gr, raw = {}, {}, {}, {}
    per_space = {}
    for k, x in clouds.items():
        raw[k] = T.distance_matrix(x.astype(np.float64))
        D[k] = T.median_scale(raw[k])
        G[k] = diagrams(D[k], f"cmp_{k}")
        Gr[k] = diagrams(rank(raw[k]), f"cmp_rank_{k}")
        per_space[k] = {"name": names[k], "dim": int(x.shape[1]), **T.summary(G[k]),
                        "twonn_dim": T.twonn_dimension(raw[k]), **T.distance_stats(raw[k]),
                        "knn_supercat@10": knn_label_accuracy(D[k], labels)}
        print(k, per_space[k]["H1_bars"], round(per_space[k]["twonn_dim"], 1), flush=True)

    pairs = {}
    for a, b in itertools.combinations(clouds, 2):
        pairs[f"{a}-{b}"] = pair_stats(D[a], D[b], G[a], G[b], Gr[a], Gr[b], rng)
        print(a, b, {k: round(v, 3) for k, v in pairs[f"{a}-{b}"].items() if k.startswith(("W_H", "knn_overlap@10", "H0_cross"))}, flush=True)

    # same-modality reference variability for CLIP captions: caption 0 vs caption 1..4 (same images)
    ref = []
    for k in range(1, 5):
        dk = T.median_scale(T.distance_matrix(ctxt[m, k].astype(np.float64)))
        gk = diagrams(dk, f"cmp_Ct{k}")
        gkr = diagrams(rank(T.distance_matrix(ctxt[m, k].astype(np.float64))), f"cmp_rank_Ct{k}")
        ref.append({"caption": k, "H1_bars": len(gk[1]),
                    **{"Ct0_vs_Ctk_" + a: v for a, v in pair_stats(D["Ct"], dk, G["Ct"], gk, Gr["Ct"], gkr, rng, null=False).items()},
                    **{"Ci_vs_Ctk_" + a: v for a, v in pair_stats(D["Ci"], dk, G["Ci"], gk, Gr["Ci"], gkr, rng, null=False).items()}})
    pd.DataFrame(ref).to_csv(RESULTS / "clip_caption_swap.csv", index=False)

    # stability over random subsets (same subset draws for all four spaces)
    sub = []
    for s in range(N_SUBSETS):
        idx = np.sort(rng.choice(len(df), N_SAMPLE, replace=False))
        row = {"subset": s}
        ds, gs = {}, {}
        for k, x in {"R": img[idx], "M": txt[idx, 0], "Ci": cimg[idx], "Ct": ctxt[idx, 0]}.items():
            ds[k] = scaled(x.astype(np.float64))
            gs[k] = diagrams(ds[k], f"cmp_sub{s}_{k}")
            row[f"{k}_H1_bars"] = len(gs[k][1])
            row[f"{k}_H0_death_median"] = float(np.median(T.finite(gs[k][0])[:, 1]))
        for a, b in (("R", "M"), ("Ci", "Ct"), ("R", "Ci"), ("M", "Ct")):
            for kk, v in T.diagram_distances(gs[a], gs[b]).items():
                row[f"{a}-{b}_W_{kk}"] = v
            row[f"{a}-{b}_knn_overlap@10"] = T.knn_overlap(ds[a], ds[b], 10)
            row[f"{a}-{b}_H0_cross_discrepancy"] = T.h0_cross_discrepancy(ds[a], ds[b])
        sub.append(row)
        print(f"subset {s} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(sub).to_csv(RESULTS / "clip_subsets.csv", index=False)

    out = {"per_space": per_space, "pairs": pairs,
           "retrieval_clip_main": retrieval(cimg[m].astype(np.float64), ctxt[m, 0].astype(np.float64)),
           "seconds": round(time.time() - t0, 1)}
    (RESULTS / "model_comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["retrieval_clip_main"]))


if __name__ == "__main__":
    main()
