"""Step 3: frozen-encoder analysis (no alignment).

E1  main sample (500 images, caption 0): diagrams, summaries, assumption checks,
    image-vs-text diagram distances, pairing-aware measures with permutation nulls.
E2  reference variability: caption swap (caption 0 vs 1..4, same images) and
    sub-sampling (different random 500-image subsets).
E3  stability: repeat the image-vs-text comparison on several random subsets and captions.
Outputs go to results/*.json|csv; diagrams are cached in results/diagrams/.
"""
import json
import time

import numpy as np
import pandas as pd

import tda_utils as T
from config import DATA, RESULTS, SEED, N_SAMPLE, N_CAPTIONS
from ph_cache import diagrams

N_PERM = 200      # permutations for cheap pairing measures
N_PERM_RTD = 20   # permutations for RTD (each needs two 1000-point Rips computations)
N_SUBSETS = 8     # extra random subsets for stability
KS = (5, 10, 20)


def load():
    z = np.load(DATA / "embeddings.npz")
    df = pd.read_csv(DATA / "coco_val_table.csv")
    assert (df.image_id.values == z["image_id"]).all()
    return df, z["img"], z["txt"]


def scaled(x):
    return T.median_scale(T.distance_matrix(x))


def knn_label_accuracy(d, labels, k=10):
    """Leave-one-out k-NN majority-vote accuracy of the dominant COCO supercategory."""
    nn = T.knn_sets(d, k)
    pred = [pd.Series(labels[row]).mode().iloc[0] for row in nn]
    return float(np.mean(np.array(pred) == labels))


def pairing_measures(dI, dT, rtd=True):
    out = {f"knn_overlap@{k}": T.knn_overlap(dI, dT, k) for k in KS}
    out["cophenetic_spearman"] = T.cophenetic_correlation(dI, dT)
    out["distance_spearman"] = T.distance_correlation(dI, dT)
    out["H0_cross_discrepancy"] = T.h0_cross_discrepancy(dI, dT)
    if rtd:
        out["RTD"] = T.rtd(dI, dT)
    return out


def permutation_null(dI, dT, rng):
    """Break the image-caption pairing by permuting text indices; diagrams are unchanged."""
    rows = []
    n = len(dT)
    for p in range(N_PERM):
        perm = rng.permutation(n)
        dp = dT[perm][:, perm]
        rows.append(pairing_measures(dI, dp, rtd=p < N_PERM_RTD))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED + 1)
    df, img, txt = load()
    main_idx = np.flatnonzero(df.main_sample.values)
    labels = df.supercategory.values[main_idx]
    out = {"n_points": len(main_idx)}

    # ------------------------------------------------------------------ E1
    print("E1 main sample")
    dI = scaled(img[main_idx])
    dT = scaled(txt[main_idx, 0])
    raw_I, raw_T = T.distance_matrix(img[main_idx]), T.distance_matrix(txt[main_idx, 0])
    gI, gT = diagrams(dI, "main_img"), diagrams(dT, "main_txt0")

    # independent check: H0 deaths == MST edges of the same matrix
    for name, d, g in (("img", dI, gI), ("txt", dT, gT)):
        # (zero-length bars from duplicate points are dropped by the PH backend, so compare > 1e-6)
        a, b = np.sort(T.finite(g[0])[:, 1]), T.h0_deaths_mst(d)
        a, b = a[a > 1e-6], b[b > 1e-6]
        out[f"check_H0_equals_MST_{name}"] = bool(len(a) == len(b) and np.allclose(a, b, atol=1e-5))

    out["assumptions"] = {
        "image": {**T.distance_stats(raw_I), "twonn_dim": T.twonn_dimension(raw_I),
                  "ambient_dim": int(img.shape[1]),
                  "mean_cosine": float(1 - (raw_I[np.triu_indices(len(raw_I), 1)] ** 2).mean() / 2)},
        "text": {**T.distance_stats(raw_T), "twonn_dim": T.twonn_dimension(raw_T),
                 "ambient_dim": int(txt.shape[2]),
                 "mean_cosine": float(1 - (raw_T[np.triu_indices(len(raw_T), 1)] ** 2).mean() / 2)},
        "duplicate_pairs_image": int((T.offdiag(raw_I) < 1e-6).sum()),
        "duplicate_pairs_text": int((T.offdiag(raw_T) < 1e-6).sum()),
    }
    out["summary_image"] = T.summary(gI)
    out["summary_text"] = T.summary(gT)
    out["diagram_distance_image_vs_text"] = T.diagram_distances(gI, gT)
    out["pairing"] = pairing_measures(dI, dT)
    out["knn_supercategory_accuracy@10"] = {
        "image": knn_label_accuracy(dI, labels), "text": knn_label_accuracy(dT, labels),
        "majority_baseline": float(pd.Series(labels).value_counts(normalize=True).iloc[0]),
    }
    print("  pairing:", out["pairing"])

    # sensitivity of the diagram comparison to the scale normalisation.
    # Bar *counts* are invariant under any monotone rescaling of distances (same sequence of
    # Rips complexes); persistence values are not, so we redo the comparison with two other
    # normalisations: 90th-percentile scaling and a rank transform (distance -> its quantile).
    def q90(d):
        return d / np.quantile(T.offdiag(d), 0.9)

    def rank(d):
        v = T.offdiag(d)
        r = np.empty_like(v, dtype=np.float64)
        r[np.argsort(v, kind="stable")] = np.arange(1, len(v) + 1) / len(v)
        m_ = np.zeros_like(d, dtype=np.float64)
        m_[np.triu_indices_from(d, 1)] = r
        return m_ + m_.T

    sens = {}
    ref_sub = np.sort(np.random.default_rng(SEED + 99).choice(len(df), N_SAMPLE, replace=False))
    for nm, f in (("median", T.median_scale), ("q90", q90), ("rank", rank)):
        g_i = diagrams(f(raw_I), f"sens_{nm}_img")
        g_t = diagrams(f(raw_T), f"sens_{nm}_txt0")
        g_t1 = diagrams(f(T.distance_matrix(txt[main_idx, 1])), f"sens_{nm}_txt1")
        g_is = diagrams(f(T.distance_matrix(img[ref_sub])), f"sens_{nm}_imgref")
        sens[nm] = {
            "img_vs_txt": T.diagram_distances(g_i, g_t),
            "txt0_vs_txt1_same_images": T.diagram_distances(g_t, g_t1),
            "img_vs_img_other_subset": T.diagram_distances(g_i, g_is),
            "H1_bars_img": int(len(g_i[1])), "H1_bars_txt": int(len(g_t[1])),
            "H0_death_median_img": float(np.median(T.finite(g_i[0])[:, 1])),
            "H0_death_median_txt": float(np.median(T.finite(g_t[0])[:, 1])),
        }
    out["scaling_sensitivity"] = sens

    print("  permutation null ...")
    null = permutation_null(dI, dT, rng)
    null.to_csv(RESULTS / "permutation_null.csv", index=False)
    out["pairing_null"] = {}
    for c in null.columns:
        v = null[c].dropna().values
        obs = out["pairing"][c]
        # one-sided: is the real pairing more similar than chance? (RTD / D0: smaller = more similar)
        more_extreme = (v <= obs).sum() if c in ("RTD", "H0_cross_discrepancy") else (v >= obs).sum()
        out["pairing_null"][c] = {"mean": float(v.mean()), "sd": float(v.std()), "n": int(len(v)),
                                  "p_value": float((more_extreme + 1) / (len(v) + 1)),
                                  "z_score": float((obs - v.mean()) / v.std())}
    for k in KS:
        out["pairing_null"][f"knn_overlap@{k}"]["analytic_mean"] = T.knn_overlap_null(k, len(dI))

    # ------------------------------------------------------------------ E2
    print("E2 caption swap (same images, captions 1..4)")
    cap_rows = []
    for k in range(1, N_CAPTIONS):
        dTk = scaled(txt[main_idx, k])
        gTk = diagrams(dTk, f"main_txt{k}")
        cap_rows.append({"caption": k,
                         **{f"txt0_vs_txt{k}_" + a: b for a, b in T.diagram_distances(gT, gTk).items()},
                         **{f"img_vs_txt{k}_" + a: b for a, b in T.diagram_distances(gI, gTk).items()},
                         **{f"img_vs_txt{k}_" + a: b for a, b in pairing_measures(dI, dTk).items()},
                         **{f"txt0_vs_txt{k}_" + a: b for a, b in pairing_measures(dT, dTk, rtd=True).items()},
                         **{f"txt{k}_" + a: b for a, b in T.summary(gTk).items()}})
    pd.DataFrame(cap_rows).to_csv(RESULTS / "caption_swap.csv", index=False)

    print("E2/E3 random subsets")
    sub_rows = []
    all_idx = np.arange(len(df))
    for s in range(N_SUBSETS):
        idx = np.sort(rng.choice(all_idx, N_SAMPLE, replace=False))
        dIs, dTs = scaled(img[idx]), scaled(txt[idx, 0])
        gIs, gTs = diagrams(dIs, f"sub{s}_img"), diagrams(dTs, f"sub{s}_txt0")
        sub_rows.append({
            "subset": s, "overlap_with_main": int(np.isin(idx, main_idx).sum()),
            **{"img_vs_txt_" + a: b for a, b in T.diagram_distances(gIs, gTs).items()},
            **{"imgmain_vs_img_" + a: b for a, b in T.diagram_distances(gI, gIs).items()},
            **{"txtmain_vs_txt_" + a: b for a, b in T.diagram_distances(gT, gTs).items()},
            **{"img_vs_txt_" + a: b for a, b in pairing_measures(dIs, dTs).items()},
            **{"img_" + a: b for a, b in T.summary(gIs).items()},
            **{"txt_" + a: b for a, b in T.summary(gTs).items()},
        })
        print(f"  subset {s} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(sub_rows).to_csv(RESULTS / "subsets.csv", index=False)

    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "analysis_main.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
