"""Topological / geometric tools used in the analysis.

Conventions
-----------
* Every point cloud is a set of L2-normalised vectors; the metric is the Euclidean (chordal)
  distance on the unit sphere, ||x - y|| = sqrt(2 - 2 cos(x, y)).
* To compare two spaces whose distances live on different scales, every distance matrix is
  divided by its median off-diagonal entry ("median scaling") before building the
  Vietoris-Rips filtration.  Filtration values are therefore unit-free.
"""
import numpy as np
import gudhi
from persim import wasserstein
from ripser import ripser
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr


# ---------------------------------------------------------------- distances
def distance_matrix(x):
    g = np.clip(x @ x.T, -1.0, 1.0)
    d = np.sqrt(np.maximum(2.0 - 2.0 * g, 0.0))
    np.fill_diagonal(d, 0.0)
    return d


def offdiag(d):
    return d[np.triu_indices_from(d, k=1)]


def median_scale(d):
    return d / np.median(offdiag(d))


def distance_stats(d):
    v = offdiag(d)
    nn = np.sort(d + np.diag(np.full(len(d), np.inf)), axis=1)[:, 0]
    return {
        "mean": float(v.mean()), "sd": float(v.std()), "cv": float(v.std() / v.mean()),
        "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
        # relative contrast (max - min) / min per point, averaged: small => distance concentration
        # (points with an exact duplicate, nn == 0, are excluded)
        "relative_contrast": float(np.mean(((d.max(1) - nn) / nn)[nn > 0])),
        "points_with_duplicate": int((nn == 0).sum()),
    }


def twonn_dimension(d):
    """TwoNN intrinsic-dimension estimator (Facco et al. 2017): MLE d = n / sum log(r2/r1)."""
    s = np.sort(d + np.diag(np.full(len(d), np.inf)), axis=1)
    mu = s[:, 1] / s[:, 0]
    mu = mu[np.isfinite(mu) & (mu > 1)]
    return float(len(mu) / np.log(mu).sum())


# ---------------------------------------------------------------- persistence
def diagrams(d, maxdim=1):
    """Vietoris-Rips persistence diagrams [H0, H1] from a distance matrix."""
    return ripser(d, distance_matrix=True, maxdim=maxdim)["dgms"]


def finite(dgm):
    return dgm[np.isfinite(dgm[:, 1])]


def h0_deaths_mst(d):
    """H0 death times are exactly the MST edge lengths (single linkage) -- independent check.

    Dense Prim's algorithm (scipy's sparse MST silently drops zero / near-zero edges, which
    breaks the check when duplicate points exist)."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    best = d[0].copy()
    edges = []
    for _ in range(n - 1):
        cand = np.where(in_tree, np.inf, best)
        j = int(np.argmin(cand))
        edges.append(cand[j])
        in_tree[j] = True
        best = np.minimum(best, d[j])
    return np.sort(np.array(edges))


def persistent_entropy(dgm):
    life = finite(dgm)
    life = life[:, 1] - life[:, 0]
    life = life[life > 0]
    if len(life) == 0:
        return 0.0, 0.0
    p = life / life.sum()
    h = float(-(p * np.log(p)).sum())
    return h, h / np.log(len(life)) if len(life) > 1 else 0.0  # (entropy, normalised entropy)


def summary(dgms):
    h0, h1 = finite(dgms[0]), finite(dgms[1])
    l0, l1 = h0[:, 1] - h0[:, 0], h1[:, 1] - h1[:, 0]
    e0, e0n = persistent_entropy(dgms[0])
    e1, e1n = persistent_entropy(dgms[1])
    return {
        "H0_bars": int(len(h0)), "H0_death_median": float(np.median(h0[:, 1])),
        "H0_death_max": float(h0[:, 1].max()), "H0_total_persistence": float(l0.sum()),
        "H1_bars": int(len(h1)), "H1_total_persistence": float(l1.sum()),
        "H1_max_persistence": float(l1.max()) if len(l1) else 0.0,
        "H1_birth_median": float(np.median(h1[:, 0])) if len(h1) else np.nan,
        "H0_entropy": e0, "H0_entropy_norm": e0n, "H1_entropy": e1, "H1_entropy_norm": e1n,
    }


def betti_curve(dgm, grid):
    """beta_k(r) = number of bars [b, d) with b <= r < d."""
    b, dth = dgm[:, 0][:, None], dgm[:, 1][:, None]
    return ((b <= grid[None, :]) & (grid[None, :] < dth)).sum(0)


def diagram_distances(dA, dB):
    out = {}
    for k in (0, 1):
        a, b = finite(dA[k]), finite(dB[k])
        # exact bottleneck (gudhi; identical values to persim.bottleneck, which can take minutes)
        out[f"H{k}_bottleneck"] = float(gudhi.bottleneck_distance(a, b, 0))
        out[f"H{k}_wasserstein"] = float(wasserstein(a, b))
    return out


# ---------------------------------------------------------------- pairing-aware measures
def knn_sets(d, k):
    dd = d + np.diag(np.full(len(d), np.inf))
    return np.argsort(dd, axis=1)[:, :k]


def knn_overlap(dA, dB, k):
    """Mean |N_k^A(i) ∩ N_k^B(i)| / k over points i (same index = same image/caption pair)."""
    a, b = knn_sets(dA, k), knn_sets(dB, k)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def knn_overlap_null(k, n):
    """Expected overlap of two independent random k-subsets of the other n-1 points."""
    return k / (n - 1)


def cophenetic_correlation(dA, dB):
    """Spearman correlation of single-linkage merge heights (the H0 / MST ultrametrics).

    For each pair (i, j) the single-linkage merge height is the filtration value at which
    i and j fall into the same H0 component.  A high correlation means the two spaces
    build their connected components in the same order.
    """
    ua = cophenet(linkage(squareform(dA, checks=False), method="single"))
    ub = cophenet(linkage(squareform(dB, checks=False), method="single"))
    return float(spearmanr(ua, ub).statistic)


def distance_correlation(dA, dB):
    """Spearman correlation of raw pairwise distances (geometry, not topology; a reference)."""
    return float(spearmanr(offdiag(dA), offdiag(dB)).statistic)


def rtd_barcode(w, wt):
    """R-Cross-Barcode_1 of Barannikov et al. (ICML 2022, 'Representation Topology Divergence').

    Builds the 2n x 2n matrix  M = [[0, w_+^T], [w_+, min(w, wt)]]  where w_+ is w with its
    upper triangle set to +inf, and returns the H1 Rips barcode of M.  Each bar records a
    connected-component merge that happens at a smaller scale in min(w, wt) than in w, i.e. a
    piece of H0 structure that the second representation creates but the first does not.
    """
    n = len(w)
    big = 10.0 * max(w.max(), wt.max())
    wp = w.copy()
    wp[np.triu_indices(n, k=1)] = big
    m = np.zeros((2 * n, 2 * n))
    m[n:, :n] = wp
    m[:n, n:] = wp.T
    m[n:, n:] = np.minimum(w, wt)
    dg = ripser(m, distance_matrix=True, maxdim=1, thresh=big * 0.999)["dgms"][1]
    dg = dg.copy()
    dg[~np.isfinite(dg[:, 1]), 1] = big
    return dg


def rtd(w, wt):
    """Symmetrised RTD = (sum of bar lengths of CrossBarcode(w,wt) + of CrossBarcode(wt,w)) / 2."""
    b1, b2 = rtd_barcode(w, wt), rtd_barcode(wt, w)
    return float(((b1[:, 1] - b1[:, 0]).sum() + (b2[:, 1] - b2[:, 0]).sum()) / 2)


def h0_area_gap(w, wt):
    """One direction of the H0 cross-discrepancy:  integral over r of beta0(w)(r) - beta0(min(w,wt))(r).

    min(w, wt) is the graph in which an edge exists as soon as it exists in EITHER space.  If both
    spaces build the same connected components, allowing edges of the other space does not
    merge anything earlier and the gap is 0.  Since beta0(r) = 1 + #{H0 deaths > r}, the integral
    equals sum(MST edges of w) - sum(MST edges of min(w, wt)).  This is exactly the H0
    (component-merge) part of the RTD cross-barcode, hence a lower bound of one RTD direction."""
    return float(h0_deaths_mst(w).sum() - h0_deaths_mst(np.minimum(w, wt)).sum())


def h0_cross_discrepancy(w, wt):
    """Symmetrised H0 cross-discrepancy  D0 = (gap(w, wt) + gap(wt, w)) / 2  (0 iff same H0 merges)."""
    return (h0_area_gap(w, wt) + h0_area_gap(wt, w)) / 2
