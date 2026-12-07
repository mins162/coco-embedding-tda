"""Sanity checks for tda_utils (run: python src/test_tda_utils.py)."""
import numpy as np

import tda_utils as T

rng = np.random.default_rng(0)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


# 1. distance matrix equals Euclidean distance between unit vectors
x = rng.normal(size=(60, 10))
x /= np.linalg.norm(x, axis=1, keepdims=True)
d = T.distance_matrix(x)
ref = np.linalg.norm(x[:, None] - x[None], axis=-1)
check("chordal distance", np.allclose(d, ref, atol=1e-6))

# 2. H0 deaths from Ripser == MST edge lengths
dg = T.diagrams(d)
check("H0 deaths == MST edges", np.allclose(np.sort(T.finite(dg[0])[:, 1]), T.h0_deaths_mst(d), atol=1e-6))

# 3. circle of 8 points (HW problem 3): one long H1 bar, 7 finite H0 bars at the side length
th = np.arange(8) * 2 * np.pi / 8
c = np.c_[np.cos(th), np.sin(th)]
dc = np.linalg.norm(c[:, None] - c[None], axis=-1)
dgc = T.diagrams(dc)
side = 2 * np.sin(np.pi / 8)
check("circle H0 deaths = side", np.allclose(T.finite(dgc[0])[:, 1], side))
check("circle one H1 bar", len(dgc[1]) == 1 and np.isclose(dgc[1][0, 0], side))

# 4. RTD of identical matrices is 0
check("RTD(w,w) == 0", np.isclose(T.rtd(d, d), 0.0, atol=1e-9))

# 5a. RTD toy (no cycles): w joins {0,1} at 1; wt joins {0,2} at 1; everything else at 9.
#     min(w,wt) is a tree connected at 1, w is connected only at 9 -> exactly one bar [1, 9)
w = np.array([[0, 1, 9], [1, 0, 9], [9, 9, 0]], float)
wt = np.array([[0, 9, 1], [9, 0, 9], [1, 9, 0]], float)
bars = T.rtd_barcode(w, wt)
life = bars[:, 1] - bars[:, 0]
check("RTD toy bar [1,9)", len(life[life > 0]) == 1 and np.allclose(bars[life > 0], [[1, 9]]))
check("RTD toy area gap", np.isclose(life.sum(), T.h0_area_gap(w, wt)))

# 5b. RTD toy with a cycle: w clusters {0,1},{2,3}; wt clusters {0,2},{1,3}.
#     min(w,wt) is the 4-cycle 0-1-3-2 at scale 1 -> one merge bar AND one cycle bar, both [1, 9)
w = np.array([[0, 1, 9, 9], [1, 0, 9, 9], [9, 9, 0, 1], [9, 9, 1, 0]], float)
wt = np.array([[0, 9, 1, 9], [9, 0, 9, 1], [1, 9, 0, 9], [9, 1, 9, 0]], float)
bars = T.rtd_barcode(w, wt)
check("RTD toy with cycle: two bars [1,9)", np.allclose(bars, [[1, 9], [1, 9]]))

# 6. RTD >= H0 area gap on random data, and grows when the pairing is destroyed
y = x + 0.05 * rng.normal(size=x.shape)
y /= np.linalg.norm(y, axis=1, keepdims=True)
dy = T.distance_matrix(y)
perm = rng.permutation(len(x))
dp = dy[perm][:, perm]
b = T.rtd_barcode(d, dy)
check("RTD >= H0 area gap", (b[:, 1] - b[:, 0]).sum() >= T.h0_area_gap(d, dy) - 1e-9)
check("RTD small for near-copy, large for shuffled", T.rtd(d, dy) < T.rtd(d, dp))

# 7. kNN overlap: identical = 1
check("kNN overlap identical", T.knn_overlap(d, d, 5) == 1.0)

# 8. persistent entropy of equal bars = log(n)
check("entropy of equal bars", np.isclose(T.persistent_entropy(np.array([[0, 1.0]] * 4))[0], np.log(4)))
print("all checks passed")
