"""Do H1 loops mark *missing combinations of concepts*?  An automatic, cherry-pick-free test.

For each of the 20 longest loops per space (representatives as in holes.py) and for 100
control point sets of the same size and radius per loop:

* concepts: nouns (WordNet first sense is a noun) mentioned in >= 2 of an image's 5 COCO
  captions; generic words and words in > 10 % of images are dropped.
* hub share: the largest fraction of the set's scenes that share one concept.  A loop goes
  *around* its centre, so it should have no concept shared by most of its scenes.
* ring test (loops only): mean concept Jaccard of ring-adjacent scenes vs random orderings of
  the same scenes (1,000 permutations).
* combination sentence (caption spaces M and Ct): from the 3 mutually farthest scenes of the set
  take each scene's most specific concept that it shares with another scene of the set, write
  "A {a}, a {b} and a {c}." and embed it with the space's own text encoder.  We measure its
  distance to the set's centre in units of the set's radius, and whether it lands closer to the
  centre than every real COCO caption (25,000) outside the set.  Single-concept sentences
  "A {a}." are measured the same way.  Exactly the same rule is applied to the controls.

Outputs: results/missing_combos_loops.csv, results/missing_combos_controls.csv,
         results/missing_combos_summary.csv, figures/fig13_missing_combos.png,
         figures/slides/s_combo.png
"""
import re
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from nltk.corpus import wordnet as wn
from scipy.stats import mannwhitneyu
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

import tda_utils as T
from analysis import load
from config import DATA, FIGURES, RESULTS, SEED
from holes import hole_ratio, nrm, top_loops

N_LOOPS, N_CTRL, N_PERM = 20, 100, 1000
NAMES = {"R": "ResNet-50 image", "M": "MiniLM caption", "Ci": "CLIP image", "Ct": "CLIP caption"}
COLORS = {"R": "#2F6DB5", "M": "#D9822B", "Ci": "#2F6DB5", "Ct": "#D9822B"}
STOP = set("""man men woman women person people group picture image photo view top front side couple
lot lots bunch background area day thing things kind piece pieces way something someone one two three
four several many some other next near close up down back while it its their there this that these
those""".split())


# ---------------------------------------------------------------- concepts
class Concepts:
    def __init__(self, captions):
        self.cache = {}
        per_cap = [[self.parse(c) for c in row] for row in captions]
        union = [set().union(*r) for r in per_cap]
        node = [{w for w, n in Counter(w for s in r for w in s).items() if n >= 2} for r in per_cap]
        self.df = Counter(w for s in union for w in s)
        common = {w for w, n in self.df.items() if n / len(union) > 0.10}
        self.node = [s - common for s in node]

    def lemma(self, w):
        if w not in self.cache:
            out = None
            if w not in STOP and len(w) > 2:
                syn = wn.synsets(w)
                if syn and syn[0].pos() == "n":
                    out = wn.morphy(w, "n") or w
                    out = None if out in STOP else out
            self.cache[w] = out
        return self.cache[w]

    def parse(self, c):
        return {l for w in re.findall(r"[a-z]+", str(c).lower()) if (l := self.lemma(w))}

    def hub_share(self, idx):
        cnt = Counter(w for i in idx for w in self.node[i])
        return max(cnt.values()) / len(idx) if cnt else 0.0

    def ring_test(self, idx, rng):
        sets = [self.node[i] for i in idx]
        jac = np.array([[len(a & b) / len(a | b) if a | b else 0.0 for b in sets] for a in sets])

        def score(order):
            return np.mean([jac[order[i], order[(i + 1) % len(order)]] for i in range(len(order))])
        real = score(np.arange(len(idx)))
        null = np.array([score(rng.permutation(len(idx))) for _ in range(N_PERM)])
        return real, (null >= real).mean(), (real - null.mean()) / (null.std() + 1e-12)

    def combo(self, idx, x_set):
        """3 mutually farthest scenes -> each one's most specific concept shared within the set."""
        d = T.distance_matrix(x_set)
        k = len(idx)
        best, trip = -1, None
        for a in range(k):
            for b in range(a + 1, k):
                for c in range(b + 1, k):
                    m = min(d[a, b], d[b, c], d[a, c])
                    if m > best:
                        best, trip = m, (a, b, c)
        cnt = Counter(w for i in idx for w in self.node[i])
        chosen = []
        for j in trip:
            cands = sorted((w for w in self.node[idx[j]] if cnt[w] >= 2 and w not in chosen),
                           key=lambda w: self.df[w])
            if not cands:
                return None
            chosen.append(cands[0])
        return chosen


def sentence(words):
    a, b, c = words
    return f"A {a}, a {b} and a {c}."


# ---------------------------------------------------------------- encoders
class Encoders:
    def __init__(self):
        self.minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def __call__(self, space, texts):
        if space == "M":
            return nrm(self.minilm.encode(texts, batch_size=256, normalize_embeddings=True).astype(np.float64))
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                t = self.proc(text=texts[i:i + 256], return_tensors="pt", padding=True)
                out.append(self.clip.get_text_features(**t).pooler_output.numpy())
        return nrm(np.concatenate(out).astype(np.float64))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED + 17)
    df, img, txt = load()
    m = np.flatnonzero(df.main_sample.values)
    z = np.load(DATA / "embeddings_clip.npz")
    first = {"R": img, "M": txt[:, 0], "Ci": z["img"], "Ct": z["txt"][:, 0]}
    corpora = {"R": img, "Ci": z["img"], "M": txt, "Ct": z["txt"]}
    C = Concepts(df[[f"caption_{i}" for i in range(5)]].fillna("").values)
    enc = Encoders()
    print("concepts + encoders ready", f"{time.time() - t0:.0f}s", flush=True)

    loop_rows, ctrl_rows = [], []
    for k in first:
        x = nrm(first[k].astype(np.float64))[m]
        Cp = corpora[k]
        if Cp.ndim == 3:
            corpus, cimg = nrm(Cp.reshape(-1, Cp.shape[-1]).astype(np.float64)), np.repeat(np.arange(len(Cp)), Cp.shape[1])
        else:
            corpus, cimg = nrm(Cp.astype(np.float64)), np.arange(len(Cp))
        D = T.distance_matrix(x)
        jobs = []  # (row dict, member indices in sample, set vectors)
        for lp in top_loops(x, N_LOOPS):
            p = np.array(lp["nodes"])
            h, r, cen = hole_ratio(x[p], m[p], corpus, cimg)
            real, pval, zr = C.ring_test(m[p], rng)
            row = {"space": k, "loop_rank": lp["rank"], "n_points": len(p), "persistence": lp["persistence"],
                   "hole_ratio": h, "hub_share": C.hub_share(m[p]), "ring_jaccard": real, "ring_p": pval, "ring_z": zr}
            jobs.append((row, p, cen, r, "loop"))
            n_ok, tries = 0, 0
            while n_ok < N_CTRL and tries < 500000:
                tries += 1
                a = rng.integers(len(x))
                s = rng.choice(np.argsort(D[a])[: rng.integers(len(p) + 2, 120)], len(p), replace=False)
                S = x[s]
                cs = nrm(S.mean(0))
                rs = np.linalg.norm(S - cs, axis=1).mean()
                if abs(rs - r) < 0.03 * r:
                    hs, _, _ = hole_ratio(S, m[s], corpus, cimg)
                    jobs.append(({"space": k, "loop_rank": lp["rank"], "ctrl": n_ok, "n_points": len(p),
                                  "hole_ratio": hs, "hub_share": C.hub_share(m[s])}, s, cs, rs, "ctrl"))
                    n_ok += 1
        # combination sentences (caption spaces only: the sentence is embedded by that space's encoder)
        if k in ("M", "Ct"):
            texts, owners = [], []
            for j, (row, p, cen, r, kind) in enumerate(jobs):
                w = C.combo(m[p], x[p])
                row["combo_words"] = " | ".join(w) if w else ""
                if w:
                    texts += [sentence(w)] + [f"A {v}." for v in w]
                    owners.append(j)
            E = enc(k, texts).reshape(len(owners), 4, -1)
            for j, e in zip(owners, E):
                row, p, cen, r, kind = jobs[j]
                dist = np.linalg.norm(e - cen, axis=1) / r
                row["combo_ratio"] = dist[0]
                row["single_ratio_min"] = dist[1:].min()
                row["combo_beats_all_real"] = bool(dist[0] < row["hole_ratio"])
        for row, p, cen, r, kind in jobs:
            (loop_rows if kind == "loop" else ctrl_rows).append(row)
        print(k, "done", f"{time.time() - t0:.0f}s", flush=True)

    L, Cr = pd.DataFrame(loop_rows), pd.DataFrame(ctrl_rows)
    L.to_csv(RESULTS / "missing_combos_loops.csv", index=False)
    Cr.to_csv(RESULTS / "missing_combos_controls.csv", index=False)

    summ = []
    for k in first:
        l, c = L[L.space == k], Cr[Cr.space == k]
        row = {"space": k, "n_loops": len(l),
               "hub_loop_median": l.hub_share.median(), "hub_ctrl_median": c.hub_share.median(),
               "hub_mwu_p": mannwhitneyu(l.hub_share, c.hub_share, alternative="less").pvalue,
               "ring_sig_loops": int((l.ring_p < 0.05).sum()), "ring_z_mean": l.ring_z.mean()}
        if "combo_ratio" in l and l.combo_ratio.notna().any():
            lc, cc = l.dropna(subset=["combo_ratio"]), c.dropna(subset=["combo_ratio"])
            row.update({"combo_n_loops": len(lc),
                        "combo_ratio_loop_median": lc.combo_ratio.median(), "combo_ratio_ctrl_median": cc.combo_ratio.median(),
                        "combo_inside_ring_loop": (lc.combo_ratio < 1).mean(), "combo_inside_ring_ctrl": (cc.combo_ratio < 1).mean(),
                        "combo_beats_real_loop": lc.combo_beats_all_real.mean(), "combo_beats_real_ctrl": cc.combo_beats_all_real.mean(),
                        "single_ratio_loop_median": lc.single_ratio_min.median(),
                        "combo_vs_ctrl_mwu_p": mannwhitneyu(lc.combo_ratio - lc.hole_ratio, cc.combo_ratio - cc.hole_ratio,
                                                            alternative="less").pvalue})
        summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(RESULTS / "missing_combos_summary.csv", index=False)
    print(S.round(4).T.to_string())

    # ---------------------------------------------------------------- figures
    def ring_panel(ax, big=False):
        fs = 15 if big else 9
        for i, k in enumerate(first):
            l = L[L.space == k]
            ax.scatter(np.full(len(l), i) + rng.uniform(-0.12, 0.12, len(l)), l.ring_z,
                       color=COLORS[k], s=40 if big else 20, zorder=3)
            ax.text(i, ax.get_ylim()[1] if False else 9.3, f"{int((l.ring_p < 0.05).sum())}/20", ha="center",
                    fontsize=fs, weight="bold")
        ax.axhline(1.645, color="#d1495b", ls="--", lw=1.5)
        ax.text(3.45, 1.8, "p = 0.05", color="#d1495b", fontsize=fs - 2, ha="right")
        ax.set_ylim(-2.5, 10)
        ax.set_xticks(range(4), [NAMES[k].replace(" ", "\n", 1) for k in first], fontsize=fs - 2)
        ax.set_ylabel("ring test z\n(adjacent scenes share concepts)", fontsize=fs)

    def combo_panel(ax, big=False):
        fs = 15 if big else 9
        for i, k in enumerate(["M", "Ct"]):
            l, c = L[L.space == k].dropna(subset=["combo_ratio"]), Cr[Cr.space == k].dropna(subset=["combo_ratio"])
            b = ax.boxplot([c.combo_ratio - c.hole_ratio], positions=[i - 0.18], widths=0.3, patch_artist=True, showfliers=False)
            b["boxes"][0].set_facecolor("0.85")
            v = l.combo_ratio - l.hole_ratio
            ax.scatter(np.full(len(v), i + 0.18) + rng.uniform(-0.06, 0.06, len(v)), v, color=COLORS[k], s=18, zorder=3)
        ax.axhline(0, color="#d1495b", ls="--", lw=1.5)
        ax.set_xticks([0, 1], [NAMES["M"], NAMES["Ct"]], fontsize=fs - 2)
        ax.set_ylabel("generated sentence − nearest real caption\n(distance to centre / radius)", fontsize=fs)
        ax.set_title("Automatic combination sentences: loops (dots) vs controls (boxes)", fontsize=fs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ring_panel(axes[0])
    axes[0].set_title("Loops are rings of meaning (1,000 random orders per loop)", fontsize=9)
    combo_panel(axes[1])
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_missing_combos.png", dpi=150)
    plt.close(fig)
    with plt.rc_context({"font.size": 14}):
        fig, ax = plt.subplots(figsize=(9, 5.4))
        ring_panel(ax, big=True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIGURES / "slides" / "s_ring_test.png", dpi=150, transparent=True)
        plt.close(fig)

    # concept ring: loop scenes with the concepts shared by neighbouring scenes written on the edges
    import json
    import textwrap
    from loops import thumb
    loops = json.loads((RESULTS / "loops.json").read_text())
    pos = {iid: i for i, iid in enumerate(df.image_id)}
    for space, rank in [("M", 2), ("Ct", 1), ("R", 1)]:
        lp = next(l for l in loops if l["space"] == space and l["rank"] == rank)
        idx = [pos[n["image_id"]] for n in lp["nodes"]]
        k = len(idx)
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.axis("off")
        ang = np.pi / 2 - 2 * np.pi * np.arange(k) / k
        xy = np.c_[np.cos(ang), np.sin(ang)]
        r_img = 0.2 if k <= 8 else 0.15
        for i in range(k):
            j = (i + 1) % k
            closing = i == k - 1
            ax.plot(*zip(xy[i], xy[j]), color="#d1495b" if closing else COLORS[space], lw=4 if closing else 2.5,
                    ls="--" if closing else "-", zorder=1)
            shared = sorted(C.node[idx[i]] & C.node[idx[j]], key=lambda w: C.df[w])[:2]
            if shared:
                mid = (xy[i] + xy[j]) / 2 * 0.80
                ax.text(*mid, "\n".join(shared), ha="center", va="center", fontsize=17 if k <= 8 else 14,
                        weight="bold", color="#14213D", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.25", fc="#FCE9C8", ec="none"))
        for i, ii in enumerate(idx):
            x0, y0 = xy[i]
            ax.imshow(thumb(df.file_name[ii]), extent=(x0 - r_img, x0 + r_img, y0 - r_img, y0 + r_img), zorder=2)
        fig.savefig(FIGURES / "slides" / f"s_ring_{space}_{rank + 1}.png", dpi=150, transparent=True)
        fig.savefig(FIGURES / f"fig14_concept_ring_{space}_{rank + 1}.png", dpi=150)
        plt.close(fig)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
