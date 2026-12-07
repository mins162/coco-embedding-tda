"""Step 4: alignment experiment.

Both encoders stay frozen.  Two linear projection heads (2048->256 for images, 384->256 for
captions) are trained with the symmetric InfoNCE (CLIP) loss on the 4,000 *training* images,
which are disjoint from the 1,000 held-out images (the 500-image main sample is inside the
held-out set).  The same topological comparison as in analysis.py is then repeated on the
projected main sample at several training checkpoints.  Epoch 0 (untrained random heads)
is the control that separates "effect of projecting to 256-D" from "effect of alignment".
"""
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import tda_utils as T
from analysis import KS, knn_label_accuracy, load, pairing_measures, scaled
from config import RESULTS, SEED
from ph_cache import diagrams

DIM = 256
EPOCHS = 40
BATCH = 256
LR = 1e-3
CHECKPOINTS = (0, 1, 3, 10, 40)   # 0 = untrained random heads (control)
SEEDS = (0, 1, 2)          # full checkpoint analysis for seed 0, final checkpoint for the rest


class Heads(torch.nn.Module):
    def __init__(self, di, dt):
        super().__init__()
        self.img = torch.nn.Linear(di, DIM, bias=False)
        self.txt = torch.nn.Linear(dt, DIM, bias=False)
        self.logit_scale = torch.nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def forward(self, xi, xt):
        return F.normalize(self.img(xi), dim=-1), F.normalize(self.txt(xt), dim=-1)


def info_nce(zi, zt, scale):
    logits = scale.exp().clamp(max=100) * zi @ zt.T
    y = torch.arange(len(zi))
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def retrieval(zi, zt):
    """Image->text and text->image Recall@1/5 within the evaluation set."""
    s = zi @ zt.T
    n = len(s)
    rank_i2t = (s > s[np.arange(n), np.arange(n)][:, None]).sum(1)
    rank_t2i = (s.T > s[np.arange(n), np.arange(n)][:, None]).sum(1)
    return {"i2t_R@1": float((rank_i2t < 1).mean()), "i2t_R@5": float((rank_i2t < 5).mean()),
            "t2i_R@1": float((rank_t2i < 1).mean()), "t2i_R@5": float((rank_t2i < 5).mean())}


def evaluate(tag, zi, zt, labels, gI0, gT0, dI0, dT0):
    dI, dT = scaled(zi), scaled(zt)
    gI, gT = diagrams(dI, f"{tag}_img"), diagrams(dT, f"{tag}_txt")
    return {
        **retrieval(zi, zt),
        **{"img_vs_txt_" + a: b for a, b in T.diagram_distances(gI, gT).items()},
        # full RTD is too slow on some projected spaces (>30 min); its H0 part is exact and cheap
        **{"img_vs_txt_" + a: b for a, b in pairing_measures(dI, dT, rtd=False).items()},
        # how much each modality's own topology moved relative to the frozen space
        **{"img_vs_frozenimg_" + a: b for a, b in T.diagram_distances(gI0, gI).items()},
        **{"txt_vs_frozentxt_" + a: b for a, b in T.diagram_distances(gT0, gT).items()},
        "img_vs_frozenimg_knn_overlap@10": T.knn_overlap(dI0, dI, 10),
        "txt_vs_frozentxt_knn_overlap@10": T.knn_overlap(dT0, dT, 10),
        **{"img_" + a: b for a, b in T.summary(gI).items()},
        **{"txt_" + a: b for a, b in T.summary(gT).items()},
        "img_knn_supercat@10": knn_label_accuracy(dI, labels),
        "txt_knn_supercat@10": knn_label_accuracy(dT, labels),
    }


def main():
    t0 = time.time()
    df, img, txt = load()
    tr = np.flatnonzero(df.split.values == "train")
    main_idx = np.flatnonzero(df.main_sample.values)
    val_idx = np.flatnonzero((df.split.values == "heldout") & ~df.main_sample.values)
    labels = df.supercategory.values[main_idx]

    Xi, Xt = torch.tensor(img), torch.tensor(txt)
    dI0, dT0 = scaled(img[main_idx]), scaled(txt[main_idx, 0])
    gI0, gT0 = diagrams(dI0, "main_img"), diagrams(dT0, "main_txt0")

    rows, curves = [], []
    for seed in SEEDS:
        torch.manual_seed(SEED + seed)
        gen = np.random.default_rng(SEED + seed)
        model = Heads(img.shape[1], txt.shape[2])
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        states, best = {}, (-1.0, None)
        for ep in range(EPOCHS + 1):
            if ep > 0:
                model.train()
                order = gen.permutation(tr)
                cap = gen.integers(0, txt.shape[1], len(order))
                losses = []
                for s in range(0, len(order), BATCH):
                    b, c = order[s:s + BATCH], cap[s:s + BATCH]
                    zi, zt = model(Xi[b], Xt[b, c])
                    loss = info_nce(zi, zt, model.logit_scale)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                with torch.no_grad():
                    model.eval()
                    vi, vt = model(Xi[val_idx], Xt[val_idx, 0])
                    vr = retrieval(vi.numpy(), vt.numpy())
                    curves.append({"seed": seed, "epoch": ep, "train_loss": float(np.mean(losses)),
                                   **{"val_" + a: b for a, b in vr.items()}})
                    # model selection on the validation images only (never on the main sample)
                    score = vr["i2t_R@1"] + vr["t2i_R@1"]
                    if score > best[0]:
                        best = (score, ep)
                        states["best"] = copy.deepcopy(model.state_dict())
            if ep in CHECKPOINTS:
                states[ep] = copy.deepcopy(model.state_dict())

        # seed 0: every checkpoint + best; other seeds: random heads (epoch 0) + best
        todo = [(ep, states[ep]) for ep in CHECKPOINTS] if seed == 0 else [(0, states[0])]
        todo.append(("best", states["best"]))
        for ep, st in todo:
            model.load_state_dict(st)
            model.eval()
            with torch.no_grad():
                zi, zt = model(Xi[main_idx], Xt[main_idx, 0])
            zi, zt = zi.numpy().astype(np.float64), zt.numpy().astype(np.float64)
            res = evaluate(f"align_s{seed}_ep{ep}", zi, zt, labels, gI0, gT0, dI0, dT0)
            rows.append({"seed": seed, "epoch": ep if ep != "best" else best[1],
                         "checkpoint": "best_val" if ep == "best" else f"epoch_{ep}", **res})
            print(f"seed {seed} {rows[-1]['checkpoint']} (epoch {rows[-1]['epoch']}): R@1 {res['i2t_R@1']:.3f} "
                  f"kNN@10 {res['img_vs_txt_knn_overlap@10']:.3f} D0 {res['img_vs_txt_H0_cross_discrepancy']:.2f} "
                  f"H0-W {res['img_vs_txt_H0_wasserstein']:.2f} ({time.time() - t0:.0f}s)", flush=True)
            if seed == 0 and ep == "best":
                np.savez_compressed(RESULTS / "aligned_main_seed0.npz", img=zi, txt=zt, epoch=best[1])

    pd.DataFrame(rows).to_csv(RESULTS / "alignment.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "alignment_training_curve.csv", index=False)
    # frozen-space retrieval is undefined (different dimensions), so it is not reported.
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
