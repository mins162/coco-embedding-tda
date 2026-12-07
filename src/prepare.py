"""Step 1: build the image/caption table from COCO 2017 val.

Output: data/coco_val_table.csv with one row per image:
  image_id, file_name, caption_0..caption_4, supercategory, split (heldout/train),
  main_sample (True for the 500 images of the main analysis).
"""
import json

import numpy as np
import pandas as pd

from config import CAPTIONS_JSON, INSTANCES_JSON, DATA, SEED, N_SAMPLE, N_HELDOUT, N_CAPTIONS


def main():
    caps = json.loads(CAPTIONS_JSON.read_text())
    inst = json.loads(INSTANCES_JSON.read_text())

    images = {im["id"]: im["file_name"] for im in caps["images"]}

    by_img = {}
    for a in sorted(caps["annotations"], key=lambda a: a["id"]):
        by_img.setdefault(a["image_id"], []).append(" ".join(a["caption"].split()))

    # dominant supercategory = supercategory with the largest total object area
    cat_super = {c["id"]: c["supercategory"] for c in inst["categories"]}
    area = {}
    for a in inst["annotations"]:
        key = (a["image_id"], cat_super[a["category_id"]])
        area[key] = area.get(key, 0.0) + a["area"]
    dominant = {}
    for (iid, sc), ar in area.items():
        if ar > dominant.get(iid, ("", -1))[1]:
            dominant[iid] = (sc, ar)

    rows = []
    for iid in sorted(images):
        c = by_img.get(iid, [])
        if len(c) < N_CAPTIONS:
            continue
        row = {"image_id": iid, "file_name": images[iid]}
        for k in range(N_CAPTIONS):
            row[f"caption_{k}"] = c[k]
        row["n_captions_available"] = len(c)
        row["supercategory"] = dominant.get(iid, ("none", 0))[0]
        rows.append(row)
    df = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(df))
    heldout = perm[:N_HELDOUT]
    df["split"] = "train"
    df.loc[df.index[heldout], "split"] = "heldout"
    df["main_sample"] = False
    df.loc[df.index[heldout[:N_SAMPLE]], "main_sample"] = True

    out = DATA / "coco_val_table.csv"
    df.to_csv(out, index=False)
    print(f"images with >= {N_CAPTIONS} captions: {len(df)} / {len(images)}")
    print(df["split"].value_counts().to_dict(), "main sample:", int(df["main_sample"].sum()))
    print("supercategory counts (main sample):")
    print(df.loc[df.main_sample, "supercategory"].value_counts().to_dict())
    print("example:", df.loc[df.image_id == 324158, ["image_id", "caption_0"]].to_dict("records"))
    print("saved", out)


if __name__ == "__main__":
    main()
