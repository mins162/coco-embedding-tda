"""Step 2: extract frozen embeddings for every image and every caption.

Image: torchvision ResNet-50 (ImageNet weights), global-average-pooled 2048-D feature (fc removed).
Text : sentence-transformers all-MiniLM-L6-v2, mean-pooled 384-D sentence embedding.
Both are L2-normalised. No training happens here.
Output: data/embeddings.npz with img (N,2048), txt (N,5,384), image_id (N,)
"""
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from torchvision.models import resnet50, ResNet50_Weights

from config import DATA, IMAGE_DIR, N_CAPTIONS, RESULTS, TEXT_MODEL


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def embed_images(files, batch=64):
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device())
    tf = weights.transforms()
    out = []
    for s in range(0, len(files), batch):
        x = torch.stack([tf(Image.open(IMAGE_DIR / f).convert("RGB")) for f in files[s:s + batch]])
        out.append(model(x.to(device())).float().cpu().numpy())
        print(f"  images {min(s + batch, len(files))}/{len(files)}", end="\r")
    print()
    return np.concatenate(out)


def embed_texts(texts):
    model = SentenceTransformer(TEXT_MODEL, device=device())
    return model.encode(texts, batch_size=256, convert_to_numpy=True, normalize_embeddings=False,
                        show_progress_bar=False)


def l2(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main():
    df = pd.read_csv(DATA / "coco_val_table.csv")
    t0 = time.time()
    img = embed_images(df.file_name.tolist())
    t1 = time.time()
    texts = [df[f"caption_{k}"].iloc[i] for i in range(len(df)) for k in range(N_CAPTIONS)]
    txt = embed_texts(texts).reshape(len(df), N_CAPTIONS, -1)
    t2 = time.time()

    np.savez_compressed(DATA / "embeddings.npz", img=l2(img).astype(np.float32),
                        txt=l2(txt).astype(np.float32), image_id=df.image_id.values,
                        img_raw_min=img.min())
    env = {
        "device": device(), "python": platform.python_version(), "torch": torch.__version__,
        "image_seconds": round(t1 - t0, 1), "text_seconds": round(t2 - t1, 1),
        "img_shape": list(img.shape), "txt_shape": list(txt.shape),
        "img_feature_min": float(img.min()), "img_feature_frac_zero": float((img == 0).mean()),
    }
    (RESULTS / "embedding_info.json").write_text(json.dumps(env, indent=2))
    print(env)


if __name__ == "__main__":
    main()
