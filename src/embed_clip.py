"""Step 2b: CLIP (ViT-B/32) image and text embeddings, as a second encoder pair.

CLIP's two encoders were trained jointly (400M image-text pairs) to put matching image/caption
pairs close together, so it is a "large-scale aligned" reference for the ResNet-50 / MiniLM pair.
Output: data/embeddings_clip.npz with img (N,512), txt (N,5,512), image_id (N,), L2-normalised.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from config import DATA, IMAGE_DIR, N_CAPTIONS, RESULTS

MODEL = "openai/clip-vit-base-patch32"


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def main():
    df = pd.read_csv(DATA / "coco_val_table.csv")
    model = CLIPModel.from_pretrained(MODEL).eval().to(device())
    proc = CLIPProcessor.from_pretrained(MODEL)
    t0 = time.time()
    img = []
    for s in range(0, len(df), 64):
        ims = [Image.open(IMAGE_DIR / f).convert("RGB") for f in df.file_name[s:s + 64]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(device())
        img.append(model.get_image_features(pixel_values=x).pooler_output.float().cpu().numpy())
    img = np.concatenate(img)
    t1 = time.time()
    texts = [df[f"caption_{k}"].iloc[i] for i in range(len(df)) for k in range(N_CAPTIONS)]
    txt = []
    for s in range(0, len(texts), 256):
        t = proc(text=texts[s:s + 256], return_tensors="pt", padding=True, truncation=True).to(device())
        txt.append(model.get_text_features(**t).pooler_output.float().cpu().numpy())
    txt = np.concatenate(txt).reshape(len(df), N_CAPTIONS, -1)
    t2 = time.time()
    l2 = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    np.savez_compressed(DATA / "embeddings_clip.npz", img=l2(img).astype(np.float32),
                        txt=l2(txt).astype(np.float32), image_id=df.image_id.values)
    info = {"model": MODEL, "device": device(), "image_seconds": round(t1 - t0, 1),
            "text_seconds": round(t2 - t1, 1), "img_shape": list(img.shape), "txt_shape": list(txt.shape)}
    (RESULTS / "embedding_info_clip.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
