"""Shared paths and constants for the final project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

IMAGE_DIR = RAW / "val2017"
CAPTIONS_JSON = RAW / "annotations" / "captions_val2017.json"
INSTANCES_JSON = RAW / "annotations" / "instances_val2017.json"

SEED = 20261203          # master seed (fixed before looking at any result)
N_SAMPLE = 500           # points per point cloud (as in the proposal)
N_HELDOUT = 1000         # images never used to train the projection heads
N_CAPTIONS = 5           # captions kept per image (first 5 by annotation id)

IMAGE_MODEL = "torchvision resnet50 IMAGENET1K_V2"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

for p in (DATA, RESULTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
