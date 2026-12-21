"""Colour histogram features (second image method).
Usage: python extract_colour.py sample
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

def histogram(appid):
    with Image.open(f"data/covers/{appid}.jpg") as img:
        hsv = np.asarray(img.convert("HSV")).reshape(-1, 3)
    h, _ = np.histogramdd(hsv, bins=(8, 4, 4), range=[(0, 256)] * 3)
    return np.sqrt(h.ravel() / h.sum()).astype("float32")     # unit length

folder = Path("features") / sys.argv[1]
ids = pd.read_csv(folder / "metadata.csv", usecols=["AppID"]).AppID
with ThreadPoolExecutor(8) as pool:
    np.save(folder / "colour.npy", np.vstack(list(tqdm(pool.map(histogram, ids), total=len(ids)))))
