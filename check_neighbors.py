"""Sanity check: do cover / text neighbours share genres? Also saves a picture.
Usage: python check_neighbors.py sample
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import sparse

K = 10
tag = sys.argv[1]
folder = Path("features") / tag
meta = pd.read_csv(folder / "metadata.csv")
genres = sparse.load_npz(folder / "genres.npz").tocsr()
features = {name: np.load(folder / f"{name}.npy") for name in ["image", "text"]}

def top_k(x, i, k):
    scores = x @ x[i]                  # cosine, since vectors are normalised
    scores[i] = -np.inf
    best = np.argpartition(-scores, k)[:k]
    return best[np.argsort(-scores[best])]

has_genre = np.flatnonzero(np.diff(genres.indptr) > 0)
rng = np.random.default_rng(42)
queries = rng.choice(has_genre, size=min(1000, len(has_genre)), replace=False)

def shares_genre(i, others):
    return ((genres[others] @ genres[i].T).toarray().ravel() > 0).mean()

print(f"Share of {K} neighbours with at least one genre in common:")
for name, x in features.items():
    print(f"  {name:6s} {np.mean([shares_genre(i, top_k(x, i, K)) for i in queries]):.1%}")
chance = np.mean([shares_genre(i, rng.choice(len(meta), 200)) for i in queries])
print(f"  random {chance:.1%}")

# Picture: each pair of rows = one query game; top row cover, bottom row text
W, H = 230, 108
picks = queries[:5]
sheet = Image.new("RGB", (W * 6 + 10, len(picks) * (H * 2 + 12)), "white")
draw = ImageDraw.Draw(sheet)
for q, i in enumerate(picks):
    for r, (name, x) in enumerate(features.items()):
        y = q * (H * 2 + 12) + r * H
        for col, j in enumerate([i, *top_k(x, i, 5)]):
            with Image.open(f"data/covers/{meta.AppID[j]}.jpg") as img:
                img.thumbnail((W, H))
                sheet.paste(img, (col * W + (10 if col else 0), y))
        draw.text((4, y + 4), name, fill="yellow")
sheet.save(f"neighbors_{tag}.png")
print(f"saved neighbors_{tag}.png")
