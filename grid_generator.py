"""Three arrangements: original, random, similarity. Orders are cached.
Usage: python grid_generator.py sample image     (or: metadata image / metadata text)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

def chain(x):
    """Start at one item, then keep jumping to the most similar unused one."""
    order, used = [0], np.zeros(len(x), bool)
    used[0] = True
    for _ in range(len(x) - 1):
        scores = x @ x[order[-1]]
        scores[used] = -np.inf
        order.append(int(scores.argmax()))
        used[order[-1]] = True
    return np.array(order)

def similarity_order(x):
    """Cluster, order the clusters, then order the games inside each cluster."""
    k = max(2, int(len(x) ** 0.5 / 2))
    km = MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=42).fit(x)
    used = np.unique(km.labels_)
    order = []
    for c in used[chain(km.cluster_centers_[used])]:
        members = np.flatnonzero(km.labels_ == c)
        order.extend(members[chain(x[members])])
    return np.array(order)

def get_order(tag, kind, feature="image"):
    folder = Path("features") / tag
    n = len(np.load(folder / f"{feature}.npy", mmap_mode="r"))
    if kind == "original":
        return np.arange(n)
    if kind == "random":
        return np.random.default_rng(42).permutation(n)
    cache = folder / f"order_{feature}.npy"
    if not cache.exists():
        np.save(cache, similarity_order(np.load(folder / f"{feature}.npy")))
    return np.load(cache)

def render_page(ids, cols=10, w=160, h=75):
    rows = -(-len(ids) // cols)
    sheet = Image.new("RGB", (cols * w, rows * h), "black")
    for n, appid in enumerate(ids):
        with Image.open(f"data/covers/{appid}.jpg") as img:
            img.thumbnail((w, h))
            sheet.paste(img, (n % cols * w, n // cols * h))
    return sheet

if __name__ == "__main__":
    tag, feature = sys.argv[1], sys.argv[2]
    ids = pd.read_csv(f"features/{tag}/metadata.csv", usecols=["AppID"]).AppID.to_numpy()
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    for kind in ["original", "random", "similarity"]:
        order = get_order(tag, kind, feature)
        start = len(order) // 2 // 100 * 100       # a page from the middle
        render_page(ids[order[start:start + 100]]).save(out / f"{tag}_{feature}_{kind}.png")
        print("saved", kind)
