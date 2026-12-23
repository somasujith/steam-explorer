"""Compare image, colour and text neighbours, and list example pairs for the report.
Usage: python compare_methods.py metadata
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

K = 10
folder = Path("features") / sys.argv[1]
meta = pd.read_csv(folder / "metadata.csv", low_memory=False)
names = meta.Name.fillna("").astype(str)
G = sparse.load_npz(folder / "genres.npz").tocsr()
X = {m: np.load(folder / f"{m}.npy") for m in ["image", "colour", "text"]
     if (folder / f"{m}.npy").exists()}

STOP = {"the", "and", "for", "of"}
words = [set(re.findall(r"[^\W\d_]{3,}", s.lower())) - STOP for s in names]
rng = np.random.default_rng(42)
has_genre = np.flatnonzero(np.diff(G.indptr) > 0)
queries = rng.choice(has_genre, min(3000, len(has_genre)), replace=False)

def neighbours(mats):
    """Top-K rows per query, best first, using the mean cosine of the given matrices."""
    rows, scores = [], []
    for s in range(0, len(queries), 200):
        q = queries[s:s + 200]
        sim = sum(m[q] @ m.T for m in mats) / len(mats)
        sim[np.arange(len(q)), q] = -np.inf
        top = np.argpartition(-sim, K, axis=1)[:, :K]
        order = np.argsort(-np.take_along_axis(sim, top, 1), axis=1)
        top = np.take_along_axis(top, order, 1)
        rows.append(top)
        scores.append(np.take_along_axis(sim, top, 1))
    return np.vstack(rows), np.vstack(scores)

def genre_share(nb):
    return np.mean([((G[row] @ G[q].T).toarray() > 0).mean() for q, row in zip(queries, nb)])

def word_share(nb):
    return np.mean([[bool(words[q] & words[j]) for j in row] for q, row in zip(queries, nb)])

runs = {m: neighbours([X[m]]) for m in X}
if "image" in X and "text" in X:
    runs["image+text"] = neighbours([X["image"], X["text"]])
runs["random"] = (rng.integers(0, len(meta), (len(queries), K)), None)

print(f"Averages over {len(queries)} random games, {K} nearest neighbours each")
print(f"{'method':12s} {'shares a genre':>15s} {'shares a title word':>20s}")
for m, (nb, _) in runs.items():
    print(f"{m:12s} {genre_share(nb):15.1%} {word_share(nb):20.1%}")

genre_text = meta.Genres.fillna("")
def line(q, j, note):
    return f"  {names[q][:32]:32s} | {genre_text[q][:28]:28s} -> {names[j][:32]:32s} | {genre_text[j][:28]:28s} | {note}"

nb, sc = runs["image"]
print("\nCovers that look alike but share no genre (best image match per game):")
found = [(sc[n, 0], line(q, nb[n, 0], f"image {sc[n, 0]:.2f}"))
         for n, q in enumerate(queries)
         if (G[nb[n, 0]] @ G[q].T).toarray()[0, 0] == 0 and not words[q] & words[nb[n, 0]]]
for _, text in sorted(found, reverse=True)[:8]:
    print(text)

nb, sc = runs["text"]
print("\nSimilar descriptions but very different covers:")
found = []
for n, q in enumerate(queries):
    j = nb[n, 0]
    if sc[n, 0] >= 0.8:
        found.append((float(X["image"][q] @ X["image"][j]), line(q, j, f"text {sc[n, 0]:.2f}, image {X['image'][q] @ X['image'][j]:.2f}")))
for _, text in sorted(found)[:8]:
    print(text)
