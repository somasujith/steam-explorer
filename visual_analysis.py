"""Which genres do covers signal, and are covers matched by their title words?
Usage: python visual_analysis.py metadata
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

K = 10
folder = Path("features") / sys.argv[1]
names = pd.read_csv(folder / "metadata.csv", usecols=["Name"]).Name.fillna("")
genres = sparse.load_npz(folder / "genres.npz").tocsc()
labels = pd.read_csv(folder / "genres_labels.csv").iloc[:, 0].tolist()
STOP = {"the", "and", "for", "of"}
words = [set(re.findall(r"[^\W\d_]{3,}", s.lower())) - STOP for s in names]
has = {g: genres[:, j].toarray().ravel() > 0 for j, g in enumerate(labels)}

rng = np.random.default_rng(42)
queries = rng.choice(len(names), min(3000, len(names)), replace=False)

def neighbours(x):
    found = []
    for s in range(0, len(queries), 200):
        q = queries[s:s + 200]
        scores = x[q] @ x.T
        scores[np.arange(len(q)), q] = -np.inf
        found.append(np.argpartition(-scores, K, axis=1)[:, :K])
    return np.vstack(found)

results = {m: neighbours(np.load(folder / f"{m}.npy")) for m in ["image", "text"]}
results["random"] = rng.integers(0, len(names), (len(queries), K))

print("Neighbours sharing a title word with the query:")
for m, nb in results.items():
    share = np.mean([[bool(words[q] & words[j]) for j in row] for q, row in zip(queries, nb)])
    print(f"  {m:6s} {share:.1%}")

table = []
for g, flag in has.items():
    rows = flag[queries]
    if rows.sum() >= 50:
        base = flag.mean()
        table.append({"genre": g, "queries": rows.sum(), "base": base,
                      "image": flag[results["image"][rows]].mean(),
                      "text": flag[results["text"][rows]].mean()})
t = pd.DataFrame(table)
t["image_lift"] = t.image / t.base
t["text_lift"] = t.text / t.base
t = t.sort_values("image_lift", ascending=False)
t.to_csv(folder / "genre_signal.csv", index=False)
print(t.round(2).to_string(index=False))
