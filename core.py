"""Shared logic for the Gradio and Streamlit apps."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from grid_generator import get_order

class Explorer:
    def __init__(self, tag):
        folder = Path("features") / tag
        self.tag = tag
        self.meta = pd.read_csv(folder / "metadata.csv", low_memory=False)
        self.features = {f: np.load(folder / f"{f}.npy")
                         for f in ["image", "text", "colour"]
                         if (folder / f"{f}.npy").exists()}
        self.genres = sparse.load_npz(folder / "genres.npz").tocsr()

    def page(self, arrangement, feature, page, size=100):
        """Row numbers of the games on one grid page."""
        order = get_order(self.tag, arrangement, feature)
        page = min(max(int(page), 1), (len(order) - 1) // size + 1)
        return order[(page - 1) * size: page * size].tolist()

    def similar(self, i, method, k=20):
        """Top-k (row, score). 'combined' averages image, text and genre similarity."""
        def scores_for(name):
            if name == "genres":
                return (self.genres @ self.genres[i].T).toarray().ravel()
            x = self.features[name]
            return x @ x[i]
        if method == "combined":
            scores = sum(scores_for(n) for n in ["image", "text", "genres"]) / 3
        else:
            scores = scores_for(method).copy()
        scores[i] = -np.inf
        best = np.argsort(-scores)[:k]
        return [(int(j), float(scores[j])) for j in best]

    def search(self, query):
        hits = self.meta.Name.fillna("").str.contains(query, case=False, regex=False)
        return np.flatnonzero(hits.to_numpy())[:100].tolist()

    def cover(self, i):
        return str(Path("data/covers") / f"{self.meta.AppID[i]}.jpg")

    def details(self, i):
        g = self.meta.iloc[i]
        lines = [f"### {g['Name']}",
                 f"**AppID:** {g['AppID']}  |  **Released:** {g['Release date']}  |  **Price:** ${g['Price']}",
                 f"**Genres:** {g['Genres']}",
                 f"**Tags:** {g['Tags'] if pd.notna(g['Tags']) else 'none'}"]
        if pd.notna(g.get("positive_ratio")):
            lines.append(f"**Positive reviews:** {g['positive_ratio']:.0%} of {int(g['review_count'])}")
        lines.append(str(g["About the game"])[:600] + "...")
        return "\n\n".join(lines)
