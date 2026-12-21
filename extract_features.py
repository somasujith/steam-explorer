"""Step 3: image, text and genre/tag features, all in the same row order.
Usage: python extract_features.py sample.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import sparse
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

COVERS = Path("data/covers")
NOT_CONTENT = {"Indie", "Casual", "Early Access", "Free To Play"}

def pad_square(img):
    """CLIP crops to a square; padding keeps the sides (and titles) of wide covers."""
    side = max(img.size)
    canvas = Image.new("RGB", (side, side))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas

class Covers(Dataset):
    def __init__(self, ids, preprocess):
        self.ids, self.preprocess = ids, preprocess
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        with Image.open(COVERS / f"{self.ids[i]}.jpg") as img:
            return self.preprocess(pad_square(img.convert("RGB")))

def image_features(ids, out, device):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai")
    model = model.to(device).eval()
    parts = out / "image_parts"
    parts.mkdir(exist_ok=True)
    done = []
    for start in range(0, len(ids), 10000):          # checkpoint every 10k
        part = parts / f"{start:06d}.npy"
        if not part.exists():
            loader = DataLoader(Covers(ids[start:start + 10000], preprocess),
                                batch_size=128, num_workers=4)
            vectors = []
            with torch.inference_mode():
                for batch in tqdm(loader, desc=f"images from {start}"):
                    with torch.autocast(device, enabled=device == "cuda"):
                        v = model.encode_image(batch.to(device))
                    vectors.append(normalize(v.float().cpu().numpy()))
            np.save(part, np.vstack(vectors).astype("float32"))
        done.append(np.load(part))
    return np.vstack(done)

def text_features(texts, device):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    return model.encode(texts, batch_size=128, normalize_embeddings=True,
                        show_progress_bar=True).astype("float32")

def multi_hot(column, drop=frozenset()):
    lists = [[x.strip() for x in s.split(",") if x.strip() and x.strip() not in drop]
             for s in column.fillna("")]
    mlb = MultiLabelBinarizer(sparse_output=True)
    matrix = mlb.fit_transform(lists).astype("float32")
    return matrix, list(mlb.classes_)

if __name__ == "__main__":
    source = Path(sys.argv[1])
    out = Path("features") / source.stem
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(source)
    df = df[df["AppID"].map(lambda a: (COVERS / f"{a}.jpg").exists())]
    df = df.reset_index(drop=True)          # row i = same game in every file
    df.to_csv(out / "metadata.csv", index=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(len(df), "games on", device)

    np.save(out / "image.npy", image_features(df["AppID"].tolist(), out, device))
    # Name is left out: it is also printed on the cover and would inflate agreement
    np.save(out / "text.npy", text_features(df["About the game"].tolist(), device))
    for name, col, drop in [("genres", "Genres", NOT_CONTENT), ("tags", "Tags", NOT_CONTENT)]:
        matrix, labels = multi_hot(df[col], drop)
        sparse.save_npz(out / f"{name}.npz", normalize(matrix))
        pd.Series(labels).to_csv(out / f"{name}_labels.csv", index=False)
    print("saved to", out)
