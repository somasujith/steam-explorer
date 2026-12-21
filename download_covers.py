"""Step 2: download covers, shrink to 320 px wide. Safe to stop and re-run.
Usage: python download_covers.py sample.csv
"""
import io, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

OUT = Path("data/covers")
MIN_FREE_GB = 8

def fetch(row):
    appid, url = row
    path = OUT / f"{appid}.jpg"
    if path.exists():
        return None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 404:
                return appid, "404"
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img.thumbnail((320, 320))          # keeps the aspect ratio
            tmp = path.with_suffix(".tmp")
            img.save(tmp, "JPEG", quality=85)
            tmp.replace(path)                  # no half-written files
            return None
        except Exception as e:
            error = str(e)
    return appid, error

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(sys.argv[1], usecols=["AppID", "Header image"])
    rows = list(df.itertuples(index=False, name=None))
    failed = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for start in range(0, len(rows), 2000):
            if shutil.disk_usage(OUT).free < MIN_FREE_GB * 1e9:
                print("Stopping: low disk space")
                break
            chunk = rows[start:start + 2000]
            for result in tqdm(pool.map(fetch, chunk), total=len(chunk),
                               desc=f"{start}/{len(rows)}"):
                if result:
                    failed.append(result)
    pd.DataFrame(failed, columns=["AppID", "error"]).to_csv("failed.csv", index=False)
    size = sum(p.stat().st_size for p in OUT.glob("*.jpg"))
    print(f"{len(failed)} failed; covers folder = {size/1e9:.2f} GB")
