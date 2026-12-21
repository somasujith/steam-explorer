"""Filter metadata.csv before downloading. No cap: every matching game is kept.
Examples:
  python make_subset.py --min-reviews 50
  python make_subset.py --min-reviews 50 --min-price 5 --max-price 20
  python make_subset.py --year-from 2024 --genre Strategy
"""
import argparse
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--min-reviews", type=int)
p.add_argument("--min-price", type=float)
p.add_argument("--max-price", type=float)
p.add_argument("--year-from", type=int)
p.add_argument("--genre")
a = p.parse_args()

df = pd.read_csv("metadata.csv")
keep = pd.Series(True, index=df.index)
if a.min_reviews is not None:
    keep &= df["review_count"] >= a.min_reviews
if a.min_price is not None:
    keep &= df["Price"] >= a.min_price
if a.max_price is not None:
    keep &= df["Price"] <= a.max_price
if a.year_from is not None:
    keep &= df["year"] >= a.year_from
if a.genre:
    keep &= df["Genres"].str.split(",").map(lambda g: a.genre in g)

# the file name records the filters, so different subsets never mix
used = [f"{k}-{v}" for k, v in vars(a).items() if v is not None]
name = "_".join(["subset", *used]) + ".csv"
df[keep].to_csv(name, index=False)
print(f"{keep.sum()} games -> {name}")
