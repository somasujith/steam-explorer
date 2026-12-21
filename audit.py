from datasets import load_dataset

df = load_dataset("FronkonGames/steam-games-dataset", split="train").to_pandas()
df.to_parquet("steam_raw.parquet")   # saved so you don't re-download later
print("rows:", len(df))

# numeric columns: how many are non-zero?
for c in ["Price", "Required age", "Metacritic score", "User score",
          "Positive", "Negative", "Average playtime forever",
          "Median playtime forever"]:
    print(f"{c:28s} non-zero: {(df[c] > 0).sum():>7}")

print("Score rank non-null:", df["Score rank"].notna().sum())

# text columns: how many are usable?
for c in ["About the game", "Header image", "Genres", "Tags"]:
    ok = df[c].notna() & (df[c].astype(str).str.strip() != "")
    print(f"{c:28s} usable:   {ok.sum():>7}")

reviews = df["Positive"] + df["Negative"]
print("games with >= 50 reviews:", (reviews >= 50).sum())
print("Metacritic > 0 AND reviews >= 50:",
      ((df["Metacritic score"] > 0) & (reviews >= 50)).sum())

print(df["Required age"].value_counts().head(8))
print(df["Content descriptors"].value_counts().head(12))