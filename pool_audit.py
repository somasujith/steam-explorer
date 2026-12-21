import pandas as pd

df = pd.read_parquet("steam_raw.parquet")
reviews = df["Positive"] + df["Negative"]

desc = df["Content descriptors"].fillna("")
explicit = desc.apply(lambda s: any(c in s.split(",") for c in ["1", "3", "4"]))
junk_name = df["Name"].str.contains("playtest|demo|soundtrack", case=False, na=False)

pool = df[
    (reviews >= 50)
    & df["Header image"].notna()
    & df["Genres"].notna()
    & (df["About the game"].fillna("").str.len() >= 50)
    & ~explicit
    & ~junk_name
].copy()

print("pool size:", len(pool))
print("has tags:           ", pool["Tags"].notna().sum())
print("playtime > 0:       ", (pool["Average playtime forever"] > 0).sum())
print("metacritic > 0:     ", (pool["Metacritic score"] > 0).sum())
print("user score > 0:     ", (pool["User score"] > 0).sum())
print("required age > 0:   ", (pool["Required age"] > 0).sum())
print("has mature flag:    ", pool["Content descriptors"].notna().sum())
print("free games:         ", (pool["Price"] == 0).sum())

pool["year"] = pd.to_datetime(pool["Release date"], errors="coerce", format="mixed").dt.year
print("\nGames per release year:")
print(pool["year"].value_counts().sort_index().tail(15))

print("\nTop genres (first listed):")
print(pool["Genres"].str.split(",").str[0].value_counts().head(12))