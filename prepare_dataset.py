"""Step 1: clean the raw table -> metadata.csv (all) and sample.csv (2,000)."""
import pandas as pd

df = pd.read_parquet("steam_raw.parquet").drop_duplicates("AppID")

def text(c):
    return df[c].fillna("").astype(str).str.strip()

adult_ids = {"1", "3", "4"}          # nudity / sexual content flags
rules = {
    "has cover": text("Header image") != "",
    "has description (50+ chars)": text("About the game").str.len() >= 50,
    "has genres": text("Genres") != "",
    "not playtest": ~text("Name").str.contains("playtest", case=False),
    "not adult (flag)": ~text("Content descriptors").apply(
        lambda s: bool(adult_ids & {x.strip() for x in s.split(",")})),
    "not adult (tags)": ~text("Tags").str.contains(
        "Sexual Content|Nudity|Hentai|NSFW", case=False),
}
keep = pd.Series(True, index=df.index)
for name, rule in rules.items():
    keep &= rule
    print(f"after '{name}': {keep.sum()}")

cols = ["AppID", "Name", "Header image", "About the game", "Genres", "Tags",
        "Release date", "Price", "Required age", "Content descriptors",
        "Positive", "Negative", "Metacritic score", "User score",
        "Average playtime forever"]
clean = df.loc[keep, cols].copy()

# In these columns 0 means "no data", so store it as blank
for c in ["Metacritic score", "User score", "Average playtime forever"]:
    clean[c] = clean[c].where(clean[c] > 0)

# Derived fields for filtering and analysis
clean["review_count"] = clean["Positive"] + clean["Negative"]
clean["positive_ratio"] = (clean["Positive"] / clean["review_count"]).where(
    clean["review_count"] >= 10)
clean["year"] = pd.to_datetime(clean["Release date"], errors="coerce").dt.year

clean.to_csv("metadata.csv", index=False)
clean.sample(min(2000, len(clean)), random_state=42).to_csv("sample.csv", index=False)
print("saved", len(clean), "games")
