# Steam Cover Explorer: Do Game Covers Tell the Truth?

**Visual AI Mini Project, Visual Intelligence Studio (Dec 2026)**
**Student:** Soma Sujith (SIASUG2029-0252)

When you judge Steam games by cover art alone, which games look alike, and does that match
their genres and descriptions? This project compares cover, description and genre
similarity across about 141,000 games.

## Screenshots

<img width="1918" height="867" alt="image" src="https://github.com/user-attachments/assets/1bf8601c-03de-4833-a883-595d29b8d331" />
<img width="1917" height="867" alt="image" src="https://github.com/user-attachments/assets/c6a8cdfd-5ebc-4a70-a837-747e89753e1a" />

## Dataset
- **Name:** Steam Games Dataset (FronkonGames)
- **Source:** https://huggingface.co/datasets/FronkonGames/steam-games-dataset
- **Version:** `train` split, 156,468 rows, downloaded December 2026
- **Licence:** MIT, as listed on the dataset page. Cover images belong to their publishers
  and are not included in this repository.
- **Preprocessing:** removed duplicates, rows without cover, description (50+ characters)
  or genres, playtests, and games flagged or tagged as adult. Covers are resized to
  320 px wide. 141,172 games have features.

## Method
| Feature | Source | Representation |
|---|---|---|
| Image | Cover, padded to a square | CLIP ViT-B/32 (OpenAI weights), 512-d |
| Colour | Cover | HSV histogram, 8×4×4 bins |
| Text | "About the game" | all-MiniLM-L6-v2, 384-d |
| Genres | Genre list | Multi-hot, without Indie, Casual, Early Access, Free To Play |

- **Similarity:** cosine similarity. "Combined" is the mean of image, text and genre scores.
- **Arrangements:** original (dataset) order; random (seed 42); similarity (k-means
  clusters, similar clusters placed together, greedy nearest-neighbour chain inside each).

## Setup (Windows)
Developed on an RTX 3050 Laptop GPU (4 GB) with 16 GB RAM.

    python -m venv .venv
    .venv\Scripts\activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt

Python version used: _fill in from `python --version`_

## Run the Python pipeline
    python audit.py                          # download the dataset
    python prepare_dataset.py                # clean; writes metadata.csv and sample.csv
    python download_covers.py sample.csv
    python extract_features.py sample.csv
    python extract_colour.py sample
    python check_neighbors.py sample         # genre agreement of neighbours
    python visual_analysis.py sample         # title words and per-genre results
    python grid_generator.py sample image    # saves the three grid arrangements

For the full dataset, use `metadata.csv` / `metadata` in place of `sample.csv` / `sample`.

## Run the apps
    python app_gradio.py sample
    streamlit run app_streamlit.py -- sample

## Early results (full dataset)
Share of 10 nearest neighbours with at least one genre in common:
covers 57.0%, descriptions 70.3%, random 41.4%.

## Limitations
- CLIP reads title text on covers, so not all similarity comes from the artwork.
- The text model is mainly English; many descriptions are not.
- Genres are broad labels, and sharing one is a lenient test.
- The adult-content filter is incomplete: some explicit covers remain.

## Report and video
- Report: _https://drive.google.com/file/d/1eekvAwrb79Zbt0xrG3xzCK5pOte8cRrU/view?usp=sharing_
- YouTube showcase (about 3 minutes): _https://youtu.be/0W_bBKBAzyI_

## AI use and collaboration
| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude | Planning, code for the pipeline and both apps, explanation of results, README, report draft | _I ran each script on my own computer, first on a 2,000-game sample and then on all games; I used both apps, looked through the grids and took the screenshots myself; the observations in Section 5 come from my screenshots and the numbers printed by the scripts; I wrote the motivation and chose the dataset and question; Applied the adult filter, vide coded the coding and modified it multiple times according to the need, etc._ |


Collaborators: none
