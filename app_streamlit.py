"""Usage: streamlit run app_streamlit.py -- sample     (or: -- metadata)"""
import sys

import streamlit as st

from core import Explorer

st.set_page_config(page_title="Steam Cover Explorer", layout="wide")

@st.cache_resource
def load(tag):
    return Explorer(tag)

ex = load(sys.argv[1] if len(sys.argv) > 1 else "sample")
state = st.session_state

def select(i):
    state.selected = i

def show(rows, key, captions=None, columns=5):
    """A grid of covers, each with a button that selects that game."""
    for start in range(0, len(rows), columns):
        for n, col in enumerate(st.columns(columns)):
            if start + n < len(rows):
                i = rows[start + n]
                col.image(ex.cover(i), width="stretch")
                label = captions[start + n] if captions else str(ex.meta.Name[i])
                col.button(label[:40], key=f"{key}{i}", on_click=select, args=(i,),
                           width="stretch")

with st.sidebar:
    st.header("Controls")
    arrangement = st.radio("Arrangement", ["original", "random", "similarity"], index=2)
    feature = st.selectbox("Arrange by", list(ex.features))
    method = st.selectbox("Find similar by", list(ex.features) + ["combined"])
    page = st.number_input("Page", 1, (len(ex.meta) - 1) // 50 + 1, 1)
    query = st.text_input("Search by name")

st.title("Steam Cover Explorer")
st.caption(f"{len(ex.meta):,} games. Click a name under a cover to explore it.")
explore, grid = st.tabs(["Selected game", "Grid"])

with explore:
    i = state.get("selected")
    if i is None:
        st.info("Pick a game in the Grid tab.")
    else:
        left, right = st.columns([1, 2])
        left.image(ex.cover(i), width="stretch")
        right.markdown(ex.details(i).replace("$", "\\$"))
        found = ex.similar(i, method, k=20)
        st.subheader(f"Most similar by {method}")
        show([j for j, _ in found], "sim",
             [f"{s:.2f} {ex.meta.Name[j]}" for j, s in found])

with grid:
    if query:
        rows = ex.search(query)
        st.write(f"{len(rows)} matches (first 100 at most)")
    else:
        rows = ex.page(arrangement, feature, page, size=50)
    show(rows, "grid")
