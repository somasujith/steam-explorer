"""Usage: python app_gradio.py sample     (or: python app_gradio.py metadata)"""
import sys

import gradio as gr

from core import Explorer

ex = Explorer(sys.argv[1] if len(sys.argv) > 1 else "sample")
methods = list(ex.features) + ["combined"]

def items(rows):
    return [(ex.cover(i), str(ex.meta.Name[i])) for i in rows]

def show_grid(arrangement, feature, page):
    rows = ex.page(arrangement, feature, page)
    return items(rows), rows

def show_search(query):
    rows = ex.search(query)
    return items(rows), rows

def neighbours(i, method):
    if i is None:
        return "Click a cover to see its details.", []
    found = ex.similar(i, method)
    return ex.details(i), [(ex.cover(j), f"{ex.meta.Name[j]} ({s:.2f})") for j, s in found]

def pick(rows, method, event: gr.SelectData):
    i = rows[event.index]
    return (i, *neighbours(i, method))

with gr.Blocks(title="Steam Cover Explorer") as demo:
    gr.Markdown(f"# Steam Cover Explorer\n{len(ex.meta):,} games")
    rows, selected = gr.State([]), gr.State(None)
    with gr.Row():
        arrangement = gr.Radio(["original", "random", "similarity"], value="similarity", label="Arrangement")
        feature = gr.Dropdown(list(ex.features), value="image", label="Arrange by")
        page = gr.Number(1, precision=0, minimum=1, label="Page")
    with gr.Row():
        query = gr.Textbox(label="Search by name (press Enter)", scale=3)
        method = gr.Radio(methods, value="image", label="Find similar by", scale=2)
    grid = gr.Gallery(label="Grid", columns=10, height=520, allow_preview=False)
    info = gr.Markdown("Click a cover to see its details.")
    similar = gr.Gallery(label="Most similar", columns=5, height=520, allow_preview=False)

    controls = [arrangement, feature, page]
    for c in [arrangement, feature]:
        c.change(show_grid, controls, [grid, rows])
    page.submit(show_grid, controls, [grid, rows])
    demo.load(show_grid, controls, [grid, rows])
    query.submit(show_search, query, [grid, rows])
    grid.select(pick, [rows, method], [selected, info, similar])
    method.change(neighbours, [selected, method], [info, similar])

if __name__ == "__main__":
    demo.launch()
