"""Build the standalone animation page: Fig. 1 of Wyart and Cates (2014) evolves into Fig. 2.

In:   page.template.html    layout and style; {{JS}}, {{THEME_JS}}, {{FIG1}} and {{FIG2}} are placeholders
      page.js               the scene: model equations, steps (text and target state), drawing, controls
      ../wyart-cates-2014-study-note/theme.js                 dark and light theme (the same button as in the note)
      ../wyart-cates-2014-study-note/figures/paper_fig1.png   Fig. 1 of the paper (made by wc_fig_paper.py)
      ../wyart-cates-2014-study-note/figures/paper_fig2.png   Fig. 2 of the paper (made by wc_fig_paper.py)
Out:  ../wyart-cates-2014-animation-fig1-to-fig2.html         one file: no other file is needed to open it

There is no data file: page.js calculates all curves from eqs. (3) and (4) of the paper.

Run (from the repository root):
    uv run python project-reproduce.papers/wyart-cates-2014/wyart-cates-2014-animation-fig1-to-fig2/build_page.py
"""
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTE = HERE.parent / "wyart-cates-2014-study-note"


def data_uri(name):
    return "data:image/png;base64," + base64.b64encode((NOTE / "figures" / name).read_bytes()).decode()


text = (HERE / "page.template.html").read_text()
parts = {
    "{{JS}}": (HERE / "page.js").read_text(),
    "{{THEME_JS}}": (NOTE / "theme.js").read_text(),
    "{{FIG1}}": data_uri("paper_fig1.png"),
    "{{FIG2}}": data_uri("paper_fig2.png"),
}
for key, value in parts.items():
    assert text.count(key) == 1, f"placeholder {key}"
    text = text.replace(key, value)
out = HERE.parent / f"{HERE.name}.html"
out.write_text(text)
print("wrote", out, f"({len(text) // 1024} KiB)")
