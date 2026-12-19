# 0D: Fig. 1 and Fig. 2 of the paper

The scripts here reproduce Fig. 1 and Fig. 2 of Wyart and Cates, Phys. Rev. Lett. 112, 098302 (2014).
0D means that the scripts only plot algebraic equations. There is no space and no time.

Run the scripts with uv (see the setup in the top-level README). Each script makes one figure:

    uv run plot_fig1.py
    uv run plot_fig2.py

`wyart-cates-2014-animation-fig1-to-fig2/` builds an HTML animation that shows how Fig. 1 evolves into Fig. 2.
The page shows the original paper figures, which are copyrighted and not included here: put your own copies in
`figures/paper_fig1.png` and `figures/paper_fig2.png`, then run `build_page.py`.
