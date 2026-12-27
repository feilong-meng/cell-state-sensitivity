# Figure reproduction

Run the following from the repository root after installing the locked environment:

```sh
python scripts/plot_all_figures.py
```

This writes editable SVGs and 300 dpi PNG previews to `figures/`. It reads the saved
numerical results; it does not rerun model fitting or Monte Carlo simulations.
Individual commands in the table below can also be run separately.

| Figure | Entry point | Input | Canvas (mm) |
| --- | --- | --- | --- |
| 1 | Editable SVG supplied | `figures/Figure_1_study_overview.svg` | 178 × 132 |
| 2 | `python scripts/plot_figure2.py` | `results/phase2/{main,bb_main,drift_main}_summary.json` | 178 × 143 |
| 3 | `python scripts/plot_figure3.py` | `results/comparison/main_summary.json` | 178 × 90 |
| 4 | `python scripts/plot_figure4.py` | `results/comparison/real_data_comparison.json` | 178 × 158 |
| S1 | `python scripts/plot_figure_s1.py` | `results/comparison/real_data_comparison.json` | 178 × 78 |
| S2 | `python scripts/plot_figure_s2.py` | Fixed matrices defined in the script | 178 × 120 |

Figure 1 is a study-overview diagram edited directly as SVG, rather than a data
plot. The supplied file is the publication version and is not overwritten by
`plot_all_figures.py`. Figure S2 is a deterministic matrix-exponential example;
its script reproduces the trajectories and implied growth differences without
fitted data or random sampling.

The plotting scripts use Liberation Sans and keep text editable in SVG. If this
font is unavailable, they issue a warning and use DejaVu Sans. Install Liberation
Sans for the intended typography (`fonts-liberation` on Ubuntu). Inkscape is not
needed to run the scripts. Panel letters alone use bold weight. SVG output has
explicit physical canvas dimensions; raster previews have the same aspect ratio.

Figures 4 and S1 evaluate the saved fitted parameters on a dense time grid using
`src/joint_inference.py`; the fits themselves are not recomputed. Figure 4 averages
predictions from the three observed initial fractions for each condition, rather
than predicting from their average. Figure S1 also checks the equal-growth
representation against the free-growth trajectory. The checked assertions for
published sample counts and benchmark designs deliberately target the supplied
publication results; they should be revised when plotting a new study.
