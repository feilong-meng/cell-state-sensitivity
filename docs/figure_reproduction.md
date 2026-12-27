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
| 2 | `python scripts/plot_figure2.py` | `results/count_benchmarks/{main,bb_main,drift_main}_summary.json` | 178 × 143 |
| 3 | `python scripts/plot_figure3.py` | `results/comparison/main_summary.json` | 178 × 90 |
| 4 | `python scripts/plot_figure4.py` | `results/comparison/real_data_comparison.json` | 178 × 158 |
| S1 | `python scripts/plot_figure_s1.py` | `results/comparison/real_data_comparison.json` | 178 × 78 |
| S2 | `python scripts/plot_figure_s2.py` | Fixed matrices defined in the script | 178 × 120 |

Finished figures are submitted with the manuscript and are not tracked in this
repository. Figure 1 is a study-overview diagram edited directly as SVG. Figure S2
is a deterministic matrix-exponential example;
its script reproduces the trajectories and implied growth differences without
fitted data or random sampling. The manuscript figures may include final manual
layout adjustments: Figure 3 uses a single-row legend on a 176 × 74 mm canvas,
and Figure S2 has a cropped 172 × 105 mm canvas. These adjustments do not change
the plotted values or annotations.

The plotting scripts use Liberation Sans and keep text editable in SVG. If this
font is unavailable, they issue a warning and use DejaVu Sans. Install Liberation
Sans for the intended typography (`fonts-liberation` on Ubuntu). Inkscape is not
needed to run the scripts. Panel letters alone use bold weight. SVG output has
explicit physical canvas dimensions; raster previews have the same aspect ratio.

Figures 4 and S1 evaluate the saved fitted parameters on a dense time grid using
`src/joint_inference.py`; the fits themselves are not recomputed. Figure 4 averages
predictions from the three observed initial fractions for each condition, rather
than predicting from their average. Figure S1 also checks the equal-growth
representation against the free-growth trajectory. The scripts check the sample
counts and benchmark settings associated with the saved manuscript results.
