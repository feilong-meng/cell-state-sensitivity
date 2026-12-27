# Data and transformations

All paths in the manifests are relative to the repository root. Only sources
used by the released analysis are listed; no candidate-data searches are included.
Licences and attribution are recorded in `../THIRD_PARTY_NOTICES.md`.

## HCC38 Fig5e

The CC0 workbook `raw/emt/Experimetal Data/Yamamoto et al. 2017/EMT2017-data.xlsx`
is unchanged. The script checks its SHA256 before extraction. The numeric
reader uses Python's standard library and reads stored cell values without
executing formulas or external links.

In worksheet `Fig5e`, columns C–G correspond to days 0, 3, 6, 9 and 12. The
three-row blocks start at rows 4 (control IgG), 8 (anti-TGFβ), 12 (DMSO),
16 (LGK974) and 20 (AG490). Values are divided by 100. Source sheet, cell,
row and treatment labels remain attached to each value.

```bash
python scripts/prepare_phase2_hcc38.py --check
python scripts/prepare_phase2_hcc38.py
```

`--check` compares the reconstructed CSV bytes without writing. Without it,
the four exports are regenerated:

| File under `phase2/` | Content |
|---|---|
| `hcc38_fig5e_observations.csv` | 75 measured fractions including baseline |
| `hcc38_fig5e_postbaseline.csv` | 60 positive-time fractions used for fitting |
| `hcc38_fig5e_trajectories.csv` | The same values arranged as 15 source rows |
| `hcc38_fig5e_summary.csv` | 25 descriptive means and sample standard deviations |

These exports represent the same observations and must not be pooled. The
fraction is EpCAM-negative among Venus-positive descendants, not whole-culture
composition. Flow-event denominators and culture pairing across time/treatments
are unavailable. The three baseline values recur across treatments; duplication
does not establish independent baseline measurements. The full workbook contains
other panels that are not part of this analysis.

## SW620

`processed/sw620_reported_means.csv` preserves the 24 reported positive-time
CD133-positive means with their original source table and day. It contains
neither duplicate complementary states nor reconstructed experimental replicates.
Percentages from Wang et al. (2014), File S1 Tables S2/S3, were divided by 100.
The reported observed baseline sorting fractions are not fitting inputs: the
Model Ia/IIa reproduction uses the published idealised pure initial states.

The real-data runner reads the literal `data_frac` arrays from the pinned
Gunnarsson Model Ia and IIa scripts and verifies agreement between them. Run
`python scripts/fetch_reference_data.py --dataset gfl` before refitting. The
archived fits and figure generation do not need these downloads.

`python scripts/verify_results.py` compares the 24 saved SW620 values with the
attributed CSV extract, and the 60 HCC38 result rows with the post-baseline CSV.

## Synthetic inputs

The example in `../results/phase2/example/` is simulated. Its separate truth JSON
identifies the generation settings. The benchmark inputs are determined by the
recorded seed rules and scenario settings, not by any experimental observations.
