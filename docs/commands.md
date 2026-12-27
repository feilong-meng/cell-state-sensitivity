# Reproduction commands and parameters

The six exact Table S5 commands appear in the root README. The CLI spellings
remain unchanged to preserve source fingerprints. In particular, `capture`
means detection and `capture_drift` means a condition-to-condition difference
in constant detection ratios. The corresponding model does not allow detection
to change over time.

## Count benchmarks

`run_joint_benchmark.py` runs the ten fixed main scenarios. The settings,
including growth differences, detection ratios and misspecification cases, are
in its `SCENARIOS` constant and the archived `main_design.json`.

`run_extensions_benchmark.py` runs separate beta-binomial and detection-difference
extensions. It does not combine them. The manuscript uses one invocation per
backend, with the labels shown in Table S5.

| Option | Default | Meaning |
|---|---|---|
| `--replicates` | 200 | Number of datasets per selected scenario |
| `--resamples` | 199 | Parametric-bootstrap refits per dataset |
| `--trials` | 500 | Binomial event denominator per observation |
| `--workers` | 12 | Maximum parallel worker processes; reduce to suit the machine |
| `--label` | `main` / `extensions` | Prefix for saved design, replicate and summary files |
| `--backend` (extensions only) | `all` | `all`, `beta_binomial`, or `capture_drift` |
| `--delta` (extensions only) | 0.3 | Maximum absolute natural-log detection-ratio difference; relevant to `capture_drift` |

The detection range is fixed at Γ = 4 in these benchmark scripts. The CLI for
analysing other counts (`analyze_counts.py`) exposes Γ explicitly.

Count dataset seeds follow `2026122200 + source_sid * 100000 + replicate * 1000`
(the main benchmark uses its scenario index as `source_sid`). Bootstrap seeds
are the dataset seed plus one. This gives 200 distinct dataset seeds within
each scenario, but reuses 100 seeds between adjacent main scenarios: there are
1,100 distinct seeds across the 2,000 main analyses. The extensions preserve
the relevant source indices for matched data generation. Monte Carlo intervals
are calculated separately by scenario; the combined record count is not a
claim of independent simulation streams across all scenarios. Do not use an
independent-samples comparison of scenario rates without accounting for this
reuse. The release preserves the published seed rule and all saved results.

## Matched Gaussian comparison

`run_gfl_comparison.py` has `--replicates 200`, `--resamples 199`, `--workers 12`
and `--label main` as defaults. It applies all three procedures to each of four
scenarios using the same 40 Gaussian observations per dataset. Data generation
uses `SeedSequence([20261223, 900, scenario_index, replicate_index, 0])`;
bootstrap methods use separate final stream indices. The saved replicate JSON
records the entropy and bootstrap seeds. Standard deviation is fixed at 0.02;
values are not clipped to the unit interval.

## Real-data comparison

`compare_gfl_real_data.py --starts 8 --seed 20261222` uses eight multistart
settings and the recorded fitting seed. Both are the defaults. The script
reads the two downloaded Model Ia/IIa input scripts and the included HCC38
post-baseline CSV. It saves fitted parameters, predictions, information criteria
for SW620, descriptive fit gaps for HCC38, and numerical boundary diagnostics.
Its PNG/PDF outputs are basic analysis plots; use `plot_all_figures.py` for the
publication SVG layout.

## Verification and data preparation

- `verify_release.py`: checks `SHA256SUMS`; no options or fitting.
- `verify_results.py`: checks the supplied benchmark summaries, data and frozen
  source hashes; no options or fitting.
- `verify_gfl_comparison.py`: checks the 800 Gaussian records and rewrites a
  verification report; does not execute pytest.
- `prepare_phase2_hcc38.py --check`: reconstructs CSVs from the pinned workbook
  in memory and compares bytes. Omit `--check` to regenerate the exports.
- `fetch_reference_data.py`: `--dataset gfl` (default), `hcc38` or `all`;
  `--check` validates existing files; `--from-local PATH` copies from an existing
  repository root; `--directory PATH` changes the destination root. All transfers
  validate the expected byte count and SHA256, and reject conflicting files.
- `plot_all_figures.py`: redraws Figures 2–4, S1 and S2 from saved results;
  preserves the editable Figure 1 schematic. No fitting.

See `numerical_audits.md` for the optional optimisation and boundary audits,
and `counts_input.md` for all options of the count-analysis interface.
