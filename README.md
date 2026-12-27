# Joint sensitivity analysis of differential growth from biased cell-state proportions

Python implementation and reproducibility materials for the study of the same title.

Development repository: [feilong-meng/cell-state-sensitivity](https://github.com/feilong-meng/cell-state-sensitivity).
The method asks whether cell-state proportion trajectories across conditions remain
compatible with equal state-specific net growth when detection is biased. It includes
shared-detection binomial inference, separate extensions for independent overdispersion
and between-condition detection differences, a matched Gaussian comparison, and two
published cell-line examples.

Version `1.0.0` accompanies the manuscript by Qibo Fu, Yanchun Ji, Yinglong Gao
and Feilong Meng. Citation metadata are in `CITATION.cff`.

## Installation

The recorded analysis environment is **Python 3.13.9** on Linux, with NumPy 2.5.5,
SciPy 1.18.1, Matplotlib 3.11.2 and pytest 9.2.0. All pip dependencies are pinned in
`requirements.lock.txt`; the interpreter version is recorded separately in `.python-version`.
Run commands from the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip check
```

Install the Liberation Sans font for matching figure typography (Ubuntu package
`fonts-liberation`). Plotting falls back to DejaVu Sans with a warning if the font is
unavailable. This affects layout, not numerical results.

## Quick verification without rerunning the benchmarks

```bash
python -m pytest -q
python scripts/prepare_hcc38.py --check
python scripts/verify_results.py
python scripts/verify_gfl_comparison.py
python scripts/plot_all_figures.py
```

The test suite contains **48 tests**. Saved results cover 2,000 main count datasets,
600 datasets for each separate extension and 800 Gaussian comparison datasets.
The verification scripts check saved counts, seeds, bootstrap arithmetic, data and
source fingerprints; they do not rerun those simulations. Plotting reads the saved
results and writes Figures 2–4, S1 and S2 to the local `figures/` directory. Finished
figures are supplied with the manuscript rather than tracked in this repository.
See `docs/figure_reproduction.md` for the plotting commands and
`docs/numerical_checks.md` for optional optimisation checks.

## Data access and provenance

- **HCC38:** the pinned `EMT2017-data.xlsx`, its upstream CC0 licence and the four
  Fig5e CSV exports are included. The extraction script validates the workbook hash.
- **SW620:** the 24 reported means, saved fits and numerical provenance are included.
  These means match Tables S2/S3 in the CC BY supplement to Wang et al. (2014), based
  on the Yang et al. (2012) experiment. The fixed Gunnarsson et al. (2023) scripts are
  the input reference for reproducing Models Ia/IIa.
- **Upstream MATLAB:** no explicit licence was found in the saved tree of the pinned
  Gunnarsson repository commit. Its scripts are not redistributed. Before refitting
  the real-data comparison, retrieve the eight small reference files (about 44 kB):

```bash
python scripts/fetch_reference_data.py --dataset gfl
python scripts/fetch_reference_data.py --dataset gfl --check
```

The downloader verifies fixed-commit URLs, file sizes and SHA256 hashes, and never
executes MATLAB. For offline use, `--from-local PATH` accepts a local project with
the same `data/reference/gfl2023/` paths. Downloaded `.m` files are ignored by Git.
See `data/README.md` and `THIRD_PARTY_NOTICES.md` for attribution, transformations,
licence scope and source URLs.

## Reproduce the analyses

The following commands use the manuscript's benchmark settings and seeds. **They overwrite
the matching saved result files and can take substantial CPU time.** Use a separate
copy of the release when retaining the supplied reference results. The worker count
can be reduced without changing dataset seeds. Fetch the upstream reference inputs
before the real-data command.

```bash
python scripts/run_joint_benchmark.py --replicates 200 --resamples 199 --trials 500 --workers 12 --label main
python scripts/run_extensions_benchmark.py --backend capture_drift --replicates 200 --resamples 199 --trials 500 --delta 0.3 --workers 12 --label drift_main
python scripts/run_extensions_benchmark.py --backend beta_binomial --replicates 200 --resamples 199 --trials 500 --workers 12 --label bb_main
python scripts/run_gfl_comparison.py --replicates 200 --resamples 199 --workers 12 --label main
python scripts/compare_gfl_real_data.py --starts 8 --seed 20261222
python scripts/verify_gfl_comparison.py
```

The CLI option `--backend capture_drift` denotes a **between-condition difference
in time-constant detection**, not drift through time. Parameter meanings, defaults
and seed rules are documented in `docs/commands.md`. Count results are saved in
`results/count_benchmarks/`, and Gaussian results in `results/comparison/`.

## Analyse a count table

```bash
python scripts/analyze_counts.py \
  --input data/examples/synthetic_counts.csv \
  --output results/example_analysis.json \
  --gamma 4 --model binomial --resamples 199 --seed 0
```

The bundled example is synthetic. Required CSV fields are
`condition,time,initial,successes,trials`; `sample_id` is optional. `successes` and
`trials` must be actual integer event counts. Published fractions without event
denominators, including the HCC38 example, are not count-test inputs.
See `docs/counts_input.md` for the input format and interpretation.

## Contents

| Directory/file | Purpose |
|---|---|
| `src/` | Core numerical modules |
| `scripts/` | Benchmarks, input preparation, verification and plotting |
| `tests/`, `pytest.ini` | 48 tests and the high-concentration regression fixture |
| `data/` | Licensed inputs, extracted values and pinned provenance manifests |
| `results/` | Per-dataset records, summaries, seeds and compact numerical checks |
| `docs/` | Public reproduction and input documentation |

## Model scope

Core inference conditions on known observed initial fractions, independent count
records, constant linear dynamics and time-constant detection. The beta-binomial
extension handles independent extra variation; the detection-difference extension
is separate and supports two conditions. Neither models longitudinal dependence.
The SW620 reproduction uses published means and idealised pure initial states.
HCC38 comparisons are descriptive Gaussian fits because event denominators and
cross-time/cross-condition culture pairing are unavailable.

## Licence and citation

Project-authored code, scripts and simulation materials are released under the MIT
licence (see `LICENSE`). Third-party experimental inputs retain their original
licences; see `THIRD_PARTY_NOTICES.md` for attribution and licence details. Citation
metadata for this release are provided in `CITATION.cff`.
