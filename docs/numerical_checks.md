# Numerical checks

The records below support the optimisation checks in Supplementary Section S3
and the HCC38 rate-bound comparison in Section S5.

## Saved results

```bash
python scripts/check_numerics.py
```

This checks the saved statistics and reproduces the 22 observed count vectors
from their seeds. It does not refit models.

| Record | Contents |
| --- | --- |
| `results/numerical_checks/multistart.json` | Ten binomial, six between-condition detection-difference and six beta-binomial cases; observed counts, seeds and bootstrap statistics for both fitting configurations. |
| `results/numerical_checks/beta_binomial_rerun_pairs.csv` | Paired bootstrap p-values for all 600 beta-binomial datasets before and after adding the concentration restart. |
| `results/numerical_checks/hcc38_bound_sensitivity.json` | Five HCC38 conditions fitted with off-diagonal rate caps of 1, 5 and 25 day⁻¹. |

The multistart comparisons use 2 observed-data starts and 1 bootstrap start,
then 6 and 4 starts, respectively, with 199 resamples. All 22 rejection decisions
were unchanged. For the six beta-binomial cases, the maximum likelihood-ratio
difference on identical bootstrap count vectors was 2.78684 × 10⁻⁷.
One of 1,194 resampled count vectors changed after a small change in the fitted
null parameters; the maximum difference across all draws was 0.0663300.
The paired 600-dataset rerun changed 66 p-values and no rejection decisions.

## Repeat selected fits

```bash
python scripts/check_numerics.py --refit --workers 4
```

This writes `results/numerical_checks/multistart_rerun.json`. Use
`--backend binomial`, `--backend detection_difference` or
`--backend beta_binomial` to select one observation model, and `--output PATH`
to choose another output file. `--limit N` runs the first N selected cases.
Bootstrap comparisons use the actual resampled count vectors, so differences
from changed draws are kept separate from differences on identical draws.
The saved results retain the original analysis; the rerun uses the current
numerical environment.

The final beta-binomial benchmark is `results/count_benchmarks/bb_main_*`.
The two fixed count vectors used to test concentration restarts remain in
`tests/data/bb_high_kappa_start_cases.json`:

```bash
python -m pytest -q tests/test_overdispersed.py -k high_concentration_restart
```

## Repeat the HCC38 rate-cap comparison

```bash
python scripts/hcc38_bound_sensitivity.py --output results/numerical_checks/hcc38_bound_rerun.json
```

This uses the same 60 post-baseline fractions, seed 202612223, five starting
matrices in `data/processed/hcc38_bound_starting_fits.json`, 15 additional starts
per condition and cap, and least-squares tolerances as the saved analysis.
The fits are separate for each condition. Figure 4 and Table S6 instead use
the joint Gaussian comparison in `results/comparison/real_data_comparison.json`.
