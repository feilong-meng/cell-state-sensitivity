# Numerical audits

These records support the numerical checks in Supplementary Sections S3 and S5.
They are stored results, independent of a fresh run of the test suite. The final
beta-binomial benchmark is `results/phase2/bb_main_*`; the files in
`results/audits/bb_initial_*` preserve the earlier run solely for the paired
before-and-after comparison.

## Inspect the saved results

Run from the repository root:

```bash
python scripts/audit_saved_numerics.py
```

This read-only check verifies the audit-script and inference-module fingerprints,
saved case counts, benchmark pairing, reported rejection counts, and the HCC38
rate-cap design. It does not run optimisation or overwrite results.

| Saved record | Numerical check |
| --- | --- |
| `results/phase2/optimization_audit.json` | Ten binomial null datasets, comparing 2/1 with 6/4 observed/bootstrap starts. |
| `results/phase2/drift_optimization_audit.json` | Six between-condition detection-difference datasets with the same comparison of starts. The historical code identifier `drift` denotes a difference between conditions, not time-varying detection. |
| `results/phase2/bb_optimization_fixed_audit.json` | Six beta-binomial datasets after adding the concentration restart, comparing 2/1 with 6/4 starts. |
| `results/phase2/bb_concentration_restart_audit.json` | Historical comparison of the initial and repaired routines on two fixed count vectors. |
| `results/phase2/hcc38_bound_sensitivity.json` | Five HCC38 conditions under off-diagonal rate caps of 1, 5 and 25 day⁻¹. |

All 22 multistart cases retained their rejection decision. In the six
beta-binomial cases, the largest LR difference **on identical bootstrap draws**
was 2.786837285384536 × 10⁻⁷. One bootstrap draw changed because the fitted null
probabilities changed slightly; the all-draw maximum is therefore larger
(0.06633002793017795). The saved record separates these quantities. Equal random
seeds alone do not establish identical resampled counts.

The earlier and final beta-binomial benchmark records contain the same 600 case
identities and observed-data seeds. Their bootstrap p-values differ in 66 cases,
but their rejection decisions are unchanged.
The initial records are historical numerical evidence, not an additional
benchmark or the recommended implementation.

## Rerun the multistart checks

Use the locked research environment described in the main README. These commands
refit the selected observations and their 199 bootstrap resamples; they take more
time than the read-only check above. The first two commands overwrite their saved
audit files, so use a working copy of the release if preserving the original bytes
is required.

```bash
python scripts/audit_joint_optimization.py --workers 5
python scripts/audit_drift_optimization.py --workers 4
python scripts/audit_bb_optimization.py --workers 4 --output results/audits/bb_optimization_rerun.json
```

The three audit scripts are unchanged from the saved runs, so their fingerprints
match the historical JSON provenance. No third-party data are needed for these
simulated count checks.

The concentration-restart JSON retains the pre-repair module fingerprint and
diagnostics. The pre-repair implementation is not included as a second inference
backend. The two fixed count vectors are included in
`tests/data/bb_high_kappa_start_cases.json`; the current routine is checked with:

```bash
python -m pytest -q tests/test_overdispersed.py -k high_concentration_restart
```

This tests the released restart behaviour, rather than rerunning the historical
pre-repair implementation.

## Rerun the HCC38 rate-cap sensitivity

```bash
python scripts/hcc38_bound_sensitivity.py --output results/audits/hcc38_bound_sensitivity_rerun.json
```

The script uses the same 60 post-baseline fractions, random seed (202612223),
five saved starting matrices, 15 additional starts per condition and cap, and
least-squares tolerances as the original calculation.
`results/audits/hcc38_bound_starting_fits.json` contains only the five numerical
starting matrices extracted from the earlier descriptive fit record, together
with its original SHA-256 and the observation-file SHA-256. This removes a
dependency on the earlier exploratory report while preserving the numerical
initialisation. The release script adds a command-line entry point and output
path; the fitting calculation is unchanged.

The HCC38 sensitivity calculation fits each condition separately. It supports the
rate-bound sensitivity statement in Section S5; the final joint Gaussian model
comparison in Figure 4 and Table S7 remains in
`results/comparison/real_data_comparison.json`.

These checks concern selected numerical fits. They do not establish global
optimality or statistical calibration outside the reported designs. Recomputed
floating-point values and run times can vary with the numerical libraries and
hardware.
