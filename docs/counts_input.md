# Count input and interpretation

Use UTF-8 CSV with exactly the five required columns below and optionally
`sample_id`. Column order is flexible; duplicate headers and additional columns
are rejected. The bundled example is simulated, not experimental data.

| Field | Meaning |
|---|---|
| `condition` | Nonempty condition name; mapped in first-occurrence order |
| `time` | Positive time since the trajectory's initial state; one consistent unit |
| `initial` | Known observed state-1 initial fraction in [0,1] for this trajectory |
| `successes` | Actual integer state-1 event count X |
| `trials` | Actual integer total classified event count N, with 0 ≤ X ≤ N and N > 0 |
| `sample_id` | Optional unique nonempty row identifier |

Each condition needs at least four positive-time records. A baseline measurement
is used to specify `initial` rather than added as a fitting row. Counts are never
inferred from percentages. Complementary states are not additional independent
observations. All count values and the sum of N must be at most 2^53. Non-finite
values, inconsistent bounds and missing fields are rejected.

The model conditions on fixed observed initial fractions. Row identifiers do
not establish independent cultures. Dependence from repeated sampling of the
same culture, uncertainty in measured initial fractions, time-varying detection
and non-diagonal misclassification require further modelling.

```bash
python scripts/analyze_counts.py --input counts.csv --output analysis.json --gamma 4
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | Required | Input count CSV |
| `--output` | Required | Complete JSON output; replaced only after a successful analysis |
| `--gamma` | Required | Finite Γ ≥ 1 bounding state-1/state-2 detection ratio d in [1/Γ,Γ] |
| `--model` | `binomial` | `binomial` or `beta-binomial` |
| `--delta` | 0 | Nonnegative bound on the absolute difference of log detection ratios between two conditions |
| `--resamples` | 199 | Bootstrap count, at least 19; 19 is suitable only for a quick execution check |
| `--seed` | 0 | Nonnegative random seed |
| `--starts` | 3 | Positive multistart setting for the observed-data fit; bootstrap starts fixed at one |

A positive δ is supported only by the two-condition binomial extension. The
software rejects beta-binomial plus positive δ, rather than ignoring either
request. The beta-binomial model estimates one common concentration separately
under the null and alternative; it models independent extra variation, not
serially correlated cultures.

The output includes input provenance, model options, fitted parameters,
bootstrap statistics and numerical boundary/optimisation diagnostics. Internal
time is divided by T = max(time). Each condition's full observed-coordinate
parameters are `[log(bT), log(cT), aT]`, corresponding to a matrix with rows
`[a, b]` and `[c, 0]`. The first two parameters must be exponentiated before
division by T. A common growth offset is unidentifiable from proportions.

Rejection concerns the joint assumptions of the dynamics, observation model,
detection range and equal state-specific net growth. It does not isolate a
biological mechanism. Non-rejection is compatibility, not proof of equal growth.
Parametric-bootstrap calibration is approximate; inspect numerical boundary and
gradient diagnostics, particularly near the beta-binomial concentration limit.

## Bundled synthetic example

`results/phase2/example/synthetic_counts.csv` contains 40 simulated observations
with seed 20261222, N = 200, detection ratios (2, 2.6), growth differences
(0, 0.04) and beta-binomial concentration 80. The truth JSON preserves the setup.
Applying another observation model to this example is an execution demonstration,
not evidence that the model is correctly specified.
