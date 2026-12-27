"""Reproduce the descriptive HCC38 rate-bound sensitivity calculation.

Uses the original saved starting matrices and observation table. The fitting
equations, random stream, candidate starts and numerical tolerances are retained.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from scipy.optimize import least_squares
from cellstate_bias import fraction_two_state, neutralization_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/numerical_checks/hcc38_bound_sensitivity.json')
    args = parser.parse_args()
    source = ROOT / 'data/processed/hcc38/hcc38_fig5e_postbaseline.csv'
    base = json.loads((ROOT / 'data/processed/hcc38_bound_starting_fits.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != base['observations_sha256']:
        raise ValueError('Observation bytes differ from the saved rate-bound analysis input')
    with source.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    rng = np.random.default_rng(202612223)
    records = []
    for previous in base['individual_conditions']:
        selected = [r for r in rows if r['condition'] == previous['condition']]
        t = np.array([float(r['time_days']) for r in selected])
        y = np.array([float(r['fraction_M_within_Venus']) for r in selected])
        p0 = np.array([float(r['observed_p0_M_within_Venus']) for r in selected])
        old = np.array(previous['B'])
        oldtheta = np.array([np.log(old[0, 1]), np.log(old[1, 0]), old[0, 0]])
        for limit in [1., 5., 25.]:
            lower = np.array([-16., -16., -2*limit])
            upper = np.array([np.log(limit), np.log(limit), 2*limit])
            candidates = [np.clip(oldtheta, lower, upper)]
            candidates += [np.r_[rng.uniform(np.log(.005), np.log(min(limit, .5)), 2),
                                  rng.uniform(-.3, .3)] for _ in range(15)]
            fits = [least_squares(lambda z: fraction_two_state(z, p0, t)-y,
                                  z, bounds=(lower, upper), max_nfev=5000,
                                  ftol=1e-12, xtol=1e-12, gtol=1e-12)
                    for z in candidates]
            fit = min(fits, key=lambda r: r.fun @ r.fun)
            lb, lc, a = fit.x
            b, c = np.exp(lb), np.exp(lc)
            B = np.array([[a, b], [c, 0.]])
            records.append({
                'condition': previous['condition'],
                'offdiagonal_rate_cap_per_day': limit,
                'rmse': float(np.sqrt(np.mean(fit.fun**2))),
                'sse': float(fit.fun @ fit.fun),
                'gamma_star': neutralization_threshold(B),
                'b_per_day': b, 'c_per_day': c, 'a_per_day': a,
                'rate_bound_active': bool(any(fit.active_mask[:2])),
                'optimizer_success': bool(fit.success),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        'warning': 'Descriptive identifiability diagnostic; fitted thresholds are not measurements or confidence limits.',
        'records': records,
    }, indent=2)+'\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
