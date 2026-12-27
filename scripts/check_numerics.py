"""Inspect saved numerical checks, or repeat selected multistart comparisons."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib
import json
import math
import os
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from joint_inference import simulate_two_conditions

RECORD = ROOT / 'results/numerical_checks/multistart.json'
BACKENDS = {'binomial': 'joint_inference',
            'detection_difference': 'drift_inference',
            'beta_binomial': 'overdispersed_inference'}


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct(case, design):
    data, _ = simulate_two_conditions(seed=case['simulation_seed'],
                                      n=design['trials'], **case['generator_settings'])
    require(data.successes.tolist() == case['observed_successes'],
            f"Observed counts differ: {case['scenario']}, replicate {case['replicate']}")
    return data


def summarise(cases, design):
    groups = {}
    for backend in BACKENDS:
        selected = [case for case in cases if case['backend'] == backend]
        if not selected:
            continue
        matched_max = all_max = observed_max = 0.
        changed_draws = changed_decisions = 0
        for case in selected:
            a, b = case['configurations']
            require((a['starts'], a['bootstrap_starts']) == (2, 1) and
                    (b['starts'], b['bootstrap_starts']) == (6, 4), 'Start counts differ')
            for fit in (a, b):
                stats = np.asarray(fit['bootstrap_statistics'])
                require(len(stats) == design['resamples'] and np.isfinite(stats).all(),
                        'Invalid bootstrap statistics')
                exceed = int(np.sum(stats >= fit['observed_lr'] - 1e-9))
                require(exceed == fit['exceedances'], 'Exceedance count differs')
                require(fit['p_bootstrap'] == (exceed + 1) / (len(stats) + 1),
                        'Bootstrap p-value differs')
            difference = abs(np.asarray(b['bootstrap_statistics']) - a['bootstrap_statistics'])
            changed = case['changed_bootstrap_indices']
            require(len(changed) == len(set(changed)) and
                    all(0 <= index < design['resamples'] for index in changed),
                    'Invalid changed-draw indices')
            same = np.ones(design['resamples'], dtype=bool)
            same[changed] = False
            matched_max = max(matched_max, float(np.max(difference[same], initial=0)))
            all_max = max(all_max, float(np.max(difference)))
            observed_max = max(observed_max, abs(b['observed_lr'] - a['observed_lr']))
            changed_draws += len(changed)
            changed_decisions += (a['p_bootstrap'] <= design['alpha']) != (
                b['p_bootstrap'] <= design['alpha'])
        groups[backend] = dict(cases=len(selected),
            max_observed_lr_difference=observed_max,
            max_bootstrap_lr_difference_identical_counts=matched_max,
            max_bootstrap_lr_difference_all_draws=all_max,
            bootstrap_count_vectors_changed=changed_draws,
            rejection_decisions_changed=changed_decisions)
    return groups


def inspect_saved(report):
    for relative, expected in report['analysis_source_sha256'].items():
        require(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected,
                f'Inference source differs: {relative}')
    cases, design = report['cases'], report['design']
    require(len({(c['backend'], c['scenario'], c['replicate']) for c in cases}) == 22,
            'Expected 22 distinct multistart cases')
    for case in cases:
        reconstruct(case, design)
    summary = summarise(cases, design)
    require({key: value['cases'] for key, value in summary.items()} ==
            {'binomial': 10, 'detection_difference': 6, 'beta_binomial': 6},
            'Selected case counts differ')
    require(all(value['rejection_decisions_changed'] == 0 for value in summary.values()),
            'Saved multistart decisions differ')
    require(summary['beta_binomial']['max_bootstrap_lr_difference_identical_counts'] < 2.8e-7,
            'Matched-count beta-binomial discrepancy exceeds the reported value')
    require(summary['beta_binomial']['bootstrap_count_vectors_changed'] == 1,
            'Saved beta-binomial changed-draw count differs')
    pairs = read_csv(ROOT / 'results/numerical_checks/beta_binomial_rerun_pairs.csv')
    current = read_csv(ROOT / 'results/count_benchmarks/bb_main_replicates.csv')
    key = lambda row: (row['scenario'], int(row['replicate']))
    indexed = {key(row): row for row in current}
    require(len(pairs) == len(indexed) == 600 and
            len({key(row) for row in pairs}) == 600, 'Expected 600 paired reruns')
    changed_p = changed_decisions = 0
    for pair in pairs:
        row = indexed[key(pair)]
        require(row['status'] == 'ok' and pair['seed'] == row['seed'] and
                float(pair['p_after_restart']) == float(row['p_bootstrap']),
                'Paired beta-binomial record differs from final benchmark')
        before, after = float(pair['p_before_restart']), float(pair['p_after_restart'])
        require(0 < before <= 1 and abs(before * 200 - round(before * 200)) < 1e-8,
                'Invalid stored p-value before concentration restart')
        changed_p += before != after
        changed_decisions += (before <= .05) != (after <= .05)
    require(changed_p == 66 and changed_decisions == 0, 'Rerun comparison differs')
    starts = read_json(ROOT / 'data/processed/hcc38_bound_starting_fits.json')
    require(hashlib.sha256((ROOT / starts['observations']).read_bytes()).hexdigest() ==
            starts['observations_sha256'], 'HCC38 observations differ')
    records = read_json(ROOT / 'results/numerical_checks/hcc38_bound_sensitivity.json')['records']
    conditions = {row['condition'] for row in starts['individual_conditions']}
    require(len(records) == 15 and len(conditions) == 5 and
            {(r['condition'], r['offdiagonal_rate_cap_per_day']) for r in records} ==
            {(condition, cap) for condition in conditions for cap in (1., 5., 25.)},
            'HCC38 rate-cap design differs')
    require(all(r['optimizer_success'] and all(math.isfinite(r[k]) for k in
                ('rmse', 'sse', 'gamma_star', 'b_per_day', 'c_per_day', 'a_per_day'))
                for r in records), 'Invalid HCC38 fit record')
    return {'multistart': summary, 'beta_binomial_reruns': len(pairs),
            'rerun_p_values_changed': changed_p, 'rerun_rejection_decisions_changed': 0,
            'hcc38_rate_cap_fits': len(records)}


def refit_case(job):
    case, design = job
    data = reconstruct(case, design)
    module = importlib.import_module(BACKENDS[case['backend']])
    configurations, draws = [], []
    for starts, bootstrap_starts in ((2, 1), (6, 4)):
        likelihood_ratio = module.likelihood_ratio
        trace = []

        def tracked(sampled, *args, **kwargs):
            trace.append(sampled.successes.copy())
            return likelihood_ratio(sampled, *args, **kwargs)

        module.likelihood_ratio = tracked
        try:
            options = {'delta': design['delta']} if case['backend'] == 'detection_difference' else {}
            fitted = module.bootstrap_test(data, gamma=design['gamma'],
                resamples=design['resamples'], seed=case['bootstrap_seed'],
                starts=starts, bootstrap_starts=bootstrap_starts, **options)
        finally:
            module.likelihood_ratio = likelihood_ratio
        require(len(trace) == design['resamples'] + 1 and
                np.array_equal(trace[0], data.successes), 'Unexpected bootstrap call structure')
        draws.append(np.asarray(trace[1:]))
        configurations.append(dict(starts=starts, bootstrap_starts=bootstrap_starts,
            observed_lr=float(fitted['statistic']), p_bootstrap=float(fitted['p_bootstrap']),
            exceedances=int(fitted['exceedances']),
            bootstrap_statistics=fitted['bootstrap_statistics'].tolist()))
    return {**case, 'configurations': configurations,
            'changed_bootstrap_indices': np.flatnonzero(np.any(draws[0] != draws[1], axis=1)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='Repeat fits after checking saved records')
    parser.add_argument('--backend', choices=['all', *BACKENDS], default='all')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Run only the first N selected cases')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/numerical_checks/multistart_rerun.json')
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error('workers and limit must be positive')
    report = read_json(RECORD)
    print(json.dumps(inspect_saved(report), indent=2), flush=True)
    if args.refit:
        cases = [c for c in report['cases'] if args.backend in ('all', c['backend'])]
        if args.limit is not None:
            cases = cases[:args.limit]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            fitted = list(executor.map(refit_case, [(c, report['design']) for c in cases]))
        result = {**report, 'cases': fitted, 'summary': summarise(fitted, report['design'])}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
        print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
