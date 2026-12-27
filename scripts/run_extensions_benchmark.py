"""Development checks for dispersion and capture-drift sensitivity extensions.

These scenarios were chosen after the initial benchmark revealed misspecification
risks. They are method-development results, not a held-out confirmatory study.
Raw simulated observations are paired with main runs where specified. Outer
scenario streams need not be independent; intervals are marginal Monte Carlo CIs.
"""
from pathlib import Path
import os, sys, json, csv, time, argparse, hashlib
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from joint_inference import simulate_two_conditions
from run_joint_benchmark import wilson


SCENARIOS = [
    {'name': 'bb_overdispersed_null', 'backend': 'beta_binomial', 'source_sid': 9,
     'kind': 'in_model_null', 'settings': {'capture': (2., 2.), 'overdispersion': 80.}},
    {'name': 'bb_overdispersed_selection', 'backend': 'beta_binomial', 'source_sid': 6,
     'kind': 'detectable_alternative',
     'settings': {'capture': (2., 2.), 'overdispersion': 80., 'growth_difference': (0., .08)}},
    {'name': 'bb_binomial_limit', 'backend': 'beta_binomial', 'source_sid': 1,
     'kind': 'concentration_limit_stress', 'settings': {'capture': (2., 2.)}},
    {'name': 'drift_shared_null', 'backend': 'capture_drift', 'source_sid': 1,
     'kind': 'in_model_null', 'settings': {'capture': (2., 2.)}},
    {'name': 'drift_selection', 'backend': 'capture_drift', 'source_sid': 6,
     'kind': 'detectable_alternative',
     'settings': {'capture': (2., 2.), 'growth_difference': (0., .08)}},
    {'name': 'drift_variable_capture_null', 'backend': 'capture_drift', 'source_sid': 8,
     'kind': 'in_model_null', 'settings': {'capture': (2., 2.6)}},
]


def run_job(job):
    scenario, rep, resamples, n, delta = job
    seed = 2026122200 + scenario['source_sid'] * 100000 + rep * 1000
    row = {'scenario': scenario['name'], 'backend': scenario['backend'],
           'kind': scenario['kind'], 'replicate': rep, 'seed': seed,
           'trials_per_sample': n, 'bootstrap_resamples': resamples,
           'status': 'failed'}
    try:
        data, _ = simulate_two_conditions(seed=seed, n=n, **scenario['settings'])
        if scenario['backend'] == 'beta_binomial':
            from overdispersed_inference import bootstrap_test
            extra = {}
        else:
            from drift_inference import bootstrap_test
            extra = {'delta': delta}
        fit = bootstrap_test(data, gamma=4., resamples=resamples, seed=seed+1,
                             starts=2, bootstrap_starts=1, **extra)
        alt, null = fit['fitted']['alternative'], fit['fitted']['null']
        row.update(status='ok', p_bootstrap=fit['p_bootstrap'],
                   exceedances=fit['exceedances'], lr=fit['statistic'])
        # Diagnostics are preserved verbatim across the two numerical backends.
        for key, model in [('alternative', alt), ('null', null)]:
            row[f'{key}_diagnostics'] = json.dumps(model.get('diagnostics', {}), default=convert)
            if 'kappa' in model:
                row[f'{key}_kappa'] = model['kappa']
            if 'rho_each' in model:
                row[f'{key}_rho_each'] = json.dumps(model['rho_each'], default=convert)
        row['bootstrap_boundary_diagnostics'] = json.dumps({
            key: value for key, value in fit.items()
            if 'boundary' in key or 'clip' in key}, default=convert)
        row['bootstrap_optimization'] = json.dumps(fit.get('bootstrap_optimization', {}), default=convert)
        if 'bootstrap_kappa' in fit:
            row['bootstrap_kappa_summary'] = json.dumps({
                key: {'min': float(np.min(values)), 'median': float(np.median(values)),
                      'max': float(np.max(values))}
                for key, values in fit['bootstrap_kappa'].items()})
        row['error'] = ''
    except (ArithmeticError, ValueError, FloatingPointError, RuntimeError) as error:
        row['error'] = f'{type(error).__name__}: {error}'
    return row


def convert(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['all', 'beta_binomial', 'capture_drift'], default='all')
    parser.add_argument('--replicates', type=int, default=200)
    parser.add_argument('--resamples', type=int, default=199)
    parser.add_argument('--trials', type=int, default=500)
    parser.add_argument('--delta', type=float, default=.3)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--label', default='extensions')
    args = parser.parse_args()
    selected = [s for s in SCENARIOS if args.backend == 'all' or s['backend'] == args.backend]
    out = ROOT / 'results/count_benchmarks'
    out.mkdir(exist_ok=True)
    design = {'date': '2026-12-22', 'arguments': vars(args), 'scenarios': selected,
              'alpha': .05, 'gamma': 4., 'delta_definition': 'abs(log(d1)-log(d2)) <= delta',
              'beta_binomial_concentration': 'One common kappa, separately estimated in null and alternative',
              'status': 'Development benchmark chosen after main benchmark; not independent confirmation',
              'seed_rule': '2026122200 + source_sid*100000 + replicate*1000; paired with main where observation model matches',
              'implementation_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in [ROOT / 'src/joint_inference.py',
                                                     ROOT / 'src/overdispersed_inference.py',
                                                     ROOT / 'src/drift_inference.py', Path(__file__)]},
              'warning': 'Neither extension handles correlated longitudinal or culture measurements; not combined with each other'}
    (out / f'{args.label}_design.json').write_text(json.dumps(design, indent=2) + '\n')
    start = time.perf_counter()
    jobs = [(s, r, args.resamples, args.trials, args.delta) for s in selected for r in range(args.replicates)]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if i % max(5, len(jobs)//20) == 0:
                print(json.dumps({'completed': i, 'total': len(jobs),
                                  'seconds': round(time.perf_counter()-start, 1),
                                  'failures': sum(r['status'] != 'ok' for r in records)}), flush=True)
    records.sort(key=lambda r: (r['scenario'], r['replicate']))
    keys = list(dict.fromkeys(key for row in records for key in row))
    with (out / f'{args.label}_replicates.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    summaries = []
    for scenario in selected:
        rows = [r for r in records if r['scenario'] == scenario['name'] and r['status'] == 'ok']
        k, n = sum(r['p_bootstrap'] <= .05 for r in rows), len(rows)
        summaries.append({'scenario': scenario['name'], 'kind': scenario['kind'], 'completed': n,
                          'failures': args.replicates-n, 'rejections': k,
                          'rejection_fraction': k/n if n else None,
                          'wilson_95_mc_interval': wilson(k, n),
                          'missing_outcome_rejection_fraction_range': [k/args.replicates, (k+args.replicates-n)/args.replicates]})
    result = {'design': design, 'summaries': summaries, 'runtime_seconds': time.perf_counter()-start}
    (out / f'{args.label}_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
