"""One matched comparison: GFL Ia/IIa equations vs bounded shared detection.

Four specified Gaussian scenarios; no counts or branching observations supplied
to either method. The product baseline and its bootstrap are constructed here.
"""
from pathlib import Path
import os, sys, json, csv, time, argparse, hashlib
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import chi2
from gaussian_comparison import GaussianSeries, bootstrap_test, physical_parameters
from joint_inference import probability_jacobian

SCENARIOS = [
    {'name': 'null_unbiased', 'capture': 1., 'growth': 0.},
    {'name': 'null_biased', 'capture': 2., 'growth': 0.},
    {'name': 'selection_unbiased', 'capture': 1., 'growth': .08},
    {'name': 'selection_biased', 'capture': 2., 'growth': .08},
]


def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.integer, np.floating)): return x.item()
    if isinstance(x, np.bool_): return bool(x)
    raise TypeError(type(x).__name__)


def wilson(k, n):
    if not n: return [None, None]
    z = 1.959963984540054
    p, den = k/n, 1+z*z/n
    mid = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-half), float(mid+half)]


def simulate(sid, rep, sigma=.02):
    scenario = SCENARIOS[sid]
    rng = np.random.default_rng(np.random.SeedSequence([20261223, 900, sid, rep, 0]))
    t = np.tile(np.arange(2., 22., 2.), 4)
    p0 = np.tile(np.repeat([1., 0.], 10), 2)
    cond = np.repeat([0, 1], 20)
    means = np.empty(len(t))
    parameters = []
    for e, (u, v) in enumerate([(.08, .04), (.04, .07)]):
        d, s = scenario['capture'], (0. if e == 0 else scenario['growth'])
        theta = np.array([np.log(d*v*20), np.log(u/d*20), (s+v-u)*20])
        ix = cond == e
        means[ix] = probability_jacobian(theta, p0[ix], t[ix]/20)[0]
        parameters.append(theta)
    y = rng.normal(means, sigma)
    return GaussianSeries(cond, t, p0, y), {'mean': means, 'parameters': parameters,
                                           'sigma': sigma, 'scenario': scenario}


def job(args):
    sid, rep, resamples = args
    data, truth = simulate(sid, rep)
    result = {'scenario': SCENARIOS[sid]['name'], 'replicate': rep,
              'data_seed_entropy': [20261223, 900, sid, rep, 0],
              'observations': data.value.tolist(), 'status': 'ok',
              'observations_outside_unit_interval': int(np.sum((data.value < 0) | (data.value > 1)))}
    try:
        for key, gamma, stream in [('gfl_product_bootstrap', 1., 1), ('shared_detection_bootstrap', 4., 2)]:
            seed = int(np.random.SeedSequence([20261223, 900, sid, rep, stream]).generate_state(1)[0])
            fit = bootstrap_test(data, gamma, resamples, starts=2, seed=seed)
            alt = fit['fitted']['alternative']
            result[key] = {'p': fit['p_bootstrap'], 'lr': fit['statistic'],
                           'alternative_nll': alt['nll'],
                           'exceedances': fit['exceedances'], 'resamples': resamples,
                           'bootstrap_seed': seed, 'null_capture': fit['fitted']['null']['capture_ratio'],
                           'sigma_null': fit['fitted']['null']['sigma_by_condition'],
                           'alternative_active_bounds': [r['active_bounds'] for r in alt['diagnostics']],
                           'null_diagnostics': fit['fitted']['null']['diagnostics'],
                           'bootstrap_values_outside_unit_interval': fit['bootstrap_values_outside_unit_interval']}
            if gamma == 1:
                result['gfl_product_chi2'] = {'p': float(chi2.sf(fit['statistic'], data.conditions)),
                                             'lr': fit['statistic'], 'df': data.conditions}
                result['unbiased_assumption_growth_estimate'] = -physical_parameters(alt, data.time_scale)['lambda2_minus_lambda1_under_d1']
        result['alternative_nll_difference_between_methods'] = abs(
            result['gfl_product_bootstrap']['alternative_nll']-result['shared_detection_bootstrap']['alternative_nll'])
    except (ArithmeticError, ValueError, FloatingPointError) as error:
        result['status'], result['error'] = 'failed', str(error)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replicates', type=int, default=200)
    parser.add_argument('--resamples', type=int, default=199)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--label', default='main')
    args = parser.parse_args()
    out = ROOT/'results/comparison'
    out.mkdir(exist_ok=True)
    config = {'arguments': vars(args), 'scenarios': SCENARIOS,
              'sigma': .02, 'sampling': '40 independent additive Gaussian proportions, two pure initial states, times 2:2:20',
              'variance_model': 'One profiled variance per dynamical condition, shared over its initial states/times',
              'baseline': 'Python equation reimplementation of GFL 2023 Model Ia/IIa; multi-condition product LR constructed here',
              'comparison': 'All methods share data, mean dynamics, optimization domain and variance model; Gamma differs',
              'not_a_comparison_of': ['authors MATLAB software runtime', 'full branching-process model', 'cell-number inference'],
              'alpha': .05, 'no_clipping': True,
              'source_sha256': {str(p): hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                               [Path('src/gaussian_comparison.py'), Path('scripts/run_gfl_comparison.py')]}}
    (out/f'{args.label}_design.json').write_text(json.dumps(config, indent=2)+'\n')
    tasks = [(s, r, args.resamples) for s in range(len(SCENARIOS)) for r in range(args.replicates)]
    start, records = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(job, t) for t in tasks]
        for k, f in enumerate(as_completed(futures), 1):
            records.append(f.result())
            if k % max(4, len(tasks)//20) == 0:
                print(json.dumps({'completed': k, 'total': len(tasks), 'seconds': round(time.perf_counter()-start, 1),
                                  'failures': sum(r['status'] != 'ok' for r in records)}), flush=True)
    records.sort(key=lambda r: (r['scenario'], r['replicate']))
    (out/f'{args.label}_replicates.json').write_text(json.dumps(records, indent=2, default=serial)+'\n')
    summaries = []
    for scenario in SCENARIOS:
        all_rows = [r for r in records if r['scenario'] == scenario['name']]
        rows = [r for r in all_rows if r['status'] == 'ok']
        item = {'scenario': scenario['name'], 'completed': len(rows), 'failures': len(all_rows)-len(rows),
                'observations_outside_unit_interval': sum(r['observations_outside_unit_interval'] for r in all_rows),
                'methods': {}}
        for method in ['gfl_product_chi2', 'gfl_product_bootstrap', 'shared_detection_bootstrap']:
            count = sum(r[method]['p'] <= .05 for r in rows)
            item['methods'][method] = {'rejections': count, 'fraction': count/len(rows) if rows else None,
                                       'wilson_95': wilson(count, len(rows))}
        for left, right in [('gfl_product_chi2', 'gfl_product_bootstrap'),
                            ('gfl_product_bootstrap', 'shared_detection_bootstrap')]:
            a = np.array([r[left]['p'] <= .05 for r in rows], dtype=int)
            b = np.array([r[right]['p'] <= .05 for r in rows], dtype=int)
            item[left+'_minus_'+right] = {'paired_difference': float(np.mean(a-b)) if len(rows) else None,
                                         'left_only': int(np.sum((a == 1) & (b == 0))),
                                         'right_only': int(np.sum((a == 0) & (b == 1)))}
        summaries.append(item)
    report = {'design': config, 'runtime_seconds': time.perf_counter()-start, 'summaries': summaries}
    (out/f'{args.label}_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'summary': summaries, 'seconds': report['runtime_seconds']}, indent=2))


if __name__ == '__main__':
    main()
