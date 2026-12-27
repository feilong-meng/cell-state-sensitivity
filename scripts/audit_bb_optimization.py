#!/usr/bin/env python3
"""Compare two optimization efforts in six preselected Beta-Binomial cases.

The inference module is unchanged. Each worker temporarily wraps its public LR
function to record the actual count vectors passed by the public bootstrap API.
Matched RNG seeds alone do not guarantee matched Beta-Binomial draws when the
fitted null changes. Differences on matched draws are therefore reported apart.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import scipy
from joint_inference import simulate_two_conditions
import overdispersed_inference as bb

SCENARIOS = (
    dict(name='bb_overdispersed_null', source_sid=9,
         settings=dict(capture=(2., 2.), overdispersion=80.)),
    dict(name='bb_overdispersed_selection', source_sid=6,
         settings=dict(capture=(2., 2.), overdispersion=80., growth_difference=(0., .08))),
    dict(name='bb_binomial_limit', source_sid=1,
         settings=dict(capture=(2., 2.))),
)
RESAMPLES, TRIALS, GAMMA, ALPHA = 199, 500, 4., .05
CONFIGURATIONS = ((2, 1), (6, 4))


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_hash(counts):
    return hashlib.sha256(np.asarray(counts, dtype='<i8').tobytes()).hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def fit_diagnostics(fit):
    output = dict(statistic=float(fit['statistic']), models={})
    for model in ('alternative', 'null'):
        info = fit[model]['diagnostics']
        output['models'][model] = {
            key: info.get(key) for key in (
                'algorithm', 'projected_gradient_max', 'gradient_tolerance_met',
                'rate_on_computational_bound', 'kappa_on_computational_bound',
                'rho_on_hypothesis_bound', 'failed_optimization_attempts')
        }
    return output


def run_configuration(data, bootstrap_seed, starts, bootstrap_starts):
    """Use the actual public API and capture its input draws and final diagnostics."""
    original_lr = bb.likelihood_ratio
    trace = []

    def tracked_lr(sampled, *args, **kwargs):
        fit = original_lr(sampled, *args, **kwargs)
        trace.append((sampled.successes.copy(), fit_diagnostics(fit)))
        return fit

    started = time.perf_counter()
    bb.likelihood_ratio = tracked_lr
    try:
        fit = bb.bootstrap_test(data, gamma=GAMMA, resamples=RESAMPLES,
                                seed=bootstrap_seed, starts=starts,
                                bootstrap_starts=bootstrap_starts)
    finally:
        bb.likelihood_ratio = original_lr
    if len(trace) != RESAMPLES+1 or not np.array_equal(trace[0][0], data.successes):
        raise RuntimeError('Bootstrap trace does not match its documented call structure')
    observed = fit['fitted']
    draws = np.asarray([entry[0] for entry in trace[1:]], dtype=np.int64)
    statistics = np.asarray([entry[1]['statistic'] for entry in trace[1:]])
    if not np.array_equal(statistics, fit['bootstrap_statistics']):
        raise RuntimeError('Recorded LR calls disagree with returned bootstrap statistics')
    diagnostics = [entry[1] for entry in trace]
    gradients = np.array([[record['models'][model]['projected_gradient_max']
                           for model in ('alternative', 'null')] for record in diagnostics])
    met = np.array([[record['models'][model]['gradient_tolerance_met']
                    for model in ('alternative', 'null')] for record in diagnostics], dtype=bool)
    result = dict(
        starts=starts, bootstrap_starts=bootstrap_starts,
        observed_lr=fit['statistic'], p_bootstrap=fit['p_bootstrap'],
        exceedances=fit['exceedances'], reject_at_alpha_0_05=bool(fit['p_bootstrap'] <= ALPHA),
        observed_models={model: {
            key: observed[model][key] for key in (
                'kappa', 'log_kappa', 'log_likelihood', 'probability', 'diagnostics')}
            for model in ('alternative', 'null')},
        observed_fit_diagnostics=diagnostics[0],
        null_rho=observed['null']['rho'],
        bootstrap_statistics=fit['bootstrap_statistics'],
        bootstrap_kappa=fit['bootstrap_kappa'],
        bootstrap_boundary_counts=fit['bootstrap_boundary_counts'],
        bootstrap_optimization=fit['bootstrap_optimization'],
        bootstrap_fit_diagnostics=diagnostics[1:],
        bootstrap_count_array_sha256=count_hash(draws),
        bootstrap_count_row_sha256=[count_hash(row) for row in draws],
        selected_fit_gradient_tolerance_unmet_count=int(np.sum(~met)),
        observed_gradient_tolerance_unmet_count=int(np.sum(~met[0])),
        bootstrap_replicates_with_unmet_gradient=int(np.sum(np.any(~met[1:], axis=1))),
        selected_fit_max_projected_gradient=float(np.max(gradients)),
        runtime_seconds=time.perf_counter()-started,
    )
    return result, draws, met


def run_case(scenario, replicate):
    started = time.perf_counter()
    seed = 2026122200 + scenario['source_sid']*100000 + replicate*1000
    data, _ = simulate_two_conditions(seed=seed, n=TRIALS, **scenario['settings'])
    configurations = [run_configuration(data, seed+1, *setting) for setting in CONFIGURATIONS]
    original, expanded = configurations[0][0], configurations[1][0]
    draws0, draws1 = configurations[0][1], configurations[1][1]
    same_draw = np.all(draws0 == draws1, axis=1)
    count_difference = draws1-draws0
    stat0 = np.asarray(original['bootstrap_statistics'])
    stat1 = np.asarray(expanded['bootstrap_statistics'])
    absolute_difference = abs(stat1-stat0)
    exceed0 = stat0 >= original['observed_lr']-1e-9
    exceed1 = stat1 >= expanded['observed_lr']-1e-9
    gradient_unmet = np.any(~configurations[0][2][1:], axis=1) | np.any(
        ~configurations[1][2][1:], axis=1)
    same_with_unmet = same_draw & gradient_unmet

    def maximum(values, mask):
        return float(np.max(values[mask])) if np.any(mask) else None

    return dict(
        scenario=scenario['name'], source_sid=scenario['source_sid'], replicate=replicate,
        status='ok', simulation_seed=seed, bootstrap_seed=seed+1, settings=scenario['settings'],
        observed_successes=data.successes, observed_successes_sha256=count_hash(data.successes),
        original_setting=original, expanded_setting=expanded,
        observed_lr_abs_difference=abs(expanded['observed_lr']-original['observed_lr']),
        p_abs_difference=abs(expanded['p_bootstrap']-original['p_bootstrap']),
        rejection_classification_changed=(expanded['reject_at_alpha_0_05'] !=
                                          original['reject_at_alpha_0_05']),
        bootstrap_lr_max_abs_difference_all_draws=float(np.max(absolute_difference)),
        bootstrap_lr_median_abs_difference_all_draws=float(np.median(absolute_difference)),
        bootstrap_lr_max_abs_difference_identical_draws=maximum(absolute_difference, same_draw),
        bootstrap_lr_max_abs_difference_changed_draws=maximum(absolute_difference, ~same_draw),
        bootstrap_lr_max_abs_difference_identical_draws_with_unmet_gradient=maximum(
            absolute_difference, same_with_unmet),
        bootstrap_exceedance_classification_changes=int(np.sum(exceed0 != exceed1)),
        bootstrap_exceedance_changes_identical_draws=int(np.sum((exceed0 != exceed1) & same_draw)),
        bootstrap_exceedance_changes_changed_draws=int(np.sum((exceed0 != exceed1) & ~same_draw)),
        bootstrap_count_arrays_identical=bool(np.all(same_draw)),
        bootstrap_resamples_with_identical_counts=int(same_draw.sum()),
        bootstrap_resamples_with_changed_counts=int((~same_draw).sum()),
        changed_draw_indices_zero_based=np.flatnonzero(~same_draw),
        bootstrap_changed_count_entries=int(np.sum(count_difference != 0)),
        bootstrap_count_max_abs_difference=int(np.max(abs(count_difference))),
        generating_null_probability_max_abs_difference=float(np.max(abs(
            expanded['observed_models']['null']['probability']-
            original['observed_models']['null']['probability']))),
        generating_null_log_kappa_abs_difference=abs(
            expanded['observed_models']['null']['log_kappa']-
            original['observed_models']['null']['log_kappa']),
        bootstrap_same_draws_with_unmet_gradient_count=int(same_with_unmet.sum()),
        comparison_interpretation=(
            'All generated counts match; paired bootstrap LR differences isolate numerical fitting.'
            if np.all(same_draw) else
            'Fitted-null changes produced different counts despite equal RNG seeds. All-draw '
            'LR and p changes mix generation and optimization; matched-draw comparisons are separate.'),
        runtime_seconds=time.perf_counter()-started,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path,
                        default=ROOT/'results/phase2/bb_optimization_audit.json',
                        help='JSON output path; use a separate path to preserve earlier audits')
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('workers must be between 1 and 4')
    started = time.perf_counter()
    protected = [ROOT/'src/joint_inference.py', ROOT/'src/overdispersed_inference.py']
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in protected}
    jobs = [(scenario, rep) for scenario in SCENARIOS for rep in (0, 1)]
    print(json.dumps({'selection_before_fitting': [
        {'scenario': scenario['name'], 'replicate': rep,
         'simulation_seed': 2026122200+scenario['source_sid']*100000+rep*1000}
        for scenario, rep in jobs]}), flush=True)
    cases = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(run_case, scenario, rep): (scenario, rep)
                   for scenario, rep in jobs}
        for future in as_completed(pending):
            scenario, rep = pending[future]
            try:
                result = future.result()
            except Exception as error:
                result = dict(scenario=scenario['name'], replicate=rep, status='failed',
                              error_type=type(error).__name__, error=str(error))
            cases.append(result)
            print(json.dumps({'completed': len(cases), 'total': len(jobs),
                              'scenario': result['scenario'], 'replicate': result['replicate'],
                              'status': result['status'],
                              'elapsed_seconds': round(time.perf_counter()-started, 1)}), flush=True)
    order = {scenario['name']: i for i, scenario in enumerate(SCENARIOS)}
    cases.sort(key=lambda row: (order[row['scenario']], row['replicate']))
    ok = [row for row in cases if row['status'] == 'ok']
    unchanged = all(sha256_file(path) == hashes[str(path.relative_to(ROOT))] for path in protected)
    summary = dict(selected_cases=len(jobs), completed_cases=len(ok),
                   failed_cases=len(jobs)-len(ok), protected_inputs_unchanged=unchanged)
    for key in ('observed_lr_abs_difference', 'p_abs_difference',
                'bootstrap_lr_max_abs_difference_all_draws',
                'bootstrap_lr_max_abs_difference_identical_draws',
                'bootstrap_lr_max_abs_difference_identical_draws_with_unmet_gradient'):
        summary['max_'+key] = max((row[key] for row in ok if row[key] is not None), default=None)
    summary.update(
        rejection_classification_changes=sum(row['rejection_classification_changed'] for row in ok),
        cases_with_changed_bootstrap_counts=sum(not row['bootstrap_count_arrays_identical'] for row in ok),
        bootstrap_resamples_with_changed_counts=sum(row['bootstrap_resamples_with_changed_counts'] for row in ok),
        bootstrap_exceedance_changes_identical_draws=sum(row['bootstrap_exceedance_changes_identical_draws'] for row in ok),
        bootstrap_exceedance_changes_changed_draws=sum(row['bootstrap_exceedance_changes_changed_draws'] for row in ok),
        max_selected_fit_projected_gradient=max((row[setting]['selected_fit_max_projected_gradient']
                                                for row in ok for setting in ('original_setting', 'expanded_setting')), default=None),
    )
    result = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        selection_rule='Replicates 0 and 1 of three specified scenarios, fixed before fitting; no selection by p-value.',
        design=dict(scenarios=SCENARIOS, trials=TRIALS, gamma=GAMMA, resamples=RESAMPLES,
                    alpha=ALPHA, workers=args.workers,
                    original=dict(starts=2, bootstrap_starts=1),
                    expanded=dict(starts=6, bootstrap_starts=4),
                    seed_rule='2026122200 + source_sid*100000 + replicate*1000; bootstrap seed = simulation seed + 1'),
        provenance=dict(protected_input_sha256=hashes, script_sha256=sha256_file(Path(__file__)),
                        numpy_version=np.__version__, scipy_version=scipy.__version__, python_version=sys.version),
        summary=summary, cases=cases, runtime_seconds=time.perf_counter()-started,
        scope='Numerical sensitivity in six fixed realizations, not a global optimization certificate, full benchmark validation, or finite-sample error guarantee.',
    )
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=json_value, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2), flush=True)
    if len(ok) != len(jobs) or not unchanged:
        raise SystemExit('Audit incomplete or protected source changed; inspect output JSON')


if __name__ == '__main__':
    main()
