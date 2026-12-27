"""Shared-capture inference with independent Beta-Binomial observations.

Each observation has its own independent latent Beta probability around the
deterministic trajectory. A single concentration is estimated in BOTH models.
This is not a model for correlated times, lineages, culture random effects or
reported means/SDs. Plug-in parametric bootstrap is not an exact finite-sample
test. All optimizations and parameter ranges are numerical.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, digamma, gammaln

from joint_inference import (BinomialSeries, probability_jacobian, neutral_rho,
                             null_to_full,
                             fit_alternative as fit_binomial_alternative)


DEFAULT_KAPPA_BOUNDS = (2., 1e6)
PROBABILITY_FLOOR = 1e-12
NESTING_TOLERANCE = 1e-5


def _minimize_bb(objective, candidates, bounds):
    """Bounded numerical fits with explicit fallback and convergence records.

Beta-function differences do not support arbitrary objective accuracy. The
gradient tolerance is for average negative log likelihood per observation.
"""
    lower, upper = np.asarray(bounds, dtype=float).T
    attempts = []
    for start in candidates:
        result = minimize(objective, np.clip(start, lower, upper), jac=True,
                          method='L-BFGS-B', bounds=bounds,
                          options={'maxiter': 800, 'ftol': 1e-11,
                                   'gtol': 1e-7, 'maxls': 60})
        attempts.append(('L-BFGS-B', result))
        if not result.success:
            restart = result.x if np.isfinite(result.fun) else np.clip(start, lower, upper)
            fallback = minimize(objective, restart, jac=True, method='SLSQP', bounds=bounds,
                                options={'maxiter': 1000, 'ftol': 1e-10})
            attempts.append(('SLSQP', fallback))
    good = [(method, result) for method, result in attempts
            if result.success and np.isfinite(result.fun) and np.isfinite(result.x).all()]
    if not good:
        details = '; '.join(f'{method}: {result.message}' for method, result in attempts)
        raise ArithmeticError(f'All Beta-Binomial optimization attempts failed: {details}')
    method, best = min(good, key=lambda pair: pair[1].fun)
    projected = np.array(best.jac, copy=True)
    projected[(best.x <= lower + 1e-7) & (projected > 0)] = 0.
    projected[(best.x >= upper - 1e-7) & (projected < 0)] = 0.
    projected_max = float(np.max(np.abs(projected)))
    return best.x, {'success': True, 'algorithm': method, 'objective': float(best.fun),
                    'iterations': int(best.nit),
                    'projected_gradient_max': projected_max,
                    'gradient_tolerance_met': bool(projected_max <= 1e-7),
                    'failed_optimization_attempts': sum(not result.success for _, result in attempts),
                    'start_objectives': [float(result.fun) for _, result in attempts],
                    'optimization_attempts': [{'algorithm': name, 'success': bool(result.success),
                                               'message': str(result.message)} for name, result in attempts]}


def _validate_options(data, gamma, starts, kappa_bounds):
    if not isinstance(data, BinomialSeries):
        raise TypeError('data must be a BinomialSeries of actual sampled counts')
    if not np.isscalar(gamma) or not np.isfinite(gamma) or gamma < 1:
        raise ValueError('gamma must be finite and >= 1')
    if not np.isfinite(50. * gamma):
        raise ValueError('gamma is too large for the computational rate bounds')
    if isinstance(starts, (bool, np.bool_)) or not isinstance(starts, (int, np.integer)) or starts < 1:
        raise ValueError('starts must be a positive integer')
    bounds = np.asarray(kappa_bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not (0 < bounds[0] < bounds[1]):
        raise ValueError('kappa_bounds must be two finite values with 0 < lower < upper')
    return tuple(np.log(bounds))


def _logpmf_score(x, n, mean, kappa):
    """Unchecked numerical kernel; score is for mean and log(concentration)."""
    alpha, beta = mean * kappa, (1. - mean) * kappa
    log_choose = gammaln(n + 1.) - gammaln(x + 1.) - gammaln(n - x + 1.)
    logpmf = log_choose + betaln(x + alpha, n - x + beta) - betaln(alpha, beta)
    da = digamma(x + alpha) - digamma(alpha)
    db = digamma(n - x + beta) - digamma(beta)
    total = digamma(n + kappa) - digamma(kappa)
    score_mean = kappa * (da - db)
    score_log_kappa = kappa * (mean * da + (1. - mean) * db - total)
    return logpmf, score_mean, score_log_kappa


def beta_binomial_logpmf_and_score(successes, trials, mean, kappa):
    """Log PMF and derivatives d(log PMF)/d(mean), d(log PMF)/d(log kappa).

Arguments broadcast. Means must be strictly between zero and one; this public
kernel does not silently clip them. Fitting clips trajectory probabilities and
reports the number of clipped fitted observations separately.
"""
    if not np.isscalar(kappa) or not np.isfinite(kappa) or kappa <= 0:
        raise ValueError('kappa must be a positive finite scalar')
    x, n, mean = np.broadcast_arrays(np.asarray(successes, dtype=float),
                                     np.asarray(trials, dtype=float),
                                     np.asarray(mean, dtype=float))
    if not all(np.isfinite(z).all() for z in (x, n, mean)):
        raise ValueError('Counts and means must be finite')
    if np.any(x != np.floor(x)) or np.any(n != np.floor(n)):
        raise ValueError('Counts and trials must be integers')
    if np.any(n < 1) or np.any(x < 0) or np.any(x > n):
        raise ValueError('Require positive trials and 0 <= successes <= trials')
    if np.any((mean <= 0) | (mean >= 1)):
        raise ValueError('Means must be strictly between zero and one')
    return _logpmf_score(x, n, mean, float(kappa))


def _probability_and_jacobian(theta, p0, t):
    raw, jac = probability_jacobian(theta, p0, t)
    clipped = (raw < PROBABILITY_FLOOR) | (raw > 1. - PROBABILITY_FLOOR)
    probability = np.clip(raw, PROBABILITY_FLOOR, 1. - PROBABILITY_FLOOR)
    jac[clipped] = 0.
    return probability, jac, int(np.sum(clipped))


def _alternative_objective(z, data):
    """Average negative log likelihood and gradient for (all theta_e, log kappa)."""
    z = np.asarray(z, dtype=float)
    full = z[:-1].reshape(data.conditions, 3)
    kappa = np.exp(z[-1])
    gradient = np.zeros_like(z)
    cost = 0.
    for e, ix in enumerate(data.groups):
        p, jac, _ = _probability_and_jacobian(full[e], data.initial[ix],
                                              data.time[ix] / data.time_scale)
        terms, score_mean, score_kappa = _logpmf_score(data.successes[ix], data.trials[ix], p, kappa)
        cost -= terms.sum()
        gradient[3 * e:3 * e + 3] = -(score_mean @ jac)
        gradient[-1] -= score_kappa.sum()
    return float(cost / len(data.time)), gradient / len(data.time)


def _null_objective(z, data, gamma):
    """Null parameters are (log b_e,log c_e for all e, [rho], log kappa)."""
    z = np.asarray(z, dtype=float)
    full, rho = null_to_full(z[:-1], data.conditions, gamma)
    kappa = np.exp(z[-1])
    gradient = np.zeros_like(z)
    cost = 0.
    for e, ix in enumerate(data.groups):
        p, jac, _ = _probability_and_jacobian(full[e], data.initial[ix],
                                              data.time[ix] / data.time_scale)
        terms, score_mean, score_kappa = _logpmf_score(data.successes[ix], data.trials[ix], p, kappa)
        cost -= terms.sum()
        base = -(score_mean @ jac)
        b_over_d, c_times_d = np.exp(full[e, 0] - rho), np.exp(full[e, 1] + rho)
        gradient[2 * e] = base[0] + base[2] * b_over_d
        gradient[2 * e + 1] = base[1] - base[2] * c_times_d
        if gamma != 1:
            gradient[2 * data.conditions] += base[2] * (-b_over_d - c_times_d)
        gradient[-1] -= score_kappa.sum()
    return float(cost / len(data.time)), gradient / len(data.time)


def _summarize(data, full, log_kappa):
    probability = np.empty(len(data.time))
    clipped = 0
    for theta, ix in zip(full, data.groups):
        probability[ix], _, count = _probability_and_jacobian(theta, data.initial[ix],
                                                               data.time[ix] / data.time_scale)
        clipped += count
    kappa = float(np.exp(log_kappa))
    log_likelihood = float(np.sum(_logpmf_score(data.successes, data.trials, probability, kappa)[0]))
    return {'probability': probability, 'kappa': kappa, 'log_kappa': float(log_kappa),
            'log_likelihood': log_likelihood, 'negative_log_likelihood': -log_likelihood,
            'fitted_probability_clip_count': clipped}


def _add_boundary_diagnostics(info, z, bounds, rate_indices, kappa_index, rho_index=None):
    info = dict(info)
    distances = np.minimum(z - np.asarray(bounds)[:, 0], np.asarray(bounds)[:, 1] - z)
    active = distances < 1e-6
    info['rate_on_computational_bound'] = bool(np.any(active[rate_indices]))
    info['kappa_on_computational_bound'] = bool(active[kappa_index])
    info['rho_on_hypothesis_bound'] = bool(active[rho_index]) if rho_index is not None else False
    # Separate a genuine hypothesis boundary from artificial numerical bounds.
    info['active_computational_bounds'] = (info['rate_on_computational_bound']
                                            or info['kappa_on_computational_bound'])
    info['global_optimality_guarantee'] = False
    return info


def _warm_vector(warm, size, field):
    if isinstance(warm, dict):
        if field in warm:
            warm = warm[field]
        elif field == 'joint_parameters' and 'full_parameters' in warm and 'log_kappa' in warm:
            warm = np.r_[np.asarray(warm['full_parameters']).ravel(), warm['log_kappa']]
        else:
            raise ValueError('Warm fit does not contain the required parameter vector')
    value = np.asarray(warm, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError('Warm parameter vector has the wrong shape or nonfinite values')
    return value


def _append_concentration_guard(candidates, initial, log_kappa_bounds):
    """Keep the original mean and add a deterministic concentration restart.

Near the Binomial limit a warm start can stop on a flat high-kappa region while
an interior concentration gives a materially better likelihood. This guard is
additional to the requested starts and does not replace the warm candidate.
"""
    target = float(np.clip(np.log(1000.), *log_kappa_bounds))
    if abs(target - initial[-1]) < np.log(2.):
        target = float(np.clip(np.log(100.), *log_kappa_bounds))
    if abs(target - initial[-1]) < 1e-8:
        target = max(log_kappa_bounds, key=lambda value: abs(value - initial[-1]))
    guard = initial.copy()
    guard[-1] = target
    candidates.append(guard)
    return float(np.exp(target))


def fit_alternative(data, gamma=4., starts=3, seed=0, warm=None,
                    kappa_bounds=DEFAULT_KAPPA_BOUNDS):
    """Independent trajectories and one jointly estimated concentration.

parameters has shape (conditions,3), in dimensionless time t/max(t).
joint_parameters concatenates those parameters and log(kappa).
One deterministic concentration restart is added even when starts=1.
"""
    log_kappa_bounds = _validate_options(data, gamma, starts, kappa_bounds)
    E = data.conditions
    bounds = [(-12., np.log(50.)), (-12., np.log(50.)), (-50. * gamma, 50. * gamma)] * E
    bounds += [log_kappa_bounds]
    rng = np.random.default_rng(seed)
    if warm is not None:
        initial = _warm_vector(warm, 3 * E + 1, 'joint_parameters')
    else:
        # A Binomial fit supplies a starting mean only, not the dispersion or inference.
        binomial = fit_binomial_alternative(data, gamma=gamma, starts=1, seed=seed)
        initial = np.r_[binomial['parameters'].ravel(), np.clip(np.log(50.), *log_kappa_bounds)]
    candidates = [initial]
    for j in range(starts - 1):
        trial = initial.copy()
        trial[:-1] += rng.normal(0., .25, len(trial) - 1)
        trial[-1] = np.clip(np.log(20. if j % 2 == 0 else 1000.), *log_kappa_bounds)
        candidates.append(trial)
    guard_kappa = _append_concentration_guard(candidates, initial, log_kappa_bounds)
    z, info = _minimize_bb(lambda value: _alternative_objective(value, data), candidates, bounds)
    full = z[:-1].reshape(E, 3)
    info = _add_boundary_diagnostics(info, z, bounds, np.arange(3 * E), -1)
    info['concentration_guard_kappa'] = guard_kappa
    info['optimization_start_count'] = len(candidates)
    return {'parameters': full, 'joint_parameters': z, 'diagnostics': info,
            'rho_each': np.array([neutral_rho(theta) for theta in full]),
            **_summarize(data, full, z[-1])}


def fit_shared_null(data, alternative, gamma=4., starts=3, seed=0, warm=None,
                    kappa_bounds=DEFAULT_KAPPA_BOUNDS):
    """Shared bounded capture and equal state growth; kappa is re-estimated."""
    log_kappa_bounds = _validate_options(data, gamma, starts, kappa_bounds)
    E = data.conditions
    limit = np.log(gamma)
    bounds = [(-12., np.log(50.))] * (2 * E)
    if gamma != 1:
        bounds += [(-limit, limit)]
    bounds += [log_kappa_bounds]
    rates = alternative['parameters'][:, :2].ravel()
    estimated_rho = float(np.clip(np.mean(alternative['rho_each']), -limit, limit))
    initial = np.r_[rates, estimated_rho, alternative['log_kappa']] if gamma != 1 else np.r_[rates, alternative['log_kappa']]

    # Public helper calls can supply an alternative fitted under different kappa
    # bounds. Reusing that fit is valid only if all mapped parameters are feasible.
    mapping_feasible = (np.all(rates >= -12.) and np.all(rates <= np.log(50.))
                        and log_kappa_bounds[0] <= alternative['log_kappa'] <= log_kappa_bounds[1])
    if E == 1 and gamma > 1 and abs(alternative['rho_each'][0]) <= limit and mapping_feasible:
        # Exact equality of the model families at this alternative solution.
        rho = float(alternative['rho_each'][0])
        z = np.r_[rates, rho, alternative['log_kappa']]
        info = _add_boundary_diagnostics({'success': True, 'analytic_single_condition_mapping': True},
                                         z, bounds, np.arange(2 * E), -1, 2 * E)
        return {'parameters': z, 'full_parameters': alternative['parameters'].copy(),
                'rho': rho, 'capture_ratio_signed': float(np.exp(rho)),
                'rho_on_bound': info['rho_on_hypothesis_bound'], 'diagnostics': info,
                **{key: alternative[key] for key in ('probability', 'kappa', 'log_kappa',
                                                     'log_likelihood', 'negative_log_likelihood',
                                                     'fitted_probability_clip_count')}}

    candidates = [initial]
    if warm is not None:
        candidates.insert(0, _warm_vector(warm, len(bounds), 'parameters'))
    rng = np.random.default_rng(seed)
    for j in range(starts - 1):
        trial = initial.copy()
        trial[:2 * E] += rng.normal(0., .2, 2 * E)
        if gamma != 1:
            trial[2 * E] = 0. if j == 0 else rng.uniform(-limit, limit)
        trial[-1] = np.clip(np.log(20. if j % 2 == 0 else 1000.), *log_kappa_bounds)
        candidates.append(trial)
    guard_kappa = _append_concentration_guard(candidates, candidates[0], log_kappa_bounds)
    z, info = _minimize_bb(lambda value: _null_objective(value, data, gamma), candidates, bounds)
    full, rho = null_to_full(z[:-1], E, gamma)
    info = _add_boundary_diagnostics(info, z, bounds, np.arange(2 * E), -1,
                                     2 * E if gamma != 1 else None)
    info['concentration_guard_kappa'] = guard_kappa
    info['optimization_start_count'] = len(candidates)
    return {'parameters': z, 'full_parameters': full, 'rho': rho,
            'capture_ratio_signed': float(np.exp(rho)), 'diagnostics': info,
            'rho_on_bound': info['rho_on_hypothesis_bound'],
            **_summarize(data, full, z[-1])}


def likelihood_ratio(data, gamma=4., starts=3, seed=0, warm_alternative=None,
                     warm_null=None, kappa_bounds=DEFAULT_KAPPA_BOUNDS):
    """Numerical LR, estimating a common kappa separately under each model."""
    alt = fit_alternative(data, gamma, starts, seed, warm_alternative, kappa_bounds)
    null = fit_shared_null(data, alt, gamma, starts, seed + 1, warm_null, kappa_bounds)
    attempts = [alt['diagnostics'], null['diagnostics']]
    refitted = False
    if null['log_likelihood'] > alt['log_likelihood'] + NESTING_TOLERANCE / 2:
        alt = fit_alternative(data, gamma, starts, seed + 2, null, kappa_bounds)
        attempts.append(alt['diagnostics'])
        refitted = True
    difference = 2 * (alt['log_likelihood'] - null['log_likelihood'])
    if difference < -NESTING_TOLERANCE:
        raise ArithmeticError('Numerical failure: alternative fits worse than nested null')
    return {'statistic': max(0., float(difference)), 'alternative': alt, 'null': null,
            'gamma': float(gamma), 'kappa_bounds': tuple(map(float, kappa_bounds)),
            'numerical_nesting_tolerance': NESTING_TOLERANCE,
            'alternative_refitted_for_nesting': refitted,
            'failed_optimization_attempts': sum(info.get('failed_optimization_attempts', 0)
                                                for info in attempts),
            'maximum_projected_gradient': max(info.get('projected_gradient_max', 0.)
                                               for info in attempts),
            'interpretation': 'Tests equal state net growth AND shared bounded capture under independent Beta-Binomial observations',
            'exact_finite_sample_guarantee': False}


def bootstrap_test(data, gamma=4., resamples=199, seed=0, starts=3,
                   bootstrap_starts=1, kappa_bounds=DEFAULT_KAPPA_BOUNDS):
    """Fitted-null Beta then Binomial bootstrap, refitting both models each time.

Plus-one adjustment does not eliminate nuisance estimation or numerical error.
Unresolved optimization failures raise instead of silently discarding samples.
Independent latent probabilities do not model time or culture correlation.
"""
    if isinstance(resamples, (bool, np.bool_)) or not isinstance(resamples, (int, np.integer)) or resamples < 19:
        raise ValueError('Use at least 19 integer resamples')
    _validate_options(data, gamma, bootstrap_starts, kappa_bounds)
    fitted = likelihood_ratio(data, gamma, starts, seed, kappa_bounds=kappa_bounds)
    rng = np.random.default_rng(seed + 1327)
    q, kappa = fitted['null']['probability'], fitted['null']['kappa']
    statistics = []
    counts = {key: 0 for key in ('alternative_rate', 'alternative_kappa', 'null_rate',
                                  'null_kappa', 'null_rho', 'probability_clip')}
    concentration = {model: [] for model in ('alternative', 'null')}
    optimization = {'failed_attempts_recovered': 0, 'replicates_with_failed_attempts': 0,
                    'replicates_with_nesting_refit': 0, 'maximum_projected_gradient': 0.,
                    'unresolved_failures': 0}
    for j in range(resamples):
        latent = rng.beta(q * kappa, (1. - q) * kappa)
        sampled = data.with_successes(rng.binomial(data.trials, latent))
        try:
            fit = likelihood_ratio(sampled, gamma, bootstrap_starts, seed + 2 * j + 9,
                                   fitted['null'], fitted['null'], kappa_bounds)
        except ArithmeticError as error:
            raise ArithmeticError(f'Beta-Binomial bootstrap replicate {j + 1}/{resamples} failed; '
                                  f'no replicate was discarded: {error}') from error
        statistics.append(fit['statistic'])
        for model in ('alternative', 'null'):
            info = fit[model]['diagnostics']
            counts[f'{model}_rate'] += info['rate_on_computational_bound']
            counts[f'{model}_kappa'] += info['kappa_on_computational_bound']
            concentration[model].append(fit[model]['kappa'])
        failed = fit['failed_optimization_attempts']
        optimization['failed_attempts_recovered'] += failed
        optimization['replicates_with_failed_attempts'] += failed > 0
        optimization['replicates_with_nesting_refit'] += fit['alternative_refitted_for_nesting']
        optimization['maximum_projected_gradient'] = max(optimization['maximum_projected_gradient'],
                                                         fit['maximum_projected_gradient'])
        counts['null_rho'] += fit['null']['rho_on_bound']
        counts['probability_clip'] += any(fit[model]['fitted_probability_clip_count'] > 0
                                          for model in ('alternative', 'null'))
    statistics = np.asarray(statistics)
    exceedances = int(np.sum(statistics >= fitted['statistic'] - 1e-9))
    return {'p_bootstrap': (exceedances + 1) / (resamples + 1),
            'exceedances': exceedances, 'resamples': int(resamples),
            'statistic': fitted['statistic'], 'fitted': fitted,
            'bootstrap_statistics': statistics, 'bootstrap_boundary_counts': counts,
            'bootstrap_kappa': {key: np.asarray(value) for key, value in concentration.items()},
            'bootstrap_optimization': optimization,
            'exact_finite_sample_guarantee': False,
            'observation_model': 'Independent known-size Beta-Binomial counts with one shared estimated concentration',
            'limitation': 'Does not model correlation across times, cultures, or lineages; concentration and rate bounds are computational.'}
