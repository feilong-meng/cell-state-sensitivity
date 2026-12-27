"""Two-condition sensitivity analysis allowing bounded capture drift.

Each condition has equal state net growth under the null, but its log capture
ratio rho_e may differ: |rho_e| <= log(gamma) and |rho_0-rho_1| <= delta.
The observation model is independent, known-size Binomial sampling around a
deterministic trajectory. It does not include culture-level random effects.
The fitted-null parametric bootstrap is not an exact finite-sample test.
"""
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from joint_inference import (
    BinomialSeries, probability_jacobian, fit_alternative, fit_shared_null,
    predict, _deviance_half,
    likelihood_ratio as shared_likelihood_ratio,
    bootstrap_test as shared_bootstrap_test,
)


INTERPRETATION = (
    'Tests equal state net growth in both conditions AND bounded capture ratios '
    'with allowed log-ratio drift under the specified observation model; '
    'rejection cannot distinguish selection from excess drift or model error'
)


def _validate(data, gamma, delta, starts):
    if not isinstance(data, BinomialSeries) or data.conditions != 2:
        raise ValueError('Capture drift inference requires exactly two conditions')
    if not np.isfinite(gamma) or gamma < 1:
        raise ValueError('gamma must be finite and >=1')
    if not np.isfinite(delta) or delta < 0:
        raise ValueError('delta must be finite and >=0')
    if isinstance(starts, bool) or not isinstance(starts, int) or starts < 1:
        raise ValueError('starts must be a positive integer')


def drift_to_full(parameters):
    """Map [log b0, log c0, log b1, log c1, rho0, rho1] to B parameters."""
    z = np.asarray(parameters, dtype=float)
    if z.shape != (6,) or not np.isfinite(z).all():
        raise ValueError('Drift parameters must be a finite vector of length six')
    rates, rho = z[:4].reshape(2, 2), z[4:]
    a = np.exp(rates[:, 0] - rho) - np.exp(rates[:, 1] + rho)
    return np.column_stack([rates, a]), rho.copy()


def _project_rho(rho, limit, delta):
    """Euclidean projection onto the two-dimensional box and drift strip."""
    rho = np.asarray(rho, dtype=float)
    bounded = np.clip(rho, -limit, limit)
    if abs(bounded[0] - bounded[1]) <= delta:
        return bounded
    half = delta / 2
    midpoint = np.clip(np.mean(rho), -limit + half, limit - half)
    sign = np.sign(rho[0] - rho[1])
    return midpoint + sign * np.array([half, -half])


def _objective_drift(parameters, data):
    """Half-deviance per trial and its analytic chain-rule gradient."""
    full, rho = drift_to_full(parameters)
    gradient = np.zeros(6)
    cost = 0.
    for e, ix in enumerate(data.groups):
        p, jac = probability_jacobian(
            full[e], data.initial[ix], data.time[ix] / data.time_scale)
        q = np.clip(p, 1e-12, 1-1e-12)
        jac[(p < 1e-12) | (p > 1-1e-12)] = 0
        x, n = data.successes[ix], data.trials[ix]
        cost += _deviance_half(x, n, q)
        score = (n*q-x) / (q*(1-q))
        base = score @ jac
        b_over_d = np.exp(full[e, 0] - rho[e])
        c_times_d = np.exp(full[e, 1] + rho[e])
        gradient[2*e] = base[0] + base[2]*b_over_d
        gradient[2*e+1] = base[1] - base[2]*c_times_d
        gradient[4+e] = -base[2]*(b_over_d+c_times_d)
    return cost / data.trials.sum(), gradient / data.trials.sum()


def _annotate_shared(fitted, delta):
    fitted['delta'] = float(delta)
    fitted['interpretation'] = INTERPRETATION
    fitted['null']['rho_each'] = np.repeat(fitted['null']['rho'], 2)
    fitted['null']['capture_ratio_signed_each'] = np.exp(fitted['null']['rho_each'])
    fitted['null']['drift_on_bound'] = bool(delta == 0)
    return fitted


def _shared_warm(warm, gamma):
    if warm is None:
        return None
    warm = np.asarray(warm, dtype=float)
    if warm.shape == (6,):
        return warm[:4] if gamma == 1 else np.r_[warm[:4], np.mean(warm[4:])]
    return warm


def fit_drift_null(data, alternative, gamma=4., delta=.3, starts=3,
                   seed=0, warm=None):
    """Numerically fit the equal-growth null with two bounded capture ratios.

This constrained fit uses multiple SLSQP starts and the shared-null fit as a
feasible starting point. Convergence is not a certificate of global optimality.
"""
    _validate(data, gamma, delta, starts)
    limit = np.log(gamma)
    if delta == 0 or gamma == 1:
        null = fit_shared_null(data, alternative, gamma, starts, seed,
                               _shared_warm(warm, gamma))
        null['rho_each'] = np.repeat(null['rho'], 2)
        null['capture_ratio_signed_each'] = np.exp(null['rho_each'])
        null['drift_on_bound'] = bool(delta == 0)
        return null

    # A feasible neutralizing transformation changes no fitted probabilities.
    # Preserve exact nesting rather than optimizing an equivalent model again.
    rho_alt = np.asarray(alternative['rho_each'])
    if (np.all(np.abs(rho_alt) <= limit)
            and abs(rho_alt[0]-rho_alt[1]) <= delta):
        full = alternative['parameters'].copy()
        z = np.r_[full[:, :2].ravel(), rho_alt]
        rate_boundary = np.minimum(full[:, :2]+12., np.log(50.)-full[:, :2]) < 1e-6
        return {
            'parameters': z, 'full_parameters': full, 'rho_each': rho_alt.copy(),
            'capture_ratio_signed_each': np.exp(rho_alt),
            'probability': alternative['probability'].copy(),
            'deviance': alternative['deviance'],
            'rho_on_bound': bool(np.any(np.abs(np.abs(rho_alt)-limit) < 1e-6)),
            'drift_on_bound': bool(abs(abs(rho_alt[0]-rho_alt[1])-delta) < 1e-6),
            'diagnostics': {'success': True,
                            'active_computational_bounds': bool(rate_boundary.any()),
                            'analytic_feasible_alternative_mapping': True},
        }

    shared = fit_shared_null(data, alternative, gamma, starts, seed)
    candidates = [np.r_[shared['full_parameters'][:, :2].ravel(),
                         np.repeat(shared['rho'], 2)],
                  np.r_[alternative['parameters'][:, :2].ravel(),
                         _project_rho(rho_alt, limit, delta)]]
    if warm is not None:
        warm = np.asarray(warm, dtype=float)
        if warm.shape != (6,) or not np.isfinite(warm).all():
            raise ValueError('warm null must be a finite drift vector of length six')
        candidates.insert(0, warm)
    rng = np.random.default_rng(seed)
    for _ in range(starts-1):
        rates = alternative['parameters'][:, :2].ravel() + rng.normal(0, .3, 4)
        rho = _project_rho(rng.uniform(-limit, limit, 2), limit, delta)
        candidates.append(np.r_[rates, rho])

    bounds = [(-12., np.log(50.))]*4 + [(-limit, limit)]*2
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])
    constraint = LinearConstraint([[0., 0., 0., 0., 1., -1.]], -delta, delta)
    objective = lambda z: _objective_drift(z, data)
    results = []
    failures = []
    for start in candidates:
        start = np.clip(start, lower, upper)
        start[4:] = _project_rho(start[4:], limit, delta)
        result = minimize(objective, start, jac=True, method='SLSQP', bounds=bounds,
                          constraints=[constraint],
                          options={'maxiter': 700, 'ftol': 2e-14})
        if not result.success or not np.isfinite(result.fun):
            failures.append(str(result.message))
            continue
        feasible = np.clip(result.x, lower, upper)
        feasible[4:] = _project_rho(feasible[4:], limit, delta)
        if np.max(abs(feasible-result.x)) > 1e-7:
            failures.append('Optimizer returned an infeasible solution')
            continue
        result.x = feasible
        result.fun = objective(feasible)[0]
        results.append(result)
    if not results:
        raise ArithmeticError(f'All constrained optimization starts failed: {failures}')
    best = min(results, key=lambda r: r.fun)
    full, rho = drift_to_full(best.x)
    probability = predict(data, full)
    deviance = 2*_deviance_half(data.successes, data.trials, probability)
    if deviance > shared['deviance'] + 1e-5:
        raise ArithmeticError('Drift optimization fits worse than its feasible shared null')
    active_rates = np.minimum(best.x[:4]-lower[:4], upper[:4]-best.x[:4]) < 1e-6
    return {
        'parameters': best.x, 'full_parameters': full, 'rho_each': rho,
        'capture_ratio_signed_each': np.exp(rho),
        'probability': probability, 'deviance': deviance,
        'rho_on_bound': bool(np.any(np.abs(np.abs(rho)-limit) < 1e-6)),
        'drift_on_bound': bool(abs(abs(rho[0]-rho[1])-delta) < 1e-6),
        'diagnostics': {
            'success': True, 'active_computational_bounds': bool(active_rates.any()),
            'iterations': int(best.nit), 'objective': float(best.fun),
            'start_objectives': [float(r.fun) for r in results],
            'failed_start_messages': failures,
            'shared_null_deviance': float(shared['deviance']),
            'global_optimality_certified': False,
        },
    }


def likelihood_ratio(data, gamma=4., delta=.3, starts=3, seed=0,
                     warm_alternative=None, warm_null=None):
    _validate(data, gamma, delta, starts)
    if delta == 0 or gamma == 1:
        fitted = shared_likelihood_ratio(
            data, gamma, starts, seed, warm_alternative, _shared_warm(warm_null, gamma))
        return _annotate_shared(fitted, delta)
    alternative = fit_alternative(data, gamma, starts, seed, warm_alternative)
    null = fit_drift_null(data, alternative, gamma, delta, starts, seed+1, warm_null)
    if null['deviance'] < alternative['deviance'] - 1e-5:
        alternative = fit_alternative(data, gamma, starts, seed+2, null['full_parameters'])
        null = fit_drift_null(data, alternative, gamma, delta, starts, seed+3,
                              null['parameters'])
    difference = null['deviance'] - alternative['deviance']
    if difference < -1e-5:
        raise ArithmeticError('Numerical failure: alternative fits worse than nested null')
    return {'statistic': max(0., float(difference)), 'alternative': alternative,
            'null': null, 'gamma': float(gamma), 'delta': float(delta),
            'interpretation': INTERPRETATION}


def bootstrap_test(data, gamma=4., delta=.3, resamples=99, seed=0,
                   starts=3, bootstrap_starts=1):
    """Refit both models in every fitted-null parametric bootstrap replicate.

The plus-one adjustment accounts for finite Monte Carlo resolution, not the
estimated nuisance parameters. This is not exact finite-sample error control.
"""
    _validate(data, gamma, delta, starts)
    _validate(data, gamma, delta, bootstrap_starts)
    if not isinstance(resamples, int) or resamples < 19:
        raise ValueError('Use at least 19 integer resamples')
    if delta == 0 or gamma == 1:
        result = shared_bootstrap_test(data, gamma, resamples, seed, starts, bootstrap_starts)
        result['fitted'] = _annotate_shared(result['fitted'], delta)
        result['delta'] = float(delta)
        return result
    fitted = likelihood_ratio(data, gamma, delta, starts, seed)
    rng = np.random.default_rng(seed+1327)
    stats = []
    alternative_boundary_count = 0
    null_boundary_count = 0
    for j in range(resamples):
        sampled = data.with_successes(rng.binomial(data.trials, fitted['null']['probability']))
        fit = likelihood_ratio(
            sampled, gamma, delta, bootstrap_starts, seed+2*j+9,
            fitted['null']['full_parameters'], fitted['null']['parameters'])
        stats.append(fit['statistic'])
        alternative_boundary_count += any(
            d['active_computational_bounds'] for d in fit['alternative']['diagnostics'])
        null_boundary_count += fit['null']['diagnostics']['active_computational_bounds']
    stats = np.asarray(stats)
    exceed = int(np.sum(stats >= fitted['statistic']-1e-9))
    return {
        'p_bootstrap': (exceed+1)/(resamples+1), 'exceedances': exceed,
        'resamples': resamples, 'statistic': fitted['statistic'], 'fitted': fitted,
        'bootstrap_statistics': stats, 'delta': float(delta),
        'bootstrap_alternative_boundary_count': int(alternative_boundary_count),
        'bootstrap_null_boundary_count': int(null_boundary_count),
        'exact_finite_sample_guarantee': False,
        'observation_model': 'Independent known-size Binomial samples around deterministic trajectories',
    }
