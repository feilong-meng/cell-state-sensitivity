"""Matched comparison with GFL (2023), measurement-error Model Ia/IIa.

This is an equation-based Python reimplementation, not the authors' MATLAB
software or their full branching-process likelihood. Independent conditions
have separate profiled Gaussian variances. The multi-condition product test
and capture-sensitive extension are constructed here, not attributed to GFL.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares, minimize
from joint_inference import probability_jacobian, neutral_rho, null_to_full


@dataclass
class GaussianSeries:
    condition: np.ndarray
    time: np.ndarray
    initial: np.ndarray
    value: np.ndarray

    def __post_init__(self):
        arrays = [np.asarray(x, dtype=float) for x in
                  (self.condition, self.time, self.initial, self.value)]
        if any(x.ndim != 1 or not x.size for x in arrays):
            raise ValueError('Inputs must be nonempty one-dimensional arrays')
        if any(x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays):
            raise ValueError('Inputs must have matching shapes and finite values')
        c, t, p, y = arrays
        if np.any(c != np.floor(c)) or not np.array_equal(np.unique(c), np.arange(len(np.unique(c)))):
            raise ValueError('Condition indices must be contiguous integers from zero')
        if np.any(t <= 0) or np.any((p < 0) | (p > 1)):
            raise ValueError('Positive times and initial proportions in [0,1] required')
        # Gaussian measurement errors may produce values outside [0,1]. Do not clip.
        self.condition = c.astype(int)
        self.time, self.initial, self.value = t, p, y
        self.time_scale = float(t.max())
        self.conditions = len(np.unique(c))
        self.groups = [np.flatnonzero(c == e) for e in range(self.conditions)]
        if any(len(ix) < 4 for ix in self.groups):
            raise ValueError('At least four observations per condition required')

    def with_value(self, value):
        return GaussianSeries(self.condition, self.time, self.initial, value)


def _bounds(data):
    # Same broad domain for every method and Gamma: rates <= 5/day,
    # absolute diagonal difference <= 40/day; Gamma up to 4 is nested.
    T = data.time_scale
    return np.array([np.log(1e-7*T)]*2 + [-40*T]), np.array([np.log(5*T)]*2 + [40*T])


def _prediction(data, full):
    out = np.empty(len(data.value))
    for ix, theta in zip(data.groups, full):
        out[ix] = probability_jacobian(theta, data.initial[ix], data.time[ix]/data.time_scale)[0]
    return out


def _summarize(data, full, diagnostics, rho=None):
    q = _prediction(data, full)
    sse = np.array([np.sum((data.value[ix]-q[ix])**2) for ix in data.groups])
    n = np.array([len(ix) for ix in data.groups])
    if np.any(sse <= 1e-20):
        raise ArithmeticError('Residual variance is zero or too small for Gaussian profile likelihood')
    sigma = np.sqrt(sse/n)
    nll = .5*np.sum(n*(np.log(2*np.pi*sigma**2)+1))
    result = {'full_parameters': np.asarray(full), 'prediction': q, 'sse_by_condition': sse,
              'sigma_by_condition': sigma, 'nll': float(nll), 'sse': float(sse.sum()),
              'rmse': float(np.sqrt(sse.sum()/n.sum())), 'diagnostics': diagnostics,
              'rho_each': np.array([neutral_rho(z) for z in full])}
    if rho is not None:
        result['rho'] = float(rho)
        result['capture_ratio'] = float(np.exp(rho))
    return result


def fit_alternative(data, starts=3, seed=0, warm=None):
    rng = np.random.default_rng(seed)
    lo, hi = _bounds(data)
    full, diagnostics = [], []
    for e, ix in enumerate(data.groups):
        def fun(theta):
            return probability_jacobian(theta, data.initial[ix], data.time[ix]/data.time_scale)[0]-data.value[ix]
        def jac(theta):
            return probability_jacobian(theta, data.initial[ix], data.time[ix]/data.time_scale)[1]
        candidates = [np.array([0., 0., 0.]) if warm is None else np.asarray(warm)[e]]
        for _ in range(starts-1):
            candidates.append(np.r_[rng.uniform(-2, 1.5, 2), rng.uniform(-2, 2)])
        fitted = [least_squares(fun, np.clip(z, lo, hi), jac=jac, bounds=(lo, hi),
                                ftol=1e-11, xtol=1e-11, gtol=1e-10, max_nfev=600) for z in candidates]
        valid = [r for r in fitted if r.success and np.isfinite(r.fun).all()]
        if not valid:
            raise ArithmeticError('No successful alternative fit')
        best = min(valid, key=lambda r: r.fun@r.fun)
        full.append(best.x)
        diagnostics.append({'success': True, 'active_bounds': best.active_mask.tolist(),
                            'cost': float(best.fun@best.fun), 'nfev': int(best.nfev)})
    return _summarize(data, np.asarray(full), diagnostics)


def fit_null(data, alternative, gamma=4., starts=3, seed=0, warm=None):
    if not np.isfinite(gamma) or not 1 <= gamma <= 4:
        raise ValueError('This matched benchmark uses 1 <= Gamma <= 4')
    E = data.conditions
    if E == 1 and abs(alternative['rho_each'][0]) <= np.log(gamma)+1e-12:
        rho = float(alternative['rho_each'][0])
        result = _summarize(data, alternative['full_parameters'],
                            {'analytic_compatibility': True}, rho)
        result['parameters'] = np.r_[alternative['full_parameters'][:, :2].ravel(), rho] if gamma > 1 else alternative['full_parameters'][:, :2].ravel()
        return result
    lo, hi = _bounds(data)
    lower = np.tile(lo[:2], E).tolist()+([] if gamma == 1 else [-np.log(gamma)])
    upper = np.tile(hi[:2], E).tolist()+([] if gamma == 1 else [np.log(gamma)])
    def objective(z):
        full, rho = null_to_full(z, E, gamma)
        cost, gradient = 0., np.zeros_like(z)
        for e, ix in enumerate(data.groups):
            p, jac = probability_jacobian(full[e], data.initial[ix], data.time[ix]/data.time_scale)
            residual = p-data.value[ix]
            sse = max(float(residual@residual), 1e-20)
            cost += .5*len(ix)*np.log(sse/len(ix))
            base = len(ix)*(residual@jac)/sse
            bd, cd = np.exp(full[e, 0]-rho), np.exp(full[e, 1]+rho)
            gradient[2*e] = base[0]+base[2]*bd
            gradient[2*e+1] = base[1]-base[2]*cd
            if gamma > 1:
                gradient[-1] += base[2]*(-bd-cd)
        return cost/len(data.value), gradient/len(data.value)
    rng = np.random.default_rng(seed)
    rates = alternative['full_parameters'][:, :2].ravel()
    rho = float(np.clip(np.mean(alternative['rho_each']), -np.log(gamma), np.log(gamma)))
    candidates = [np.r_[rates, rho] if gamma > 1 else rates.copy()]
    if warm is not None:
        candidates.insert(0, warm)
    for k in range(starts-1):
        z = rates+rng.normal(0, .25, 2*E)
        candidates.append(np.r_[z, 0. if k == 0 else rng.uniform(-np.log(gamma), np.log(gamma))] if gamma > 1 else z)
    fitted = []
    for z in candidates:
        result = minimize(objective, np.clip(z, lower, upper), jac=True, method='L-BFGS-B',
                          bounds=list(zip(lower, upper)),
                          options={'ftol': 1e-12, 'gtol': 1e-8, 'maxiter': 600, 'maxls': 40})
        if result.success and np.isfinite(result.fun):
            fitted.append(result)
    if not fitted:
        raise ArithmeticError('No successful null fit')
    best = min(fitted, key=lambda r: r.fun)
    full, rho = null_to_full(best.x, E, gamma)
    active = np.minimum(best.x-lower, np.asarray(upper)-best.x) < 1e-6
    result = _summarize(data, full, {'success': True, 'active_bounds': active.tolist(),
                                   'iterations': int(best.nit)}, rho)
    result['parameters'] = best.x
    return result


def likelihood_ratio(data, gamma=4., starts=3, seed=0, warm_alternative=None, warm_null=None):
    alt = fit_alternative(data, starts, seed, warm_alternative)
    null = fit_null(data, alt, gamma, starts, seed+1, warm_null)
    if null['nll'] < alt['nll']-1e-6:
        alt = fit_alternative(data, starts, seed+2, null['full_parameters'])
    lr = 2*(null['nll']-alt['nll'])
    if lr < -1e-5:
        raise ArithmeticError('Nested Gaussian models failed numerical nesting')
    return {'statistic': max(0., float(lr)), 'alternative': alt, 'null': null, 'gamma': gamma}


def bootstrap_test(data, gamma=4., resamples=199, starts=3, seed=0):
    if not isinstance(resamples, int) or resamples < 19:
        raise ValueError('At least 19 resamples required')
    fit = likelihood_ratio(data, gamma, starts, seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 741]))
    statistics = []
    outside = 0
    for j in range(resamples):
        y = rng.normal(fit['null']['prediction'], fit['null']['sigma_by_condition'][data.condition])
        outside += int(np.sum((y < 0) | (y > 1)))
        sample = data.with_value(y)
        f = likelihood_ratio(sample, gamma, 1, seed+j+1,
                             fit['null']['full_parameters'], fit['null']['parameters'])
        statistics.append(f['statistic'])
    exceed = int(np.sum(np.asarray(statistics) >= fit['statistic']-1e-9))
    return {'p_bootstrap': (exceed+1)/(resamples+1), 'exceedances': exceed,
            'resamples': resamples, 'fitted': fit, 'statistic': fit['statistic'],
            'bootstrap_statistics': np.asarray(statistics),
            'bootstrap_values_outside_unit_interval': outside}


def physical_parameters(fit, time_scale):
    p = fit['full_parameters']
    b, c, a = np.exp(p[:, 0])/time_scale, np.exp(p[:, 1])/time_scale, p[:, 2]/time_scale
    return {'nu21': b, 'nu12': c, 'lambda2_minus_lambda1_under_d1': b-c-a}
