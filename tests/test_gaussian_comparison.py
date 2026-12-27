"""Checks of the equation-based GFL Ia comparison and its capture extension."""
import numpy as np
from scipy.linalg import expm
from scipy.stats import norm
from gaussian_comparison import GaussianSeries, likelihood_ratio, bootstrap_test, physical_parameters
from joint_inference import probability_jacobian


def example(conditions=2):
    t = np.tile(np.arange(2., 22., 2.), 2*conditions)
    p0 = np.tile(np.repeat([1., 0.], 10), conditions)
    cond = np.repeat(np.arange(conditions), 20)
    y = []
    for e in range(conditions):
        theta = np.array([np.log(.08*20), np.log(.04*20), -.04*20])
        ix = cond == e
        y.extend(probability_jacobian(theta, p0[ix], t[ix]/20)[0])
    return GaussianSeries(cond, t, p0, np.asarray(y)+np.random.default_rng(72).normal(0, .012, len(t)))


def test_author_row_generator_matches_observed_trajectory():
    nu12, nu21, delta = .057, .157, .084
    A = np.array([[-nu12, nu12], [nu21, delta-nu21]])
    t = np.array([2., 5., 11., 24.])
    p0 = np.array([1., 0., .25, .75])
    theta = [np.log(nu21), np.log(nu12), nu21-nu12-delta]
    p = probability_jacobian(theta, p0, t)[0]
    expected = []
    for ti, pi in zip(t, p0):
        row = np.array([pi, 1-pi])@expm(ti*A)
        expected.append(row[0]/row.sum())
    np.testing.assert_allclose(p, expected, atol=1e-12)


def test_profile_likelihood_agrees_with_normal_density():
    d = example()
    r = likelihood_ratio(d, gamma=1, starts=2, seed=91)
    for model in ['alternative', 'null']:
        fit = r[model]
        expected = -norm.logpdf(d.value, fit['prediction'], fit['sigma_by_condition'][d.condition]).sum()
        np.testing.assert_allclose(fit['nll'], expected, atol=1e-10)
    np.testing.assert_allclose(physical_parameters(r['null'], d.time_scale)['lambda2_minus_lambda1_under_d1'], 0, atol=1e-12)


def test_single_condition_analytic_compatibility():
    r = likelihood_ratio(example(1), gamma=4, starts=2)
    assert r['statistic'] == 0
    assert r['null']['diagnostics']['analytic_compatibility']


def test_expanding_detection_range_cannot_increase_observed_lr():
    d = example()
    fixed = likelihood_ratio(d, gamma=1, starts=3, seed=2)
    bounded = likelihood_ratio(d, gamma=4, starts=3, seed=2)
    assert bounded['statistic'] <= fixed['statistic']+1e-6
    assert bounded['null']['capture_ratio'] >= .25
    assert bounded['null']['capture_ratio'] <= 4


def test_gaussian_bootstrap_and_unclipped_values():
    d = example()
    changed = d.value.copy()
    changed[0] = 1.01
    assert d.with_value(changed).value[0] == 1.01
    r = bootstrap_test(d, gamma=4, resamples=19, starts=2, seed=52)
    assert r['p_bootstrap'] == (1+r['exceedances'])/20
    assert len(r['bootstrap_statistics']) == 19
    assert np.min(r['bootstrap_statistics']) >= 0
