import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from cellstate_bias import composition
from joint_inference import (
    BinomialSeries, simulate_two_conditions, neutral_rho, predict, _deviance_half,
    likelihood_ratio as shared_likelihood_ratio,
)
from drift_inference import (
    drift_to_full, fit_drift_null, _objective_drift, _project_rho,
    likelihood_ratio, bootstrap_test,
)


def test_drift_parameterization_and_gradient():
    data, _ = simulate_two_conditions(seed=2, n=400, capture=(1.5, 2.))
    z = np.array([np.log(.8), np.log(.5), np.log(.4), np.log(.9), .2, -.1])
    full, rho = drift_to_full(z)
    assert np.allclose([neutral_rho(theta) for theta in full], rho)
    for theta, d in zip(full, np.exp(rho)):
        B = np.array([[theta[2], np.exp(theta[0])], [np.exp(theta[1]), 0.]])
        D = np.diag([d, 1.])
        A = np.linalg.solve(D, B @ D)
        assert np.allclose(A.sum(axis=0), A.sum(axis=0)[0])
        p0 = .2
        p_from_B = composition(B, [p0, 1-p0], [.1, .7])
        true_initial = np.array([p0/d, 1-p0])
        true_initial /= true_initial.sum()
        recaptured = composition(A, true_initial, [.1, .7]) @ D
        recaptured /= recaptured.sum(axis=1, keepdims=True)
        assert np.allclose(p_from_B, recaptured)
    value, gradient = _objective_drift(z, data)
    numerical = approx_derivative(lambda x: _objective_drift(x, data)[0], z,
                                  method='3-point').ravel()
    assert value >= 0
    assert np.allclose(gradient, numerical, rtol=1e-5, atol=1e-9)


def test_zero_delta_exactly_reuses_shared_model():
    data, _ = simulate_two_conditions(seed=5, n=1000, capture=(1.4, 2.1))
    shared = shared_likelihood_ratio(data, gamma=4, starts=3, seed=7)
    drift = likelihood_ratio(data, gamma=4, delta=0, starts=3, seed=7)
    assert drift['statistic'] == shared['statistic']
    assert np.array_equal(drift['null']['probability'], shared['null']['probability'])
    assert np.all(drift['null']['rho_each'] == shared['null']['rho'])


def test_larger_allowed_drift_weakens_lr_and_eventually_saturates():
    data, _ = simulate_two_conditions(seed=6, n=10000, growth_difference=(0., .08))
    deltas = [0., .15, .4, 2*np.log(4), 8.]
    fits = [likelihood_ratio(data, gamma=4, delta=d, starts=3, seed=7) for d in deltas]
    statistics = np.array([r['statistic'] for r in fits])
    assert statistics[0] > 100
    assert np.all(np.diff(statistics) <= 1e-5)
    assert statistics[-2] == statistics[-1] == 0.
    assert fits[-1]['null']['diagnostics']['analytic_feasible_alternative_mapping']
    for delta, fitted in zip(deltas, fits):
        rho = fitted['null']['rho_each']
        assert np.all(abs(rho) <= np.log(4)+1e-9)
        assert abs(rho[0]-rho[1]) <= delta+1e-9


def test_capture_bound_remains_when_drift_constraint_is_redundant():
    data, _ = simulate_two_conditions(seed=8, n=20000, capture=(3., 3.))
    first = likelihood_ratio(data, gamma=1.1, delta=2*np.log(1.1), starts=3, seed=2)
    second = likelihood_ratio(data, gamma=1.1, delta=2., starts=3, seed=2)
    assert first['statistic'] > 10
    assert first['statistic'] == pytest.approx(second['statistic'], abs=1e-5)
    assert np.all(abs(first['null']['rho_each']) <= np.log(1.1)+1e-9)


def test_gamma_one_makes_delta_irrelevant():
    data, _ = simulate_two_conditions(seed=9, n=300)
    shared = shared_likelihood_ratio(data, gamma=1, starts=2, seed=3)
    fitted = likelihood_ratio(data, gamma=1, delta=.5, starts=2, seed=3)
    assert fitted['statistic'] == shared['statistic']
    assert np.array_equal(fitted['null']['rho_each'], np.zeros(2))


@pytest.mark.parametrize('bound', [-12., np.log(50.)])
def test_exact_mapping_preserves_computational_rate_boundary_diagnostic(bound):
    data, _ = simulate_two_conditions(seed=2, n=300)
    full, rho = drift_to_full([bound, 0., 0., 0., .1, -.1])
    probability = predict(data, full)
    alternative = {'parameters': full, 'rho_each': rho, 'probability': probability,
                   'deviance': 2*_deviance_half(data.successes, data.trials, probability)}
    null = fit_drift_null(data, alternative, gamma=4, delta=.3)
    assert null['deviance'] == alternative['deviance']
    assert null['diagnostics']['analytic_feasible_alternative_mapping']
    assert null['diagnostics']['active_computational_bounds']


def test_bootstrap_refits_and_discloses_nuisance_approximation(monkeypatch):
    import drift_inference
    data, _ = simulate_two_conditions(seed=2, n=300, capture=(1.5, 2.))
    original = drift_inference.likelihood_ratio
    seen_successes = []

    def tracked(sampled, *args, **kwargs):
        seen_successes.append(sampled.successes.copy())
        return original(sampled, *args, **kwargs)

    monkeypatch.setattr(drift_inference, 'likelihood_ratio', tracked)
    first = bootstrap_test(data, delta=.2, resamples=19, seed=11, starts=2)
    assert len(seen_successes) == 20
    assert any(not np.array_equal(x, data.successes) for x in seen_successes[1:])
    assert first['exact_finite_sample_guarantee'] is False
    assert len(first['bootstrap_statistics']) == 19
    assert first['p_bootstrap'] == (first['exceedances']+1)/20
    assert 0 < first['p_bootstrap'] <= 1
    second = bootstrap_test(data, delta=.2, resamples=19, seed=11, starts=2)
    assert np.array_equal(first['bootstrap_statistics'], second['bootstrap_statistics'])
    assert first['p_bootstrap'] == second['p_bootstrap']


def test_projection_and_invalid_inputs():
    assert np.allclose(_project_rho([10., -.9], 1., .3), [1., .7])
    assert np.allclose(_project_rho([-10., .9], 1., .3), [-1., -.7])
    data, _ = simulate_two_conditions(seed=2)
    for delta in [-.1, np.nan, np.inf]:
        with pytest.raises(ValueError, match='delta'):
            likelihood_ratio(data, delta=delta)
    with pytest.raises(ValueError, match='gamma'):
        likelihood_ratio(data, gamma=.9)
    with pytest.raises(ValueError, match='starts'):
        likelihood_ratio(data, starts=True)
    ix = data.condition == 0
    single = BinomialSeries(np.zeros(ix.sum()), data.time[ix], data.initial[ix],
                            data.successes[ix], data.trials[ix])
    with pytest.raises(ValueError, match='two conditions'):
        likelihood_ratio(single)
