import numpy as np
import pytest
import json
from pathlib import Path
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import betabinom

from joint_inference import BinomialSeries, simulate_two_conditions
from overdispersed_inference import (beta_binomial_logpmf_and_score,
                                    _alternative_objective, _null_objective,
                                    likelihood_ratio, bootstrap_test,
                                    fit_alternative, fit_shared_null)


@pytest.mark.parametrize('kappa', [2., 17.3, 500., 1e6])
def test_beta_binomial_logpmf_matches_scipy(kappa):
    n = np.array([1, 3, 10, 100, 500])
    x = np.array([0, 1, 5, 100, 300])
    mean = np.array([.2, .01, .5, .95, .63])
    got, _, _ = beta_binomial_logpmf_and_score(x, n, mean, kappa)
    expected = betabinom.logpmf(x, n, mean * kappa, (1 - mean) * kappa)
    assert np.allclose(got, expected, atol=2e-8, rtol=1e-10)


def test_beta_binomial_mean_and_log_concentration_scores():
    n = np.array([10, 40, 70, 200])
    x = np.array([0, 17, 70, 151])
    mean = np.array([.12, .4, .85, .7])
    kappa = 23.
    _, mean_score, eta_score = beta_binomial_logpmf_and_score(x, n, mean, kappa)
    for j in range(len(n)):
        function = lambda z: beta_binomial_logpmf_and_score(x[j], n[j], z[0], np.exp(z[1]))[0]
        numeric = approx_derivative(function, np.array([mean[j], np.log(kappa)]), method='3-point').ravel()
        assert np.allclose([mean_score[j], eta_score[j]], numeric, rtol=2e-5, atol=2e-7)


@pytest.mark.parametrize('gamma', [1., 4.])
def test_joint_likelihood_gradients_include_estimated_concentration(gamma):
    data, truth = simulate_two_conditions(seed=22, n=300, overdispersion=35.)
    alternative = np.r_[truth['parameters'].ravel(), np.log(31.)]
    value, gradient = _alternative_objective(alternative, data)
    numeric = approx_derivative(lambda z: _alternative_objective(z, data)[0], alternative, method='3-point').ravel()
    assert np.isfinite(value)
    assert np.allclose(gradient, numeric, rtol=3e-5, atol=2e-7)
    rates = truth['parameters'][:, :2].ravel()
    null = np.r_[rates, np.log(1.7), np.log(31.)] if gamma > 1 else np.r_[rates, np.log(31.)]
    value, gradient = _null_objective(null, data, gamma)
    numeric = approx_derivative(lambda z: _null_objective(z, data, gamma)[0], null, method='3-point').ravel()
    assert np.isfinite(value)
    assert np.allclose(gradient, numeric, rtol=3e-5, atol=2e-7)


def test_single_condition_neutralization_preserves_likelihood_and_kappa():
    data, _ = simulate_two_conditions(seed=91, n=500, overdispersion=60.)
    ix = data.condition == 0
    single = BinomialSeries(np.zeros(ix.sum()), data.time[ix], data.initial[ix],
                            data.successes[ix], data.trials[ix])
    fitted = likelihood_ratio(single, gamma=30, starts=3, seed=11)
    assert abs(fitted['alternative']['rho_each'][0]) < np.log(30)
    assert fitted['statistic'] == 0.
    assert fitted['null']['diagnostics']['analytic_single_condition_mapping']
    assert fitted['null']['kappa'] == fitted['alternative']['kappa']
    assert fitted['null']['log_likelihood'] == fitted['alternative']['log_likelihood']


def test_bootstrap_reproducibility_estimates_dispersion_and_discloses_limits():
    data, _ = simulate_two_conditions(seed=27, n=300, overdispersion=40.)
    first = bootstrap_test(data, resamples=19, seed=31, starts=2)
    second = bootstrap_test(data, resamples=19, seed=31, starts=2)
    assert first['p_bootstrap'] == second['p_bootstrap']
    assert np.allclose(first['bootstrap_statistics'], second['bootstrap_statistics'])
    assert 0 < first['p_bootstrap'] <= 1
    assert first['exact_finite_sample_guarantee'] is False
    assert first['bootstrap_optimization']['unresolved_failures'] == 0
    assert first['bootstrap_optimization']['failed_attempts_recovered'] >= 0
    for model in ('null', 'alternative'):
        assert 2 <= first['fitted'][model]['kappa'] <= 1e6 + 1e-8
        assert 'kappa_on_computational_bound' in first['fitted'][model]['diagnostics']
        assert first['bootstrap_kappa'][model].shape == (19,)


def test_single_condition_mapping_respects_changed_concentration_bounds():
    data, _ = simulate_two_conditions(seed=91, n=500, overdispersion=60.)
    ix = data.condition == 0
    single = BinomialSeries(np.zeros(ix.sum()), data.time[ix], data.initial[ix],
                            data.successes[ix], data.trials[ix])
    alternative = fit_alternative(single, gamma=30, starts=3, seed=11)
    assert alternative['kappa'] > 10.
    null = fit_shared_null(single, alternative, gamma=30, starts=2,
                           seed=12, kappa_bounds=(2., 10.))
    assert 2. - 1e-10 <= null['kappa'] <= 10. + 1e-10
    assert not null['diagnostics'].get('analytic_single_condition_mapping', False)


@pytest.mark.parametrize('case_index', [0, 1])
def test_high_concentration_restart_recovers_preselected_likelihood(case_index):
    fixture = json.loads((Path(__file__).parent / 'data' / 'bb_high_kappa_start_cases.json').read_text())
    case = fixture['cases'][case_index]
    design, _ = simulate_two_conditions(seed=case['simulation_seed'], n=500, capture=(2., 2.))
    data = design.with_successes(np.array(case['successes']))
    warm = {'full_parameters': np.array(case['warm_full_parameters']),
            'parameters': np.array(case['warm_null_parameters']),
            'log_kappa': case['warm_log_kappa']}
    fit = likelihood_ratio(data, gamma=4., starts=1, seed=case['fit_seed'],
                           warm_alternative=warm, warm_null=warm)
    assert abs(fit['statistic'] - case['expanded_reference_lr']) < 2e-5
    assert 1000. < fit['alternative']['kappa'] < 3000.
    for model in ('alternative', 'null'):
        info = fit[model]['diagnostics']
        assert info['optimization_start_count'] >= 2
        assert info['concentration_guard_kappa'] == pytest.approx(1000.)


def test_invalid_counts_means_and_options_are_rejected():
    with pytest.raises(ValueError, match='integers'):
        beta_binomial_logpmf_and_score(.5, 10, .5, 20)
    with pytest.raises(ValueError, match='strictly'):
        beta_binomial_logpmf_and_score(0, 10, 0., 20)
    data, _ = simulate_two_conditions(seed=1, n=100)
    with pytest.raises(ValueError, match='kappa_bounds'):
        likelihood_ratio(data, kappa_bounds=(0, 100))
    with pytest.raises(ValueError, match='starts'):
        likelihood_ratio(data, starts=True)
    with pytest.raises(ValueError, match='gamma'):
        likelihood_ratio(data, gamma=np.inf)
