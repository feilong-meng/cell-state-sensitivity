import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from cellstate_bias import (composition, perron_left, neutralization_threshold,
                           implied_growth, selection_bound, fraction_two_state,
                           fit_two_state, perturbation_lower_bound)

B_EXAMPLE = np.array([[.2,.16],[.025,.26]])


def test_gauge_equivalence_and_growth():
    A = np.array([[.2,.04],[.1,.26]])
    D = np.diag([4.,1.])
    p0 = np.array([.6,.4]); observed0 = D@p0; observed0 /= observed0.sum()
    true = composition(A,p0,np.linspace(0,30,101))
    observed = true@D; observed /= observed.sum(axis=1,keepdims=True)
    inferred = composition(B_EXAMPLE,observed0,np.linspace(0,30,101))
    assert np.max(np.abs(inferred-observed)) < 2e-13
    assert np.allclose(implied_growth(B_EXAMPLE,[1,4]), [.3,.3])
    assert neutralization_threshold(B_EXAMPLE) == pytest.approx(4)


@pytest.mark.parametrize('gamma,expected',[(1,.12),(2,.05),(3,.025),(4,0),(8,0)])
def test_analytic_two_state_bounds(gamma,expected):
    result = selection_bound(B_EXAMPLE,gamma)
    assert result.lower <= expected+1e-8
    assert result.upper == pytest.approx(expected, abs=2e-8)
    assert result.upper-result.lower < 1e-7


def test_independent_scalar_optimization():
    rng = np.random.default_rng(14)
    for _ in range(12):
        B = rng.uniform(.01,.7,(2,2)); np.fill_diagonal(B,rng.uniform(-.3,.3,2))
        lam,_ = perron_left(B); gamma = rng.uniform(1.1,6)
        objective = lambda z: np.max(np.abs(implied_growth(B,[1,np.exp(z)])-lam))
        scalar = minimize_scalar(objective,bounds=(-np.log(gamma),np.log(gamma)),
                                 method='bounded',options={'xatol':1e-12})
        independent = min(scalar.fun,objective(-np.log(gamma)),objective(np.log(gamma)))
        result = selection_bound(B,gamma)
        assert result.upper == pytest.approx(independent,abs=3e-7)


def test_shift_and_time_unit_invariance():
    s = selection_bound(B_EXAMPLE,2).upper
    assert selection_bound(B_EXAMPLE+7*np.eye(2),2).upper == pytest.approx(s,abs=1e-8)
    assert selection_bound(B_EXAMPLE*1e-5,2).upper == pytest.approx(s*1e-5,abs=2e-9)
    assert selection_bound(B_EXAMPLE*1000,2).upper == pytest.approx(s*1000,abs=2e-5)


def test_cross_condition_shared_bias():
    B2 = B_EXAMPLE[::-1,::-1]
    assert selection_bound(B_EXAMPLE,10).upper < 1e-7
    assert selection_bound(B2,10).upper < 1e-7
    assert selection_bound([B_EXAMPLE,B2],10).lower > .05
    A2 = np.array([[.25,.12],[.15,.28]])
    D = np.diag([4.,1.]); B3 = D@A2@np.linalg.inv(D)
    assert selection_bound([B_EXAMPLE,B3],4).upper < 1e-7


def test_calibration_and_invalid_inputs():
    result = selection_bound(B_EXAMPLE,8,ratio_constraints=[(1,0,4,4)])
    assert result.upper < 1e-7
    with pytest.raises(ValueError,match='conflict'):
        selection_bound(B_EXAMPLE,2,ratio_constraints=[(1,0,4,4)])
    with pytest.raises(ValueError,match='Irreducibility'):
        selection_bound(np.array([[0,.1],[0,0]]),2)
    with pytest.raises(ValueError):
        selection_bound(B_EXAMPLE,.5)


def test_closed_form_trajectory_and_fit_recovery():
    params = np.array([np.log(.08),np.log(.03),.02])
    B=np.array([[.02,.08],[.03,0.]])
    times=np.tile(np.arange(2,25,2),2); p0=np.repeat([0.,1.],12)
    y=fraction_two_state(params,p0,times)
    for initial in [0.,1.]:
        ix=p0==initial
        assert np.allclose(y[ix],composition(B,[initial,1-initial],times[ix])[:,0])
    fit=fit_two_state(times,p0,y,starts=5)
    assert fit['rmse'] < 1e-8
    assert np.allclose(fit['B'],B,atol=1e-7)


def test_matrix_error_propagation_against_perturbed_systems():
    eps=.005; gamma=2
    bound=perturbation_lower_bound(B_EXAMPLE,gamma,eps)
    assert bound['lower_bound']==pytest.approx(.02,abs=1e-7)
    assert perturbation_lower_bound(B_EXAMPLE,gamma,.01)['lower_bound']==0
    rng=np.random.default_rng(87)
    for _ in range(25):
        E=rng.normal(size=(2,2)); E*=eps/np.linalg.norm(E,1)
        true=selection_bound(B_EXAMPLE+E,gamma)
        assert bound['lower_bound'] <= true.upper+1e-8
    assert bound['confidence_level'] is None
    assert bound['certified'] is False
    assert 'not an exact-arithmetic proof' in bound['precision_note']


def test_precision_and_calibration_index_validation():
    for atol in [0., -1., np.nan, np.inf]:
        with pytest.raises(ValueError, match='atol'):
            selection_bound(B_EXAMPLE,2,atol=atol)
    for index in [True, False, np.bool_(True), 0., .5]:
        with pytest.raises(ValueError, match='indices'):
            selection_bound(B_EXAMPLE,4,ratio_constraints=[(index,1,1.,2.)])


def test_calibrated_witness_reports_feasibility_residuals():
    result=selection_bound(B_EXAMPLE,8,ratio_constraints=[(np.int64(1),0,4.,4.)])
    assert result.certified is False
    assert result.w.max()/result.w.min() <= 8+1e-8
    assert result.w[1]/result.w[0] == pytest.approx(4.,abs=1e-8)
    diagnostics=result.constraint_diagnostics
    assert diagnostics['max_scaled_violation'] <= diagnostics['scaled_feasibility_tolerance']
