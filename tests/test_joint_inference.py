import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from cellstate_bias import composition,perron_left
from joint_inference import (BinomialSeries,probability_jacobian,null_to_full,neutral_rho,
                             simulate_two_conditions,likelihood_ratio,bootstrap_test,
                             _objective_one)


def test_null_capture_parameterization_matches_true_compositions():
    u,v,d=.08,.04,3.
    B=np.array([[v-u,d*v],[u/d,0.]])
    z=np.array([np.log(d*v),np.log(u/d),np.log(d)])
    full,rho=null_to_full(z,1,4)
    assert full[0,2]==pytest.approx(B[0,0])
    times=np.arange(1,13.)
    p,jac=probability_jacobian(full[0],.2,times)
    assert np.allclose(p,composition(B,[.2,.8],times)[:,0])
    assert neutral_rho(full[0])==pytest.approx(rho)


def test_probability_and_likelihood_gradients():
    theta=np.array([np.log(.8),np.log(.3),-.2])
    t=np.linspace(.05,1.,10);p0=np.tile([0.,1.],5)
    p,jac=probability_jacobian(theta,p0,t)
    numeric=approx_derivative(lambda z:probability_jacobian(z,p0,t)[0],theta,method='3-point')
    assert np.allclose(jac,numeric,rtol=1e-6,atol=1e-9)
    n=np.full(len(t),1000);x=np.round(n*p)+np.tile([2,-2],5)
    value,gradient=_objective_one(theta,p0,t,x,n)
    independent=approx_derivative(lambda z:_objective_one(z,p0,t,x,n)[0],theta,method='3-point').ravel()
    assert value>=0
    assert np.allclose(gradient,independent,rtol=1e-5,atol=1e-9)


def test_joint_known_truth_and_single_condition_neutralization():
    data,truth=simulate_two_conditions(seed=4,n=100000)
    result=likelihood_ratio(data,gamma=4,starts=5,seed=3)
    assert abs(result['null']['rho']-np.log(2))<.1
    assert np.max(abs(result['alternative']['probability']-truth['probability']))<.005
    ix=data.condition==0
    single=BinomialSeries(np.zeros(ix.sum()),data.time[ix],data.initial[ix],data.successes[ix],data.trials[ix])
    fitted=likelihood_ratio(single,gamma=10,starts=5,seed=7)
    assert fitted['statistic']==0
    boot=bootstrap_test(single,gamma=10,resamples=19,seed=13,starts=2)
    assert boot['p_bootstrap']==1


def test_observationally_equivalent_selection_negative_control():
    data,truth=simulate_two_conditions(seed=5,growth_difference=(.08,.09))
    assert np.allclose([neutral_rho(theta) for theta in truth['parameters']],0,atol=1e-12)
    for B in truth['B']:
        assert np.allclose(B.sum(axis=0),B.sum(axis=0)[0])


def test_joint_rejectable_alternative_with_individually_neutralizable_conditions():
    data,truth=simulate_two_conditions(seed=6,n=10000,growth_difference=(0.,.08))
    fit=likelihood_ratio(data,gamma=4,starts=5,seed=7)
    assert fit['statistic']>100
    assert np.all(abs(fit['alternative']['rho_each'])<np.log(4))


def test_bootstrap_reproducibility_and_disclosure():
    data,_=simulate_two_conditions(seed=2,n=300)
    first=bootstrap_test(data,resamples=19,seed=17,starts=2)
    second=bootstrap_test(data,resamples=19,seed=17,starts=2)
    assert first['p_bootstrap']==second['p_bootstrap']
    assert np.allclose(first['bootstrap_statistics'],second['bootstrap_statistics'])
    assert first['exact_finite_sample_guarantee'] is False
    assert 0<first['p_bootstrap']<=1


def test_reject_invalid_or_invented_counts():
    data,_=simulate_two_conditions(seed=2)
    with pytest.raises(ValueError,match='integers'):
        data.with_successes(data.successes+.25)
    with pytest.raises(ValueError,match='positive observation'):
        BinomialSeries(data.condition,data.time*0,data.initial,data.successes,data.trials)
    with pytest.raises(ValueError,match='gamma'):
        likelihood_ratio(data,gamma=.9)
