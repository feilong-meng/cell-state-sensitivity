"""Two-state, multi-condition inference under a shared capture mechanism.

Experimental unit here: an independent Binomial sample of known size around a
deterministic composition. This is NOT a likelihood for biological replicate
variation, correlated culture trajectories, or reported means and SDs.
Parametric bootstrap estimates a composite-null reference distribution; it is
not an exact finite-sample test. Optimizations are numerical and bounded.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
from cellstate_bias import fraction_two_state


@dataclass
class BinomialSeries:
    condition: np.ndarray
    time: np.ndarray
    initial: np.ndarray
    successes: np.ndarray
    trials: np.ndarray

    def __post_init__(self):
        arrays=[np.asarray(x) for x in (self.condition,self.time,self.initial,
                                        self.successes,self.trials)]
        if any(a.ndim!=1 for a in arrays) or not arrays[0].size:
            raise ValueError('Inputs must be nonempty one-dimensional arrays')
        if any(a.shape!=arrays[0].shape for a in arrays):
            raise ValueError('Input arrays must have identical shapes')
        if any(not np.isfinite(a).all() for a in arrays):
            raise ValueError('Inputs must be finite')
        cond,t,p0,x,n=arrays
        if any(np.any(a!=np.floor(a)) for a in (cond,x,n)):
            raise ValueError('Conditions and sampled counts must be integers')
        if np.any(n<1) or np.any(x<0) or np.any(x>n):
            raise ValueError('Require positive trials and 0 <= successes <= trials')
        if np.any(t<=0) or np.any((p0<0)|(p0>1)):
            raise ValueError('Use positive observation times and initial fractions in [0,1]')
        if not np.array_equal(np.unique(cond),np.arange(len(np.unique(cond)))):
            raise ValueError('Conditions must be contiguous indices starting at zero')
        self.condition=cond.astype(int);self.time=t.astype(float)
        self.initial=p0.astype(float);self.successes=x.astype(int);self.trials=n.astype(int)
        self.conditions=len(np.unique(cond));self.time_scale=float(t.max())
        self.groups=[np.flatnonzero(self.condition==e) for e in range(self.conditions)]
        if any(len(ix)<4 for ix in self.groups):
            raise ValueError('Need at least four observations per condition')

    def with_successes(self,successes):
        return BinomialSeries(self.condition,self.time,self.initial,successes,self.trials)


def probability_jacobian(theta,p0,t):
    """Three-parameter analytic trajectory with complex-step derivatives."""
    theta=np.asarray(theta,dtype=float)
    p=fraction_two_state(theta,p0,t)
    derivatives=[]
    for j in range(3):
        step=theta.astype(complex);step[j]+=1e-25j
        derivatives.append(np.imag(fraction_two_state(step,p0,t))/1e-25)
    return p,np.asarray(derivatives).T


def neutral_rho(theta):
    """log(d1/d2) that makes one fitted two-state matrix equal-growth."""
    lb,lc,a=np.asarray(theta,dtype=float);b,c=np.exp(lb),np.exp(lc)
    root=np.hypot(a,2*np.sqrt(b*c))
    d=2*b/(root+a) if a>=0 else (root-a)/(2*c)
    return float(np.log(d))


def null_to_full(parameters,conditions,gamma):
    parameters=np.asarray(parameters)
    rho=0. if gamma==1 else parameters[-1]
    rates=parameters[:2*conditions].reshape(conditions,2)
    a=np.exp(rates[:,0]-rho)-np.exp(rates[:,1]+rho)
    return np.column_stack([rates,a]),float(rho)


def _deviance_half(x,n,p):
    p=np.clip(p,1e-12,1-1e-12);y=x/n
    return float(np.sum(xlogy(x,y)+xlogy(n-x,1-y)-xlogy(x,p)-xlogy(n-x,1-p)))


def _objective_one(theta,p0,t,x,n):
    p,jac=probability_jacobian(theta,p0,t)
    q=np.clip(p,1e-12,1-1e-12)
    jac[(p<1e-12)|(p>1-1e-12)]=0
    score=(n*q-x)/(q*(1-q))
    return _deviance_half(x,n,q)/n.sum(),score@jac/n.sum()


def _minimize(objective,candidates,bounds):
    results=[]
    lower=np.array([b[0] for b in bounds]);upper=np.array([b[1] for b in bounds])
    for start in candidates:
        result=minimize(objective,np.clip(start,lower,upper),jac=True,
                        method='L-BFGS-B',bounds=bounds,
                        options={'maxiter':600,'ftol':1e-13,'gtol':1e-8,'maxls':40})
        if np.isfinite(result.fun):results.append(result)
    if not results:raise ArithmeticError('All optimization starts failed')
    good=[r for r in results if r.success]
    best=min(good or results,key=lambda r:r.fun)
    if not best.success:
        raise ArithmeticError(f'Optimizer did not converge: {best.message}')
    active=np.minimum(best.x-lower,upper-best.x)<1e-6
    return best.x,{'success':True,'active_computational_bounds':bool(active.any()),
                   'iterations':int(best.nit),'objective':float(best.fun),
                   'start_objectives':[float(r.fun) for r in results]}


def fit_alternative(data,gamma=4.,starts=3,seed=0,warm=None):
    """Independent B_e per condition; common scalar growth is unobserved."""
    if not np.isfinite(gamma) or gamma<1:raise ValueError('gamma must be finite and >=1')
    if not isinstance(starts,int) or starts<1:raise ValueError('starts must be a positive integer')
    rng=np.random.default_rng(seed);params=[];diagnostics=[]
    # Parameters use the dimensionless time t/max(t). The null domain is nested.
    bounds=[(-12.,np.log(50.)),(-12.,np.log(50.)),(-50.*gamma,50.*gamma)]
    for e,ix in enumerate(data.groups):
        objective=lambda theta:_objective_one(theta,data.initial[ix],data.time[ix]/data.time_scale,
                                               data.successes[ix],data.trials[ix])
        candidates=[]
        if warm is not None:candidates.append(np.asarray(warm)[e])
        else:candidates.append(np.array([np.log(1.),np.log(1.),0.]))
        for _ in range(starts-1):
            candidates.append(np.r_[rng.uniform(np.log(.1),np.log(5.),2),rng.uniform(-2.,2.)])
        theta,info=_minimize(objective,candidates,bounds);params.append(theta);diagnostics.append(info)
    params=np.asarray(params);p=predict(data,params)
    return {'parameters':params,'probability':p,
            'deviance':2*_deviance_half(data.successes,data.trials,p),
            'diagnostics':diagnostics,'rho_each':np.array([neutral_rho(z) for z in params])}


def predict(data,parameters):
    p=np.empty(len(data.time))
    for ix,theta in zip(data.groups,parameters):
        p[ix]=fraction_two_state(theta,data.initial[ix],data.time[ix]/data.time_scale)
    return np.clip(p,1e-12,1-1e-12)


def fit_shared_null(data,alternative,gamma=4.,starts=3,seed=0,warm=None):
    if not np.isfinite(gamma) or gamma<1:raise ValueError('gamma must be finite and >=1')
    if not isinstance(starts,int) or starts<1:raise ValueError('starts must be a positive integer')
    E=data.conditions;limit=np.log(gamma);rng=np.random.default_rng(seed)
    bounds=[(-12.,np.log(50.))]*(2*E)+([] if gamma==1 else [(-limit,limit)])

    # A single condition has no additional restriction if its neutralizing
    # ratio is inside the allowed interval. Preserve exact numerical nesting.
    if E==1 and gamma>1 and abs(alternative['rho_each'][0])<=limit:
        rho=float(alternative['rho_each'][0]);full=alternative['parameters'].copy()
        z=np.r_[full[:,:2].ravel(),rho]
        return {'parameters':z,'full_parameters':full,'rho':rho,
                'capture_ratio_signed':float(np.exp(rho)),
                'probability':alternative['probability'].copy(),
                'deviance':alternative['deviance'],
                'diagnostics':{'success':True,'active_computational_bounds':False,
                               'analytic_single_condition_mapping':True},
                'rho_on_bound':abs(abs(rho)-limit)<1e-6}

    def objective(z):
        full,rho=null_to_full(z,E,gamma);gradient=np.zeros_like(z);cost=0.
        for e,ix in enumerate(data.groups):
            p,jac=probability_jacobian(full[e],data.initial[ix],data.time[ix]/data.time_scale)
            q=np.clip(p,1e-12,1-1e-12);jac[(p<1e-12)|(p>1-1e-12)]=0
            x,n=data.successes[ix],data.trials[ix]
            cost+=_deviance_half(x,n,q)
            score=(n*q-x)/(q*(1-q))
            base=score@jac
            b_over_d,c_times_d=np.exp(full[e,0]-rho),np.exp(full[e,1]+rho)
            gradient[2*e]=base[0]+base[2]*b_over_d
            gradient[2*e+1]=base[1]-base[2]*c_times_d
            if gamma!=1:gradient[-1]+=base[2]*(-b_over_d-c_times_d)
        return cost/data.trials.sum(),gradient/data.trials.sum()

    base=alternative['parameters'][:,:2].ravel()
    estimated_rho=float(np.clip(np.mean(alternative['rho_each']),-limit,limit))
    candidates=[np.r_[base,estimated_rho] if gamma!=1 else base.copy()]
    if warm is not None:candidates.insert(0,np.asarray(warm))
    for i in range(starts-1):
        rho=(0. if i==0 else rng.uniform(-limit,limit))
        candidates.append(np.r_[base,rho] if gamma!=1 else base+rng.normal(0,.3,len(base)))
    z,info=_minimize(objective,candidates,bounds)
    full,rho=null_to_full(z,E,gamma);p=predict(data,full)
    return {'parameters':z,'full_parameters':full,'rho':rho,'capture_ratio_signed':float(np.exp(rho)),
            'probability':p,'deviance':2*_deviance_half(data.successes,data.trials,p),
            'diagnostics':info,'rho_on_bound':bool(gamma!=1 and abs(abs(rho)-limit)<1e-6)}


def likelihood_ratio(data,gamma=4.,starts=3,seed=0,warm_alternative=None,warm_null=None):
    alt=fit_alternative(data,gamma,starts,seed,warm_alternative)
    null=fit_shared_null(data,alt,gamma,starts,seed+1,warm_null)
    if null['deviance']<alt['deviance']-1e-5:
        alt=fit_alternative(data,gamma,starts,seed+2,null['full_parameters'])
    difference=null['deviance']-alt['deviance']
    if difference < -1e-5:raise ArithmeticError('Numerical failure: alternative fits worse than nested null')
    return {'statistic':max(0.,float(difference)),'alternative':alt,'null':null,'gamma':float(gamma),
            'interpretation':'Tests equal state net growth AND shared bounded capture under the specified observation model'}


def bootstrap_test(data,gamma=4.,resamples=199,seed=0,starts=3,bootstrap_starts=1):
    """Fitted-null parametric bootstrap, with all models refitted each time.

The plus-one Monte Carlo adjustment does not remove estimated-nuisance bias.
Rejecting cannot distinguish true selection from capture drift or model error.
"""
    if not isinstance(resamples,int) or resamples<19:
        raise ValueError('Use at least 19 integer resamples')
    fitted=likelihood_ratio(data,gamma,starts,seed)
    rng=np.random.default_rng(seed+1327);stats=[];active=0
    for j in range(resamples):
        sampled=data.with_successes(rng.binomial(data.trials,fitted['null']['probability']))
        fit=likelihood_ratio(sampled,gamma,bootstrap_starts,seed+2*j+9,
                             fitted['null']['full_parameters'],fitted['null']['parameters'])
        stats.append(fit['statistic'])
        active+=any(d['active_computational_bounds'] for d in fit['alternative']['diagnostics'])
    stats=np.asarray(stats)
    exceed=int(np.sum(stats>=fitted['statistic']-1e-9))
    return {'p_bootstrap':(exceed+1)/(resamples+1),'exceedances':exceed,'resamples':resamples,
            'statistic':fitted['statistic'],'fitted':fitted,'bootstrap_statistics':stats,
            'bootstrap_alternative_boundary_count':int(active),
            'exact_finite_sample_guarantee':False,
            'observation_model':'Independent known-size Binomial samples around deterministic trajectories'}


def simulate_two_conditions(seed=0,n=500,capture=(2.,2.),growth_difference=(0.,0.),
                            rates=((.08,.04),(.04,.07)),overdispersion=None):
    """Known-truth benchmark. overdispersion is an intentionally misspecified case."""
    rng=np.random.default_rng(seed);times=np.arange(2.,22.,2.)
    t=np.tile(times,4);p0=np.tile(np.repeat([1.,0.],len(times)),2)
    cond=np.repeat([0,1],2*len(times));trials=np.full(len(t),n)
    data=BinomialSeries(cond,t,p0,np.zeros(len(t)),trials)
    matrices=[];params=[]
    for d,s,(u,v) in zip(capture,growth_difference,rates):
        B=np.array([[s+v-u,d*v],[u/d,0.]])
        matrices.append(B)
        params.append([np.log(B[0,1]*data.time_scale),np.log(B[1,0]*data.time_scale),B[0,0]*data.time_scale])
    truth=predict(data,np.asarray(params))
    if overdispersion is None:observed=rng.binomial(trials,truth)
    else:
        random_p=rng.beta(truth*overdispersion,(1-truth)*overdispersion)
        observed=rng.binomial(trials,random_p)
    return data.with_successes(observed),{'B':np.asarray(matrices),'probability':truth,
                                         'parameters':np.asarray(params),'capture':capture,
                                         'growth_difference':growth_difference}
