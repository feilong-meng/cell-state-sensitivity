"""Predeclared scenarios for a two-state shared-capture test.

Simulated independent Binomial observations, with explicit assumption violations
and one observationally equivalent selection scenario. No empirical dataset is
assigned an invented measurement denominator.
"""
from pathlib import Path
import os,sys,json,csv,time,argparse
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplconfig'))
sys.path.insert(0,str(ROOT/'src'))
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.stats import chi2
from joint_inference import simulate_two_conditions,bootstrap_test,likelihood_ratio


SCENARIOS=[
    {'name':'null_unbiased','kind':'in_model_null','capture':(1.,1.)},
    {'name':'null_biased_interior','kind':'in_model_null','capture':(2.,2.)},
    {'name':'null_capture_boundary','kind':'in_model_null','capture':(4.,4.)},
    {'name':'null_near_boundary','kind':'in_model_null','capture':(3.8,3.8)},
    {'name':'null_slow_switching','kind':'in_model_null','capture':(2.,2.),'rates':((.003,.002),(.002,.004))},
    {'name':'selection_moderate','kind':'detectable_alternative','capture':(2.,2.),'growth_difference':(0.,.04)},
    {'name':'selection_strong','kind':'detectable_alternative','capture':(2.,2.),'growth_difference':(0.,.08)},
    # s=v+u/2 with true capture d=2 has an equal-growth explanation at d=1.
    {'name':'selection_equivalent_to_null','kind':'observational_null','capture':(2.,2.),'growth_difference':(.08,.09)},
    {'name':'capture_drift_no_selection','kind':'assumption_violation','capture':(2.,2.6)},
    {'name':'overdispersed_no_selection','kind':'assumption_violation','capture':(2.,2.),'overdispersion':80.},
]


def wilson(k,n):
    if not n:return [None,None]
    z=1.959963984540054;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-half),float(mid+half)]


def run_job(job):
    sid,rep,resamples,n=job;scenario=SCENARIOS[sid];seed=2026122200+sid*100000+rep*1000
    settings={key:val for key,val in scenario.items() if key not in ('name','kind')}
    try:
        data,truth=simulate_two_conditions(seed=seed,n=n,**settings)
        fit=bootstrap_test(data,gamma=4.,resamples=resamples,seed=seed+1,starts=2,bootstrap_starts=1)
        # A conventional unbiased-observation baseline. Not a bias-aware test.
        naive=likelihood_ratio(data,gamma=1.,starts=2,seed=seed+3)
        alt=fit['fitted']['alternative'];null=fit['fitted']['null']
        return {'scenario':scenario['name'],'kind':scenario['kind'],'replicate':rep,'seed':seed,
                'trials_per_sample':n,'bootstrap_resamples':resamples,'status':'ok',
                'p_bootstrap':fit['p_bootstrap'],'lr':fit['statistic'],
                'p_chi2_interior_reference':float(chi2.sf(fit['statistic'],1)),
                'p_unbiased_baseline_chi2':float(chi2.sf(naive['statistic'],2)),
                'null_capture_ratio':null['capture_ratio_signed'],'null_rho_at_boundary':null['rho_on_bound'],
                'each_condition_neutralizable_within_Gamma':bool(np.all(abs(alt['rho_each'])<np.log(4))),
                'alternative_at_computational_boundary':any(x['active_computational_bounds'] for x in alt['diagnostics']),
                'bootstrap_alternative_boundary_count':fit['bootstrap_alternative_boundary_count'],
                'error':''}
    except (ArithmeticError,ValueError,FloatingPointError) as error:
        return {'scenario':scenario['name'],'kind':scenario['kind'],'replicate':rep,'seed':seed,
                'trials_per_sample':n,'bootstrap_resamples':resamples,'status':'failed','error':str(error)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--replicates',type=int,default=200)
    parser.add_argument('--resamples',type=int,default=199)
    parser.add_argument('--trials',type=int,default=500)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--label',default='main')
    args=parser.parse_args();start=time.perf_counter()
    jobs=[(sid,rep,args.resamples,args.trials) for sid in range(len(SCENARIOS)) for rep in range(args.replicates)]
    records=[];out=ROOT/'results/count_benchmarks';out.mkdir(exist_ok=True)
    config={'date':'2026-12-22','scenarios':SCENARIOS,'arguments':vars(args),
            'alpha':.05,'test':'Fitted-null parametric-bootstrap LR; no exact finite-sample guarantee',
            'units':'days, independent samples of known size',
            'purpose':'Method development benchmark, not biological findings'}
    (out/f'{args.label}_design.json').write_text(json.dumps(config,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(run_job,job) for job in jobs]
        for i,future in enumerate(as_completed(futures),1):
            records.append(future.result())
            if i%max(10,len(jobs)//20)==0:
                print(json.dumps({'completed':i,'total':len(jobs),'seconds':round(time.perf_counter()-start,1),
                                  'failures':sum(r['status']!='ok' for r in records)}),flush=True)
    records.sort(key=lambda r:(r['scenario'],r['replicate']))
    keys=list(dict.fromkeys(key for record in records for key in record))
    with (out/f'{args.label}_replicates.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(records)
    summaries=[]
    for scenario in SCENARIOS:
        rows=[r for r in records if r['scenario']==scenario['name'] and r['status']=='ok']
        k=sum(r['p_bootstrap']<=.05 for r in rows)
        summaries.append({'scenario':scenario['name'],'kind':scenario['kind'],'completed':len(rows),
                          'failures':args.replicates-len(rows),'rejections':k,
                          'rejection_fraction':k/len(rows) if rows else None,
                          'wilson_95_mc_interval':wilson(k,len(rows)),
                          'unbiased_baseline_rejections':sum(r['p_unbiased_baseline_chi2']<=.05 for r in rows),
                          'naive_interior_chi2_rejections':sum(r['p_chi2_interior_reference']<=.05 for r in rows),
                          'rho_at_boundary_count':sum(r['null_rho_at_boundary'] for r in rows),
                          'alternative_computational_boundary_count':sum(r['alternative_at_computational_boundary'] for r in rows),
                          'individually_neutralizable_count':sum(r['each_condition_neutralizable_within_Gamma'] for r in rows)})
    result={'design':config,'summaries':summaries,'runtime_seconds':time.perf_counter()-start,
            'warning':'Rejection under assumption violations is not evidence of true selection. Monte Carlo intervals quantify benchmark uncertainty only.'}
    (out/f'{args.label}_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
