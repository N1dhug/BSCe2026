"""Fixed-parameter stochastic BM1 response to a price drop followed by a rise.

The state equation is simulated with Euler--Maruyama on an hourly time axis:
    dX = (D(X,U,B)-B)/C dt + sigma_x X(1-X) dW .
The reported observation-demand interval includes independent sigma_y noise.
Price U is used directly in [0,1]: 0.5 -> 0 -> 1 by default.
This is a Monte Carlo illustration, not fitted parameters or a beta-mixture MLE.

Run: python -m src.exe.run_model.bm_1.double_price_step
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from src.model.bm_1 import bm_1
from src.method.double_price_step import PROCESS_SIGMA, PROCESS_VARIANCE, schedule, save
from src.params.bm_1_fixed_beta import bm_1_fixed_beta_params


ROOT=Path(__file__).resolve().parents[4]
OUTPUT=ROOT/"files"/"output"/"bm_1"/"double_price_step"
PARAMS={"alpha":3.0,"beta":3.0,"k":1.8,"Xi":0.60,"C":5.0,
        "sigma_x":PROCESS_SIGMA,"sigma_y":0.02}


def run(*,hours=24,steps_per_hour=12,drop_hour=1.,increase_hour=12.,
        price_before=.5,price_low=0.,price_high=1.,baseline=.5,x0=.5,
        samples=2000,show_paths=8,seed=12,params=None,output=OUTPUT,show=False):
    """Simulate BM1 directly in its native normalized price domain U in [0,1]."""
    p={**PARAMS,**(params or {})}
    if set(p)!=set(PARAMS): raise ValueError(f"BM1 parameters must be exactly {tuple(PARAMS)}.")
    for name,value in p.items():
        lo,hi=bm_1_fixed_beta_params.BOUNDS[name]
        if not np.isfinite(value) or not lo<=value<=hi:
            raise ValueError(f"{name} must lie in [{lo}, {hi}].")
    if not np.isfinite(baseline) or not 0.<baseline<1.:
        raise ValueError("baseline must lie strictly inside (0,1).")
    if not np.isfinite(x0) or not 0.<=x0<=1.:
        raise ValueError("x0 must lie in [0,1].")
    if isinstance(samples,bool) or not isinstance(samples,(int,np.integer)) or samples<2:
        raise ValueError("samples must be an integer >= 2.")
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or seed<0:
        raise ValueError("seed must be a nonnegative integer.")
    if isinstance(show_paths,bool) or not isinstance(show_paths,(int,np.integer)) or not 0<=show_paths<=samples:
        raise ValueError("show_paths must be an integer in [0, samples].")

    t,price=schedule(hours,steps_per_hour,drop_hour,increase_hour,
                     price_before,price_low,price_high,bounds=(0.,1.))
    n=len(t)
    dt=1./steps_per_hour
    rng=np.random.default_rng(seed)
    model=bm_1(lambda _:.5,lambda _:.5,(0.,float(hours)),n)
    states=np.empty((samples,n),dtype=float)
    demand=np.empty((samples,n),dtype=float)
    states[:,0]=float(x0)
    projections=0
    a,beta,k,xi,C,sigma=p["alpha"],p["beta"],p["k"],p["Xi"],p["C"],p["sigma_x"]

    for i in range(n):
        X=states[:,i]
        f=np.tanh(.5*a*(.5-X))/np.tanh(a/4.)
        g=float(np.tanh(.5*beta*(.5-price[i]))/np.tanh(beta/4.))
        delta=model.l(f,g,k)
        demand[:,i]=model.D(baseline,xi,delta)
        if i<n-1:
            candidate=X+dt*(demand[:,i]-baseline)/C
            candidate+=model.diffusion_coefficient(X,sigma)*np.sqrt(dt)*rng.standard_normal(samples)
            projections+=int(np.count_nonzero((candidate<0.)|(candidate>1.)))
            # Projected Euler guards the physical BM1 state domain at finite dt.
            states[:,i+1]=np.clip(candidate,0.,1.)

    expected=np.mean(demand,axis=0)
    observed_sim=demand+p["sigma_y"]*rng.standard_normal(demand.shape)
    lower,upper=np.quantile(observed_sim,[.025,.975],axis=0)
    config={"model":"bm_1","hours":int(hours),"steps_per_hour":int(steps_per_hour),
            "drop_hour":float(drop_hour),"increase_hour":float(increase_hour),
            "price_before":float(price_before),"price_low":float(price_low),
            "price_high":float(price_high),"price_domain":[0.,1.],
            "baseline":float(baseline),
            "initial_state":float(x0),"samples":int(samples),"seed":int(seed),
            "integrator":"projected Euler--Maruyama (hourly time units)",
            "projection_count":projections,"interval":"empirical 2.5/97.5% quantiles incl. sigma_y",
            "process_variance_coefficient":float(sigma**2),
            "process_variance_time_unit":"hour",
            "effective_state_variance_coefficient":"sigma_x^2 * X^2 * (1-X)^2"}
    result=save(output,t,price,price,baseline,expected,lower,upper,demand,
                params=p,configuration=config,extra={"mean_state":states.mean(axis=0)},
                show_paths=show_paths,show=show)
    print(f"[BM1 double step] {result['plot']} | state projections={projections}")
    return {"t":t,"price":price,"expected":expected,
            "lower":lower,"upper":upper,"paths":demand,"state":states,"result":result}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--hours",type=int,default=24)
    parser.add_argument("--steps-per-hour",type=int,default=12)
    parser.add_argument("--drop-hour",type=float,default=1.)
    parser.add_argument("--increase-hour",type=float,default=12.)
    parser.add_argument("--price-before",type=float,default=.5)
    parser.add_argument("--price-low",type=float,default=0.)
    parser.add_argument("--price-high",type=float,default=1.)
    parser.add_argument("--baseline",type=float,default=.5)
    parser.add_argument("--x0",type=float,default=.5)
    parser.add_argument("--samples",type=int,default=2000)
    parser.add_argument("--show-paths",type=int,default=8)
    parser.add_argument("--seed",type=int,default=12)
    for name,default in (("alpha",3.),("beta",3.),("response-k",1.8),
                         ("xi",.6),("capacity",5.),("sigma-x",PROCESS_SIGMA),("sigma-y",.02)):
        parser.add_argument("--"+name,type=float,default=default)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--show",action="store_true")
    args=parser.parse_args()
    p={"alpha":args.alpha,"beta":args.beta,"k":args.response_k,"Xi":args.xi,
       "C":args.capacity,"sigma_x":args.sigma_x,"sigma_y":args.sigma_y}
    return run(hours=args.hours,steps_per_hour=args.steps_per_hour,
               drop_hour=args.drop_hour,increase_hour=args.increase_hour,
               price_before=args.price_before,price_low=args.price_low,price_high=args.price_high,
               baseline=args.baseline,x0=args.x0,samples=args.samples,
               show_paths=args.show_paths,seed=args.seed,params=p,output=args.output,show=args.show)


if __name__=="__main__": main()
