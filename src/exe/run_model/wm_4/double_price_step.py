"""Fixed-parameter stochastic WM4/ARM double price-step experiment.

The deterministic mean is obtained from wm_4.deterministic_solver on the
existing day-normalized time grid. The stochastic process adds sigma*dW to
the rate state R; its covariance is propagated exactly for the model's Euler
transition, with independent tau observation noise in pointwise bands.

Run: python -m src.exe.run_model.wm_4.double_price_step
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from scipy.stats import norm

from src.model.wm_4 import wm_4
from src.method.double_price_step import PROCESS_SIGMA, PROCESS_VARIANCE, schedule, save
from src.validation.model.wm_4 import wm_4_validation


ROOT=Path(__file__).resolve().parents[4]
OUTPUT=ROOT/"files"/"output"/"wm_4"/"double_price_step"
# Admissible coefficients: r_F+r_U>=r_R, r_F<=r_U<=0 and r_F,r_R<0.
# Faster, representative consumer-response rates; units are inverse days.
# r_F=-6, r_U=-1.8, r_R=-8 satisfy the WM4 structural restrictions:
# r_F <= r_U <= 0 and r_F+r_U=-7.8 >= r_R=-8.
# They give a strongly visible response over hours. The damping ratio is
# zeta=8/(2*sqrt(6))=1.633 (overdamped), not the earlier 0.65.
# Under the original model bounds, r_R=-8 and r_U=-1.8 cannot yield
# zeta=0.65: admissibility requires r_F>=-6.2.
PARAMS={"r_F":-6.0,"r_U":-1.8,"r_R":-8.0,"sigma":PROCESS_SIGMA,"tau":.02}


def run(*,hours=24,steps_per_hour=12,drop_hour=1.,increase_hour=12.,
        price_before=0.,price_low=-1.,price_high=1.,baseline=.5,
        F0=None,R0=0.,samples=2000,show_paths=8,seed=12,params=None,
        output=OUTPUT,show=False):
    """Simulate shared-drift ARM with stochastic [F,R] and Gaussian 95% bands."""
    p={**PARAMS,**(params or {})}
    if set(p)!=set(PARAMS): raise ValueError(f"WM4 parameters must be exactly {tuple(PARAMS)}.")
    r=wm_4_validation.r_coefficients([p["r_F"],p["r_U"],p["r_R"]])
    if not np.all(np.isfinite([p["sigma"],p["tau"]])) or p["sigma"]<0. or p["tau"]<0.:
        raise ValueError("sigma and tau must be finite and nonnegative.")
    if not np.isfinite(baseline) or not 0.<=baseline<=1.:
        raise ValueError("baseline must lie in [0,1].")
    if isinstance(samples,bool) or not isinstance(samples,(int,np.integer)) or samples<2:
        raise ValueError("samples must be an integer >= 2.")
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or seed<0:
        raise ValueError("seed must be a nonnegative integer.")
    if isinstance(show_paths,bool) or not isinstance(show_paths,(int,np.integer)) or not 0<=show_paths<=samples:
        raise ValueError("show_paths must be an integer in [0, samples].")

    t,signed=schedule(hours,steps_per_hour,drop_hour,increase_hour,
                      price_before,price_low,price_high)
    if F0 is None: F0=wm_4.expected_equilibrium(price_before,r)
    initial=wm_4_validation.initial_condition([F0,R0])
    n=len(t)
    rng=np.random.default_rng(seed)
    model=wm_4((0.,hours/24.),n,lambda _:float(baseline))
    def price(time):
        hour=float(time)*24.
        return float(price_before if hour<drop_hour-1e-10 else
                     price_low if hour<increase_hour-1e-10 else price_high)
    state=model.deterministic_solver(initial,{
        "U":price,"PE":price,"Time":lambda time:time,"r":r})
    if not np.allclose(state["U"],signed,atol=1e-12):
        raise RuntimeError("The deterministic price signal must match the plotted step schedule.")
    dt=model.dt  # units: days, not hours
    A=np.array([[1.,dt],[dt*r[0],1.+dt*r[2]]])
    Q=np.array([[0.,0.],[0.,p["sigma"]**2*dt]])
    covariance=np.zeros((n,2,2),dtype=float)
    paths=np.empty((samples,n,2),dtype=float)
    paths[:,0,:]=initial

    for j in range(n-1):
        covariance[j+1]=A@covariance[j]@A.T+Q
        paths[:,j+1,:]=paths[:,j,:]@A.T
        paths[:,j+1,1]+=dt*r[1]*signed[j]
        paths[:,j+1,1]+=p["sigma"]*np.sqrt(dt)*rng.standard_normal(samples)

    expected=np.asarray(state["I"],dtype=float)
    sd=np.sqrt(np.maximum(covariance[:,1,1],0.)+p["tau"]**2)
    z=float(norm.ppf(.975))
    lower,upper=expected-z*sd,expected+z*sd
    sample_demand=baseline+paths[:,:,1]
    config={"model":"wm_4","hours":int(hours),"steps_per_hour":int(steps_per_hour),
            "drop_hour":float(drop_hour),"increase_hour":float(increase_hour),
            "price_before":float(price_before),"price_low":float(price_low),
            "price_high":float(price_high),"baseline":float(baseline),
            "F0":float(initial[0]),"R0":float(initial[1]),
            "samples":int(samples),"seed":int(seed),
            "damping_ratio":float(-r[2]/(2.*np.sqrt(-r[0]))),
            "damping_regime":"overdamped" if -r[2]>2.*np.sqrt(-r[0]) else
                             ("critical" if np.isclose(-r[2],2.*np.sqrt(-r[0])) else "underdamped"),
            "process_variance_coefficient":float(p["sigma"]**2),
            "process_variance_time_unit":"day",
            "price_equilibrium_gain":float(-r[1]/r[0]),
            "integrator":"Euler discretization of WM4 drift (time in days)",
            "interval":"analytic Gaussian 95% band incl. tau"}
    result=save(output,t,signed,signed,baseline,expected,lower,upper,sample_demand,
                params=p,configuration=config,extra={"mean_F":state["F"],
                     "mean_R":state["R"],"std_demand":sd},
                show_paths=show_paths,show=show)
    print(f"[WM4 double step] {result['plot']} | damping ratio={config['damping_ratio']:.3f}")
    return {"t":t,"signed_price":signed,"price":signed,"expected":expected,
            "lower":lower,"upper":upper,"paths":sample_demand,
            "state":state,"covariance":covariance,"result":result}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--hours",type=int,default=24)
    parser.add_argument("--steps-per-hour",type=int,default=12)
    parser.add_argument("--drop-hour",type=float,default=1.)
    parser.add_argument("--increase-hour",type=float,default=12.)
    parser.add_argument("--price-before",type=float,default=0.)
    parser.add_argument("--price-low",type=float,default=-1.)
    parser.add_argument("--price-high",type=float,default=1.)
    parser.add_argument("--baseline",type=float,default=.5)
    parser.add_argument("--F0",type=float,default=None)
    parser.add_argument("--R0",type=float,default=0.)
    parser.add_argument("--samples",type=int,default=2000)
    parser.add_argument("--show-paths",type=int,default=8)
    parser.add_argument("--seed",type=int,default=12)
    for name,value in (("r-F",PARAMS["r_F"]),("r-U",PARAMS["r_U"]),("r-R",PARAMS["r_R"]),
                       ("sigma",PARAMS["sigma"]),("tau",PARAMS["tau"])):
        parser.add_argument("--"+name,type=float,default=value)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--show",action="store_true")
    args=parser.parse_args()
    p={"r_F":args.r_F,"r_U":args.r_U,"r_R":args.r_R,
       "sigma":args.sigma,"tau":args.tau}
    return run(hours=args.hours,steps_per_hour=args.steps_per_hour,
               drop_hour=args.drop_hour,increase_hour=args.increase_hour,
               price_before=args.price_before,price_low=args.price_low,price_high=args.price_high,
               baseline=args.baseline,F0=args.F0,R0=args.R0,samples=args.samples,
               show_paths=args.show_paths,seed=args.seed,params=p,output=args.output,show=args.show)


if __name__=="__main__": main()
