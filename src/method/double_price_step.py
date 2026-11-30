"""Shared fixed-price-step schedule, visualization and result persistence.

BM1 uses U in [0,1]; WM4 uses signed U in [-1,1]. No conversion is
performed between model domains, and no historical fitting is involved.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Shared squared diffusion scale; the models retain different states/time units.
PROCESS_VARIANCE = 0.18
PROCESS_SIGMA = float(np.sqrt(PROCESS_VARIANCE))


def schedule(hours=24, steps_per_hour=12, drop_hour=1., increase_hour=12.,
             before=0., low=-1., high=1., *, bounds=(-1.,1.)):
    """Piecewise-constant normalized price: neutral -> low -> high."""
    if isinstance(hours, bool) or not isinstance(hours, (int, np.integer)) or hours < 3:
        raise ValueError("hours must be an integer >= 3.")
    if isinstance(steps_per_hour, bool) or not isinstance(steps_per_hour, (int, np.integer)) or steps_per_hour < 1:
        raise ValueError("steps_per_hour must be a positive integer.")
    values=np.asarray([drop_hour,increase_hour,before,low,high],dtype=float)
    if not np.isfinite(values).all(): raise ValueError("Step times and prices must be finite.")
    if not 0. < drop_hour < increase_hour < hours:
        raise ValueError("Require 0 < drop_hour < increase_hour < hours.")
    limits=np.asarray(bounds,dtype=float)
    if limits.shape!=(2,) or not np.isfinite(limits).all() or limits[0]>=limits[1]:
        raise ValueError("bounds must be an increasing finite (low, high) pair.")
    if not limits[0] <= low < before < high <= limits[1]:
        raise ValueError(f"Require {limits[0]} <= low < before < high <= {limits[1]}.")
    t=np.arange(hours*steps_per_hour+1,dtype=float)/steps_per_hour
    price=np.where(t < drop_hour, before, np.where(t < increase_hour, low, high))
    return t, price


def figure(t, price, baseline, expected, lower, upper, paths, *, title, model_price=None,
           drop_hour=1., increase_hour=12., price_domain=(-1.,1.), show_paths=8, output=None, show=False):
    """BM1-style smooth lines, example paths and an overlaid dashed price step."""
    t=np.asarray(t,dtype=float)
    price=np.asarray(price,dtype=float)
    expected=np.asarray(expected,dtype=float)
    lower,upper=np.asarray(lower,dtype=float),np.asarray(upper,dtype=float)
    baseline=np.broadcast_to(np.asarray(baseline,dtype=float),t.shape)
    paths=np.asarray(paths,dtype=float)
    if paths.ndim != 2 or paths.shape[1] != len(t):
        raise ValueError("paths must be an (n_paths, n_times) matrix.")
    if any(v.shape != t.shape for v in (price,expected,lower,upper,baseline)):
        raise ValueError("Series must share the same time grid.")
    if not np.all(np.isfinite(np.r_[t,price,baseline,expected,lower,upper,paths.ravel()])):
        raise ValueError("Plot inputs must be finite.")
    if not np.all(lower <= upper): raise ValueError("Invalid 95% demand interval.")
    if isinstance(show_paths,bool) or int(show_paths) != show_paths or show_paths < 0:
        raise ValueError("show_paths must be a nonnegative integer.")

    fig,ax=plt.subplots(figsize=(14,5.3))
    ax.set_axisbelow(True)
    ax.grid(alpha=.16)
    ax.axvline(drop_hour,color="0.62",lw=1,ls=":")
    ax.axvline(increase_hour,color="0.62",lw=1,ls=":")
    ax.fill_between(t,lower,upper,color="tab:blue",alpha=.22,linewidth=0,
                    label="95% pointwise demand interval")
    for i in range(min(int(show_paths),len(paths))):
        ax.plot(t,paths[i],lw=.75,alpha=.27,color="tab:blue",
                label="Sample process realization" if i==0 else "_nolegend_")
    ax.plot(t,expected,lw=2.3,color="tab:blue",label="Expected demand E[I]")
    ax.plot(t,baseline,lw=1.9,ls=":",color="tab:orange",label="Statistical baseline B")
    ax.set_xlabel("Time [hours]")
    ax.set_ylabel("Normalized demand")
    ax.set_xlim(t[0],t[-1])
    ax.set_title(title,pad=14)

    price_ax=ax.twinx()
    is_bm1=tuple(price_domain)==(0.,1.)
    price_label="Normalized price U" if is_bm1 else "Signed normalized price U"
    price_ax.step(t,price,where="post",color="0.32",lw=1.7,ls="--",
                  label=price_label)
    if is_bm1: price_ax.set_ylim(-.1,1.1)
    else: price_ax.set_ylim(-1.25,1.25)
    price_ax.set_yticks([0.,.5,1.] if is_bm1 else [-1.,0.,1.])
    price_ax.set_ylabel(price_label)
    first,last=ax.get_legend_handles_labels()
    second,last_labels=price_ax.get_legend_handles_labels()
    fig.legend(first+second,last+last_labels,loc="upper right",
               bbox_to_anchor=(.96,.89),fontsize=8.5,framealpha=.9)
    fig.tight_layout()
    if output is not None:
        output=Path(output)
        output.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(output,dpi=190,bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)
    return fig


def save(output, t, price, model_price, baseline, expected, lower, upper,
         paths, *, params, configuration, extra=None, show_paths=8, show=False):
    """Write PNG, time-series CSV and parameters/configuration JSON."""
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    label=configuration["model"]
    sigma=float(params["sigma_x"] if label=="bm_1" else params["sigma"])
    tau=float(params["sigma_y"] if label=="bm_1" else params["tau"])
    model_name="ARM / WM4" if label=="wm_4" else "BM1"
    zeta=(f" | damping ratio ζ={configuration['damping_ratio']:.2f}" 
          if "damping_ratio" in configuration else "")
    title=(f"{model_name} stochastic double price step | drop at {configuration['drop_hour']:g} h, "
           f"increase at {configuration['increase_hour']:g} h\n"
           f"Fixed parameters | squared diffusion scale σ²={sigma**2:.3g}"
           f" | observation standard deviation={tau:g}{zeta}")
    filename=output/"double_price_step.png"
    price_domain=(0.,1.) if label=="bm_1" else (-1.,1.)
    figure(t,price,baseline,expected,lower,upper,paths,title=title,model_price=model_price,
           drop_hour=configuration["drop_hour"],increase_hour=configuration["increase_hour"],
           price_domain=price_domain,
           show_paths=show_paths,output=filename,show=show)
    columns={"hour":t,"price":price,"model_price":model_price,
             "baseline":np.broadcast_to(baseline,np.shape(t)),
             "expected_demand":expected,"lower_95":lower,"upper_95":upper}
    if label=="wm_4": columns["signed_price"]=price
    for i,path in enumerate(paths[:show_paths]):
        columns[f"sample_{i+1:02d}"]=path
    if extra:
        for name,values in extra.items(): columns[name]=values
    pd.DataFrame(columns).to_csv(output/"double_price_step.csv",index=False)
    metadata={"configuration":configuration,"parameters":params,
              "price_domain":list(price_domain),
              "band":"Pointwise 95% observation-demand interval",
              "sample_curves":"Stochastic process paths without observation noise",
              "plot":str(filename)}
    (output/"double_price_step.json").write_text(json.dumps(metadata,indent=2,allow_nan=False),
                                                  encoding="utf-8")
    return {"plot":filename,"data":output/"double_price_step.csv",
            "parameters":output/"double_price_step.json","metadata":metadata}
