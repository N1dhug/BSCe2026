"""Fixed-price stochastic step simulations for BM1 and WM4 (synthetic only)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import pytest

from src.method.double_price_step import PROCESS_VARIANCE, PROCESS_SIGMA, schedule, figure
from src.exe.run_model.bm_1 import double_price_step as bm_exe
from src.exe.run_model.wm_4 import double_price_step as wm_exe


def test_price_schedule_matches_drop_then_increase():
    t,u=schedule(8,4,1.,4.)
    assert t.size==33
    assert u[t<1].min()==u[t<1].max()==0.
    assert u[(t>=1)&(t<4)].min()==u[(t>=1)&(t<4)].max()==-1.
    assert u[t>=4].min()==u[t>=4].max()==1.
    for opts in ({"drop_hour":4.,"increase_hour":3.},
                 {"low":.2},{"high":1.01},{"hours":1}):
        with pytest.raises(ValueError): schedule(**{"hours":8,"steps_per_hour":4,**opts})


def test_wm4_stochastic_euler_matches_deterministic_mean_and_covariance():
    with TemporaryDirectory() as output:
        outcome=wm_exe.run(hours=8,steps_per_hour=6,drop_hour=1.,increase_hour=4.,
                           samples=350,show_paths=3,seed=8,output=output)
        t=outcome["t"]
        assert outcome["paths"].shape==(350,len(t))
        assert np.all(np.isfinite(outcome["paths"]))
        assert np.all(outcome["lower"]<=outcome["upper"])
        assert abs(outcome["expected"][0]-.5)<1e-12
        assert np.max(outcome["expected"][(t>=1.5)&(t<4.)])>.5
        assert np.isclose(outcome["expected"][-1],outcome["state"]["I"][-1])
        np.testing.assert_allclose(outcome["price"],outcome["state"]["U"])
        assert outcome["covariance"][0,1,1]==0.
        assert np.all(np.linalg.eigvalsh(outcome["covariance"])>=-1e-12)
        assert np.max(np.abs(outcome["paths"].mean(axis=0)-outcome["expected"]))<.08
        data=pd.read_csv(Path(output)/"double_price_step.csv")
        assert {"hour","mean_F","mean_R","std_demand","sample_01"} <= set(data.columns)
        assert (Path(output)/"double_price_step.png").exists()
        meta=json.loads((Path(output)/"double_price_step.json").read_text())
        assert meta["configuration"]["model"]=="wm_4"
        assert meta["configuration"]["damping_ratio"]==pytest.approx(8/(2*np.sqrt(6)),abs=1e-12)
        assert meta["configuration"]["damping_regime"]=="overdamped"
        assert meta["configuration"]["process_variance_coefficient"]==pytest.approx(.18)
        assert meta["configuration"]["price_equilibrium_gain"]==pytest.approx(-1.8/6.0)


def test_wm4_zero_noise_is_exactly_deterministic():
    p={**wm_exe.PARAMS,"sigma":0.,"tau":0.}
    with TemporaryDirectory() as output:
        response=wm_exe.run(hours=6,steps_per_hour=4,drop_hour=1.,increase_hour=3.,
                            samples=20,show_paths=0,params=p,output=output)
    np.testing.assert_allclose(response["paths"],np.broadcast_to(response["expected"],response["paths"].shape),
                               atol=1e-12,rtol=0.)
    np.testing.assert_allclose(response["lower"],response["expected"])
    np.testing.assert_allclose(response["upper"],response["expected"])


def test_bm1_mc_step_reproducibility_and_normalized_price():
    with TemporaryDirectory() as dir1, TemporaryDirectory() as dir2:
        opts={"hours":8,"steps_per_hour":6,"drop_hour":1.,"increase_hour":4.,
              "samples":300,"show_paths":2,"seed":5}
        a=bm_exe.run(**opts,output=dir1)
        b=bm_exe.run(**opts,output=dir2)
        np.testing.assert_array_equal(a["expected"],b["expected"])
        np.testing.assert_array_equal(a["paths"],b["paths"])
        # BM1/IM must use native U in [0, 1], not plot a signed price.
        t=a["t"]
        np.testing.assert_array_equal(a["price"][t<1.],np.full(np.count_nonzero(t<1.),.5))
        np.testing.assert_array_equal(a["price"][(t>=1.)&(t<4.)],
                                      np.zeros(np.count_nonzero((t>=1.)&(t<4.))))
        np.testing.assert_array_equal(a["price"][t>=4.],
                                      np.ones(np.count_nonzero(t>=4.)))
        assert "signed_price" not in a
        assert np.all((a["state"]>=0.)&(a["state"]<=1.))
        assert np.all((a["price"]>=0.)&(a["price"]<=1.))
        assert np.all(a["lower"]<=a["upper"])
        assert a["expected"][0]==pytest.approx(.5)
        assert a["expected"][12] > a["expected"][0] # response to a price decrease
        assert a["expected"][24]<a["expected"][23] # immediate drop when price increases
        assert a["expected"][-1]>a["expected"][24]  # recovery toward baseline after the downward excursion
        meta=json.loads((Path(dir1)/"double_price_step.json").read_text())
        assert meta["configuration"]["model"]=="bm_1"
        assert "projection_count" in meta["configuration"]
        assert meta["configuration"]["price_domain"]==[0.,1.]
        assert meta["price_domain"]==[0.,1.]
        csv=pd.read_csv(Path(dir1)/"double_price_step.csv")
        assert {"sample_01","mean_state","price","model_price"} <= set(csv.columns)
        assert "signed_price" not in csv.columns
        np.testing.assert_array_equal(csv["price"].to_numpy(),a["price"])
        np.testing.assert_array_equal(csv["model_price"].to_numpy(),a["price"])


def test_reject_invalid_parameters_and_path_counts():
    with TemporaryDirectory() as output:
        with pytest.raises(ValueError):
            wm_exe.run(params={**wm_exe.PARAMS,"r_R":-.1},output=output)
        with pytest.raises(ValueError):
            wm_exe.run(samples=0,output=output)
        with pytest.raises(ValueError):
            bm_exe.run(params={**bm_exe.PARAMS,"Xi":3.},output=output)
        with pytest.raises(ValueError):
            bm_exe.run(show_paths=-1,output=output)
        with pytest.raises(ValueError,match=r"0.0 <= low"):
            bm_exe.run(price_low=-.1,output=output)
        with pytest.raises(ValueError,match=r"high <= 1.0"):
            bm_exe.run(price_high=1.1,output=output)


def test_matching_process_variance_coefficients_and_units():
    """Equal squared diffusion coefficients are not equal physical state variances."""
    assert PROCESS_VARIANCE==pytest.approx(.18)
    assert PROCESS_SIGMA**2==pytest.approx(.18)
    assert bm_exe.PARAMS["sigma_x"]==pytest.approx(PROCESS_SIGMA)
    assert wm_exe.PARAMS["sigma"]==pytest.approx(PROCESS_SIGMA)
    r=np.array([wm_exe.PARAMS[name] for name in ("r_F","r_U","r_R")])
    assert 5<=-r[0]<=10
    assert 5<=-r[2]<=10
    assert 1<=-r[1]<=2
    assert -r[2]/(2*np.sqrt(-r[0]))==pytest.approx(8/(2*np.sqrt(6)),abs=1e-12)
    assert -r[2]/(2*np.sqrt(-r[0]))>1.0
    assert r[0] <= r[1] <= 0
    assert r[0]+r[1] >= r[2]


def test_wm4_default_price_step_has_obvious_bidirectional_effect():
    """Demand rises above baseline after the drop and falls below after the rise."""
    with TemporaryDirectory() as output:
        v=wm_exe.run(samples=12,show_paths=0,output=output)
    t=v["t"]
    baseline=.5
    after_drop=v["expected"][(t>=2.)&(t<12.)]
    after_increase=v["expected"][(t>16.)&(t<=24.)]
    assert max(after_drop)>baseline+.18
    assert min(after_increase)<baseline-.20
    assert max(after_drop)-min(after_increase)>.40
    assert v["result"]["metadata"]["configuration"]["process_variance_coefficient"]==pytest.approx(.18)


def test_bm1_plot_has_unsigned_price_axis_and_native_values():
    import matplotlib.pyplot as plt
    t,price=schedule(hours=8,steps_per_hour=4,drop_hour=1.,increase_hour=4.,
                     before=.5,low=0.,high=1.,bounds=(0.,1.))
    signal=np.full(len(t),.5)
    fig=figure(t,price,.5,signal,signal-.1,signal+.1,
               np.broadcast_to(signal,(2,len(t))),title="IM native price",
               drop_hour=1.,increase_hour=4.,price_domain=(0.,1.))
    try:
        right=fig.axes[1]
        assert right.get_ylabel()=="Normalized price U"
        assert right.get_legend_handles_labels()[1]==["Normalized price U"]
        np.testing.assert_array_equal(right.get_yticks(),[0.,.5,1.])
        np.testing.assert_array_equal(right.lines[0].get_ydata(),price)
        assert min(right.get_ylim())<0.
        assert max(right.get_ylim())>1.
    finally:
        plt.close(fig)
