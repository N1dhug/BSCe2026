# Fixed-parameter double price step

Two reproducible stochastic simulations are available on the `main` branch:

```bash
python -m src.exe.run_model.bm_1.double_price_step
python -m src.exe.run_model.wm_4.double_price_step
```

Each runs a 24-hour profile with a **neutral price U=0**, a **drop to
U=-1 at hour 1**, and an **increase to U=+1 at hour 12**. The baseline
electricity demand is fixed at 0.5. No parameter fitting and no external
data are used.

Both generate a common visual style matching the uploaded reference:
gray dashed step price (right axis), orange dotted baseline, thick blue
expected demand, several thin stochastic sample demand trajectories,
and a light-blue 95% pointwise observation-demand interval. Outputs are
`files/output/{bm_1,wm_4}/double_price_step/` with PNG, CSV and JSON.

Adjust the schedule or simulation resolution with
`--hours`, `--drop-hour`, `--increase-hour`,
`--steps-per-hour`, `--samples`, `--show-paths`, and `--seed`.

**Fixed BM1 parameters**: alpha=3, beta=3, response-k=1.8, Xi=0.6,
C=5 hours, sigma_x=0.18 /sqrt(hour), sigma_y=0.02.
BM1 maps the signed price from the plot to its own domain
`U_BM1=(U+1)/2`. Process trajectories use the model's response/demand
functions and projected Euler--Maruyama with time in hours. The mean
and band are Monte Carlo estimates; the band additionally includes
independent measurement noise sigma_y. Projection counts are logged.

**Fixed WM4 parameters**: r_F=-2, r_U=-0.5, r_R=-2.8,
process sigma=0.35 /sqrt(day), observation tau=0.02.
The model's existing deterministic solver computes the expected response
with time measured in days. An Euler covariance recursion gives the
Gaussian 95% pointwise band, while Monte Carlo simulations supply example
sample paths. The initial state is the steady-state flexibility
F*=-(r_U U0)/r_F and R0=0 by default. The damping ratio is approximately
0.99.

The two models use different internal price domains and time units.
The curves illustrate fixed, plausible but **not fitted** parameters;
the stochastic bands are model-predicted, not empirical coverage guarantees.
