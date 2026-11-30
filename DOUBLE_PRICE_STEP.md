# Fixed-parameter double price step

Two reproducible stochastic simulations are available on the `main` and `thomas_main` branches:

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
C=5 hours, sigma_x=sqrt(0.18) ≈ 0.4243 /sqrt(hour), sigma_y=0.02.
BM1 maps the signed price from the plot to its own domain
`U_BM1=(U+1)/2`. Process trajectories use the model's response/demand
functions and projected Euler--Maruyama with time in hours. The mean
and band are Monte Carlo estimates; the band additionally includes
independent measurement noise sigma_y. Projection counts are logged.

**Fixed WM4 parameters**: r_F=-0.4225, r_U=-0.4, r_R=-0.845,
process sigma=sqrt(0.18) ≈ 0.4243 /sqrt(day), observation tau=0.02.
The model's existing deterministic solver computes the expected response
with time measured in days. An Euler covariance recursion gives the
Gaussian 95% pointwise band, while Monte Carlo simulations supply example
sample paths. The initial state is the steady-state flexibility
F*=-(r_U U0)/r_F and R0=0 by default. The damping ratio is approximately
0.65. The drift is underdamped and satisfies the WM4 structural\nconstraints. Its price coefficient is chosen close to the admissible maximum\nto produce a visible rise after the price drop and fall after the increase.

The two models use different internal price domains and time units.
The curves illustrate fixed, plausible but **not fitted** parameters;
the stochastic bands are model-predicted, not empirical coverage guarantees.

Both examples use the **same squared diffusion-scale parameter, 0.18**:
`sigma_x**2 == sigma**2 == 0.18`. This is a coefficient-level numerical
comparison, **not an assertion of equal physical or demand variance**: BM1
has multiplicative state noise `sigma_x*X*(1-X)` with time measured in hours,
while WM4 has additive rate-state noise `sigma*dW` with time measured in days.
Consequently the actual instantaneous noise variances and units differ.
