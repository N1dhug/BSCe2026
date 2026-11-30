# Fixed-parameter double price step

Two reproducible stochastic simulations are available on the `main` and `thomas_main` branches:

```bash
python -m src.exe.run_model.bm_1.double_price_step
python -m src.exe.run_model.wm_4.double_price_step
```

Each runs a 24-hour profile. BM1/IM uses its native normalized
price `U in [0,1]`, starting at **0.5**, dropping to **0** at hour 1,
and increasing to **1** at hour 12. WM4/ARM uses its signed normalized
price `U in [-1,1]`, starting at **0**, dropping to **-1** at hour 1,
and increasing to **+1** at hour 12. In both models, the statistical
baseline demand is fixed at 0.5. No parameter fitting or external
data is involved.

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
BM1 uses these price values **directly**, without any signed-price
conversion. The plotted right axis ranges from 0 to 1, and its CSV
includes `price` and `model_price` rather than `signed_price`.
Process trajectories use the model's response/demand
functions and projected Euler--Maruyama with time in hours. The mean
and band are Monte Carlo estimates; the band additionally includes
independent measurement noise sigma_y. Projection counts are logged.

**Fixed WM4 parameters**: r_F=-6.0, r_U=-1.8, r_R=-8.0,
process sigma=sqrt(0.18) ≈ 0.4243 /sqrt(day), observation tau=0.02.
These values place the restoring/damping rates in the 5–10 range and the
price response magnitude in the 1–2 range, consistent with the typical
coefficients observed in the aggregate-consumer fits. This is still a
fixed-parameter *illustration*, not an estimate for a particular day.
The model's existing deterministic solver computes the expected response
with time measured in days. An Euler covariance recursion gives the
Gaussian 95% pointwise band, while Monte Carlo simulations supply example
sample paths. The initial state is the steady-state flexibility
F*=-(r_U U0)/r_F and R0=0 by default. The damping ratio is approximately
8/(2*sqrt(6)) ≈ 1.633. The drift is **overdamped**, and the model
satisfies its structural constraints. The price coefficient is large enough
to produce a much faster, more obvious rise after the drop and fall after the
increase over the default 24-hour interval.

**Damping tradeoff:** The earlier requested damping ratio of 0.65 is
incompatible with r_R=-8 and r_U=-1.8 under the existing WM4 equilibrium
restrictions. Since r_F+r_U>=r_R, the restoring rate must satisfy
r_F>=-6.2, implying zeta>=8/(2*sqrt(6.2))≈1.606. The example uses
r_F=-6 and zeta≈1.633; no validation constraints were bypassed.

The models use distinct native price domains and time units. For the default
step, the numerical signals are affine equivalents, but they are never
converted inside the BM1 simulator; the two plots show their actual U values.
The curves illustrate fixed, plausible but **not fitted** parameters;
the stochastic bands are model-predicted, not empirical coverage guarantees.

Both examples use the **same squared diffusion-scale parameter, 0.18**:
`sigma_x**2 == sigma**2 == 0.18`. This is a coefficient-level numerical
comparison, **not an assertion of equal physical or demand variance**: BM1
has multiplicative state noise `sigma_x*X*(1-X)` with time measured in hours,
while WM4 has additive rate-state noise `sigma*dW` with time measured in days.
Consequently the actual instantaneous noise variances and units differ.
