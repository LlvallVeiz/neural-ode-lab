# Research notes

## Primary source

**Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018).
"Neural Ordinary Differential Equations." NeurIPS 2018.**
arXiv: https://arxiv.org/abs/1806.07366

Key ideas used here:

- A ResNet block `z_{n+1} = z_n + f_theta(z_n)` is one Euler step of an ODE.
  Taking the continuous limit gives `dz/dt = f_theta(z, t)`, where the
  network parameterises the *derivative* (vector field) instead of the
  state update.
- Because the model is continuous in time, it can be evaluated at arbitrary
  (including irregularly spaced) times, and the solver's step size can be
  chosen at inference time to trade accuracy against number of function
  evaluations (NFE).
- The paper trains with the **adjoint sensitivity method**: gradients are
  computed by solving a second ODE backwards in time, giving O(1) memory
  in the number of solver steps. This lab instead uses
  **discretize-then-optimize** (backprop through the unrolled RK4 steps) --
  see DESIGN.md for the trade-off.

## Follow-up work referenced

**Dupont, E., Doucet, A., & Teh, Y. W. (2019). "Augmented Neural ODEs."
NeurIPS 2019.** arXiv: https://arxiv.org/abs/1904.01681

Shows that plain Neural ODEs in the original state dimension cannot
represent some flows (trajectories cannot cross, by ODE uniqueness), and
that augmenting the state with extra dimensions fixes much of this. Not
implemented here; noted as a known limitation of the 2-D setup in this lab.

**Rubanova, Y., Chen, R. T. Q., & Duvenaud, D. (2019). "Latent ODEs for
Irregularly-Sampled Time Series." NeurIPS 2019.**
arXiv: https://arxiv.org/abs/1907.03907

Combines an ODE-RNN encoder with a Neural ODE decoder for irregularly
sampled time series -- the motivating application for the irregular-grid
rollout demonstrated in `examples/irregular_sampling.py`.

## Numerical background

- Classical 4th-order Runge-Kutta (RK4): local truncation error O(h^5),
  global error O(h^4), so halving the step shrinks the global error by
  roughly 16x. Verified empirically in `tests/test_solvers.py` on
  `y' = -y` (measured ratios 16.7x and 16.3x).
- Euler: global error O(h), ratio ~2x per halving (measured 2.04x, 2.02x).
- The discrete baseline in this lab is trained through Euler steps of
  h = 1, which is exactly the ResNet-as-Euler view from Chen et al. with
  the step size absorbed into the learned weights.
