# Design

## Architecture

```
src/neural_ode/
  dynamics.py    MLP f_theta(z) with hand-derived vector-Jacobian product
  solvers.py     Euler + RK4, generic and differentiable variants, NFE counter
  model.py       NeuralODE: rollout, loss+exact gradient, Adam training
  systems.py     ground-truth systems (damped Duffing, linear spiral), data
  baselines.py   discrete ResNet (Euler) baseline + comparison metrics
  experiments.py one seeded end-to-end protocol shared by demo/preview/tests
  metrics.py     RMSE / MAE helpers
  viz.py         preview figure from a real run
```

Only NumPy is used for the model and training. Matplotlib is used solely to
render `assets/preview.png`. There is no autograd framework: every gradient
is derived by hand and verified against finite differences.

## Discretize-then-optimize vs the adjoint method

Chen et al. (2018) train Neural ODEs with the adjoint sensitivity method
(*optimize-then-discretize*): the gradient is itself the solution of an
ODE integrated backwards in time. Its advantage is memory -- O(1) in the
number of solver steps, since intermediate states are recomputed rather
than stored. Its costs are that the gradient is only as accurate as the
backward solve, and that it can be numerically touchy for stiff or chaotic
dynamics.

This lab uses *discretize-then-optimize*: the RK4 solver is unrolled over
the observation grid and the exact gradient of that discrete computation is
computed by reverse-mode differentiation through each RK4 stage
(`rk4_step_backward` in `solvers.py`). For a 2-D system with 60 training
steps this is simple, exact for the computation actually performed, and
easy to gradcheck (max error vs finite differences: ~6e-11). It would not
scale to very long horizons or large states the way the adjoint method
does, because activations for every stage must be cached.

## Why the dynamics are autonomous

`f_theta` receives only the state `z`, not absolute time `t` (the API keeps
a `t` argument for compatibility with the general formulation). An
autonomous vector field is the right inductive bias for a physical
oscillator and is what makes extrapolation to t = 18 meaningful: the model
cannot memorise "where trajectories are at t = 5", it must learn the rule
that moves them.

## Why the ResNet baseline fails the way it does

The baseline is the *same* MLP trained through Euler steps of h = 1
(literal ResNet blocks). Euler's local error is O(h^2) per step, so to
fit the training grid the
weights learn a vector field that compensates for that specific step size.
Consequences, all measured in the seeded run:

- On its own grid it fits the training window well (held-out RMSE 0.0404
  vs the Neural ODE's 0.0319) -- fitting the grid is not the hard part.
- Extrapolating to t in (6, 18] it drifts (RMSE 0.0793 vs 0.0458), because
  the compensated field is not the true field and phase error accumulates
  over the longer horizon.
- Rolling it out at h = 0.05 destroys it (RMSE 0.6019), because the
  compensation is now wrong for the step size. The Neural ODE is
  step-size consistent (0.0320 at h = 0.05, same as at h = 0.1), and it
  answers at irregular times with RMSE 0.0267.

The honest cost of the Neural ODE here is compute: 720 function
evaluations to roll out t 0->18 at h = 0.1 with RK4, vs 18 for the coarse
Euler baseline. In exchange it buys a model of the continuous system
rather than of one discretisation of it.

## Training protocol

- System: damped Duffing oscillator, x' = v, v' = -x - 0.05v - 0.5x^3.
- 24 training trajectories, t in [0, 6] observed every 0.1; reference data
  generated with fine RK4 substeps.
- Full-batch Adam (implemented from scratch), 900 epochs, lr 0.01,
  gradient-norm clipping at 10.
- 16 held-out initial conditions for all reported test metrics.
