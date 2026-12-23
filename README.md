# Neural ODE Lab

A Neural Ordinary Differential Equation implemented from first principles in
pure NumPy: an MLP learns the *derivative* `dz/dt = f_theta(z)` of a
nonlinear oscillator, trajectories are produced by a hand-written RK4
solver, and training backpropagates through every solver step with
hand-derived gradients -- no autograd, no ML framework. The learned model
extrapolates to three times its training horizon and can be queried
at irregular time points, where a discrete ResNet baseline trained on the
same data cannot.

![preview](assets/preview.png)

## Headline results (seeded run, held-out initial conditions)

Trained on 24 damped-Duffing trajectories over t in [0, 6]; evaluated on 16
held-out initial conditions. Both models use the identical MLP; the Neural
ODE is trained through RK4 steps (h = 0.1), the ResNet baseline through
Euler steps of h = 1 (literal ResNet blocks `z + f(z)`).

| Metric | Neural ODE (RK4) | ResNet (Euler) |
| --- | ---: | ---: |
| Training loss (MSE) | 0.9228 -> 0.000491 | -> 0.000675 |
| Held-out RMSE, train window t <= 6 | 0.0319 | 0.0404 |
| **Extrapolation RMSE, t in (6, 18]** | **0.0458** | **0.0793** |
| Step-change RMSE (rollout at h = 0.05) | 0.0320 | 0.6019 |
| Irregular-grid RMSE (34 random times) | 0.0267 | n/a |
| Function evaluations, t 0->18 rollout | 720 | 18 |

Both models fit the training window well. Over a 3x longer horizon the
continuous model extrapolates with ~1.7x lower error, and the gap becomes
dramatic as soon as the discrete model's assumptions are violated: change
the step size and the ResNet's error explodes (0.60), while the Neural ODE
is unaffected (0.032) and answers at arbitrary, irregular times. The price
is more function evaluations -- the honest trade-off at the heart of
Neural ODEs.

## Skills demonstrated

- Neural ODEs (Chen et al., 2018) implemented from scratch
- Numerical ODE solvers: Euler and classical RK4, convergence-order analysis
- Reverse-mode differentiation by hand through an unrolled solver
  (discretize-then-optimize), verified by finite-difference gradcheck
- Adam optimiser and full-batch training in pure NumPy
- Experimental design: held-out initial conditions, extrapolation and
  step-size-consistency tests, NFE accounting, honest baselines

## Theory in brief

A ResNet block `z_{n+1} = z_n + f_theta(z_n)` is one Euler step of an ODE.
The continuous limit is `dz/dt = f_theta(z, t)`: the network parameterises
the derivative, and a numerical solver turns it into trajectories. Because
the model is continuous in time, the solver step size becomes an
inference-time choice and irregularly sampled times need no special
handling.

Chen et al. train with the **adjoint sensitivity method**
(optimize-then-discretize), which computes gradients by solving a second
ODE backwards in time with O(1) memory in the number of steps. This lab
uses **discretize-then-optimize** instead: unroll RK4 over the observation
grid and differentiate through each stage exactly. For this 2-D system
that is simpler and exact for the computation performed (gradcheck error
~6e-11), at the cost of caching activations for every stage. See
[docs/DESIGN.md](docs/DESIGN.md) for the full comparison and
[docs/RESEARCH.md](docs/RESEARCH.md) for sources.

The dynamics network is autonomous (`f_theta(z)`, no absolute-time input),
which is the right inductive bias for a physical oscillator and what makes
time extrapolation meaningful.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python3 examples/train_oscillator.py    # train + metrics
PYTHONPATH=src python3 examples/compare_resnet.py      # Neural ODE vs ResNet
PYTHONPATH=src python3 examples/irregular_sampling.py  # random time grids
PYTHONPATH=src python3 tools/make_preview.py           # regenerate preview + metrics JSON
```

## Test it

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Tests cover RK4/Euler convergence order on `y' = -y` (error shrinks ~16x
per step halving for RK4), finite-difference gradchecks of the
backprop-through-solver gradients, end-to-end training, extrapolation vs
the ResNet baseline, step-size consistency, irregular sampling, and NFE
accounting. The training tests run the full seeded experiment (~20 s).

## Layout

```
src/neural_ode/   dynamics (MLP+VJP), solvers (Euler/RK4 + step gradients),
                  model (rollout/train), systems, baselines, experiments, viz
examples/         train_oscillator, compare_resnet, irregular_sampling
tests/            solver order, gradcheck, training/extrapolation
docs/             RESEARCH.md (sources), DESIGN.md (trade-offs)
tools/            make_preview.py -- preview from a real seeded run
```

## Limitations

- 2-D autonomous systems only; no latent-variable encoder (cf. Latent
  ODEs), no augmented state (Dupont et al. show plain Neural ODEs cannot
  represent flows whose trajectories must cross).
- Discretize-then-optimize caches every solver stage, so very long
  horizons would need the adjoint method or checkpointing.
- Fixed-step RK4 only; no adaptive step-size control or stiffness handling.
- The ResNet baseline is deliberately the plain Euler view of a ResNet;
  modern discrete architectures with normalisation etc. are out of scope.
- Results are for one seeded synthetic system, not a benchmark suite.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## License

MIT -- see [LICENSE](LICENSE).
