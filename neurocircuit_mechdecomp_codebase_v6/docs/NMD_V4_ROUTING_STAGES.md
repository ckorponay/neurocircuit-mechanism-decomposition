# Oracle routing-stage diagnostic

The initial integrated v4 benchmark (seed 0, four training and two test
runs, TR 1 s, 192 frames) showed almost no ability to recover a 2-to-6 s
pathway lag change after 1,000 gradient updates. The inferred centroid
remained about 2 s. This diagnostic isolates the routing representation and
the simultaneous estimation of stable recurrent dynamics A before attempting
hemodynamic inference.

Run from the codebase root:

```bash
python -m pytest -q tests/test_persistent_kernel.py tests/test_routing_stages.py

python -m neurocircuit.scripts.benchmark_routing_stages \
  --out-dir public_results/routing_stages_smoke \
  --scenarios baseline lag --steps 2 --runs 3 --train-runs 2 --frames 48 --tr 2

python -m neurocircuit.scripts.benchmark_routing_stages \
  --out-dir public_results/routing_stages_oracle \
  --scenarios baseline source pathway receiver lag recurrent \
  --steps 1000
```

The directory must be new. The last command is 24 fits (six analytic NNLS
fits and 18 gradient fits). It uses the same default generator seed,
training/test split, lag span, burn, M-step learning rate and sample length
as the longer oracle experiment. Use another `--seed` or `--seeds` for
replication; avoid declaring success from one seed.

## Conditions

| Stage | True A supplied? | Routing |
| --- | --- | --- |
| nnls_fixed_A | Yes | Independent nonnegative least squares on effective continuous lag coefficients |
| v4_fixed_A | Yes | Actual v4 Transformer and diagonal gain |
| static_fixed_A | Yes | Nonnegative trainable coefficient for each permitted source, target and sampled lag |
| static_joint | No | Same static coefficient model, jointly optimized with integrated stable A |
| v4_joint (optional) | No | Integrated Transformer with jointly optimized A and diagonal gain, matching the original comparison |

Fixed-A stages receive the ground-truth A specific to each condition.
Their A error and recurrent recovery are therefore **trivial** and should
not be used as evidence of learned dynamics. Neither joint stage sees true
A at initialization or during training; neither stage sees true pathway
coefficients, delays, or test-state transitions during training. All stages
are oracle neural-state fits.

NNLS is an independent privileged comparator, fitted on the continuous
input residual obtained by inverting the true ZOH input integral. Gradient
stages all minimize the same discrete one-step transition MSE, use the
integrated exact ZOH implementation, and share the same evaluated history.
The direct nonnegative static parameters use projected Adam, allowing
exact zeros, not an attention softmax (and hence no saturation of that
normalization). Their initial mass corresponds to a total gain of 0.1
per active target, distributed uniformly across anatomical inputs and sampled
lags. This is a diagnostic parameterization, not a portable cross-TR kernel.
The effective kernel is factorizable into a positive target total gain and
a normalized source/lag distribution, but that is only a scale convention,
not a separation of biological receptivity and absolute pathway efficacy.
The static forms deliberately have no state-dependent modulation yet.

## Preliminary independent diagnostic result

For these default data, the NNLS diagnostic produced:

| Condition | Affected effective edge | Other incoming edge | Lag centroid (s) |
| --- | ---: | ---: | ---: |
| baseline | 0.31388 | 0.18311 | 1.99236 |
| source | 0.32377 | 0.18311 | 1.98519 |
| pathway | 0.13148 | 0.18311 | 1.98177 |
| receiver | 0.13148 | 0.07751 | 1.98177 |
| lag | 0.31383 | 0.18308 | 5.86604 |

These values arise from known A and true training x; they establish the
basic nonnegative persistent-kernel expressivity of the toy setup, not
blind recovery. The learned-stage results must still be run and inspected.

## Interpret the results

- If v4_fixed_A fails while both static_fixed_A and NNLS recover lags, the
  current state-conditioned Transformer/optimization is the bottleneck
  even with correct recurrent dynamics.
- If static_joint succeeds, use an anatomically indexed persistent kernel as
  the starting point for a future TR-aware static-plus-dynamic routing head.
- If static_fixed_A succeeds but static_joint fails, investigate competition
  between A and routing, and use staged estimation/constraints before adding
  a dynamic residual. The current masks themselves separate source drives
  from recurrent receiver edges in this toy setup; broader graphs may be
  harder to identify.
- If NNLS succeeds but static_fixed_A fails, investigate optimization,
  initial scale, learning rate and training duration before interpreting
  parameterization failure.
- Only after the fixed-A and joint stages are understood should a
  state-conditioned residual be added and tested on dynamic ground truth,
  followed by known/misspecified hemodynamics.

`metrics.csv` gives held-out transition and kernel/edge/gain/lag recovery
errors and monitored coefficient values. `paired_changes.csv` gives baseline
subtracted recovery and cross-mechanism misattributions. `fits/*.npz` stores
kernels, A, relative routing, known truth, lag grid and optimization history.
For a lag shift also compare estimated peak and lag centroid; correct direction
alone does not imply recovery of a meaningful magnitude. The diagnostic does
not change the public-data driver or any existing architecture default.
