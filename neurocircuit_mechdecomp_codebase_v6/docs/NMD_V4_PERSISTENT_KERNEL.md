# Experimental persistent lag routing

In the oracle routing-stage experiment (one simulated seed), a nonnegative
anatomically indexed persistent kernel jointly fitted with stable A recovered
the true pathway lag change (2 to 6 s), selective pathway weakening, changes
in effective total receiver input, and recurrent changes. The state-conditioned
v4 attention fit, including the variant supplied with true A, failed to recover
the delay adequately. This motivates testing the persistent kernel in the
actual model and hemodynamic inference loop. It does not yet establish
general neural or clinical mechanism recovery.

## Architecture

Use `attention_mode=persistent_kernel`, `input_coupling=identity`,
`lag_embedding_mode=seconds`, `temporal_kernel_size=1` in the model constructor.
The existing v3.5 and v4 constructors/checkpoints/defaults are unchanged.
Let C[source,target,lag] be nonnegative, directly optimized coefficients on
fixed physical-time anchors (default spacing at most 1 s). The routing mask
zeros forbidden coefficients. The continuous dynamics are

    dx/dt = A_c x + u_eff
    u_eff[j,t] = sum_(i,l) C[i,j,l] * x[i,t-l]

The continuous input matrix is fixed identity. Its discrete counterpart is
the exact ZOH input integral, which can propagate input during a sample.
Do **not** multiply the effective coefficients by an additional receiver gain.
The effective target gain is sum(C over incoming sources and lags). Relative
routing mass and conditional lag statistics are normalized summaries of C,
not separately learned absolute pathway and biological receiver factors.

Direct projected Adam is used instead of softmax logits. The driver calls
`model.initialize_routing_(mask)` once on a new model (0.1 total gain per
active target, uniform over allowed source/lag anchors); after each optimizer
step it calls `model.project_routing_()`. These are no-ops for the older
attention models. Do not reinitialize when loading a checkpoint. Nonnegative
projection permits exact zeros. The synthetic benchmark and the generic
fixed-latent training script invoke these methods; the public-data CLI is
intentionally not extended to this architecture yet.

Physical lag anchors are mapped onto each run's sampled lag grid by splitting
each anchor's mass linearly between adjacent sample delays. This is exact when
the grids match, preserves total effective target gain when TR changes, and
approximates delay interpolation otherwise. An anchor beyond the largest
available sampled delay is assigned to that last bin. This is not a claim
that arbitrary neural lag dynamics are identifiable at coarse TRs. The physical
lag span is fixed at model construction and may not be overridden. The
persistent output includes `effective_kernel`, `target_effective_gain` and
the usual routing summaries. `pi` remains **relative**, while edge drive
metrics now reflect already-scaled effective contributions. Benchmark
`effective_hat` is the actual C, while `B_hat` is identity in this convention.
Do not compare it directly to a separate normalized-routing B_true.

This first persistent model is positive-only, as is the toy simulator's
routed kernel. It does not establish the ability to recover signed effective
transmission or biological inhibitory pathways. A signed/structured extension
and state-dependent residual require independent ground truth and ablations.
No dynamic modulation is added yet.

## Staged tests

From the codebase root:

```bash
python -m pytest -q tests/test_integrated_persistent.py

# Integrated oracle replication: the actual model and M-step, all 9 scenarios.
python -m neurocircuit.scripts.benchmark_mechanisms \
  --out-dir public_results/persistent_oracle \
  --architectures persistent --modes oracle --seeds 3 --steps 1000

# Exploratory known-hemodynamics challenge, after oracle recovery is verified.
python -m neurocircuit.scripts.benchmark_mechanisms \
  --out-dir public_results/persistent_known \
  --architectures persistent --modes known \
  --scenarios baseline source pathway receiver lag vascular \
  --seeds 1 --steps 300 --refresh 20 --map-steps 100 --outer-steps 2

# Repeat with --modes misspecified only after known-hemodynamics results are reviewed.
```

The hemodynamic stage still uses the existing alternating MAP inference on
BOLD, with no access to true states. The simulator baseline is comparatively
small, has independent source innovations and distinct routing vs recurrent
masks. Check cross-mechanism false positives and exact alias controls, not
just prediction, on multiple seeds. The tests check sample-grid equivalence
to the successful static-joint diagnostic, causality, gain conservation at
different lag grids, nonnegative optimization, mask enforcement, and a short
known/misspecified hemodynamic inference smoke test. The stage remains
experimental: successful fitting with true neural states does not imply
successful inference from BOLD, subject-level gain identification, or clinical
validity. A dynamic Transformer residual should be added only after persistent
recovery is confirmed and evaluated against dynamic ground truth.

## Further experimental development

See [uncertainty-aware inference and third-region modulation](NMD_V4_GAUSSIAN_AND_MODULATION.md)
for the optional Gaussian reference estimator and explicit pathway modulation
oracle. Neither replaces the default public-data workflow.
