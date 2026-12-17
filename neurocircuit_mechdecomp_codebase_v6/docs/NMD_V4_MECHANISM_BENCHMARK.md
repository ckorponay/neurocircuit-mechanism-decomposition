# V4 ground-truth mechanism benchmark (experimental)

This is a deliberately small independent simulation, not a public-data or
clinical validation. It exercises the existing NMD model, routing, SSM, MAP
inference and M-step loss. It does not substitute a more expressive prototype
for the integrated architecture. No atlas or fMRI downloads are needed.

## Run from the codebase root

```bash
python -m pytest -q tests/test_mechanism_world.py tests/test_mechanism_benchmark.py

# Quick integrated smoke test, not a scientific result:
python -m neurocircuit.scripts.benchmark_mechanisms \
  --out-dir public_results/mechanism_smoke \
  --modes oracle known misspecified --architectures v3.5 v4 \
  --scenarios baseline pathway --steps 2 --map-steps 2 \
  --runs 3 --train-runs 2 --frames 48 --tr 2

# Initial oracle screen across the complete mechanism set and 2x2 ablation:
python -m neurocircuit.scripts.benchmark_mechanisms \
  --out-dir public_results/mechanism_oracle \
  --modes oracle --architectures v3.5 diagonal_only causal_only v4 \
  --seeds 3 --steps 200

# Next: separate fixed-hemodynamics inference from imperfect estimates:
python -m neurocircuit.scripts.benchmark_mechanisms \
  --out-dir public_results/mechanism_hemo \
  --modes known misspecified --architectures v3.5 v4 \
  --seeds 3 --steps 200 --refresh 20 --map-steps 50 --outer-steps 2
```

The output directory must be new. Metrics are updated after each fit, so partial
results can be inspected if a long run is interrupted. Use a fresh directory for
reruns. Increase the number of seeds and training steps only after inspecting
convergence and the initial results; three seeds are exploratory. Pass
`--scenarios baseline source pathway ...` to limit the experiment. The baseline
is automatically included. Repeat with `--tr 2` to assess loss of temporal
resolution. Causal context spans the same physical six seconds as the lag
grid; the scalar-token controls have no causal convolution.

## Ground truth

The generator is NumPy/SciPy code independent of NMD. It has four independently
excited source nodes and four receivers, a sparse stable recurrent receiver
loop, two incoming routes per receiver, explicit lag kernels and continuous
stable A. It advances the state by independently computed exact ZOH dynamics
with source/receiver process innovations. Source/target masks have the same
orientation as the integrated model. The synthetic observation adds regionally
heterogeneous normalized gamma-like HRFs, a delayed systemic waveform and
measurement noise. Values remain in generator units (no per-window z-scoring),
because normalization would hide a source-amplitude perturbation. This is a
tractable toy world, not a claim about actual physiological parameter values.

| Condition | Known change |
| --- | --- |
| baseline | Original circuit |
| null | Exact repeat, same random draws |
| source | Source 0 innovation amplitude halved |
| pathway | Absolute efficacy of source 0 to target 4 multiplied by 0.4 |
| receiver | Target 4 biological receptivity multiplied by 0.4 |
| lag | Source 0 to target 4 lag changed from 2 s to 6 s |
| vascular | Only target 4 HRF, systemic delay and amplitude changed |
| recurrent | One receiver-to-receiver recurrent coefficient tripled, with corresponding stabilizing diagonal adjustment |
| scale_alias | Target 4 gain doubled and *all* its incoming absolute efficacies halved |

The gain/efficacy alias is **exact**, not a noisy near-match. The simulator
asserts identical effective lag kernels, x and y. The vascular-only control
asserts identical x while y changes. These tests are checked before fitting.
Other scenario pairs are not deliberately FC-matched; their empirical FC
differences are reported in `fc_changes.csv`. A richer FC-matched and
state-dependent gating benchmark is future work.

## Fitting and interpretation

Four architectures form a factorial design: low-rank versus diagonal B_c,
scalar versus causal temporal tokens. All use the same edge-conditioned lag
routing, continuous A, data, masks, initialization seed, M-step budget and
history exclusion. This equalizes the training loss window (unlike the public
driver's legacy v3.5 startup convention). The small circuit does not use a
separate low-rank cortical background block. Each condition is fitted
independently on simulated training runs; held-out runs use frozen weights.
Paired random draws across scenarios and matched seeds across architectures
isolate each manipulation. This assesses recovery of **condition-level**
parameters; it does not learn subject-specific mechanisms or classify a hidden
mechanism from a single participant.

- **oracle:** directly train on true x. Latent recovery r/RMSE is trivial here;
  inspect effective kernels, lag and dynamics recovery.
- **known:** train and infer x from y with the correct fixed hemodynamic
  parameters, using the actual alternating MAP/M-step implementation.
- **misspecified:** repeat with fixed HRF shifted by one TR, regional systemic
  timing errors and 20% amplitude underestimation. These are illustrative
  sensitivity perturbations, not a measured distribution of rsHRF or RAPIDTIDE
  errors. The observation settings are not estimated internally.

The E-step refreshes every `--refresh` M-step updates; the test latent estimate
is made with the final model. Held-out MAP uses the whole test observation,
not a causal forecast. Training and test use independent innovations; for
contrast tests the same stochastic draws are shared across conditions. None
of the fitted models use the true A, efficacy, lag, or neural states in known
and misspecified modes. A *separate privileged regression diagnostic* uses
true training x and A to recover signed lag coefficients; it establishes
whether the toy design supplies enough excitation, not a fair predictive
competitor.

## Readouts and success criteria

- `metrics.csv`: per seed/condition/architecture/mode metrics including
  held-out latent r/RMSE, BOLD reconstruction, transition errors (inferred
  states and with privileged true history), persistence/diagonal AR(1)
  comparators, a six-step true-history rollout at one anchor, A recovery,
  routing mass and lag centroid recovery, and effective edge/kernel recovery.
  True-history predictions feed true x to a learned model exclusively for
  evaluation. In non-oracle modes the AR baseline is fitted to the estimated
  training x; it also receives true test history for the diagnostic.
- `paired_changes.csv`: baseline-subtracted observed and recovered changes
  for **all** mechanism readouts and conditions (not just the intended one).
  Absolute change error and direction agreement are reported separately.
  True-zero changes have no defined direction; inspect their false-positive
  magnitudes. `summary.csv` and `contrast_summary.csv` aggregate across seeds;
  sample SD is blank for a single seed.
- `negative_controls.json`: exact alias, null and vascular-only simulator
  checks. `fc_changes.csv`: held-out latent and BOLD static FC differences
  from the matched baseline.
- `fits/*.npz`: ground-truth and recovered arrays, including A_c, B_c, full
  effective lag kernels, normalized routing, trajectories, FC, masks and
  loss history. Arrays preserve source-by-target edge orientation.

The model's normalized attention is a relative allocation, not absolute
transmission. To compare with the generator's actual continuous
input coefficients, calculate `C[i,j,l] = sum_k B_c[j,k] * mean(pi[k,i,l])`.
The mean is taken over evaluated held-out times/runs. Report error versus
truth on allowed edges and the L1 fraction outside the routing mask (direct
input leakage). Diagonal B_c should have zero direct input leakage; this
does **not** assert that B_d is diagonal after ZOH or that the entire model
has no indirect dependencies. A time-average effective coefficient is not
a causal derivative of a state-dependent attention mechanism. The true
effective gain is the sum of effective coefficients into each target; the
true biological receptivity and absolute efficacy are **not** separately
estimated, so those estimated fields intentionally remain empty.

Do not declare a mechanism recovered solely because the BOLD or latent
prediction error improves. Inspect sign and magnitude recovery of the
effective intervention, cross-mechanism effects and false positives in
null/vascular-only controls; compare against the privileged coefficient
regression, the matched ablations, and different seeds. If oracle recovery
fails while the privileged diagnostic succeeds, investigate routing
expressivity (including the absence of ROI identity embeddings), A/drive
confounding and optimizer sensitivity before adding individual parameters.
If oracle succeeds but known/misspecified fail, investigate measurement
identifiability and MAP regularization before interpreting fMRI outputs.
The exact alias cannot be solved by any downstream model without additional
information or an explicit identifying constraint.

No acceptance thresholds are selected from these results. Specify scientific
thresholds, number of seeds and independent held-out synthetic designs before
a confirmatory benchmark. No empirical, clinical or neural claims follow from
a passing software smoke test.

## Routing-stage follow-up

The [oracle routing-stage diagnostic](NMD_V4_ROUTING_STAGES.md) isolates fixed versus learned A and persistent versus Transformer routing after the initial lag-recovery failure.

## Persistent-kernel replication

The benchmark also supports the experimental `--architectures persistent` option; see [NMD_V4_PERSISTENT_KERNEL.md](NMD_V4_PERSISTENT_KERNEL.md). For this architecture `effective_hat` is the directly optimized nonnegative lag kernel and B_c is identity; relative routing alone does not include its effective target gain.
