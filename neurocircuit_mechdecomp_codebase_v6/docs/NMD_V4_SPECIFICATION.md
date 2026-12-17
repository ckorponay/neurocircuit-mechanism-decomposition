# NMD v4: mechanism-preserving development branch

## Scientific objective

Distinguish candidate source drive, projection-specific effective transmission,
target receptivity, state-dependent modulation and recurrent circuit dynamics
from the hemodynamic measurement process. The football analogy motivates this:
poor pass completion could reflect throwing, catching, conditions, the pairing
or downstream team dynamics. Prediction alone does not identify the cause.

## Phase 1 implementation

This branch is based on the existing v3.5 source, not a replacement prototype.
The atlas masks, public-data adapters, RAPIDTIDE/rsHRF workflows, continuous-time
SSM, edge-conditioned physical-time lag attention and alternating inference
are preserved. Existing constructors and checkpoints use their original defaults.
Select the experimental v4 architecture explicitly:

```bash
python -m neurocircuit.scripts.train_public --runs public_runs/synthetic \
  --out-dir public_results/v4_bold --architecture v4 --mode bold \
  --epochs 2 --max-frames 64
python -m pytest -q tests/test_v4_mechanisms.py
```

Use the existing matched vascular-cleaned run and rsHRF input workflow for
`--mode neural`. Neither mode establishes clinical or mechanistic validity.

- Direct B_c is a positive diagonal gain, not a dense rank-three mixing
  matrix. Exact discretization can produce legitimate off-diagonal B_d
  through A_c within the sampling interval.
- A causal convolution creates per-region query/key history tokens; scalar
  latent samples still supply routed values. The kernel is measured in
  samples (default 5), so matching physical context across TRs needs explicit
  configuration or a subsequent continuous-time encoder.
- Existing sparse routing summaries now also include signed mean and RMS
  realized source contributions (before B). These summaries cover the full
  selected window including startup padding. Source-by-target orientation
  matches the masks. Attention remains relative, not causal edge strength.
- Public v4 training excludes the lag/context startup from its transition
  loss. The existing E-step still uses the full observation window.
- Model.rollout supplies a free-running latent simulation primitive. It
  does not perform causal hemodynamic inference or prove full-system stability.
- In neural mode, export continuous as well as discrete matrices. Public
  training remains population-level and retrospective, with per-window
  normalization; outputs must not be construed as individualized receptivity.

## Scientific safeguards and next stages

1. Run legacy and v4 tests and compare low-rank vs diagonal B and scalar vs
   causal temporal context on identical subject splits.
2. Independent synthetic mechanism discrimination with FC-matched conditions,
   oracle latent data first, then known and misspecified hemodynamics. Include
   null mechanisms, multiple seeds, confidence intervals and recovery beyond
   one-step MSE. Do not equate effective lags to conduction delays.
3. Explicitly test observational non-identifiability: multiplying target gain
   by c and dividing all incoming pathway efficacies by c leaves the effective
   drive unchanged. Normalization chooses a scale convention, not biological
   proof. Likewise, fixed A and dynamic routing may compete to explain data.
4. Add hierarchical individualized gain, constrained projection deviations and
   optional anatomically anchored modulation only after recovery experiments.
   Public150 does not contain SN/VTA; do not silently invent a midbrain signal.
5. Compare joint vs staged optimization, improve E-step convergence and add
   multistep training, causal forecast evaluation and complete-model stability
   and perturbation benchmarks. Do not infer treatment efficacy from simulations.
6. Test coactivation regimes and arousal associations as emergent out-of-sample
   phenomena; do not hard-code them or use them to select the model and then
   claim independent validation.

This is phase 1 of an experimental rebuild; the existing public driver is not
yet the full individualized, five-mechanism inverse model.

## Ground-truth benchmark (phase 2)

The independent integrated mechanism benchmark is documented in [NMD_V4_MECHANISM_BENCHMARK.md](NMD_V4_MECHANISM_BENCHMARK.md). Start with the oracle screen and use known/misspecified hemodynamics only after inspecting oracle recovery. This experimental harness does not establish mechanism identifiability.

## Persistent-kernel experimental integration

The [persistent kernel option](NMD_V4_PERSISTENT_KERNEL.md) implements explicitly indexed nonnegative effective lag coefficients in the existing model and synthetic hemodynamic benchmark. Previous attention modes and the public-data defaults are unchanged.
