# Joint neural modulation recovery from synthetic BOLD (experimental)

This benchmark extends the true-neural-state third-region experiment to a
five-region circuit observed through independently generated local HRFs,
delayed additive systemic vascular signals, and measurement noise. The
model is the actual integrated persistent-kernel NMD with optional
third-region gates, not a separate neural-regression surrogate. No human
data are used. The production/public-data model defaults are unchanged.

## Mechanisms tested

Three independently excited nodes (0, 1 and 3) provide routed inputs to
receiving nodes 2 and 4. Nodes 2 and 4 have recurrent coupling. Node 3 both
projects directly to node 2 and multiplicatively gates the 0-to-2
pathway. The baseline effective mass of that pathway is .32 with a 2 s
delay. Baseline gate beta is .8. The gate acts at the time of receiving
the routed contribution, before inputs are summed. It changes amplitude,
not the lag distribution.

Each condition uses paired random innovations and initial random draws.
Here are independent interventions relative to baseline:

- gating: beta .8 to 1.4;
- no_gate: beta .8 to 0;
- source: source 0 innovation SD halved;
- modulator: modulator 3 innovation SD halved, beta unchanged;
- pathway: 0-to-2 effective kernel mass multiplied by .4;
- receiver: all inputs to node 2 multiplied by .4;
- lag: affected pathway delay 2 to 6 s without changing mass;
- additive: direct 3-to-2 mass .12 to .30, beta unchanged;
- recurrent: continuous 2-to-4 coupling increased by .15 (the receiving
  diagonal also changes to preserve the chosen diagonal dominance);
- vascular: neural trajectories fixed; node 2 local HRF, systemic delay,
  and systemic amplitude change;
- null and scale_alias: exactly identical effective circuit and observations.

The scale-alias condition represents halving absolute incoming efficacy
and doubling biological receiver gain; their product is indistinguishable.

The supplied masks and nominated modulator triplet are privileged
anatomical constraints, not discoveries made from BOLD. The optional
competing candidate experiment adds (1,0,2) and (3,1,2) alongside
the true (3,0,2) candidate, with all coefficients initialized at zero.
The decoy coefficients are estimated rather than fixed. That is a small
specificity experiment, not a general triplet-discovery algorithm.

## Measurement models and inference

Oracle mode receives neural states directly. Known mode receives only
BOLD and exact simulator-generated local HRF, waveform, regional delay
and amplitude. These are optimistic stand-ins for independent hemodynamic
estimates, not evidence that rsHRF or RAPIDTIDE actually recover those
quantities. Misspecified mode shifts every supplied HRF by one TR, biases
systemic delays, and reduces systemic amplitude by 20%. Regional-
misspecified mode instead shifts the receiver HRF one sample later and
the modulator HRF one sample earlier, with the same vascular bias.
Neither mode adapts its supplied hemodynamics during training.

Two retrospective point-estimate inference methods are compared:
the existing alternating MAP-like estimator; and a coupled E-step that
differentiates through the routing and endogenous gate while optimizing
the entire trajectory, with model parameters frozen. Both use two sets
of 100 latent-state optimization steps per refresh by default. They
use the same observation and transition residual weights. Coupled is
not an exact nonlinear posterior and is more computationally expensive:
the entire routed drive is recomputed on each latent optimization step.

All model weights are initialized without true neural states or true
circuit parameters in BOLD modes. Four synthetic 192-frame runs at TR=1 s (192 s, 3.2 minutes each)
are used for training and two independent runs for held-out
retrospective estimation. HRF/lag startup transitions
are excluded from the M-step and reported recovery statistics. No
per-run z-scoring is performed. The lag grid is quantized to the sampled
TR; at non-unit TR, the truth is the sampled grid position, not the
nominal continuous delay. No neural-lag estimate should be described
as millisecond axonal conduction time.

Metrics identify quantities evaluated from simulator truth separately
from inferred-state, BOLD-reconstruction and conditional gate
trajectory metrics. The true-history receiver prediction MSE uses true
held-out neural states only **after training**, and is not a measure
available on real fMRI. Kernel mass, effective receiver input, and
beta are separately reported. The gate trajectory comes from actual
model-gate output on inferred states, including any competing
candidates. A constant true/estimated gate has undefined correlation
and is left blank. State, kernel, HRF, gate and beta arrays are exported
per condition in compressed NPZs. The paired CSV reports relative
condition changes against the matching seed/method baseline.

## Reproduction

From the inner codebase directory, run:

```bash
python -m neurocircuit.scripts.benchmark_gated_hemodynamics \
  --out-dir public_results/gated_bold_known \
  --modes known --estimators alternating --seeds 3 --steps 300 \
  --scenarios baseline gating no_gate source pathway receiver lag additive recurrent vascular null scale_alias

python -m neurocircuit.scripts.benchmark_gated_hemodynamics \
  --out-dir public_results/gated_bold_long \
  --modes known --estimators alternating --seeds 3 --steps 1000 --refresh 50 \
  --scenarios baseline gating no_gate

python -m neurocircuit.scripts.benchmark_gated_hemodynamics \
  --out-dir public_results/gated_bold_competing \
  --modes known --estimators alternating --seeds 3 \
  --triplet-set competing --scenarios baseline gating no_gate modulator

python -m neurocircuit.scripts.benchmark_gated_hemodynamics \
  --out-dir public_results/gated_bold_comparison \
  --modes known --estimators alternating coupled --seeds 1 \
  --scenarios baseline gating no_gate --architectures gated static

python -m neurocircuit.scripts.benchmark_gated_hemodynamics \
  --out-dir public_results/gated_bold_hrf_stress \
  --modes misspecified regional_misspecified --estimators alternating --seeds 1 \
  --scenarios baseline gating no_gate lag vascular
```

For an oracle ceiling use `--modes oracle --steps 1000 --lr .008`.
Use a different output directory for each invocation. This is a
small CPU benchmark: do not use the coupled routine as a full-atlas
deployment prescription. The uncertainty-aware Gaussian reference
remains restricted to static linear persistent kernels.

## Initial results (three independent seeds, known hemodynamics)

The nominated, alternating fits after 300 M-step updates gave the
following means across seeds 0–2. All are synthetic estimates.

| Intervention/readout | True change | Recovered change |
| --- | ---: | ---: |
| Stronger gate, beta | +.600 | +.284 |
| Remove gate, beta | -.800 | -.732 |
| Reduced source, RMS | -.346 | -.287 |
| Weaker pathway, effective mass | -.192 | -.170 |
| Receiver-wide weakening, total baseline input | -.384 | -.382 |
| Receiver-wide weakening, other incoming edge | -.120 | -.123 |
| Increased pathway lag (seconds) | +4.000 | +3.883 |
| Increased direct modulator input, mass | +.180 | +.170 |
| Recurrent coupling | +.150 | +.112 |
| Vascular only, beta | 0 | -.006 |

Baseline beta averaged .729 (true .8); stronger beta averaged 1.013
(true 1.4); absent beta averaged -.003 (true 0). The baseline gate
trajectory correlation on held-out latent reconstructions was .853 on
average. Mean latent-state correlation was .900. These correlations do
not imply that all latent dynamics are recovered: baseline source
lag-one autocorrelation was .928 versus .650 truth, and inferred
continuous source self-decay was -.099 versus -.400 truth.

After **1,000** M-step updates (refresh 50, same 100 MAP steps per
outer update), baseline estimated beta averaged .704, increased beta
averaged 1.179, recovering .475 of the +.600 change (79%). All three
seeds showed the increase. This improvement is a joint change in the
optimization schedule, not an isolated test of the number of M-steps.
The autocorrelation bias persisted.

In the seed-0 static-vs-gated comparison at 300 updates, the gated model
reduced held-out **true-history** target transition MSE from .01092 to
.00579 in baseline and from .02272 to .00762 in the stronger-gate
condition. There was no comparable improvement when the true gate
was absent (.00595 static vs .00598 gated). The seed-0 coupled point
estimate was very similar to alternating (.772 vs .759 baseline beta;
1.053 vs 1.048 stronger beta), although its target MSE was slightly
lower. That does not establish superiority of coupled MAP; retain
alternating by default.

With competing triplets (three seeds, 300 updates), baseline reported
beta .722 and increased beta 1.006. When only modulator activity was
halved (unchanged true beta .8), the mean inferred modulator RMS fell
from .688 to .348 and beta was .741. Gate fluctuation SD fell from .377
to .235 (truth .461 to .289). This distinguishes a change in modulator
activity from a change in the pathway's sensitivity to the modulator.
However, the mean maximum absolute decoy coefficient was .146 at
baseline, .116 with increased gating, and .210 with reduced modulator
activity; some individual decoy estimates exceeded .3. Even with no
true gate, the mean maximum decoy coefficient was .130. Recovering
the nominated mechanism is not equivalent to correctly identifying
every possible modulation pathway. Sparse candidate selection,
held-out ablation, and repeat-run reliability remain necessary.

The seed-0 regional HRF stress test is an important failure mode:
estimated baseline beta dropped from .759 under known hemodynamics
to .433, and estimated baseline lag from 1.966 s to .731 s when the
receiver's supplied HRF was one TR too late and the modulator's one TR
too early. Stronger beta was inferred as .693 rather than the true
1.4. The correct relative lag increase remained visible (4.198 s
rather than true 4 s), but absolute lag and modulation were biased.
Vascular-only beta was .332 under these mismatches (true .8, same
as baseline). Uniformly shifting all HRFs was much less damaging in
this seed. Real HRF estimation will have spatially varying errors,
so honest regional timing uncertainty and sensitivity analyses are
essential before reporting physiological or neural mechanisms.

These results favor retaining the persistent kernel and explicit
candidate gate, and continuing to treat HRF inference, latent
uncertainty, and candidate identification as open problems. They do
not warrant enabling gated routing for all public-data runs or
interpreting BOLD-derived delay as actual neuronal conduction delay.

See also [the public-data empirical benchmark](NMD_V4_EMPIRICAL_BENCHMARK.md) for the
matched BOLD/latent inference comparisons, stability checks and empirical gate ablations.
