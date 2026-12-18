# NMD V4: new contributor / student guide

**Research code, not a validated neural-mechanism estimator.** This guide describes the experimental `nmd-v4-mechanism-rebuild` branch as reviewed on 18 December 2026 (model revision `aadf53a039f6729995f3b349450efc2febc47f63`). The public-data defaults remain the older portable v3.5/v4 workflows. The latest experimental estimators are selected explicitly in benchmark scripts.

## 1. The scientific question

If two brain regions have a lower BOLD correlation, why? Is the source region less active, the pathway less effective, the recipient less responsive, the timing different, another region modulating the pathway, the recurrent circuit altered, or the hemodynamic measurement different?

A useful analogy is football:

| Analogy | NMD quantity |
| --- | --- |
| Quarterback's throwing activity | Latent source variability / process innovations |
| A particular quarterback–receiver pairing | Persistent pathway-specific effective strength and lag kernel |
| Receiver's responsiveness | Pattern of effective input changes across all its incoming pathways |
| Wind or another player's influence on the pass | Candidate third-region multiplicative neural modulation (distinct from vascular effects) |
| Play develops across the entire team | Recurrent circuit dynamics |
| Camera or recording distortions | Local HRF, systemic vascular contribution and observation noise |

The goal is **mechanism recovery**, not just predicting the next BOLD sample. Some biological factors are not separately identifiable from BOLD alone. In particular, doubling receiver sensitivity while halving all incoming absolute pathway efficacies can yield exactly identical data. We report effective coefficients and explicitly test that ambiguity.

## 2. Get it running without human data

You need Git, Python 3.11 (recommended), and a macOS or Linux computer. A CPU is enough for the introductory synthetic exercises. Setup downloads Python dependencies; it does not download participant data or require HCP/UKB access.

If you already have the repository and want to preserve an older environment, clone into a **new directory** rather than overwriting it.

```bash
git clone --branch nmd-v4-mechanism-rebuild https://github.com/ckorponay/neurocircuit-mechanism-decomposition.git nmd-v4-study
cd nmd-v4-study/neurocircuit_mechdecomp_codebase_v6
bash scripts/setup_nmd.sh --model-only
source .venv/bin/activate
git rev-parse HEAD
python -m pip check
python -m pytest -q tests
```

The setup script already runs the tests; the last command repeats them and makes a convenient record. For a reproducible experiment record the Git SHA, Python version, package freeze, command, seed, data configuration and outputs. Always use a new output directory. Mac/Linux commands assume a Bourne-compatible shell. See [installation](INSTALLATION.md) for platform details. Work on a local branch or fork if changing code; do not push fixes directly onto the shared research branch.

## 3. Follow the data through the model

The model works with regional neural states `x[batch, region, time]` and measured BOLD `y`. Anatomical masks use **[source,target]** orientation; the continuous dynamics matrix A uses **[target,source]**.

**Forward direction:** neural activity at past lags → anatomy-indexed effective pathway kernel → optional third-region gate → recurrent state-space update → local HRF convolution plus systemic contribution and observation residual → predicted BOLD.

**Inverse direction:** observed BOLD with fixed hemodynamic inputs → infer a latent neural trajectory conditional on the current circuit → update the circuit parameters using inferred trajectories or conditional posterior moments. Repeat. This is retrospective inference, not automatically a real-time causal predictor.

A simple static persistent model is:

```text
u[j,t] = sum_i sum_l C[i,j,l] x[i,t-l]
x[t+1] = A_d x[t] + B_d u[t] + process innovation
y[i,t] = HRF[i] * x[i,t] + systemic[i,t] + observation residual
```

- C is a nonnegative effective lag kernel on physical-time anchors. Its total incoming mass is a convention for effective gain, not separately identified biological receptor sensitivity. In this parameterization continuous B is identity because C already includes scale; discrete B is the zero-order-hold input integral.
- Optional gates multiply a named source's contribution by a bounded function of a third region's activity. They can facilitate or suppress transmission and are one at zero context. They are amplitude gates, not dynamic lag distributions. Do not conflate them with a general learned Transformer residual.
- A represents recurrent dynamics; stable A alone does not prove stability of the full delayed feedback system.
- HRFs and vascular estimates are fixed inputs to these experiments. RAPIDTIDE cleaning and rsHRF estimation have uncertainty. If BOLD was vascular-cleaned upstream, do not subtract the systemic signal again.
- The latest conditional inference uses the full recurrent and lagged residual operator, calibrated diagonal process and observation variances, and matrix-free conjugate gradients. The conditional uncertainty is not a calibrated posterior over the circuit.

### Code reading order

Open these files in an editor or on GitHub. Read function docstrings and corresponding tests rather than starting with the complete training script.

| File | Question to answer |
| --- | --- |
| [mechanism_world.py](../neurocircuit/synthetic/mechanism_world.py) | How do we generate known neural and observed signals independently of the fitted model? |
| [model.py](../neurocircuit/models/model.py) | Where are routing, dynamics and observation connected? |
| [transformer_head.py](../neurocircuit/models/transformer_head.py) | How did the original attention routes work? |
| [persistent_lag.py](../neurocircuit/models/persistent_lag.py) | How do lagged source activity, anatomy, positive coefficients and effective gain interact? |
| [ssm_head.py](../neurocircuit/models/ssm_head.py) | How are stable continuous A and TR-specific zero-order-hold matrices obtained? |
| [pathway_modulation.py](../neurocircuit/models/pathway_modulation.py) | How does a third region change one pathway without adding a direct projection? |
| [observation_model.py](../neurocircuit/models/observation_model.py) | What is the distinction between HRF timing and systemic vascular delay? |
| [map_state_estimator.py](../neurocircuit/inference/map_state_estimator.py), [regularized_hrf.py](../neurocircuit/inference/regularized_hrf.py) | What is the inverse problem and how did we improve it? |
| [noise_calibration.py](../neurocircuit/inference/noise_calibration.py) | How do regional observation and process uncertainty affect the inferred states? |
| [fc_attribution.py](../neurocircuit/synthetic/fc_attribution.py) | How can simulated FC differences be decomposed across parameter blocks? |

## 4. What changed, and why?

Read these experimental reports **in chronological order**. A model change earns its place by solving a problem in evaluation, not by being more sophisticated.

| Stage and report | Diagnosis / improvement |
| --- | --- |
| [Portable v3.5](PUBLIC_DATA_V3_5.md) | Anatomically masked edge/lag attention, continuous SSM, HRF-aware latent inference, and portable public workflows. Dense rank-3 B could redirect routed input across unintended targets. |
| [Initial V4 specification](NMD_V4_SPECIFICATION.md) | Diagonal target-preserving input coupling and causal temporal context. Tested the architecture without breaking the old defaults. |
| [Ground-truth benchmark](NMD_V4_MECHANISM_BENCHMARK.md) | Separate known source, pathway, receiver, lag, recurrence and vascular interventions. Prediction was acceptable, but the original V4 could confuse weaker source activity or longer lag with weaker transmission even when given true neural states. |
| [Routing-stage diagnostic](NMD_V4_ROUTING_STAGES.md) | Fixed versus learned A, NNLS versus Transformer versus directly learned pathway kernels. The Transformer still struggled with true A supplied. In one oracle seed the static joint fit recovered a 2→6 s lag at ~2→5.87 s and distinguished pairing-specific and receiver-wide weakening. |
| [Persistent kernel](NMD_V4_PERSISTENT_KERNEL.md) | Integrated the successful positive anatomy-indexed kernel, projected training and a mass-preserving physical lag grid. Current positive-only kernels do not establish recovery of signed inhibitory transmission. |
| [Gaussian reference and modulation](NMD_V4_GAUSSIAN_AND_MODULATION.md) | Tested exact Gaussian smoothing on small static circuits and a nominated third-region gate. Gaussian EM was not uniformly better at circuit recovery; explicit gates showed useful oracle recovery. |
| [Gated synthetic BOLD](NMD_V4_GATED_BOLD.md) | Tested whether the nominated gate survives HRF convolution, noise and competing candidates. Known-hemodynamic recovery was promising; regional HRF errors biased modulation and absolute lag. |
| [Empirical pilot](NMD_V4_EMPIRICAL_BENCHMARK.md) | Matched public150 data, held-out comparisons, stability, anatomy and gate ablation. Direct corrected-BOLD kernels were more anatomically plausible than the initial latent inference; empirical gates did not show a convincing predictive contribution. |
| [Circuit-aware inference and FC attribution](NMD_V4_INFERENCE_AND_FC_ATTRIBUTION.md) | Replaced independent/local inversion shortcuts with a conditional full-lag circuit-aware solve and tested six-block counterfactual FC attribution. Independent subject draws and HRF errors exposed false-positive components. |
| [Regional noise and HRF uncertainty](NMD_V4_REGIONAL_NOISE_AND_HRF_UNCERTAINTY.md) | Added training-only regional Q/R calibration, conditional samples and independent rsHRF half-scan sensitivity. Forecasting improved greatly relative to initial latent fitting; detailed kernel recovery did not uniformly improve. |

### Latest empirical checkpoint

The current experimental candidate selected by validation in the small 24-person public150 pilot is **persistent + joint_calibrated** (regional process variance updated, independently spectral-estimated observation variance fixed). It is not a new universal default. The empirical group fit shares parameters across participants; it does not estimate validated individual causal mechanisms. These are the same small, repeatedly examined splits.

| Estimator | Test six-frame whole-brain BOLD forecast MSE |
| --- | ---: |
| Initial alternating latent inference | 1.5657 |
| Joint CG (W=1) | 1.0509 |
| Calibrated Q/R | .9740 |
| Calibrated Q, fixed R | .9733 |
| Direct vascular-cleaned BOLD NMD | .9792 |
| Cleaned-BOLD AR(1) comparator | .9888 |

All forecasts here use the same cleaned BOLD targets and held-out anchors. Preprocessing/HRFs are retrospective; do not call this prospective prediction. The newer methods are essentially tied on this tiny pilot. Improved FC fit or forecast does not prove accurate latent trajectories, anatomy or mechanism attribution. The next important empirical step is independent repeat-scan reliability on HCP-YA.

## 5. First exercises (no participant data)

### Exercise A — sanity check and reproduce the lag-recovery problem

Run the tiny smoke test first (not intended to recover parameters):

```bash
python -m neurocircuit.scripts.benchmark_routing_stages \
  --out-dir public_results/student_routing_smoke \
  --scenarios baseline lag --steps 2 \
  --runs 3 --train-runs 2 --frames 48 --tr 2
```

Then reproduce the substantive comparison at seed 0, with the same data for each stage:

```bash
python -m neurocircuit.scripts.benchmark_routing_stages \
  --out-dir public_results/student_routing_lag \
  --scenarios baseline lag --steps 1000 --threads 2
```

Inspect `metrics.csv` and `paired_changes.csv` in the output directory. Plot true/estimated lag by stage, kernel error, and the unintended edge-strength change following a pure lag shift. Why is fixed-A regression a privileged comparator rather than a fair blind estimator? Why can the model have low prediction MSE and still misidentify a mechanism?

### Exercise B — the third-region wind

```bash
python -m neurocircuit.scripts.benchmark_third_region \
  --out-dir public_results/student_third_region \
  --scenarios baseline gating source additive \
  --architectures gated static --seeds 1 --steps 1000
```

How does modulation differ from simply adding a projection? Which comparisons should leave the underlying gate beta unchanged? Check output files and the generator before interpreting coefficients. An oracle has access to true neural states; human BOLD analyses do not.

### Exercise C — remove the oracle advantage

```bash
python -m neurocircuit.scripts.benchmark_gated_hemodynamics \
  --out-dir public_results/student_gated_bold \
  --modes known --estimators alternating \
  --architectures gated --seeds 1 --steps 300 \
  --scenarios baseline gating no_gate
```

Compare estimated gate strength with the generator. Repeat with `--modes regional_misspecified` and a new directory. Think about which apparent neural changes could arise from an incorrect HRF. This is a controlled toy simulation, not validation of rsHRF in humans.

### Exercise D — inspect the current results rather than rerunning every pilot

Open the aggregate CSVs committed in [results/nmd_v4_inference](results/nmd_v4_inference) and [results/nmd_v4_noise](results/nmd_v4_noise), alongside the two corresponding reports. Pick one comparison involving a lag or a measurement-only change. For FC attribution, identify the six blocks (innovation, effective strength, relative lag profile, recurrence, gate and hemodynamics). Shapley contributions sum to the model-generated FC difference, which need not equal observed FC. Inspect the independent null contrasts, not just attractive recovery examples.

## 6. Suggested first-week deliverable

A short lab note or notebook, with the commit SHA and exact run commands:

1. Draw a diagram of neural dynamics, routing, modulation, observation and inverse inference; mark where the latent states and fitted parameters come from.
2. Explain the v3.5 dense-input problem and the V4 lag-collapse problem.
3. Reproduce the lag diagnostic (one table and one figure) and explain one failure mode.
4. Explain why a third-region gate is different from both a direct anatomical edge and vascular signal.
5. List what we have actually validated and what we have not. Propose one controlled synthetic experiment that might falsify an interpretation.
6. If time allows, reproduce Exercise C or make a plot from the committed aggregate results.

No need to tune a large model yet. Reading tests, reconciling implementation with the equation, and reproducing both successful and unsuccessful controls are valuable contributions. Ask the PI before running participant-level data, initiating cluster jobs, or changing the shared architecture.

## Data and scientific safeguards

Synthetic work is enough to start. The optional public-data pilot uses compatible public150 parcel time series (Schaefer100 + Tian S3), not the full 164-region CBGTC representation. See [the empirical benchmark](NMD_V4_EMPIRICAL_BENCHMARK.md) for the exact preparation and latest experimental commands; older README commands will not automatically select modern inference. Review source dataset access terms. HCP data and approved institutional computing should be accessed only through authorized accounts and data-use procedures. Do not commit participant-level inputs/outputs, credentials, environment files or private paths. Keep generated results local.

In every explanation distinguish a software test, a synthetic recovery test, a human BOLD prediction test, a biological validation, and a clinical claim. The current branch is an actively developed research model, not a clinically validated tool.
