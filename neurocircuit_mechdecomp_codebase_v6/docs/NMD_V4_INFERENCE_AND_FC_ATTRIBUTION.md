# Experimental V4: neural-state inference and between-profile FC attribution

**Status:** experimental research code; no production training or inference
defaults changed. The persistent lag kernel, signed recurrent dynamics, and
third-region gate all remain available. The earlier empirical observations
are in [NMD_V4_EMPIRICAL_BENCHMARK.md](NMD_V4_EMPIRICAL_BENCHMARK.md).

## Inverse problem

The earlier alternating estimator starts from BOLD and takes a finite number
of Adam steps with a fixed HRF and then a fixed routed drive. We tested:

* **Ridge:** independent exact regularized HRF inversion on each parcel;
  squared first-difference and small positive ridge penalties. The causal
  HRF design is non-circular, with no past samples before the first frame.
* **Joint CG:** solve the full static persistent lag transition residual
  and observation residual together. With y' denoting BOLD minus the fixed
  systemic term, H the local HRF convolution, and D the learned full linear
  lagged recurrent residual operator, solve
  `(H^T H + D^T W D + epsilon I)x = H^T y'`.
  W is a scalar or diagonal per-receiver precision weight, with the
  mean-square normalization accounted for. At fixed static circuit
  parameters this is the conditional Gaussian posterior mean/MAP for the
  specified penalties. We use preconditioned conjugate gradients, report the
  actual normal-equation residual, and include an adjoint test against the
  actual model's routed transition prediction. For gated models the
  per-time pathway gates are frozen during each solve and updated in the
  outer iteration. This is a conditional linearization, not an exact
  posterior for the nonlinear gated model.
* **Joint posterior:** conditional perturb-and-solve draws with known
  observation noise SD, using two draws per synthetic M-step refresh.
  The resulting Gaussian covariance applies only conditional on the
  frozen model and supplied HRF; it is not a calibrated posterior over
  circuit parameters or HRF uncertainty.
* **Joint adaptive:** experimental approximate EM-style variant in the
  five-node synthetic fitter. Start at a common diagonal process variance;
  estimate per-region process variance from sampled training transition
  residuals (geometric damping, variance floors/caps); weight the next E
  step by observation variance / process variance, and weight the M-step
  transition residuals similarly. Known observation noise SD is privileged
  simulation information, but neural states and true process variances are
  not provided. This is not a full marginal-likelihood estimator, and no
  guarantee of monotonic likelihood or recovery is provided. Update
  uncertainty in the gated case remains conditional on frozen gate values.

Independent ridge also exposes conditional variance when a noise SD is
supplied. None of these procedures estimates HRF or measurement noise
uncertainty from the empirical scans by default.

## Empirical check: same 24 public150 resting scans

Same ds000030/open-fmind pilot, 18 train / 3 validation / 3 test,
TR 2 s, 152 frames, same per-run scaling, motion/vascular correction,
fixed rsHRF, training seed and participant split, positive persistent
kernel, 180 training updates and .98 zero-context radius cap.
Neural methods predict **the same cleaned BOLD** as the BOLD-domain
comparator. Validation and test each consist of only three participants.
Three 6-frame conditional forecasts per run; preprocessing and HRFs are
retrospectively calibrated on the full scan, so this is not strictly
prospective forecasting. All 114 CG solves per joint weight converged
to relative residual <= 1e-5 in the pilot.

| Method | Validation prefix MSE | Test prefix MSE | Test striatal prefix MSE | Limbic shell/PutDP | Motor PutDP/CauDA | Ipsi/contra |
|---|---:|---:|---:|---:|---:|---:|
| Cleaned BOLD, direct | 1.012 | .979 | 1.017 | 2.39 | 3.82 | 1.061 |
| Previous alternating latent, W=.02 | 1.397 | 1.566 | 1.741 | .71 | 1.07 | .923 |
| Ridge .01 | 3.012 | 3.782 | 4.210 | .64 | 1.68 | .931 |
| Ridge .1 | 1.809 | 2.008 | 2.469 | 1.74 | 1.44 | .918 |
| Ridge .5 | 1.353 | 1.432 | 1.761 | 5.28 | 7.45 | 1.068 |
| Ridge 1 | 1.263 | 1.326 | 1.619 | 9.97 | 26.77 | 1.177 |
| Ridge 2 | 1.212 | 1.261 | 1.516 | 20.30 | 91.35 | 1.285 |
| Joint CG W=.02 | 1.460 | 1.728 | 1.845 | .56 | 1.37 | .938 |
| Joint CG W=.2 | 1.162 | 1.194 | 1.421 | 1.44 | 1.25 | .916 |
| Joint CG W=.5 | 1.093 | 1.087 | 1.275 | 2.45 | 2.14 | .975 |
| Joint CG W=1 | 1.068 | 1.051 | 1.210 | 3.13 | 3.34 | 1.040 |

The AR(1) comparison on cleaned BOLD gives .989 and 1.040 test MSE
whole-brain and striatal. The strongest joint penalty tested improves
both plausible edge-mass contrasts and prediction relative to the old
inference procedure, but still loses to direct cleaned BOLD NMD and AR(1).
It restores an OFC top cortical input to both shell parcels (the same
left OFC parcel, not proof of hemisphere-specific OFC connectivity).
Its retrospective BOLD reconstruction MSE is worse (.571 vs .386)
and inferred mean lag-1 autocorrelation is substantially elevated (.896),
consistent with stronger smoothing. Ridge 2 inflates anatomical ratios
partly through tiny denominators: an anatomically plausible ratio alone
is not a criterion for selecting an inverse. Absolute group edge means
are included in the results CSV. Group edge mass is not independently
measured anatomical connectivity.

These are an exploratory regularization ladder on the **same** tiny
validation/test split, not an independent confirmatory replication or a
claim that W=1 generalizes. Test results for the original comparison were
known before this follow-up; the strongest joint candidate also had the
lowest validation MSE among evaluated neural candidates. No production
default selected. The synthetic adaptive posterior estimator has not
been calibrated on these 24 empirical scans.

## FC attribution: the subject A versus subject B question

The synthetic five-node world includes a source, other input, receiver,
third-region modulator, and recurrent interaction. Fit each subject
separately without z-scoring regional signal amplitude. For each fitted
profile, export persistent kernel, signed continuous A, beta, and diagonal
innovation SD estimated from training transition residuals. Forward-simulate
a common-random-number reference ensemble (8 runs of 768 frames).
Then use every one of 2^6 counterfactual combinations of:

1. Source/process innovation SDs (diagonal only in this benchmark).
2. Effective persistent pathway strength, sum of coefficients across lags.
3. Conditional normalized lag distribution, separate from mass.
4. Recurrent continuous dynamics.
5. Third-region gate coefficients (the nominated wind/throw modulation).
6. Hemodynamic observation parameters, including HRF, vascular delay and
   amplitude, and observation noise.

For each coalition, substitute the chosen blocks from subject B into the
profile from subject A and compute the same zero-lag Pearson BOLD FC.
Exact Shapley values average the marginal changes across all block orders;
they sum to the **model-generated** FC difference, not necessarily the
observed finite-scan difference. Report both. Interactions are shared
among their involved blocks by Shapley. The lag profile of a zero-mass
edge is undefined; when only one endpoint has mass, borrow the other
endpoint's nonzero conditional lag profile so appearance/disappearance
is not spuriously attributed to lag. Receiver dysfunction that scales
every incoming edge and pathway dysfunction that scales one are different
patterns inside the effective strength block: absolute receiver gain vs
absolute synaptic efficacy remain scale-aliased. Innovation covariance,
HRF gains, and additional independent modulators require validation beyond
this toy world. A static companion stability check rejects unstable
counterfactuals; it does not certify global gated stability.

### Paired simulations (two seeds)

Each synthetic subject profile fitted using 4 runs of 192 frames at TR=1 s,
2 held-out runs, 500 optimization steps, refresh 50, up to 200 CG steps
(or 100+100 old MAP steps); the fitter receives exact simulated hemodynamics
and observation noise SD in known-BOLD mode, not neural states. Baseline
and condition share stochastic draws in this initial controlled test.
Six intervention types: source, pathway, receiver, lag, gate, vascular.
Null is exactly identical data for deterministic paired fits and is an
implementation control, **not** an independent-subject false-positive test.

| Estimator | FC difference RMSE | Mechanism Shapley RMSE (all six blocks) | Largest absolute contribution correct (12 comparisons) |
|---|---:|---:|---:|
| Oracle neural states | .0064 | .0038 | 11 |
| Previous alternating | .0814 | .0318 | 11 |
| Independent ridge .1 | .0880 | .0361 | 11 |
| Independent ridge .5 | .0821 | .0370 | 10 |
| Joint CG W=.02 | .0803 | .0314 | 11 |
| Joint CG W=.2 | .0854 | .0428 | 11 |
| Conditional posterior W=.02 | .0813 | .0611 | 5 |
| Conditional posterior W=.2 | .0774 | .0326 | 11 |
| Adaptive conditional posterior, initial W=.2 | .0505 | .0201 | 10 |

Adaptive process-variance weighting reduced FC-difference RMSE by ~38%
and component RMSE by ~37% vs the original alternating baseline. This
improvement is not equivalent to reliable identification of the gate.
Its chosen FC contribution is very small in this example, especially
seed 1. Dominant-block accuracy is unstable near zero effect, and neither
the model nor a single selected FC edge needs to identify a mechanism
whose FC effects cancel. Example seed 0: ground-truth lag intervention
FC change -.268; old fit -.118; adaptive fit -.222. Oracle -.270.

### Independent-subject stress test

Second data draw per subject, seed 2, one compound intervention and an
independent-data null. Regional misspecification uses +1 sample HRF delay
for receiver and -1 sample for modulator, perturbing the vascular timing
and amplitude too. This evaluates biological inference robustness rather
than merely optimizer repeatability. Only one seed, so null effects
are examples rather than calibrated false-positive rates.

| Estimator | Non-null FC difference RMSE (6 comparisons) | Component RMSE | Combined fitted delta FC (true -.262) | Null fitted delta FC (true 0) |
|---|---:|---:|---:|---:|
| Oracle | .0640 | .0174 | -.201 | +.038 |
| Alternating W=.2, known HRFs | .1000 | .0350 | -.204 | +.003 |
| Joint CG W=.2, known HRFs | .0997 | .0351 | -.203 | +.004 |
| Joint CG W=.2, biased HRFs | .0795 | .0458 | -.313 | -.079 |
| Adaptive posterior, known HRFs | .1012 | .0495 | -.215 | +.053 |
| Adaptive posterior, biased HRFs | .1120 | .0656 | -.248 | +.061 |

The compound ground truth's six block contributions are innovation -.003,
strength -.044, lag -.163, recurrent approximately zero, gate +.002,
hemodynamics -.054. The known-HRF joint CG estimate is -.041, -.043,
-.084, +.014, -.001, -.047 respectively. The adaptive estimator recovers
more of the lag contribution (-.139) but spuriously attributes +.093 to
recurrence. Its paired advantage therefore did not transfer to this
independent-data comparison. The biased-HRF joint CG fit has lower overall
FC difference RMSE in this small example but worse component attribution
and spurious null FC, underscoring why prediction or fitting FC alone is
not evidence of mechanism recovery.

## Reproduce

From the inner codebase directory, use the same prepared public150 inputs
as the earlier empirical benchmark. Example for the best-validation
neural candidate tested in the exploratory pilot:

```bash
python -m neurocircuit.scripts.benchmark_empirical \
  --runs public_data/qc24/hemo --out-dir public_results/joint_cg_w1 \
  --architecture persistent --mode neural --estimator joint_cg \
  --dynamics-weight 1 --steps 180 --map-steps 100 --max-baseline-radius .98
```

Repeat joint weights .02, .2, .5 or independent ridge with
`--estimator ridge --regularization .01` (or .1, .5, 1, 2).
No participant-specific mechanism attribution is implied by the above
group-model runs.

```bash
python -m neurocircuit.scripts.benchmark_fc_attribution \
  --out-dir public_results/fc_adaptive_seed0 --estimator joint_adaptive \
  --seed 0 --steps 500 --refresh 50 --map-steps 100 --dynamics-weight .2

python -m neurocircuit.scripts.benchmark_fc_attribution \
  --out-dir public_results/fc_independent_adaptive \
  --estimator joint_adaptive --seed 2 --independent-subjects \
  --scenarios baseline source pathway lag gating vascular combined null \
  --steps 500 --refresh 50 --map-steps 100 --dynamics-weight .2
```

Repeat the independent run with `--hemodynamics regional_misspecified`
and a distinct output directory. Other methods are `oracle`,
`alternating`, `ridge`, `joint_cg`, and `joint_posterior`.
Use the same seeds/scenarios. Outputs: `metrics.csv`,
`attribution.csv`, independently generated coalition FC arrays and fitted
synthetic profiles. Aggregate without empirical subject identifiers
via `python -m neurocircuit.scripts.summarize_deconvolution --empirical
<output directories> --fc <output directories> --out-dir <summary directory>`.

Aggregate results for the pilot are committed in
[empirical_inference.csv](results/nmd_v4_inference/empirical_inference.csv)
and [synthetic_fc_attribution.csv](results/nmd_v4_inference/synthetic_fc_attribution.csv).

## Next scientific checkpoint

1. Calibrate per-region observation/process noise and HRF uncertainty on
   training data, including onset and terminal state uncertainty; the
   pilot used fixed HRFs, zero prehistory, and fixed empirical penalties.
2. Repeat on independent scans/participants, multiple synthetic independent
   seeds, longer acquisitions, varying TR, and independently perturbed
   neural and hemodynamic parameters. Quantify independent null and
   test-retest error, gate identifiability and contribution uncertainty.
3. Only after passing independent recovery, prediction and reproducibility,
   implement full-atlas subject-level FC attribution with a shared normative
   scale, correlated innovation model (including shared inputs), relative
   and absolute BOLD/HRF gain conventions, held-out FC closure, and robust
   uncertainty across subject fits, not just conditional latent samples.
   That is the appropriate next step for UKB RAP / HCP-PDC / CAN-BIND1;
   do not yet interpret empirical subject differences as validated causal
   contributions from QB, receiver, pairing, wind or vascular mechanisms.

Follow-up: [Regional noise calibration and HRF reliability](NMD_V4_REGIONAL_NOISE_AND_HRF_UNCERTAINTY.md)
estimates diagonal observation/process variances from training BOLD, tests
unknown heterogeneous noise in independent synthetic subjects, and evaluates
rsHRF split-half disagreement plus conditional sensitivity on the same empirical pilot.
