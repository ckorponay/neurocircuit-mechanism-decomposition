# Experimental V4: regional noise calibration and HRF reliability

Follow-up to [conditional inference and FC attribution](NMD_V4_INFERENCE_AND_FC_ATTRIBUTION.md).
No production defaults, anatomical masks, persistent routing architecture, recurrent
dynamics or third-region gate were changed. All results are small engineering
pilots. They do not establish participant-specific neural mechanisms.

## Method

For fixed HRFs and a fixed circuit, write the conditional observation and
transition residuals as Hx - y and D x, respectively. The latter includes all
sampled lagged routed and recurrent inputs, and freezes gates during each
conditional linear solve. Instead of choosing one relative weight everywhere,
use diagonal observation noise covariance R and discrete process covariance Q:

`(H^T R^-1 H + D^T Q^-1 D + epsilon I)x = H^T R^-1 y`.

This is a fixed-parameter conditional Gaussian problem (or conditional
linearization for the gated circuit), not a full posterior over neural mechanisms.
Matrix-free CG uses a common precision rescaling; perturb-and-solve draws are
rescaled accordingly. Antithetic pairs reduce Monte Carlo error of expected
squared residuals. The small positive ridge prior stabilizes weakly observed
boundary states. The precision and posterior mean equations are unit tested.

* **Spectral initialization:** approximate independent AR(1) marginal
  likelihood, fitted to training BOLD with fixed HRFs. Estimate per-region
  process and measurement variances by profiling a multitaper Whittle objective.
  Account for taper leakage; omit initial HRF transient, DC, lowest frequency
  and Nyquist. Different training runs may have different HRFs. This is
  an initialization only: independent AR innovations can include routed
  inputs and are not necessarily intrinsic circuit innovations.
* **joint_spectral:** fixed initial Q/R, posterior-sampled weighted circuit fit.
* **joint_calibrated:** update per-region Q from conditional posterior expected
  transition residuals; retain the independently estimated spectral R.
* **joint_calibrated_em:** update both Q and R from those residual moments,
  using antithetic posterior samples and geometric damping.
* **joint_calibrated_warm:** synthetic-only diagnostic that first spends 40%
  of the matched update budget on the previous joint CG method with scalar
  weight .2, then calibrates. This did not improve recovery.

These estimators do **not** use true process or measurement variance in
calibrated mode. Explicit numerical guardrails are tied to training observed
variance (Q between 1e-5 and 100 times that variance; R between 1e-5 and 2 times).
The synthetic conditional draws are not uncertainty over fitted circuit
parameters, and the approximate gated residual updates are not guaranteed EM
ascent steps. Shared/correlated innovations and temporally colored observation
noise remain unmodeled. R estimates unexplained observation variance under a
white-noise model, not a direct measure of scanner noise.

## Privileged fixed-circuit calibration diagnostic

Three independent no-gate synthetic seeds, 4 training/2 held-out runs of 192
frames, TR 1 s, heterogeneous true measurement SD by region. The exact Gaussian
reference fixes true A and C, supplies simulated HRFs and vascular signal,
and estimates Q/R by exact posterior residual moments over 20 EM iterations.
It does not see truth states or noise SDs. It isolates the noise estimation
problem; it is not comparable to learning A/C from BOLD.

| Metric | Initial spectra, true HRFs | After exact EM, true HRFs | After EM, shifted local HRFs |
|---|---:|---:|---:|
| Intrinsic/process SD RMSE | .11730 | .01505 | .03916 |
| Observation SD RMSE | .00222 | .00110 | .00144 |
| Held-out conditional nominal 90% state coverage | 93.6% | 90.9% | 86.9% |

Regional HRF shift is +1 s in receiver and -1 s in modulator. Correct-circuit
noise recovery is feasible, but HRF bias changes inferred process variance
and coverage even here. Spectral receiver Q includes routed variance; joint
conditioning matters. This diagnostic is static and privileged.

## Independently simulated subject profiles with jointly learned circuits

Same five-node gated generator and FC counterfactual framework as the previous
report. Fit each subject separately (4 training/2 held-out runs, 192 frames,
500 updates, refresh 50, max 200 CG steps per linear solve). Actual measurement
SD is unknown to calibrated methods. Seed 2 repeats the earlier independent
subjects with homogeneous .03 observation SD. Seeds 3 and 4 use heterogeneous
SDs [.015,.03,.06,.0225,.045] and also include a measurement-only manipulation
(receiver observation SD multiplied by 2.5). Scenario order is fixed in the
commands below, since independent data seeds depend on scenario position.

| Seed 2 estimator | FC-difference RMSE | Component attribution RMSE | Independent null predicted delta FC |
|---|---:|---:|---:|
| Previous adaptive, nominal SD known | .1012 | .0495 | +.0531 |
| Fixed spectral Q/R | .1044 | .0438 | +.0347 |
| Calibrated Q, fixed R | .0692 | .0309 | +.0198 |
| Calibrated Q/R | .0719 | .0318 | +.0208 |
| Warm-started calibration | .1166 | .0523 | +.0707 |
| Calibrated Q, biased regional HRFs/vascular inputs | .0701 | .0319 | -.0003 |

Seed 2 comparisons include six non-null interventions and one independent null.
The HRF-misspecified fit had conditional 90% coverage 83.7% vs 89.4%
for correct HRFs. A nearly zero net difference at the null does not guarantee
all six components are zero.

| Seeds 3 and 4, heterogeneous noise | FC-difference RMSE | Component RMSE | Kernel RMSE (allowed edges) | Process SD RMSE* | Observation SD RMSE* |
|---|---:|---:|---:|---:|---:|
| Oracle neural states, true observation SD | .02036 | .00914 | .00473 | .00976 | 0 |
| Previous adaptive, common nominal SD | .06369 | .03654 | .04524 | .13659 | .02097 |
| Calibrated Q, fixed R | .03233 | .03071 | .08523 | .08112 | .00306 |
| Calibrated Q/R | .02937 | .03002 | .08560 | .07274 | .00137 |

*Mean per-fit regional RMSE, including baselines and nulls. FC/component RMSE
pooled across 14 non-null comparisons. Estimated noise and total FC recovery
improve, but detailed lag-kernel recovery **worsens** versus the previous
adaptive fit. Neither better forecast nor better FC closure proves a more
accurate circuit. The calibrated Q/R fit achieves about 89.6% conditional
state interval coverage (conditional on point-estimated fixed HRF/circuit)
for these simulations; coverage is not an interval for the mechanism itself.

Measurement-only manipulation: true FC changes -.039 and -.037 in seeds 3
and 4. The previous common-noise method necessarily attributes zero to
measurement noise; the nominal method's total estimated FC effect can still
appear close because neural mechanisms compensate. Calibrated Q/R estimates
hemodynamic contributions -.038 and -.034, respectively, but also assigns
spurious neural contributions, especially in seed 3. Null fitted FC changes
range from +.003 to -.029 for calibrated Q/R, not a calibrated false-positive
rate. Full per-scenario results included.

## Matched 24-scan empirical pilot

Same ds000030/open-fmind public150, split 18 train/3 validation/3 test,
TR 2 s, 152 frames, same fixed rsHRF/RAPIDTIDE-cleaned BOLD, scaling, 180
updates, 3 refresh visits, .98 companion radius cap. New estimators calibrate
group parcel noise variances **only on training scans** and share them with
held-out participants. No subject-level amplitude inference is possible with
per-run standardization. Posterior samples used in M-steps, means for prediction.
All 258 conditional solves per method had actual relative residual at most
1.006e-5; 247/258, 251/258, 247/258 met the strict 1e-5 criterion for
fixed spectral, both-updated, and Q-updated respectively. Recursive CG
stopping can differ slightly from recomputed residual.

| Method | Validation 6-frame MSE | Test MSE | Test striatal MSE | Limbic shell/PutDP | Motor PutDP/CauDA | Ipsi/contra |
|---|---:|---:|---:|---:|---:|---:|
| Direct cleaned BOLD | 1.0123 | .9792 | 1.0169 | 2.39 | 3.82 | 1.061 |
| Previous alternating | 1.3967 | 1.5657 | 1.7407 | .71 | 1.07 | .923 |
| Previous joint CG W=1 | 1.0684 | 1.0509 | 1.210 | 3.13 | 3.34 | 1.040 |
| Fixed spectral Q/R | 1.00584 | .97562 | 1.06123 | 2.17 | 3.93 | 1.078 |
| Calibrated Q/R | 1.00565 | .97400 | 1.06220 | 2.09 | 4.04 | 1.078 |
| Calibrated Q, fixed R | 1.00534 | .97326 | 1.06038 | 2.18 | 4.08 | 1.079 |

All three new estimators are practically tied; validation chooses calibrated Q
with fixed R (not anatomical metrics or test MSE). Whole-brain forecast MSE
is essentially equal to direct cleaned-BOLD NMD or cleaned-BOLD AR1 (.9888),
not convincingly superior in this tiny previously examined test split.
Striatal forecast MSE is still slightly worse than cleaned-BOLD AR1 (1.0401)
and direct NMD. All new methods lose the specific OFC strongest-input
preference for both shell parcels (left Default PFC parcel and left
limbic temporal pole lead respectively); broader anatomical contrasts are
restored, not independently validated. Reconstruction MSE .595 for the chosen
candidate, vs .386 for original alternating. The stronger state regularity
trades retrospective reconstruction for prediction.

Chosen candidate's final observation/process variance ratio median .580,
10th/90th percentile .133/5.783, compared with previous common W=1.
Median R SD is .852 in standardized BOLD units. 44% of parcels hit a
spectral search-grid boundary (rho and/or ratio), an explicit model-adequacy
warning. These are **model-dependent** noise estimates, not independent
biological noise measurements. Full scan vascular cleaning/HRF calibration
remains retrospective even though latent inference sees prefix data only.

## Independent within-scan rsHRF half estimates and sensitivity

Re-estimate rsHRF canon2dd independently on each 76-frame half of every
already-cleaned scan, same TR and software settings. Batched independent
timeseries columns are only CLI efficiency. Require both halves to have
at least three detected events and finite, non-negligible kernels.
No invalid HRF replacement. Among 3,600 parcel-scan pairs:

* 3,136 (87.1%) valid, median four events per half.
* Among valid pairs, 36.2% differ in sampled peak time; 0.57% differ
  by >=4 seconds. Median absolute L1-normalized kernel difference .0885.
* Train-only valid pairs 2,327/2,700 (86.2%); peak mismatch 35.6%.

Half disagreement can reflect event detection, shorter acquisition,
nonstationarity and HRF estimation error. It is not a calibrated credible
interval or a measurement of actual neural transmission lag.

For the fixed calibrated-Q group model, take two random training donors
(seed 0) and apply plus/minus half of each donor's empirical normalized HRF
difference at each parcel to the nominal held-out kernel; use the unperturbed
kernel where donor fits are invalid and retain the nominal scenario.
This is a five-scenario sensitivity ensemble, **not a posterior distribution**.
86.3% of donor parcel pairs valid. Conditional posterior draws quantify
within-scenario latent uncertainty; between-scenario posterior means quantify
HRF perturbation sensitivity. At the 75% prefix anchor, test mean 6-frame
MSE 1.07192 nominal vs 1.07192 ensemble. Median per-ROI fraction of total
conditional+scenario variance due to these HRF perturbations ~0.063%,
mean conditional variance 1.265 vs HRF scenario variance .00255.
This small sensitivity occurs under the chosen perturbations and weakly
identified, noisy latent states with a fixed fitted circuit. It does **not**
show HRF uncertainty is negligible for fitting transmission lag or circuit
weights; synthetic biased HRFs demonstrably degrade conditional coverage.
Neither circuit parameter uncertainty nor HRF estimation uncertainty from
independent repeat sessions has been calibrated.

## Reproduction

From inner codebase directory with the full NMD environment:

```bash
python -m neurocircuit.scripts.benchmark_noise_oracle \
  --out public_results/noise_fixed_circuit.csv --seeds 3 --iterations 20

python -m neurocircuit.scripts.benchmark_fc_attribution \
  --out-dir public_results/noise_fc_seed3 --estimator joint_calibrated_em \
  --seed 3 --independent-subjects --heterogeneous-observation \
  --scenarios baseline source pathway lag gating vascular combined null measurement \
  --steps 500 --refresh 50 --map-steps 100 --dynamics-weight .2

python -m neurocircuit.scripts.benchmark_empirical \
  --runs public_data/qc24/hemo --out-dir public_results/noise_empirical \
  --architecture persistent --mode neural --estimator joint_calibrated \
  --steps 180 --map-steps 150 --max-baseline-radius .98

python -m neurocircuit.scripts.benchmark_hrf_reliability \
  --runs public_data/qc24/hemo --out-dir public_results/half_hrf --batch-runs 3

python -m neurocircuit.scripts.benchmark_hrf_sensitivity \
  --runs public_data/qc24/hemo --model-dir public_results/noise_empirical \
  --half-file public_results/half_hrf/half_hrf.npz \
  --out-dir public_results/hrf_sensitivity --donors 2 --draws 2 --steps 300
```

Use consistent exact run paths for the sensitivity audit. For synthetic seed 2
omit --heterogeneous-observation and the final measurement scenario;
optionally --hemodynamics regional_misspecified. Seed 4 repeats heterogeneous
settings. Output directories must not exist. Aggregate results without raw
participant traces or identifiers are in [results/nmd_v4_noise](results/nmd_v4_noise).

## Next checkpoint

The next priority is **independent repeat-session validation**: estimate
noise/HRF reliability across HCP-YA's multiple acquisitions, and explicitly
test whether a subject's persistent parameters predict a different acquisition.
Use a larger train/validation/test cohort on a common atlas and preregister
mechanism metrics and noise calibration without looking at test anatomy.
Extend synthetic comparisons to longer acquisitions, different TR, a
multi-region innovation covariance and independently varied HRF shape,
including subject-level parameter uncertainty and hierarchical/shared priors.
Require both stable pathways and FC attribution with calibrated uncertainty;
do not select estimators on MSE alone. No validated participant-level causal
mechanism estimator for UKB, HCP-PDC or CAN-BIND1 yet.
