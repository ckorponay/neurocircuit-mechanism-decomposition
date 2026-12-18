# Experimental empirical V4 benchmark (public150)

This benchmark asks whether the synthetic persistent-kernel and third-region
results transfer to real resting-state fMRI. No human ground-truth neural
trajectories, causal pathway strengths or actual synaptic modulation are
available. No production architecture defaults are changed by these tools.

## Data and evaluation

Use the portable public150 atlas (Schaefer100 + Tian S3). It includes
thalamus, amygdala, hippocampus, anterior/posterior globus pallidus and
20 striatal parcels; there is no VTA, SNc, STN or GPe/GPi separation.
It is not the full 164-region CBGTC atlas. No claim about dopamine is
possible from the nominated triplets.

The earlier empirical reference consists of three ds000030 resting-state
participants (152 frames/2-second TR, 1 train/1 validation/1 test; two
have roughly 18% of frames exceeding FD 0.5 mm). A separate 24-person
motion-screened sample is obtained deterministically using the first
24 distinct participants with no more than 5% of frames exceeding
FD 0.5 mm, and 24-regressor motion regression. Dataset revision:
`6511aad6165b1f12520e6facad49be808ad8fb1f` of
[huggingface.co/datasets/cbarbano/open-fmind](https://huggingface.co/datasets/cbarbano/open-fmind).
Split seed 0 gives 18 train/3 validation/3 test. One of the three reference
participants is included in the larger sample; these are not independent
replications. Median mean FD was .121 mm; all 24 parcel RAPIDTIDE/rsHRF
preparations completed, with 13 of 3,600 invalid vascular fits (retained
as flagged parcels) and at least three rsHRF events in every parcel.
Median within-run valid-fit RAPIDTIDE R2 was .279.
Use the same selected participants and seed for each
architecture. This is a small engineering pilot, not a powered study.

In BOLD mode, NMD predicts the next standardized observed frame from
its available observed history. In neural mode, NMD estimates a latent
trajectory from parcel RAPIDTIDE-cleaned BOLD and matched rsHRF kernels.
It does not double-subtract the systemic component. Retrospective
trajectory transition MSE is measured on model-inferred neural states,
not independent neural truth. The group fit uses common circuit parameters,
not participant-specific mechanism estimates. Per-run standardization also
removes absolute regional BOLD scale, so it does not validate between-person
source-output or biological-gain changes. Lower inferred-state MSE can reflect
smoother/easier-to-predict states. Report BOLD reconstruction as well.

The additional six-frame (12-second) conditional forecast uses three
anchors per held-out scan, prefix-only normalization and prefix-only
trajectory inference before predicting the next six frames without
feeding future observation values into the state estimator. Entire-run
motion regression/vascular correction and HRF estimates remain
retrospectively calibrated; this is not a prospective forecasting claim.
Include diagonal BOLD AR(1) and persistence trained/defined without
held-out parameter fitting. The separate masked ridge VAR(4) fits all
participants in the training split and chooses its regularization strength
on validation one-step MSE. Each method sees the same histories and
participant splits. The ridge VAR is a stronger predictive comparator, not
a mechanistic decomposition.

The gated architecture nominates 36 exploratory modulation triplets
involving candidate amygdala/hippocampal modulation of OFC-to-accumbens
pathways and thalamic modulation of sensorimotor-to-putamen pathways.
All are same-hemisphere triples, not established third-region anatomical
or neurotransmitter effects. All betas start at zero. The benchmark
reports fixed-state gate ablation (beta=0; no latent refit) alongside
the held-out prediction metrics. A separate gate learning rate can
be specified because unitless beta and small per-edge kernel masses
have different scales. Gate coefficients and their trajectories are
exported, not interpreted as validated neurobiology.

## Closed-loop stability diagnostic

Diagonal dominance of continuous A does **not** ensure stability once
persistent routed drive is fed back into the state equation. For a
static persistent kernel C at lag l, sampled F0 = Ad + Bd C0^T and
Fl = Bd Cl^T for l>0. The spectral radius of the associated companion
matrix must be less than one for a stable linear homogeneous recurrence.

The benchmark exports this baseline (zero gate context) spectral radius.
Optional `--max-baseline-radius .98` periodically checks the radius
and scales the effective kernel mass downward only if needed, retaining
a directly verified feasible scale. The bisection procedure does not
assume that spectral radius is monotonic under arbitrary signed A. It
does not prove global nonlinear or time-varying gate stability, guarantee
stability between checks, or identify biological transmission strength.
The projection is an experimental benchmark option, not a default
production change. Its potential distortions of pathway mass should be
checked in synthetic recovery experiments before adoption.

## Commands

From the inner codebase directory, in a full NMD environment:

```bash
python -m neurocircuit.scripts.prepare_public openfmind \
  --dataset ds000030 --revision 6511aad6165b1f12520e6facad49be808ad8fb1f \
  --out-dir public_data/qc24/rest --max-runs 24 --confounds \
  --motion-regress --max-fd-fraction 0.05

python -m neurocircuit.scripts.prepare_parcel_hemodynamics \
  --runs public_data/qc24/rest --out-dir public_data/qc24/hemo \
  --rshrf --nprocs 1 --null-reps 1000 --passes 3

python -m neurocircuit.scripts.benchmark_empirical \
  --runs public_data/qc24/rest --out-dir public_results/qc24_persistent_bold \
  --architecture persistent --mode bold --steps 180 --lr .0001

python -m neurocircuit.scripts.benchmark_empirical_ridge \
  --runs public_data/qc24/rest --out-dir public_results/qc24_ridge_bold

python -m neurocircuit.scripts.benchmark_empirical \
  --runs public_data/qc24/hemo --out-dir public_results/qc24_gated_neural \
  --architecture gated --mode neural --steps 180 --map-steps 50 \
  --refresh-visits 3 --lr .0001 --gate-lr .003 --max-baseline-radius .98
```

Set `--architecture persistent` and omit `--gate-lr` for the static
persistent comparator. The v3.5 and v4 comparators use the same
preprocessing, training/holdout splits, learning rate and common history
burn-in; they are computationally slower. They do not use the persistent
projection. A neural model can use the optional coupled MAP estimator,
but alternating is the current experimental default. Do not compare
different run counts/subject splits without explicitly disclosing this.

## Initial aggregate empirical results

The first 24-person BOLD-domain fits (180 model updates; same .0001
learning rate including gate beta) give the following mean held-out
MSE across three test participants.

| Model | Whole-brain one step | Striatal one step | Whole-brain six-step prefix | Striatal six-step prefix |
|---|---:|---:|---:|---:|
| Diagonal AR1 | .8040 | .9030 | 1.0309 | .9639 |
| Masked ridge VAR4 | .7786 | .8499 | 1.0398 | .9375 |
| Persistent | .7841 | .8576 | 1.0225 | .9539 |
| Persistent + gate | .7841 | .8576 | 1.0225 | .9539 |

This is a modest (~2.5% whole-brain/~5.0% striatal) improvement over
diagonal AR1 and slightly worse than ridge VAR for one-step prediction
(about 0.7% larger whole-brain MSE). Ridge was normalized using identical
sample standard deviations and validation-selected alpha=1.
The persistent model has a baseline radius .687. At six steps the results
do not establish an advantage across validation and test: the validation
mean forecast MSE was 1.172 vs AR1 1.162. The shared learning rate yielded
very small betas; there is no meaningful evidence yet for dynamic gates.

The static persistent kernel shows some anatomically sensible selectivity
without enforcing cortical network matching or hemispheric preference:
the mean ipsilateral cortical-to-striatal edge mass is 1.149 times the
contralateral mean. OFC is the largest cortical input to the left and right
accumbens shell. Mean limbic edge mass to shell is .01258, compared to
.00222 to dorsoposterior putamen; mean somatomotor mass is .00226 to
dorsoposterior putamen and .000254 to dorsoanterior caudate. However,
default-network input to dorsoposterior putamen (.00430 per edge) exceeds
somatomotor input (.00226). The kernel is not a canonical anatomical
tract map. Across cortical-striatal edges 64.9% of learned mass is at
the zero-lag bin, 14.1% at 2 s, 1.8% at 4 s, and 19.2% at 6 s. Boundary
mass and overlap of recurrent A and zero-lag routing are further
interpretability concerns. These BOLD-domain delays should not be read
as axonal conduction time.

On the original three-participant neural reference (one training run,
120 updates, same .0001 base learning rate), the unconstrained
persistent kernel yielded an unstable baseline companion radius 1.161
despite stable A. Periodic projection to .98 reduced the radius to .980
and improved test six-frame BOLD forecast MSE from 1.892 to 1.753;
the diagonal AR1 comparator remained better (1.237). Test BOLD
reconstruction MSE was .474 in both fits. A higher separate gate learning
rate (.003) produced mean absolute beta .341, but zeroing the gates
changed held-out target transition MSE by less than .001%. Strong
coefficients alone do not establish functional modulation. This is an
important negative empirical result.

All four neural architectures were also fitted to the original three
participants for a common 120-update comparison, common burn-in and
identical observation inputs. The older v3.5 and V4 models produced
test BOLD reconstruction MSE .4732 and .4732, and prefix forecast MSE
1.654 and 1.645 respectively. The projected persistent fit's prefix
MSE 1.753 is not an empirical predictive advance over V4 even though
persistent kernels recovered known mechanisms far better in synthetic
experiments. Individual neural state MSE is not directly comparable to
measured neural prediction and must not be treated as evidence of recovery.

## Matched 24-participant hemodynamic control

All 24 runs completed parcel RAPIDTIDE and rsHRF. The median number of
detected rsHRF events per parcel was eight (minimum 3), so the local HRF
estimates should not be treated as known ground truth. Compare the
following three stages using exactly the same scans/splits, 180 updates,
baseline radius cap .98 for the cleaned observations, and a .003 gate
learning rate in the gated latent experiment.

| Model/observation | Test whole-brain one-step MSE (observed BOLD only) | Test whole-brain six-frame prefix MSE | Test striatal six-frame prefix MSE |
|---|---:|---:|---:|
| Motion-regressed BOLD persistent | .7841 | 1.0225 | .9539 |
| Motion-regressed BOLD AR1 | .8040 | 1.0309 | .9639 |
| RAPIDTIDE-cleaned BOLD persistent (no HRF inversion) | .8887 | .9792 | 1.0169 |
| RAPIDTIDE-cleaned BOLD AR1 | .9033 | .9888 | 1.0401 |
| HRF/latent persistent (evaluated in cleaned BOLD units) | not comparable | 1.5657 | 1.7407 |
| HRF/latent gated (evaluated in cleaned BOLD units) | not comparable | 1.5657 | 1.7409 |

Raw and vascular-cleaned BOLD scores use different signals/normalizations,
so compare each with its own comparator. The six-frame cleaned BOLD AR1
and both latent-model forecasts are scored on identical cleaned BOLD
targets, at identical held-out anchors with prefix normalization.
The latent model's retrospective reconstruction MSE is .3864; its
forecast error is nonetheless 58.3% larger than the cleaned BOLD AR1.
The expanded latent fit learned a baseline radius .934, with no actual
projection needed, so this is not simply a closed-loop instability issue.
Striatal forecast error was 67.4% larger than cleaned BOLD AR1.
These errors do not measure latent neural accuracy.

The 36 candidate gates were learned with beta learning rate .003
versus .0001 for base pathway/dynamics parameters. Their mean absolute
coefficient was .124 (max .387). Gate ablation on fixed inferred test
states gave mean target transition MSE 2.440535 with vs 2.440494 without
gates. The gated and static forecasts were virtually identical.
Neither learned beta nor the gate's computed temporal variability
establishes empirical modulation with these data and candidate choices.

The anatomy comparison across matched processing stages is particularly
diagnostic:

| Persistent kernel contrast | Motion-regressed BOLD | RAPIDTIDE-cleaned BOLD | HRF/latent |
|---|---:|---:|---:|
| Mean ipsilateral/contralateral cortical-striatal edge mass | 1.149 | 1.061 | .923 |
| Mean limbic accumbens shell / dorsoposterior putamen edge mass | 5.67 | 2.39 | .71 |
| Mean motor dorsoposterior putamen / dorsoanterior caudate edge mass | 8.9 | 3.8 | 1.07 |
| OFC strongest cortical input to both accumbens shell parcels | yes | yes | no |
| Corticostriatal mass at sampled 0/2/4/6-second lags | 65/14/2/19% | 3/38/40/19% | 11/30/33/26% |

Thus parcel RAPIDTIDE correction changes the patterns but does not
eliminate the OFC-to-shell selectivity; this preference and the
ipsilateral advantage disappear in the current latent fit. The
comparison isolates an issue associated with the latent-inference /
HRF-observation stage rather than proving any specific HRF estimation
method is at fault. The different observation model, inference
objective, latent scaling, and optimization can all contribute.
The current method should not be deployed to infer clinical neural
mechanisms before better uncertainty-aware hemodynamic inference,
held-out prediction and anatomical reproducibility are demonstrated.

The cleaned-BOLD control is reproduced with
`--runs public_data/qc24/hemo --mode bold --architecture persistent
--steps 180 --lr .0001 --max-baseline-radius .98`, using a new output
directory. It is still a BOLD-domain analysis, not neural deconvolution.

Follow-up: [Inference and FC attribution benchmark](NMD_V4_INFERENCE_AND_FC_ATTRIBUTION.md)
compares independent and full-lag conditional inverses, regularization,
and synthetic between-subject counterfactual FC attribution.
