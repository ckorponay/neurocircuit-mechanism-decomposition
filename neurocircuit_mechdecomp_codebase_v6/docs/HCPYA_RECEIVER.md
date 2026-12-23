# Exploratory striatal receiver gain in the HCP-YA repeat benchmark

The original anatomical and independent group fits and unrestricted individual
adaptation are unchanged. Add `--receiver-penalty 0.15` to the anatomical
neural **repeat** command to fit a second-stage gain for each of 20 striatal
targets. The receiver-only forecast applies these gains to a copy of the group
circuit, leaving A, the kernel lag shapes, other connections and noise model
fixed. All arms use the same transferred HRFs and target prefixes. A failed
companion radius check stops the comparison rather than rescaling all pathways.
The receiver estimates are conditional on the unrestricted individualized fit.

## What the gain means

For each source session separately, use the raw sum over lag anchors of
the persistent coefficients. The reference is the training group kernel.
Normalized incoming fractions would erase a proportional target effect.
Work in log ratios of session to reference mass. Remove the median change
for each source across its supported striatal targets (at least three).
This sets the scale, so a global change is absorbed by source offsets.
A source offset describes outgoing weights, not source firing rate.

For each target, estimate log gain g by minimizing the mean over represented
input families of their mean absolute deviations from g, plus lambda times
abs(g). This is a weighted median with an extra observation at zero. Lambda
0.15 is a provisional shrinkage choice. The edge-specific residual equals
log ratio minus source offset minus g. Exponentiating gives multiplicative
factors. A gain of 0.8 means 20% lower effective input relative to the
reference after source centering. A group or session mass at or below 1e-8
is excluded from log estimation. Review these exclusions since complete
edge losses can be informative. Fewer than three represented families makes
a target undefined. Such targets retain group values in the forecast.

Each of cortex, thalamus, amygdala and hippocampus receives equal total
weight despite different parcel counts. These are broad source classes.
The core graph permits every such source to reach every striatal target.
It does not verify parcel-specific projections, white matter routes, or
independence of inputs. No inference of postsynaptic dysfunction follows
from the factorization alone. Local terminal effects, hemodynamic error,
shared anatomy or correlated estimation error could mimic gain. Neither the
recurrent matrix nor pallidal and midbrain inputs enter this decomposition.

## Tests and outputs

* Compare striatum_receiver_mse with striatum_group_mse and
  striatum_individual_mse in repeat/forecast.csv and the aggregate summary.
  The separate HRF control uses the group training spectra.
* repeat/receiver_transfer.csv asks whether gain computed with one source
  family omitted predicts that family's median source-adjusted change on
  the other day. At least two remaining families must be represented.
  Compare receiver_mae to neutral_mae (lower is better, log units). This
  withholds a family only during decomposition. The upstream session models
  use all regions. Both directions are averaged within subject, then subjects
  within split. target_pairs counts evaluated target-direction pairs.
* repeat/reliability.csv includes receiver_log_gain ICC and identification.
  Inspect retained counts and undefined estimates. Three subjects per split
  is only a feasibility check. Splits group by subject, not HCP family.
* Participant files ending in _receiver.npz contain log factors, family
  medians, omitted-family estimates, counts and zero/small edge flags.
  receiver_index.npz records axes, zero-based ROI indices and reference mass.
  Keep manifests, logs, checkpoints and individual outputs on the cluster.

## Specific TomMethod pilot

From the inner code directory after checking that both preparation arrays
have finished, run `bash scripts/launch_hcpya_receiver.sh /data/ckorponay/NMD_HCPYA`.
This launcher is specific to the reported missing indices in the 24-person
and six-reserve draws. It requires that exact missing pattern, keeps the first
four complete reserves in file order and validates prepared records before
submitting two jobs. Missing reserve outputs are exclusions for this pilot,
not diagnosed failures. Record their cause separately. Each launch uses
a new directory and submits new jobs. No scans are reprocessed.

Both arms use 108 group updates (1.5 passes over 72 training runs), four
individual updates, 400 frames and temporal block inference. This matches
the average visits per training run in the short smoke fit, not its absolute
number of optimizer steps. It is an exploratory setting, not a validated
stopping rule. The 24 participants split 18/3/3. Do not use the test split
to select hyperparameters. Each arm writes summary.json. The anatomical arm
also writes hrf_control/summary.csv. Only share aggregate reports.
