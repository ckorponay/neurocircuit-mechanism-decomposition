# Matched circuit ablation for exploratory HCP-YA

The initial spectral-HRF baseline is approximately tied with the full neural
model on the four-subject pilot. This control asks whether learning explicit
cross-regional dynamics adds predictive value **when both systems use the same
NMD inference and optimizer**, rather than comparing different estimators.

Two static persistent neural conditions are supported:

- `anatomical` (unchanged default): full anatomical persistent lag routing,
  signed recurrent coupling, and low-rank cortical background.
- `independent`: empty routing and off-diagonal dynamics masks, with both
  low-rank cortical factors frozen at exactly zero (necessary because this block
  bypasses the dynamics mask). Only local recurrence remains. The same HRFs,
  clock, latent posterior solver, regional train-only spectral initialization,
  Q update rule, optimizer, number of optimization steps, seeds, data windows,
  and source-to-target forecast protocol apply. Parameter tensor shapes and the
  initialization RNG sequence are preserved; the effective parameters are fewer.
  The checkpoint records the condition and the repeat evaluator verifies that
  the independent model has no cross-region dynamics before evaluating it.
  Old checkpoints are treated as anatomical. Both models can be fit afresh.

First audit the previously trained checkpoint without loading its participants'
timeseries or test outcomes:

```bash
"$PROJECT/.venv/bin/python" -m neurocircuit.scripts.audit_hcpya_initialization \
  --checkpoint "$PROJECT/results/tom_smoke_qc_neural_block_400/group/model.pt"
```

The relative L2 change is against the same initialized *effective* routing
kernel or recurrent matrix, not the raw off-mask parameters. A zero reference
norm has undefined relative change. This does not establish anatomical
validity or distinguish learning from a global change of scale.

For the next matched comparison, use the original demonstrably QC-passing
smoke manifest, the already specified default 180 group steps, fixed 4
adaptation steps (group predictions are the primary endpoint), 400 frames,
and the temporal block solver. No architecture selection based on these
previously viewed test forecasts:

```bash
for C in anatomical independent; do
  bash scripts/slurm_hcpya_fit.sh "$PROJECT" \
    "$PROJECT/tom_pilot_v2/smoke_qc.tsv" \
    "$PROJECT/results/tom_control180_${C}" neural 180 4 20 400 \
    "$PROJECT/prepared_tom" temporal_block "$C" || break
done
```

If a strict solver convergence check fails, do not silently skip the fit.
Diagnose the error before increasing the budget for both arms. Group parameters
are fit only on train subjects; the original small pilot's held-out subjects
are already viewed, and HCP family splits need to be implemented before
confirmatory analysis. This ablation asks whether the *presence* of
cross-region dynamics contributes to this forecast endpoint: it does not
establish that the specific anatomical pattern is correct, nor does it
validate pathway lags or separate biological input gain from efficacy.
Degree-matched shuffled anatomy, stronger statistical BOLD comparators,
forecast horizons beyond the HRF memory, and independent family-aware
validation remain important. Keep participant-level results on the cluster.

### Strict residual replacement after numerical stopping failures

The temporal block solver now recomputes the true normal-equation residual
whenever recursive CG claims convergence. If the true residual exceeds
the original tolerance, it restarts the conjugate search from that residual
using the remaining iteration budget. This corrects premature stopping from
finite-precision residual drift. The objective, uncertainty draws,
preconditioner, tolerance and total iteration cap are unchanged.
The diagnostic history records `residual_restarts`. A solve that cannot
reach tolerance within the original budget still fails closed. Restart the
interrupted fit in a fresh results directory; there is no incomplete
checkpoint to resume from the failed group run. Do not delete prior results.
