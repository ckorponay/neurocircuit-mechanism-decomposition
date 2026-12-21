# HRF-aware regional forecasting control

The legacy four-subject HCP-YA pilot shows better conditional BOLD forecast
accuracy for the solver-corrected neural NMD than for direct-BOLD NMD, but
forecasts alone do not establish that learned pathway interactions add value.
The 80-step adaptation pilot also does not establish stable subject-specific
mechanisms. Do not tune the scientific model on these already viewed subjects.

The control uses independent parcelwise stationary latent AR(1) dynamics with
additive innovation noise, a causal regional HRF and additive measurement noise.
Each parcel has a separately estimated AR coefficient and Q/R from the **initial
train-only spectral calibration** embedded in the neural group checkpoint.
No network weights, learned circuit, final jointly updated Q/R, target HRF or
target-future BOLD are used in computing its forecasts. Conditional latent means
are solved exactly using the banded Gaussian precision in float64, rather than
the NMD CG solver. The same source-session HRF average, target prefix
normalization, contiguous 400-frame window, 16-frame forecast horizon and
forecast locations are used. Scores are matched to the existing repeat
forecast CSV and aggregated by subject with no IDs in the output.

From the inner codebase, on an interactive compute node:

```bash
ROOT="$PROJECT/results/tom_smoke_qc_neural_block_400"
"$PROJECT/.venv/bin/python" -m neurocircuit.scripts.benchmark_hcpya_hrf_control \
  --checkpoint "$ROOT/group/model.pt" \
  --forecast "$ROOT/repeat_80/forecast.csv" \
  --out-dir "$ROOT/hrf_control" --threads 4

cat "$ROOT/hrf_control/summary.csv"
```

No refit or image preparation is required. Only use trusted local
checkpoints. The supplied repeat CSV must have its original sibling
config.json and match the group checkpoint and forecast horizon.

Interpretation: if the independent control matches NMD, it weakens the claim
that cross-regional coupling is necessary for the forecasting advantage. If
NMD wins, that is evidence worth investigating, not proof of biological
specificity. This first control uses spectral initialization and a stationary
initial prior, not an equal-optimization-budget, matched neural
architecture ablation. A jointly refitted diagonal latent model and a
degree-matched shuffled anatomical model are still needed. Full-run cleaning
and pre-calibrated source HRFs impose the same retrospective limitations as
the existing conditional forecast benchmark. Validate on an independent
family-aware split before making generalizable claims.
