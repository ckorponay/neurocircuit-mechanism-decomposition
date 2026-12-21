# HCP-YA numerical inverse diagnostic

When a short V4 neural fit has zero conditional CG convergence, do not
interpret the estimated pathway or latent properties. Stable circuit
spectral radii do not imply accurate conditional inversion.

This experimental option retains the exact full circuit/HRF objective and
posterior perturbation distribution. The temporal block preconditioner
approximates its inverse using a positive-definite per-parcel time block:
the full causal HRF and self-transition/lag terms; cross-parcel terms
remain in every true normal-operator application. The existing diagonal
preconditioner and training defaults are unchanged. The temporal block
option is restricted to static persistent architectures and moderate window
sizes. Chunked double-precision factorizations are followed by solves in the
requested model precision.

From the inner codebase, use a trusted group checkpoint from the local
four-subject neural smoke fit. The diagnostic selects only train and validation
runs; the test split is not accessed. It holds group parameters and Q/R fixed,
does no training, and measures MAP and matched posterior draw convergence.

```bash
sbatch --output="$PROJECT/logs/tom_solver_%j.log" \
  scripts/slurm_hcpya_solver.sh "$PROJECT" \
  "$PROJECT/results/tom_smoke_qc_neural/group/model.pt" \
  "$PROJECT/results/tom_solver_diagnostic"
```

After completion, `solver_summary.csv` contains no subject identifiers.
Inspect convergence fraction, true normal-equation relative residual,
matched sample stability and runtime at 40/100/200/400 iterations. The
lowest-residual run is only a numerical reference, not ground truth; the CSV
flags whether even that reference converged. Do not tune on test outcomes.

If float32 fails at strict residual tolerance, run a separate diagnostic
with arguments `400 float64` for a longer window and double-precision
benchmark, or `0 float64` to retain the smoke window. With fixed checkpoint
parameters, a good preconditioner should change convergence speed, not the
converged solution. If this succeeds, repeat diagnostics at the intended
400-frame window before promoting a preconditioner to group/adaptation
training. Passing the numerical check does not validate the fitted HRFs,
anatomy, mechanistic identifiability, or individual predictions.

## Matched solver-corrected training pilot

Once the fixed-checkpoint diagnostic succeeds at short and 400-frame
windows, the static persistent neural pipeline supports the explicit
`temporal_block` preconditioner. It is used for group training,
individual adaptation and prefix forecasts. The checkpoint records the
choice; the repeat command inherits it (old checkpoints retain diagonal).
For block solves the fit stops if any MAP or requested posterior solve is
missing diagnostics or has not met the true residual tolerance of 1e-5.
No automatic fallback, tolerance relaxation or changes to the objective.
The diagonal default and BOLD pipeline are preserved.

Use the same QC-passing four-subject manifest and original training
settings first, so differences are not confounded by longer records or
more optimization. From the inner codebase on an interactive compute node:

```bash
bash scripts/slurm_hcpya_fit.sh "$PROJECT" \
  "$PROJECT/tom_pilot_v2/smoke_qc.tsv" \
  "$PROJECT/results/tom_smoke_qc_neural_block" \
  neural 12 4 20 160 "$PROJECT/prepared_tom" temporal_block
```

The final argument is optional and defaults to `diagonal`. The 20 MAP
steps imply a maximum of 40 CG iterations per solve. The wrapper can
also be submitted through SLURM. Use a new result directory for each run;
if strict convergence stops a fit, inspect the error and independently
diagnose the iteration budget before restarting in a different directory.
After the matched comparison passes, evaluate both BOLD and block-neural
fits with 400 frames and identical split, window and training settings.

Check both `group/config.json` (solver history and selected preconditioner)
and `repeat/config.json`, `repeat/profiles.csv`, and `repeat/forecast.csv`
(adaptation and forecast convergence, prediction errors). The current four-subject
pilot is an execution check; previously viewed held-out results are not a fresh
confirmatory test. Do not tune on them. Use an independent, family-aware
validation/test partition for scientific claims. No participant-level data,
checkpoints or profiles should be uploaded to GitHub.
