# ASTRA-mini: cortical wave organization → SPN bimodality

This is an independent, reduced model built to answer one question: **can coordinated cortical slow waves produce SPN UP/DOWN bimodality at physiological firing rates? If so, how much coordination does that take?** The model is written from scratch. It does not reuse ASTRA code, so it does not inherit ASTRA's conventions or bugs.

## Model

**Cortex.** Five ROIs with "top-5" weights (0.35/0.25/0.18/0.12/0.10) and 2,000 effective afferents per SPN. Mean afferent rate is fixed at 2 Hz in every condition; organization changes, mean rate does not.

Four parameters are controlled independently:
- **f**: the fraction of each ROI's projection neurons locked to the slow oscillation.
- **lag**: the onset delay between successive ROIs, so a wave sweeps ROI0→ROI4.
- **p**: the probability that an ROI joins a given wave cycle, modulated by a slow envelope.
- **Wave timing**: UP periods average 600 ms and DOWN periods 400 ms (gamma-distributed).

All conditions also include a background of irregular, partly shared wake-like rate fluctuation (OU, τ = 30 ms, CV 0.3).

**SPN.** A single-compartment conductance model. It includes:
- Kir, which holds the DOWN state near −88 mV;
- a slowly inactivating outward K⁺ current (KAs) that provides an UP-state ceiling;
- Na⁺/K⁺ spike currents (Wang–Buzsaki kinetics, shifted to a threshold near −50 mV);
- AMPA and NMDA synapses with a voltage-dependent Mg²⁺ block;
- optional feedforward FSI inhibition that scales with the cell's own cortical drive.

Each simulation uses 16 heterogeneous cells, run for 60 s after a 2-s warm-up.

**Comparators.** Each cell receives identical input spike trains in every variant (same random seed):
- the full model with spikes;
- the full model with Na⁺ blocked, which gives the unmasked Vm trace;
- a passive model linearized at rest;
- a passive model linearized at the cell's own wake operating point.

**Calibration.** The AMPA weight is set once, so that wake-like (asynchronous) input gives a mean firing rate of 3 Hz. Weights are then frozen for all sweep conditions. Calibration is redone separately for each K⁺-ceiling and FSI setting.

**Sweep.** f ∈ {0.2–1.0} × lag ∈ {0, 25, 75, 150} ms × p ∈ {1, 0.6} × FSI {off, on} × gKAs ∈ {15, 40} nS, giving 160 conditions plus 4 wake controls.

**Feasibility criteria, fixed before the full sweep was inspected:**
- at least 8 of 16 cells bimodal (unmasked; Ashman's D > 2, minor mode ≥ 10%, KDE valley ratio < 0.6);
- mean firing 2–8 Hz;
- median mode separation 5–15 mV;
- median UP duration 100–3,000 ms.

## Results

1. **Wake-like input is unimodal.** In all four wake controls, 0/16 cells are bimodal. Firing is about 3.5 Hz, and 30–56% of cells are silent.

2. **Waves do produce bimodality, but the feasible window is narrow and sits at its edge.** Only 3 of 160 conditions meet every criterion. All three have moderate locking (f = 0.4–0.6), inter-ROI lag of 25 ms or less, and full participation (p = 1). In those conditions, firing is 5.7–7.3 Hz and the low-to-high-arousal firing ratio is 1.6–2.0. Both are in the range of Mahon's SWS/wake comparison. Stronger locking (f ≥ 0.8) reproduces your old trade-off: robust bimodality, but 9–15 Hz firing and 20–28 mV separation.

3. **Small lags are tolerated; lags comparable to UP-state length are not.** Counting conditions where at least 8 of 16 cells are bimodal (p = 1):

   | Lag between successive ROIs | Total front-to-back spread | Bimodal conditions |
   |---|---|---|
   | 0 ms | 0 ms | 14/20 |
   | 25 ms | 100 ms | 13/20 |
   | 75 ms | 300 ms | 2/20 |
   | 150 ms | 600 ms | 0/20 |

4. **Partial participation is very destructive.** With p = 0.6, only 4 of 80 conditions reach 8 or more bimodal cells, all of them at lag 0. Since patchy participation is a defining feature of drowsiness, this is the main problem for using HCP drowsiness as the target.

5. **"Correlation" must specify the level at which it is measured.** In the bimodal conditions, zero-lag correlation of population rates between ROIs (50-ms bins) is 0.71–0.94. Pairwise spike-count correlation between single cortical neurons is only 0.003–0.06. A value like 0.95 in your model is most likely a population-rate number. It does not imply implausible single-neuron synchrony.

6. **The nonlinear membrane matters at the edge of the bimodal region, and the direction of its effect depends on the channel mix.** At strong locking, every variant is bimodal (16/16), including both passive models; this replicates V179. At the edge of the region, the outcome depends on the conductances:
   - With the baseline ceiling (gKAs = 15), the full model is bimodal where the passive models are not. Example: f = 0.4, lag 25 gives full 8/16 versus wake-matched passive 0/16. Kir closing with depolarization is regenerative.
   - With the strong ceiling (gKAs = 40), the passive model is more bimodal than the full one. Example: f = 0.4, lag 0, FSI on gives full 0/16 versus passive 8/16. KAs compresses the UP state.

   So "the nonlinear contribution" is not a single quantity. Its sign depends on the balance of Kir and outward rectification, which is exactly what needs constraining against SPN I–V data.

7. **The UP-state ceiling hypothesis is only weakly supported, and was not cleanly tested.** At gKAs = 15 there is no UP-voltage ceiling: steady Vm rises supralinearly with drive, because Kir closure and NMDA unblock dominate. At gKAs = 40 the Vm–drive slope flattens between about −63 and −50 mV, but there is still no Wilson–Kawaguchi-like saturation. After recalibration to wake firing, the strong ceiling lowers firing in bimodal conditions by only about 0.5–2.5 Hz. A fair test needs a ceiling calibrated to measured SPN outward rectification.

8. **Separation stays above Mahon's value.** Every condition with at least 8 bimodal cells has a median separation of 14.3 mV or more, against Mahon's 8.5 ± 3.7 mV. In this model, a clear second mode needs a wide separation. Matching 8.5 mV would require narrower states, meaning less within-state voltage variance, and/or a shallower DOWN state. The model's DOWN state (−76 to −87 mV) is deeper than typical in vivo values.

## Limitations

- Single compartment: no dendritic plateaus (Plotkin-type NMDA/R-type events), no SK coupling, no spatial clustering of inputs.
- Channel parameters are informed by the literature but not fitted to SPN recordings.
- 16 model cells sharing one cortex are not 16 independent neurons. Results come from one input seed per condition.
- FSI inhibition is rate-based and feedforward only. There are no SPN collaterals, thalamic input or dopamine.
- No BOLD stage, which was out of scope for this build.

## Files

- `spn.c`: the C integrator.
- `model.py`: the generator, cells, comparators and metrics.
- `sweep.py`: calibration and the sweep.
- `analyze.py`: produces `sweep_table.csv` and `fig_sweep_maps.png`.
- `graded.py`: produces `fig_graded_input.png`.
- `traces_fig.py`: produces `fig_traces.png`.

To rebuild and rerun:

```
gcc -O3 -march=native -ffast-math -shared -fPIC spn.c -o libspn.so -lm
python3 sweep.py
python3 analyze.py
```

The full sweep takes about 32 minutes on 2 cores.
