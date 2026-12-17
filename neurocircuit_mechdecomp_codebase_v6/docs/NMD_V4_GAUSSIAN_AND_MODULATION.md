# Experimental uncertainty-aware inference and third-region modulation

These additions leave the existing constructors, checkpoints, and public-data
driver unchanged by default. They support two separate development experiments.

## 1. Exact Gaussian reference inference

With a static effective persistent kernel, fixed hemodynamic kernels and
vascular observations, the sampled model is linear:

    x[t+1] = sum_l F_l x[t-l] + eta[t]
    F_0 = A_d + B_d C_0^T
    F_l = B_d C_l^T for l > 0
    y[t] = sum_k diag(h_k) x[t-k] + v[t] + epsilon[t]

C is indexed by source, target and physical lag; B_c is identity, hence B_d
is the ZOH input integral. The latent innovations and observation residuals
have separately estimated diagonal covariance matrices. The first L neural
samples have an independent broad Gaussian prior because the pre-scan neural
history is unobserved. All later transitions use complete lag history.

The new CPU reference solver constructs the Gaussian trajectory precision,
computes the exact conditional mean and covariance given fixed parameters, and
uses the posterior second moments to update the actual NMD A and persistent
kernel. The generalized EM M-step uses projected Adam; it retains the
lowest expected transition loss reached within each M-step. Diagonal noise
variances are updated from expected residual energies. Source RMS in this
benchmark includes posterior variance when Gaussian inference is selected;
posterior-mean RMS is exported separately.

This is retrospective smoothing, not a real-time neural predictor. It computes
a dense covariance with dimension R*T and deliberately refuses more than
3,000 latent variables per run by default. A full-atlas implementation would
require a structured/banded selected-inverse or equivalent scalable smoother,
with validation against this small exact reference. Missing initial history,
diagonal noise, positivity, anatomical masks and fixed hemodynamics are
assumptions. The covariance is conditional on fitted parameters and does not
quantify uncertainty in those parameters.

Run:

```bash
python -m neurocircuit.scripts.benchmark_mechanisms \
  --out-dir public_results/persistent_gaussian_known \
  --architectures persistent --modes known \
  --scenarios baseline source pathway receiver lag recurrent vascular \
  --estimator gaussian_em --steps 1000 --refresh 25 --lr .01 --threads 1
```

For Gaussian EM, steps must be divisible by refresh. There are steps/refresh
E-steps and refresh model updates per E-step. Initial noise SDs are .2 (process)
and .05 (observation) by default; both variances are learned. The optional
fixed-observation-variance flag is a diagnostic. A supplied true observation
variance would be privileged information and should be labeled accordingly.
The Gaussian training objective is negative marginal log likelihood, while
the MAP training objective is transition MSE; compare matched parameter
recovery and held-out metrics, not these different objective values.
The NPZ files include conditional posterior variance, estimated innovation
and observation variances, and the marginal log-likelihood history.

The existing MAP estimator remains the default and is still a strong
comparator. The exact-posterior reference is restricted to static persistent
routing: a gate computed from unobserved latent states makes the model
nonlinear and cannot silently be passed to the linear Gaussian solver.

## 2. The third-region mechanism (neural "wind")

The original hypothesis includes source output, target responsivity, pathway
properties, modulation by a third region, and recurrent dynamics. Systemic
vascular signals and the local HRF are separate observation effects.

The optional constructor argument modulator_triplets accepts explicit ROI
index tuples (modulator, source, target), for example (3,0,2). Every named
source-to-target edge must be permitted by the supplied anatomical mask.
The modulator is a distinct region. A triplet does not create an additive
projection from that modulator.

For static pathway coefficient C_ij(l), the updated neural drive is:

    u_j(t) = sum_i G_ij(t) sum_l C_ij(l) x_i(t-l)
    G_ij(t) = exp(b * tanh(sum_k beta_kij * tanh(x_k(t)/s) / b))

The positive gate equals one at zero context or beta=0. Signed beta permits
facilitation/suppression. b=1.5 and s=1 are the current fixed log-gain bound
and latent-activity scale. The persistent kernel is defined at zero context,
not necessarily at a time average. Gates act before source contributions are
summed at their recipient. An additive projection from a modulator can be
modeled separately when permitted. Gate coefficients start at zero.

The existing persistent-kernel and older attention checkpoints are unchanged
when no triplets are specified. Existing PI and effective-kernel readouts
remain baseline relative allocation and effective coefficients; with gates,
edge_drive_mean/RMS are realized modulated contributions, and the new
edge_gate [batch, named edge, time], modulated_edges and modulator_beta
readouts expose the dynamic effects. These gates affect amplitude, not the
conditional lag distribution. Signed effective pathways, history-dependent
modulator functions, and dynamic modulation of lag distributions are future
experiments, as is a learned Transformer residual on top of the interpretable
gate. Use grounded modulation candidates (e.g. a defined midbrain region in
the full atlas). Do not substitute a nonexistent SN/VTA measurement in public150.

A separate oracle benchmark compares an independent stochastic simulation
with the integrated gated and static models. It distinguishes true gating
from reduced source activity and increased additive modulator input.
The simulator provides true neural trajectories and the candidate triplet;
it does not provide the true gate strength, A or kernel during optimization.

```bash
python -m neurocircuit.scripts.benchmark_third_region \
  --out-dir public_results/third_region_oracle --seeds 3 --steps 1000
```

With endogenous modulation the exact Gaussian model no longer applies. A
conditional linear time-varying smoother with fixed gate trajectories is a
possible next approximation, and nonlinear or variational inference would
be needed for a posterior over jointly uncertain gate trajectories. Recovery
from BOLD, including hemodynamic errors, is a separate validation objective.
No mechanistic or clinical validation of human midbrain modulation is implied.
A gain/pathway scale ambiguity remains: effective baseline transmission and
relative changes can be estimated without uniquely identifying absolute
biological receptor sensitivity.

## Initial verification

The single-seed 192-frame, 1-second TR known-hemodynamics simulation (four
training/two held-out runs) compared the original persistent MAP fit (300
steps) with the Gaussian reference (1,000 projected updates, 40 posterior
computations, learning rate .01). Ground-truth noise variances were not used
by either fit. The average source self-decay changed from -.120 (MAP) to
-.532 (Gaussian) against -.540 truth. However, mean receiver diagonal A
changed from -.400 to -.961 against -.570 truth, and absolute baseline edge
RMSE increased from .0555 to .2308. The pathway-delay change recovered by
Gaussian EM was 3.303 s of 4 s (MAP 3.867 s), with spurious strength changes
in the Gaussian fit. Longer fitting (2,500 updates) and 24 training runs
did not eliminate that trade-off in the tested initialization. A candidate
alternative start (higher initial baseline gain/decay) did not improve
training likelihood in the larger-sample simulation. This is a diagnostic
reference, not evidence that Gaussian EM should replace MAP. Profile
likelihood/initialization and recurrent–routing identification need further
work before full-atlas deployment.

Across three oracle seeds in the five-region third-region simulation,
the mean learned beta was 1.146 for a true 1.2 gate (range 1.128–1.181).
With true zero modulation, the means were -.016 at baseline, -.031 when
source activity was reduced, and -.016 when the modulator's direct additive
projection increased. The static comparator overestimated the affected
pathway in the gated scenario (mean .387 vs true .320); the explicitly gated
model estimated .335. These are descriptive results from matched, correctly
specified oracle simulations and do not establish third-region recovery in
BOLD.

A repeated gated-condition fit with the target-specific error readout gave
mean held-out receiver transition MSE .00361 for the gated model versus
.01655 for static (78.2% lower). Global error is dominated by independently
excited source nodes, so the receiver-specific metric is useful.

## Follow-up: BOLD and competing modulation candidates

See [the gated BOLD benchmark](NMD_V4_GATED_BOLD.md) for the nonlinear
coupled MAP experiment, paired BOLD interventions, and competing-triplet
specificity tests.
