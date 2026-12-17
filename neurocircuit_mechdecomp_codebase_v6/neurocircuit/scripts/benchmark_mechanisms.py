"""Ground-truth recovery benchmark for the actual integrated NMD architecture.

Run from codebase root: python -m neurocircuit.scripts.benchmark_mechanisms --help
No public data or atlas downloads. Each fit is a separate condition-level model;
this is not an individualized classifier or a clinical inference procedure.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from neurocircuit.inference.alternating import infer_latent_and_drive_alternating
from neurocircuit.inference.gaussian_persistent import fit_gaussian_em
from neurocircuit.models.observation_model import delayed_systemic_component
from neurocircuit.models.model import NeurocircuitMechDecomp
from neurocircuit.synthetic.mechanism_world import (
    generate, known_A_oracle, SCENARIOS, SOURCE, TARGET, OTHER_SOURCE, N_REGIONS,
)
from neurocircuit.training.losses import latent_dynamics_loss
from neurocircuit.utils.seed import seed_all

ARCHITECTURES = {
    "v3.5": ("low_rank", False),
    "diagonal_only": ("diagonal", False),
    "causal_only": ("low_rank", True),
    "v4": ("diagonal", True),
    "persistent": ("identity", False),
}
MODES = ("oracle", "known", "misspecified")
CONTRASTS = ("source_rms", "edge_coefficient", "other_edge_coefficient",
             "target_effective_gain", "edge_lag_seconds", "recurrent_coefficient",
             "target_biological_gain", "edge_absolute_efficacy")


def _np(t):
    return t.detach().cpu().numpy()


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b)**2)))


def _corr_regions(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    den = np.sqrt((a*a).sum(-1) * (b*b).sum(-1))
    out = np.divide((a*b).sum(-1), den, out=np.zeros_like(den), where=den > 1e-12)
    return float(out.mean())


def _centroid(q, grid):
    mass = q.sum(-1)
    return np.divide((q * grid).sum(-1), mass, out=np.zeros_like(mass), where=mass > 1e-12)


def _fc(x):
    return np.mean([np.corrcoef(row) for row in x], axis=0)


def fit_condition(w, *, arch, mode, seed, n_train, steps, refresh, map_steps,
                  outer_steps, lr, dynamics_weight, device="cpu", estimator="map",
                  initial_process_sd=.2, initial_observation_sd=.05,
                  learn_observation=True):
    """Use the integrated model/inference/loss; no truth initializes model fits."""
    if estimator not in ("map","gaussian_em"):
        raise ValueError("unknown estimator")
    if estimator=="gaussian_em" and (arch!="persistent" or mode=="oracle" or device!="cpu"
                                     or steps%refresh):
        raise ValueError("Gaussian EM requires persistent, known/misspecified, CPU, and steps divisible by refresh")
    seed_all(seed)
    coupling, causal = ARCHITECTURES[arch]
    context = len(w.lag_seconds) if causal else 1
    model = NeurocircuitMechDecomp(
        N_REGIONS, d_model=24, lag_interaction_dim=8, lag_embedding_mode="seconds",
        max_lag_seconds=6., attention_mode="persistent_kernel" if arch=="persistent" else "edge_conditioned_sparse",
        legacy_oldest_first=False, ssm_parameterization="continuous",
        continuous_stability_mode="diagonal_dominant",
        input_coupling=coupling, temporal_kernel_size=context,
        include_systemic_observation=True).to(device)
    as_float = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    if estimator=="gaussian_em":
        model = model.double()
        as_float = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
    route = torch.as_tensor(w.route_mask, device=device)
    dyn = torch.as_tensor(w.dynamics_mask, device=device)
    model.initialize_routing_(route)
    truth = as_float(w.x)
    y = as_float(w.y)
    h, delay, amp = w.hrf.copy(), w.delay.copy(), w.amplitude.copy()
    if mode == "misspecified":
        # One extra TR of apparent HRF latency; regional systemic timing and
        # amplitude bias. Deliberately fixed, not learned from simulator truth.
        h = np.pad(h[:, :-1], ((0, 0), (1, 0)))
        h /= h.sum(1, keepdims=True)
        delay += np.linspace(-1., 1., N_REGIONS)
        amp *= .8
    th, td, ta, ts = map(as_float, (h, delay, amp, w.systemic))

    gaussian_fit = None
    posterior_test = None
    if estimator=="gaussian_em":
        with torch.no_grad():
            yc = _np(y-delayed_systemic_component(ts,td,ta,w.tr))

    def infer(sel):
        if gaussian_fit is not None:
            return as_float(gaussian_fit.infer(model,yc[sel],h,route,dyn,w.tr).mean)
        if mode == "oracle":
            return truth[sel].detach()
        model.eval()
        est = infer_latent_and_drive_alternating(
            model, y[sel], route, tr_seconds=w.tr, hrf_kernel=th,
            systemic_waveform=ts[sel], vascular_delay_seconds=td,
            vascular_amplitude=ta, dynamics_mask=dyn, n_outer_steps=outer_steps,
            map_steps_first=map_steps, map_steps_refine=map_steps,
            dynamics_weight=dynamics_weight, max_lag_seconds=6.)
        return est["x_hat"].detach()

    train, test = slice(0, n_train), slice(n_train, None)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Identical M-step transitions across architectures, and exclusion of the
    # same HRF startup across modes. Do not normalize state amplitudes.
    burn = max(len(w.lag_seconds)-1, w.hrf.shape[1]-1)
    if burn >= w.x.shape[2]-2:
        raise ValueError("frames too short for common history/HRF burn-in")
    history = []
    if estimator=="gaussian_em":
        gaussian_fit = fit_gaussian_em(model,yc[train],h,route,dyn,w.tr,
                        em_iterations=steps//refresh,m_steps=refresh,lr=lr,
                        initial_process_sd=initial_process_sd,
                        initial_observation_sd=initial_observation_sd,
                        learn_observation=learn_observation)
        history = [-a["log_likelihood"] for a in gaussian_fit.history]
    for step in range(steps if gaussian_fit is None else 0):
        if step % refresh == 0:
            x_fit = infer(train)
        model.train()
        opt.zero_grad()
        loss = latent_dynamics_loss(model, x_fit, route, tr_seconds=w.tr,
                    max_lag_seconds=6., dynamics_mask=dyn, burn_in=burn)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        model.project_routing_()
        if step == 0 or (step+1) % refresh == 0 or step == steps-1:
            history.append(float(loss.detach()))

    if gaussian_fit is not None:
        posterior_test = gaussian_fit.infer(model,yc[test],h,route,dyn,w.tr)
        x_est = as_float(posterior_test.mean)
    else:
        x_est = infer(test)
    x_train_final = infer(train)
    model.eval()
    with torch.no_grad():
        A, B = model.ssm.continuous_matrices(dyn)
        A, B = _np(A), _np(B)
        out = model.route_latent(x_est, route, tr_seconds=w.tr,
                                 max_lag_seconds=6., return_pi=True)
        # pi: [B,T,routed_target,source,lag]; average only evaluated transitions.
        pi = _np(out["pi"][:, burn:-1]).mean(axis=(0, 1)).transpose(1, 0, 2)
        # Compose routing with continuous B, including off-target leakage.
        C = (_np(out["effective_kernel"]) if "effective_kernel" in out
             else np.einsum("jk,ikl->ijl", B, pi))
        qmass, true_mass = pi.sum(-1), w.routing.sum(-1)
        lag, true_lag = _centroid(pi, w.lag_seconds), _centroid(w.routing, w.lag_seconds)
        xh, xt = _np(x_est), w.x[test]
        sl = slice(burn, None)
        _, d = latent_dynamics_loss(model, x_est, route, tr_seconds=w.tr,
                  dynamics_mask=dyn, max_lag_seconds=6., burn_in=burn, return_details=True)
        inferred_pred = _np(d["prediction"])[..., burn:]
        # Diagnostic of fitted parameters on the inaccessible true states, not
        # an observation-space prediction. Compare against persistence and
        # train-state-fitted diagonal AR(1); both use the same true test history.
        _, d_true = latent_dynamics_loss(model, truth[test], route, tr_seconds=w.tr,
                  dynamics_mask=dyn, max_lag_seconds=6., burn_in=burn, return_details=True)
        pred_true = _np(d_true["prediction"])[..., burn:]
        target_true = xt[..., burn+1:]
        previous_true = xt[..., burn:-1]
        z = _np(x_train_final)
        ar = ((z[..., burn:-1] * z[..., burn+1:]).sum((0, 2)) /
              np.maximum((z[..., burn:-1]**2).sum((0, 2)), 1e-12))
        y_est = model.observe_latent(x_est, hrf_kernel=th, tr_seconds=w.tr,
                    systemic_waveform=ts[test], vascular_delay_seconds=td,
                    vascular_amplitude=ta)["y_hat"]
        # Six-step free-run from true history, no future truth fed back.
        horizon = min(6, xt.shape[-1]-burn-2)
        anchor = burn + 1
        free = _np(model.rollout(truth[test][..., :anchor], route, steps=horizon,
                    tr_seconds=w.tr, max_lag_seconds=6., dynamics_mask=dyn))
        free_true = xt[..., anchor:anchor+horizon]
    mask = w.route_mask
    active = mask.any(0)
    A_mask = w.dynamics_mask.T | np.eye(N_REGIONS, dtype=bool)
    C_sum, C_true_sum = C.sum(-1), w.effective.sum(-1)
    gain, gain_true = C_sum.sum(0), C_true_sum.sum(0)
    # Dense B may redirect inputs even when the routing mask itself is honored.
    leakage = np.abs(C[~mask]).sum() / max(np.abs(C).sum(), 1e-12)
    posterior_var = (None if posterior_test is None else
                     np.diag(posterior_test.covariance).reshape(xh.shape[-1],N_REGIONS).T)
    source_power = float(np.mean(xh[:,SOURCE,sl]**2))
    row = {
        "estimator": estimator,
        "training_objective": "negative marginal log likelihood" if gaussian_fit is not None else "transition MSE",
        "scenario": w.scenario, "architecture": arch, "mode": mode, "seed": seed,
        "tr": w.tr, "train_runs": n_train, "test_runs": len(xt), "burn": burn,
        "training_steps": steps, "initial_loss": history[0], "final_loss": history[-1],
        "latent_rmse": _rmse(xh[..., sl], xt[..., sl]),
        "latent_r": _corr_regions(xh[..., sl], xt[..., sl]),
        "bold_reconstruction_mse": _rmse(_np(y_est)[..., sl], w.y[test][..., sl])**2,
        "inferred_transition_mse": _rmse(inferred_pred, xh[..., burn+1:])**2,
        "true_history_transition_mse": _rmse(pred_true, target_true)**2,
        "persistence_true_history_mse": _rmse(previous_true, target_true)**2,
        "ar1_true_history_mse": _rmse(previous_true * ar[None, :, None], target_true)**2,
        "true_history_rollout_mse": _rmse(free, free_true)**2,
        "rollout_persistence_mse": _rmse(np.broadcast_to(xt[..., anchor-1:anchor], free.shape), free_true)**2,
        "A_rmse": _rmse(A[A_mask], w.A_c[A_mask]),
        "effective_kernel_rmse": _rmse(C[mask], w.effective[mask]),
        "effective_edge_rmse": _rmse(C_sum[mask], C_true_sum[mask]),
        "target_effective_gain_rmse": _rmse(gain[active], gain_true[active]),
        "off_mask_effective_fraction": float(leakage),
        "routing_mass_mae": float(np.abs(qmass[mask] - true_mass[mask]).mean()),
        "routing_lag_mae_seconds": float(np.abs(lag[mask] - true_lag[mask]).mean()),
        "estimated_source_rms": float(np.sqrt(source_power + (0. if posterior_var is None else
                                              posterior_var[SOURCE,sl].mean()))),
        "posterior_mean_source_rms": float(np.sqrt(source_power)),
        "true_source_rms": float(np.sqrt(np.mean(xt[:, SOURCE, sl]**2))),
        "estimated_edge_coefficient": float(C_sum[SOURCE, TARGET]),
        "true_edge_coefficient": float(C_true_sum[SOURCE, TARGET]),
        "estimated_other_edge_coefficient": float(C_sum[OTHER_SOURCE, TARGET]),
        "true_other_edge_coefficient": float(C_true_sum[OTHER_SOURCE, TARGET]),
        "estimated_target_effective_gain": float(gain[TARGET]),
        "true_target_effective_gain": float(gain_true[TARGET]),
        "estimated_edge_lag_seconds": float(lag[SOURCE, TARGET]),
        "true_edge_lag_seconds": float(true_lag[SOURCE, TARGET]),
        "estimated_recurrent_coefficient": float(A[5, 4]),
        "true_recurrent_coefficient": float(w.A_c[5, 4]),
        # Intentionally NOT estimated, because the factorization is unfitted
        # and in general non-identifiable. Empty CSV cells are not zeros.
        "estimated_target_biological_gain": None,
        "true_target_biological_gain": float(w.receptivity[TARGET]),
        "estimated_edge_absolute_efficacy": None,
        "true_edge_absolute_efficacy": float(w.efficacy[SOURCE, TARGET]),
    }
    for k, v in row.items():
        if isinstance(v, float) and not np.isfinite(v):
            raise RuntimeError(f"nonfinite benchmark metric {k}")
    # A privileged regression ceiling using true A and training x, reported
    # separately; no learned NMD weights or test states enter this regression.
    oracle_C = known_A_oracle(w, n_train)
    row["known_A_oracle_kernel_rmse"] = _rmse(oracle_C[mask], w.effective[mask])
    arrays = dict(A_hat=A, B_hat=B, effective_hat=C, routing_hat=pi,
        known_A_oracle_effective=oracle_C,
        A_true=w.A_c, B_true=w.B_c, effective_true=w.effective, routing_true=w.routing,
        estimated_fc=_fc(xh[..., sl]), true_fc=_fc(xt[..., sl]),
        true_bold_fc=_fc(w.y[test][..., sl]),
        lag_seconds=w.lag_seconds, route_mask=mask, dynamics_mask=w.dynamics_mask,
        x_hat=xh, x_true=xt, y_true=w.y[test], y_hat=_np(y_est),
        loss_history=np.array(history))
    if gaussian_fit is not None:
        arrays.update(posterior_variance=posterior_var,process_var_hat=gaussian_fit.process_var,
                      observation_var_hat=gaussian_fit.observation_var,
                      em_log_likelihood=np.asarray([-v for v in history]))
    return row, arrays


def paired_contrasts(rows):
    """Paired baseline-subtracted changes, retaining all cross-mechanism effects."""
    bases = {(r["architecture"], r["mode"], r["seed"]): r
             for r in rows if r["scenario"] == "baseline"}
    result = []
    for r in rows:
        if r["scenario"] == "baseline":
            continue
        base = bases[(r["architecture"], r["mode"], r["seed"])]
        for name in CONTRASTS:
            true = r["true_"+name] - base["true_"+name]
            e, b = r["estimated_"+name], base["estimated_"+name]
            estimated = None if e is None or b is None else e-b
            direction = (None if estimated is None or abs(true) <= 1e-8
                         else int(np.sign(estimated) == np.sign(true)))
            result.append(dict(scenario=r["scenario"], architecture=r["architecture"],
                mode=r["mode"], seed=r["seed"], readout=name, true_delta=true,
                estimated_delta=estimated, absolute_delta_error=None if estimated is None
                else abs(estimated-true), direction_correct=direction))
    return result


def _csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def _summaries(out, rows, contrasts):
    # Across-seed descriptive averages; no pseudo-replication across edges/runs.
    metric_names = ["latent_r", "latent_rmse", "bold_reconstruction_mse",
        "true_history_transition_mse", "ar1_true_history_mse", "true_history_rollout_mse",
        "A_rmse", "effective_kernel_rmse", "effective_edge_rmse", "target_effective_gain_rmse",
        "off_mask_effective_fraction", "routing_mass_mae", "routing_lag_mae_seconds",
        "known_A_oracle_kernel_rmse"]
    groups = {}
    for r in rows:
        key = (r["scenario"], r["architecture"], r["mode"])
        groups.setdefault(key, []).append(r)
    summary = []
    for (scenario, arch, mode), vals in groups.items():
        for k in metric_names:
            v = np.array([r[k] for r in vals])
            summary.append(dict(scenario=scenario, architecture=arch, mode=mode, metric=k,
                n_seeds=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v)>1 else None))
    _csv(out/"summary.csv", summary)
    groups = {}
    for r in contrasts:
        key = (r["scenario"], r["architecture"], r["mode"], r["readout"])
        groups.setdefault(key, []).append(r)
    summary = []
    for (scenario, arch, mode, readout), vals in groups.items():
        true = [r["true_delta"] for r in vals]
        est = [r["estimated_delta"] for r in vals if r["estimated_delta"] is not None]
        direction = [r["direction_correct"] for r in vals if r["direction_correct"] is not None]
        summary.append(dict(scenario=scenario, architecture=arch, mode=mode, readout=readout,
            n_seeds=len(vals), mean_true_delta=float(np.mean(true)),
            mean_estimated_delta=float(np.mean(est)) if est else None,
            mean_absolute_delta_error=float(np.mean([r["absolute_delta_error"] for r in vals
                if r["absolute_delta_error"] is not None])) if est else None,
            n_direction_evaluable=len(direction),
            fraction_correct_direction=float(np.mean(direction)) if direction else None))
    _csv(out/"contrast_summary.csv", summary)


def run_benchmark(args):
    if args.runs < 3 or not 1 <= args.train_runs < args.runs:
        raise ValueError("need independent nonempty training and test runs")
    if min(args.steps, args.refresh, args.map_steps, args.outer_steps, args.seeds, args.threads) < 1:
        raise ValueError("steps/counts must be positive")
    if args.lr <= 0 or args.dynamics_weight < 0:
        raise ValueError("invalid optimization settings")
    torch.set_num_threads(args.threads)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    arrays_dir = out / "fits"
    arrays_dir.mkdir()
    config = vars(args).copy()
    config.update(torch_version=torch.__version__, numpy_version=np.__version__)
    (out/"config.json").write_text(json.dumps(config, indent=2) + "\n")
    scenarios = list(dict.fromkeys(["baseline", *args.scenarios]))
    args.modes = list(dict.fromkeys(args.modes))
    args.architectures = list(dict.fromkeys(args.architectures))
    rows, checks, fc_rows = [], [], []
    for seed in range(args.seed, args.seed+args.seeds):
        worlds = {s: generate(s, seed=seed, runs=args.runs, frames=args.frames,
                              tr=args.tr, process_noise=args.process_noise,
                              observation_noise=args.observation_noise)
                  for s in set(scenarios) | {"baseline", "scale_alias", "vascular", "null"}}
        base, alias, vascular, null = (worlds[s] for s in ("baseline", "scale_alias", "vascular", "null"))
        check = dict(seed=seed, alias_x_max_error=float(np.max(abs(base.x-alias.x))),
                     alias_y_max_error=float(np.max(abs(base.y-alias.y))),
                     alias_kernel_max_error=float(np.max(abs(base.effective-alias.effective))),
                     null_y_max_error=float(np.max(abs(base.y-null.y))),
                     vascular_x_max_error=float(np.max(abs(base.x-vascular.x))),
                     vascular_y_max_difference=float(np.max(abs(base.y-vascular.y))))
        if any(check[k] != 0 for k in ("alias_x_max_error", "alias_y_max_error",
                "alias_kernel_max_error", "null_y_max_error", "vascular_x_max_error")):
            raise RuntimeError("simulator negative control failed")
        checks.append(check)
        (out/"negative_controls.json").write_text(json.dumps(checks, indent=2)+"\n")
        # Paired changes in static FC are descriptive, not matched by design.
        tri = np.triu_indices(N_REGIONS, 1)
        fc_burn = base.hrf.shape[1]-1
        for scenario in scenarios:
            w = worlds[scenario]
            test = slice(args.train_runs, None)
            fc_rows.append(dict(seed=seed, scenario=scenario,
                latent_fc_delta_rmse=_rmse(_fc(w.x[test, :, fc_burn:])[tri],
                                          _fc(base.x[test, :, fc_burn:])[tri]),
                bold_fc_delta_rmse=_rmse(_fc(w.y[test, :, fc_burn:])[tri],
                                        _fc(base.y[test, :, fc_burn:])[tri])))
        _csv(out/"fc_changes.csv", fc_rows)
        for mode in args.modes:
            for arch in args.architectures:
                for scenario in scenarios:
                    w = worlds[scenario]
                    print(f"seed={seed} {mode} {arch} {scenario}", flush=True)
                    row, arrays = fit_condition(w, arch=arch, mode=mode, seed=seed,
                        n_train=args.train_runs, steps=args.steps, refresh=args.refresh,
                        map_steps=args.map_steps, outer_steps=args.outer_steps, lr=args.lr,
                        dynamics_weight=args.dynamics_weight, device=args.device,
                        estimator=args.estimator,initial_process_sd=args.initial_process_sd,
                        initial_observation_sd=args.initial_observation_sd,
                        learn_observation=not args.fixed_observation_variance)
                    rows.append(row)
                    np.savez_compressed(arrays_dir/f"{seed}_{mode}_{arch}_{scenario}.npz", **arrays)
                    _csv(out/"metrics.csv", rows)
                    contrasts = paired_contrasts(rows)
                    _csv(out/"paired_changes.csv", contrasts)
                    _summaries(out, rows, contrasts)
    print(f"Completed {len(rows)} condition fits. See {out}/metrics.csv and paired_changes.csv.",
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=["oracle"])
    p.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=["v3.5", "v4"])
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--train-runs", type=int, default=4)
    p.add_argument("--frames", type=int, default=192)
    p.add_argument("--tr", type=float, default=1.)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--refresh", type=int, default=20)
    p.add_argument("--map-steps", type=int, default=50)
    p.add_argument("--outer-steps", type=int, default=2)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--dynamics-weight", type=float, default=.02)
    p.add_argument("--estimator", choices=["map","gaussian_em"],default="map")
    p.add_argument("--initial-process-sd",type=float,default=.2)
    p.add_argument("--initial-observation-sd",type=float,default=.05)
    p.add_argument("--fixed-observation-variance",action="store_true",
                   help="Gaussian EM only: hold initial observation variance fixed; disclose if set to known truth")
    p.add_argument("--process-noise", type=float, default=.06)
    p.add_argument("--observation-noise", type=float, default=.03)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run_benchmark(p.parse_args())


if __name__ == "__main__":
    main()
