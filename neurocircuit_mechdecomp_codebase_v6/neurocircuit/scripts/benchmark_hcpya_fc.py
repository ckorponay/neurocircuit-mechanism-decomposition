"""Cross-day, validation-only individual FC reconstruction for static NMD.

Primary: REST1 -> REST2, 100 x 20 cortical-striatal Pearson correlations.
Reverse transfer reuses the same people and is a sensitivity analysis.
Only 3 validation people. Neither edges nor pairs are independent replicates.

Fit one source-day hierarchy to both phase encodings with separate posteriors.
Evaluate all 16 substitutions of fitted source, receiver, pathway and HRF
effects into the frozen group model. 'Only' and 'without' predictions hold
other factors fixed, without refitting. Neural multipliers preserve lag shapes.
Compute stationary BOLD FC by propagating independent neural innovations
through the recurrent circuit and causal HRFs, then adding observation variance.

score.csv compares model changes from simulated group FC to measured changes
from empirical training mean FC. raw_rmse compares uncorrected FC directly.
pair_skill measures reduction in squared error on between-person FC differences
versus predicting no differences. Empirical repeat uses measured source-day FC.
Positive skill is better. Identification uses row-wise strict correlation wins
on train-centered profiles. Undefined correlations are blank. The edgewise
correlations across three people are descriptive only.

attribution.csv partitions model-predicted differences by exact four-factor
Shapley values. Pair skill contributions add to full pair_skill, including
negative contributions. This is model attribution under the imposed gauge.
It cannot identify synaptic or cellular causes. edge_summary.csv reports
across-person correlations, pair errors and component magnitudes by atlas
edge. All outputs are aggregates.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import fft, signal
from scipy.optimize import minimize

from neurocircuit.scripts.benchmark_hcpya_hierarchical import (
    ConditionalObjective, Factors, FAMILIES, RUNS, write_csv,
)

NAMES = ("source", "receiver", "pathway", "hrf")
ARMS = {0: "population", 8: "hrf_only", 1: "source_only", 2: "receiver_only",
        4: "pathway_only", 3: "source_receiver", 7: "without_hrf",
        14: "without_source", 13: "without_receiver", 11: "without_pathway",
        15: "full"}
DIRECTIONS = ("REST1_to_REST2", "REST2_to_REST1")


def transition(A, B, K):
    """M[k] maps x[t-k] to x[t+1]. Kernel axes are source, target, lag."""
    taps = np.asarray(B, float) @ np.asarray(K, float).transpose(2, 1, 0)
    taps[0] += A
    return np.ascontiguousarray(taps)


def impulses(taps, q):
    """Whitened innovation responses. Bound truncation by a per-ROI tail check."""
    L, n, _ = taps.shape
    if L > 32:
        raise ValueError("Unexpected lag grid")
    H = np.empty((768, n, n))
    H[0] = np.diag(np.sqrt(q))
    for t in range(1, len(H)):
        size = min(t, L)
        H[t] = (taps[:size] @ H[t-size:t][::-1]).sum(0)
        if (t+1) % 128 == 0:
            e = np.einsum("tij,tij->ti", H[:t+1], H[:t+1])
            tail = np.max(e[-32:].sum(0)/e.sum(0))
            if np.isfinite(tail) and tail < 1e-10:
                return H[:t+1], float(tail)
    raise RuntimeError("Impulse response failed to decay sufficiently")


def model_fc(H, hrf, obs, edges):
    """Zero-lag correlation of the stationary, vascular-cleaned BOLD process."""
    n = H.shape[1]
    hrf = np.asarray(hrf, float)
    if hrf.ndim != 2 or len(hrf) != n or np.shape(obs) != (n,):
        raise ValueError("HRF or noise shape mismatch")
    length = len(H) + hrf.shape[1] - 1
    nf = fft.next_fast_len(length, real=True)
    # Convolve over time only, using independent innovations as columns.
    filt = fft.rfft(hrf, nf).T
    spec = fft.rfft(H, nf, axis=0)
    spec *= filt[:, :, None]
    y = fft.irfft(spec, nf, axis=0)[:length]
    flat = np.ascontiguousarray(y.transpose(1, 0, 2)).reshape(n, -1)
    cov = flat @ flat.T + np.diag(obs)
    sd = np.sqrt(np.diag(cov))
    result = (cov / sd[:, None] / sd[None, :])[edges].ravel()
    if not np.isfinite(result).all():
        raise ValueError("Invalid model FC")
    return result


def simulate(taps, q, h, obs, frames, rng):
    """Independent forward simulation for the planted and null controls."""
    n = len(q)
    burn = 768 + h.shape[1]
    x = rng.normal(size=(burn+frames, n))*np.sqrt(q)
    for t in range(1, len(x)):
        size = min(t, len(taps))
        x[t] += np.einsum("lij,lj->i", taps[:size], x[t-size:t][::-1])
    y = signal.fftconvolve(x.T, h, axes=-1)[:, burn:burn+frames]
    return y + np.sqrt(obs)[:, None]*rng.normal(size=y.shape)


def unit(x):
    c = x - x.mean(-1, keepdims=True)
    d = np.linalg.norm(c, axis=-1, keepdims=True)
    return c / np.where(d > 1e-12, d, np.nan)


def pairs(x):
    a, b = np.triu_indices(len(x), 1)
    return x[a] - x[b]


def skill(pred, truth):
    denom = np.sum(truth**2)
    if denom < 1e-18:
        raise ValueError("No observed variation for skill calculation")
    return float(1 - np.sum((pred-truth)**2)/denom)


def score(pred, truth):
    """[participant, edge]. Profile similarity is secondary to error reduction."""
    if pred.shape != truth.shape or not all(np.isfinite(a).all() for a in (pred, truth)):
        raise ValueError("Invalid prediction or truth")
    diag = np.eye(len(pred), dtype=bool)
    sim = unit(pred) @ unit(truth).T
    same = other = gap = hits = None
    if np.isfinite(sim).all():
        same, other = sim[diag].mean(), sim[~diag].mean()
        gap = same-other
        hits = int((sim[diag] > np.where(diag, -np.inf, sim).max(1)+1e-12).sum())
    er = (unit(pred.T)*unit(truth.T)).sum(1)
    valid = np.isfinite(er)
    pp, yy = pairs(pred), pairs(truth)
    return dict(pair_skill=skill(pp, yy), skill=skill(pred, truth),
                delta_mae=np.abs(pred-truth).mean(), pair_mae=np.abs(pp-yy).mean(),
                pair_rms_ratio=np.linalg.norm(pp)/np.linalg.norm(yy),
                same_r=same, other_r=other, advantage=gap, hits=hits,
                valid_edges=int(valid.sum()), mean_edge_r=er[valid].mean() if valid.any() else None)


def shapley(fc):
    """Exact forward-model attribution per person and edge, including interactions."""
    if len(fc) != 16:
        raise ValueError("Need all four-factor combinations")
    phi = np.zeros((4, *fc.shape[1:]))
    for j in range(4):
        bit = 1 << j
        for m in range(16):
            if not (m & bit):
                phi[j] += (fc[m | bit]-fc[m])/(4*math.comb(3, m.bit_count()))
    np.testing.assert_allclose(phi.sum(0), fc[15]-fc[0], atol=1e-12)
    return phi


def evaluate(direction, fc, source, target, train):
    """fc[mask,person,edge]. Validation outcomes first enter here."""
    np.testing.assert_allclose(fc[0], np.broadcast_to(fc[0, 0], fc[0].shape))
    truth = target - train
    rows = []
    for mask, name in list(ARMS.items())+[(None, "empirical_repeat")]:
        raw = source if mask is None else fc[mask]
        delta = source-train if mask is None else raw-fc[0]
        rows.append(dict(direction=direction, arm=name, n=len(target), edges=target.shape[1],
                         **score(delta, truth), raw_rmse=np.sqrt(np.mean((raw-target)**2))))
    # Along the fitted change, squared-error reduction is (2*y - pred)*pred.
    # Split pred into additive FC contributions, then weight by that common term.
    y, pred = pairs(truth), pairs(fc[15]-fc[0])
    attr = []
    for name, component in zip(NAMES, shapley(fc)):
        c = pairs(component)
        attr.append(dict(direction=direction, factor=name, pair_rms=np.sqrt(np.mean(c*c)),
                         pair_skill_contribution=np.sum((2*y-pred)*c)/np.sum(y*y)))
    np.testing.assert_allclose(sum(a["pair_skill_contribution"] for a in attr),
                               skill(pred, y), atol=1e-11)
    return rows, attr


def split_paths(cfg):
    labels = cfg["splits"]
    paths = [Path(p) for p in cfg["paths"]]
    if (len(paths) != 96 or len(set(paths)) != 96 or len(labels) != 96 or
            [labels.count(s) for s in ("train", "validation", "test")] != [72, 12, 12]):
        raise ValueError("Expected original 18/3/3 HCP-YA pilot")
    # The prepared directory is SUBJECT_rfMRI_REST{day}_{PE}/clean.npz.
    owners = {}
    for path, split in zip(paths, labels):
        subject, sep, suffix = path.parent.name.partition("_rfMRI_")
        if (not subject or not sep or "rfMRI_"+suffix not in RUNS or
                owners.setdefault(subject, split) != split):
            raise ValueError("Unexpected run path or subject overlap across splits")
    if len(owners) != 24:
        raise ValueError("Expected 24 unique participants")
    return [[p for p, label in zip(paths, labels) if label == s] for s in ("train", "validation")]


def self_test():
    rng = np.random.default_rng(876)
    q = np.array([1., .5])
    obs = np.array([.2, .08])
    h = np.array([[0., 1.], [1., 0.]])
    edges = np.ix_([0], [1])
    K = np.zeros((2, 2, 2))
    K[0, 1, 0] = .5
    taps = transition(np.zeros((2, 2)), np.eye(2), K)
    H, _ = impulses(taps, q)
    np.testing.assert_allclose(model_fc(H, h, obs, edges), .5/np.sqrt(1.2*.83))
    np.testing.assert_allclose(model_fc(H, h[::-1], obs, edges), 0., atol=1e-12)
    K[0, 1, 1] = -.12
    taps = transition(np.diag([.5, .3]), np.array([[1., .08], [0., 1.]]), K)
    H, _ = impulses(taps, q)
    exact = model_fc(H, h, obs, edges)
    empirical = np.corrcoef(simulate(taps, q, h, obs, 80000, rng))[0, 1]
    np.testing.assert_allclose(exact, empirical, atol=.015)
    z = rng.normal(size=(3, 120))*.05
    fc = np.zeros((16, *z.shape))
    for m in range(16):
        fc[m] = z*((.2 if m & 1 else 0) + (.6 if m & 2 else 0) + (.2 if m & 3 == 3 else 0))
    phi = shapley(fc)
    np.testing.assert_allclose(phi[0], .3*z)
    np.testing.assert_allclose(phi[1], .7*z)
    scores, attr = evaluate("test", fc, z, z, np.zeros(z.shape[1]))
    assert scores[0]["hits"] is None and scores[0]["pair_skill"] == 0
    assert scores[-2]["hits"] == 3 and abs(scores[-2]["pair_skill"]-1) < 1e-10
    np.testing.assert_allclose(attr[1]["pair_skill_contribution"], .7)
    assert score(z[[1, 2, 0]], z)["hits"] == 0
    cfg = dict(paths=[f"{i}_{r}/clean.npz" for i in range(24) for r in RUNS],
               splits=["train"]*72+["validation"]*12+["test"]*12)
    assert list(map(len, split_paths(cfg))) == [72, 12]
    cfg["splits"][71], cfg["splits"][72] = "validation", "train"
    try:
        split_paths(cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("Split contamination accepted")
    print("FC self-test passed: lag/HRF, noise, simulation, split guards, scores and attribution.", flush=True)


def run(args):
    import torch
    from neurocircuit.data.public import contiguous_window
    from neurocircuit.inference.regularized_hrf import infer_joint_cg
    from neurocircuit.scripts.benchmark_empirical import (
        atlas_spec,load_records,make_model,_norm,baseline_companion_radius,
        verify_circuit_mode)
    from neurocircuit.models.transformer_head import n_lags_for_seconds
    from neurocircuit.utils.solver_policy import checkpoint_preconditioner,solve_cg
    torch.set_num_threads(args.threads)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if (cfg["architecture"],cfg["atlas"],cfg["mode"],cfg["max_frames"],
        cfg.get("circuit_mode"),checkpoint_preconditioner(cfg))!=(
        "persistent","cbgtc_v1","neural",400,"anatomical","temporal_block"):
        raise ValueError("Expected calibrated 400-frame anatomical group checkpoint")
    ids = cfg["roi_ids"]
    train_paths, paths = split_paths(cfg)
    train_records, train_hrfs = load_records(train_paths, "neural", ids)
    records, hrs = load_records(paths, "neural", ids)
    all_records = train_records + records
    if any(p.parent.name != f"{r.subject_id}_{r.run_id}" or r.dataset != "HCP-YA"
           or not np.isclose(r.tr_seconds, .72)
           for p, r in zip(train_paths + paths, all_records)):
        raise ValueError("Prepared scan identity or TR mismatch")
    hashes = {r.metadata.get("atlas_sha256") for r in all_records}
    if len(hashes) != 1 or None in hashes:
        raise ValueError("Expected a single atlas build")
    for cohort, count in ((train_records, 18), (records, 3)):
        people = {r.subject_id for r in cohort}
        if (len(people) != count or {(r.subject_id, r.run_id) for r in cohort} !=
                {(s, run) for s in people for run in RUNS}):
            raise ValueError("Incomplete or duplicate scan set")
    subjects = sorted({r.subject_id for r in records})
    index = {(r.subject_id, r.run_id): i for i, r in enumerate(records)}
    route,dyn=map(torch.tensor,(ck["routing_mask"],ck["dynamics_mask"]))
    rois,masks=atlas_spec("cbgtc_v1","anatomical")
    if [r.roi_id for r in rois]!=ids or not all(np.array_equal(a,b.numpy()) for a,b in zip(masks,(route,dyn))):
        raise ValueError("Group checkpoint atlas/mask mismatch")
    group=make_model("persistent",cfg["seed"],len(ids),"anatomical")
    group.load_state_dict(ck["model_state_dict"]);group.eval()
    verify_circuit_mode(group,route,dyn,"anatomical")
    tr=.72;burn=max(4,int(np.ceil(6/tr)));limit=cfg["radius_limit"] or .98
    kw=dict(tr_seconds=tr,max_lag_seconds=6.,dynamics_mask=dyn)
    noise=cfg["noise_calibration"]
    q=torch.tensor(noise["process_var"],dtype=torch.float32);obs=torch.tensor(noise["observation_var"],dtype=torch.float32)
    if any(v.shape!=(len(ids),) or not torch.isfinite(v).all() or (v<=0).any() for v in (q,obs)):
        raise ValueError("Invalid train-only noise calibration")
    def arr(t):return t.detach().cpu().numpy()
    with torch.no_grad():
        ref=group.transformer.persistent.coefficients.detach().clone()
        grid=torch.arange(n_lags_for_seconds(6.,tr),dtype=ref.dtype)*tr
        kernel=arr(group.transformer.persistent.effective_kernel(route,grid))
        A,B=map(arr,group.dynamics_matrices(tr_seconds=tr,dynamics_mask=dyn))
    src=np.array([i for i,r in enumerate(rois) if r.group in FAMILIES])
    tgt=np.array([i for i,r in enumerate(rois) if r.group=="S"])
    if len(src)!=130 or len(tgt)!=20:raise ValueError("Unexpected atlas dimensions")
    # An entirely zero population source cannot be individuated with a
    # multiplicative model; leave it untouched and report the retained count.
    block=np.ix_(src,tgt)
    active_source=((kernel.sum(-1)[block]>1e-8)&route.numpy()[block].astype(bool)).any(1)
    src=src[active_source]
    block=np.ix_(src,tgt)
    base=kernel.sum(-1)[block]
    support=(base>1e-8)&route.numpy()[block].astype(bool)
    if group.transformer.persistent.modulation is not None:
        raise ValueError("Stationary calculation requires static persistent routing")
    # ConditionalObjective averages across the draw axis. Stacking two sets of
    # draws divides the summed log likelihood by two. Divide prior precision
    # by two as well, to use one N(0, sd**2) prior for both recordings.
    adjusted = args.sd*np.sqrt(2)
    f = Factors(base.shape, support, "hierarchical", adjusted, adjusted, adjusted)
    cortex = np.array([i for i, r in enumerate(rois) if r.group == "C"])
    if len(cortex) != 100:
        raise ValueError("Expected Schaefer100")
    edges = np.ix_(cortex, tgt)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    radii, tails, residuals, backtracks, iterations = [], [], [], [], []
    probe = copy.deepcopy(group)
    ii, jj = torch.as_tensor(src), torch.as_tensor(tgt)

    def recording(r):
        return np.asarray(r.timeseries[:, contiguous_window(r, 400, 400)], float)

    def measured(y):
        result = np.corrcoef(y)[edges].ravel()
        if not np.isfinite(result).all():
            raise ValueError("Invalid empirical FC")
        return result

    train_fc = np.mean([measured(recording(r)) for r in train_records], axis=0)
    href = np.mean([arr(h).astype(float) for h in train_hrfs], axis=0)
    size = np.abs(href).sum(1, keepdims=True)
    if np.any(size < 1e-8):
        raise ValueError("Degenerate training HRF")
    href /= size
    qn, rn = arr(q).astype(float), arr(obs).astype(float)

    @torch.no_grad()
    def set_parameter(model, p):
        coef = model.transformer.persistent.coefficients
        coef.copy_(ref)
        coef[ii[:, None], jj[None, :]] *= torch.as_tensor(
            np.exp(f.matrix(p)), dtype=coef.dtype)[..., None]
        return baseline_companion_radius(model, route, dyn, tr)

    def dynamics(p):
        rad = set_parameter(probe, p)
        if not np.isfinite(rad) or rad > limit+1e-6:
            raise RuntimeError(f"Unstable counterfactual, radius {rad}")
        radii.append(float(rad))
        with torch.no_grad():
            K = arr(probe.transformer.persistent.effective_kernel(route, grid))
        reference = kernel.copy()
        reference[block] *= np.exp(f.matrix(p))[..., None]
        np.testing.assert_allclose(K, reference, rtol=2e-5, atol=1e-8)
        return transition(A, B, K)

    def response(taps):
        H, tail = impulses(taps, qn)
        tails.append(tail)
        return H

    def fit_day(scans, seed):
        """The caller supplies exactly two BOLD/HRF pairs from one day."""
        if len(scans) != 2:
            raise ValueError("Two separate phase encodings required")
        model = copy.deepcopy(group)
        p = np.zeros(f.npar)
        for outer in range(2):
            samples = []
            for j, (y, h) in enumerate(scans):
                torch.manual_seed(seed+2*outer+j)
                z = _norm(torch.tensor(y, dtype=torch.float32)[None])
                est = solve_cg(infer_joint_cg, model.eval(), z, route,
                               hrf_kernel=torch.as_tensor(h, dtype=torch.float32),
                               n_steps=40, preconditioner="temporal_block",
                               context="held-out FC", process_var=q, observation_var=obs,
                               posterior_draws=1, antithetic=True, **kw)
                residuals.extend(float(v["relative_residual"]) for v in
                                 est["history"]+est["posterior_history"])
                samples.append(arr(est["posterior_samples"].flatten(0, 1)))
            obj = ConditionalObjective(np.concatenate(samples), kernel, A, B,
                                       qn, src, tgt, f, burn)
            initial = obj(p)[0]
            opt = minimize(obj, p.copy(), method="L-BFGS-B", jac=True, bounds=f.bounds,
                           options=dict(maxiter=200, ftol=1e-9, gtol=1e-5, maxls=40))
            if not opt.success or not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
                raise RuntimeError(f"Conditional optimization failed: {opt.message}")
            iterations.append(int(opt.nit))
            for k in range(15):
                trial = p + (opt.x-p)*(.5**k)
                rad = set_parameter(model, trial)
                if np.isfinite(rad) and rad <= limit+1e-6 and obj(trial)[0] <= initial+1e-7:
                    p = trial
                    backtracks.append(k)
                    break
            else:
                raise RuntimeError("No stable non-worsening update")
        return p

    zero = np.zeros(f.npar)
    taps0 = dynamics(zero)
    H0 = response(taps0)
    fc0 = model_fc(H0, href, rn, edges)

    # Matched random innovations and identical posterior seeds isolate the
    # planted perturbation from sampling variation. Known HRFs are supplied.
    # These are diagnostics, with no threshold for biological recovery.
    planted = zero.copy()
    receiver = slice(f.ns, f.ns+f.nt)
    planted[f.ns:f.ns+f.nt:2] = -.4
    taps1 = dynamics(planted)
    truth = model_fc(response(taps1), href, rn, edges)-fc0
    if np.linalg.norm(truth) < 1e-12:
        raise RuntimeError("Plant produced no detectable model FC change")
    fits = []
    for taps in (taps0, taps1):
        rng = np.random.default_rng(3078)
        synthetic = [(simulate(taps, qn, href, rn, 400, rng), href) for _ in range(2)]
        fit = fit_day(synthetic, 15001)
        fits.append((fit, model_fc(response(dynamics(fit)), href, rn, edges)-fc0))
    change = fits[1][1]-fits[0][1]
    gain = fits[1][0][receiver]-fits[0][0][receiver]

    def corr(u, v):
        r = float(unit(u) @ unit(v))
        return r if np.isfinite(r) else None

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    control = dict(planted_log_gain=-.4, affected_receivers=10, shared_noise=True,
                   known_hrf=True, true_fc_delta_rms=rms(truth), null_fit_fc_delta_rms=rms(fits[0][1]),
                   fitted_fc_contrast_rms=rms(change), fc_contrast_r=corr(change, truth),
                   fc_contrast_skill=skill(change, truth), receiver_contrast_r=corr(gain, planted[receiver]),
                   affected_mean_change=float(gain[::2].mean()), spared_mean_change=float(gain[1::2].mean()))
    (out/"synthetic.json").write_text(json.dumps(control, indent=2, allow_nan=False)+"\n")
    print("Synthetic planted vs matched null", control, flush=True)

    def predict(scans, seed):
        p = fit_day(scans, seed)
        parts = np.split(p, [f.ns, f.ns+f.nt])
        fc = np.empty((16, len(fc0)))
        for m in range(8):
            subset = np.concatenate([v if m & (1 << j) else np.zeros_like(v)
                                     for j, v in enumerate(parts)])
            H = response(dynamics(subset)) if m else H0
            fc[m] = model_fc(H, href, rn, edges) if m else fc0
            fc[m+8] = np.mean([model_fc(H, h, rn, edges) for _, h in scans], axis=0)
        return fc

    predictions, measured_days = [], []
    for day in range(2):
        preds, actual = [], []
        for i, subject in enumerate(subjects):
            indices = [index[subject, r] for r in RUNS[2*day:2*day+2]]
            scans = [(recording(records[j]), arr(hrs[j])) for j in indices]
            preds.append(predict(scans, 41000+100*day+10*i))
            actual.append(np.mean([measured(y) for y, _ in scans], axis=0))
            print(f"REST{day+1} source fit {i+1}/3 complete", flush=True)
        predictions.append(np.stack(preds, axis=1))
        measured_days.append(np.stack(actual))

    scores, attrs, edge_rows = [], [], []
    for day, direction in enumerate(DIRECTIONS):
        rows, contributions = evaluate(direction, predictions[day], measured_days[day],
                                       measured_days[1-day], train_fc)
        scores.extend(rows)
        attrs.extend(contributions)
        fc = predictions[day]
        delta = fc[15]-fc[0]
        y = measured_days[1-day]-train_fc
        edge_r = (unit(delta.T)*unit(y.T)).sum(1)
        repeat_r = (unit(measured_days[day].T)*unit(y.T)).sum(1)
        pair_error = np.abs(pairs(delta)-pairs(y)).mean(0)
        magnitude = np.stack([np.sqrt(np.mean(pairs(c)**2, axis=0)) for c in shapley(fc)])
        for j, (c, t) in enumerate((c, t) for c in cortex for t in tgt):
            edge_rows.append(dict(direction=direction, cortex=ids[c], striatum=ids[t],
                                  full_r=edge_r[j] if np.isfinite(edge_r[j]) else None,
                                  repeat_r=repeat_r[j] if np.isfinite(repeat_r[j]) else None,
                                  full_pair_mae=pair_error[j],
                                  **{k+"_pair_rms": magnitude[i, j] for i, k in enumerate(NAMES)}))
    write_csv(out/"edge_summary.csv", edge_rows)
    write_csv(out/"score.csv", scores)
    write_csv(out/"attribution.csv", attrs)
    meta = dict(train_subjects=18, validation_subjects=3, test_runs_read=0, group_refit=False,
                source_runs_per_fit=2, frames_per_run=400, prior_sd=args.sd, outer_steps=2,
                supported_sources=len(src), supported_edges=int(f.ne), scoring_edges=len(fc0),
                max_relative_residual=max(residuals), solves=len(residuals),
                max_radius=max(radii), max_relative_tail_energy=max(tails),
                total_backtracks=sum(backtracks), max_optimizer_iterations=max(iterations),
                group_fc_rmse_vs_training_mean=rms(fc0-train_fc))
    (out/"qc.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print("QC", meta, flush=True)
    for row in scores:
        print(f"{row['direction']} {row['arm']:18s} pair_skill={row['pair_skill']:+.6f} "
              f"skill={row['skill']:+.6f} hits={row['hits']}", flush=True)
    for row in attrs:
        print(row["direction"], row["factor"], "pair skill contribution",
              f"{row['pair_skill_contribution']:+.6f}", flush=True)
    print("Completed", out, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sd", type=float, default=.10)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.checkpoint or not args.out_dir or args.threads < 1:
        parser.error("Provide --checkpoint, --out-dir and positive --threads")
    run(args)


if __name__ == "__main__":
    main()
