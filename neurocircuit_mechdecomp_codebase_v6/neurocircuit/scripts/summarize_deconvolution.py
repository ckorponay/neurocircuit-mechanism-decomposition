"""Aggregate experimental NMD inference results without subject identifiers."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from neurocircuit.atlas.public150 import rois150


def empirical(path):
    path=Path(path)
    cfg=json.loads((path/"config.json").read_text())
    with (path/"metrics.csv").open() as f: rows=list(csv.DictReader(f))
    def mean(split,key):
        vs=[float(r[key]) for r in rows if r["split"]==split and r.get(key)]
        return float(np.mean(vs)) if vs else None
    rois=rois150()
    groups=lambda f:[i for i,r in enumerate(rois) if f(r)]
    cort=groups(lambda r:r.group=="C");striatum=groups(lambda r:r.group=="S")
    limbic=groups(lambda r:r.group=="C" and "_Limbic_" in r.source_label)
    motor=groups(lambda r:r.group=="C" and "_SomMot_" in r.source_label)
    shell=groups(lambda r:r.group=="S" and "NAcShell" in r.roi_id)
    put=groups(lambda r:r.group=="S" and "PutDP" in r.roi_id)
    cau=groups(lambda r:r.group=="S" and "CauDA" in r.roi_id)
    # This is a group model: the persistent kernel is shared across all runs.
    with np.load(path/"run-00000.npz",allow_pickle=False) as z:
        if z["roi_ids"].tolist()!=[r.roi_id for r in rois]:raise ValueError("ROI order mismatch")
        c=z["effective_kernel"].sum(-1)
    ipsi=np.mean([c[i,j] for i in cort for j in striatum if rois[i].hemisphere==rois[j].hemisphere])
    contra=np.mean([c[i,j] for i in cort for j in striatum if rois[i].hemisphere!=rois[j].hemisphere])
    lsh,lput,mp,mca=[float(c[np.ix_(a,b)].mean()) for a,b in [(limbic,shell),(limbic,put),(motor,put),(motor,cau)]]
    ratio=lambda a,b: float(a/b) if b>0 else None
    sol=cfg.get("solver_history",[])
    return dict(run=path.name,mode=cfg["mode"],estimator=cfg["estimator"],
        regularization=cfg.get("regularization"),dynamics_weight=cfg.get("dynamics_weight"),
        seed=cfg["seed"],split_seed=cfg["split_seed"],steps=cfg["steps"],
        train_runs=sum(r["split"]=="train" for r in rows),
        validation_runs=sum(r["split"]=="validation" for r in rows),
        test_runs=sum(r["split"]=="test" for r in rows),
        validation_prefix_mse=mean("validation","prefix6_mse"),test_prefix_mse=mean("test","prefix6_mse"),
        validation_striatum_prefix_mse=mean("validation","prefix6_striatum_mse"),
        test_striatum_prefix_mse=mean("test","prefix6_striatum_mse"),
        test_ar_prefix_mse=mean("test","prefix6_ar_mse"),test_striatum_ar_prefix_mse=mean("test","prefix6_striatum_ar_mse"),
        test_reconstruction_mse=mean("test","bold_reconstruction_mse"),test_state_acf=mean("test","state_acf"),
        limbic_shell_mean=lsh,limbic_putdp_mean=lput,limbic_ratio=ratio(lsh,lput),
        motor_putdp_mean=mp,motor_cauda_mean=mca,motor_ratio=ratio(mp,mca),
        ipsi_mean=float(ipsi),contra_mean=float(contra),ipsi_ratio=ratio(ipsi,contra),
        shell_top_left=rois[max(cort,key=lambda i:c[i,shell[0]])].source_label,
        shell_top_right=rois[max(cort,key=lambda i:c[i,shell[1]])].source_label,
        cg_solves=len(sol),cg_converged=sum(z["converged"] for z in sol))


def attribution(path):
    path=Path(path);cfg=json.loads((path/"config.json").read_text())
    with (path/"attribution.csv").open() as f: rows=list(csv.DictReader(f))
    return [dict(run=path.name,regularization=cfg["regularization"],dynamics_weight=cfg["dynamics_weight"],
        independent_subjects=cfg.get("independent_subjects",False),hemodynamics=cfg.get("hemodynamics","known"),**{
        k:v for k,v in r.items() if k not in ("independent_subjects","hemodynamics")}) for r in rows]


def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--empirical",nargs="*",default=[])
    p.add_argument("--fc",nargs="*",default=[])
    p.add_argument("--out-dir",required=True)
    a=p.parse_args();out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if a.empirical:write(out/"empirical_inference.csv",[empirical(d) for d in a.empirical])
    if a.fc:write(out/"synthetic_fc_attribution.csv",[r for d in a.fc for r in attribution(d)])

if __name__=="__main__":main()
