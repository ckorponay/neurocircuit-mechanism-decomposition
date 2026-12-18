"""Collect aggregate noise-calibration pilot results without participant IDs."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from neurocircuit.scripts.summarize_deconvolution import empirical,attribution,write
from neurocircuit.atlas.public150 import rois150


def summarize(empirical_dirs,fc_dirs,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if empirical_dirs:
        a=[empirical(p) for p in empirical_dirs]
        write(out/"empirical_inference.csv",a)
        rows=[]
        for p in empirical_dirs:
            c=json.loads((Path(p)/"config.json").read_text())
            n=c.get("noise_calibration")
            if n is None:continue
            for i,roi in enumerate(rois150()):
                rows.append(dict(run=Path(p).name,roi=roi.roi_id,group=roi.group,
                    initial_process_var=n["initial_process_var"][i],
                    initial_observation_var=n["initial_observation_var"][i],
                    process_var=n["process_var"][i],observation_var=n["observation_var"][i],
                    observation_process_ratio=n["observation_var"][i]/n["process_var"][i],
                    spectral_rho=n["spectral_rho"][i],grid_boundary=n["spectral_grid_boundary"][i]))
        if rows:write(out/"empirical_noise_by_roi.csv",rows)
    if fc_dirs:
        write(out/"synthetic_attribution.csv",[r for p in fc_dirs for r in attribution(p)])
        metrics=[];nr=[]
        for p in map(Path,fc_dirs):
            c=json.loads((p/"config.json").read_text())
            with (p/"metrics.csv").open() as f:
                for r in csv.DictReader(f):
                    metrics.append(dict(run=p.name,heterogeneous_observation=c.get("heterogeneous_observation",False),**r))
                    zpath=p/(r["scenario"]+".npz")
                    with np.load(zpath,allow_pickle=False) as z:
                        for k in range(len(z["innovation_sd_hat"])):
                            nr.append(dict(run=p.name,seed=r["seed"],scenario=r["scenario"],region=k,
                                process_sd_true=z["innovation_sd_true"][k],process_sd_hat=z["innovation_sd_hat"][k],
                                observation_sd_true=z["observation_sd_true"][k],observation_sd_hat=z["observation_sd_hat"][k]))
        write(out/"synthetic_metrics.csv",metrics);write(out/"synthetic_noise_by_roi.csv",nr)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--empirical",nargs="*",default=[]);p.add_argument("--fc",nargs="*",default=[])
    p.add_argument("--out-dir",required=True)
    a=p.parse_args();summarize(a.empirical,a.fc,a.out_dir)
