"""Privileged static circuit diagnostic: unknown diagonal Q/R, fixed true A/C.

Exact Gaussian EM on training BOLD, not a fair jointly learned model.
This isolates whether noise recovery is possible at all with known circuit.
No neural states or true noise values enter calibration or EM.
"""
from pathlib import Path
import argparse,csv
import numpy as np
from scipy.linalg import expm
from neurocircuit.inference.gaussian_persistent import smooth_gaussian,transition_blocks
from neurocircuit.inference.noise_calibration import calibrate_spectra,shift_hrf
from neurocircuit.synthetic.gated_world import generate_gated
from neurocircuit.synthetic.mechanism_world import _vascular


def run(out,*,seeds=3,iterations=20,frames=192):
    rows=[]
    for seed in range(seeds):
        w=generate_gated("no_gate",seed=seed,runs=6,frames=frames,heterogeneous_observation=True)
        y=w.y-_vascular(w.systemic,w.delay,w.amplitude,w.tr)
        ad=expm(w.A*w.tr);bd=np.linalg.solve(w.A,ad-np.eye(len(ad)));blocks=transition_blocks(ad,bd,w.C)
        W=np.concatenate([np.eye(len(ad)),-blocks.transpose(1,0,2).reshape(len(ad),-1)],1)
        for condition,h in [("known",w.hrf),("regional_shift",shift_hrf(w.hrf,np.array([0.,0.,1.,-1.,0.]),w.tr))]:
            cal=calibrate_spectra(y[:4],h)
            q,r=cal.process_var.copy(),cal.observation_var.copy()
            ll=[]
            for it in range(iterations+1):
                post=smooth_gaussian(y[:4],blocks,h,q,r)
                ll.append(post.log_likelihood)
                if it in (0,iterations):
                    test=smooth_gaussian(y[4:],blocks,h,q,r)
                    sd=np.sqrt(test.covariance.diagonal().reshape(frames,len(ad)).T)
                    start=h.shape[-1]-1;sl=slice(start,-start)
                    cover=float((np.abs(w.x[4:]-test.mean)<=1.645*sd[None])[...,sl].mean())
                    for ri in range(len(ad)):
                        rows.append(dict(seed=seed,condition=condition,iteration=it,region=ri,
                            process_sd_hat=np.sqrt(q[ri]/w.tr),process_sd_true=w.innovation_sd[ri],
                            observation_sd_hat=np.sqrt(r[ri]),observation_sd_true=w.measurement_sd[ri],
                            conditional_90_coverage=cover,
                            training_loglike=post.log_likelihood,
                            heldout_loglike=test.log_likelihood))
                if it<iterations:
                    q=np.maximum(((W@post.transition_moment)*W).sum(1),1e-8)
                    r=np.maximum(post.observation_residual_var,1e-8)
            print(seed,condition,"loglike gain",ll[-1]-ll[0],flush=True)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True);p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--iterations",type=int,default=20);p.add_argument("--frames",type=int,default=192)
    a=p.parse_args();run(a.out,seeds=a.seeds,iterations=a.iterations,frames=a.frames)
