"""Regularized anatomy-masked linear BOLD VAR comparator, selected on validation."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from neurocircuit.atlas.public150 import rois150,masks150
from neurocircuit.data.public import load_run,subject_split,contiguous_window

def norm(x,stop=None):
    a=x[:,:stop]
    sd=a.std(1,keepdims=True,ddof=1)
    if np.any(sd<=1e-8):raise ValueError("Constant parcel in normalization interval")
    return (x-a.mean(1,keepdims=True))/sd

def run(paths,out,*,seed=0,alphas=(.01,.1,1.,10.,100.)):
    r=[load_run(p) for p in paths];rois=rois150();ids=[q.roi_id for q in rois]
    for x in r:x.validate(ids)
    if any(not np.isclose(x.tr_seconds,2.) for x in r):
        raise ValueError("This matched comparator expects 2-second TR")
    raw=[x.timeseries[:,contiguous_window(x,0,48)].astype("float64") for x in r]
    data=[norm(x) for x in raw];splits=subject_split(r,seed)
    nt=4;burn=4
    windows=lambda x:np.stack([x[:,burn-k:-1-k] for k in range(nt)],axis=-1).transpose(1,0,2).reshape(x.shape[1]-burn-1,-1)
    X=[windows(x) for x in data];Y=[x[:,burn+1:].T for x in data]
    tx=np.concatenate([x for x,s in zip(X,splits) if s=="train"])
    ty=np.concatenate([y for y,s in zip(Y,splits) if s=="train"])
    mask=masks150()[1].copy();mask[:100,:100]=True;np.fill_diagonal(mask,True)
    W=np.zeros((len(alphas),150,150*nt))
    for j in range(150):
        idx=np.flatnonzero(np.repeat(mask[:,j],nt))
        a=tx[:,idx]
        # alpha scales the per-sample Gram matrix, rather than depending on n.
        eig,U=eigh(a.T@a/len(a),check_finite=False)
        q=U.T@(a.T@ty[:,j]/len(a))
        for k,alpha in enumerate(alphas):
            W[k,j,idx]=U@(q/(eig.clip(min=0)+alpha))
    val=[i for i,s in enumerate(splits) if s=="validation"]
    err=[float(np.mean([np.mean((X[i]@w.T-Y[i])**2) for i in val])) for w in W]
    k=int(np.argmin(err));w=W[k];ss=np.arange(100,120)
    rows=[]
    for i,(rec,split) in enumerate(zip(r,splits)):
        d=X[i]@w.T-Y[i]
        row=dict(subject=rec.subject_id,split=split,alpha=alphas[k],mse=float(np.mean(d*d)),
                 striatum_mse=float(np.mean(d[:,ss]**2)))
        if split!="train":
            errors=[]
            for anchor in sorted({raw[i].shape[-1]//2,raw[i].shape[-1]*3//4,raw[i].shape[-1]-12}):
                z=norm(raw[i],anchor)
                h=z[:,anchor-nt:anchor].copy();pred=[]
                for _ in range(6):
                    y=w@h[:,::-1].reshape(-1);pred.append(y);h=np.column_stack((h[:,1:],y))
                e=np.stack(pred,axis=1)-z[:,anchor:anchor+6]
                errors.append([np.mean(e**2),np.mean(e[ss]**2)])
            row["prefix6_mse"],row["prefix6_striatum_mse"]=map(float,np.mean(errors,axis=0))
        rows.append(row)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (out/"metrics.csv").open("w",newline="") as f:
        z=csv.DictWriter(f,fieldnames=keys);z.writeheader();z.writerows(rows)
    (out/"config.json").write_text(json.dumps(dict(alphas=alphas,validation_mse=err,chosen_alpha=alphas[k],split_seed=seed),indent=2)+"\n")
    np.save(out/"coefficients.npy",w)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",required=True);p.add_argument("--out-dir",required=True);p.add_argument("--seed",type=int,default=0)
    a=p.parse_args();run(sorted(Path(a.runs).glob("*.npz")),a.out_dir,seed=a.seed)
