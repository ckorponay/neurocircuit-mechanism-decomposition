"""Paired counterfactual BOLD FC attribution for the five-node gated world.

Exact Shapley over six disjoint effective parameter blocks, common random
numbers for all coalitions. Receiver-wide versus pairing-specific changes
are patterns in effective strength, NOT separately identifiable factors.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.linalg import expm
from neurocircuit.synthetic.mechanism_world import _convolve, _vascular

BLOCKS=("innovations","strength","lag","recurrent","gate","hemodynamics")


@dataclass
class Profile:
    A: np.ndarray
    C: np.ndarray
    beta: float
    innovation_sd: np.ndarray
    hrf: np.ndarray
    delay: np.ndarray
    amplitude: np.ndarray
    observation_sd: float | np.ndarray


def profile(w, fitted=None):
    if fitted is None:
        return Profile(w.A,w.C,w.beta,w.innovation_sd,w.hrf,w.delay,w.amplitude,w.observation_sd if w.measurement_sd is None else w.measurement_sd)
    return Profile(fitted["A_hat"],fitted["C_hat"],float(fitted["betas_hat"][0]),
        fitted["innovation_sd_hat"],fitted["hrf_supplied"],fitted["delay_supplied"],
        fitted["amplitude_supplied"],fitted.get("observation_sd_hat",w.observation_sd))


def coalitions(a,b):
    mass=[p.C.sum(-1,keepdims=True) for p in (a,b)]
    lag=[np.divide(p.C,m,out=np.zeros_like(p.C),where=m>0) for p,m in zip((a,b),mass)]
    # When mass is zero, the lag profile is not identified. Borrow the other
    # endpoint's lag distribution, preventing an artificial lag change on
    # an edge that only appears/disappears. Both-zero stays zero.
    for j in (0,1):lag[j]=np.where(mass[j]>0,lag[j],lag[1-j])
    profiles=[]
    for mask in range(1<<len(BLOCKS)):
        pick=lambda i:b if mask&(1<<i) else a
        h=pick(5)
        C=mass[bool(mask&2)]*lag[bool(mask&4)]
        profiles.append(Profile(pick(3).A,C,pick(4).beta,pick(0).innovation_sd,
                        h.hrf,h.delay,h.amplitude,h.observation_sd))
    return profiles


def fc(y,edge=(0,2),burn=0):
    x=y[...,edge[0],burn:]; z=y[...,edge[1],burn:]
    x=x-x.mean(-1,keepdims=True);z=z-z.mean(-1,keepdims=True)
    den=np.sqrt((x*x).sum(-1)*(z*z).sum(-1))
    if np.any(den<=0):raise ValueError("undefined FC for constant trace")
    return ((x*z).sum(-1)/den).mean(-1)


def shapley(values):
    v=np.asarray(values)
    n=len(BLOCKS)
    if v.shape!=(2**n,) or not np.isfinite(v).all():
        raise ValueError("need finite values for all coalitions")
    ans=np.zeros(n)
    for i in range(n):
        for m in range(2**n):
            if not m&(1<<i):
                k=m.bit_count()
                ans[i]+=(v[m|(1<<i)]-v[m])/(n*math.comb(n-1,k))
    return ans


def counterfactual_values(profiles,*,tr=1.,seed=0,runs=8,frames=768,edge=(0,2)):
    """Expected FC approximation over paired replicate runs (no observed FC fitting).

    Reject unstable zero-context linearizations rather than silently clip
    coefficients; this check does not certify nonlinear global stability.
    """
    n=profiles[0].A.shape[0]; L=profiles[0].C.shape[-1]; P=len(profiles)
    c=np.stack([p.C for p in profiles])
    beta=np.array([p.beta for p in profiles])
    innovations=np.stack([p.innovation_sd for p in profiles])
    ads=[];bds=[]
    for p in profiles:
        ad=expm(p.A*tr)
        bd=np.linalg.solve(p.A,ad-np.eye(n))
        comp=np.zeros((n*L,n*L))
        blocks=[bd@p.C[:,:,k].T for k in range(L)];blocks[0]+=ad
        comp[:n]=np.concatenate(blocks,axis=1)
        comp[n:,:-n]=np.eye(n*(L-1))
        if max(abs(np.linalg.eigvals(comp)))>=1:
            raise ValueError("unstable zero-context counterfactual")
        ads.append(ad);bds.append(bd)
    ad,bd=np.stack(ads),np.stack(bds)
    warm=max(48,int(np.ceil(40/tr)))
    rng=np.random.default_rng(seed)
    x=np.zeros((P,runs,n,frames+warm))
    eps=rng.standard_normal((runs,n,frames+warm))
    for t in range(x.shape[-1]-1):
        ix=t-np.arange(L)
        hist=x[:,:,:,np.maximum(ix,0)]*(ix>=0)
        g=np.exp(1.5*np.tanh(beta[:,None]*np.tanh(x[:,:,3,t])/1.5))
        u=np.einsum("pijl,pbil->pbj",c,hist)
        u[:,:,2]+=(g-1)*np.einsum("pl,pbl->pb",c[:,0,2],hist[:,:,0])
        x[:,:,:,t+1]=(np.einsum("pij,pbj->pbi",ad,x[:,:,:,t])
                        +np.einsum("pij,pbj->pbi",bd,u)
                        +eps[None,:,:,t]*innovations[:,None,:]*np.sqrt(tr))
    x=x[...,warm:]
    if not np.isfinite(x).all() or np.abs(x).max()>1e4:
        raise ValueError("divergent nonlinear counterfactual")
    t=np.arange(frames)*tr
    phases=rng.uniform(0,2*np.pi,(runs,2))
    sys=np.sin(2*np.pi*.035*t+phases[:,0,None])+.55*np.sin(2*np.pi*.075*t+phases[:,1,None])
    noise=rng.standard_normal((runs,n,frames))
    y=np.stack([_convolve(z,p.hrf)+_vascular(sys,p.delay,p.amplitude,tr)
                +np.asarray(p.observation_sd).reshape(1,-1,1)*noise for z,p in zip(x,profiles)])
    return fc(y,edge=edge,burn=profiles[0].hrf.shape[-1]-1)


def attribute(a,b,**kw):
    v=counterfactual_values(coalitions(a,b),**kw)
    return {"baseline_fc":float(v[0]),"changed_fc":float(v[-1]),
            "delta_fc":float(v[-1]-v[0]),"components":dict(zip(BLOCKS,shapley(v))),
            "coalition_fc":v}
