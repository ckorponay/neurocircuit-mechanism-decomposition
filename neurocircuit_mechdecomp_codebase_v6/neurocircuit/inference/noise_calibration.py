"""Training-only regional noise calibration for fixed local HRFs.

Independent AR(1) marginal spectra are used only to initialize diagonal Q/R.
This approximates the marginal projected circuit, not the circuit itself.
The spectral likelihood cannot identify HRF latency from BOLD.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal.windows import dpss
import torch


@dataclass
class NoiseCalibration:
    process_var: np.ndarray
    observation_var: np.ndarray
    rho: np.ndarray
    observed_var: np.ndarray
    objective: np.ndarray
    at_grid_boundary: np.ndarray


def calibrate_spectra(y, hrf, *, rho_grid=None, ratio_grid=None, chunk=8):
    """Approximate profiled multitaper Whittle likelihood on training runs.

    y [run,region,time] is already in the units used for inference, with
    any systemic contribution subtracted. hrf [R,K] or [B,R,K].
    Fit S_y(w) = q |H(w)|² / |1-rho exp(-iw)|² + r, jointly across
    runs with their own HRFs. q is per-sample innovation variance, r
    is white measurement variance. DPSS window leakage is included.
    Initial HRF transient and DC/lowest bin excluded. No true states,
    measurement noise, anatomical contrast or held-out scans are used.
    """
    y=np.asarray(y,dtype=np.float64);h=np.asarray(hrf,dtype=np.float64)
    if y.ndim!=3 or h.ndim not in (2,3) or not np.isfinite(y).all() or not np.isfinite(h).all():
        raise ValueError("invalid spectra inputs")
    B,R,T=y.shape
    if h.ndim==2:h=np.broadcast_to(h[None],(B,*h.shape))
    if h.shape[:2]!=(B,R) or h.shape[-1]<1 or T-h.shape[-1]<32 or T-h.shape[-1]+1<h.shape[-1]:
        raise ValueError("HRF mismatch or too few observations")
    if np.any(np.abs(h).sum(-1)<=1e-12):raise ValueError("zero HRF")
    rho=np.array(rho_grid if rho_grid is not None else
                 [-.35,-.1,0.,.2,.4,.55,.67,.76,.83,.89,.93,.96,.98])
    eta=np.array(ratio_grid if ratio_grid is not None else np.geomspace(1e-4,1e2,25))
    if not len(rho) or not len(eta) or np.any(np.abs(rho)>=1) or np.any(eta<=0) or chunk<1:
        raise ValueError("invalid spectral search")
    clean=y[...,h.shape[-1]-1:]
    clean=clean-clean.mean(-1,keepdims=True)
    L=clean.shape[-1]
    if np.any(clean.var(-1).mean(0)<=1e-12):raise ValueError("constant training parcel")
    tap=dpss(L,2.5,Kmax=4,sym=False)
    tap=tap/np.linalg.norm(tap,axis=-1,keepdims=True)
    period=np.mean(np.abs(np.fft.rfft(clean[:,:,None,:]*tap))**2,axis=2)
    window=np.mean(np.abs(np.fft.fft(tap))**2,axis=0)/L
    window_fft=np.fft.fft(window)
    omega=2*np.pi*np.fft.fftfreq(L)
    ar=1/(1+rho[:,None]**2-2*rho[:,None]*np.cos(omega))
    H2=np.abs(np.fft.fft(h,n=L,axis=-1))**2
    # Exclude low-frequency bins most affected by sample demeaning and
    # Nyquist (single real degree of freedom).
    mask=np.arange(2,(L+1)//2)
    obsvar=clean.var(-1).mean(0)
    result=[np.empty(R) for _ in range(4)]
    boundary=np.empty(R,dtype=bool)
    for start in range(0,R,chunk):
        stop=min(start+chunk,R)
        spec=H2[:,start:stop,None,:]*ar[None,None,:,:]
        spec=np.fft.ifft(np.fft.fft(spec,axis=-1)*window_fft,axis=-1).real[...,mask].clip(min=0.)
        # [run,region,rho,ratio,frequency]
        shape=spec[:,:,:,None,:]+eta[None,None,None,:,None]
        P=period[:,start:stop,None,None,mask]
        q=(P/shape).mean((0,4)).clip(min=1e-12)
        nll=np.log(shape).mean((0,4))+np.log(q)+1.
        n=stop-start
        ii,jj=np.unravel_index(nll.reshape(n,-1).argmin(1),(len(rho),len(eta)))
        k=np.arange(n)
        qv=q[k,ii,jj];rv=qv*eta[jj]
        for arr,v in zip(result,(qv,rv,rho[ii],nll[k,ii,jj])):arr[start:stop]=v
        boundary[start:stop]=(ii==0)|(ii==len(rho)-1)|(jj==0)|(jj==len(eta)-1)
    return NoiseCalibration(result[0],result[1],result[2],obsvar,result[3],boundary)


def bounded_variances(q,r,scale):
    """Explicit numerical guardrails tied to observed training variance."""
    q=torch.as_tensor(q);r=torch.as_tensor(r).to(q);scale=torch.as_tensor(scale).to(q)
    if not torch.isfinite(q).all() or not torch.isfinite(r).all() or not torch.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("invalid noise estimates/scale")
    return (torch.minimum(torch.maximum(q,scale*1e-5),scale*100.),
            torch.minimum(torch.maximum(r,scale*1e-5),scale*2.))


@torch.no_grad()
def posterior_moments(model, mean, draws, y, route, *, tr_seconds, hrf_kernel,
                      dynamics_mask, burn, **vascular):
    """Expected residual variances conditional on a frozen circuit/HRF.

    Antithetic draws are represented explicitly by the caller. Measurement
    residual variance includes posterior state uncertainty, not just the
    squared residual of the posterior mean. Exclude initial HRF transient
    and terminal HRF-length frames from calibration.
    """
    from neurocircuit.training.losses import latent_dynamics_loss
    if draws.ndim!=4 or draws.shape[1:]!=mean.shape or y.shape!=mean.shape:
        raise ValueError("posterior samples must be [draw,B,R,T]")
    T=y.shape[-1]; tail=hrf_kernel.shape[-1]-1
    stop=T-tail if T-burn-tail>=16 else T
    ds=[];os=[]
    for x in draws:
        _,d=latent_dynamics_loss(model,x,route,tr_seconds=tr_seconds,dynamics_mask=dynamics_mask,
                                 burn_in=burn,return_details=True)
        ds.append(d["residual"][...,burn:stop-1].square().mean((0,2)))
        obs=model.observe_latent(x,hrf_kernel=hrf_kernel,tr_seconds=tr_seconds,
                                  y_observed=y,**vascular)
        os.append(obs["residual"][...,burn:stop].square().mean((0,2)))
    return torch.stack(ds).mean(0),torch.stack(os).mean(0)


def shift_hrf(kernel, seconds, tr):
    """Fractional local HRF shift; no circular wrapping, preserve L1 gain.

    An externally nominated sensitivity assumption, not estimated uncertainty.
    Shift can be scalar or region-specific [R] ([B,R] for batched kernels).
    """
    if tr<=0 or not np.isfinite(tr) or not np.isfinite(seconds).all():raise ValueError("invalid HRF shift")
    h=np.asarray(kernel,dtype=float);s=np.broadcast_to(np.asarray(seconds,dtype=float),h.shape[:-1])
    t=np.arange(h.shape[-1]);out=np.empty_like(h)
    for ix in np.ndindex(h.shape[:-1]):
        out[ix]=np.interp(t-s[ix]/tr,t,h[ix],left=0.,right=0.)
    norm=np.abs(out).sum(-1,keepdims=True)
    if np.any(norm<=1e-12):raise ValueError("shift removes HRF mass")
    return (out/norm*np.abs(h).sum(-1,keepdims=True)).astype(np.asarray(kernel).dtype)
