"""Independent joint circuit/observation benchmark with active third-region modulation.

The baseline has an active gate. Each intervention changes one mechanism
while keeping the other parameters and stochastic innovations paired.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from neurocircuit.synthetic.mechanism_world import _impulse_hrf, _convolve, _vascular

N=5
TRIPLET=(3,0,2)
SCENARIOS=("baseline","null","gating","source","modulator","pathway","receiver","lag","additive","recurrent","vascular","no_gate","scale_alias","combined","measurement")


@dataclass
class GatedWorld:
    scenario: str
    tr: float
    lag_seconds: np.ndarray
    route: np.ndarray
    dynamics: np.ndarray
    A: np.ndarray
    C: np.ndarray
    beta: float
    x: np.ndarray
    y: np.ndarray
    hrf: np.ndarray
    systemic: np.ndarray
    delay: np.ndarray
    amplitude: np.ndarray
    innovation_sd: np.ndarray
    observation_sd: float
    measurement_sd: np.ndarray | None = None


def generate_gated(scenario="baseline",*,seed=0,runs=6,frames=192,tr=1.,
                   observation_sd=.03,receiver_noise=.06,heterogeneous_observation=False):
    if (scenario not in SCENARIOS or runs<3 or frames<32 or tr<=0 or tr>2
            or receiver_noise<0 or observation_sd<0):
        raise ValueError("invalid simulation settings")
    rng=np.random.default_rng(seed)
    grid=np.arange(int(np.floor(6/tr+1e-9))+1)*tr
    L=len(grid)
    C=np.zeros((N,N,L))
    li=lambda sec:int(np.argmin(abs(grid-sec)))
    C[0,2,li(2)]=.32
    C[1,2,li(4)]=.20
    C[3,2,li(1)]=.12
    C[0,4,li(4)]=.15
    C[1,4,li(2)]=.25
    route=C.sum(-1)>0
    beta=.8
    dyn=np.zeros((N,N),dtype=bool)
    dyn[2,4]=dyn[4,2]=True
    A=np.zeros((N,N))
    A[4,2]=.07
    A[2,4]=.06
    innov=np.array([.50,.48,receiver_noise,.62,receiver_noise])
    delay=np.linspace(.2,1.8,N)
    amp=np.linspace(.10,.22,N)
    offsets=np.linspace(0.,1.1,N)
    if scenario=="gating": beta=1.4
    elif scenario=="no_gate": beta=0.
    elif scenario=="source": innov[0]*=.5
    elif scenario=="modulator": innov[3]*=.5
    elif scenario=="pathway": C[0,2]*=.4
    elif scenario=="receiver": C[:,2]*=.4
    elif scenario=="lag":
        C[0,2]=0.
        C[0,2,li(6)]=.32
    elif scenario=="additive": C[3,2,li(1)]=.30
    elif scenario=="recurrent": A[4,2]+=.15
    elif scenario=="vascular":
        delay[2]+=2.
        amp[2]*=1.8
        offsets[2]+=1.5
    elif scenario=="combined":
        # Multiple coexisting mechanisms, including a changed wind/gate.
        innov[0]*=.7
        C[0,2]=0.
        C[0,2,li(5)]=.20
        beta=1.4
        A[4,2]+=.08
        delay[2]+=1.
        amp[2]*=1.4
        offsets[2]+=.75
    elif scenario=="scale_alias":
        # Conceptual receiver gain x2 and incoming absolute pathway efficacy /2.
        # The effective C is exactly unchanged, as is the third-region gate.
        C[:,2]=(C[:,2]*.5)*2.
    A-=np.diag(np.abs(A).sum(1)+np.array([.4,.5,.55,.47,.5]))
    ad=expm(A*tr)
    bd=np.linalg.solve(A,ad-np.eye(N))
    warm=max(48,int(np.ceil(40/tr)))
    x=np.zeros((runs,N,frames+warm))
    eps=rng.standard_normal(x.shape)
    for t in range(x.shape[-1]-1):
        ix=t-np.arange(L)
        hist=x[:,:,np.maximum(ix,0)]*(ix[None,None,:]>=0)
        g=np.exp(1.5*np.tanh(beta*np.tanh(x[:,3,t])/1.5))
        u=np.einsum("ijl,bil->bj",C,hist)
        u[:,2]+=(g-1)*np.einsum("l,bl->b",C[0,2],hist[:,0])
        x[:,:,t+1]=x[:,:,t]@ad.T+u@bd.T+eps[:,:,t]*innov*np.sqrt(tr)
    x=x[:,:,warm:]
    h=_impulse_hrf(tr,offsets)
    t=np.arange(frames)*tr
    phases=rng.uniform(0,2*np.pi,(runs,2))
    systemic=np.sin(2*np.pi*.035*t+phases[:,0,None])
    systemic+=.55*np.sin(2*np.pi*.075*t+phases[:,1,None])
    measurement_sd=np.full(N,observation_sd)
    if heterogeneous_observation:measurement_sd*=np.array([.5,1.,2.,.75,1.5])
    if scenario=="measurement":measurement_sd[2]*=2.5
    y=_convolve(x,h)+_vascular(systemic,delay,amp,tr)+measurement_sd[None,:,None]*rng.standard_normal(x.shape)
    return GatedWorld(scenario,tr,grid,route,dyn,A,C,beta,x,y,h,systemic,delay,amp,innov,observation_sd,measurement_sd)
