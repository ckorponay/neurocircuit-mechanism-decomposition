"""Positive anatomically indexed effective lag kernel.

The directly optimized parameter is a nonnegative continuous input coefficient
mass on a fixed grid of physical delays. It is not a biological gain ×
efficacy factorization. Input B_c must be identity because routed values
already include the effective input scale.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F
from neurocircuit.models.pathway_modulation import ThirdRegionGate


class PersistentLagKernel(nn.Module):
    def __init__(self, n_regions: int, max_lag_seconds: float, anchor_seconds: float = 1.,
                 modulator_triplets=None):
        super().__init__()
        if n_regions < 1 or max_lag_seconds < 0 or anchor_seconds <= 0:
            raise ValueError("invalid persistent lag grid")
        self.n_regions = int(n_regions)
        self.modulation = (ThirdRegionGate(n_regions,modulator_triplets)
                           if modulator_triplets is not None else None)
        n_anchors = int(math.ceil(max_lag_seconds / anchor_seconds)) + 1
        self.register_buffer("anchor_lag_seconds",torch.linspace(0.,max_lag_seconds,n_anchors))
        self.coefficients = nn.Parameter(torch.full((n_regions,n_regions,n_anchors),
                                        .1/(n_regions*n_anchors)))

    @torch.no_grad()
    def initialize_(self, mask: torch.Tensor, initial_gain: float = .1):
        """Initialize once before fitting; do not call after loading a checkpoint."""
        if initial_gain < 0 or mask.shape != self.coefficients.shape[:2]:
            raise ValueError("invalid initial gain or routing mask")
        m = mask.to(device=self.coefficients.device,dtype=torch.bool).to(self.coefficients.dtype)
        k = self.coefficients.shape[2]
        c = initial_gain*m[:,:,None]/(m.sum(0)[None,:,None].clamp_min(1)*k)
        self.coefficients.copy_(c.expand_as(self.coefficients))

    @torch.no_grad()
    def project_(self):
        """Call after optimizer.step(): projected optimization permits exact zeros."""
        self.coefficients.clamp_(min=0.)

    def effective_kernel(self, mask: torch.Tensor, lag_seconds: torch.Tensor) -> torch.Tensor:
        """Mass-conserving interpolation to the run's sampled physical lag grid.

        An anchor's coefficient is split linearly between adjacent sample
        delays. At the upper boundary an unavailable delay is assigned to the
        largest available sampled delay. At identical grids this is identity.
        This preserves total coefficient mass, not exact cross-TR dynamics.
        """
        if mask.shape != self.coefficients.shape[:2] or lag_seconds.ndim != 1 or not lag_seconds.numel():
            raise ValueError("invalid persistent mask or lag grid")
        c = self.coefficients.clamp_min(0.) * mask.to(device=self.coefficients.device,dtype=torch.bool)[:,:,None]
        grid = lag_seconds.to(self.coefficients)
        L = len(grid)
        if L == 1:
            return c.sum(-1,keepdim=True)
        anchors = self.anchor_lag_seconds.to(c).clamp(min=grid[0],max=grid[-1])
        hi = torch.searchsorted(grid.contiguous(),anchors.contiguous()).clamp(1,L-1)
        lo = hi-1
        frac = (anchors-grid[lo])/(grid[hi]-grid[lo])
        transfer = (F.one_hot(lo,L).to(c)*(1-frac[:,None])
                    + F.one_hot(hi,L).to(c)*frac[:,None])
        return torch.einsum("ija,al->ijl",c,transfer)

    def forward(self, x_windows: torch.Tensor, mask: torch.Tensor,
                lag_seconds: torch.Tensor, *, return_pi: bool = False) -> dict:
        if x_windows.ndim != 4 or x_windows.shape[1] != self.n_regions:
            raise ValueError("expected [batch,region,time,lag]")
        B,R,T,L = x_windows.shape
        if L != lag_seconds.numel():
            raise ValueError("lag/window mismatch")
        C = self.effective_kernel(mask,lag_seconds)
        # Continuous input B_c is identity. C is the actual directly routed
        # coefficient, so no gain is multiplied a second time.
        drive = torch.einsum("ijl,bitl->bjt",C,x_windows)
        gain = C.sum((0,2))
        q = C/gain[None,:,None].clamp_min(1e-12)
        mass = q.sum(-1)
        conditional = q/mass[:,:,None].clamp_min(1e-12)
        valid = mass>0
        centroid = (conditional*lag_seconds.to(C)).sum(-1)
        peak = lag_seconds.to(C)[conditional.argmax(-1)]
        entropy = -(conditional*conditional.clamp_min(1e-12).log()).sum(-1)
        concentration = 1-entropy/math.log(max(L,2))
        def expand_edge(v):
            return v.unsqueeze(0).expand(B,-1,-1)
        def valid_edge(v):
            return expand_edge(v.masked_fill(~valid,float("nan")))
        # Sparse contribution summaries without materializing [B,T,R,R,L].
        mean = C.new_zeros((B,R,R))
        rms = C.new_zeros((B,R,R))
        m = mask.to(device=C.device,dtype=torch.bool)
        for j in range(R):
            src = m[:,j].nonzero(as_tuple=False).flatten()
            if src.numel():
                contrib = (x_windows[:,src,:,:]*C[src,j,:][None,:,None,:]).sum(-1)
                mean[:,src,j] = contrib.mean(-1)
                rms[:,src,j] = contrib.square().mean(-1).sqrt()
        gates = None
        if self.modulation is not None:
            # Only modulate the named pair's own input, before aggregation.
            # A gate cannot create an additive projection or an off-mask edge.
            gates = self.modulation(x_windows[...,0],m)
            src,tgt = self.modulation.edges.T
            base = (x_windows[:,src,:,:]*C[src,tgt,:][None,:,None,:]).sum(-1)
            gated = base*gates
            drive = drive.index_add(1,tgt,gated-base)
            mean[:,src,tgt] = gated.mean(-1)
            rms[:,src,tgt] = gated.square().mean(-1).sqrt()
        out = dict(drive=drive,edge_mass=expand_edge(mass),
                   edge_drive_mean=mean,edge_drive_rms=rms,
                   edge_lag_centroid_seconds=valid_edge(centroid),
                   edge_lag_peak_seconds=valid_edge(peak),
                   edge_lag_concentration=valid_edge(concentration),
                   effective_kernel=C,target_effective_gain=gain)
        if gates is not None:
            out.update(modulated_edges=self.modulation.edges, edge_gate=gates,
                       modulator_triplets=self.modulation.triplets,
                       modulator_beta=self.modulation.beta)
        if return_pi:
            # Baseline relative allocation, not effective coefficients. To
            # reconstruct gated drive, additionally apply pathway-specific gates.
            out["pi"] = q.transpose(0,1)[None,None].expand(B,T,R,R,L)
        return out
