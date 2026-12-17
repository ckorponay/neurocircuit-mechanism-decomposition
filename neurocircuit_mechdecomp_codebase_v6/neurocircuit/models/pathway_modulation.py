"""Experimental explicit third-region gating of directed pathway transmission.

Each candidate is (modulator, source, target). Gates are applied to a
specific source contribution before input aggregation at the target.
Zero modulator activity defines the persistent-kernel reference. No direct
anatomical path is added by declaring a modulatory triplet.
"""
from __future__ import annotations
import torch
from torch import nn


class ThirdRegionGate(nn.Module):
    def __init__(self,n_regions,triplets,*,log_gain_bound=1.5,context_scale=1.):
        super().__init__()
        triples = [tuple(int(i) for i in triple) for triple in triplets]
        if (not triples or len(set(triples))!=len(triples) or
                any(len(t)!=3 or len(set(t))!=3 or min(t)<0 or max(t)>=n_regions for t in triples)):
            raise ValueError("triplets must be unique distinct (modulator,source,target) ROI indices")
        if log_gain_bound<=0 or context_scale<=0:
            raise ValueError("gate scale and log bound must be positive")
        self.n_regions=int(n_regions)
        self.log_gain_bound=float(log_gain_bound)
        self.context_scale=float(context_scale)
        edges=sorted({(i,j) for k,i,j in triples})
        self.register_buffer("triplets",torch.tensor(triples,dtype=torch.long))
        self.register_buffer("edges",torch.tensor(edges,dtype=torch.long))
        self.register_buffer("edge_index",torch.tensor([edges.index((i,j)) for k,i,j in triples],dtype=torch.long))
        # Identity gate at initialization; beta can facilitate or suppress.
        self.beta=nn.Parameter(torch.zeros(len(triples)))

    def forward(self,x,route_mask):
        """x [B,R,T], return positive gates [B,E,T] on the named pathways."""
        if x.ndim!=3 or x.shape[1]!=self.n_regions or route_mask.shape!=(self.n_regions,self.n_regions):
            raise ValueError("invalid gate input or anatomy mask")
        src,tgt=self.edges.T
        if not bool(route_mask.to(device=x.device,dtype=torch.bool)[src,tgt].all()):
            raise ValueError("every modulated pathway must be allowed by the routing mask")
        ctx=torch.tanh(x[:,self.triplets[:,0],:]/self.context_scale)
        terms=ctx*self.beta[None,:,None]
        raw=x.new_zeros((x.shape[0],len(self.edges),x.shape[-1])).index_add(1,self.edge_index,terms)
        return torch.exp(self.log_gain_bound*torch.tanh(raw/self.log_gain_bound))
