"""Compare a trusted HCP-YA checkpoint's effective circuit with its initialization.

No subject data, latent states, participant identifiers or test outcomes are read.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import torch
from neurocircuit.scripts.benchmark_empirical import atlas_spec, make_model, verify_circuit_mode


@torch.no_grad()
def audit(checkpoint):
    ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
    cfg=ck["config"]
    if cfg["atlas"]!="cbgtc_v1" or cfg["architecture"]!="persistent":
        raise ValueError("Expected persistent CBGTC checkpoint")
    circuit=cfg.get("circuit_mode","anatomical")
    rois,(rm,dm)=atlas_spec(cfg["atlas"],circuit)
    ids=cfg["roi_ids"]
    route,dyn=map(torch.tensor,(ck["routing_mask"],ck["dynamics_mask"]))
    if [r.roi_id for r in rois]!=ids or not np.array_equal(rm,route) or not np.array_equal(dm,dyn):
        raise ValueError("Checkpoint atlas/mask mismatch")
    initial=make_model("persistent",cfg["seed"],len(ids),circuit)
    initial.initialize_routing_(route)
    learned=make_model("persistent",cfg["seed"],len(ids),circuit)
    learned.load_state_dict(ck["model_state_dict"])
    verify_circuit_mode(initial,route,dyn,circuit)
    verify_circuit_mode(learned,route,dyn,circuit)
    def components(model):
        p=model.transformer.persistent
        C=p.effective_kernel(route,p.anchor_lag_seconds)
        A=model.ssm.continuous_matrices(dyn)[0]
        return C,A
    c0,a0=components(initial);c,a=components(learned)
    def change(before,after):
        norm=float(before.norm())
        return dict(initial_l2=norm,learned_l2=float(after.norm()),
                    absolute_change_l2=float((after-before).norm()),
                    relative_change_l2=float((after-before).norm())/norm if norm>1e-12 else None)
    off=~torch.eye(len(ids),dtype=torch.bool)
    out=dict(circuit_mode=circuit,optimization_steps=cfg["steps"],
             effective_routing_kernel=change(c0,c),
             incoming_routing_mass=change(c0.sum((0,2)),c.sum((0,2))),
             offdiagonal_continuous_A=change(a0[off],a[off]),
             diagonal_continuous_A=change(a0.diagonal(),a.diagonal()))
    print(json.dumps(out,indent=2))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    audit(args.checkpoint)


if __name__=="__main__":
    main()
