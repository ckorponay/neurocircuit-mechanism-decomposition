"""Generate small clearly synthetic 150-parcel runs for the student smoke test."""
import argparse
from pathlib import Path
import numpy as np
from neurocircuit.atlas.public150 import rois150
from neurocircuit.data.public import save_run
from neurocircuit.data.schema import TimeseriesRecord

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",required=True)
    a=p.parse_args()
    rng=np.random.default_rng(0)
    ids=[r.roi_id for r in rois150()]
    for i in range(4):
        x=rng.normal(size=(150,80)).astype(np.float32)
        for t in range(1,x.shape[1]):
            x[:,t]+=0.7*x[:,t-1]
        save_run(Path(a.out_dir)/f"run-{i:05d}.npz",TimeseriesRecord(
            f"synthetic-{i}","none","rest","synthetic",1.,x,ids,
            metadata={"source":"synthetic","processing":"synthetic"}))
if __name__=="__main__":
    main()
