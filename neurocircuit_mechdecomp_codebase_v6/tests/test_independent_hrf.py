import unittest
import numpy as np
from neurocircuit.utils.independent_hrf import conditional_mean, forecast


class IndependentHRFTests(unittest.TestCase):
    def test_banded_posterior_matches_dense_normal_equations(self):
        rng = np.random.default_rng(5)
        for t, k, rho in ((15,4,.7),(6,12,-.3),(8,1,.4),(2,5,.95)):
            y, h = rng.normal(size=t), rng.normal(size=k)
            q, r = .21, .05
            H = np.zeros((t,t))
            for i in range(t):
                for j in range(i+1):
                    if i-j < k:
                        H[i,j] = h[i-j]
            D = np.eye(t)
            D[0,0] = np.sqrt(1-rho*rho)
            for j in range(1,t):
                D[j,j-1] = -rho
            expected = np.linalg.solve(H.T@H/r+D.T@D/q, H.T@y/r)
            np.testing.assert_allclose(conditional_mean(y,h,rho,q,r),expected,
                                       rtol=1e-10,atol=1e-10)

    def test_hrf_memory_survives_even_when_rho_is_zero(self):
        y = np.array([[0.,0.,1.,2.]])
        h = np.array([[.5,.5]])
        q,r,rho = np.ones(1),np.ones(1)*.1,np.zeros(1)
        x = conditional_mean(y[0],h[0],0.,1.,.1)
        result = forecast(y,h,rho,q,r,3)
        np.testing.assert_allclose(result,[[.5*x[-1],0.,0.]],
                                   atol=1e-12)

    def test_parcels_do_not_influence_one_another(self):
        y = np.arange(12.).reshape(2,6)
        h = np.array([[.2,.8],[.6,.4]])
        rho = np.array([.8,.4])
        q,r = np.ones(2),np.ones(2)*.1
        original = forecast(y,h,rho,q,r,5)
        y[1] += 999.
        np.testing.assert_array_equal(forecast(y,h,rho,q,r,5)[0],original[0])

    def test_checkpoint_and_matched_forecast_integration(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        import csv
        import json
        import tempfile
        from pathlib import Path
        from neurocircuit.atlas.cbgtc_v1 import canonical_roi_ids
        from neurocircuit.data.public import save_run
        from neurocircuit.data.schema import TimeseriesRecord
        from neurocircuit.scripts.benchmark_hcpya_hrf_control import compare

        ids = canonical_roi_ids()
        rng = np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, splits, rows = [], [], []
            for sid, split in (("900001","validation"),("900002","test")):
                for target in ("REST1","REST2"):
                    source = "REST2" if target=="REST1" else "REST1"
                    for pe in ("LR","RL"):
                        run = f"rfMRI_{target}_{pe}"
                        path = root/f"{sid}_{run}"/"clean.npz"
                        rec = TimeseriesRecord(sid,target,run,"synthetic",.72,
                            rng.normal(size=(len(ids),64)).astype(np.float32),
                            ids,metadata={"processing":"voxel_rapidtide_cleaned"})
                        save_run(path,rec)
                        hp = path.parent/"clean"/"rshrf"/"hrf.npz"
                        hp.parent.mkdir(parents=True)
                        np.savez_compressed(hp,roi_ids=ids,tr_seconds=.72,
                            observation="vascular_cleaned",hrf_kernel=np.ones((len(ids),1)),
                            subject_id=sid,run_id=run,visit_id=target,dataset="synthetic")
                        paths.append(str(path));splits.append(split)
                        for anchor in (32,48):
                            row=dict(split=split,subject=sid,source_session=source,
                                     target_run=run,anchor=anchor,horizon_seconds=.72*16)
                            row.update({k:1. for k in (
                                "ar_mse","group_mse","individual_mse","striatum_ar_mse",
                                "striatum_group_mse","striatum_individual_mse")})
                            rows.append(row)
            ck = root/"model.pt"
            cfg=dict(atlas="cbgtc_v1",mode="neural",architecture="persistent",
                paths=paths,splits=splits,roi_ids=ids,max_frames=64,
                noise_calibration=dict(spectral_rho=[.5]*len(ids),
                    initial_process_var=[.2]*len(ids),
                    initial_observation_var=[.1]*len(ids)))
            torch.save({"config":cfg},ck)
            (root/"config.json").write_text(json.dumps(dict(checkpoint=str(ck),
                mode="neural",forecast_frames=16)))
            f = root/"forecast.csv"
            with f.open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)
            result = compare(ck,f,root/"control",threads=1)
            self.assertEqual([r["n_forecasts"] for r in result],[8,8,16])
            self.assertEqual([r["n_subjects"] for r in result],[1,1,2])
            self.assertTrue(all(np.isfinite(r["hrf_ar_mse"]) for r in result))
            report=(root/"control"/"summary.csv").read_text()
            self.assertNotIn("900001",report)
            self.assertNotIn("900002",report)

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            conditional_mean([1.,2.],[1.],1.,.1,.1)


if __name__ == "__main__":
    unittest.main()
